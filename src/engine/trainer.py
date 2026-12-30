'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import logging
import random
import time

import torch
from torch.amp import autocast
from torch.nn.utils import clip_grad_norm_

from utils.utils     import AverageMeter, ProgressMeter
from utils.visualize import *
from nets.heads      import head_loss_tag
from engine.grad_projection import (
    apply_grad_projection,
    build_grad_groups,
    finalize_grad_projection_stats,
    make_grad_projection_accumulator,
)

logger = logging.getLogger("Training")


def _consistency_grad_stats(model, eps=1e-6):
    """Gradient norm ratio and cosine for the last shared backbone block.

    Uses the two separate training terms recorded by the model forward.  A
    failed/empty decomposition returns None and never stops training.
    """
    terms = getattr(model, 'last_terms', None)
    if not terms:
        return None
    hm = terms.get('heatmap')
    co = terms.get('consistency')
    if not (isinstance(hm, torch.Tensor) and isinstance(co, torch.Tensor)):
        return None
    if not (hm.requires_grad and co.requires_grad):
        return None
    blocks = getattr(getattr(getattr(model, 'backbone', None), 'model', None),
                     'blocks', None)
    if not blocks:
        return None
    params = [p for p in blocks[-1].parameters() if p.requires_grad]
    if not params:
        return None
    try:
        g_hm = torch.autograd.grad(hm, params, retain_graph=True,
                                   allow_unused=True)
        g_co = torch.autograd.grad(co, params, retain_graph=True,
                                   allow_unused=True)
    except Exception as exc:  # noqa: BLE001 - monitoring only
        logger.warning('Consistency gradient probe skipped: %s', exc)
        return None
    sq_hm = 0.0
    sq_co = 0.0
    dot = 0.0
    for a, b in zip(g_hm, g_co):
        if a is None and b is None:
            continue
        if a is None:
            a = torch.zeros_like(b)
        if b is None:
            b = torch.zeros_like(a)
        a = a.detach().float()
        b = b.detach().float()
        sq_hm = sq_hm + (a * a).sum()
        sq_co = sq_co + (b * b).sum()
        dot = dot + (a * b).sum()
    norm_hm = torch.sqrt(sq_hm)
    norm_co = torch.sqrt(sq_co)
    if not (torch.isfinite(norm_hm) and torch.isfinite(norm_co)
            and torch.isfinite(dot)):
        return None
    ratio = float(norm_co / (norm_hm + eps))
    cosine = float(dot / (norm_hm * norm_co + eps))
    return ratio, cosine


def _distill_grad_stats(model, lam, eps=1e-12):
    """Effective gradient change of GT+lambda*KD vs pure GT on this batch.

    Uses connected loss terms recorded by the K1 head; never affects training
    and never raises.
    """
    terms = getattr(model, 'last_distill_terms', None)
    if not terms:
        return None
    gt_term = terms.get('gt')
    kd_term = terms.get('kd')
    if not (isinstance(gt_term, torch.Tensor) and
            isinstance(kd_term, torch.Tensor)):
        return None
    if not (gt_term.requires_grad and kd_term.requires_grad):
        return None
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return None
    try:
        g_gt = torch.autograd.grad(gt_term, params, retain_graph=True,
                                   allow_unused=True)
        g_kd = torch.autograd.grad(kd_term, params, retain_graph=True,
                                   allow_unused=True)
    except Exception as exc:  # noqa: BLE001 - monitoring only
        logger.warning('Distillation gradient probe skipped: %s', exc)
        return None
    n_gt2 = 0.0
    n_kd2 = 0.0
    dot = 0.0
    for a, b in zip(g_gt, g_kd):
        if a is None and b is None:
            continue
        if a is None:
            a = torch.zeros_like(b)
        if b is None:
            b = torch.zeros_like(a)
        a = a.detach().float()
        b = b.detach().float()
        n_gt2 = n_gt2 + float((a * a).sum())
        n_kd2 = n_kd2 + float((b * b).sum())
        dot = dot + float((a * b).sum())
    n_gt = n_gt2 ** 0.5
    n_kd = n_kd2 ** 0.5
    if not all(map(lambda v: v == v and abs(v) < float('inf'),
                   (n_gt, n_kd, dot))):
        return None
    n_diff = (lam / (1.0 + lam)) * max(
        0.0, n_gt2 + n_kd2 - 2.0 * dot) ** 0.5
    cos = dot / max(n_gt * n_kd, eps)
    share = lam * n_kd / max(n_gt + lam * n_kd, eps)
    return {
        'distill_grad_norm_gt': float(n_gt),
        'distill_grad_norm_kd': float(n_kd),
        'distill_grad_cos': float(max(-1.0, min(1.0, cos))),
        'distill_teacher_share': float(share),
        'distill_eff_grad': float(n_diff / max(n_gt, eps)),
    }


def do_train(epoch, cfg, model, data_loader, optimizer, log_dir=None,
                device=torch.device('cpu'), scaler=None, rank=0,
                style_augmentor=None, teacher=None):

    batch_time = AverageMeter('', 'ms', ':6.1f')
    data_time  = AverageMeter('', 'ms', ':6.1f')

    loss_names = []
    for head_name in cfg.MODEL.HEAD.LOSS_HEADS:
        loss_names.append(head_loss_tag(head_name))

    loss_meters = {}
    for name in loss_names:
        loss_meters[name] = AverageMeter(name, '', ':.2e')

    progress = ProgressMeter(
        len(data_loader),
        batch_time,
        list(loss_meters.values()),
        prefix="Epoch {:02d}/{:02d} train".format(epoch+1, cfg.TRAIN.END_EPOCH))

    # switch to train mode
    model.train()

    # Mixed-precision dtype (paper uses bfloat16; fp16 remains the default)
    amp_enabled = cfg.FP16 and cfg.CUDA and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if cfg.TRAIN.AMP_DTYPE == 'bf16' \
        else torch.float16

    # Linear per-iteration warmup for the cosine schedule
    warmup_iters = 0
    if cfg.TRAIN.SCHEDULER == 'cosine' and cfg.TRAIN.WARMUP_EPOCHS > 0:
        warmup_iters = int(cfg.TRAIN.WARMUP_EPOCHS) * max(1, len(data_loader))

    limit = cfg.TRAIN.CLIP_GRAD_NORM
    grad_norms = []
    consistency_grads = {}

    # MiDGeom-N: per-block gradient conflict projection replaces total_loss.
    # backward(); off by default so the historical path is untouched.
    base_model = model.module if hasattr(model, 'module') else model
    grad_projection = bool(
        getattr(cfg, 'MIDDLE_SUPERVISION', None) is not None
        and cfg.MIDDLE_SUPERVISION.ENABLE
        and getattr(cfg.MIDDLE_SUPERVISION, 'GRAD_PROJECTION', False))
    grad_groups = None
    grad_acc = None
    if grad_projection:
        if scaler is not None:
            raise RuntimeError(
                'MIDDLE_SUPERVISION.GRAD_PROJECTION uses the BF16 no-scaler path')
        if not getattr(base_model, 'grad_projection', False):
            raise RuntimeError(
                'Model was built without MIDDLE_SUPERVISION.GRAD_PROJECTION')
        grad_groups = build_grad_groups(base_model)
        grad_acc = make_grad_projection_accumulator(grad_groups)
    if device.type == 'cuda':
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except Exception:  # noqa: BLE001 - memory monitoring only
            pass
    outside, seen = 0, 0
    dense_label_ms = 0.0
    dense_raycast_ms = 0.0
    dense_timing_batches = 0
    # Loop through dataloader
    timing = bool(getattr(getattr(cfg.TRAIN, 'EFFICIENCY', None), 'TIMING', False))
    wait_samples = []
    batch_samples = []
    progress_ms = 0.0
    train_events = None
    if timing and device.type == 'cuda':
        train_events = {
            'step_start': torch.cuda.Event(enable_timing=True),
            'forward_end': torch.cuda.Event(enable_timing=True),
            'backward_end': torch.cuda.Event(enable_timing=True),
            'optim_end': torch.cuda.Event(enable_timing=True),
        }
    end = time.perf_counter() if timing else time.time()
    data_iter = iter(data_loader) if timing else data_loader
    for idx, (images, targets) in enumerate(data_iter):
        if timing:
            start = time.perf_counter()
            # 真正等待取批的时间：不含上一批进度输出。
            wait_ms = (start - end) * 1000.0
            data_time.update(wait_ms)
            wait_samples.append(wait_ms)
        else:
            start = time.time()
            data_time.update((start - end)*1000)
        if 'dense_label_ms' in targets:
            dense_label_ms += float(targets['dense_label_ms'].float().sum().item())
            dense_raycast_ms += float(targets.get(
                'dense_raycast_ms', torch.zeros(1)).float().sum().item())
            dense_timing_batches += int(len(targets['dense_label_ms']))
        if 'surface_map' in targets:
            # Training-only mask target; never part of the model forward.
            targets = dict(targets)
            targets.pop('surface_map', None)
        if cfg.DATASET.ROI.ENABLE and 'keypoints' in targets:
            xy = targets['keypoints']
            outside += int(((xy < -1e-6) | (xy > 1 + 1e-6)).flatten(1).any(1).sum())
            seen += len(xy)

        # Debug (uncomment)
        # imshow(images[0])
        # imshowbbox(images[0], targets['boundingbox'][0])
        # imshowheatmap(images[0], targets['heatmap'][0], 8)

        # Linear warmup within the first WARMUP_EPOCHS epochs
        if warmup_iters > 0 and epoch * max(1, len(data_loader)) + idx < warmup_iters:
            factor = (epoch * max(1, len(data_loader)) + idx + 1) / warmup_iters
            for param_group in optimizer.param_groups:
                if 'fix_lr' in param_group and param_group['fix_lr']:
                    continue
                param_group['lr'] = cfg.TRAIN.LR * factor

        # Zero gradient
        optimizer.zero_grad(set_to_none=True)

        # Online texture randomization: per batch, new random style each iteration
        # (style-first 模式下已由 StyleBeforeAugment 在 loader 中完成)
        if style_augmentor is not None and random.random() < cfg.AUGMENT.RANDOM_TEXTURE.PROB:
            images = style_augmentor(images)

        # K1: frozen teacher ensemble on the clean teacher view.  Run before
        # the student autocast block (FP32 eval, no_grad) and pass only the
        # detached mean heatmap into the student loss.
        kd_target = None
        if teacher is not None:
            teacher_image = targets.pop('teacher_image', None)
            if teacher_image is None:
                raise RuntimeError(
                    'DISTILL.ENABLE needs targets["teacher_image"] from the '
                    'style-first pipeline')
            kd_target = teacher(teacher_image, device=device)

        # Enable mixed-precision learning is scaler is provided
        if train_events is not None:
            train_events['step_start'].record()
        with autocast('cuda', enabled=amp_enabled, dtype=amp_dtype):
            if kd_target is not None:
                targets = dict(targets, teacher_heatmap=kd_target)
            loss, loss_items = model(images,
                                     is_train=True,
                                     gpu=device,
                                     **targets)
        if train_events is not None:
            train_events['forward_end'].record()

        # Consistency gradient diagnostics: once early and once late, on the
        # last shared backbone block, before the normal backward consumes the graph.
        if cfg.CONSISTENCY.ENABLE and getattr(base_model, 'consistency', None) is not None:
            probe_idx = min(4, max(0, len(data_loader) - 1))
            is_early = (epoch == 0 and idx == probe_idx)
            is_late = (epoch == cfg.TRAIN.END_EPOCH - 1 and idx == probe_idx)
            if is_early or is_late:
                values = _consistency_grad_stats(
                    base_model, eps=float(cfg.CONSISTENCY.EPS))
                if values is not None:
                    ratio, cosine = values
                    if is_early:
                        consistency_grads['cons_grad_ratio_early'] = ratio
                        consistency_grads['cons_grad_cos_early'] = cosine
                    if is_late:
                        consistency_grads['cons_grad_ratio_late'] = ratio
                        consistency_grads['cons_grad_cos_late'] = cosine
                    logger.info('Consistency gradient probe (%s, epoch %d, batch %d): '
                                'norm_ratio %.4g, cosine %.4g',
                                'early' if is_early else 'late', epoch + 1, idx + 1,
                                ratio, cosine)

        if teacher is not None and cfg.DISTILL.ENABLE:
            probe_idx = min(4, max(0, len(data_loader) - 1))
            if epoch in (0, 1, cfg.TRAIN.END_EPOCH - 1) and idx == probe_idx:
                values = _distill_grad_stats(
                    base_model, float(cfg.DISTILL.LAMBDA))
                if values is not None:
                    for key, value in values.items():
                        consistency_grads[key] = value
                    logger.info(
                        'Distillation gradient probe (epoch %d, batch %d): '
                        'eff %.4g, teacher_share %.4g, cos %.4g, '
                        'norm_gt %.4g, norm_kd %.4g',
                        epoch + 1, idx + 1, values['distill_eff_grad'],
                        values['distill_teacher_share'],
                        values['distill_grad_cos'],
                        values['distill_grad_norm_gt'],
                        values['distill_grad_norm_kd'])

        # Compute & update gradient
        if grad_projection:
            terms = getattr(base_model, 'last_grad_terms', None)
            if not terms or terms.get('main') is None or terms.get('aux') is None:
                raise RuntimeError(
                    'MiDGeom-N connected L_main / weighted L_geo terms are missing')
            apply_grad_projection(
                base_model, terms['main'], terms['aux'],
                groups=grad_groups, accumulators=grad_acc)
            # Release the current-batch graph references promptly.
            base_model.last_grad_terms = None
            del loss, terms
        else:
            if scaler is not None:
                # Use mixed-precision
                scaler.scale(loss).backward()

                # Unscale before clipping
                scaler.unscale_(optimizer)
            else:
                loss.backward()
        if getattr(base_model, 'last_terms', None) is not None:
            base_model.last_terms = None
        if getattr(base_model, 'last_distill_terms', None) is not None:
            base_model.last_distill_terms = None

        norm = clip_grad_norm_(model.parameters(), limit or float('inf'),
                               error_if_nonfinite=scaler is None)
        grad_norms.append(norm.detach())
        if train_events is not None:
            train_events['backward_end'].record()
        if scaler is not None:
            scaler.step(optimizer)

            # Update the scale for next iteration
            scaler.update()
        else:
            optimizer.step()
        if train_events is not None:
            train_events['optim_end'].record()

        # Record losses
        for k, v in loss_items.items():
            if k not in loss_meters:
                loss_meters[k] = AverageMeter(k, '', ':.2e')
                # 新损失分量也要进入逐 batch 进度行与 epoch 日志汇总，
                # 不能只在最后/首个 batch 出现；AverageMeter 汇总整个 epoch。
                progress.meters.append(loss_meters[k])
            loss_meters[k].update(float(v), images.shape[0])

        # Full step, including the wait for this batch. Elapsed time and ETA
        # on the progress line are this average, so it has to match the clock.
        if timing:
            batch_ms = (time.perf_counter() - end) * 1000.0
            batch_time.update(batch_ms)
            batch_samples.append(batch_ms)
        else:
            batch_time.update((time.time() - end)*1000)
        end = time.perf_counter() if timing else time.time()

        # Report progress to console
        if rank == 0:
            prog_t0 = time.perf_counter() if timing else None
            if cfg.VERBOSE:
                progress.display(idx+1)
            if idx+1 == len(data_loader):
                progress.display_summary()
            if timing:
                progress_ms += (time.perf_counter() - prog_t0) * 1000.0
                # 下一批等待从进度输出结束后开始，避免把显示时间算进取批。
                end = time.perf_counter()

    if not grad_norms:
        raise ValueError('Empty training epoch. Check split and batch size.')
    norms = torch.stack(grad_norms).float()
    stats = {name: float(meter.avg) for name, meter in loss_meters.items()}
    stats['grad_norm'] = float(norms.mean())
    if dense_timing_batches:
        stats['dense_label_ms'] = dense_label_ms / dense_timing_batches
        stats['dense_raycast_ms'] = dense_raycast_ms / dense_timing_batches
        logger.info('Dense label construction: %.3f ms/sample (raycast %.3f ms/sample)',
                    stats['dense_label_ms'], stats['dense_raycast_ms'])
    if seen:
        stats['roi_outside'] = outside / seen
        logger.info('RoI outside before target encoding: %d/%d', outside, seen)
    stats['clip_fraction'] = float((norms > limit).float().mean()) if limit else 0.0
    if grad_projection and grad_acc is not None:
        gp_stats, gp_rows = finalize_grad_projection_stats(grad_acc)
        stats.update(gp_stats)
        for name, row in gp_rows.items():
            logger.info(
                'MiDGeom-N gradproj %s: cos %s, conflict %s, main_norm %s, '
                'aux_norm %s, proj_aux_norm %s, aux/main %s '
                '(valid %d/%d, cos_valid %d, ratio_valid %d)',
                name,
                'na' if 'cosine' not in row else f"{row['cosine']:.5g}",
                'na' if 'conflict_ratio' not in row else f"{row['conflict_ratio']:.5g}",
                'na' if 'main_norm' not in row else f"{row['main_norm']:.5g}",
                'na' if 'aux_norm' not in row else f"{row['aux_norm']:.5g}",
                'na' if 'projected_aux_norm' not in row
                else f"{row['projected_aux_norm']:.5g}",
                'na' if 'aux_main_ratio' not in row
                else f"{row['aux_main_ratio']:.5g}",
                row['valid'], len(data_loader),
                row['cos_valid'], row['ratio_valid'])
    if device.type == 'cuda':
        try:
            stats['peak_memory_mb'] = float(
                torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
            stats['peak_memory_reserved_mb'] = float(
                torch.cuda.max_memory_reserved(device) / (1024.0 ** 2))
        except Exception:  # noqa: BLE001 - memory monitoring only
            pass
    stats.update(consistency_grads)
    if timing:
        def _pct(values, q):
            if not values:
                return float('nan')
            ordered = sorted(values)
            idx_q = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
            return float(ordered[idx_q])
        n_batch = max(1, len(batch_samples))
        samples = float(cfg.TRAIN.IMAGES_PER_GPU) * len(batch_samples)
        wall_s = sum(batch_samples) / 1000.0
        stats['timing_samples'] = float(len(batch_samples))
        stats['samples_per_s'] = samples / wall_s if wall_s > 0 else 0.0
        stats['data_wait_ms'] = float(sum(wait_samples) / max(1, len(wait_samples)))
        stats['data_wait_ratio'] = (
            float(sum(wait_samples) / max(1e-9, sum(batch_samples))))
        stats['batch_ms_median'] = _pct(batch_samples, 0.50)
        stats['batch_ms_p95'] = _pct(batch_samples, 0.95)
        stats['progress_ms'] = float(progress_ms)
        if train_events is not None:
            try:
                torch.cuda.synchronize(device)
                stats['forward_ms'] = float(
                    train_events['step_start'].elapsed_time(
                        train_events['forward_end']))
                stats['backward_ms'] = float(
                    train_events['forward_end'].elapsed_time(
                        train_events['backward_end']))
                stats['optim_ms'] = float(
                    train_events['backward_end'].elapsed_time(
                        train_events['optim_end']))
            except Exception:  # noqa: BLE001 - timing only
                pass
        pipe = getattr(data_loader, 'pipeline', None)
        if pipe is not None and getattr(pipe, 'timing_enabled', False):
            for key, value in getattr(pipe, '_iter_timing_ms', {}).items():
                stats[f'pipe_{key}'] = float(value)
            for key, value in getattr(pipe, '_aug_timing_ms', {}).items():
                stats[f'aug_{key}'] = float(value)
        logger.info(
            'Timing: samples/s %.2f, wait %.1f ms (%.1f%%), median %.1f ms, '
            'P95 %.1f ms, n=%d, progress %.1f ms',
            stats['samples_per_s'], stats['data_wait_ms'],
            100.0 * stats['data_wait_ratio'], stats['batch_ms_median'],
            stats['batch_ms_p95'], int(stats['timing_samples']),
            stats['progress_ms'])
    logger.info('Gradient norm mean %.4g, clip limit %g, clipped %.2f%%',
                stats['grad_norm'], limit, 100 * stats['clip_fraction'])
    cons_keys = [k for k in stats if k.startswith('cons')
                 or k in ('loss_cons', 'consist_ratio')]
    if cons_keys:
        logger.info('Consistency summary: ' + ' | '.join(
            f'{k} {stats[k]:.5g}' for k in sorted(cons_keys)))
    dist_keys = [k for k in stats if k.startswith('distill_')]
    if dist_keys:
        logger.info('Distillation summary: ' + ' | '.join(
            f'{k} {stats[k]:.5g}' for k in sorted(dist_keys)))
    return stats, float(batch_time.avg)
