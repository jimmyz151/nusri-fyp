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
from solver.backbone_lr import apply_base_lr
from engine.surface_pair import (
    aggregate_sample_losses, pack_group_microbatches, slice_expanded_batch)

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

    base_model = model.module if hasattr(model, 'module') else model
    if device.type == 'cuda':
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except Exception:  # noqa: BLE001 - memory monitoring only
            pass
    pair_mode = str(getattr(
        getattr(cfg, 'LOCAL_EXPOSURE', None), 'SURFACE_PAIR_MODE', 'off'))
    pair_max_views = int(getattr(
        getattr(cfg, 'LOCAL_EXPOSURE', None), 'SURFACE_PAIR_MAX_VIEWS', 32))
    pair_enabled = pair_mode in ('mean', 'robust')
    pair_epoch = _empty_pair_epoch_stats()
    outside, seen = 0, 0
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
        if 'surface_map' in targets:
            # Training-only mask target; never part of the model forward.
            targets = dict(targets)
            targets.pop('surface_map', None)
        if cfg.DATASET.ROI.ENABLE and 'keypoints' in targets:
            xy = targets['keypoints']
            if pair_enabled and 'surface_pair_group_sizes' in targets:
                # Count original samples once; expanded views share labels.
                sizes = targets['surface_pair_group_sizes']
                starts = torch.zeros(int(sizes.numel()), dtype=torch.long)
                if sizes.numel() > 1:
                    starts[1:] = torch.cumsum(sizes[:-1], dim=0)
                xy = xy[starts]
            outside += int(((xy < -1e-6) | (xy > 1 + 1e-6)).flatten(1).any(1).sum())
            seen += len(xy)

        # Debug (uncomment)
        # imshow(images[0])
        # imshowbbox(images[0], targets['boundingbox'][0])
        # imshowheatmap(images[0], targets['heatmap'][0], 8)

        # Linear warmup within the first WARMUP_EPOCHS epochs
        if warmup_iters > 0 and epoch * max(1, len(data_loader)) + idx < warmup_iters:
            factor = (epoch * max(1, len(data_loader)) + idx + 1) / warmup_iters
            base_lr = cfg.TRAIN.LR * factor
            grouped = any('lr_scale' in param_group
                          for param_group in optimizer.param_groups)
            if grouped:
                apply_base_lr(optimizer, base_lr)
            else:
                for param_group in optimizer.param_groups:
                    if 'fix_lr' in param_group and param_group['fix_lr']:
                        continue
                    param_group['lr'] = base_lr
                optimizer._zznet_base_lr = float(base_lr)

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
        if pair_enabled:
            loss, loss_items, step_pair = _surface_pair_step(
                model, images, targets, device, amp_enabled, amp_dtype,
                scaler, pair_mode, pair_max_views)
            _accumulate_pair_epoch(pair_epoch, step_pair)
        else:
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
        if pair_enabled:
            # Microbatch backward already ran inside _surface_pair_step.
            if scaler is not None:
                scaler.unscale_(optimizer)
        elif scaler is not None:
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
        meter_n = int(loss_items.get('_n_original', images.shape[0])) \
            if pair_enabled else images.shape[0]
        for k, v in loss_items.items():
            if k == '_n_original':
                continue
            if k not in loss_meters:
                loss_meters[k] = AverageMeter(k, '', ':.2e')
                # 新损失分量也要进入逐 batch 进度行与 epoch 日志汇总，
                # 不能只在最后/首个 batch 出现；AverageMeter 汇总整个 epoch。
                progress.meters.append(loss_meters[k])
            loss_meters[k].update(float(v), meter_n)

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
    if seen:
        stats['roi_outside'] = outside / seen
        logger.info('RoI outside before target encoding: %d/%d', outside, seen)
    stats['clip_fraction'] = float((norms > limit).float().mean()) if limit else 0.0
    if device.type == 'cuda':
        try:
            stats['peak_memory_mb'] = float(
                torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
            stats['peak_memory_reserved_mb'] = float(
                torch.cuda.max_memory_reserved(device) / (1024.0 ** 2))
        except Exception:  # noqa: BLE001 - memory monitoring only
            pass
    stats.update(consistency_grads)
    if pair_enabled:
        stats.update(_finalize_pair_epoch(pair_epoch))
        stats['pair_mode'] = pair_mode
        logger.info(
            'Surface-pair %s: original %d, views %d, four-view %d (%.3f), '
            'microbatches/step %.2f, R_same %.4g, R_opp %.4g, '
            'same/opp/tie %.3f/%.3f/%.3f',
            pair_mode,
            int(stats.get('original_samples', 0)),
            int(stats.get('expanded_views', 0)),
            int(stats.get('four_view_samples', 0)),
            float(stats.get('four_view_fraction', 0.0)),
            float(stats.get('microbatches_per_step', 0.0)),
            float(stats.get('R_same', 0.0)),
            float(stats.get('R_opposite', 0.0)),
            float(stats.get('same_selected_fraction', 0.0)),
            float(stats.get('opposite_selected_fraction', 0.0)),
            float(stats.get('tie_fraction', 0.0)))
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


def _empty_pair_epoch_stats():
    return {
        'original_samples': 0,
        'expanded_views': 0,
        'single_view_samples': 0,
        'four_view_samples': 0,
        'microbatches': 0,
        'steps': 0,
        'combo_n': 0,
        'loss_pp': 0.0, 'loss_pn': 0.0, 'loss_np': 0.0, 'loss_nn': 0.0,
        'r_same': 0.0, 'r_opposite': 0.0,
        'abs_interaction': 0.0, 'robust_minus_mean': 0.0,
        'same_selected': 0.0, 'opposite_selected': 0.0, 'tie': 0.0,
        'sat_pp': 0.0, 'sat_pn': 0.0, 'sat_np': 0.0, 'sat_nn': 0.0,
        'under_pp': 0.0, 'under_pn': 0.0, 'under_np': 0.0, 'under_nn': 0.0,
        'view_stat_n': 0,
    }


def _pair_model_targets(targets):
    cleaned = {}
    for key, value in targets.items():
        if str(key).startswith('surface_pair_'):
            continue
        cleaned[key] = value
    cleaned['return_per_view'] = True
    return cleaned


def _surface_pair_step(model, images, targets, device, amp_enabled, amp_dtype,
                       scaler, pair_mode, max_views):
    group_sizes = targets['surface_pair_group_sizes']
    if torch.is_tensor(group_sizes):
        group_sizes = [int(v) for v in group_sizes.tolist()]
    else:
        group_sizes = [int(v) for v in group_sizes]
    b_original = int(targets.get('surface_pair_original_batch', len(group_sizes)))
    if b_original != len(group_sizes):
        raise ValueError('surface-pair original batch size mismatch')
    view_stats = targets.get('surface_pair_view_stats')
    micros = pack_group_microbatches(group_sizes, max_views)
    sample_main = []
    sample_geo = []
    combo_acc = {
        'loss_pp': [], 'loss_pn': [], 'loss_np': [], 'loss_nn': [],
        'r_same': [], 'r_opposite': [],
        'abs_interaction': [], 'robust_minus_mean': [],
        'same_selected': [], 'opposite_selected': [], 'tie': [],
    }
    n_views = int(images.shape[0])
    if n_views != int(sum(group_sizes)):
        raise ValueError(
            f'expanded views {n_views} != sum(group_sizes) {sum(group_sizes)}')

    for sample_start, sample_end, view_start, view_end in micros:
        images_m, targets_m = slice_expanded_batch(
            images, targets, view_start, view_end)
        model_targets = _pair_model_targets(targets_m)
        with autocast('cuda', enabled=amp_enabled, dtype=amp_dtype):
            _, per_view = model(images_m, is_train=True, gpu=device,
                                **model_targets)
        reduced = aggregate_sample_losses(
            per_view['per_view_hmap'], per_view['per_view_geom'],
            group_sizes[sample_start:sample_end], pair_mode)
        micro_loss = reduced['sample_total'].sum() / float(b_original)
        if scaler is not None:
            scaler.scale(micro_loss).backward()
        else:
            micro_loss.backward()
        sample_main.append(reduced['sample_main'].detach())
        sample_geo.append(reduced['sample_geo'].detach())
        for key in combo_acc:
            combo_acc[key].extend(reduced['combo'][key])

    sample_main = torch.cat(sample_main)
    sample_geo = torch.cat(sample_geo)
    loss_items = {
        'hmap': sample_main.mean(),
        'geom_dir': sample_geo.mean(),
        '_n_original': b_original,
    }
    step = {
        'original_samples': b_original,
        'expanded_views': n_views,
        'single_view_samples': int(sum(1 for s in group_sizes if s == 1)),
        'four_view_samples': int(sum(1 for s in group_sizes if s == 4)),
        'microbatches': len(micros),
        'combo': combo_acc,
        'view_stats': view_stats,
        'group_sizes': group_sizes,
    }
    dummy = sample_main.mean() + 0.1 * sample_geo.mean()
    return dummy, loss_items, step


def _accumulate_pair_epoch(epoch, step):
    epoch['original_samples'] += int(step['original_samples'])
    epoch['expanded_views'] += int(step['expanded_views'])
    epoch['single_view_samples'] += int(step['single_view_samples'])
    epoch['four_view_samples'] += int(step['four_view_samples'])
    epoch['microbatches'] += int(step['microbatches'])
    epoch['steps'] += 1
    combo = step['combo']
    n = len(combo['loss_pp'])
    if n:
        epoch['combo_n'] += n
        for key in ('loss_pp', 'loss_pn', 'loss_np', 'loss_nn',
                    'r_same', 'r_opposite', 'abs_interaction',
                    'robust_minus_mean'):
            epoch[{
                'loss_pp': 'loss_pp', 'loss_pn': 'loss_pn',
                'loss_np': 'loss_np', 'loss_nn': 'loss_nn',
                'r_same': 'r_same', 'r_opposite': 'r_opposite',
                'abs_interaction': 'abs_interaction',
                'robust_minus_mean': 'robust_minus_mean',
            }[key]] += float(torch.stack(combo[key]).sum().item())
        epoch['same_selected'] += float(sum(combo['same_selected']))
        epoch['opposite_selected'] += float(sum(combo['opposite_selected']))
        epoch['tie'] += float(sum(combo['tie']))
    view_stats = step.get('view_stats') or []
    group_sizes = step.get('group_sizes') or []
    for size, stats in zip(group_sizes, view_stats):
        if int(size) != 4 or not stats or len(stats) != 4:
            continue
        epoch['view_stat_n'] += 1
        epoch['sat_pp'] += float(stats[0]['saturation_rate'])
        epoch['sat_pn'] += float(stats[1]['saturation_rate'])
        epoch['sat_np'] += float(stats[2]['saturation_rate'])
        epoch['sat_nn'] += float(stats[3]['saturation_rate'])
        epoch['under_pp'] += float(stats[0]['underexposure_rate'])
        epoch['under_pn'] += float(stats[1]['underexposure_rate'])
        epoch['under_np'] += float(stats[2]['underexposure_rate'])
        epoch['under_nn'] += float(stats[3]['underexposure_rate'])


def _finalize_pair_epoch(epoch):
    original = max(1, int(epoch['original_samples']))
    four = int(epoch['four_view_samples'])
    combo_n = max(1, int(epoch['combo_n']))
    view_n = max(1, int(epoch['view_stat_n']))
    steps = max(1, int(epoch['steps']))
    out = {
        'original_samples': float(epoch['original_samples']),
        'expanded_views': float(epoch['expanded_views']),
        'single_view_samples': float(epoch['single_view_samples']),
        'four_view_samples': float(four),
        'four_view_fraction': float(four / original),
        'mean_views_per_sample': float(epoch['expanded_views'] / original),
        'microbatches_per_step': float(epoch['microbatches'] / steps),
        'original_images_per_s': 0.0,
        'expanded_views_per_s': 0.0,
    }
    if epoch['combo_n']:
        out.update({
            'mean_loss_pp': epoch['loss_pp'] / combo_n,
            'mean_loss_pn': epoch['loss_pn'] / combo_n,
            'mean_loss_np': epoch['loss_np'] / combo_n,
            'mean_loss_nn': epoch['loss_nn'] / combo_n,
            'R_same': epoch['r_same'] / combo_n,
            'R_opposite': epoch['r_opposite'] / combo_n,
            'mean_abs_interaction': epoch['abs_interaction'] / combo_n,
            'robust_minus_mean': epoch['robust_minus_mean'] / combo_n,
            'same_selected_fraction': epoch['same_selected'] / combo_n,
            'opposite_selected_fraction': epoch['opposite_selected'] / combo_n,
            'tie_fraction': epoch['tie'] / combo_n,
        })
    else:
        for key in (
                'mean_loss_pp', 'mean_loss_pn', 'mean_loss_np', 'mean_loss_nn',
                'R_same', 'R_opposite', 'mean_abs_interaction',
                'robust_minus_mean', 'same_selected_fraction',
                'opposite_selected_fraction', 'tie_fraction'):
            out[key] = 0.0
    if epoch['view_stat_n']:
        out.update({
            'sat_pp': epoch['sat_pp'] / view_n,
            'sat_pn': epoch['sat_pn'] / view_n,
            'sat_np': epoch['sat_np'] / view_n,
            'sat_nn': epoch['sat_nn'] / view_n,
            'under_pp': epoch['under_pp'] / view_n,
            'under_pn': epoch['under_pn'] / view_n,
            'under_np': epoch['under_np'] / view_n,
            'under_nn': epoch['under_nn'] / view_n,
        })
    return out
