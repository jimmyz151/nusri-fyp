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
    outside, seen = 0, 0
    # Loop through dataloader
    end = time.time()
    for idx, (images, targets) in enumerate(data_loader):
        start = time.time()
        data_time.update((start - end)*1000)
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
        with autocast('cuda', enabled=amp_enabled, dtype=amp_dtype):
            if kd_target is not None:
                targets = dict(targets, teacher_heatmap=kd_target)
            loss, loss_items = model(images,
                                     is_train=True,
                                     gpu=device,
                                     **targets)

        # Consistency gradient diagnostics: once early and once late, on the
        # last shared backbone block, before the normal backward consumes the graph.
        base_model = model.module if hasattr(model, 'module') else model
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

        # Compute & update gradient
        if scaler is not None:
            # Use mixed-precision
            scaler.scale(loss).backward()

            # Unscale before clipping
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        if getattr(base_model, 'last_terms', None) is not None:
            base_model.last_terms = None

        norm = clip_grad_norm_(model.parameters(), limit or float('inf'),
                               error_if_nonfinite=scaler is None)
        grad_norms.append(norm.detach())
        if scaler is not None:
            scaler.step(optimizer)

            # Update the scale for next iteration
            scaler.update()
        else:
            optimizer.step()

        # Record losses
        for k, v in loss_items.items():
            if k not in loss_meters:
                loss_meters[k] = AverageMeter(k, '', ':.2e')
            loss_meters[k].update(float(v), images.shape[0])

        # Full step, including the wait for this batch. Elapsed time and ETA
        # on the progress line are this average, so it has to match the clock.
        batch_time.update((time.time() - end)*1000)
        end = time.time()

        # Report progress to console
        if rank == 0:
            if cfg.VERBOSE:
                progress.display(idx+1)
            if idx+1 == len(data_loader):
                progress.display_summary()

    if not grad_norms:
        raise ValueError('Empty training epoch. Check split and batch size.')
    norms = torch.stack(grad_norms).float()
    stats = {name: float(meter.avg) for name, meter in loss_meters.items()}
    stats['grad_norm'] = float(norms.mean())
    if seen:
        stats['roi_outside'] = outside / seen
        logger.info('RoI outside before target encoding: %d/%d', outside, seen)
    stats['clip_fraction'] = float((norms > limit).float().mean()) if limit else 0.0
    stats.update(consistency_grads)
    logger.info('Gradient norm mean %.4g, clip limit %g, clipped %.2f%%',
                stats['grad_norm'], limit, 100 * stats['clip_fraction'])
    cons_keys = [k for k in stats if k.startswith('cons')
                 or k in ('loss_cons', 'consist_ratio')]
    if cons_keys:
        logger.info('Consistency summary: ' + ' | '.join(
            f'{k} {stats[k]:.5g}' for k in sorted(cons_keys)))
    return stats, float(batch_time.avg)
