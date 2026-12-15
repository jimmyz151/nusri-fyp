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

def do_train(epoch, cfg, model, data_loader, optimizer, log_dir=None,
                device=torch.device('cpu'), scaler=None, rank=0, style_augmentor=None):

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

        # Enable mixed-precision learning is scaler is provided
        with autocast('cuda', enabled=amp_enabled, dtype=amp_dtype):
            loss, loss_items = model(images,
                                     is_train=True,
                                     gpu=device,
                                     **targets)

        # Compute & update gradient
        if scaler is not None:
            # Use mixed-precision
            scaler.scale(loss).backward()

            # Unscale before clipping
            scaler.unscale_(optimizer)
        else:
            loss.backward()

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
    logger.info('Gradient norm mean %.4g, clip limit %g, clipped %.2f%%',
                stats['grad_norm'], limit, 100 * stats['clip_fraction'])
    return stats, float(batch_time.avg)
