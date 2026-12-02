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

from torch.amp import autocast
from torch.nn.utils import clip_grad_norm_

from utils.utils     import AverageMeter, ProgressMeter
from utils.visualize import *

logger = logging.getLogger("Training")

def do_train(epoch, cfg, model, data_loader, optimizer, log_dir=None,
                device=torch.device('cpu'), scaler=None, rank=0, style_augmentor=None):

    batch_time = AverageMeter('', 'ms', ':6.1f')
    data_time  = AverageMeter('', 'ms', ':6.1f')

    loss_names = []
    if 'heatmap' in cfg.MODEL.HEAD.LOSS_HEADS:
        loss_names += ['hmap']
    if 'efficientpose' in cfg.MODEL.HEAD.LOSS_HEADS:
        loss_names += ['cls', 'box', 'pose']
    if 'segmentation' in cfg.MODEL.HEAD.LOSS_HEADS:
        loss_names += ['seg']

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

    # Loop through dataloader
    end = time.time()
    for idx, (images, targets) in enumerate(data_loader):
        start = time.time()
        data_time.update((start - end)*1000)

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
            clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)

            # Update the scale for next iteration
            scaler.update()
        else:
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Record losses
        for k, v in loss_items.items():
            loss_meters[k].update(float(v), images.shape[0])

        # Elapsed time
        batch_time.update((time.time() - start)*1000)
        end = time.time()

        # Report progress to console
        if rank == 0:
            if cfg.VERBOSE:
                progress.display(idx+1)
            if idx+1 == len(data_loader):
                progress.display_summary()

    # TODO: tensorboard logging

    return ({name: float(meter.avg) for name, meter in loss_meters.items()},
            float(batch_time.avg))
