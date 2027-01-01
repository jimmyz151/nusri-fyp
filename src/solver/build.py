'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import logging

import torch

from .backbone_lr import (
    apply_base_lr, backbone_lr_mode, build_backbone_lr_param_groups,
    cosine_base_lr, grouped_backbone_lr, log_param_groups)

logger = logging.getLogger(__name__)

def _get_trainable_param(module):
    return filter(lambda p: p.requires_grad, module.parameters())

def _optimizer_kwargs(cfg):
    kwargs = {}
    if cfg.TRAIN.OPTIMIZER in ['Adam', 'AdamW']:
        kwargs['betas'] = (cfg.TRAIN.GAMMA1, cfg.TRAIN.GAMMA2)
        if cfg.TRAIN.ADAM_EPS is not None:
            kwargs['eps'] = float(cfg.TRAIN.ADAM_EPS)
        elif cfg.FP16:
            kwargs['eps'] = 1e-4
    else:
        kwargs['momentum'] = cfg.TRAIN.GAMMA1
    return kwargs

def get_optimizer(cfg, model):

    logger.info(f'Creating optimizer: {cfg.TRAIN.OPTIMIZER}')
    logger.info(f'   - Initial LR: {cfg.TRAIN.LR}')

    kwargs = _optimizer_kwargs(cfg)
    mode = backbone_lr_mode(cfg)
    if mode == 'off':
        # Historical path: one trainable set, one learning rate.
        param = _get_trainable_param(model)
        kwargs = {'lr': cfg.TRAIN.LR, 'weight_decay': cfg.TRAIN.WD, **kwargs}
        optimizer = getattr(torch.optim, cfg.TRAIN.OPTIMIZER)(param, **kwargs)
        log_param_groups(optimizer, cfg)
        return optimizer

    if not grouped_backbone_lr(cfg):
        raise ValueError(
            'TRAIN.BACKBONE_LR_MODE must be off, layer_decay or uniform')
    param_groups = build_backbone_lr_param_groups(cfg, model)
    optimizer = getattr(torch.optim, cfg.TRAIN.OPTIMIZER)(
        param_groups, lr=cfg.TRAIN.LR, weight_decay=cfg.TRAIN.WD, **kwargs)
    log_param_groups(optimizer, cfg)
    return optimizer

def get_scaler(cfg):
    scaler = None
    if cfg.FP16 and cfg.CUDA and torch.cuda.is_available():
        if cfg.TRAIN.AMP_DTYPE == 'bf16':
            logger.info('Mixed-precision training: BF16 (no GradScaler)')
        else:
            scaler = torch.amp.GradScaler('cuda')
            logger.info('Mixed-precision training: FP16')

    return scaler

def adjust_learning_rate(optimizer, epoch, cfg):
    """Decay the learning rate based on schedule"""

    lr = cosine_base_lr(epoch, cfg)
    grouped = any('lr_scale' in group for group in optimizer.param_groups)
    if grouped:
        apply_base_lr(optimizer, lr, cfg=cfg, fix_lr_value=cfg.TRAIN.LR)
    else:
        # Historical off path: every non-fix group receives the same base lr.
        for param_group in optimizer.param_groups:
            if 'fix_lr' in param_group and param_group['fix_lr']:
                param_group['lr'] = cfg.TRAIN.LR
            else:
                param_group['lr'] = lr
        optimizer._zznet_base_lr = float(lr)

    logger.info(f'Current epoch learning rate: {lr:.2e}')