'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import logging
import warnings

import torch
import torch.nn as nn

from .backbones import *
from .heads     import *
from utils.utils import num_total_parameters

logger = logging.getLogger(__name__)

def _build_backbone(cfg):
    """ Create the ViT backbone.

        Args:
            cfg: Object containing configuration parameters

        Returns:
            backbone: ViTPoseBackbone (DeiT III ViT-S/16 or ViT-B/16)
    """
    backbone = ViTPoseBackbone(cfg, None)

    logger.info(f'   - Backbone: {cfg.MODEL.BACKBONE.NAME} (# param: {num_total_parameters(backbone):,d})')
    logger.info('   - ViT backbone uses LayerNorm')

    return backbone

def _build_heads(cfg, backbone=None):
    """ Build the heatmap head. It takes the backbone output feature map.

    Args:
        cfg ([type]): Object containing configuration parameters
        backbone: Backbone module (to query head input channels)

    Returns:
        heads: nn.ModuleList of head networks
    """
    heads   = []

    for i, name in enumerate(cfg.MODEL.HEAD.NAMES):
        if name == 'heatmap':
            if cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose':
                raise ValueError("MODEL.HEAD.HEATMAP_ARCH must be 'vitpose'")
            in_channels = backbone.head_in_channels
            head = ViTPoseHead(
                in_channels, cfg.DATASET.NUM_KEYPOINTS,
                init=cfg.MODEL.HEAD.VITPOSE_INIT,
                act=cfg.MODEL.HEAD.VITPOSE_ACT,
                deconv_kernel=cfg.MODEL.HEAD.VITPOSE_DECONV_KERNEL,
                deconv_bias=cfg.MODEL.HEAD.VITPOSE_DECONV_BIAS)
        else:
            raise ValueError(f'{name}-type head is not supported; only heatmap remains')

        logger.info(f'   - Head #{i+1}: {name} (# param: {num_total_parameters(head):,d})')

        heads.append(head)

    logger.info('   - ViTPose %d -> 128 -> 128, k=%d, bias=%s, LayerNorm2d + %s, init=%s',
                backbone.head_in_channels, cfg.MODEL.HEAD.VITPOSE_DECONV_KERNEL,
                cfg.MODEL.HEAD.VITPOSE_DECONV_BIAS, cfg.MODEL.HEAD.VITPOSE_ACT,
                cfg.MODEL.HEAD.VITPOSE_INIT)

    return nn.ModuleList(heads)

class SPNv2(nn.Module):
    ''' Generic ViT + heatmap network for spacecraft pose estimation.
    '''
    def __init__(self, cfg):
        super().__init__()
        logger.info(f'Creating model for {cfg.EXP_NAME} ...')

        # Build backbone
        self.backbone = _build_backbone(cfg)

        # Build task-specific heads
        self.heads      = _build_heads(cfg, self.backbone)
        self.head_names = cfg.MODEL.HEAD.NAMES

        # Which heads to compute loss?
        self.loss_h_idx = [self.head_names.index(h) for h in cfg.MODEL.HEAD.LOSS_HEADS]

        # Loss factors
        self.loss_factors = cfg.MODEL.HEAD.LOSS_FACTORS

        # Which head for inference?
        self.test_h_idx = [self.head_names.index(h) for h in cfg.TEST.HEAD]

    def forward(self, x, is_train=False, gpu=torch.device('cpu'), **targets):

        # Backbone forward pass
        x = self.backbone(x.to(gpu, non_blocking=True))

        if is_train:
            # Training - prediction heads
            loss = 0
            losses = {}
            for i, head in enumerate(self.heads):
                # --- Supervised loss if specified --- #
                if i in self.loss_h_idx:
                    if self.head_names[i] != 'heatmap':
                        raise NotImplementedError(f'{self.head_names[i]} is not implemented')
                    head_targets = {
                        k: v.to(gpu, non_blocking=True) for k, v in targets.items() \
                            if k in ['heatmap']
                    }

                    # Through i-th head
                    loss_i, loss_items = head(x, **head_targets)

                    # Append individual loss
                    loss = loss + self.loss_factors[self.loss_h_idx.index(i)] * loss_i
                    losses = {**losses, **loss_items}

            return loss, losses
        else:
            out = []
            for i in self.test_h_idx:
                out.append(self.heads[i](x))
            return out

def _check_bn_exists(module, module_name):
    """ Check if BN layers exist in a module """
    for name, m in module.named_modules():
        if isinstance(m, torch.nn.BatchNorm1d) or isinstance(m, torch.nn.BatchNorm2d):
            warnings.warn(f'GroupNorm is activated for {module_name} but found a BatchNorm layer at {name}!')

def _remap_head_indices(state_dict, src_names, dst_names):
    """Reorder `heads.<i>.*` entries by head name.

    Historical checkpoints may store several heads; the current model only has
    `[heatmap]`. A plain `load_state_dict` cannot handle the index shift.
    """
    if src_names is None:
        return state_dict

    src_names = list(src_names)
    dst_names = list(dst_names)
    if src_names == dst_names:
        return state_dict

    remapped = {}
    for key, value in state_dict.items():
        if key.startswith('heads.'):
            parts = key.split('.', 2)
            if len(parts) != 3:
                continue
            src_idx = int(parts[1])
            if src_idx >= len(src_names):
                continue
            name = src_names[src_idx]
            if name not in dst_names:
                continue
            dst_idx = dst_names.index(name)
            remapped[f'heads.{dst_idx}.{parts[2]}'] = value
        else:
            remapped[key] = value
    return remapped


def build_spnv2(cfg):
    net = SPNv2(cfg)
    logger.info('   - Total parameters: %s', format(num_total_parameters(net), ',d'))

    # Legacy switches: the ViT path has no BN, but historical configs still set them.
    if cfg.MODEL.USE_GROUPNORM_BACKBONE:
        _check_bn_exists(net.backbone, 'backbone')
    if cfg.MODEL.USE_GROUPNORM_HEADS:
        _check_bn_exists(net.heads, 'heads')

    if cfg.MODEL.PRETRAIN_FILE:
        load_dict = torch.load(cfg.MODEL.PRETRAIN_FILE, map_location='cpu')
        load_dict = _remap_head_indices(
            load_dict,
            cfg.MODEL.PRETRAIN_HEAD_NAMES,
            cfg.MODEL.HEAD.NAMES,
        )
        net.load_state_dict(load_dict, strict=cfg.MODEL.PRETRAIN_STRICT)

        logger.info(f'   - Pretrained model loaded from {cfg.MODEL.PRETRAIN_FILE}')

    return net
