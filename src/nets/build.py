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

from .backbones import build_backbone
from .heads     import build_head
from .necks     import build_neck
from .loss.heatmap_loss import heatmap_mse_per_view
from .loss.middle_geometry_loss import geom_direction_mse_per_view
from utils.utils import num_total_parameters

logger = logging.getLogger(__name__)

# Training targets a head may consume.  The frozen baseline forwards exactly
# `heatmap`; research heads may add their own auxiliary targets.
_BASELINE_TARGETS = ('heatmap',)
_RESEARCH_TARGETS = ('heatmap', 'segmentation', 'geometry', 'teacher_heatmap',
                     'direction')


def _build_backbone(cfg):
    """ Create the ViT backbone.

        Args:
            cfg: Object containing configuration parameters

        Returns:
            backbone: ViTPoseBackbone (DeiT III ViT-S/16 or ViT-B/16)
    """
    backbone = build_backbone(cfg)

    logger.info(f'   - Backbone: {cfg.MODEL.BACKBONE.NAME} (# param: {num_total_parameters(backbone):,d})')
    logger.info('   - ViT backbone uses LayerNorm')

    return backbone


def _build_neck(cfg, in_channels):
    neck = build_neck(cfg.MODEL.NECK.NAME, in_channels, cfg)
    logger.info('   - Neck: %s, %d -> %d (# param: %s)', cfg.MODEL.NECK.NAME,
                in_channels, neck.out_channels,
                format(num_total_parameters(neck), ',d'))
    return neck


def _build_heads(cfg, in_channels):
    """ Build every configured head through the head registry.

    `MODE=baseline` has a single `heatmap` head.  `MODE=research` may list
    auxiliary heads; only `heatmap` output is handed to the solver.
    """
    heads   = []

    for i, name in enumerate(cfg.MODEL.HEAD.NAMES):
        head = build_head(name, in_channels, cfg, i)
        logger.info(f'   - Head #{i+1}: {name} (# param: {num_total_parameters(head):,d})')
        heads.append(head)

    if cfg.MODEL.HEAD.NAMES == ['heatmap']:
        logger.info('   - ViTPose %d -> 128 -> 128, k=%d, bias=%s, LayerNorm2d + %s, init=%s',
                    in_channels, cfg.MODEL.HEAD.VITPOSE_DECONV_KERNEL,
                    cfg.MODEL.HEAD.VITPOSE_DECONV_BIAS, cfg.MODEL.HEAD.VITPOSE_ACT,
                    cfg.MODEL.HEAD.VITPOSE_INIT)
    else:
        logger.info('   - Heads: %s (decode input stays the 11 heatmaps)',
                    cfg.MODEL.HEAD.NAMES)

    return nn.ModuleList(heads)


class SPNv2(nn.Module):
    ''' Generic ViT + heatmap network for spacecraft pose estimation.
    '''
    def __init__(self, cfg):
        super().__init__()
        logger.info(f'Creating model for {cfg.EXP_NAME} ...')

        self.mode = cfg.MODE
        # Baseline keeps the original single-head forward path; research runs
        # share a mutable context so a head may read another head's prediction
        # (predicted region features) during both training and inference.
        self.use_context = self.mode == 'research'

        # Build backbone and optional neck
        self.backbone = _build_backbone(cfg)
        self.neck     = _build_neck(cfg, self.backbone.head_in_channels)

        # Build task-specific heads
        self.heads      = _build_heads(cfg, self.neck.out_channels)
        self.head_names = list(cfg.MODEL.HEAD.NAMES)
        self.loss_head_names = list(cfg.MODEL.HEAD.LOSS_HEADS)

        # Which heads to compute loss?
        self.loss_h_idx = [self.head_names.index(h) for h in cfg.MODEL.HEAD.LOSS_HEADS]

        # Loss factors
        self.loss_factors = cfg.MODEL.HEAD.LOSS_FACTORS

        # Which head for inference?
        self.test_h_names = list(cfg.TEST.HEAD)
        self.test_h_idx = [self.head_names.index(h) for h in self.test_h_names]

        self.head_target_keys = _RESEARCH_TARGETS if self.use_context else _BASELINE_TARGETS
        self.consistency = None
        self.consistency_weight = 0.0
        self.last_terms = None
        self.last_distill_terms = None
        self.grad_projection = False
        self.last_grad_terms = None
        eff = getattr(cfg.TRAIN, 'EFFICIENCY', None)
        # H 的 heatmap 与 geom_dir 只读同一份标签；默认关闭，其它头走旧搬运。
        self.reuse_head_targets = bool(
            eff is not None and getattr(eff, 'REUSE_HEAD_TARGETS', False)
            and list(self.head_names) == ['heatmap', 'geom_dir']
            and list(self.loss_head_names) == ['heatmap', 'geom_dir'])
        self.efficiency_timing = bool(
            eff is not None and getattr(eff, 'TIMING', False))
        # CoarseAux 只改 geom_dir 训练标签映射；默认 False 走原 H 路径。
        self.coarse_aux = bool(
            getattr(cfg.MIDDLE_SUPERVISION, 'COARSE_AUX', False))
        if self.coarse_aux and self.reuse_head_targets:
            raise ValueError(
                'MIDDLE_SUPERVISION.COARSE_AUX cannot be stacked with '
                'TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS')
        self.last_timing_events = None
        self._timing_events = None

    def forward(self, x, is_train=False, gpu=torch.device('cpu'), **targets):

        # Backbone + neck forward pass
        images_a = x.to(gpu, non_blocking=True)
        backbone_features = self.backbone(images_a)
        features = self.neck(backbone_features)

        if is_train:
            return_per_view = bool(targets.pop('return_per_view', False))
            if return_per_view:
                return self._forward_train_per_view(
                    images_a, features, gpu, targets)
            # Training - prediction heads
            loss = 0
            losses = {}
            self.last_distill_terms = None
            self.last_grad_terms = None
            context = {} if self.use_context else None
            if self.use_context:
                context['detail_image'] = images_a
            shared_head_targets = None
            if self.coarse_aux:
                missing = [name for name in (
                    'heatmap', 'geom_heatmap', 'direction')
                    if name not in targets]
                if missing:
                    raise KeyError(
                        'COARSE_AUX training requires heatmap, '
                        'geom_heatmap and direction targets; '
                        f'missing {missing}')
            timing_events = None
            if self.efficiency_timing and gpu.type == 'cuda':
                if self._timing_events is None:
                    self._timing_events = {
                        'label_start': torch.cuda.Event(enable_timing=True),
                        'label_end': torch.cuda.Event(enable_timing=True),
                        'forward_end': torch.cuda.Event(enable_timing=True),
                    }
                timing_events = self._timing_events
                timing_events['label_end_recorded'] = False
                timing_events['label_start'].record()
            for i, head in enumerate(self.heads):
                # --- Supervised loss if specified --- #
                if i in self.loss_h_idx:
                    if self.reuse_head_targets:
                        if shared_head_targets is None:
                            shared_head_targets = {
                                k: v.to(gpu, non_blocking=True)
                                for k, v in targets.items()
                                if k in self.head_target_keys
                            }
                        head_targets = shared_head_targets
                    elif self.coarse_aux and self.head_names[i] == 'geom_dir':
                        head_targets = {
                            'heatmap': targets['geom_heatmap'].to(
                                gpu, non_blocking=True),
                            'direction': targets['direction'].to(
                                gpu, non_blocking=True),
                        }
                    else:
                        head_targets = {
                            k: v.to(gpu, non_blocking=True) for k, v in targets.items() \
                                if k in self.head_target_keys
                        }
                    if timing_events is not None and 'label_end_recorded' not in timing_events:
                        timing_events['label_end'].record()
                        timing_events['label_end_recorded'] = True

                    # Through i-th head
                    if self.use_context:
                        loss_i, loss_items = head(features, context=context,
                                                  **head_targets)
                    else:
                        loss_i, loss_items = head(features, **head_targets)

                    # Append individual loss
                    factor = self.loss_factors[self.loss_h_idx.index(i)]
                    loss = loss + factor * loss_i
                    losses = {**losses, **loss_items}
                    terms = getattr(head, 'last_loss_terms', None)
                    if terms and terms.get('gt') is not None:
                        self.last_distill_terms = {
                            'gt': factor * terms['gt'],
                            'kd': factor * terms['kd'],
                        }

            self.last_terms = None
            if timing_events is not None:
                if not timing_events.get('label_end_recorded'):
                    timing_events['label_end'].record()
                timing_events['forward_end'].record()
                self.last_timing_events = timing_events
            else:
                self.last_timing_events = None
            shared_head_targets = None
            return loss, losses
        else:
            self.last_grad_terms = None
            if self.use_context:
                # Research: run every non-training-only head so an internal
                # head can feed the heatmap head; return only the solver input
                # (the 11 heatmaps).  Training-only auxiliary heads are skipped
                # so they never execute or add inference cost.
                context = {'features': features, 'detail_image': images_a}
                outputs = {}
                for i, head in enumerate(self.heads):
                    if getattr(head, 'training_only', False):
                        continue
                    out = head(features, context=context)
                    outputs[self.head_names[i]] = out
                    context[self.head_names[i]] = out
                missing = [name for name in self.test_h_names if name not in outputs]
                if missing:
                    raise RuntimeError(
                        f'Inference heads missing (training-only?): {missing}')
                return [outputs[name] for name in self.test_h_names]

            out = []
            for i in self.test_h_idx:
                out.append(self.heads[i](features))
            return out

    def _forward_train_per_view(self, images_a, features, gpu, targets):
        """Decode once and return unreduced per-view heatmap / geometry losses."""
        if 'heatmap' not in targets or 'direction' not in targets:
            raise KeyError(
                'per-view training requires heatmap and direction targets')
        heatmap_gt = targets['heatmap'].to(gpu, non_blocking=True)
        direction_gt = targets['direction'].to(gpu, non_blocking=True)
        context = {'detail_image': images_a} if self.use_context else None
        preds = {}
        for i, head in enumerate(self.heads):
            name = self.head_names[i]
            if name not in self.loss_head_names:
                continue
            if self.use_context:
                preds[name] = head(features, context=context)
            else:
                preds[name] = head(features)
        if 'heatmap' not in preds or 'geom_dir' not in preds:
            raise RuntimeError(
                'per-view training expects heatmap and geom_dir heads')
        device_type = heatmap_gt.device.type if heatmap_gt.is_cuda else 'cpu'
        with torch.amp.autocast(device_type=device_type, enabled=False):
            hmap = heatmap_mse_per_view(preds['heatmap'], heatmap_gt)
            geom_pos, geom_ori, geom = geom_direction_mse_per_view(
                preds['geom_dir'], heatmap_gt, direction_gt,
                num_keypoints=int(heatmap_gt.shape[1]))
        losses = {
            'per_view_hmap': hmap,
            'per_view_geom': geom,
            'per_view_geom_pos': geom_pos,
            'per_view_geom_ori': geom_ori,
        }
        # Placeholder scalar keeps the historical (loss, items) signature.
        return hmap.mean() + geom.mean(), losses

    def strip_training_only_heads(self):
        """Remove training-only heads for deployment/inference cost accounting.

        The returned model keeps the original backbone, neck and inference
        heads; its state_dict keys match the corresponding baseline model.
        Call this only on a loaded/eval model, not for further training.
        """
        keep = [i for i, head in enumerate(self.heads)
                if not getattr(head, 'training_only', False)]
        if len(keep) == len(self.heads):
            return self
        self.heads = nn.ModuleList([self.heads[i] for i in keep])
        self.head_names = [self.head_names[i] for i in keep]
        self.test_h_idx = [self.head_names.index(name) for name in self.test_h_names]
        kept_loss = [(name, factor) for name, factor in zip(
            self.loss_head_names, self.loss_factors) if name in self.head_names]
        self.loss_head_names = [name for name, _ in kept_loss]
        self.loss_factors = [factor for _, factor in kept_loss]
        self.loss_h_idx = [self.head_names.index(name)
                           for name in self.loss_head_names]
        return self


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
        # Accept a raw state dict or a training checkpoint written by
        # utils.checkpoints.save_checkpoint.
        if isinstance(load_dict, dict) and 'state_dict' in load_dict:
            load_dict = load_dict['state_dict']
        load_dict = _remap_head_indices(
            load_dict,
            cfg.MODEL.PRETRAIN_HEAD_NAMES,
            cfg.MODEL.HEAD.NAMES,
        )
        net.load_state_dict(load_dict, strict=cfg.MODEL.PRETRAIN_STRICT)

        logger.info(f'   - Pretrained model loaded from {cfg.MODEL.PRETRAIN_FILE}')

    return net
