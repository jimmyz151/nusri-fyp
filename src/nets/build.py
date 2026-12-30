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
from .consistency import ConsistencyLoss
from .loss.cad_feedback_loss import LossCadReadout
from utils.utils import num_total_parameters

logger = logging.getLogger(__name__)

# Training targets a head may consume.  The frozen baseline forwards exactly
# `heatmap`; research heads may add their own auxiliary targets.
_BASELINE_TARGETS = ('heatmap',)
_RESEARCH_TARGETS = ('heatmap', 'segmentation', 'geometry', 'teacher_heatmap',
                     'direction')
_DENSE_TARGETS = ('dense_valid', 'dense_fg', 'dense_frag', 'dense_xyz')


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
        # Dense is a separate single-head mode with its own target whitelist.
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

        if self.mode == 'dense':
            self.head_target_keys = _DENSE_TARGETS
        else:
            self.head_target_keys = _RESEARCH_TARGETS if self.use_context else _BASELINE_TARGETS
            # R / Pair-Split / Pair-Affine training losses need keypoints
            # [B,11,2]; attach it once at instance level without widening the
            # global research whitelist.  PAIR_VARIANT keeps R_ENABLE False.
            pair_variant = str(getattr(cfg.MODEL.HEAD, 'PAIR_VARIANT', 'none'))
            if (self.mode == 'research'
                    and (bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False))
                         or pair_variant in ('split', 'affine'))
                    and 'keypoints' not in self.head_target_keys):
                self.head_target_keys = tuple(self.head_target_keys) + ('keypoints',)
            # RotationProjection reads GT pose and the frozen RoI affine.
            # Keep the global research whitelist unchanged.
            if (self.mode == 'research'
                    and bool(getattr(
                        cfg.MODEL.HEAD, 'ROTATION_PROJECTION_ENABLE', False))):
                extra = []
                for key in ('keypoints', 'rotationmatrix', 'translation',
                            'roi_affine'):
                    if key not in self.head_target_keys:
                        extra.append(key)
                if extra:
                    self.head_target_keys = tuple(self.head_target_keys) + tuple(extra)
            # Pair-Direction uses an independent training label.
            if (self.mode == 'research'
                    and bool(getattr(
                        cfg.MODEL.HEAD, 'R_DIRECTION_ENABLE', False))
                    and 'pair_direction_target' not in self.head_target_keys):
                self.head_target_keys = tuple(self.head_target_keys) + (
                    'pair_direction_target',)
        # MiDGeom-CrossMatch: the main heatmap head matches features across
        # images in the batch and needs normalized crop keypoints plus GT pose.
        # Extend only this model instance; the global whitelist is unchanged.
        if (self.mode == 'research'
                and getattr(cfg, 'CROSS_MATCH', None) is not None
                and bool(getattr(cfg.CROSS_MATCH, 'ENABLE', False))):
            extra = [key for key in (
                'keypoints', 'rotationmatrix', 'translation')
                if key not in self.head_target_keys]
            if extra:
                self.head_target_keys = tuple(self.head_target_keys) + tuple(extra)
        # MiDGeom-RotationCompetition: the main head scores candidate poses
        # against the GT rotation matrix.  Extend only this model instance;
        # the global research whitelist stays unchanged.
        if (self.mode == 'research'
                and getattr(cfg, 'ROTATION_COMPETITION', None) is not None
                and bool(getattr(cfg.ROTATION_COMPETITION, 'ENABLE', False))):
            if 'rotationmatrix' not in self.head_target_keys:
                self.head_target_keys = tuple(self.head_target_keys) + (
                    'rotationmatrix',)
        # MiDGeom-CADFeedback: the readout coordinate/depth loss consumes raw
        # crop keypoints and the GT pose.  Keep the global whitelist unchanged.
        self.cad_feedback_enabled = bool(
            self.mode == 'research'
            and getattr(cfg, 'CAD_FEEDBACK', None) is not None
            and bool(getattr(cfg.CAD_FEEDBACK, 'ENABLE', False)))
        self.cad_readout_loss = None
        if self.cad_feedback_enabled:
            if getattr(self.backbone, 'cad_feedback', None) is None:
                raise RuntimeError(
                    'CAD_FEEDBACK needs the backbone CAD feedback module')
            extra = [key for key in (
                'keypoints', 'rotationmatrix', 'translation')
                if key not in self.head_target_keys]
            if extra:
                self.head_target_keys = tuple(self.head_target_keys) + tuple(extra)
            self.cad_readout_loss = LossCadReadout()
        # MiDGeom-CADReadout: the independent Block 8 readout head consumes
        # raw crop keypoints and the GT pose.  Keep the global whitelist
        # unchanged; the head is training-only and has no inference path.
        self.cad_readout_enabled = bool(
            self.mode == 'research'
            and getattr(cfg, 'CAD_READOUT', None) is not None
            and bool(getattr(cfg.CAD_READOUT, 'ENABLE', False)))
        if self.cad_readout_enabled:
            if 'cad_readout' not in self.head_names:
                raise RuntimeError(
                    "CAD_READOUT.ENABLE needs the 'cad_readout' head")
            extra = [key for key in (
                'keypoints', 'rotationmatrix', 'translation')
                if key not in self.head_target_keys]
            if extra:
                self.head_target_keys = tuple(self.head_target_keys) + tuple(extra)
        # Joint-Q and MiDGeom-Edge are the losses that read normalized crop
        # keypoints.  Extend the instance-level training whitelist once; keep
        # the global _RESEARCH_TARGETS tuple unchanged for every other head.
        if self.mode == 'research' and any(
                getattr(getattr(head, 'loss', None), 'uses_keypoints', False)
                for head in self.heads):
            if 'keypoints' not in self.head_target_keys:
                self.head_target_keys = tuple(self.head_target_keys) + ('keypoints',)

        # Training-only cross-lighting feature consistency (research mode).
        # Off by default; no parameters are added, so inference is identical.
        self.consistency = None
        self.consistency_weight = 0.0
        self.last_terms = None
        self.last_distill_terms = None
        # MiDGeom-N: keep connected per-term losses for the trainer's gradient
        # projection step.  False keeps the historical training graph identical.
        self.grad_projection = bool(
            self.mode == 'research'
            and getattr(cfg, 'MIDDLE_SUPERVISION', None) is not None
            and cfg.MIDDLE_SUPERVISION.ENABLE
            and bool(getattr(cfg.MIDDLE_SUPERVISION, 'GRAD_PROJECTION', False)))
        # Pair-T only: detached scale diagnostics.  They never change the loss.
        self.log_pair_t_scales = bool(
            self.mode == 'research'
            and bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False))
            and bool(getattr(cfg.MODEL.HEAD, 'R_WITH_MIDGEOM_H', False)))
        self.last_grad_terms = None
        if self.mode == 'research' and cfg.CONSISTENCY.ENABLE:
            self.consistency = ConsistencyLoss(cfg)
            self.consistency_weight = float(cfg.CONSISTENCY.WEIGHT)
            self.consistency_eps = float(cfg.CONSISTENCY.EPS)
        eff = getattr(cfg.TRAIN, 'EFFICIENCY', None)
        # H 的 heatmap 与 geom_dir 只读同一份标签；默认关闭，其它头走旧搬运。
        self.reuse_head_targets = bool(
            eff is not None and getattr(eff, 'REUSE_HEAD_TARGETS', False)
            and list(self.head_names) == ['heatmap', 'geom_dir']
            and list(self.loss_head_names) == ['heatmap', 'geom_dir'])
        self.efficiency_timing = bool(
            eff is not None and getattr(eff, 'TIMING', False))
        self.last_timing_events = None
        self._timing_events = None

    def dense_head(self):
        if self.mode != 'dense':
            raise RuntimeError('dense_head() is only available in MODE=dense')
        return self.heads[self.head_names.index('dense')]

    def forward(self, x, is_train=False, gpu=torch.device('cpu'), **targets):

        # Backbone + neck forward pass
        images_a = x.to(gpu, non_blocking=True)
        cad_aux = None
        if self.cad_feedback_enabled and is_train:
            backbone_features, cad_aux = self.backbone(
                images_a, return_cad_aux=True)
        else:
            backbone_features = self.backbone(images_a)
        features = self.neck(backbone_features)

        if is_train:
            # Training - prediction heads
            loss = 0
            losses = {}
            self.last_distill_terms = None
            self.last_grad_terms = None
            grad_main = None
            grad_aux = None
            context = {} if self.use_context else None
            if self.use_context:
                # MiDGeom-Detail reads the already augmented/normalized 448
                # input through the shared research context.
                context['detail_image'] = images_a
            shared_head_targets = None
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
                    if self.grad_projection:
                        head_name = self.head_names[i]
                        if head_name == 'heatmap':
                            grad_main = factor * loss_i
                        elif head_name == 'geom_dir':
                            grad_aux = factor * loss_i
                    losses = {**losses, **loss_items}
                    terms = getattr(head, 'last_loss_terms', None)
                    if terms and terms.get('gt') is not None:
                        self.last_distill_terms = {
                            'gt': factor * terms['gt'],
                            'kd': factor * terms['kd'],
                        }

            if cad_aux is not None:
                cad_targets = {
                    key: targets[key].to(gpu, non_blocking=True)
                    for key in ('keypoints', 'rotationmatrix', 'translation')
                }
                cad_module = self.backbone.cad_feedback
                use_separate = bool(getattr(
                    cad_module, 'use_separate_readout_loss', False))
                if use_separate:
                    if not bool(getattr(cad_module, 'training', False)):
                        raise RuntimeError(
                            'CAD_FEEDBACK separate readout loss requires the '
                            'CAD module in training mode with q_loss/g_loss '
                            'outputs; refusing to fall back to q/g')
                    if 'q_loss' not in cad_aux or 'g_loss' not in cad_aux:
                        raise RuntimeError(
                            'CAD_FEEDBACK separate readout loss requires '
                            'q_loss/g_loss outputs; refusing to fall back '
                            'to the feedback-path q/g')
                    readout_q, readout_g = (
                        cad_aux['q_loss'], cad_aux['g_loss'])
                else:
                    readout_q, readout_g = cad_aux['q'], cad_aux['g']
                l_read = self.cad_readout_loss(
                    readout_q, readout_g,
                    cad_targets['keypoints'],
                    cad_targets['rotationmatrix'],
                    cad_targets['translation'],
                    cad_module.mu, cad_module.rho)
                weighted_read = 0.1 * l_read
                loss = loss + weighted_read
                components = self.cad_readout_loss.last_components
                discrepancy = cad_aux['discrepancy'].detach().float()
                injection = cad_aux['injection'].detach().float()
                feature = cad_aux['feature'].detach().float()
                relative_depth = cad_aux['relative_depth'].detach().float()
                losses['cad_coord_loss'] = components['cad_coord_loss']
                losses['cad_depth_loss'] = components['cad_depth_loss']
                losses['cad_read_weighted'] = weighted_read.detach()
                losses['cad_discrepancy_rms'] = torch.sqrt(
                    discrepancy.square().mean())
                losses['cad_injection_rms'] = torch.sqrt(
                    injection.square().mean())
                losses['cad_feature_rms'] = torch.sqrt(
                    feature.square().mean())
                losses['cad_min_relative_depth'] = relative_depth.min()

            if ('pair_direction_loss' in losses
                    and 'pair_direction' in self.loss_head_names):
                dir_factor = float(
                    self.loss_factors[
                        self.loss_head_names.index('pair_direction')])
                raw_dir = losses['pair_direction_loss']
                losses['pair_direction_weighted'] = (
                    (dir_factor * raw_dir).detach()
                    if torch.is_tensor(raw_dir) else dir_factor * raw_dir)

            if (self.log_pair_t_scales and 'hmap' in losses
                    and 'geom_dir' in losses):
                # Detached analysis only: geom_weighted = 0.1 * L_geo,
                # geom_over_r = geom_weighted / max(L_R, eps).  The training
                # total remains L_R + 0.1 * L_geo from the head aggregation.
                l_r = losses['hmap']
                l_geo = losses['geom_dir']
                geo_factor = float(
                    self.loss_factors[self.loss_head_names.index('geom_dir')])
                geom_weighted = geo_factor * l_geo
                losses['geom_weighted'] = geom_weighted.detach() \
                    if torch.is_tensor(geom_weighted) else geom_weighted
                denom = torch.clamp(l_r.detach(), min=1e-12) \
                    if torch.is_tensor(l_r) else max(float(l_r), 1e-12)
                losses['geom_over_r'] = (
                    losses['geom_weighted'] / denom).detach() \
                    if torch.is_tensor(losses['geom_weighted']) \
                    else losses['geom_weighted'] / denom

            self.last_terms = None
            if self.consistency is not None:
                if 'surface' not in targets:
                    raise KeyError(
                        'CONSISTENCY.ENABLE needs the training target "surface"; '
                        'check the dataset adapter and split')
                surface = targets['surface'].to(gpu, non_blocking=True)
                images_b = self.consistency.lighting_view(images_a)
                backbone_b = self.backbone(images_b)
                cons_loss, cons_stats = self.consistency(
                    backbone_features[0], backbone_b[0], surface)
                weighted_cons = self.consistency_weight * cons_loss
                heatmap_term = loss
                loss = loss + weighted_cons
                self.last_terms = {'heatmap': heatmap_term,
                                   'consistency': weighted_cons}
                losses.update(cons_stats)
                losses['loss_cons'] = cons_loss.detach()
                losses['consist_ratio'] = (
                    weighted_cons.detach()
                    / (heatmap_term.detach() + self.consistency_eps))

            if self.grad_projection:
                if grad_main is None or grad_aux is None:
                    raise RuntimeError(
                        'MIDDLE_SUPERVISION.GRAD_PROJECTION needs connected '
                        'heatmap and geom_dir losses')
                self.last_grad_terms = {
                    'main': grad_main,      # L_main
                    'aux': grad_aux,        # already includes the 0.1 factor
                }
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
