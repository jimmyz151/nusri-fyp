'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)

Head registry.

`MODE=baseline` builds exactly one `heatmap` head.  `MODE=research` may add
the training-only `geom_dir` head used by MidGeom-B / MiDGeom-H.  Only the
`heatmap` prediction is handed to the solver.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch

from .vitpose import ViTPoseHead
from .geom_direction import GeomDirectionHead

LOSS_TAGS = {
    'heatmap': 'hmap',
    'heatmap_ds': 'hmap_ds',
    'segmentation': 'segm',
    'geometry': 'geom',
    'geom_dir': 'geom_dir',
}


def head_loss_tag(name):
    return LOSS_TAGS.get(name, name)


def _head_kwargs(cfg):
    return dict(act=cfg.MODEL.HEAD.VITPOSE_ACT,
                deconv_kernel=cfg.MODEL.HEAD.VITPOSE_DECONV_KERNEL,
                deconv_bias=cfg.MODEL.HEAD.VITPOSE_DECONV_BIAS,
                init=cfg.MODEL.HEAD.VITPOSE_INIT)


def _heatmap_loss_kwargs(cfg):
    kwargs = {}
    weight = float(cfg.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT)
    if cfg.MODE == 'research' and weight != 1.0:
        num = int(cfg.DATASET.NUM_KEYPOINTS)
        if num != 11:
            raise ValueError('ATTACHMENT_LOSS_WEIGHT expects the 11-keypoint set')
        weights = [1.0] * num
        weights[8:11] = [weight] * 3
        kwargs['point_weights'] = weights
    return kwargs or None


def make_heatmap_head(in_channels, cfg, index=0):
    fuse = str(cfg.MODEL.HEAD.HEATMAP_FUSE)
    if fuse != 'none':
        raise ValueError(
            f"MODEL.HEAD.HEATMAP_FUSE {fuse!r} is retired; "
            "zznet_v2.2 keeps HEATMAP_FUSE 'none'")
    return ViTPoseHead(
        in_channels, cfg.DATASET.NUM_KEYPOINTS,
        mid_channels=128,
        target_key='heatmap',
        loss_name=cfg.MODEL.HEAD.HEATMAP_LOSS,
        loss_tag=head_loss_tag('heatmap'),
        loss_kwargs=_heatmap_loss_kwargs(cfg),
        **_head_kwargs(cfg))


def make_heatmap_ds_head(in_channels, cfg, index=0):
    return ViTPoseHead(
        in_channels, cfg.DATASET.NUM_KEYPOINTS,
        mid_channels=cfg.MODEL.HEAD.AUX_CHANNELS,
        target_key='heatmap',
        loss_name='mse',
        loss_tag=head_loss_tag('heatmap_ds'),
        **_head_kwargs(cfg))


def make_segmentation_head(in_channels, cfg, index=0):
    return ViTPoseHead(
        in_channels, cfg.MODEL.HEAD.AUX_CLASSES,
        mid_channels=cfg.MODEL.HEAD.AUX_CHANNELS,
        target_key='segmentation',
        loss_name='ce',
        loss_tag=head_loss_tag('segmentation'),
        **_head_kwargs(cfg))


def make_geometry_head(in_channels, cfg, index=0):
    return ViTPoseHead(
        in_channels, cfg.MODEL.HEAD.AUX_CLASSES,
        mid_channels=cfg.MODEL.HEAD.AUX_CHANNELS,
        target_key='geometry',
        loss_name='mse',
        loss_tag=head_loss_tag('geometry'),
        **_head_kwargs(cfg))


def make_geom_dir_head(in_channels, cfg, index=0):
    """Training-only 3D direction deep supervision."""
    if not cfg.MIDDLE_SUPERVISION.ENABLE:
        raise ValueError('geom_dir head requires MIDDLE_SUPERVISION.ENABLE True')
    feature_index = 1 + len(cfg.MODEL.BACKBONE.OUT_INDICES)
    direction_loss = str(cfg.MIDDLE_SUPERVISION.DIRECTION_LOSS)
    if direction_loss != 'gaussian_target':
        raise ValueError(
            f"DIRECTION_LOSS {direction_loss!r} is retired; "
            "zznet_v2.2 keeps 'gaussian_target'")
    supervision_mode = str(getattr(cfg.MIDDLE_SUPERVISION, 'MODE', 'single'))
    if supervision_mode not in ('single', 'multi_layer_projection'):
        raise ValueError(
            f"MIDDLE_SUPERVISION.MODE {supervision_mode!r} is retired; "
            "zznet_v2.2 keeps 'single' or 'multi_layer_projection'")
    block_indices = list(getattr(cfg.MIDDLE_SUPERVISION, 'BLOCK_INDICES', []))
    rng_state = torch.random.get_rng_state()
    try:
        return GeomDirectionHead(
            in_channels, cfg.DATASET.NUM_KEYPOINTS,
            mid_channels=cfg.MODEL.HEAD.AUX_CHANNELS,
            block_index=int(cfg.MIDDLE_SUPERVISION.BLOCK_INDEX),
            feature_index=feature_index,
            loss_name='geom_dir_mse',
            supervision_mode=supervision_mode,
            block_indices=block_indices,
            seed=int(cfg.SEED) if cfg.SEED is not None else 0,
            loss_kwargs=None,
            pair_geometry=False,
            structural_direction=False)
    finally:
        torch.random.set_rng_state(rng_state)


HEADS = {
    'heatmap': make_heatmap_head,
    'heatmap_ds': make_heatmap_ds_head,
    'segmentation': make_segmentation_head,
    'geometry': make_geometry_head,
    'geom_dir': make_geom_dir_head,
}


def register_head(name, factory):
    if name in HEADS:
        raise ValueError(f'duplicate head name: {name}')
    HEADS[name] = factory


def build_head(name, in_channels, cfg, index=0):
    if name not in HEADS:
        raise ValueError(
            f'unknown head {name!r}; available: {sorted(HEADS)}. '
            'Register a new head with nets.heads.register_head.')
    return HEADS[name](in_channels, cfg, index)


__all__ = [
    'ViTPoseHead',
    'GeomDirectionHead',
    'HEADS',
    'LOSS_TAGS',
    'head_loss_tag',
    'register_head',
    'build_head',
]
