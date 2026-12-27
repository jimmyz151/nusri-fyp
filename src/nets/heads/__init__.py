'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)

Head registry.

`MODE=baseline` builds exactly one `heatmap` head.  `MODE=research` may add
auxiliary heads; the model factory calls `build_head(name, in_channels, cfg, i)`.
Every head returns `(loss, {tag: loss})` in training and its prediction in
inference.  Only the `heatmap` prediction is ever handed to the solver.

A new auxiliary task is added by writing the head and calling
`register_head(name, factory)`.  The factory signature is
`factory(in_channels, cfg, index) -> nn.Module` with `forward(features,
context=None, **targets)`.  Research heads run in `MODEL.HEAD.NAMES` order and
share one mutable `context`, so a head that consumes another head's prediction
(predicted region features) must be listed after the head that produces it.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os

import torch

from .vitpose import ViTPoseHead
from .vitpose_cross_match import ViTPoseCrossMatchHead
from .vitpose_rotation_competition import ViTPoseRotationCompetitionHead
from .vitpose_fuse import ViTPoseMDFuseHead, ViTPoseMSFuseHead, ViTPoseMSFuse2Head
from .vitpose_detail import ViTPoseDetailHead
from .vitpose_pair_r import ViTPosePairRHead
from .pair_transport import PairMidpointBranch
from .vitpose_pair_residual import ViTPosePairResidualHead
from .vitpose_pair_structured import ViTPosePairHead, PairSplitHead, PairAffineHead
from .geom_direction import GeomDirectionHead
from .cad_readout import CadReadoutHead
from ..layers.cad_feedback import CAD_READOUT_BLOCK_INDEX
from .pair_direction import PairDirectionHead
from .pair_midpoint import PairMidpointHead
from .dense import DenseSurfaceHead

# Log tag per head.  `heatmap` stays `hmap` so the frozen baseline scalars and
# the TensorBoard key set do not move.
LOSS_TAGS = {
    'heatmap': 'hmap',
    'heatmap_ds': 'hmap_ds',
    'segmentation': 'segm',
    'geometry': 'geom',
    'geom_dir': 'geom_dir',
    'cad_readout': 'cad_readout',
    'pair_direction': 'pair_direction',
    'pair_midpoint': 'pair_midpoint',
    'dense': 'dense',
}


def head_loss_tag(name):
    return LOSS_TAGS.get(name, name)


def _head_kwargs(cfg):
    return dict(act=cfg.MODEL.HEAD.VITPOSE_ACT,
                deconv_kernel=cfg.MODEL.HEAD.VITPOSE_DECONV_KERNEL,
                deconv_bias=cfg.MODEL.HEAD.VITPOSE_DECONV_BIAS,
                init=cfg.MODEL.HEAD.VITPOSE_INIT)


def _heatmap_loss_kwargs(cfg):
    # 附件点重加权只作用于热图 MSE；其余点权重为 1，整体尺度保持不变。
    kwargs = {}
    weight = float(cfg.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT)
    if cfg.MODE == 'research' and weight != 1.0:
        num = int(cfg.DATASET.NUM_KEYPOINTS)
        if num != 11:
            raise ValueError('ATTACHMENT_LOSS_WEIGHT expects the 11-keypoint set')
        weights = [1.0] * num
        weights[8:11] = [weight] * 3
        kwargs['point_weights'] = weights
    if (cfg.MODE == 'research'
            and str(cfg.MODEL.HEAD.HEATMAP_LOSS) == 'mse_kd'):
        kwargs['lambda_kd'] = float(cfg.DISTILL.LAMBDA)
    if (cfg.MODE == 'research'
            and str(cfg.MODEL.HEAD.HEATMAP_LOSS) == 'mse_joint_q'):
        kwargs['sigma'] = float(cfg.DATASET.SIGMA)
        kwargs['input_size'] = [float(v) for v in cfg.DATASET.INPUT_SIZE]
        kwargs['q_margin'] = float(cfg.MODEL.HEAD.Q_MARGIN)
        kwargs['q_radius_sigma'] = float(cfg.MODEL.HEAD.Q_RADIUS_SIGMA)
        kwargs['q_weight'] = float(cfg.MODEL.HEAD.Q_WEIGHT)
    return kwargs or None


def make_heatmap_head(in_channels, cfg, index=0):
    fuse = str(cfg.MODEL.HEAD.HEATMAP_FUSE)
    head_cls = {
        'none': ViTPoseHead,
        'mdfuse': ViTPoseMDFuseHead,
        'msfuse': ViTPoseMSFuseHead,
        'msfuse2': ViTPoseMSFuse2Head,
    }.get(fuse)
    if head_cls is None:
        raise ValueError(f'Unsupported MODEL.HEAD.HEATMAP_FUSE: {fuse}')
    cross_match_enable = bool(
        getattr(cfg, 'CROSS_MATCH', None) is not None
        and getattr(cfg.CROSS_MATCH, 'ENABLE', False))
    if cross_match_enable:
        if cfg.MODE != 'research':
            raise ValueError('CROSS_MATCH.ENABLE requires MODE research')
        if fuse != 'none':
            raise ValueError("CROSS_MATCH.ENABLE requires HEATMAP_FUSE 'none'")
        if str(cfg.MODEL.HEAD.HEATMAP_LOSS) != 'mse':
            raise ValueError("CROSS_MATCH.ENABLE keeps HEATMAP_LOSS 'mse'")
        if (str(getattr(cfg.MODEL.HEAD, 'PAIR_VARIANT', 'none')) != 'none'
                or bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'PAIR_RESIDUAL', False))
                or bool(getattr(cfg.MODEL.HEAD, 'DETAIL_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD,
                                'ROTATION_PROJECTION_ENABLE', False))):
            raise ValueError(
                'CROSS_MATCH.ENABLE requires the original ViTPose main head '
                'and cannot be stacked with other head variants')
    pair_variant = str(getattr(cfg.MODEL.HEAD, 'PAIR_VARIANT', 'none'))
    detail_enable = bool(getattr(cfg.MODEL.HEAD, 'DETAIL_ENABLE', False))
    rotation_competition_enable = bool(
        getattr(cfg, 'ROTATION_COMPETITION', None) is not None
        and getattr(cfg.ROTATION_COMPETITION, 'ENABLE', False))
    if rotation_competition_enable:
        if cross_match_enable:
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE cannot be stacked with '
                'CROSS_MATCH.ENABLE')
        if cfg.MODE != 'research':
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE requires MODE research')
        if fuse != 'none':
            raise ValueError(
                "ROTATION_COMPETITION.ENABLE requires HEATMAP_FUSE 'none'")
        if str(cfg.MODEL.HEAD.HEATMAP_LOSS) != 'mse':
            raise ValueError(
                "ROTATION_COMPETITION.ENABLE keeps HEATMAP_LOSS 'mse'")
        if (pair_variant != 'none'
                or detail_enable
                or bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'PAIR_RESIDUAL', False))
                or bool(getattr(cfg.MODEL.HEAD,
                                'ROTATION_PROJECTION_ENABLE', False))):
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE requires the original ViTPose '
                'main head and cannot be stacked with other head variants')
    if detail_enable:
        if cfg.MODE != 'research':
            raise ValueError('MODEL.HEAD.DETAIL_ENABLE requires MODE research')
        if fuse != 'none':
            raise ValueError("DETAIL_ENABLE requires HEATMAP_FUSE 'none'")
        if pair_variant != 'none':
            raise ValueError('DETAIL_ENABLE cannot be stacked with PAIR_VARIANT')
        if bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False)):
            raise ValueError('DETAIL_ENABLE cannot be stacked with R_ENABLE')
        if bool(getattr(cfg.MODEL.HEAD, 'PAIR_RESIDUAL', False)):
            raise ValueError('DETAIL_ENABLE cannot be stacked with PAIR_RESIDUAL')
        if bool(getattr(cfg.MODEL.HEAD, 'ROTATION_PROJECTION_ENABLE', False)):
            raise ValueError(
                'DETAIL_ENABLE cannot be stacked with ROTATION_PROJECTION_ENABLE')
        if cfg.MODEL.HEAD.HEATMAP_LOSS != 'mse':
            raise ValueError("DETAIL_ENABLE keeps HEATMAP_LOSS 'mse'")
        if head_cls is not ViTPoseHead:
            raise ValueError('DETAIL_ENABLE requires the original ViTPose head')
        head_cls = ViTPoseDetailHead
    if pair_variant not in ('none', 'split', 'affine'):
        raise ValueError(
            "MODEL.HEAD.PAIR_VARIANT must be 'none', 'split' or 'affine'")
    if pair_variant != 'none':
        if cfg.MODE != 'research':
            raise ValueError('PAIR_VARIANT split/affine requires MODE research')
        if bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False)):
            raise ValueError('PAIR_VARIANT cannot be stacked with R_ENABLE')
        if fuse != 'none':
            raise ValueError("PAIR_VARIANT requires HEATMAP_FUSE 'none'")
        if cfg.MODEL.HEAD.HEATMAP_LOSS != 'mse':
            raise ValueError("PAIR_VARIANT keeps HEATMAP_LOSS 'mse'")
        return ViTPosePairHead(
            in_channels, cfg.DATASET.NUM_KEYPOINTS,
            variant=pair_variant,
            mid_channels=128,
            target_key='heatmap',
            loss_name='mse',
            loss_tag=head_loss_tag('heatmap'),
            loss_kwargs=None,
            pair_weight=float(cfg.MODEL.HEAD.R_PAIR_WEIGHT),
            assign_weight=float(cfg.MODEL.HEAD.R_ASSIGN_WEIGHT),
            **_head_kwargs(cfg))
    if bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False)):
        if cfg.MODE != 'research':
            raise ValueError('R_ENABLE requires MODE research')
        if fuse != 'none':
            raise ValueError("R_ENABLE requires HEATMAP_FUSE 'none'")
        if cfg.MODEL.HEAD.HEATMAP_LOSS != 'mse':
            raise ValueError("R_ENABLE keeps HEATMAP_LOSS 'mse'")
        return ViTPosePairRHead(
            in_channels, cfg.DATASET.NUM_KEYPOINTS,
            mid_channels=128,
            target_key='heatmap',
            loss_name='mse',
            loss_tag=head_loss_tag('heatmap'),
            loss_kwargs=None,
            pair_weight=float(cfg.MODEL.HEAD.R_PAIR_WEIGHT),
            assign_weight=float(cfg.MODEL.HEAD.R_ASSIGN_WEIGHT),
            context_dim=int(cfg.MODEL.HEAD.R_CONTEXT_DIM),
            dynamic_position=bool(getattr(
                cfg.MODEL.HEAD, 'R_DYNAMIC_POSITION', False)),
            direction_enable=bool(getattr(
                cfg.MODEL.HEAD, 'R_DIRECTION_ENABLE', False)),
            transport_enable=bool(getattr(
                cfg.MODEL.HEAD, 'R_TRANSPORT_ENABLE', False)),
            transport_weight=float(getattr(
                cfg.MODEL.HEAD, 'R_TRANSPORT_WEIGHT', 0.25)),
            midpoint_weight=float(getattr(
                cfg.MODEL.HEAD, 'R_MIDPOINT_WEIGHT', 0.10)),
            midpoint_sigma=float(getattr(
                cfg.MODEL.HEAD, 'R_MIDPOINT_SIGMA', 1.0)),
            complement_enable=bool(getattr(
                cfg.MODEL.HEAD, 'R_COMPLEMENT_ENABLE', False)),
            midpoint_only=bool(getattr(
                cfg.MODEL.HEAD, 'R_MIDPOINT_ONLY', False)),
            **_head_kwargs(cfg))
    if bool(getattr(cfg.MODEL.HEAD, 'PAIR_RESIDUAL', False)):
        if cfg.MODE != 'research':
            raise ValueError('PAIR_RESIDUAL requires MODE research')
        if bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False)):
            raise ValueError('PAIR_RESIDUAL cannot be stacked with R_ENABLE')
        if pair_variant != 'none':
            raise ValueError('PAIR_RESIDUAL cannot be stacked with PAIR_VARIANT')
        if fuse != 'none':
            raise ValueError("PAIR_RESIDUAL requires HEATMAP_FUSE 'none'")
        if cfg.MODEL.HEAD.HEATMAP_LOSS != 'mse':
            raise ValueError("PAIR_RESIDUAL keeps HEATMAP_LOSS 'mse'")
        return ViTPosePairResidualHead(
            in_channels, cfg.DATASET.NUM_KEYPOINTS,
            mid_channels=128,
            target_key='heatmap',
            loss_name='mse',
            loss_tag=head_loss_tag('heatmap'),
            loss_kwargs=None,
            context_dim=int(cfg.MODEL.HEAD.R_CONTEXT_DIM),
            **_head_kwargs(cfg))
    if cross_match_enable:
        head = ViTPoseCrossMatchHead(
            in_channels, cfg.DATASET.NUM_KEYPOINTS,
            mid_channels=128,
            target_key='heatmap',
            loss_name=cfg.MODEL.HEAD.HEATMAP_LOSS,
            loss_tag=head_loss_tag('heatmap'),
            loss_kwargs=_heatmap_loss_kwargs(cfg),
            match_temperature=float(cfg.CROSS_MATCH.TEMPERATURE),
            match_weight=float(cfg.CROSS_MATCH.WEIGHT),
            match_input_size=tuple(float(v) for v in cfg.DATASET.INPUT_SIZE),
            **_head_kwargs(cfg))
    elif rotation_competition_enable:
        seed = int(cfg.SEED) if cfg.SEED is not None else 0
        head = ViTPoseRotationCompetitionHead(
            in_channels, cfg.DATASET.NUM_KEYPOINTS,
            mid_channels=128,
            target_key='heatmap',
            loss_name=cfg.MODEL.HEAD.HEATMAP_LOSS,
            loss_tag=head_loss_tag('heatmap'),
            loss_kwargs=_heatmap_loss_kwargs(cfg),
            seed=seed,
            temperature=float(cfg.ROTATION_COMPETITION.TEMPERATURE),
            rotation_weight=float(cfg.ROTATION_COMPETITION.WEIGHT),
            **_head_kwargs(cfg))
    else:
        head = head_cls(
            in_channels, cfg.DATASET.NUM_KEYPOINTS,
            mid_channels=128,
            target_key='heatmap',
            loss_name=cfg.MODEL.HEAD.HEATMAP_LOSS,
            loss_tag=head_loss_tag('heatmap'),
            loss_kwargs=_heatmap_loss_kwargs(cfg),
            **_head_kwargs(cfg))
    if bool(getattr(cfg.MODEL.HEAD, 'ROTATION_PROJECTION_ENABLE', False)):
        if cfg.MODE != 'research':
            raise ValueError(
                'ROTATION_PROJECTION_ENABLE requires MODE research')
        if fuse != 'none':
            raise ValueError(
                "ROTATION_PROJECTION_ENABLE requires HEATMAP_FUSE 'none'")
        if cfg.MODEL.HEAD.HEATMAP_LOSS != 'mse':
            raise ValueError(
                "ROTATION_PROJECTION_ENABLE keeps HEATMAP_LOSS 'mse'")
        from ..loss.rotation_projection_loss import (
            LossHeatmapMSERotationProjection,
            load_rotation_projection_geometry,
        )
        geometry = load_rotation_projection_geometry(cfg)
        heatmap_size = [
            int(s / cfg.DATASET.OUTPUT_SIZE[0]) for s in cfg.DATASET.INPUT_SIZE]
        head.loss = LossHeatmapMSERotationProjection(
            weight=float(cfg.MODEL.HEAD.ROTATION_PROJECTION_WEIGHT),
            sigma=float(cfg.DATASET.SIGMA),
            input_size=[float(v) for v in cfg.DATASET.INPUT_SIZE],
            heatmap_size=heatmap_size,
            keypoints_3d=geometry['keypoints_3d'],
            camera_matrix=geometry['camera_matrix'],
            dist_coeffs=geometry['dist_coeffs'],
        )
    return head


def make_heatmap_ds_head(in_channels, cfg, index=0):
    """Deep-supervision heatmap head: extra head, same 11-keypoint target."""
    return ViTPoseHead(
        in_channels, cfg.DATASET.NUM_KEYPOINTS,
        mid_channels=cfg.MODEL.HEAD.AUX_CHANNELS,
        target_key='heatmap',
        loss_name='mse',
        loss_tag=head_loss_tag('heatmap_ds'),
        **_head_kwargs(cfg))


def make_segmentation_head(in_channels, cfg, index=0):
    """Auxiliary segmentation map; needs a `segmentation` training target."""
    return ViTPoseHead(
        in_channels, cfg.MODEL.HEAD.AUX_CLASSES,
        mid_channels=cfg.MODEL.HEAD.AUX_CHANNELS,
        target_key='segmentation',
        loss_name='ce',
        loss_tag=head_loss_tag('segmentation'),
        **_head_kwargs(cfg))


def make_geometry_head(in_channels, cfg, index=0):
    """Auxiliary geometry map; needs a `geometry` training target."""
    return ViTPoseHead(
        in_channels, cfg.MODEL.HEAD.AUX_CLASSES,
        mid_channels=cfg.MODEL.HEAD.AUX_CHANNELS,
        target_key='geometry',
        loss_name='mse',
        loss_tag=head_loss_tag('geometry'),
        **_head_kwargs(cfg))


def make_geom_dir_head(in_channels, cfg, index=0):
    """Training-only 3D direction deep supervision (P6 probe)."""
    if not cfg.MIDDLE_SUPERVISION.ENABLE:
        raise ValueError('geom_dir head requires MIDDLE_SUPERVISION.ENABLE True')
    feature_index = 1 + len(cfg.MODEL.BACKBONE.OUT_INDICES)
    direction_loss = str(cfg.MIDDLE_SUPERVISION.DIRECTION_LOSS)
    loss_names = {
        'gaussian_target': 'geom_dir_mse',
        'spatially_weighted': 'geom_dir_weighted_mse',
        'gaussian_target_global': 'geom_dir_global_mse',
        'edge_extended': 'geom_dir_edge_mse',
        'pair_geometry': 'geom_dir_pair_geometry_mse',
    }
    if direction_loss not in loss_names:
        raise ValueError(
            f"unknown MIDDLE_SUPERVISION.DIRECTION_LOSS: {direction_loss!r}")
    supervision_mode = str(getattr(cfg.MIDDLE_SUPERVISION, 'MODE', 'single'))
    block_indices = list(getattr(cfg.MIDDLE_SUPERVISION, 'BLOCK_INDICES', []))
    structural_direction = bool(getattr(
        cfg.MIDDLE_SUPERVISION, 'STRUCTURAL_DIRECTION', False))
    if (structural_direction
            and (direction_loss != 'gaussian_target'
                 or supervision_mode != 'multi_layer_projection')):
        raise ValueError(
            'STRUCTURAL_DIRECTION requires multi_layer_projection with '
            "DIRECTION_LOSS 'gaussian_target'")
    loss_kwargs = None
    if direction_loss == 'edge_extended':
        # Edge-extended targets reuse the main-task UDP mapping and sigma.
        loss_kwargs = {
            'sigma': float(cfg.DATASET.SIGMA),
            'input_size': [float(v) for v in cfg.DATASET.INPUT_SIZE],
            'udp': bool(cfg.DATASET.UDP),
            'reflect_keypoints': bool(cfg.DATASET.ROI.REFLECT_KEYPOINTS),
        }
    # Preserve the global CPU RNG state: constructing the extra head must not
    # change the DataLoader shuffle / augmentation stream relative to v1.9.
    rng_state = torch.random.get_rng_state()
    try:
        return GeomDirectionHead(
            in_channels, cfg.DATASET.NUM_KEYPOINTS,
            mid_channels=cfg.MODEL.HEAD.AUX_CHANNELS,
            block_index=int(cfg.MIDDLE_SUPERVISION.BLOCK_INDEX),
            feature_index=feature_index,
            loss_name=loss_names[direction_loss],
            supervision_mode=supervision_mode,
            block_indices=block_indices,
            seed=int(cfg.SEED) if cfg.SEED is not None else 0,
            loss_kwargs=loss_kwargs,
            pair_geometry=(direction_loss == 'pair_geometry'),
            structural_direction=structural_direction)
    finally:
        torch.random.set_rng_state(rng_state)


def make_cad_readout_head(in_channels, cfg, index=0):
    """Training-only Block 8 CAD geometry readout auxiliary head."""
    del index
    cad = getattr(cfg, 'CAD_READOUT', None)
    if cad is None or not bool(getattr(cad, 'ENABLE', False)):
        raise ValueError(
            "head 'cad_readout' requires CAD_READOUT.ENABLE True")
    feature_index = 1 + len(cfg.MODEL.BACKBONE.OUT_INDICES)
    keypoints_path = str(cfg.DATASET.KEYPOINTS)
    if not os.path.isabs(keypoints_path):
        keypoints_path = os.path.join(cfg.ROOT, keypoints_path)
    loss_weight = 0.1
    if 'cad_readout' in cfg.MODEL.HEAD.LOSS_HEADS:
        idx = list(cfg.MODEL.HEAD.LOSS_HEADS).index('cad_readout')
        loss_weight = float(cfg.MODEL.HEAD.LOSS_FACTORS[idx])
    # Preserve the global CPU RNG state: construction of the aux head must not
    # change shared backbone/head initialisation or data/augmentation streams.
    rng_state = torch.random.get_rng_state()
    try:
        return CadReadoutHead(
            in_channels, cfg.DATASET.NUM_KEYPOINTS,
            keypoints_path=keypoints_path,
            feature_index=feature_index,
            block_index=CAD_READOUT_BLOCK_INDEX,
            seed=int(cfg.SEED) if cfg.SEED is not None else 0,
            loss_weight=loss_weight)
    finally:
        torch.random.set_rng_state(rng_state)


def make_pair_direction_head(in_channels, cfg, index=0):
    """Training-only Pair-Direction head on the original Pair-R identity U."""
    del in_channels, index
    if not bool(getattr(cfg.MODEL.HEAD, 'R_DIRECTION_ENABLE', False)):
        raise ValueError(
            "head 'pair_direction' requires MODEL.HEAD.R_DIRECTION_ENABLE True")
    if not bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False)):
        raise ValueError("head 'pair_direction' requires MODEL.HEAD.R_ENABLE True")
    rng_state = torch.random.get_rng_state()
    try:
        return PairDirectionHead(
            context_dim=int(cfg.MODEL.HEAD.R_CONTEXT_DIM))
    finally:
        torch.random.set_rng_state(rng_state)


def make_pair_midpoint_head(in_channels, cfg, index=0):
    """Training-only Pair-Midpoint head on the original Pair-R feature F."""
    del in_channels, index
    if not bool(getattr(cfg.MODEL.HEAD, 'R_MIDPOINT_ONLY', False)):
        raise ValueError(
            "head 'pair_midpoint' requires MODEL.HEAD.R_MIDPOINT_ONLY True")
    if not bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False)):
        raise ValueError("head 'pair_midpoint' requires MODEL.HEAD.R_ENABLE True")
    # Preserve the CPU RNG state so the shared backbone / Pair-R modules are
    # initialized identically to the parent recipe.
    rng_state = torch.random.get_rng_state()
    try:
        return PairMidpointHead(
            midpoint_weight=float(cfg.MODEL.HEAD.R_MIDPOINT_WEIGHT),
            midpoint_sigma=float(cfg.MODEL.HEAD.R_MIDPOINT_SIGMA))
    finally:
        torch.random.set_rng_state(rng_state)


def make_dense_head(in_channels, cfg, index=0):
    """Dense P surface-fragment head (MODE=dense only)."""
    if cfg.MODE != 'dense':
        raise ValueError("head 'dense' requires MODE=dense")
    return DenseSurfaceHead(in_channels, cfg, index)


HEADS = {
    'heatmap': make_heatmap_head,
    'heatmap_ds': make_heatmap_ds_head,
    'segmentation': make_segmentation_head,
    'geometry': make_geometry_head,
    'geom_dir': make_geom_dir_head,
    'cad_readout': make_cad_readout_head,
    'pair_direction': make_pair_direction_head,
    'pair_midpoint': make_pair_midpoint_head,
    'dense': make_dense_head,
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
    'ViTPoseCrossMatchHead',
    'ViTPoseRotationCompetitionHead',
    'ViTPoseMDFuseHead',
    'ViTPoseMSFuseHead',
    'ViTPoseMSFuse2Head',
    'ViTPoseDetailHead',
    'ViTPosePairRHead',
    'PairMidpointBranch',
    'ViTPosePairResidualHead',
    'ViTPosePairHead',
    'PairSplitHead',
    'PairAffineHead',
    'GeomDirectionHead',
    'CadReadoutHead',
    'PairDirectionHead',
    'PairMidpointHead',
    'DenseSurfaceHead',
    'HEADS',
    'LOSS_TAGS',
    'head_loss_tag',
    'register_head',
    'build_head',
]
