'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from .heatmap_loss import LossHeatmapMSE, LossHeatmapMSEKD
from .joint_q_loss import LossHeatmapJointQ
from .rotation_projection_loss import LossHeatmapMSERotationProjection
from .cad_feedback_loss import LossCadReadout
from .segmentation_loss import LossSegmentationCE
from .middle_geometry_loss import (
    LossGeomDirectionMSE,
    LossGeomDirectionWeightedMSE,
    LossGeomDirectionGlobalMSE,
    LossGeomDirectionEdgeMSE,
    LossPairGeometryMSE,
)
from .cross_match_loss import LossCrossMatch, cross_match
from .dense_loss import DenseSurfaceLoss

# Loss registry.  `MODE=baseline` only ever asks for 'mse'; research heads may
# pick another entry, and a new method can register its own loss without
# touching the model factory.
LOSSES = {
    'mse': LossHeatmapMSE,
    'mse_kd': LossHeatmapMSEKD,
    'mse_joint_q': LossHeatmapJointQ,
    'ce': LossSegmentationCE,
    'geom_dir_mse': LossGeomDirectionMSE,
    'geom_dir_weighted_mse': LossGeomDirectionWeightedMSE,
    'geom_dir_global_mse': LossGeomDirectionGlobalMSE,
    'geom_dir_edge_mse': LossGeomDirectionEdgeMSE,
    'geom_dir_pair_geometry_mse': LossPairGeometryMSE,
    'dense_surface': DenseSurfaceLoss,
}


def register_loss(name, factory):
    if name in LOSSES:
        raise ValueError(f'duplicate loss name: {name}')
    LOSSES[name] = factory


def build_loss(name, **kwargs):
    if name not in LOSSES:
        raise ValueError(
            f'unknown loss {name!r}; available: {sorted(LOSSES)}. '
            'Register a new loss with nets.loss.register_loss.')
    return LOSSES[name](**kwargs)


__all__ = [
    'LossHeatmapMSE',
    'LossHeatmapMSEKD',
    'LossHeatmapJointQ',
    'LossHeatmapMSERotationProjection',
    'LossCadReadout',
    'LossSegmentationCE',
    'LossGeomDirectionMSE',
    'LossGeomDirectionWeightedMSE',
    'LossGeomDirectionGlobalMSE',
    'LossGeomDirectionEdgeMSE',
    'LossPairGeometryMSE',
    'LossCrossMatch',
    'cross_match',
    'DenseSurfaceLoss',
    'LOSSES',
    'register_loss',
    'build_loss',
]
