'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from .heatmap_loss import LossHeatmapMSE, LossHeatmapMSEKD, heatmap_mse_per_view
from .segmentation_loss import LossSegmentationCE
from .middle_geometry_loss import LossGeomDirectionMSE, geom_direction_mse_per_view

LOSSES = {
    'mse': LossHeatmapMSE,
    'mse_kd': LossHeatmapMSEKD,
    'ce': LossSegmentationCE,
    'geom_dir_mse': LossGeomDirectionMSE,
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
    'LossSegmentationCE',
    'LossGeomDirectionMSE',
    'heatmap_mse_per_view',
    'geom_direction_mse_per_view',
    'LOSSES',
    'register_loss',
    'build_loss',
]
