'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import torch
import torch.nn as nn


def heatmap_mse_per_view(x, y, point_weights=None):
    """Per-view heatmap MSE: spatial sum, then keypoint mean. Shape [B].

    Final reduction is FP32. Spatial-sum / keypoint-mean matches the
    historical heatmap MSE definition.
    """
    assert x.size() == y.size()
    loss = torch.square(x.float() - y.float())
    loss = loss.sum(dim=(2, 3))
    if point_weights is None:
        return loss.mean(dim=1)
    if loss.size(1) != point_weights.numel():
        raise ValueError(
            f'point_weights has {point_weights.numel()} entries, '
            f'heatmap has {loss.size(1)} channels')
    weights = point_weights.to(device=loss.device, dtype=loss.dtype)
    return (loss * weights).mean(dim=1) / weights.mean()


def _weighted_heatmap_mse(x, y, point_weights):
    """Spatial-sum, keypoint-mean, batch-mean heatmap MSE."""
    assert x.size() == y.size()
    loss = torch.square(x - y)
    loss = loss.sum(dim=(2, 3))
    if point_weights is None:
        return loss.mean(dim=1).mean()
    if loss.size(1) != point_weights.numel():
        raise ValueError(
            f'point_weights has {point_weights.numel()} entries, '
            f'heatmap has {loss.size(1)} channels')
    weights = point_weights.to(loss.device)
    return (loss * weights).mean(dim=1).mean() / weights.mean()


class LossHeatmapMSE(nn.Module):
    def __init__(self, point_weights=None):
        super(LossHeatmapMSE, self).__init__()
        if point_weights is None:
            self.register_buffer('point_weights', None, persistent=False)
        else:
            weights = torch.as_tensor(point_weights, dtype=torch.float32)
            if weights.ndim != 1 or weights.numel() == 0 or (weights <= 0).any():
                raise ValueError('point_weights must be a non-empty 1-D positive vector')
            self.register_buffer('point_weights', weights, persistent=False)

    def forward(self, x, y):
        return _weighted_heatmap_mse(x, y, self.point_weights)


class LossHeatmapMSEKD(nn.Module):
    """K1 ordinary MSE heatmap distillation.

    L_total = (L_gt + lambda * L_kd) / (1 + lambda)
    L_gt = MSE(H_S, H_GT), L_kd = MSE(H_S, stop_gradient(H_T)).

    GT and KD use the exact same spatial-sum / keypoint-mean / batch-mean
    reduction as LossHeatmapMSE.  With lambda=0 the loss returns L_gt directly
    and is bit-identical to the pure-supervision path.
    """

    uses_teacher = True

    def __init__(self, lambda_kd=0.1, point_weights=None):
        super(LossHeatmapMSEKD, self).__init__()
        value = float(lambda_kd)
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError('lambda_kd must be finite and in [0, 1]')
        self.lambda_kd = value
        if point_weights is None:
            self.register_buffer('point_weights', None, persistent=False)
        else:
            weights = torch.as_tensor(point_weights, dtype=torch.float32)
            if weights.ndim != 1 or weights.numel() == 0 or (weights <= 0).any():
                raise ValueError('point_weights must be a non-empty 1-D positive vector')
            self.register_buffer('point_weights', weights, persistent=False)
        self.last_components = {}
        self.last_terms = None

    def forward(self, x, y, teacher=None):
        gt = _weighted_heatmap_mse(x, y, self.point_weights)
        if self.lambda_kd == 0.0:
            self.last_components = {}
            self.last_terms = None
            return gt
        if teacher is None:
            raise ValueError('LossHeatmapMSEKD requires teacher_heatmap when lambda_kd > 0')
        if teacher.shape != x.shape:
            raise ValueError(
                f'teacher heatmap shape {tuple(teacher.shape)} does not match '
                f'student {tuple(x.shape)}')
        kd = _weighted_heatmap_mse(x, teacher.detach(), self.point_weights)
        total = (gt + self.lambda_kd * kd) / (1.0 + self.lambda_kd)
        self.last_components = {'hmap_gt': gt.detach(), 'hmap_kd': kd.detach()}
        self.last_terms = {'gt': gt, 'kd': kd, 'total': total}
        return total
