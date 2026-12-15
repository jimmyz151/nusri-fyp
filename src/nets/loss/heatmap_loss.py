'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn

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
        assert x.size() == y.size()

        # MSE loss for heatmaps
        loss = torch.square(x - y)
        loss = loss.sum(dim=(2,3))
        if self.point_weights is None:
            return loss.mean(dim=1).mean()
        if loss.size(1) != self.point_weights.numel():
            raise ValueError(
                f'point_weights has {self.point_weights.numel()} entries, '
                f'heatmap has {loss.size(1)} channels')
        weights = self.point_weights.to(loss.device)
        # 按权重归一化后取均值，相对加权不改变整体损失尺度。
        return (loss * weights).mean(dim=1).mean() / weights.mean()
