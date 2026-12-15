'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)

Optional neck between the backbone feature map and the prediction heads.

The frozen zznet-S path uses `none` (identity), which adds no parameters and no
state-dict keys, so the baseline weights load unchanged.  `MODE=research` may
insert a small neck; its parameters and FLOPs are part of the reported
inference cost.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch.nn as nn

from ..layers import LayerNorm2d


class IdentityNeck(nn.Module):
    """No-op neck. Keeps the backbone feature list untouched."""

    def __init__(self, in_channels, out_channels=None):
        super(IdentityNeck, self).__init__()
        self.out_channels = int(in_channels)

    def forward(self, features):
        return features


class ConvNeck(nn.Module):
    """1x1 projection + LayerNorm2d + activation on the 1/16 feature map."""

    def __init__(self, in_channels, out_channels=128, act='gelu'):
        super(ConvNeck, self).__init__()
        self.out_channels = int(out_channels)
        self.proj = nn.Conv2d(in_channels, self.out_channels, 1)
        self.norm = LayerNorm2d(self.out_channels)
        if act == 'gelu':
            self.act = nn.GELU()
        elif act == 'relu':
            self.act = nn.ReLU(inplace=True)
        else:
            raise ValueError(f'Unsupported neck activation: {act}')

    def forward(self, features):
        feat = self.act(self.norm(self.proj(features[0])))
        return [feat]
