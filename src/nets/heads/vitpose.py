'''
ViTPose-style heatmap head for SPNv3.

Two 2x2 / stride-2 transposed convolutions upsample the 1/16 ViT feature map
to 1/4 resolution, followed by a 1x1 heatmap prediction layer.  Normalization
is LayerNorm2d so the model stays batch-agnostic (no BatchNorm).
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch.nn as nn

from ..layers import LayerNorm2d
from ..loss   import LossHeatmapMSE


class ViTPoseHead(nn.Module):
    def __init__(self, in_channels, num_keypoints, mid_channels=128, act='relu'):
        super(ViTPoseHead, self).__init__()

        self.deconv1 = nn.ConvTranspose2d(
            in_channels, mid_channels, kernel_size=2, stride=2, padding=0)
        self.norm1 = LayerNorm2d(mid_channels)
        self.deconv2 = nn.ConvTranspose2d(
            mid_channels, mid_channels, kernel_size=2, stride=2, padding=0)
        self.norm2 = LayerNorm2d(mid_channels)

        if act == 'gelu':
            self.act1 = nn.GELU()
            self.act2 = nn.GELU()
        elif act == 'relu':
            self.act1 = nn.ReLU(inplace=True)
            self.act2 = nn.ReLU(inplace=True)
        else:
            raise ValueError(f"Unsupported ViTPose head activation: {act}")

        self.head = nn.Conv2d(mid_channels, num_keypoints, kernel_size=1)

        self.loss = LossHeatmapMSE()

    def forward(self, features, **targets):
        # features: [feature map at 1/16 resolution]
        feature = features[0]

        feature = self.act1(self.norm1(self.deconv1(feature)))
        feature = self.act2(self.norm2(self.deconv2(feature)))
        heatmap = self.head(feature)  # [B, K, H/4, W/4]

        if targets:
            loss = self.loss(heatmap, targets['heatmap'])
            loss_item = {'hmap': loss.detach()}
            return loss, loss_item
        else:
            return heatmap
