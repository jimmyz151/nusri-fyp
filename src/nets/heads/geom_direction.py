'''
Training-only geometry-aware middle-layer supervision head.

Reads the direct output of a configured ViT block (default Block 10, 0-based
index 9; 384x28x28 after dropping CLS) and predicts 4K channels
[position K, x-direction K, y-direction K, z-direction K] at 112x112.
The head mirrors the P6 probe architecture: Input LayerNorm, two kernel-4
stride-2 transposed convolutions with LayerNorm2d + GELU, and a linear 1x1
prediction.  It is never executed in inference and never fused into the main
heatmap head.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn

from ..layers import LayerNorm2d
from ..loss import build_loss


class GeomDirectionHead(nn.Module):
    training_only = True

    def __init__(self, in_channels, num_keypoints, mid_channels=128,
                 block_index=9, feature_index=1,
                 loss_name='geom_dir_mse'):
        super(GeomDirectionHead, self).__init__()

        self.num_keypoints = int(num_keypoints)
        self.out_channels = 4 * self.num_keypoints
        self.block_index = int(block_index)
        self.feature_index = int(feature_index)
        self.loss_tag = 'geom_dir'

        self.input_norm = nn.LayerNorm(in_channels)
        self.deconv1 = nn.ConvTranspose2d(
            in_channels, mid_channels, kernel_size=4, stride=2, padding=1,
            bias=False)
        self.norm1 = LayerNorm2d(mid_channels)
        self.act1 = nn.GELU()
        self.deconv2 = nn.ConvTranspose2d(
            mid_channels, mid_channels, kernel_size=4, stride=2, padding=1,
            bias=False)
        self.norm2 = LayerNorm2d(mid_channels)
        self.act2 = nn.GELU()
        # Linear output: direction components may be negative.  Only this final
        # 1x1 Conv changes initialization, matching the ViTPose main head's
        # std=0.001 / zero-bias setting so the auxiliary branch does not start
        # with large logits; the deconv stack keeps PyTorch default init.
        self.head = nn.Conv2d(mid_channels, self.out_channels, kernel_size=1)
        nn.init.normal_(self.head.weight, std=0.001)
        nn.init.zeros_(self.head.bias)

        self.loss = build_loss(loss_name, num_keypoints=self.num_keypoints)

    def decode(self, features):
        if len(features) <= self.feature_index:
            raise ValueError(
                f'geom_dir head expects block feature at index '
                f'{self.feature_index}, got {len(features)} feature maps')
        x = features[self.feature_index]
        if x.ndim != 4:
            raise ValueError('geom_dir input feature must be [B, C, H, W]')
        x = x.permute(0, 2, 3, 1)
        x = self.input_norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act1(self.norm1(self.deconv1(x)))
        x = self.act2(self.norm2(self.deconv2(x)))
        return self.head(x)

    def forward(self, features, context=None, **targets):
        pred = self.decode(features)
        if not targets:
            return pred
        if 'heatmap' not in targets:
            raise KeyError('geom_dir head needs the heatmap target')
        if 'direction' not in targets:
            raise KeyError(
                'geom_dir head needs the direction target from the dataset '
                'target adapter')
        loss = self.loss(pred, targets['heatmap'], targets['direction'])
        loss_item = {self.loss_tag: loss.detach()}
        for key, value in getattr(self.loss, 'last_components', {}).items():
            loss_item[key] = value.detach() if torch.is_tensor(value) else value
        self.last_loss_terms = getattr(self.loss, 'last_terms', None)
        return loss, loss_item
