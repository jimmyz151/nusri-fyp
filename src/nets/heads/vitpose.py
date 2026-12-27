'''
ViTPose-style heatmap head for SPNv3.

Two stride-2 transposed convolutions upsample the 1/16 ViT feature map to
1/4 resolution, followed by a 1x1 heatmap prediction layer.  kernel=2 uses
padding 0 (one token per 4x4 tile).  kernel=4 uses padding 1, the ViTPose
setting, and mixes a local neighborhood of tokens.  Both keep the same
output grid.  Normalization is LayerNorm2d so the model stays batch-agnostic.

The head is also the building block for research auxiliary heads: the output
width, supervised target key, loss and log tag are constructor arguments.  The
frozen zznet-S path keeps the exact defaults (`heatmap`, `mse`, tag `hmap`).
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn

from ..layers import LayerNorm2d
from ..loss   import build_loss


def _deconv_padding(kernel):
    # kernel 4, stride 2, padding 1 and kernel 2, stride 2, padding 0
    # both emit exactly 2x spatial size.
    if kernel == 4:
        return 1
    if kernel == 2:
        return 0
    raise ValueError(f'ViTPose deconv kernel must be 2 or 4, got {kernel}')


class ViTPoseHead(nn.Module):
    def __init__(self, in_channels, num_keypoints, mid_channels=128, act='relu',
                 deconv_kernel=2, deconv_bias=True, init='torch',
                 target_key='heatmap', loss_name='mse', loss_tag='hmap',
                 loss_kwargs=None):
        super(ViTPoseHead, self).__init__()

        kernel = int(deconv_kernel)
        padding = _deconv_padding(kernel)
        bias = bool(deconv_bias)
        self.deconv_kernel = kernel
        self.deconv_bias = bias
        self.target_key = target_key
        self.loss_tag = loss_tag

        self.deconv1 = nn.ConvTranspose2d(
            in_channels, mid_channels, kernel_size=kernel, stride=2,
            padding=padding, bias=bias)
        self.norm1 = LayerNorm2d(mid_channels)
        self.deconv2 = nn.ConvTranspose2d(
            mid_channels, mid_channels, kernel_size=kernel, stride=2,
            padding=padding, bias=bias)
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

        # ViTPose TopdownHeatmapSimpleHead.init_weights，仅初始化新建的头。
        if init == 'vitpose':
            for conv in (self.deconv1, self.deconv2, self.head):
                nn.init.normal_(conv.weight, std=0.001)
                if conv.bias is not None:
                    nn.init.zeros_(conv.bias)
        elif init != 'torch':
            raise ValueError(f'Unknown ViTPose initialization: {init}')

        self.loss = build_loss(loss_name, **(loss_kwargs or {}))

    def decode_features(self, features):
        # features: [feature map at 1/16 resolution, optional extra block maps]
        feature = features[0]

        feature = self.act1(self.norm1(self.deconv1(feature)))
        feature = self.act2(self.norm2(self.deconv2(feature)))
        return feature  # [B, mid_channels, H/4, W/4]

    def decode(self, features):
        return self.head(self.decode_features(features))  # [B, K, H/4, W/4]

    def forward(self, features, context=None, **targets):
        heatmap = self.decode(features)

        if targets:
            if self.target_key not in targets:
                raise KeyError(
                    f'{self.target_key!r} target is missing; a research head '
                    'needs a training target from the configured data adapter')
            if getattr(self.loss, 'uses_teacher', False):
                teacher = targets.get('teacher_heatmap')
                if (teacher is None
                        and getattr(self.loss, 'lambda_kd', None) not in (None, 0.0)):
                    raise KeyError(
                        'teacher_heatmap target is missing; K1 distillation '
                        'requires the frozen teacher heatmap')
                loss = self.loss(heatmap, targets[self.target_key], teacher)
            elif getattr(self.loss, 'uses_keypoints', False):
                if 'keypoints' not in targets:
                    raise KeyError(
                        'keypoints target is missing; the Joint-Q loss needs '
                        'the normalized crop keypoints from the data adapter')
                loss = self.loss(heatmap, targets[self.target_key],
                                 targets['keypoints'])
            elif getattr(self.loss, 'uses_rotation_projection', False):
                missing = [key for key in (
                    'keypoints', 'rotationmatrix', 'translation', 'roi_affine')
                    if key not in targets]
                if missing:
                    raise KeyError(
                        'rotation projection loss needs training targets '
                        f'{missing}')
                loss = self.loss(
                    heatmap, targets[self.target_key], targets['keypoints'],
                    targets['rotationmatrix'], targets['translation'],
                    targets['roi_affine'])
            else:
                loss = self.loss(heatmap, targets[self.target_key])
            loss_item = {self.loss_tag: loss.detach()}
            for key, value in getattr(self.loss, 'last_components', {}).items():
                loss_item[key] = value.detach() if torch.is_tensor(value) else value
            self.last_loss_terms = getattr(self.loss, 'last_terms', None)
            return loss, loss_item
        else:
            return heatmap
