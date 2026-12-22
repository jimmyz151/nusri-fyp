"""Dense P surface-fragment head.

One shared ViT backbone (28x28x384) -> two stride-2 transposed convolutions
(28->56->112) -> a 1x1 linear head with 1 + 4F = 257 channels (F=64):
foreground logit, F foreground-conditional fragment logits, and F x 3 local
offset channels.  There is no separate direction head and no global rotation
regression.  The output is linear and unbounded.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn

from ..layers import LayerNorm2d
from ..loss import build_loss


def _deconv_padding(kernel):
    if kernel == 4:
        return 1
    if kernel == 2:
        return 0
    raise ValueError(f'Dense deconv kernel must be 2 or 4, got {kernel}')


class DenseSurfaceHead(nn.Module):
    is_dense_head = True
    target_key = 'dense'
    loss_tag = 'dense'

    def __init__(self, in_channels, cfg, index=0):
        super(DenseSurfaceHead, self).__init__()
        num_fragments = int(cfg.DENSE.NUM_ANCHORS)
        if num_fragments < 1:
            raise ValueError('DENSE.NUM_ANCHORS must be positive')
        self.num_fragments = num_fragments
        self.num_channels = 1 + 4 * num_fragments
        mid_channels = int(cfg.DENSE.HEAD_CHANNELS)
        if mid_channels < 1:
            raise ValueError('DENSE.HEAD_CHANNELS must be positive')
        kernel = int(cfg.MODEL.HEAD.VITPOSE_DECONV_KERNEL)
        padding = _deconv_padding(kernel)
        bias = bool(cfg.MODEL.HEAD.VITPOSE_DECONV_BIAS)
        act = str(cfg.MODEL.HEAD.VITPOSE_ACT)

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
            raise ValueError(f'Unsupported dense head activation: {act}')
        self.head = nn.Conv2d(mid_channels, self.num_channels, kernel_size=1)

        init = str(cfg.MODEL.HEAD.VITPOSE_INIT)
        if init == 'vitpose':
            for conv in (self.deconv1, self.deconv2, self.head):
                nn.init.normal_(conv.weight, std=0.001)
                if conv.bias is not None:
                    nn.init.zeros_(conv.bias)
        elif init != 'torch':
            raise ValueError(f'Unknown dense head initialization: {init}')

        self.loss = build_loss(
            'dense_surface', num_fragments=self.num_fragments,
            beta=float(cfg.DENSE.LOSS_BETA))
        self._reset_epoch_stats()

    def decode(self, features):
        feature = features[0]
        feature = self.act1(self.norm1(self.deconv1(feature)))
        feature = self.act2(self.norm2(self.deconv2(feature)))
        return self.head(feature)

    def _reset_epoch_stats(self):
        self._epoch_stats = {
            'sample_count': 0,
            'valid_pixels': 0,
            'fg_pixels': 0,
            'xyz_valid': 0,
            'empty_valid_samples': 0,
            'empty_fg_samples': 0,
            'batch_count': 0,
        }

    def reset_epoch_stats(self):
        self._reset_epoch_stats()

    def _formatted_epoch_stats(self):
        s = dict(self._epoch_stats)
        samples = max(int(s['sample_count']), 1)
        return {
            'train/dense_valid_count': int(s['valid_pixels']),
            'train/dense_fg_valid_count': int(s['fg_pixels']),
            'train/dense_frag_valid_count': int(s['fg_pixels']),
            'train/dense_xyz_valid_count': int(s['xyz_valid']),
            'train/dense_sample_count': int(s['sample_count']),
            'train/dense_empty_sample_ratio': float(s['empty_fg_samples'] / samples),
            'train/dense_empty_valid_sample_ratio': float(
                s['empty_valid_samples'] / samples),
            'train/dense_valid_pixel_ratio': float(
                s['valid_pixels'] / max(s['sample_count'] * 112 * 112, 1)),
        }

    def epoch_stats(self):
        return self._formatted_epoch_stats()

    def pop_epoch_tb_metrics(self):
        out = self._formatted_epoch_stats()
        self._reset_epoch_stats()
        return out

    def pop_epoch_stats(self):
        return self.pop_epoch_tb_metrics()

    def _accumulate(self, comp):
        st = self._epoch_stats
        st['sample_count'] += int(comp['sample_count'])
        st['valid_pixels'] += int(comp['valid_counts'])
        st['fg_pixels'] += int(comp['fg_counts'])
        st['xyz_valid'] += int(comp['xyz_valid_counts'])
        st['empty_valid_samples'] += int(comp['empty_valid_samples'])
        st['empty_fg_samples'] += int(comp['empty_fg_samples'])
        st['batch_count'] += 1

    def forward(self, features, context=None, **targets):
        pred = self.decode(features)
        if targets:
            required = ('dense_valid', 'dense_fg', 'dense_frag', 'dense_xyz')
            missing = [k for k in required if k not in targets]
            if missing:
                raise KeyError(f'dense head missing training targets: {missing}')
            loss = self.loss(
                pred, targets['dense_valid'], targets['dense_fg'],
                targets['dense_frag'], targets['dense_xyz'])
            comp = self.loss.last_components
            if comp['batch_all_empty_valid']:
                raise RuntimeError(
                    'Dense training batch has no valid ray pixels; check the '
                    'dense label generator and transforms')
            if comp['batch_all_empty_fg']:
                raise RuntimeError(
                    'Dense training batch has no foreground pixels; check the '
                    'dense label generator and transforms')
            self._accumulate(comp)
            loss_items = {
                'dense': comp['dense'].detach(),
                'dense_fg': comp['dense_fg'].detach(),
                'dense_frag': comp['dense_frag'].detach(),
                'dense_xyz': comp['dense_xyz'].detach(),
            }
            return loss, loss_items
        return pred
