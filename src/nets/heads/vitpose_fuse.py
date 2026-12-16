'''
Research heatmap-head variants for the zznet-S method line.

Both variants keep the frozen evaluation contract: one forward pass, the same
11x112x112 heatmap output, and the same MSE loss.  The frozen path
(`HEATMAP_FUSE='none'`) still builds `ViTPoseHead` unchanged.

- `ViTPoseMDFuseHead` (N2-A): keeps the original two-deconv main path and adds
  zero-initialised scalar residual branches from Blocks 4 and 8 at 112x112 and
  56x56 respectively.
- `ViTPoseMSFuseHead` (N3-A, v1.5): replaces the head with a top-down pyramid
  over Blocks 3, 6, 9 and 12 at 112/56/28/14; finest level is 64 channels.
- `ViTPoseMSFuse2Head` (N3-A revised, v1.6): keeps the same multi-depth
  top-down idea but uses 28/56/112 levels, independent LayerNorm on the raw
  shallow blocks, the pretrained final norm for Block 12, a deep-to-shallow
  residual main path, and learnable PixelShuffle reconstruction.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers import LayerNorm2d
from ..loss import build_loss
from .vitpose import ViTPoseHead


class ViTPoseMDFuseHead(ViTPoseHead):
    """N2-A: original ViTPose head plus zero-init multi-depth residual skips."""

    def __init__(self, in_channels, num_keypoints, mid_channels=128, act='relu',
                 deconv_kernel=2, deconv_bias=True, init='torch',
                 target_key='heatmap', loss_name='mse', loss_tag='hmap',
                 loss_kwargs=None):
        super(ViTPoseMDFuseHead, self).__init__(
            in_channels, num_keypoints, mid_channels=mid_channels, act=act,
            deconv_kernel=deconv_kernel, deconv_bias=deconv_bias, init=init,
            target_key=target_key, loss_name=loss_name, loss_tag=loss_tag,
            loss_kwargs=loss_kwargs)
        # features[1] = Block 4 (1-based), features[2] = Block 8 (1-based).
        self.proj_112 = nn.Conv2d(in_channels, mid_channels, 1, bias=False)
        self.proj_56 = nn.Conv2d(in_channels, mid_channels, 1, bias=False)
        for conv in (self.proj_112, self.proj_56):
            nn.init.normal_(conv.weight, std=0.001)
        # Scalar residual gains start at 0 so the model starts bit-identical to
        # the frozen head for the same state dict.
        self.alpha_112 = nn.Parameter(torch.zeros(()))
        self.alpha_56 = nn.Parameter(torch.zeros(()))

    def decode(self, features):
        if len(features) < 3:
            raise ValueError(
                'HEATMAP_FUSE mdfuse needs [final, block4, block8] backbone features')
        feature = self.act1(self.norm1(self.deconv1(features[0])))
        skip56 = F.interpolate(self.proj_56(features[2]), size=feature.shape[-2:],
                               mode='bilinear', align_corners=False)
        feature = feature + self.alpha_56 * skip56
        feature = self.act2(self.norm2(self.deconv2(feature)))
        skip112 = F.interpolate(self.proj_112(features[1]), size=feature.shape[-2:],
                                mode='bilinear', align_corners=False)
        feature = feature + self.alpha_112 * skip112
        return self.head(feature)


class _PyramidFuse(nn.Module):
    """1x1 reduce -> 5x5 depthwise -> LayerNorm2d + GELU -> 1x1 expand."""

    def __init__(self, in_channels, hidden_channels, out_channels):
        super(_PyramidFuse, self).__init__()
        self.reduce = nn.Conv2d(in_channels, hidden_channels, 1, bias=False)
        self.dwconv = nn.Conv2d(hidden_channels, hidden_channels, 5,
                                padding=2, groups=hidden_channels, bias=False)
        self.norm = LayerNorm2d(hidden_channels)
        self.act = nn.GELU()
        self.expand = nn.Conv2d(hidden_channels, out_channels, 1, bias=False)
        for conv in (self.reduce, self.dwconv, self.expand):
            nn.init.normal_(conv.weight, std=0.001)

    def forward(self, x):
        x = self.reduce(x)
        x = self.dwconv(x)
        x = self.act(self.norm(x))
        return self.expand(x)


class ViTPoseMSFuseHead(nn.Module):
    """N3-A: DPT-style top-down fusion of Blocks 3, 6, 9 and 12."""

    # Output widths at 112 / 56 / 28 / 14 target scales.
    CH_112, CH_56, CH_28, CH_14 = 64, 96, 128, 128
    HIDDEN = 64

    def __init__(self, in_channels, num_keypoints, mid_channels=128, act='relu',
                 deconv_kernel=2, deconv_bias=True, init='torch',
                 target_key='heatmap', loss_name='mse', loss_tag='hmap',
                 loss_kwargs=None):
        super(ViTPoseMSFuseHead, self).__init__()
        self.target_key = target_key
        self.loss_tag = loss_tag
        self.proj_112 = nn.Conv2d(in_channels, self.CH_112, 1, bias=False)
        self.proj_56 = nn.Conv2d(in_channels, self.CH_56, 1, bias=False)
        self.proj_28 = nn.Conv2d(in_channels, self.CH_28, 1, bias=False)
        self.proj_14 = nn.Conv2d(in_channels, self.CH_14, 1, bias=False)
        for conv in (self.proj_112, self.proj_56, self.proj_28, self.proj_14):
            nn.init.normal_(conv.weight, std=0.001)
        self.fuse_28 = _PyramidFuse(self.CH_14 + self.CH_28, self.HIDDEN, self.CH_28)
        self.fuse_56 = _PyramidFuse(self.CH_28 + self.CH_56, self.HIDDEN, self.CH_56)
        self.fuse_112 = _PyramidFuse(self.CH_56 + self.CH_112, self.HIDDEN, self.CH_112)
        self.head = nn.Conv2d(self.CH_112, num_keypoints, 1)
        nn.init.normal_(self.head.weight, std=0.001)
        nn.init.zeros_(self.head.bias)
        self.loss = build_loss(loss_name, **(loss_kwargs or {}))

    def decode(self, features):
        if len(features) < 5:
            raise ValueError(
                'HEATMAP_FUSE msfuse needs [final, block3, block6, block9, block12] '
                'backbone features')
        p112 = F.interpolate(self.proj_112(features[1]), scale_factor=4,
                             mode='bilinear', align_corners=False)
        p56 = F.interpolate(self.proj_56(features[2]), scale_factor=2,
                            mode='bilinear', align_corners=False)
        p28 = self.proj_28(features[3])
        p14 = F.interpolate(self.proj_14(features[4]), scale_factor=0.5,
                            mode='bilinear', align_corners=False)
        fused = F.interpolate(p14, size=p28.shape[-2:], mode='bilinear',
                              align_corners=False)
        fused = self.fuse_28(torch.cat([fused, p28], dim=1)) + p28
        fused = F.interpolate(fused, size=p56.shape[-2:], mode='bilinear',
                              align_corners=False)
        fused = self.fuse_56(torch.cat([fused, p56], dim=1)) + p56
        fused = F.interpolate(fused, size=p112.shape[-2:], mode='bilinear',
                              align_corners=False)
        fused = self.fuse_112(torch.cat([fused, p112], dim=1)) + p112
        return self.head(fused)

    def forward(self, features, context=None, **targets):
        heatmap = self.decode(features)
        if targets:
            if self.target_key not in targets:
                raise KeyError(
                    f'{self.target_key!r} target is missing; a research head '
                    'needs a training target from the configured data adapter')
            loss = self.loss(heatmap, targets[self.target_key])
            return loss, {self.loss_tag: loss.detach()}
        return heatmap


def _init_projection(conv):
    """Linear 1x1 feature / channel transform: variance-preserving Xavier."""
    nn.init.xavier_uniform_(conv.weight)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)


def _init_nonlinear_conv(conv):
    """Convolution feeding a nonlinear block: Kaiming fan-in normal."""
    nn.init.kaiming_normal_(conv.weight, mode='fan_in', nonlinearity='relu')
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)


class _PixelShuffleUp(nn.Module):
    """1x1 channel expansion followed by PixelShuffle (learnable 2x upsampling)."""

    def __init__(self, in_channels, out_channels, scale=2):
        super(_PixelShuffleUp, self).__init__()
        if scale not in (2, 4):
            raise ValueError(f'PixelShuffle upsampling scale must be 2 or 4, got {scale}')
        self.scale = int(scale)
        self.proj = nn.Conv2d(in_channels, out_channels * self.scale * self.scale,
                              1, bias=False)
        _init_projection(self.proj)

    def forward(self, x):
        return F.pixel_shuffle(self.proj(x), self.scale)


class _PyramidFuseV2(nn.Module):
    """1x1 reduce -> 5x5 depthwise -> LayerNorm2d + GELU -> 1x1 expand."""

    def __init__(self, in_channels, hidden_channels, out_channels):
        super(_PyramidFuseV2, self).__init__()
        self.reduce = nn.Conv2d(in_channels, hidden_channels, 1, bias=False)
        self.dwconv = nn.Conv2d(hidden_channels, hidden_channels, 5,
                                padding=2, groups=hidden_channels, bias=False)
        self.norm = LayerNorm2d(hidden_channels)
        self.act = nn.GELU()
        self.expand = nn.Conv2d(hidden_channels, out_channels, 1, bias=False)
        # The fused features pass LayerNorm + GELU before expand; expand is a
        # linear residual-producing transform, so keep its variance preserving.
        _init_nonlinear_conv(self.reduce)
        _init_nonlinear_conv(self.dwconv)
        _init_projection(self.expand)

    def forward(self, x):
        x = self.reduce(x)
        x = self.dwconv(x)
        x = self.act(self.norm(x))
        return self.expand(x)


class ViTPoseMSFuse2Head(nn.Module):
    """N3-A revised: deep-main-path top-down fusion at 28/56/112.

    Inputs (from MODEL.BACKBONE.OUT_INDICES = [2, 5, 8]):
      features[0] = Block 12 after the pretrained final LayerNorm (28x28x384)
      features[1] = Block 3 raw output (28x28x384)
      features[2] = Block 6 raw output (28x28x384)
      features[3] = Block 9 raw output (28x28x384)

    Block 12 is the semantic main path.  Shallow depths are normalised with
    independent LayerNorm2d layers and enter only as local corrections through
    the fusion blocks; the 14x14 round trip is removed.
    """

    CH_112, CH_56, CH_28 = 64, 96, 128
    HIDDEN = 64

    def __init__(self, in_channels, num_keypoints, mid_channels=128, act='relu',
                 deconv_kernel=2, deconv_bias=True, init='torch',
                 target_key='heatmap', loss_name='mse', loss_tag='hmap',
                 loss_kwargs=None):
        super(ViTPoseMSFuse2Head, self).__init__()
        self.target_key = target_key
        self.loss_tag = loss_tag

        # Block 12 already carries the pretrained final norm in features[0];
        # the three shallow raw block outputs get independent channel norms.
        self.norm_112 = LayerNorm2d(in_channels)
        self.norm_56 = LayerNorm2d(in_channels)
        self.norm_28 = LayerNorm2d(in_channels)

        self.proj_deep = nn.Conv2d(in_channels, self.CH_28, 1, bias=False)
        self.proj_28 = nn.Conv2d(in_channels, self.CH_28, 1, bias=False)
        self.proj_56 = nn.Conv2d(in_channels, self.CH_56, 1, bias=False)
        self.proj_112 = nn.Conv2d(in_channels, self.CH_112, 1, bias=False)
        for conv in (self.proj_deep, self.proj_28, self.proj_56, self.proj_112):
            _init_projection(conv)

        self.up_28_56 = _PixelShuffleUp(self.CH_28, self.CH_56)
        self.up_56_112 = _PixelShuffleUp(self.CH_56, self.CH_112)

        self.fuse_28 = _PyramidFuseV2(self.CH_28 * 2, self.HIDDEN, self.CH_28)
        self.fuse_56 = _PyramidFuseV2(self.CH_56 * 2, self.HIDDEN, self.CH_56)
        self.fuse_112 = _PyramidFuseV2(self.CH_112 * 2, self.HIDDEN, self.CH_112)

        # Final prediction keeps the original ViTPose head initialisation.
        self.head = nn.Conv2d(self.CH_112, num_keypoints, 1)
        if init == 'vitpose':
            nn.init.normal_(self.head.weight, std=0.001)
            nn.init.zeros_(self.head.bias)
        elif init != 'torch':
            raise ValueError(f'Unknown ViTPose initialization: {init}')

        self.loss = build_loss(loss_name, **(loss_kwargs or {}))

    def _fuse_levels(self, features):
        if len(features) < 4:
            raise ValueError(
                'HEATMAP_FUSE msfuse2 needs [block12_norm, block3, block6, '
                'block9] backbone features')
        block12, block3, block6, block9 = features[:4]

        deep28 = self.proj_deep(block12)
        s28 = self.proj_28(self.norm_28(block9))
        corr28 = self.fuse_28(torch.cat([deep28, s28], dim=1))
        fused28 = deep28 + corr28

        deep56 = self.up_28_56(fused28)
        s56 = F.interpolate(self.proj_56(self.norm_56(block6)),
                            scale_factor=2, mode='bilinear',
                            align_corners=False)
        corr56 = self.fuse_56(torch.cat([deep56, s56], dim=1))
        fused56 = deep56 + corr56

        deep112 = self.up_56_112(fused56)
        s112 = F.interpolate(self.proj_112(self.norm_112(block3)),
                             scale_factor=4, mode='bilinear',
                             align_corners=False)
        corr112 = self.fuse_112(torch.cat([deep112, s112], dim=1))
        fused112 = deep112 + corr112
        return {
            'deep28': deep28, 's28': s28, 'corr28': corr28, 'fused28': fused28,
            'deep56': deep56, 's56': s56, 'corr56': corr56, 'fused56': fused56,
            'deep112': deep112, 's112': s112, 'corr112': corr112,
            'fused112': fused112,
        }

    def decode(self, features):
        return self.head(self._fuse_levels(features)['fused112'])

    @staticmethod
    def _rms(tensor):
        return float(tensor.detach().float().pow(2).mean().sqrt().item())

    @torch.no_grad()
    def monitor(self, features):
        """Feature-magnitude and fusion-branch contribution summary."""
        levels = self._fuse_levels(features)
        stats = {
            'feat_raw_b12_rms': self._rms(features[0]),
            'feat_raw_b3_rms': self._rms(features[1]),
            'feat_raw_b6_rms': self._rms(features[2]),
            'feat_raw_b9_rms': self._rms(features[3]),
            'feat_norm_b3_rms': self._rms(self.norm_112(features[1])),
            'feat_norm_b6_rms': self._rms(self.norm_56(features[2])),
            'feat_norm_b9_rms': self._rms(self.norm_28(features[3])),
        }
        for name, residual, corr in (
                ('28', 'deep28', 'corr28'),
                ('56', 'deep56', 'corr56'),
                ('112', 'deep112', 'corr112')):
            r_rms = self._rms(levels[residual])
            c_rms = self._rms(levels[corr])
            stats[f'fuse{name}_residual_rms'] = r_rms
            stats[f'fuse{name}_correction_rms'] = c_rms
            stats[f'fuse{name}_branch_ratio'] = c_rms / max(r_rms, 1e-8)
        return stats

    def forward(self, features, context=None, **targets):
        heatmap = self.decode(features)
        if targets:
            if self.target_key not in targets:
                raise KeyError(
                    f'{self.target_key!r} target is missing; a research head '
                    'needs a training target from the configured data adapter')
            loss = self.loss(heatmap, targets[self.target_key])
            return loss, {self.loss_tag: loss.detach()}
        return heatmap
