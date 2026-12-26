'''
Training-only Block 8 CAD geometry readout auxiliary head (MiDGeom-CADReadout).

Reuses the exact CADFeedback coarse readout: input is the CLS-free raw Block 8
output map ``F8 [B, 384, 28, 28]``, followed by affine-free LayerNorm2d ->
1x1 Conv 384->32 (Xavier uniform, no bias) -> GELU -> AvgPool2d(4, 4) ->
flatten 1568 -> Linear(1568, 25) (std 0.01, zero bias).  It predicts continuous
2D keypoint token coordinates ``q [B, 11, 2]`` and the bounded relative-depth
direction ``g [B, 3]`` under the original CADFeedback coordinate definition,
depth parameterization and SmoothL1 readout loss.

Unlike MiDGeom-CADFeedback, there is no geometry reconstruction, discrepancy
map or feedback injection, and Blocks 9-12 receive the unchanged raw tokens.
The head is marked ``training_only``: it is skipped in inference and removed by
``strip_training_only_heads``, so the deployed model stays MiDGeom-H.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os

import torch
import torch.nn as nn

from ..layers.cad_feedback import (
    CAD_GRID_SIZE,
    CAD_READOUT_BLOCK_INDEX,
    CadGeometryReadout,
    cad_normalization_stats,
)
from ..loss.cad_feedback_loss import LossCadReadout


class CadReadoutHead(CadGeometryReadout):
    """Independent training-only readout on the raw Block 8 output."""

    training_only = True

    def __init__(self, in_channels, num_keypoints, keypoints_path,
                 feature_index=1, block_index=CAD_READOUT_BLOCK_INDEX,
                 seed=0, loss_weight=0.1):
        super(CadReadoutHead, self).__init__(
            in_channels, num_keypoints, seed=seed)
        self.feature_index = int(feature_index)
        self.block_index = int(block_index)
        self.loss_tag = 'cad_readout'
        self.loss_weight = float(loss_weight)
        if self.feature_index < 0:
            raise ValueError('CAD readout feature_index must be nonnegative')
        if self.block_index < 0:
            raise ValueError('CAD readout block_index must be nonnegative')
        self.loss = LossCadReadout()

        if not keypoints_path or not os.path.isfile(str(keypoints_path)):
            raise FileNotFoundError(
                f'CAD keypoints file not found for CAD readout: {keypoints_path}')
        from utils.utils import load_tango_3d_keypoints
        keypoints = load_tango_3d_keypoints(str(keypoints_path))
        mu, rho = cad_normalization_stats(keypoints)
        # Only the CAD centering/radius are needed by the readout targets; no
        # leave-one-out W/Xn reconstruction buffers are created.
        self.register_buffer('mu', mu, persistent=True)
        self.register_buffer('rho', rho, persistent=True)

    def _select_block8(self, features):
        if torch.is_tensor(features):
            F8 = features
        else:
            if not isinstance(features, (list, tuple)):
                raise ValueError(
                    'CAD readout expects the backbone feature list or F8')
            index = self.feature_index + self.block_index
            if index >= len(features):
                raise ValueError(
                    f'CAD readout expects Block 8 at feature index {index} '
                    f'(feature_index={self.feature_index}, '
                    f'block_index={self.block_index}), got '
                    f'{len(features)} feature maps')
            F8 = features[index]
        if (not torch.is_tensor(F8) or F8.ndim != 4
                or int(F8.shape[1]) != self.in_channels
                or int(F8.shape[2]) != CAD_GRID_SIZE
                or int(F8.shape[3]) != CAD_GRID_SIZE):
            raise ValueError(
                f'CAD readout expects raw Block 8 F8 '
                f'[B,{self.in_channels},{CAD_GRID_SIZE},{CAD_GRID_SIZE}], '
                f'got {tuple(F8.shape) if torch.is_tensor(F8) else type(F8)}')
        return F8

    def decode(self, features):
        """Return FP32 ``(q [B,11,2], g [B,3])`` from Block 8 features."""
        F8 = self._select_block8(features)
        return CadGeometryReadout.forward(self, F8)

    def forward(self, features, context=None, **targets):
        q, g = self.decode(features)
        if not targets:
            return {'q': q, 'g': g}
        missing = [key for key in (
            'keypoints', 'rotationmatrix', 'translation')
            if key not in targets]
        if missing:
            raise KeyError(
                f'cad_readout head needs training targets {missing}')
        loss = self.loss(
            q, g, targets['keypoints'], targets['rotationmatrix'],
            targets['translation'], self.mu, self.rho)
        loss_item = {self.loss_tag: loss.detach()}
        for key, value in getattr(self.loss, 'last_components', {}).items():
            loss_item[key] = value.detach() \
                if torch.is_tensor(value) else value
        loss_item['cad_read_weighted'] = (
            self.loss_weight * loss.detach())
        return loss, loss_item


__all__ = ['CadReadoutHead']
