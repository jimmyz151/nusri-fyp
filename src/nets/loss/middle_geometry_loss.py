'''
Training-only geometry auxiliary loss.

Channel layout of the 4K-channel prediction/target:
  [0:K]     position heatmaps G_i
  [K:2K]    x-direction channels G_i * d_ix
  [2K:3K]   y-direction channels G_i * d_iy
  [3K:4K]   z-direction channels G_i * d_iz

L_aux = 0.5 * (L_pos + L_dir)
  L_pos = mean_(b,i) sum_(x,y) (H_pred - G)^2
  L_dir = mean_(b,i) sum_(x,y) sum_(c=x,y,z) (V_pred_c - G*d_c)^2
using the same spatial-sum / keypoint-mean / batch-mean reduction as the
heatmap MSE.  The channel dimensions are never averaged together.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn


class LossGeomDirectionMSE(nn.Module):
    def __init__(self, num_keypoints=11):
        super(LossGeomDirectionMSE, self).__init__()
        self.num_keypoints = int(num_keypoints)
        if self.num_keypoints <= 0:
            raise ValueError('num_keypoints must be positive')
        self.last_components = {}

    def forward(self, pred, heatmap, direction):
        if heatmap.ndim != 4:
            raise ValueError('heatmap target must be [B, K, H, W]')
        b, k, h, w = heatmap.shape
        if k != self.num_keypoints:
            raise ValueError(
                f'heatmap has {k} keypoints, loss expects {self.num_keypoints}')
        if pred.shape != (b, 4 * k, h, w):
            raise ValueError(
                f'prediction shape {tuple(pred.shape)} does not match '
                f'[B, {4 * k}, {h}, {w}]')
        if direction.shape != (b, k, 3):
            raise ValueError(
                f'direction target shape {tuple(direction.shape)} does not '
                f'match [B, {k}, 3]')

        pos_pred = pred[:, :k]
        dir_pred = torch.stack(
            (pred[:, k:2 * k], pred[:, 2 * k:3 * k], pred[:, 3 * k:4 * k]),
            dim=1)  # [B, 3, K, H, W]

        g = heatmap
        d = direction.transpose(1, 2).unsqueeze(-1).unsqueeze(-1)  # [B, 3, K, 1, 1]
        target_dir = g.unsqueeze(1) * d  # [B, 3, K, H, W]

        l_pos = torch.square(pos_pred - g).sum(dim=(2, 3)).mean(dim=1).mean()
        # Sum over (direction c, x, y) -> [B, K], then keypoint-mean, batch-mean.
        l_dir = torch.square(dir_pred - target_dir).sum(
            dim=(1, 3, 4)).mean(dim=1).mean()
        loss = 0.5 * (l_pos + l_dir)

        self.last_components = {
            'geom_pos': l_pos.detach(),
            'geom_ori': l_dir.detach(),
        }
        return loss
