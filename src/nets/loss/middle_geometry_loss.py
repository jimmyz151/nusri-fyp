'''
Training-only geometry auxiliary losses.

Channel layout of the 4K-channel prediction/target:
  [0:K]     position heatmaps G_i
  [K:2K]    x-direction channels G_i * d_ix
  [2K:3K]   y-direction channels G_i * d_iy
  [3K:4K]   z-direction channels G_i * d_iz

L_aux = 0.5 * (L_pos + L_dir)
L_pos = mean_(b,i) sum_(x,y) (H_pred - G)^2

Two direction supervision forms share the same channel layout and reduction:
  B / D (gaussian target):
    L_dir = mean_(b,i) sum_(x,y) sum_(c=x,y,z) (V_pred_c - G*d_c)^2
  C / E (spatially weighted):
    L_dir = mean_(b,i) sum_(x,y) G^2 sum_(c=x,y,z) (V_pred_c - d_c)^2
using the same spatial-sum / keypoint-mean / batch-mean reduction as the
heatmap MSE.  The channel dimensions are never averaged together.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn


def _validate_inputs(pred, heatmap, direction, num_keypoints):
    if heatmap.ndim != 4:
        raise ValueError('heatmap target must be [B, K, H, W]')
    b, k, h, w = heatmap.shape
    if k != num_keypoints:
        raise ValueError(
            f'heatmap has {k} keypoints, loss expects {num_keypoints}')
    if pred.shape != (b, 4 * k, h, w):
        raise ValueError(
            f'prediction shape {tuple(pred.shape)} does not match '
            f'[B, {4 * k}, {h}, {w}]')
    if direction.shape != (b, k, 3):
        raise ValueError(
            f'direction target shape {tuple(direction.shape)} does not '
            f'match [B, {k}, 3]')
    return b, k, h, w


def _split_prediction(pred, k):
    pos_pred = pred[:, :k]
    dir_pred = torch.stack(
        (pred[:, k:2 * k], pred[:, 2 * k:3 * k], pred[:, 3 * k:4 * k]),
        dim=1)  # [B, 3, K, H, W]
    return pos_pred, dir_pred


class LossGeomDirectionMSE(nn.Module):
    """Gaussian-modulated direction target MSE (MiDGeom-B / D / E)."""

    def __init__(self, num_keypoints=11):
        super(LossGeomDirectionMSE, self).__init__()
        self.num_keypoints = int(num_keypoints)
        if self.num_keypoints <= 0:
            raise ValueError('num_keypoints must be positive')
        self.last_components = {}

    def forward(self, pred, heatmap, direction):
        b, k, h, w = _validate_inputs(
            pred, heatmap, direction, self.num_keypoints)

        pos_pred, dir_pred = _split_prediction(pred, k)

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


class LossGeomDirectionWeightedMSE(nn.Module):
    """Spatially weighted direction MSE (MiDGeom-C / E).

    ``L_dir = mean_(b,i) sum_(x,y) G_i(x,y)^2 ||V_i(x,y) - d_i||_2^2``.
    The target vector is the pure unit direction ``d_i`` everywhere inside the
    keypoint support; the squared Gaussian is only a spatial weight.
    """

    def __init__(self, num_keypoints=11):
        super(LossGeomDirectionWeightedMSE, self).__init__()
        self.num_keypoints = int(num_keypoints)
        if self.num_keypoints <= 0:
            raise ValueError('num_keypoints must be positive')
        self.last_components = {}

    def forward(self, pred, heatmap, direction):
        b, k, h, w = _validate_inputs(
            pred, heatmap, direction, self.num_keypoints)

        pos_pred, dir_pred = _split_prediction(pred, k)

        g = heatmap
        d = direction.transpose(1, 2).unsqueeze(-1).unsqueeze(-1)  # [B, 3, K, 1, 1]
        weights = torch.square(g).unsqueeze(1)  # [B, 1, K, H, W]
        diff = torch.square(dir_pred - d)  # [B, 3, K, H, W]

        l_pos = torch.square(pos_pred - g).sum(dim=(2, 3)).mean(dim=1).mean()
        # Sum over (direction c, x, y) -> [B, K], then keypoint-mean, batch-mean.
        l_dir = (weights * diff).sum(dim=(1, 3, 4)).mean(dim=1).mean()
        loss = 0.5 * (l_pos + l_dir)

        self.last_components = {
            'geom_pos': l_pos.detach(),
            'geom_ori': l_dir.detach(),
        }
        return loss


class LossGeomDirectionGlobalMSE(nn.Module):
    """Gaussian-modulated direction MSE + scaled global outer-product term (O).

    Keeps the original L_pos and L_dir reductions unchanged.  Adds, per sample
    and only inside the training loss, a GT-direction pairwise term:
      E_i = sum_xy G_i^2, m_i = 1[E_i > eps], k = sum_i m_i, n = max(k, 1)
      p_i = sum_xy(G_i V_i) / max(E_i, eps)
      C = sum_i m_i (p_i - d_i) d_i^T / n
      s = sum_i m_i E_i / n
      L_global_scaled = mean_batch(s * sum_ab C_ab^2)
      L_dir_new = 0.8 L_dir + 0.2 L_global_scaled
      L_geo = 0.5 (L_pos + L_dir_new)
    The new term is computed in FP32 without autocast; V is not detached.
    """

    def __init__(self, num_keypoints=11, global_mix=0.2, eps=1e-6):
        super(LossGeomDirectionGlobalMSE, self).__init__()
        self.num_keypoints = int(num_keypoints)
        if self.num_keypoints <= 0:
            raise ValueError('num_keypoints must be positive')
        self.global_mix = float(global_mix)
        self.eps = float(eps)
        if self.global_mix < 0.0 or self.global_mix > 1.0:
            raise ValueError('global_mix must be in [0, 1]')
        if self.eps <= 0.0:
            raise ValueError('eps must be positive')
        self.last_components = {}

    def _global_term(self, dir_pred, g, d):
        # 新项固定 FP32：关闭 autocast 并把输入与矩阵运算显式升到 FP32。
        with torch.amp.autocast(device_type=dir_pred.device.type, enabled=False):
            v = dir_pred.transpose(1, 2).float()  # [B, K, 3, H, W]
            g32 = g.float()                       # [B, K, H, W]
            d32 = d.float()                       # [B, K, 3]
            eps = self.eps

            e = torch.square(g32).sum(dim=(2, 3))                 # [B, K]
            m = (e > eps).to(g32.dtype)                           # [B, K]
            n = m.sum(dim=1).clamp_min(1.0)                       # [B]
            # sum_xy(G_i V_i): broadcast G over 3 vector components.
            p = (g32.unsqueeze(2) * v).sum(dim=(3, 4)) \
                / torch.clamp(e, min=eps).unsqueeze(-1)           # [B, K, 3]
            diff = (p - d32) * m.unsqueeze(-1)                    # [B, K, 3]
            cmat = torch.einsum('bki,bkj->bij', diff, d32) \
                / n[:, None, None]                                # [B, 3, 3]
            s = (m * e).sum(dim=1) / n                            # [B]
            per_sample = s * torch.square(cmat).sum(dim=(1, 2))   # [B]
            return per_sample.mean()

    def forward(self, pred, heatmap, direction):
        b, k, h, w = _validate_inputs(
            pred, heatmap, direction, self.num_keypoints)

        pos_pred, dir_pred = _split_prediction(pred, k)

        g = heatmap
        d = direction.transpose(1, 2).unsqueeze(-1).unsqueeze(-1)  # [B, 3, K, 1, 1]
        target_dir = g.unsqueeze(1) * d  # [B, 3, K, H, W]

        l_pos = torch.square(pos_pred - g).sum(dim=(2, 3)).mean(dim=1).mean()
        # 原 L_dir 直接复用 H 的定义与 reduction。
        l_dir = torch.square(dir_pred - target_dir).sum(
            dim=(1, 3, 4)).mean(dim=1).mean()

        l_global = self._global_term(dir_pred, g, direction)
        if self.global_mix == 0.0:
            l_dir_new = l_dir
        else:
            l_dir_new = ((1.0 - self.global_mix) * l_dir
                         + self.global_mix * l_global)
        loss = 0.5 * (l_pos + l_dir_new)

        self.last_components = {
            'geom_pos': l_pos.detach(),
            'geom_ori': l_dir.detach(),
            'geom_global': l_global.detach(),
            'geom_global_weighted': 0.01 * l_global.detach(),
            'geom_ori_mixed': l_dir_new.detach(),
            'geom_net_delta': 0.01 * (l_global.detach() - l_dir.detach()),
        }
        return loss
