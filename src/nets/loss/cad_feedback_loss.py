'''
Training-only readout loss for MiDGeom-CADFeedback.

L_coord = SmoothL1(q, q_gt, beta=1.0, reduction='mean')
L_depth = SmoothL1(14*g, 14*g_gt, beta=1.0, reduction='mean')
L_read  = L_coord + L_depth

q_gt is the raw continuous crop-pixel coordinate mapped to the 28x28 token
grid: q_gt = (keypoints * 448 - 223.5) / 16 (no clamp, no reflection, no UDP
heatmap round-trip).  Depth follows the repository projection convention
R = rotationmatrix.T, X_cam = R @ X + t, Z_center = (R @ mu + t)_z and
g_gt = rho * R[2,:] / Z_center.  GT is not clipped silently.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers.cad_feedback import (
    CAD_DEPTH_SCALE,
    CAD_IMAGE_CENTER,
    CAD_INPUT_SIZE,
    CAD_PATCH_SIZE,
)


def compute_cad_targets(keypoints, rotationmatrix, translation, mu, rho):
    """Return (q_gt [B,11,2], g_gt [B,3], s_gt [B,11]) in FP32."""
    kp = keypoints.float()
    p_crop = kp * CAD_INPUT_SIZE
    q_gt = (p_crop - CAD_IMAGE_CENTER) / CAD_PATCH_SIZE

    rot = rotationmatrix.float().transpose(-1, -2)
    trans = translation.float().reshape(-1, 3)
    mu32 = mu.float().to(device=q_gt.device).reshape(3)
    rho32 = rho.float().to(device=q_gt.device)
    center_cam = torch.matmul(rot, mu32.view(1, 3, 1)).squeeze(-1) + trans
    z_center = center_cam[:, 2]
    g_gt = rho32 * rot[:, 2, :] / z_center.unsqueeze(1)
    return q_gt, g_gt, z_center


class LossCadReadout(nn.Module):
    """Readout coordinate/depth SmoothL1 loss (training only)."""

    def __init__(self, beta=1.0, depth_scale=CAD_DEPTH_SCALE):
        super(LossCadReadout, self).__init__()
        self.beta = float(beta)
        self.depth_scale = float(depth_scale)
        if self.beta <= 0.0:
            raise ValueError('CAD readout SmoothL1 beta must be positive')
        self.last_components = {}

    def forward(self, q, g, keypoints, rotationmatrix, translation, mu, rho):
        device_type = q.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            q_gt, g_gt, _ = compute_cad_targets(
                keypoints, rotationmatrix, translation, mu, rho)
            q32 = q.float()
            g32 = g.float()
            if q32.shape != q_gt.shape:
                raise ValueError(
                    f'q shape {tuple(q32.shape)} != q_gt {tuple(q_gt.shape)}')
            if g32.shape != g_gt.shape:
                raise ValueError(
                    f'g shape {tuple(g32.shape)} != g_gt {tuple(g_gt.shape)}')
            l_coord = F.smooth_l1_loss(
                q32, q_gt, beta=self.beta, reduction='mean')
            l_depth = F.smooth_l1_loss(
                self.depth_scale * g32, self.depth_scale * g_gt,
                beta=self.beta, reduction='mean')
        self.last_components = {
            'cad_coord_loss': l_coord.detach(),
            'cad_depth_loss': l_depth.detach(),
        }
        return l_coord + l_depth


__all__ = [
    'LossCadReadout',
    'compute_cad_targets',
]
