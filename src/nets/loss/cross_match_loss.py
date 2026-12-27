'''
Training-only cross-view keypoint retrieval loss (MiDGeom-CrossMatch).

The main heatmap MSE is unchanged.  For every source image a, its partner b is
the other valid batch sample with the largest viewing-direction cosine
(v = normalize(-rotationmatrix @ translation), object-to-camera R = M^T).
For each keypoint, the source feature is bilinearly sampled at the continuous
GT heatmap coordinate and matched against all target feature positions with a
temperature-scaled cosine softmax.  The target is the normalized GT Gaussian
heatmap of the same keypoint on image b:

    L_match = mean_valid KL(T_b || P_{a->b})

There are no learnable parameters and neither side of the matching features is
detached.  The loss returns the raw KL mean plus two detached diagnostics:
the valid pair/keypoint fraction and the mean viewing-direction angle (deg)
over effective source images.  Production supplies temperature and spatial
size from the config; the default math matches the documented implementation.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .middle_geometry_loss import normalized_to_heatmap_torch


def cross_match(z, keypoints, rotationmatrix, translation, heatmap,
                tau=0.07, input_size=(448, 448)):
    """Cross-view keypoint retrieval KL on the second-GELU feature map ``z``.

    Args:
        z: [B, C, H, W] feature map after the second GELU.
        keypoints: [B, K, 2] normalized crop coordinates.
        rotationmatrix: [B, 3, 3] GT object-to-camera rotation matrix M.
        translation: [B, 3] GT translation t (metres).
        heatmap: [B, K, H, W] original GT Gaussian heatmap target.
        tau: positive softmax temperature.
        input_size: [W, H] input size used by the UDP coordinate mapping.

    Returns:
        loss: scalar mean KL over valid (pair, keypoint) entries; a
            differentiable zero when there is no valid entry.
        valid_fraction: detached scalar share of valid (pair, keypoint) entries
            out of B * K.
        pair_deg: detached mean viewing-direction angle (degrees) over source
            images with an effective partner.
    """
    if not torch.is_tensor(z) or z.ndim != 4:
        raise ValueError('cross_match z must be [B, C, H, W]')
    n, c, h, w = z.shape
    if keypoints.ndim != 3 or keypoints.shape[-1] != 2:
        raise ValueError('cross_match keypoints must be [B, K, 2]')
    k = keypoints.shape[1]
    if keypoints.shape[0] != n:
        raise ValueError('cross_match keypoints batch size differs from z')
    if heatmap.ndim != 4 or heatmap.shape[0] != n or heatmap.shape[1] != k \
            or tuple(heatmap.shape[-2:]) != (h, w):
        raise ValueError(
            f'cross_match heatmap must be [B, K, H, W] matching z, got '
            f'{tuple(heatmap.shape)}')
    if rotationmatrix.ndim != 3 or tuple(rotationmatrix.shape) != (n, 3, 3):
        raise ValueError('cross_match rotationmatrix must be [B, 3, 3]')
    if translation.numel() != n * 3:
        raise ValueError('cross_match translation must hold B * 3 values')
    if isinstance(tau, bool) or not isinstance(tau, (int, float)) \
            or not math.isfinite(float(tau)) or float(tau) <= 0.0:
        raise ValueError('cross_match tau must be a finite positive number')
    if input_size is None or len(input_size) != 2:
        raise ValueError('cross_match input_size must be [W, H]')

    with torch.autocast(device_type=z.device.type, enabled=False):
        f, p = z.float(), keypoints.float()
        M = rotationmatrix.float()
        t = translation.float().reshape(n, 3, 1)
        r = -(M @ t).squeeze(-1)
        length = r.norm(dim=-1)
        ok = torch.isfinite(length) & (length > 1e-6)
        v = F.normalize(torch.where(ok[:, None], r, 0.), dim=-1, eps=1e-6)
        pair = ok[:, None] & ok[None, :]
        pair.fill_diagonal_(False)
        sim = (v @ v.T).masked_fill(~pair, -torch.inf)
        val, b = sim.max(dim=1)
        has = torch.isfinite(val)
        inside = (torch.isfinite(p) & (p >= 0) & (p <= 1)).all(-1)
        xy = normalized_to_heatmap_torch(
            torch.where(inside[..., None], p, 0.), input_size, [w, h],
            udp=True, reflect=False)
        grid = (2 * xy / xy.new_tensor([w - 1, h - 1]) - 1).unsqueeze(2)
        q = F.grid_sample(f, grid, mode="bilinear", padding_mode="zeros",
                          align_corners=True).squeeze(-1).transpose(1, 2)
        q = F.normalize(q, dim=-1, eps=1e-6)
        keys = F.normalize(f.flatten(2), dim=1, eps=1e-6)
        logits = torch.bmm(q, keys.index_select(0, b)) / float(tau)
        g = heatmap.float().flatten(2)
        mass = g.sum(-1)
        point = inside & torch.isfinite(mass) & (mass > 0)
        keep = has[:, None] & point & point[b]
        target = torch.where(keep[..., None], g[b], 0.)
        denom = torch.where(keep, mass[b], 1.)
        target = target / denom[..., None]
        kl = F.kl_div(logits.log_softmax(-1), target, reduction="none").sum(-1)
        loss = torch.where(keep, kl, 0.).sum() / keep.sum().clamp_min(1)
        angle = torch.where(has, val.clamp(-1, 1).acos().rad2deg(), 0.)
        return (loss, keep.float().mean().detach(),
                (angle.sum() / has.sum().clamp_min(1)).detach())


class LossCrossMatch(nn.Module):
    """Parameter-free wrapper around :func:`cross_match` for config wiring."""

    def __init__(self, temperature=0.07, input_size=(448, 448)):
        super(LossCrossMatch, self).__init__()
        value = float(temperature)
        if isinstance(temperature, bool) or not math.isfinite(value) \
                or value <= 0.0:
            raise ValueError('cross match temperature must be finite and positive')
        if input_size is None or len(input_size) != 2:
            raise ValueError('cross match input_size must be [W, H]')
        self.temperature = value
        self.input_size = (float(input_size[0]), float(input_size[1]))

    def forward(self, z, keypoints, rotationmatrix, translation, heatmap):
        return cross_match(
            z, keypoints, rotationmatrix, translation, heatmap,
            tau=self.temperature, input_size=self.input_size)
