'''
Joint keypoint failure suppression (Joint-Q) heatmap loss.

Training-only extra term on the raw linear heatmap.  It penalizes frames where
several keypoint channels simultaneously keep a far-away competing response.
The main MSE term is the exact existing LossHeatmapMSE path and is never
reweighted by the validity mask.  The added term is computed in FP32 with
autocast disabled and is not detached.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import torch
import torch.nn as nn

from .heatmap_loss import _weighted_heatmap_mse


def _as_finite(value, name, *, lower=None, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    if lower is not None:
        if strict and value <= lower:
            raise ValueError(f'{name} must be > {lower:g}')
        if not strict and value < lower:
            raise ValueError(f'{name} must be >= {lower:g}')
    return value


class LossHeatmapJointQ(nn.Module):
    """L_total = L_mse + Q_WEIGHT * L_joint.

    L_mse is the original spatial-sum / keypoint-mean / batch-mean heatmap MSE.
    L_joint is a within-frame pairwise product of per-point margin deficits
    d_i = relu(m + b_i - a_i) on valid points with a non-empty far region.
    """

    uses_keypoints = True

    def __init__(self, sigma=2.0, input_size=None, q_margin=0.20,
                 q_radius_sigma=3.0, q_weight=1.0, eps=1e-6):
        super(LossHeatmapJointQ, self).__init__()
        if input_size is None:
            raise ValueError('LossHeatmapJointQ requires input_size [W, H]')
        if not isinstance(input_size, (list, tuple)) or len(input_size) != 2:
            raise ValueError('input_size must be [W, H]')
        in_w = _as_finite(input_size[0], 'input_size[0]', lower=0.0, strict=True)
        in_h = _as_finite(input_size[1], 'input_size[1]', lower=0.0, strict=True)
        if in_w <= 1.0 or in_h <= 1.0:
            raise ValueError('input_size sides must be > 1 for UDP mapping')
        self.input_size = (in_w, in_h)
        self.sigma = _as_finite(sigma, 'sigma', lower=0.0, strict=True)
        self.q_margin = _as_finite(q_margin, 'q_margin', lower=0.0)
        self.q_radius_sigma = _as_finite(
            q_radius_sigma, 'q_radius_sigma', lower=0.0, strict=True)
        self.q_weight = _as_finite(q_weight, 'q_weight', lower=0.0)
        self.eps = _as_finite(eps, 'eps', lower=0.0, strict=True)
        self.radius_px = self.q_radius_sigma * self.sigma
        if self.radius_px <= 0.0 or not math.isfinite(self.radius_px):
            raise ValueError('Joint-Q far radius must be finite and positive')
        self.last_components = {}

    def _map_keypoints(self, keypoints, heatmap_size):
        """Vectorized normalized_to_heatmap(..., udp=True, reflect=False)."""
        hm_w = float(heatmap_size[0])
        hm_h = float(heatmap_size[1])
        in_w, in_h = self.input_size
        px = keypoints[..., 0]
        py = keypoints[..., 1]
        in_x = (px >= 0.0) & (px <= 1.0)
        in_y = (py >= 0.0) & (py <= 1.0)
        scale_x = in_w * (hm_w - 1.0) / (in_w - 1.0)
        scale_y = in_h * (hm_h - 1.0) / (in_h - 1.0)
        cx_raw = px * scale_x
        cy_raw = py * scale_y
        cx_in = torch.clamp(cx_raw, 0.0, hm_w - 1.0)
        cy_in = torch.clamp(cy_raw, 0.0, hm_h - 1.0)
        cx = torch.where(in_x, cx_in, cx_raw)
        cy = torch.where(in_y, cy_in, cy_raw)
        return cx, cy, in_x & in_y

    def _far_mask(self, cx, cy, height, width):
        xs = torch.arange(width, device=cx.device, dtype=torch.float32)
        ys = torch.arange(height, device=cx.device, dtype=torch.float32)
        dx = xs.view(1, 1, 1, width) - cx.unsqueeze(-1).unsqueeze(-1)
        dy = ys.view(1, 1, height, 1) - cy.unsqueeze(-1).unsqueeze(-1)
        radius = float(self.radius_px)
        return (dx * dx + dy * dy) > (radius * radius)

    def _point_terms(self, h, g, keypoints):
        """Per-image, per-keypoint Q terms; no detach and no spatial softmax."""
        if h.ndim != 4 or g.shape != h.shape:
            raise ValueError(
                f'heatmap pred/target must be [B,K,H,W] of equal shape, got '
                f'{tuple(h.shape)} and {tuple(g.shape)}')
        if (keypoints.ndim != 3 or keypoints.shape[0] != h.shape[0]
                or keypoints.shape[1] != h.shape[1] or keypoints.shape[2] != 2):
            raise ValueError(
                f'keypoints must be [B,K,2] matching heatmap, got '
                f'{tuple(keypoints.shape)} for heatmap {tuple(h.shape)}')
        if h.shape[1] < 1 or h.shape[2] < 1 or h.shape[3] < 1:
            raise ValueError('heatmap must have positive K, H and W')
        height, width = h.shape[2], h.shape[3]

        cx, cy, in_box = self._map_keypoints(keypoints, (width, height))
        energy = (g * g).sum(dim=(2, 3))
        valid = in_box & (energy > 0.0)

        # Determine v first, then make out-of-box coordinates safe without
        # clamping them back into the valid set.
        cx_safe = torch.where(valid, cx, torch.zeros_like(cx))
        cy_safe = torch.where(valid, cy, torch.zeros_like(cy))
        far = self._far_mask(cx_safe, cy_safe, height, width)
        has_far = far.flatten(2).any(dim=-1)

        numerator = (h * g).sum(dim=(2, 3))
        denominator = (g * g).sum(dim=(2, 3))
        a = numerator / denominator.clamp_min(self.eps)

        # masked_fill + amax keeps negative maxima in an all-negative far
        # region; never multiply the excluded region by zero.
        b_masked = h.masked_fill(~far, float('-inf'))
        b_raw = b_masked.amax(dim=(2, 3))
        b = torch.where(has_far, b_raw, torch.zeros_like(b_raw))

        eligible = valid & has_far
        arg = self.q_margin + b - a
        # Safe value before ReLU for points without a far region / invalid.
        safe_arg = torch.where(eligible, arg, torch.zeros_like(arg))
        d = torch.where(eligible, torch.relu(safe_arg),
                        torch.zeros_like(safe_arg))
        return {
            'cx': cx, 'cy': cy, 'in_box': in_box, 'valid': valid,
            'far': far, 'has_far': has_far, 'a': a, 'b': b,
            'eligible': eligible, 'd': d,
        }

    def _pair_term(self, d, valid):
        """Within-frame strict-upper-triangle d outer-product reduction."""
        if d.ndim != 2 or valid.shape != d.shape:
            raise ValueError(
                f'd and valid must be equal [B,K] tensors, got '
                f'{tuple(d.shape)} and {tuple(valid.shape)}')
        batch, channels = d.shape
        outer = d.unsqueeze(2) * d.unsqueeze(1)
        tri_mask = torch.triu(
            torch.ones(channels, channels, dtype=torch.bool,
                       device=d.device), diagonal=1)
        pair_sum = outer.masked_fill(~tri_mask, 0.0).sum(dim=(1, 2))
        valid_counts = valid.to(d.dtype).sum(dim=1)
        denominator = (valid_counts * (valid_counts - 1.0) * 0.5).clamp_min(1.0)
        per_image = torch.where(
            valid_counts >= 2.0, pair_sum / denominator,
            torch.zeros_like(pair_sum))
        return per_image.mean()

    def _joint_loss(self, x, y, keypoints):
        with torch.autocast(device_type=x.device.type, enabled=False):
            h = x.float()
            g = y.float()
            p = keypoints.float()
            if not torch.isfinite(g).all():
                raise ValueError('heatmap target contains non-finite values')
            if not torch.isfinite(p).all():
                raise ValueError('keypoints contain non-finite values')
            terms = self._point_terms(h, g, p)
            d = terms['d']
            valid = terms['valid']
            joint = self._pair_term(d, valid)

            valid_counts_d = valid.detach().sum(dim=1).to(torch.float32)
            active_counts_d = (d.detach() > 0).sum(dim=1).to(torch.float32)
            info = {
                'q_valid_points': valid_counts_d.mean(),
                'q_active_points': active_counts_d.mean(),
                'q_multi_rate': (active_counts_d >= 2).to(torch.float32).mean(),
            }
        return joint, info

    def forward(self, x, y, keypoints=None):
        if x.ndim != 4:
            raise ValueError(f'heatmap pred must be [B,K,H,W], got {tuple(x.shape)}')
        if y.shape != x.shape:
            raise ValueError(
                f'heatmap target shape {tuple(y.shape)} != pred {tuple(x.shape)}')

        # Main MSE follows the existing autocast/path untouched.
        mse = _weighted_heatmap_mse(x, y, None)
        if self.q_weight == 0.0:
            zero = torch.zeros((), device=mse.device, dtype=torch.float32)
            self.last_components = {
                'q_mse': mse.detach(),
                'q_joint': zero,
                'q_joint_weighted': zero,
                'q_active_points': zero,
                'q_valid_points': zero,
                'q_multi_rate': zero,
                'q_joint_over_mse': zero,
            }
            return mse

        if keypoints is None:
            raise ValueError('LossHeatmapJointQ requires normalized keypoints')
        joint, info = self._joint_loss(x, y, keypoints)
        weighted = self.q_weight * joint
        total = mse + weighted
        mse_d = mse.detach().float()
        weighted_d = weighted.detach().float()
        self.last_components = {
            'q_mse': mse.detach(),
            'q_joint': joint.detach(),
            'q_joint_weighted': weighted.detach(),
            'q_active_points': info['q_active_points'].detach(),
            'q_valid_points': info['q_valid_points'].detach(),
            'q_multi_rate': info['q_multi_rate'].detach(),
            'q_joint_over_mse': weighted_d / mse_d.clamp_min(self.eps),
        }
        return total
