'''
Pair-Split / Pair-Affine heatmap heads (research only).

Both variants share one Position Decoder on the final backbone feature
V = features[0] ([B, 384, 28, 28]) and reconstruct 11 ordered heatmaps from
shared pair-position maps S[4], identity probabilities P[4] and attachment
maps A[3]:

    H_I = S * P,  H_J = S * (1 - P),  H_8:11 = A

Fixed body pairs I=[0,1,4,5], J=[2,3,6,7] and attachments 8-10 are imported
from the original Pair-R head so the index layout stays unique.

Pair-Split predicts identity logits with an independent spatial decoder
(28 -> 56, then bilinear upsample of logits to 112, then sigmoid).
Pair-Affine predicts per-pair affine coefficients theta[B,4,3] and evaluates
P(x,y) = sigmoid(a*x + b*y + c) on a fixed [-1, 1] heatmap grid.

Training keeps the Pair-R losses:
    L_total = L_main + R_PAIR_WEIGHT * L_pair + R_ASSIGN_WEIGHT * L_assign
Inference returns the reconstructed 11-channel heatmap.  Training-only
targets (heatmap, keypoints) are read only in the loss path.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers import LayerNorm2d
from ..loss import build_loss
from .vitpose import _deconv_padding
from .vitpose_pair_r import (
    ATTACHMENT_INDICES,
    GROUPED_ORDER,
    PAIR_I,
    PAIR_J,
    reconstruct_heatmaps,
)

EPS = 1e-6
HEATMAP_SIZE = 112
NUM_PAIRS = 4
NUM_ATTACHMENTS = 3
POSITION_CHANNELS = NUM_PAIRS + NUM_ATTACHMENTS  # 7
PAIR_VARIANTS = ('split', 'affine')


def _as_finite_nonneg(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f'{name} must be finite and nonnegative')
    return float(value)


def make_affine_coordinate_grid(size=HEATMAP_SIZE):
    """Fixed FP32 grid [3, H, W] with channels [x, y, 1] on [-1, 1]."""
    size = int(size)
    axis = torch.linspace(-1.0, 1.0, size, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    return torch.stack((xx, yy, torch.ones_like(xx)), dim=0)


def compute_pair_core_losses(H, S, D, heatmap, keypoints, main_loss,
                             pair_i=PAIR_I, pair_j=PAIR_J):
    """Shared Pair-R / Pair-Split / Pair-Affine loss math in FP32.

    Returns a dict of connected tensors: l_main, l_pair, l_assign, valid,
    valid_count, T, t_sum.  Does not apply pair/assign weights.
    """
    if heatmap.ndim != 4 or keypoints.ndim != 3:
        raise ValueError('pair losses need heatmap [B,11,H,W] and keypoints [B,11,2]')
    G = heatmap.float()
    p = keypoints.float()
    device = G.device
    i_idx = torch.as_tensor(list(pair_i), dtype=torch.long, device=device)
    j_idx = torch.as_tensor(list(pair_j), dtype=torch.long, device=device)

    in_bounds = ((p[..., 0] >= 0.0) & (p[..., 0] <= 1.0)
                 & (p[..., 1] >= 0.0) & (p[..., 1] <= 1.0))
    energy = G.sum(dim=(2, 3))
    v = in_bounds & (energy > 0.0)

    l_main = main_loss(H, G)
    G_i = G.index_select(1, i_idx)
    G_j = G.index_select(1, j_idx)
    T = G_i + G_j
    l_pair = (S - T).square().sum(dim=(2, 3)).mean()

    ell_num = (G_i * F.softplus(-D) + G_j * F.softplus(D)).sum(dim=(2, 3))
    t_sum = T.sum(dim=(2, 3))
    ell = ell_num / torch.clamp(t_sum, min=EPS)

    valid = (v.index_select(1, i_idx) & v.index_select(1, j_idx))
    valid_f = valid.float()
    valid_count = valid_f.sum(dim=1)
    per_image = (ell * valid_f).sum(dim=1) / torch.clamp(valid_count, min=1.0)
    l_assign = per_image.mean()
    return {
        'l_main': l_main,
        'l_pair': l_pair,
        'l_assign': l_assign,
        'valid': valid,
        'valid_f': valid_f,
        'valid_count': valid_count,
        'T': T,
        't_sum': t_sum,
        'G': G,
        'p': p,
    }


class PairPositionDecoder(nn.Module):
    """Shared ViTPose two-stage decoder with a 7-channel linear output."""

    def __init__(self, in_channels, mid_channels=128, act='gelu',
                 deconv_kernel=4, deconv_bias=False, init='vitpose'):
        super(PairPositionDecoder, self).__init__()
        kernel = int(deconv_kernel)
        padding = _deconv_padding(kernel)
        bias = bool(deconv_bias)
        self.deconv1 = nn.ConvTranspose2d(
            int(in_channels), int(mid_channels), kernel_size=kernel, stride=2,
            padding=padding, bias=bias)
        self.norm1 = LayerNorm2d(int(mid_channels))
        self.deconv2 = nn.ConvTranspose2d(
            int(mid_channels), int(mid_channels), kernel_size=kernel, stride=2,
            padding=padding, bias=bias)
        self.norm2 = LayerNorm2d(int(mid_channels))
        if act == 'gelu':
            self.act1 = nn.GELU()
            self.act2 = nn.GELU()
        elif act == 'relu':
            self.act1 = nn.ReLU(inplace=True)
            self.act2 = nn.ReLU(inplace=True)
        else:
            raise ValueError(f'Unsupported ViTPose head activation: {act}')
        self.position_head = nn.Conv2d(
            int(mid_channels), POSITION_CHANNELS, kernel_size=1, bias=True)
        if init == 'vitpose':
            for conv in (self.deconv1, self.deconv2, self.position_head):
                nn.init.normal_(conv.weight, std=0.001)
                if conv.bias is not None:
                    nn.init.zeros_(conv.bias)
        elif init != 'torch':
            raise ValueError(f'Unknown ViTPose initialization: {init}')

    def forward(self, V):
        x = self.act1(self.norm1(self.deconv1(V)))
        f_pos = self.act2(self.norm2(self.deconv2(x)))
        raw_pos = self.position_head(f_pos)
        return raw_pos[:, 0:NUM_PAIRS], raw_pos[:, NUM_PAIRS:], f_pos


class SplitIdentityPredictor(nn.Module):
    """Independent spatial identity decoder; reads only V."""

    def __init__(self, in_channels):
        super(SplitIdentityPredictor, self).__init__()
        self.identity_deconv = nn.ConvTranspose2d(
            int(in_channels), 64, kernel_size=4, stride=2, padding=1,
            bias=False)
        self.identity_norm = LayerNorm2d(64)
        self.identity_act = nn.GELU()
        self.identity_output = nn.Conv2d(64, NUM_PAIRS, kernel_size=1, bias=True)
        nn.init.xavier_uniform_(self.identity_deconv.weight)
        nn.init.ones_(self.identity_norm.norm.weight)
        nn.init.zeros_(self.identity_norm.norm.bias)
        nn.init.normal_(self.identity_output.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.identity_output.bias)

    def forward(self, V):
        f_id = self.identity_act(self.identity_norm(self.identity_deconv(V)))
        d_low = self.identity_output(f_id)
        return d_low, f_id


class AffineIdentityPredictor(nn.Module):
    """Per-pair affine identity field from V; grid is a non-trainable buffer."""

    def __init__(self, in_channels, heatmap_size=HEATMAP_SIZE):
        super(AffineIdentityPredictor, self).__init__()
        self.heatmap_size = int(heatmap_size)
        self.geometry_pool = nn.AvgPool2d(kernel_size=4, stride=4)
        self.geometry_proj = nn.Conv2d(
            int(in_channels), 64, kernel_size=1, bias=False)
        self.geometry_norm = nn.LayerNorm(64 * 7 * 7)
        self.geometry_fc1 = nn.Linear(64 * 7 * 7, 128, bias=True)
        self.geometry_act = nn.GELU()
        self.geometry_fc2 = nn.Linear(128, NUM_PAIRS * 3, bias=True)
        nn.init.xavier_uniform_(self.geometry_proj.weight)
        nn.init.ones_(self.geometry_norm.weight)
        nn.init.zeros_(self.geometry_norm.bias)
        nn.init.xavier_uniform_(self.geometry_fc1.weight)
        nn.init.zeros_(self.geometry_fc1.bias)
        nn.init.normal_(self.geometry_fc2.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.geometry_fc2.bias)
        self.register_buffer(
            'coordinate_grid',
            make_affine_coordinate_grid(self.heatmap_size),
            persistent=False)

    def forward(self, V):
        # Pool / 1x1 projection may run under BF16 autocast; the geometry MLP
        # and affine field stay in FP32.
        x = self.geometry_pool(V)
        x = self.geometry_proj(x)
        device_type = V.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            x = x.float().flatten(1)
            x = self.geometry_act(self.geometry_fc1(self.geometry_norm(x)))
            theta = self.geometry_fc2(x).reshape(V.shape[0], NUM_PAIRS, 3)
        return theta


class ViTPosePairHead(nn.Module):
    """Shared position decoder + Split or Affine identity predictor."""

    def __init__(self, in_channels, num_keypoints, variant,
                 mid_channels=128, act='gelu', deconv_kernel=4,
                 deconv_bias=False, init='vitpose', target_key='heatmap',
                 loss_name='mse', loss_tag='hmap', loss_kwargs=None,
                 pair_weight=0.10, assign_weight=0.25):
        super(ViTPosePairHead, self).__init__()
        variant = str(variant)
        if variant not in PAIR_VARIANTS:
            raise ValueError(
                f"PAIR_VARIANT must be 'split' or 'affine', got {variant!r}")
        if loss_name != 'mse':
            raise ValueError("Pair head keeps the original 'mse' main loss")
        if int(num_keypoints) != 11 or int(in_channels) != 384 \
                or int(mid_channels) != 128:
            raise ValueError(
                'Pair head expects 11 keypoints, in_channels=384 and '
                'mid_channels=128')
        if loss_kwargs:
            raise ValueError(
                'Pair head keeps unweighted LossHeatmapMSE (no point_weights)')
        self.variant = variant
        self.target_key = target_key
        self.loss_tag = loss_tag
        self.pair_weight = _as_finite_nonneg(pair_weight, 'pair_weight')
        self.assign_weight = _as_finite_nonneg(assign_weight, 'assign_weight')
        self.num_pairs = NUM_PAIRS
        self.num_keypoints_r = int(num_keypoints)
        self.i_idx = list(PAIR_I)
        self.j_idx = list(PAIR_J)
        self.group_order = list(GROUPED_ORDER)
        self.last_loss_terms = None

        # Position decoder is built first so Split and Affine share the same
        # initialization under one seed.  The identity / geometry branch is
        # constructed afterwards and the CPU RNG is restored so the later
        # data stream does not depend on the extra branch.
        self.position = PairPositionDecoder(
            in_channels, mid_channels=mid_channels, act=act,
            deconv_kernel=deconv_kernel, deconv_bias=deconv_bias, init=init)
        rng_state = torch.random.get_rng_state()
        try:
            if variant == 'split':
                self.identity = SplitIdentityPredictor(in_channels)
            else:
                self.identity = AffineIdentityPredictor(in_channels)
        finally:
            torch.random.set_rng_state(rng_state)

        self.loss = build_loss(loss_name)

    def _identity_from_v(self, V, out_hw):
        if self.variant == 'split':
            d_low, f_id = self.identity(V)
            device_type = V.device.type
            with torch.autocast(device_type=device_type, enabled=False):
                d_low_32 = d_low.float()
                D = F.interpolate(
                    d_low_32, size=(HEATMAP_SIZE, HEATMAP_SIZE),
                    mode='bilinear', align_corners=True)
                if tuple(D.shape[-2:]) != tuple(out_hw):
                    raise ValueError(
                        f'split identity map {tuple(D.shape)} does not match '
                        f'heatmap {tuple(out_hw)}')
                P = torch.sigmoid(D)
            return {
                'D_low': d_low_32, 'D': D, 'P': P, 'F_id': f_id,
                'theta': None,
            }
        theta = self.identity(V)
        device_type = V.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            theta_32 = theta.float()
            grid = self.identity.coordinate_grid.float()
            if tuple(grid.shape[-2:]) != tuple(out_hw):
                raise ValueError(
                    f'affine grid {tuple(grid.shape)} does not match heatmap '
                    f'{tuple(out_hw)}')
            D = torch.einsum('bkc,chw->bkhw', theta_32, grid)
            P = torch.sigmoid(D)
        return {
            'D_low': None, 'D': D, 'P': P, 'F_id': None, 'theta': theta_32,
        }

    def _forward_parts(self, features):
        if not isinstance(features, (list, tuple)) or len(features) == 0:
            raise ValueError('Pair head expects features[0] from the backbone')
        V = features[0]
        S, A, f_pos = self.position(V)
        out_hw = (int(S.shape[-2]), int(S.shape[-1]))
        ident = self._identity_from_v(V, out_hw)
        device_type = V.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            S32 = S.float()
            A32 = A.float()
            H = reconstruct_heatmaps(S32, ident['P'], A32)
        parts = {
            'V': V, 'F_pos': f_pos, 'S': S32, 'A': A32, 'H': H,
            'D': ident['D'], 'P': ident['P'], 'D_low': ident['D_low'],
            'F_id': ident['F_id'], 'theta': ident['theta'],
        }
        return parts

    def decode(self, features):
        return self._forward_parts(features)['H']

    def _validate_targets(self, heatmap, keypoints, expected_shape):
        if not torch.is_tensor(heatmap) or not torch.is_tensor(keypoints):
            raise ValueError(
                'Pair training needs tensor heatmap and keypoints targets')
        if heatmap.ndim != 4:
            raise ValueError(
                f'heatmap target must be [B,11,H,W], got {tuple(heatmap.shape)}')
        if keypoints.ndim != 3 or keypoints.shape[1:] != (self.num_keypoints_r, 2):
            raise ValueError(
                f'keypoints target must be [B,11,2], got {tuple(keypoints.shape)}')
        if heatmap.shape[1] != self.num_keypoints_r:
            raise ValueError(
                f'heatmap target has {heatmap.shape[1]} channels, expected 11')
        if tuple(heatmap.shape) != tuple(expected_shape):
            raise ValueError(
                f'heatmap target shape {tuple(heatmap.shape)} does not match '
                f'prediction {tuple(expected_shape)}')
        if keypoints.shape[0] != heatmap.shape[0]:
            raise ValueError('keypoints and heatmap batch sizes differ')
        if not torch.isfinite(heatmap).all():
            raise ValueError('heatmap target contains non-finite values')
        if not torch.isfinite(keypoints).all():
            raise ValueError('keypoints target contains non-finite values')
        return heatmap.float(), keypoints.float()

    def _training_loss(self, parts, heatmap, keypoints):
        device_type = parts['H'].device.type
        with torch.autocast(device_type=device_type, enabled=False):
            return self._training_loss_fp32(parts, heatmap, keypoints)

    def _training_loss_fp32(self, parts, heatmap, keypoints):
        self._validate_targets(heatmap, keypoints, parts['H'].shape)
        core = compute_pair_core_losses(
            parts['H'], parts['S'], parts['D'], heatmap, keypoints, self.loss)
        l_main = core['l_main']
        l_pair = core['l_pair']
        l_assign = core['l_assign']
        total = (l_main + self.pair_weight * l_pair
                 + self.assign_weight * l_assign)

        with torch.no_grad():
            D_det = parts['D'].detach()
            P_det = torch.sigmoid(D_det)
            entropy = F.softplus(D_det) - P_det * D_det
            ent_pair = ((core['T'].detach() * entropy).sum(dim=(2, 3))
                        / torch.clamp(core['t_sum'].detach(), min=EPS))
            ent_image = ((ent_pair * core['valid_f']).sum(dim=1)
                         / torch.clamp(core['valid_count'], min=1.0))
            entropy_mean = ent_image.mean()
            valid_pairs_mean = core['valid_count'].mean()

        terms = {
            self.loss_tag: total.detach(),
            'pair_main': l_main.detach(),
            'pair_position': l_pair.detach(),
            'pair_assignment': l_assign.detach(),
            'pair_position_weighted': (self.pair_weight * l_pair).detach(),
            'pair_assignment_weighted': (self.assign_weight * l_assign).detach(),
            'pair_valid_count': valid_pairs_mean.detach(),
            'pair_assignment_entropy': entropy_mean.detach(),
        }
        if self.variant == 'affine':
            with torch.no_grad():
                theta = parts['theta'].detach()
                slope = torch.sqrt(
                    theta[..., 0].square() + theta[..., 1].square())
                terms['affine_slope_norm'] = slope.mean().detach()
        self.last_loss_terms = None
        return total, terms

    def forward(self, features, context=None, **targets):
        parts = self._forward_parts(features)
        if targets:
            if self.target_key not in targets:
                raise KeyError(
                    f'{self.target_key!r} target is missing for the Pair heatmap head')
            if 'keypoints' not in targets:
                raise KeyError(
                    "'keypoints' target is missing for the Pair training loss")
            return self._training_loss(
                parts, targets[self.target_key], targets['keypoints'])
        return parts['H']


class PairSplitHead(ViTPosePairHead):
    def __init__(self, in_channels, num_keypoints, **kwargs):
        super(PairSplitHead, self).__init__(
            in_channels, num_keypoints, variant='split', **kwargs)


class PairAffineHead(ViTPosePairHead):
    def __init__(self, in_channels, num_keypoints, **kwargs):
        super(PairAffineHead, self).__init__(
            in_channels, num_keypoints, variant='affine', **kwargs)


__all__ = [
    'ViTPosePairHead',
    'PairSplitHead',
    'PairAffineHead',
    'PairPositionDecoder',
    'SplitIdentityPredictor',
    'AffineIdentityPredictor',
    'PAIR_VARIANTS',
    'HEATMAP_SIZE',
    'make_affine_coordinate_grid',
    'compute_pair_core_losses',
    'reconstruct_heatmaps',
    'PAIR_I',
    'PAIR_J',
    'ATTACHMENT_INDICES',
    'GROUPED_ORDER',
]
