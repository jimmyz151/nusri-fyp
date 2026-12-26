'''
Probabilistic Pair-Transport helpers for the Pair-R heatmap head (research only).

The pair-R shared position map S0 has no explicit mechanism to move evidence
from one endpoint of a body pair to the other.  Pair-Transport adds:

    m = (p_i + p_j) / 2,   q = 2 m = p_i + p_j   (continuous heatmap coords)
    C = spatial softmax over a 223x223 grid of q  (per sample, per pair)
    M(x) = sum_y C(x + y) * relu(S0)(y)           (2-D cross-correlation via FFT)
    delta_S = relu(alpha * M - relu(S0))
    S = S0 + delta_S

`q` lives on the doubled grid [0, 222] because each heatmap coordinate is in
[0, 111].  The FFT size 224 with right/bottom zero padding avoids circular
wrap-around for the required output region x in [0, 111]^2 and y in
[0, 111]^2 (x + y <= 222).  All new arithmetic runs in FP32 with autocast
disabled; gradients never detach C or the source evidence E = relu(S0).
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..loss.middle_geometry_loss import normalized_to_heatmap_torch

HEATMAP_SIZE = 112
MIDPOINT_GRID = 223       # q = p_i + p_j in [0, 222] on each axis
FFT_SIZE = 224            # right/bottom zero padding, linear correlation
MIDPOINT_IN_CHANNELS = 128
MIDPOINT_HIDDEN_CHANNELS = 16
MIDPOINT_OUT_CHANNELS = 4
UDP_INPUT_SIZE = (448.0, 448.0)
UDP_HEATMAP_SIZE = (112.0, 112.0)
COMPLEMENT_EPS = 1e-6


class PairMidpointBranch(nn.Module):
    """1x1 Conv(128->16) + PixelShuffle(2) -> cropped [B,4,223,223] logits."""

    def __init__(self, in_channels=MIDPOINT_IN_CHANNELS):
        super(PairMidpointBranch, self).__init__()
        if int(in_channels) != MIDPOINT_IN_CHANNELS:
            raise ValueError(
                f'Pair-Transport midpoint branch expects {MIDPOINT_IN_CHANNELS} '
                f'input channels, got {in_channels}')
        self.conv = nn.Conv2d(
            int(in_channels), MIDPOINT_HIDDEN_CHANNELS,
            kernel_size=1, bias=True)
        self.shuffle = nn.PixelShuffle(2)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.conv.bias)

    def forward(self, F_map):
        if F_map.ndim != 4 or F_map.shape[1] != MIDPOINT_IN_CHANNELS:
            raise ValueError(
                f'Pair-Transport midpoint branch expects F_map [B, 128, H, W], '
                f'got {tuple(F_map.shape)}')
        logits = self.shuffle(self.conv(F_map))
        return logits[..., :MIDPOINT_GRID, :MIDPOINT_GRID]


def pair_midpoint_coordinates(keypoints, pair_i, pair_j,
                              input_size=UDP_INPUT_SIZE,
                              heatmap_size=UDP_HEATMAP_SIZE,
                              udp=True, reflect=False):
    """Convert continuous crop-normalized endpoints and return q = p_i + p_j.

    Every keypoint is first mapped to continuous heatmap coordinates with the
    repository UDP convention (`normalized_to_heatmap_torch`, 448 -> 112,
    ``reflect=False``), then the endpoint coordinates are added.  No rounding
    and no direct ``112 * normalized`` shortcut is used.
    """
    if keypoints.ndim != 3 or keypoints.shape[-1] != 2:
        raise ValueError(
            f'keypoints must be [B, K, 2], got {tuple(keypoints.shape)}')
    hm = normalized_to_heatmap_torch(
        keypoints, list(input_size), list(heatmap_size),
        udp=bool(udp), reflect=bool(reflect))
    device = hm.device
    i_idx = torch.as_tensor(list(pair_i), dtype=torch.long, device=device)
    j_idx = torch.as_tensor(list(pair_j), dtype=torch.long, device=device)
    p_i = hm.index_select(1, i_idx)
    p_j = hm.index_select(1, j_idx)
    return p_i + p_j, hm


def pair_valid_mask(keypoints, heatmap, pair_i, pair_j):
    """Original Pair-R pair validity: endpoint coords in [0,1] and G energy>0."""
    if keypoints.ndim != 3 or keypoints.shape[-1] != 2:
        raise ValueError(
            f'keypoints must be [B, K, 2], got {tuple(keypoints.shape)}')
    if heatmap.ndim != 4:
        raise ValueError(
            f'heatmap must be [B, K, H, W], got {tuple(heatmap.shape)}')
    p = keypoints.float()
    g = heatmap.float()
    in_bounds = ((p[..., 0] >= 0.0) & (p[..., 0] <= 1.0)
                 & (p[..., 1] >= 0.0) & (p[..., 1] <= 1.0))
    energy = g.sum(dim=(2, 3))
    v = in_bounds & (energy > 0.0)
    device = p.device
    i_idx = torch.as_tensor(list(pair_i), dtype=torch.long, device=device)
    j_idx = torch.as_tensor(list(pair_j), dtype=torch.long, device=device)
    return v.index_select(1, i_idx) & v.index_select(1, j_idx)


def build_midpoint_probability_target(q_gt, valid=None, sigma=1.0,
                                      grid_size=MIDPOINT_GRID):
    """Normalized Gaussian target over the 223x223 q grid in FP32.

    ``q_gt`` is ``[B, 4, 2]`` with coordinate order ``[x, y]``; the returned
    tensor uses tensor index order ``[y, x]``.  Invalid or non-finite pairs
    are replaced by a safe placeholder before evaluating the Gaussian so
    extreme out-of-frame coordinates cannot produce NaN.  The spatial sum of
    every pair distribution is 1 (including boundary truncation).
    """
    if q_gt.ndim != 3 or q_gt.shape[-1] != 2:
        raise ValueError(f'q_gt must be [B, P, 2], got {tuple(q_gt.shape)}')
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) \
            or not math.isfinite(float(sigma)) or float(sigma) <= 0.0:
        raise ValueError('sigma_q must be a finite positive number')
    with torch.no_grad():
        q = q_gt.float()
        finite = torch.isfinite(q).all(dim=-1)
        safe = finite
        if valid is not None:
            if valid.shape != q.shape[:-1]:
                raise ValueError(
                    f'valid shape {tuple(valid.shape)} does not match q_gt '
                    f'{tuple(q.shape[:-1])}')
            safe = safe & valid.to(device=q.device, dtype=torch.bool)
        q = torch.where(safe.unsqueeze(-1), q, torch.zeros_like(q))
        device = q.device
        xs = torch.arange(
            int(grid_size), device=device, dtype=torch.float32).view(
                1, 1, 1, int(grid_size))
        ys = torch.arange(
            int(grid_size), device=device, dtype=torch.float32).view(
                1, 1, int(grid_size), 1)
        qx = q[..., 0].unsqueeze(-1).unsqueeze(-1)
        qy = q[..., 1].unsqueeze(-1).unsqueeze(-1)
        dist_sq = (xs - qx).square() + (ys - qy).square()
        logits = -0.5 * dist_sq / (float(sigma) ** 2)
        c_gt = F.softmax(logits.flatten(2), dim=-1).reshape_as(logits)
    return c_gt


def midpoint_kl_loss(log_c, target, valid):
    """Spatial-sum KL(C_gt || C), averaged over valid pairs per image and batch.

    ``log_c`` is the predicted spatial log-probability ``[B,4,223,223]`` and
    ``target`` the normalized ``C_gt``.  The internal arithmetic is FP32 with
    autocast disabled.  Images with no valid pair contribute a differentiable
    zero.
    """
    device_type = log_c.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        logc = log_c.float()
        tgt = target.float().to(device=logc.device)
        if tgt.shape != logc.shape:
            raise ValueError(
                f'midpoint target shape {tuple(tgt.shape)} does not match '
                f'logC {tuple(logc.shape)}')
        kl = F.kl_div(logc, tgt, reduction='none').sum(dim=(2, 3))  # [B,4]
        if valid.shape != kl.shape:
            raise ValueError(
                f'valid shape {tuple(valid.shape)} does not match pairs '
                f'{tuple(kl.shape)}')
        vf = valid.to(device=logc.device, dtype=torch.float32)
        count = vf.sum(dim=1)                                      # [B]
        per_image = (kl * vf).sum(dim=1) / count.clamp_min(1.0)
        loss = per_image.mean()
    return loss, count


def evidence_transport(c, s0):
    """Bidirectional pairwise evidence transport M(x) = sum_y C(x+y) relu(S0)(y).

    Implemented with a 224x224 FP32 FFT cross-correlation
    ``irfft2(rfft2(C) * conj(rfft2(E)))``, right/bottom zero padding, no
    fftshift, and the top-left 112x112 crop.  C and E are never detached.
    """
    device_type = c.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        if c.ndim != 4 or c.shape[-2:] != (MIDPOINT_GRID, MIDPOINT_GRID):
            raise ValueError(
                f'C must be [B, 4, 223, 223], got {tuple(c.shape)}')
        if s0.ndim != 4 or s0.shape[-2:] != (HEATMAP_SIZE, HEATMAP_SIZE):
            raise ValueError(
                f'S0 must be [B, 4, 112, 112], got {tuple(s0.shape)}')
        if c.shape[:2] != s0.shape[:2]:
            raise ValueError(
                f'C {tuple(c.shape)} and S0 {tuple(s0.shape)} batch/pair '
                'dimensions differ')
        c32 = c.float()
        e32 = F.relu(s0.float())
        fc = torch.fft.rfft2(c32, s=(FFT_SIZE, FFT_SIZE), dim=(-2, -1))
        fe = torch.fft.rfft2(e32, s=(FFT_SIZE, FFT_SIZE), dim=(-2, -1))
        m = torch.fft.irfft2(
            fc * fe.conj(), s=(FFT_SIZE, FFT_SIZE), dim=(-2, -1))
        m = m[..., :HEATMAP_SIZE, :HEATMAP_SIZE]
        return m.clamp_min(0.0)


def fuse_evidence_transport(s0, m, alpha=0.25):
    """Weak-response supplement S = S0 + relu(alpha*M - relu(S0)).

    S0 stays its original linear real value; the final S is not passed through
    a global ReLU or clipping.  M = 0 leaves S bit-equal to S0.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) \
            or not math.isfinite(float(alpha)) or float(alpha) < 0.0:
        raise ValueError('alpha must be a finite nonnegative number')
    device_type = s0.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        s0_f = s0.float()
        m_f = m.float()
        s0_pos = F.relu(s0_f)
        delta = F.relu(float(alpha) * m_f - s0_pos)
        return s0_f + delta, delta


def evidence_transport_complement(c, s0, p):
    """Conserved total transport plus one complementary identity source.

    Computes both historical total transport and the swapped identity source
    in one batched FP32 FFT cross-correlation:

        E     = relu(S0)
        M     = T_C(E)          = T_C(E * P) + T_C(E * (1 - P))
        M_i   = T_C(E * (1-P))  = T_C(E_j)

    Returns ``(M, M_i)``.  The historical ``evidence_transport`` is untouched.
    All arithmetic runs in FP32 with autocast disabled; no tensor is detached.
    """
    device_type = c.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        if c.ndim != 4 or c.shape[-2:] != (MIDPOINT_GRID, MIDPOINT_GRID):
            raise ValueError(
                f'C must be [B, 4, 223, 223], got {tuple(c.shape)}')
        if s0.ndim != 4 or s0.shape[-2:] != (HEATMAP_SIZE, HEATMAP_SIZE):
            raise ValueError(
                f'S0 must be [B, 4, 112, 112], got {tuple(s0.shape)}')
        if p.ndim != 4 or p.shape[-2:] != (HEATMAP_SIZE, HEATMAP_SIZE):
            raise ValueError(
                f'P must be [B, 4, 112, 112], got {tuple(p.shape)}')
        if c.shape[:2] != s0.shape[:2] or p.shape[:2] != s0.shape[:2]:
            raise ValueError(
                f'C {tuple(c.shape)}, S0 {tuple(s0.shape)} and P {tuple(p.shape)} '
                'batch/pair dimensions differ')
        c32 = c.float()
        s0_32 = s0.float()
        p32 = p.float()
        e32 = F.relu(s0_32)
        sources = torch.stack((e32, e32 * (1.0 - p32)), dim=2)
        fc = torch.fft.rfft2(c32, s=(FFT_SIZE, FFT_SIZE), dim=(-2, -1))
        fe = torch.fft.rfft2(sources, s=(FFT_SIZE, FFT_SIZE), dim=(-2, -1))
        corr = torch.fft.irfft2(
            fc.unsqueeze(2) * fe.conj(), s=(FFT_SIZE, FFT_SIZE), dim=(-2, -1))
        corr = corr[..., :HEATMAP_SIZE, :HEATMAP_SIZE].clamp_min(0.0)
        m, m_i = corr.unbind(dim=2)
        return m, m_i


def fuse_evidence_complement(s0, m, m_i, p, alpha=0.25):
    """Redistribute only newly positive transport evidence by swapped identity.

    The shared position response S = S0 + relu(alpha*M - relu(S0)) is exactly
    the historical Pair-Transport fusion.  New positive gain B = relu(S) -
    relu(S0) is assigned with the complementary identity weights

        W_i = clamp((M_i + eps*P) / (M + eps), 0, 1),  W_j = 1 - W_i

    while the non-gain base keeps the original Pair-R identity allocation:

        base = S - B
        H_i  = base * P     + B * W_i
        H_j  = base * (1-P) + B * W_j

    Returns ``(H_i, H_j, S, delta, B, W_i)``.  Every identity and conservation
    path keeps full gradients; no gating or extra loss is added.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) \
            or not math.isfinite(float(alpha)) or float(alpha) < 0.0:
        raise ValueError('alpha must be a finite nonnegative number')
    device_type = s0.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        s0_f = s0.float()
        m_f = m.float()
        mi_f = m_i.float()
        p_f = p.float()
        if m_f.shape != s0_f.shape or mi_f.shape != s0_f.shape \
                or p_f.shape != s0_f.shape:
            raise ValueError(
                f'S0 {tuple(s0_f.shape)}, M {tuple(m_f.shape)}, '
                f'M_i {tuple(mi_f.shape)} and P {tuple(p_f.shape)} must match')
        s_f, delta = fuse_evidence_transport(s0_f, m_f, alpha)
        gain = F.relu(s_f) - F.relu(s0_f)
        base = s_f - gain
        w_i = torch.clamp(
            (mi_f + COMPLEMENT_EPS * p_f) / (m_f + COMPLEMENT_EPS), 0.0, 1.0)
        w_j = 1.0 - w_i
        h_i = base * p_f + gain * w_i
        h_j = base * (1.0 - p_f) + gain * w_j
        return h_i, h_j, s_f, delta, gain, w_i


__all__ = [
    'HEATMAP_SIZE',
    'MIDPOINT_GRID',
    'FFT_SIZE',
    'COMPLEMENT_EPS',
    'PairMidpointBranch',
    'pair_midpoint_coordinates',
    'pair_valid_mask',
    'build_midpoint_probability_target',
    'midpoint_kl_loss',
    'evidence_transport',
    'fuse_evidence_transport',
    'evidence_transport_complement',
    'fuse_evidence_complement',
]
