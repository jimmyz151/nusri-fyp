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

MiDGeom-Edge keeps the same L_pos / L_dir reduction, but replaces the
direction spatial support of body keypoints 0-7 with an energy-matched
edge-extended field S_i.  Attachments 8-10 keep S_i = G_i.

PairGeometry reorganises the same auxiliary supervision into 7 geometry
units: 4 body pairs plus 3 attachments.  Channel layout of the 28-channel
prediction is [0:7] position, [7:14] x, [14:21] y, [21:28] z.  Targets are
built inside the loss from the original 11-channel heatmap and the [B,7,3]
direction vectors.  The reduction denominator stays the original 11
keypoints.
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


def geom_direction_mse_per_view(pred, heatmap, direction, num_keypoints=11):
    """Per-view Gaussian-target geometry loss. Direction XYZ stays summed.

    Returns ``(l_pos, l_dir, l_geo)`` each of shape ``[B]``.
    ``l_geo = 0.5 * (l_pos + l_dir)``.
    """
    b, k, h, w = _validate_inputs(pred, heatmap, direction, int(num_keypoints))
    pos_pred, dir_pred = _split_prediction(pred.float(), k)
    g = heatmap.float()
    d = direction.float().transpose(1, 2).unsqueeze(-1).unsqueeze(-1)
    target_dir = g.unsqueeze(1) * d
    l_pos = torch.square(pos_pred - g).sum(dim=(2, 3)).mean(dim=1)
    l_dir = torch.square(dir_pred - target_dir).sum(dim=(1, 3, 4)).mean(dim=1)
    l_geo = 0.5 * (l_pos + l_dir)
    return l_pos, l_dir, l_geo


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


# Tango body topology used only by MiDGeom-Edge.  Upper ring 0-3, lower ring
# 4-7; attachments 8-10 keep the original Gaussian support.  No vertical,
# diagonal or attachment edges.
BODY_EDGE_NEIGHBORS = (
    (1, 3),
    (0, 2),
    (1, 3),
    (0, 2),
    (5, 7),
    (4, 6),
    (5, 7),
    (4, 6),
)
EDGE_EPS = 1e-12


def normalized_to_heatmap_torch(keypoints, input_size, heatmap_size,
                                udp=True, reflect=False):
    """Vectorized ``normalized_to_heatmap`` for crop-normalized keypoints.

    ``keypoints`` is ``[..., 2]`` in normalized RoI coordinates.  ``heatmap_size``
    is ``[W, H]``, matching ``utils.postprocess.normalized_to_heatmap``.
    ``reflect=False`` keeps the training convention: an in-frame axis is
    UDP-scaled and clamped to ``[0, hm-1]``; an out-of-frame axis keeps the
    unclamped continuous heatmap coordinate.
    """
    if reflect:
        raise ValueError(
            'edge-extended targets require REFLECT_KEYPOINTS False')
    if not udp:
        raise ValueError('edge-extended targets require UDP mapping')
    if input_size is None or len(input_size) != 2:
        raise ValueError('UDP heatmap targets require input_size [W, H]')
    hm_w = float(heatmap_size[0])
    hm_h = float(heatmap_size[1])
    in_w = float(input_size[0])
    in_h = float(input_size[1])
    if in_w <= 1.0 or in_h <= 1.0:
        raise ValueError('input_size sides must be > 1 for UDP mapping')
    dtype = keypoints.dtype if keypoints.is_floating_point() else torch.float32
    px = keypoints[..., 0].to(dtype=dtype)
    py = keypoints[..., 1].to(dtype=dtype)
    in_x = (px >= 0.0) & (px <= 1.0)
    in_y = (py >= 0.0) & (py <= 1.0)
    cx_raw = px * in_w * (hm_w - 1.0) / (in_w - 1.0)
    cy_raw = py * in_h * (hm_h - 1.0) / (in_h - 1.0)
    cx = torch.where(in_x, cx_raw.clamp(0.0, hm_w - 1.0), cx_raw)
    cy = torch.where(in_y, cy_raw.clamp(0.0, hm_h - 1.0), cy_raw)
    return torch.stack((cx, cy), dim=-1)


def directed_edge_support(q_i, q_j, height, width, sigma, eps=EDGE_EPS):
    """Directed spatial support ``W_ij`` from keypoint i toward neighbor j.

    ``q_i`` / ``q_j`` are ``[B, 2]`` continuous heatmap coordinates ``[x, y]``.
    The returned field is ``[B, H, W]`` on the integer heatmap grid:
      t = clamp(dot(p-a, v) / max(||v||^2, eps), 0, 1)
      W_ij(p) = (1-t) * exp(-||p-closest||^2 / (2 sigma^2))
    A degenerate or non-finite edge (``||v||^2 <= eps``) is all zeros.
    """
    if q_i.ndim != 2 or q_i.shape[-1] != 2 or q_j.shape != q_i.shape:
        raise ValueError('edge endpoints must be [B, 2]')
    batch = q_i.shape[0]
    device = q_i.device
    dtype = torch.float32
    qi = q_i.to(dtype=dtype)
    qj = q_j.to(dtype=dtype)
    xs = torch.arange(width, device=device, dtype=dtype).view(1, 1, width)
    ys = torch.arange(height, device=device, dtype=dtype).view(1, height, 1)
    ax = qi[:, 0].view(batch, 1, 1)
    ay = qi[:, 1].view(batch, 1, 1)
    vx = (qj[:, 0] - qi[:, 0]).view(batch, 1, 1)
    vy = (qj[:, 1] - qi[:, 1]).view(batch, 1, 1)
    length_sq = vx.squeeze(-1).squeeze(-1) ** 2 + vy.squeeze(-1).squeeze(-1) ** 2
    finite = (torch.isfinite(qi).all(dim=-1) & torch.isfinite(qj).all(dim=-1)
              & torch.isfinite(length_sq))
    denom = length_sq.clamp_min(eps).view(batch, 1, 1)
    dx = xs - ax
    dy = ys - ay
    t = ((dx * vx + dy * vy) / denom).clamp(0.0, 1.0)
    closest_x = ax + t * vx
    closest_y = ay + t * vy
    dist_sq = (xs - closest_x) ** 2 + (ys - closest_y) ** 2
    two_sigma_sq = 2.0 * float(sigma) * float(sigma)
    weight = (1.0 - t) * torch.exp(-dist_sq / two_sigma_sq)
    valid = finite & (length_sq > eps)
    return torch.where(valid.view(batch, 1, 1), weight, torch.zeros_like(weight))


def body_edge_support(heatmap_xy, height, width, sigma, eps=EDGE_EPS):
    """Per-body-keypoint support ``W_i = max(W_ij1, W_ij2)``.

    ``heatmap_xy`` is ``[B, K, 2]`` with ``K >= 8``.  Returns ``[B, 8, H, W]``.
    """
    if heatmap_xy.ndim != 3 or heatmap_xy.shape[-1] != 2:
        raise ValueError('heatmap keypoints must be [B, K, 2]')
    if heatmap_xy.shape[1] < 8:
        raise ValueError('edge-extended support needs at least 8 body keypoints')
    fields = []
    for idx, neighbors in enumerate(BODY_EDGE_NEIGHBORS):
        w_a = directed_edge_support(
            heatmap_xy[:, idx], heatmap_xy[:, neighbors[0]],
            height, width, sigma, eps=eps)
        w_b = directed_edge_support(
            heatmap_xy[:, idx], heatmap_xy[:, neighbors[1]],
            height, width, sigma, eps=eps)
        fields.append(torch.maximum(w_a, w_b))
    return torch.stack(fields, dim=1)


def match_edge_support_energy(heatmap, edge_support, eps=EDGE_EPS):
    """Energy-match edge support and keep the original corner Gaussian.

    For each sample and body keypoint:
      E_G = sum G^2, E_W = sum W^2
      if E_G > eps and E_W > eps:
          W_norm = W * sqrt(E_G / E_W)
          A = G + W_norm
          S = A * sqrt(E_G / max(E_A, eps))
      else:
          S = G
    Energy reductions run in FP32.  Returns ``S`` with the same shape as
    ``heatmap``.
    """
    g = heatmap.float()
    w = edge_support.float()
    if g.shape != w.shape:
        raise ValueError(
            f'heatmap {tuple(g.shape)} and edge support {tuple(w.shape)} differ')
    e_g = torch.square(g).sum(dim=(2, 3), keepdim=True)
    e_w = torch.square(w).sum(dim=(2, 3), keepdim=True)
    valid = (e_g > eps) & (e_w > eps)
    w_norm = w * torch.sqrt(e_g / e_w.clamp_min(eps))
    mixed = g + w_norm
    e_a = torch.square(mixed).sum(dim=(2, 3), keepdim=True)
    scaled = mixed * torch.sqrt(e_g / e_a.clamp_min(eps))
    return torch.where(valid, scaled, g)


def build_edge_extended_support(heatmap, keypoints, input_size, sigma,
                                udp=True, reflect=False, eps=EDGE_EPS):
    """Build the edge-extended spatial support ``S`` used by MiDGeom-Edge.

    ``heatmap`` is the main-task GT ``G`` ``[B, K, H, W]``.  ``keypoints`` are
    the matching crop-normalized coordinates ``[B, K, 2]``.  Body channels
    0-7 receive the energy-matched edge field; attachments 8-10 stay ``G_i``.
    The construction is detached from autograd.
    """
    if heatmap.ndim != 4:
        raise ValueError('heatmap target must be [B, K, H, W]')
    if (keypoints.ndim != 3 or keypoints.shape[0] != heatmap.shape[0]
            or keypoints.shape[1] != heatmap.shape[1]
            or keypoints.shape[2] != 2):
        raise ValueError(
            f'keypoints must be [B, K, 2] matching heatmap, got '
            f'{tuple(keypoints.shape)} for heatmap {tuple(heatmap.shape)}')
    _, k, height, width = heatmap.shape
    if k < 11:
        raise ValueError('edge-extended support expects the 11-keypoint set')
    heatmap_xy = normalized_to_heatmap_torch(
        keypoints, input_size, (width, height), udp=udp, reflect=reflect)
    body_w = body_edge_support(
        heatmap_xy, height, width, sigma, eps=eps)
    body_s = match_edge_support_energy(
        heatmap[:, :8], body_w, eps=eps)
    support = heatmap.float().clone()
    support[:, :8] = body_s
    return support


class LossGeomDirectionEdgeMSE(nn.Module):
    """Edge-extended Gaussian direction target MSE (MiDGeom-Edge).

    Position supervision stays on the original GT heatmap ``G_i``.  Direction
    supervision uses the energy-matched support ``S_i``:
      L_pos = mean_(b,i) sum_p (H_pos_i(p) - G_i(p))^2
      L_dir = mean_(b,i) sum_(p,c) (V_pred_i,c(p) - S_i(p) * d_i,c)^2
      L_geo = 0.5 * (L_pos + L_dir)
    """

    uses_keypoints = True

    def __init__(self, num_keypoints=11, sigma=2.0, input_size=None,
                 udp=True, reflect_keypoints=False, eps=EDGE_EPS):
        super(LossGeomDirectionEdgeMSE, self).__init__()
        self.num_keypoints = int(num_keypoints)
        if self.num_keypoints != 11:
            raise ValueError('edge-extended direction loss expects 11 keypoints')
        self.sigma = float(sigma)
        if self.sigma <= 0.0:
            raise ValueError('sigma must be positive')
        if input_size is None or len(input_size) != 2:
            raise ValueError('LossGeomDirectionEdgeMSE requires input_size [W, H]')
        self.input_size = (float(input_size[0]), float(input_size[1]))
        self.udp = bool(udp)
        self.reflect_keypoints = bool(reflect_keypoints)
        if not self.udp:
            raise ValueError('edge-extended direction loss requires UDP')
        if self.reflect_keypoints:
            raise ValueError(
                'edge-extended direction loss requires REFLECT_KEYPOINTS False')
        self.eps = float(eps)
        if self.eps <= 0.0:
            raise ValueError('eps must be positive')
        self.last_components = {}

    def build_support(self, heatmap, keypoints):
        device_type = heatmap.device.type if heatmap.is_cuda else 'cpu'
        with torch.no_grad(), torch.amp.autocast(
                device_type=device_type, enabled=False):
            return build_edge_extended_support(
                heatmap, keypoints, self.input_size, self.sigma,
                udp=self.udp, reflect=self.reflect_keypoints, eps=self.eps)

    def forward(self, pred, heatmap, direction, keypoints=None):
        if keypoints is None:
            raise ValueError(
                'LossGeomDirectionEdgeMSE requires normalized keypoints')
        b, k, h, w = _validate_inputs(
            pred, heatmap, direction, self.num_keypoints)
        if (keypoints.ndim != 3 or keypoints.shape != (b, k, 2)):
            raise ValueError(
                f'keypoints must be [B, {k}, 2], got {tuple(keypoints.shape)}')

        pos_pred, dir_pred = _split_prediction(pred, k)
        g = heatmap
        support = self.build_support(g, keypoints).to(dtype=g.dtype)
        d = direction.transpose(1, 2).unsqueeze(-1).unsqueeze(-1)  # [B, 3, K, 1, 1]
        target_dir = support.unsqueeze(1) * d  # [B, 3, K, H, W]

        l_pos = torch.square(pos_pred - g).sum(dim=(2, 3)).mean(dim=1).mean()
        l_dir = torch.square(dir_pred - target_dir).sum(
            dim=(1, 3, 4)).mean(dim=1).mean()
        loss = 0.5 * (l_pos + l_dir)

        self.last_components = {
            'geom_pos': l_pos.detach(),
            'geom_ori': l_dir.detach(),
        }
        return loss


# PairGeometry layout, matching Pair-R body pairs and attachments.
PAIR_GEOMETRY_I = (0, 1, 4, 5)
PAIR_GEOMETRY_J = (2, 3, 6, 7)
PAIR_GEOMETRY_ATTACHMENTS = (8, 9, 10)
PAIR_GEOMETRY_UNITS = 7
PAIR_GEOMETRY_CHANNELS = 28
PAIR_GEOMETRY_NORM_KEYPOINTS = 11


def _split_pair_geometry_prediction(pred):
    """Parse [B,28,H,W] as position [B,7,H,W] and direction [B,7,3,H,W].

    Direction channels are stacked from three contiguous groups.  The tensor
    is never reshaped to [B,7,4,H,W].
    """
    pos_pred = pred[:, 0:7]
    dir_pred = torch.stack(
        (pred[:, 7:14], pred[:, 14:21], pred[:, 21:28]),
        dim=2)
    return pos_pred, dir_pred


def build_pair_geometry_targets(heatmap, direction):
    """Build PairGeometry position/direction targets from heatmap and [B,7,3].

    Body pair k=(i,j):
      T_k = G_i + G_j
      V_k = (G_i - G_j) * d_k
    Attachment a:
      T_a = G_a
      V_a = G_a * d_a
    Returns T [B,7,H,W] and V [B,7,3,H,W] in FP32.  No clamp, max, divide-by-2,
    peak normalisation, spatial softmax or extra energy scaling is applied.
    """
    if heatmap.ndim != 4 or heatmap.shape[1] != PAIR_GEOMETRY_NORM_KEYPOINTS:
        raise ValueError(
            f'PairGeometry heatmap must be [B, 11, H, W], got '
            f'{tuple(heatmap.shape)}')
    if direction.ndim != 3 or direction.shape[1:] != (PAIR_GEOMETRY_UNITS, 3):
        raise ValueError(
            f'PairGeometry direction must be [B, 7, 3], got '
            f'{tuple(direction.shape)}')
    if direction.shape[0] != heatmap.shape[0]:
        raise ValueError('PairGeometry heatmap and direction batch sizes differ')

    g = heatmap.float()
    d = direction.float()
    i_idx = torch.as_tensor(PAIR_GEOMETRY_I, dtype=torch.long, device=g.device)
    j_idx = torch.as_tensor(PAIR_GEOMETRY_J, dtype=torch.long, device=g.device)
    a_idx = torch.as_tensor(
        PAIR_GEOMETRY_ATTACHMENTS, dtype=torch.long, device=g.device)

    g_i = g.index_select(1, i_idx)
    g_j = g.index_select(1, j_idx)
    t_pair = g_i + g_j
    d_pair = d[:, :4].unsqueeze(-1).unsqueeze(-1)  # [B, 4, 3, 1, 1]
    v_pair = (g_i - g_j).unsqueeze(2) * d_pair     # [B, 4, 3, H, W]

    g_att = g.index_select(1, a_idx)
    d_att = d[:, 4:].unsqueeze(-1).unsqueeze(-1)
    v_att = g_att.unsqueeze(2) * d_att

    target_pos = torch.cat((t_pair, g_att), dim=1)
    target_dir = torch.cat((v_pair, v_att), dim=1)
    return target_pos, target_dir


class LossPairGeometryMSE(nn.Module):
    """Paired-geometry MSE (MiDGeom-PairGeometry / Pair-PairGeometry).

    L_pos = sum_{b,k,x,y} (T_pred - T_gt)^2 / (B * 11)
    L_dir = sum_{b,k,c,x,y} (V_pred - V_gt)^2 / (B * 11)
    L_geo = 0.5 * (L_pos + L_dir)

    The denominator stays the original 11 keypoints even though the head has
    7 geometry units.  XYZ components are summed, not averaged.  Spatial area
    is summed.  Pairs are not multiplied by an extra factor of 2.
    """

    def __init__(self, num_keypoints=11):
        super(LossPairGeometryMSE, self).__init__()
        self.num_keypoints = int(num_keypoints)
        if self.num_keypoints != PAIR_GEOMETRY_NORM_KEYPOINTS:
            raise ValueError('PairGeometry loss expects the 11-keypoint set')
        self.num_geometry_units = PAIR_GEOMETRY_UNITS
        self.last_components = {}

    def forward(self, pred, heatmap, direction):
        if heatmap.ndim != 4:
            raise ValueError('heatmap target must be [B, 11, H, W]')
        b, k, h, w = heatmap.shape
        if k != self.num_keypoints:
            raise ValueError(
                f'heatmap has {k} keypoints, loss expects {self.num_keypoints}')
        if pred.shape != (b, PAIR_GEOMETRY_CHANNELS, h, w):
            raise ValueError(
                f'prediction shape {tuple(pred.shape)} does not match '
                f'[B, {PAIR_GEOMETRY_CHANNELS}, {h}, {w}]')
        if direction.shape != (b, PAIR_GEOMETRY_UNITS, 3):
            raise ValueError(
                f'direction target shape {tuple(direction.shape)} does not '
                f'match [B, {PAIR_GEOMETRY_UNITS}, 3]')

        device_type = pred.device.type
        with torch.no_grad(), torch.amp.autocast(
                device_type=device_type, enabled=False):
            target_pos, target_dir = build_pair_geometry_targets(
                heatmap, direction)

        with torch.amp.autocast(device_type=device_type, enabled=False):
            pos_pred, dir_pred = _split_pair_geometry_prediction(pred.float())
            denom = float(b * PAIR_GEOMETRY_NORM_KEYPOINTS)
            l_pos = (pos_pred - target_pos).square().sum() / denom
            l_dir = (dir_pred - target_dir).square().sum() / denom
            loss = 0.5 * (l_pos + l_dir)

        self.last_components = {
            'geom_pos': l_pos.detach(),
            'geom_ori': l_dir.detach(),
        }
        return loss
