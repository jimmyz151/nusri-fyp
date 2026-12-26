'''
Backbone-internal CAD geometry feedback (MiDGeom-CADFeedback).

Inserted once between Transformer Block 8 and Block 9 (0-based block index 7
output, before block index 8).  Given the pre-injection CLS-free patch tokens
F8 [B, 384, 28, 28], a coarse readout predicts continuous 2D keypoint token
coordinates q [B, 11, 2] and a bounded relative-depth direction (v -> g).
A fixed leave-one-out CAD projection matrix W, built once from the repository
Tango 11-point CAD in FP64, reconstructs geometrically consistent token
coordinates q_geo under a pinhole perspective approximation.  The Gaussian
discrepancy D = G(q_geo) - G(q) is injected into F8 through a zero-initialised
1x1 convolution, and the modified tokens feed Blocks 9-12.

All geometry math runs in FP32 with autocast disabled; gradients are kept on
q, g, q_geo and D.  The CLS token bypasses the module unchanged.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math
import os

import numpy as np
import torch
import torch.nn as nn

from .norm import LayerNorm2d

NUM_CAD_KEYPOINTS = 11
CAD_GRID_SIZE = 28
CAD_PATCH_SIZE = 16
CAD_INPUT_SIZE = 448.0
CAD_IMAGE_CENTER = 223.5           # continuous coordinate of the 448-grid centre
CAD_TOKEN_CENTER = 13.5            # 28x28 token grid spans [-13.5, 13.5]
CAD_GAUSS_SIGMA = 1.5              # token units
CAD_DEPTH_SCALE = 14.0             # v -> a = v / 14
CAD_DEPTH_BOUND = 0.8              # ||g|| < 0.8, hence relative depth > 0.2
CAD_FEEDBACK_AFTER_BLOCK = 7       # after Block 8 (1-based), before Block 9
CAD_READOUT_BLOCK_INDEX = 7        # raw Block 8 output (0-based); CLS removed
CAD_READOUT_CHANNELS = 32
CAD_READOUT_POOL = 4
CAD_READOUT_FEATURES = CAD_READOUT_CHANNELS * (
    CAD_GRID_SIZE // CAD_READOUT_POOL) ** 2
CAD_READOUT_OUT = 2 * NUM_CAD_KEYPOINTS + 3
CAD_READOUT_LINEAR_STD = 0.01


def _as_numpy_points(points):
    arr = np.asarray(points, dtype=np.float64)
    if arr.shape == (3, NUM_CAD_KEYPOINTS):
        arr = arr.T
    if arr.shape != (NUM_CAD_KEYPOINTS, 3):
        raise ValueError(
            f'CAD keypoints must be [11, 3] or [3, 11], got {arr.shape}')
    return arr


def cad_normalization_stats(keypoints_3d):
    """Return the CAD centering ``mu [3]`` and normalisation radius ``rho``.

    Both are ``torch.float64``, mirroring the buffers in ``CadGeometryFeedback``
    without constructing the leave-one-out feedback matrix.
    """
    X = _as_numpy_points(keypoints_3d)
    mu = X.mean(axis=0)
    rho = float(np.max(np.linalg.norm(X - mu, axis=1)))
    if not math.isfinite(rho) or rho <= 0.0:
        raise ValueError('CAD normalisation radius must be finite and positive')
    return torch.from_numpy(mu), torch.tensor(rho, dtype=torch.float64)


def build_cad_geometry_matrices(keypoints_3d):
    """Build the fixed leave-one-out CAD geometry matrices in FP64.

    Returns ``W [11,11]``, ``Xn [11,3]``, ``mu [3]``, ``rho`` (scalar) as
    ``torch.float64``.  ``W`` satisfies ``W @ C == C`` with ``diag(W) == 0``
    and unit row sums for ``C = [Xn, 1]``.
    """
    X = _as_numpy_points(keypoints_3d)
    mu = X.mean(axis=0)
    rho = float(np.max(np.linalg.norm(X - mu, axis=1)))
    if not math.isfinite(rho) or rho <= 0.0:
        raise ValueError('CAD normalisation radius must be finite and positive')
    Xn = (X - mu) / rho
    C = np.concatenate((Xn, np.ones((NUM_CAD_KEYPOINTS, 1), dtype=np.float64)),
                       axis=1)
    if np.linalg.matrix_rank(C) != 4:
        raise ValueError(
            f'CAD homogeneous matrix must have rank 4, got {np.linalg.matrix_rank(C)}')

    W = np.zeros((NUM_CAD_KEYPOINTS, NUM_CAD_KEYPOINTS), dtype=np.float64)
    for i in range(NUM_CAD_KEYPOINTS):
        C_minus_i = np.delete(C, i, axis=0)
        w_i = C[i] @ np.linalg.pinv(C_minus_i)
        mask = np.ones(NUM_CAD_KEYPOINTS, dtype=bool)
        mask[i] = False
        W[i, mask] = w_i
        W[i, i] = 0.0

    if not np.allclose(W @ C, C, rtol=1e-9, atol=1e-9):
        raise ValueError('CAD leave-one-out matrix failed W @ C == C')
    if not np.allclose(np.diag(W), 0.0, rtol=0.0, atol=1e-12):
        raise ValueError('CAD leave-one-out matrix must have zero diagonal')
    if not np.allclose(W.sum(axis=1), 1.0, rtol=1e-9, atol=1e-9):
        raise ValueError('CAD leave-one-out matrix must have unit row sums')

    return (torch.from_numpy(W), torch.from_numpy(Xn),
            torch.from_numpy(mu), torch.tensor(rho, dtype=torch.float64))


def depth_direction_from_readout(v):
    """Map unbounded readout vector v [B,3] to bounded g [B,3] in FP32."""
    a = v.float() / CAD_DEPTH_SCALE
    bound2 = CAD_DEPTH_BOUND * CAD_DEPTH_BOUND
    denom = torch.sqrt(1.0 + a.square().sum(dim=-1, keepdim=True) / bound2)
    return a / denom


def perspective_cad_feedback(q, g, W, Xn):
    """Perspective-corrected leave-one-out CAD feedback.

    q: [B,11,2] continuous token coordinates; g: [B,3]; W: [11,11]; Xn: [11,3].
    s_i = 1 + Xn_i . g; q_geo = (W @ (s * q)) / s.  FP32 math, gradients kept.
    """
    q32 = q.float()
    g32 = g.float()
    W32 = W.to(device=q32.device, dtype=torch.float32)
    Xn32 = Xn.to(device=q32.device, dtype=torch.float32)
    s = 1.0 + torch.einsum('kd,bd->bk', Xn32, g32)
    s_q = s.unsqueeze(-1) * q32
    q_geo = torch.einsum('ij,bjd->bid', W32, s_q) / s.unsqueeze(-1)
    return q_geo, s


def gaussian_token_maps(points, grid_size=CAD_GRID_SIZE,
                        sigma=CAD_GAUSS_SIGMA):
    """Unit-peak, non-normalised isotropic Gaussian maps on the token grid.

    points: [B,11,2] with (x, y) coordinates; output [B,11,H,W] where rows are
    y and columns are x.  No softmax or probability-mass normalisation.
    """
    p = points.float()
    b, k, _ = p.shape
    device = p.device
    y = torch.arange(grid_size, device=device, dtype=torch.float32) \
        - float(CAD_TOKEN_CENTER)
    x = torch.arange(grid_size, device=device, dtype=torch.float32) \
        - float(CAD_TOKEN_CENTER)
    yy = y.view(1, 1, grid_size, 1)
    xx = x.view(1, 1, 1, grid_size)
    px = p[..., 0].view(b, k, 1, 1)
    py = p[..., 1].view(b, k, 1, 1)
    d2 = (xx - px).square() + (yy - py).square()
    return torch.exp(-d2 / (2.0 * float(sigma) * float(sigma)))


def cad_discrepancy_maps(q, q_geo, grid_size=CAD_GRID_SIZE,
                         sigma=CAD_GAUSS_SIGMA):
    """D = G(q_geo) - G(q), shape [B,11,28,28]."""
    return (gaussian_token_maps(q_geo, grid_size, sigma)
            - gaussian_token_maps(q, grid_size, sigma))


class CadGeometryReadout(nn.Module):
    """Coarse geometry readout reused by CADFeedback and CADReadout.

    Input is the CLS-free raw Block 8 map ``F8 [B, 384, 28, 28]``:
    affine-free LayerNorm2d -> 1x1 Conv 384->32 (Xavier uniform, no bias) ->
    GELU -> AvgPool2d(4, 4) -> flatten 1568 -> Linear(1568, 25) (std 0.01).
    Output is continuous keypoint token coordinates ``q [B, 11, 2]`` and the
    bounded relative-depth direction ``g [B, 3]``.  Construction uses a
    dedicated local generator inside an isolated RNG scope so it never shifts
    the shared backbone, heads or data/augmentation RNG stream.
    """

    def __init__(self, in_channels, num_keypoints, seed=0):
        super(CadGeometryReadout, self).__init__()
        in_channels = int(in_channels)
        num_keypoints = int(num_keypoints)
        if in_channels != 384:
            raise ValueError(
                'CAD geometry readout expects the 384-channel ViT-S token width')
        if num_keypoints != NUM_CAD_KEYPOINTS:
            raise ValueError('CAD geometry readout expects the 11-keypoint CAD set')
        self.in_channels = in_channels
        self.num_keypoints = num_keypoints

        # Construct layers inside a saved RNG scope: the new modules must not
        # shift the shared H modules, data sampling or augmentation streams.
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() \
            if torch.cuda.is_available() else None
        try:
            self.norm = LayerNorm2d(in_channels, affine=False)
            self.conv = nn.Conv2d(in_channels, CAD_READOUT_CHANNELS,
                                  kernel_size=1, bias=False)
            self.act = nn.GELU()
            self.pool = nn.AvgPool2d(kernel_size=CAD_READOUT_POOL,
                                     stride=CAD_READOUT_POOL)
            self.fc = nn.Linear(CAD_READOUT_FEATURES, CAD_READOUT_OUT,
                                bias=True)
        finally:
            torch.random.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

        # Dedicated local generator for the readout layers only; same seed
        # recipe and draw order as the original CADFeedback module.
        gen = torch.Generator(device='cpu')
        gen.manual_seed(
            (int(seed) * 1000003 + 0x0CADF) & 0x7fffffff)
        with torch.no_grad():
            fan_in = in_channels * 1 * 1
            fan_out = CAD_READOUT_CHANNELS * 1 * 1
            bound = math.sqrt(6.0 / float(fan_in + fan_out))
            self.conv.weight.uniform_(-bound, bound, generator=gen)
            self.fc.weight.normal_(0.0, CAD_READOUT_LINEAR_STD, generator=gen)
            self.fc.bias.zero_()

    def forward(self, feature):
        """Readout on ``F8``; returns FP32 ``(q [B,11,2], g [B,3])``."""
        if feature.ndim != 4:
            raise ValueError('CAD geometry readout expects [B, C, H, W] F8')
        b, c, h, w = feature.shape
        if (c != self.in_channels or h != CAD_GRID_SIZE
                or w != CAD_GRID_SIZE):
            raise ValueError(
                f'CAD geometry readout expects '
                f'[B,{self.in_channels},{CAD_GRID_SIZE},{CAD_GRID_SIZE}], '
                f'got {tuple(feature.shape)}')
        with torch.amp.autocast(device_type=feature.device.type, enabled=False):
            F8_f = feature.float()
            x = self.norm(F8_f)
            x = self.act(self.conv(x))
            x = self.pool(x).flatten(1)
            out = self.fc(x)
            q = out[:, :2 * self.num_keypoints].reshape(
                b, self.num_keypoints, 2)
            v = out[:, 2 * self.num_keypoints:
                    2 * self.num_keypoints + 3]
            g = depth_direction_from_readout(v)
        return q, g


class CadGeometryFeedback(CadGeometryReadout):
    """Coarse readout + perspective CAD feedback + zero-init injection."""

    def __init__(self, in_channels, num_keypoints, keypoints_path, seed=0):
        super(CadGeometryFeedback, self).__init__(
            in_channels, num_keypoints, seed=seed)
        in_channels = self.in_channels
        num_keypoints = self.num_keypoints

        # Zero-init injection stays in an isolated RNG scope as well.
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() \
            if torch.cuda.is_available() else None
        try:
            self.inject = nn.Conv2d(num_keypoints, in_channels,
                                    kernel_size=1, bias=False)
        finally:
            torch.random.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
        with torch.no_grad():
            self.inject.weight.zero_()

        if not keypoints_path or not os.path.isfile(str(keypoints_path)):
            raise FileNotFoundError(
                f'CAD keypoints file not found for CAD feedback: {keypoints_path}')
        from utils.utils import load_tango_3d_keypoints
        keypoints = load_tango_3d_keypoints(str(keypoints_path))
        W, Xn, mu, rho = build_cad_geometry_matrices(keypoints)
        self.register_buffer('W', W, persistent=True)
        self.register_buffer('Xn', Xn, persistent=True)
        self.register_buffer('mu', mu, persistent=True)
        self.register_buffer('rho', rho, persistent=True)

    def forward(self, tokens):
        if tokens.ndim != 3:
            raise ValueError('CAD feedback expects [B, N+1, C] tokens')
        b, n_total, c = tokens.shape
        patch_count = CAD_GRID_SIZE * CAD_GRID_SIZE
        if c != self.in_channels or n_total != patch_count + 1:
            raise ValueError(
                f'CAD feedback expects [B,{patch_count + 1},{self.in_channels}] '
                f'tokens, got {tuple(tokens.shape)}')
        cls = tokens[:, :1]
        patch = tokens[:, 1:]
        F8 = patch.transpose(1, 2).reshape(
            b, self.in_channels, CAD_GRID_SIZE, CAD_GRID_SIZE)
        input_dtype = tokens.dtype

        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            F8_f = F8.float()
            q, g = CadGeometryReadout.forward(self, F8_f)
            q_geo, s = perspective_cad_feedback(q, g, self.W, self.Xn)
            discrepancy = cad_discrepancy_maps(q, q_geo)
            injection = self.inject(discrepancy)
            F8_new = F8_f + injection

        patch_new = F8_new.to(input_dtype).flatten(2).transpose(1, 2)
        tokens_new = torch.cat((cls, patch_new), dim=1)
        aux = {
            'q': q,
            'g': g,
            'q_geo': q_geo,
            'relative_depth': s,
            'discrepancy': discrepancy,
            'injection': injection,
            'feature': F8_f,
        }
        return tokens_new, aux


__all__ = [
    'CadGeometryReadout',
    'CadGeometryFeedback',
    'cad_normalization_stats',
    'build_cad_geometry_matrices',
    'depth_direction_from_readout',
    'perspective_cad_feedback',
    'gaussian_token_maps',
    'cad_discrepancy_maps',
    'NUM_CAD_KEYPOINTS',
    'CAD_GRID_SIZE',
    'CAD_PATCH_SIZE',
    'CAD_INPUT_SIZE',
    'CAD_IMAGE_CENTER',
    'CAD_TOKEN_CENTER',
    'CAD_GAUSS_SIGMA',
    'CAD_DEPTH_SCALE',
    'CAD_DEPTH_BOUND',
    'CAD_FEEDBACK_AFTER_BLOCK',
    'CAD_READOUT_BLOCK_INDEX',
]
