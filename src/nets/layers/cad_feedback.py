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
CAD_VOTING_CHANNELS = 3 * NUM_CAD_KEYPOINTS   # per keypoint: score, offset_x, offset_y
CAD_READOUT_DEPTH_OUT = 3
CAD_FEEDBACK_READOUTS = ('fc', 'voting')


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


def spatial_voting_coordinates(raw, num_keypoints=NUM_CAD_KEYPOINTS,
                              grid_size=CAD_GRID_SIZE):
    """Decode coarse keypoint token coordinates by 2D spatial voting.

    ``raw`` is ``[B, 3*K, H, W]``.  For keypoint ``i`` the three consecutive
    channels are score, offset_x and offset_y.  A softmax over all ``H*W``
    spatial positions gives ``w_i(p)``; each position votes for ``v_i(p) =
    p + offset_i(p)`` with unbounded offsets (out-of-grid predictions
    allowed).  The final coordinate is ``q_i = sum_p w_i(p) * v_i(p)`` in
    token units on the ``[-13.5, 13.5]`` grid, returned as FP32 ``[B, K, 2]``
    with (x, y) ordering.
    """
    if raw.ndim != 4:
        raise ValueError('spatial voting expects [B, 3*K, H, W]')
    b, c, h, w = raw.shape
    k = int(num_keypoints)
    if c != 3 * k or h != grid_size or w != grid_size:
        raise ValueError(
            f'spatial voting expects [B,{3 * k},{grid_size},{grid_size}], '
            f'got {tuple(raw.shape)}')
    raw = raw.float()
    votes = raw.reshape(b, k, 3, grid_size, grid_size)
    scores = votes[:, :, 0].reshape(b, k, grid_size * grid_size)
    weights = torch.softmax(scores, dim=-1)
    coords = (torch.arange(grid_size, device=raw.device,
                           dtype=torch.float32) - float(CAD_TOKEN_CENTER))
    grid_y = coords.view(1, 1, grid_size, 1)
    grid_x = coords.view(1, 1, 1, grid_size)
    cand_x = (grid_x + votes[:, :, 1]).reshape(b, k, grid_size * grid_size)
    cand_y = (grid_y + votes[:, :, 2]).reshape(b, k, grid_size * grid_size)
    qx = (weights * cand_x).sum(dim=-1)
    qy = (weights * cand_y).sum(dim=-1)
    return torch.stack((qx, qy), dim=-1)


class CadGeometryReadout(nn.Module):
    """Coarse geometry readout reused by CADFeedback, CADReadout and CADVoting.

    Input is the CLS-free raw Block 8 map ``F8 [B, 384, 28, 28]``:
    affine-free LayerNorm2d -> 1x1 Conv 384->32 (Xavier uniform, no bias) ->
    GELU -> Z [B, 32, 28, 28].  Two paths leave Z:

    * ``readout='fc'`` (original): AvgPool2d(4, 4) -> flatten 1568 ->
      Linear(1568, 25) jointly predicts ``q [B, 11, 2]`` and the depth vector.
    * ``readout='voting'`` (MiDGeom-CADVoting): 1x1 Conv 32->33 (no bias)
      gives score/offset_x/offset_y per keypoint and spatial softmax voting
      predicts ``q``; the relative-depth vector keeps the original
      AvgPool2d(4, 4) -> flatten 1568 -> Linear(1568, 3) path with the parent
      depth-branch initialisation.

    Output is continuous keypoint token coordinates ``q [B, 11, 2]`` and the
    bounded relative-depth direction ``g [B, 3]``.  Construction uses a
    dedicated local generator inside an isolated RNG scope so it never shifts
    the shared backbone, heads or data/augmentation RNG stream.
    """

    def __init__(self, in_channels, num_keypoints, seed=0, readout='fc'):
        super(CadGeometryReadout, self).__init__()
        in_channels = int(in_channels)
        num_keypoints = int(num_keypoints)
        if in_channels != 384:
            raise ValueError(
                'CAD geometry readout expects the 384-channel ViT-S token width')
        if num_keypoints != NUM_CAD_KEYPOINTS:
            raise ValueError('CAD geometry readout expects the 11-keypoint CAD set')
        if readout not in CAD_FEEDBACK_READOUTS:
            raise ValueError(
                f'CAD geometry readout expects readout in '
                f'{CAD_FEEDBACK_READOUTS}, got {readout!r}')
        self.in_channels = in_channels
        self.num_keypoints = num_keypoints
        self.readout = str(readout)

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
            if self.readout == 'fc':
                self.fc = nn.Linear(CAD_READOUT_FEATURES, CAD_READOUT_OUT,
                                    bias=True)
            else:
                self.vote = nn.Conv2d(CAD_READOUT_CHANNELS,
                                      CAD_VOTING_CHANNELS,
                                      kernel_size=1, bias=False)
                self.depth_fc = nn.Linear(CAD_READOUT_FEATURES,
                                          CAD_READOUT_DEPTH_OUT, bias=True)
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
            if self.readout == 'fc':
                self.fc.weight.normal_(0.0, CAD_READOUT_LINEAR_STD,
                                       generator=gen)
                self.fc.bias.zero_()
            else:
                # Preserve the original depth-branch init bit-for-bit: in the
                # parent Linear(1568, 25) draw the depth vector is rows 22:25.
                skip = torch.empty(CAD_READOUT_OUT - CAD_READOUT_DEPTH_OUT,
                                   CAD_READOUT_FEATURES)
                skip.normal_(0.0, CAD_READOUT_LINEAR_STD, generator=gen)
                self.depth_fc.weight.normal_(0.0, CAD_READOUT_LINEAR_STD,
                                             generator=gen)
                self.depth_fc.bias.zero_()
                vote_bound = math.sqrt(
                    6.0 / float(CAD_READOUT_CHANNELS + CAD_VOTING_CHANNELS))
                self.vote.weight.uniform_(-vote_bound, vote_bound,
                                          generator=gen)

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
            z = self.norm(F8_f)
            z = self.act(self.conv(z))
            if self.readout == 'voting':
                q = spatial_voting_coordinates(self.vote(z))
                v = self.depth_fc(self.pool(z).flatten(1))
            else:
                x = self.pool(z).flatten(1)
                out = self.fc(x)
                q = out[:, :2 * self.num_keypoints].reshape(
                    b, self.num_keypoints, 2)
                v = out[:, 2 * self.num_keypoints:
                        2 * self.num_keypoints + 3]
            g = depth_direction_from_readout(v)
        return q, g


class CadGeometryFeedback(CadGeometryReadout):
    """Coarse readout + perspective CAD feedback + zero-init injection.

    With ``readout_grad_scale < 1.0`` (MiDGeom-CADPartial / legacy
    MiDGeom-CADDecoupled via ``decouple_readout=True`` resolving to 0.0),
    training executes two paths through the same readout R: the original
    feedback path on ``F8`` (full gradient) and a separate
    readout-supervision path on ``F_loss = detach(F8) + lam*(F8-detach(F8))``
    whose ``q_loss``/``g_loss`` are returned in ``aux``.  Only the direct
    ``L_read -> F8`` gradient is scaled by ``lam``; readout parameter
    gradients and the feedback path are unchanged.  Inference keeps only the
    original feedback path.
    """

    def __init__(self, in_channels, num_keypoints, keypoints_path, seed=0,
                 decouple_readout=False, readout='fc',
                 readout_grad_scale=1.0):
        super(CadGeometryFeedback, self).__init__(
            in_channels, num_keypoints, seed=seed, readout=readout)
        self.decouple_readout = bool(decouple_readout)
        if isinstance(readout_grad_scale, bool):
            raise ValueError(
                'CAD readout_grad_scale must be a finite float in [0, 1]')
        try:
            scale = float(readout_grad_scale)
        except (TypeError, ValueError):
            raise ValueError(
                'CAD readout_grad_scale must be a finite float in [0, 1]')
        if not math.isfinite(scale) or not 0.0 <= scale <= 1.0:
            raise ValueError(
                'CAD readout_grad_scale must be a finite float in [0, 1]')
        if scale != 1.0 and self.readout != 'fc':
            raise ValueError(
                "CAD readout_grad_scale != 1.0 requires readout 'fc'")
        if scale != 1.0 and self.decouple_readout:
            raise ValueError(
                'CAD readout_grad_scale != 1.0 cannot be combined with '
                'decouple_readout')
        # Resolve the effective direct L_read->F8 scale once.  Legacy
        # DECOUPLE_READOUT=True keeps its detach path by resolving lambda=0.
        self.readout_grad_scale = scale
        self.effective_scale = 0.0 if self.decouple_readout else scale
        self.use_separate_readout_loss = (self.effective_scale < 1.0)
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

            q_loss = g_loss = None
            if self.training and self.use_separate_readout_loss:
                # Separate supervision path: same readout R on F_loss whose
                # value equals F8_f but whose gradient to F8_f is lambda.
                base = F8_f.detach()
                lam = self.effective_scale
                F_loss = base if lam == 0.0 else base + lam * (F8_f - base)
                q_loss, g_loss = CadGeometryReadout.forward(self, F_loss)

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
        if q_loss is not None:
            aux['q_loss'] = q_loss
            aux['g_loss'] = g_loss
        return tokens_new, aux


__all__ = [
    'CadGeometryReadout',
    'CadGeometryFeedback',
    'spatial_voting_coordinates',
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
    'CAD_READOUT_LINEAR_STD',
    'CAD_VOTING_CHANNELS',
    'CAD_READOUT_DEPTH_OUT',
    'CAD_FEEDBACK_READOUTS',
    'CAD_FEEDBACK_AFTER_BLOCK',
    'CAD_READOUT_BLOCK_INDEX',
]
