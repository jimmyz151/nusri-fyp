'''
Training-only rotation-projection heatmap loss (MiDGeom-RotationProjection).

The main heatmap MSE is unchanged.  An extra term extracts the rotation-
related component of the GT-heatmap residual after removing the translation
span of the local projection Jacobian:

    L_main = mean_batch(||e||^2 / 11)
    L_rot  = mean_batch(||Q_R.T @ e||^2 / 11)
    L      = L_main + ROTATION_PROJECTION_WEIGHT * L_rot

The Jacobian, Gaussian derivatives, QR and SVD bases are GT-only and run
under no_grad.  The residual projection itself stays connected to the
predicted heatmap.  Geometry (CAD points, camera K / distortion) is loaded
once at construction; deployment state_dict does not keep those buffers.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math
from os.path import join

import numpy as np
import torch
import torch.nn as nn

from .heatmap_loss import _weighted_heatmap_mse

NUM_KEYPOINTS = 11
HEATMAP_HW = 112
WINDOW = 16
SIGMA_DEFAULT = 2.0
REL_RANK = 1e-6
ABS_RANK = 1e-10
DEPTH_EPS = 1e-8

# Verify scripts inject artificial CAD / camera fixtures here so model
# construction never opens SPEED+ files.  Training leaves this as None.
_GEOMETRY_OVERRIDE = None


def set_rotation_projection_geometry_override(geometry):
    """Install or clear the process-level CAD/camera fixture.

    ``geometry`` is a dict with ``keypoints_3d [11,3]``, ``camera_matrix
    [3,3]`` and ``dist_coeffs [5]``, or ``None`` to clear.
    """
    global _GEOMETRY_OVERRIDE
    _GEOMETRY_OVERRIDE = geometry


def get_rotation_projection_geometry_override():
    return _GEOMETRY_OVERRIDE


def _as_numpy_points(points):
    arr = np.asarray(points, dtype=np.float64)
    if arr.shape == (3, NUM_KEYPOINTS):
        arr = arr.T
    if arr.shape != (NUM_KEYPOINTS, 3):
        raise ValueError(
            f'CAD keypoints must be [11, 3] or [3, 11], got {arr.shape}')
    return arr


def load_rotation_projection_geometry(cfg):
    """Load CAD and camera once for the training loss.

    Uses the process override when a verify fixture is installed.  Otherwise
    reads the repository Tango CAD file and the configured camera JSON.
    """
    override = get_rotation_projection_geometry_override()
    if override is not None:
        return {
            'keypoints_3d': _as_numpy_points(override['keypoints_3d']),
            'camera_matrix': np.asarray(
                override['camera_matrix'], dtype=np.float64).reshape(3, 3),
            'dist_coeffs': np.asarray(
                override['dist_coeffs'], dtype=np.float64).reshape(-1),
        }

    from utils.utils import load_camera_intrinsics, load_tango_3d_keypoints

    keypoints = load_tango_3d_keypoints(cfg.DATASET.KEYPOINTS)
    camera_path = cfg.DATASET.CAMERA
    camera = load_camera_intrinsics(camera_path)
    dist = np.asarray(camera['distCoeffs'], dtype=np.float64).reshape(-1)
    if dist.size < 5:
        padded = np.zeros(5, dtype=np.float64)
        padded[:dist.size] = dist
        dist = padded
    return {
        'keypoints_3d': _as_numpy_points(keypoints),
        'camera_matrix': np.asarray(
            camera['cameraMatrix'], dtype=np.float64).reshape(3, 3),
        'dist_coeffs': dist[:5],
    }


def _skew_batch(vectors):
    """``vectors [..., 3] -> [..., 3, 3]`` skew-symmetric matrices."""
    vx, vy, vz = vectors.unbind(dim=-1)
    zeros = torch.zeros_like(vx)
    row0 = torch.stack((zeros, -vz, vy), dim=-1)
    row1 = torch.stack((vz, zeros, -vx), dim=-1)
    row2 = torch.stack((-vy, vx, zeros), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def project_camera_points(x_cam, camera_matrix, dist_coeffs):
    """Pinhole + radial/tangential distortion, matching ``project_keypoints``.

    ``x_cam`` is ``[..., 3]``.  Returns original-image pixels ``[..., 2]``.
    """
    k1, k2, p1, p2, k3 = dist_coeffs.unbind(dim=-1)
    x = x_cam[..., 0]
    y = x_cam[..., 1]
    z = x_cam[..., 2]
    x0 = x / z
    y0 = y / z
    r2 = x0 * x0 + y0 * y0
    cdist = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x0 * cdist + p1 * 2.0 * x0 * y0 + p2 * (r2 + 2.0 * x0 * x0)
    yd = y0 * cdist + p1 * (r2 + 2.0 * y0 * y0) + p2 * 2.0 * x0 * y0
    fx = camera_matrix[..., 0, 0]
    fy = camera_matrix[..., 1, 1]
    cx = camera_matrix[..., 0, 2]
    cy = camera_matrix[..., 1, 2]
    u = fx * xd + cx
    v = fy * yd + cy
    return torch.stack((u, v), dim=-1)


def projection_jacobian_xc(x_cam, camera_matrix, dist_coeffs):
    """Analytic ``d(u,v) / d(X,Y,Z)`` with distortion.  Shape ``[..., 2, 3]``."""
    k1, k2, p1, p2, k3 = dist_coeffs.unbind(dim=-1)
    x = x_cam[..., 0]
    y = x_cam[..., 1]
    z = x_cam[..., 2]
    z2 = z * z
    x0 = x / z
    y0 = y / z
    r2 = x0 * x0 + y0 * y0
    r4 = r2 * r2
    r6 = r4 * r2
    cdist = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    dcdist_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4

    # Distorted normalized coordinates.
    # xd = x0 * cdist + 2 p1 x0 y0 + p2 (r2 + 2 x0^2)
    # yd = y0 * cdist + p1 (r2 + 2 y0^2) + 2 p2 x0 y0
    dxd_dx0 = (cdist + x0 * dcdist_dr2 * 2.0 * x0
               + 2.0 * p1 * y0 + p2 * (2.0 * x0 + 4.0 * x0))
    dxd_dy0 = (x0 * dcdist_dr2 * 2.0 * y0
               + 2.0 * p1 * x0 + p2 * (2.0 * y0))
    dyd_dx0 = (y0 * dcdist_dr2 * 2.0 * x0
               + p1 * (2.0 * x0) + 2.0 * p2 * y0)
    dyd_dy0 = (cdist + y0 * dcdist_dr2 * 2.0 * y0
               + p1 * (2.0 * y0 + 4.0 * y0) + 2.0 * p2 * x0)

    dx0_dx = 1.0 / z
    dx0_dz = -x / z2
    dy0_dy = 1.0 / z
    dy0_dz = -y / z2

    dxd_dx = dxd_dx0 * dx0_dx
    dxd_dy = dxd_dy0 * dy0_dy
    dxd_dz = dxd_dx0 * dx0_dz + dxd_dy0 * dy0_dz
    dyd_dx = dyd_dx0 * dx0_dx
    dyd_dy = dyd_dy0 * dy0_dy
    dyd_dz = dyd_dx0 * dx0_dz + dyd_dy0 * dy0_dz

    fx = camera_matrix[..., 0, 0]
    fy = camera_matrix[..., 1, 1]
    ju = torch.stack((fx * dxd_dx, fx * dxd_dy, fx * dxd_dz), dim=-1)
    jv = torch.stack((fy * dyd_dx, fy * dyd_dy, fy * dyd_dz), dim=-1)
    return torch.stack((ju, jv), dim=-2)


def heatmap_centers_and_scale(crop_xy, input_size, heatmap_size):
    """UDP heatmap centers with the repository clamp / out-of-frame rule.

    ``crop_xy`` is ``[..., 2]`` in crop pixels.  In-frame axes (normalized
    crop coordinate in ``[0, 1]``) are UDP-scaled and clamped to
    ``[0, hm-1]``; a saturated axis has zero derivative.  Out-of-frame axes
    keep the unclamped continuous heatmap coordinate.
    """
    in_w = float(input_size[0])
    in_h = float(input_size[1])
    hm_w = float(heatmap_size[0])
    hm_h = float(heatmap_size[1])
    scale_x = (hm_w - 1.0) / (in_w - 1.0)
    scale_y = (hm_h - 1.0) / (in_h - 1.0)
    u_crop = crop_xy[..., 0]
    v_crop = crop_xy[..., 1]
    px = u_crop / in_w
    py = v_crop / in_h
    cx_raw = u_crop * scale_x
    cy_raw = v_crop * scale_y
    in_x = (px >= 0.0) & (px <= 1.0)
    in_y = (py >= 0.0) & (py <= 1.0)
    cx_clamp = cx_raw.clamp(0.0, hm_w - 1.0)
    cy_clamp = cy_raw.clamp(0.0, hm_h - 1.0)
    sat_x = in_x & ((cx_raw < 0.0) | (cx_raw > (hm_w - 1.0)))
    sat_y = in_y & ((cy_raw < 0.0) | (cy_raw > (hm_h - 1.0)))
    cx = torch.where(in_x, cx_clamp, cx_raw)
    cy = torch.where(in_y, cy_clamp, cy_raw)
    dscale_x = torch.where(sat_x, torch.zeros_like(cx_raw),
                           torch.full_like(cx_raw, scale_x))
    dscale_y = torch.where(sat_y, torch.zeros_like(cy_raw),
                           torch.full_like(cy_raw, scale_y))
    centers = torch.stack((cx, cy), dim=-1)
    dscale = torch.stack((dscale_x, dscale_y), dim=-1)
    return centers, dscale


def pose_to_heatmap_jacobian(keypoints_3d, rotationmatrix, translation,
                             roi_affine, camera_matrix, dist_coeffs,
                             input_size, heatmap_size):
    """Per-keypoint ``P_i = d(u_hm, v_hm) / d(dw, dt)`` with shape ``[B,K,2,6]``.

    Rotation convention: ``R = rotationmatrix.T``, ``X_cam = R @ X + t``.
    Left perturbation ``R_delta = Exp([dw]) @ R`` and ``t_delta = t + dt``,
    so ``dX_cam / dw = -skew(R @ X)`` and ``dX_cam / dt = I``.  The original
    frame ``roi_affine`` stays frozen.
    """
    rot = rotationmatrix.transpose(-1, -2)
    # X_cam[b,k] = R[b] @ X[k] + t[b]
    x_obj = keypoints_3d  # [K, 3]
    rx = torch.matmul(x_obj, rot.transpose(-1, -2))  # [B, K, 3]
    x_cam = rx + translation[:, None, :]
    z = x_cam[..., 2]
    valid_depth = torch.isfinite(x_cam).all(dim=-1) & (z > DEPTH_EPS)

    j_proj = projection_jacobian_xc(
        x_cam, camera_matrix[:, None, :, :], dist_coeffs[:, None, :])
    # dX_cam / dw = -skew(R X); dX_cam / dt = I
    dx_dw = -_skew_batch(rx)
    dx_dt = torch.eye(3, device=x_cam.device, dtype=x_cam.dtype)
    dx_dt = dx_dt.view(1, 1, 3, 3).expand_as(dx_dw)
    dx_dpose = torch.cat((dx_dw, dx_dt), dim=-1)  # [B, K, 3, 6]
    j_uv = torch.matmul(j_proj, dx_dpose)  # [B, K, 2, 6]

    sx = roi_affine[:, 0]
    sy = roi_affine[:, 1]
    ox = roi_affine[:, 2]
    oy = roi_affine[:, 3]
    uv = project_camera_points(
        x_cam, camera_matrix[:, None, :, :], dist_coeffs[:, None, :])
    u_crop = (uv[..., 0] - ox[:, None]) * sx[:, None]
    v_crop = (uv[..., 1] - oy[:, None]) * sy[:, None]
    crop_xy = torch.stack((u_crop, v_crop), dim=-1)
    centers, dscale = heatmap_centers_and_scale(
        crop_xy, input_size, heatmap_size)

    j_crop = j_uv.clone()
    j_crop[..., 0, :] = j_crop[..., 0, :] * sx[:, None, None]
    j_crop[..., 1, :] = j_crop[..., 1, :] * sy[:, None, None]
    p_i = j_crop * dscale[..., None]
    p_i = torch.where(valid_depth[..., None, None], p_i, torch.zeros_like(p_i))
    centers = torch.where(
        valid_depth[..., None], centers, torch.zeros_like(centers))
    return centers, p_i, valid_depth, crop_xy


def _window_origin(centers, heatmap_size):
    """Top-left of a WINDOW x WINDOW gather covering the Gaussian support."""
    hm_w = int(heatmap_size[0])
    hm_h = int(heatmap_size[1])
    # HeatmapGenerator: xl = floor(cx - 3*sigma - 1) with sigma=2 -> cx-7.
    start_x = torch.floor(centers[..., 0] - 7.0)
    start_y = torch.floor(centers[..., 1] - 7.0)
    return start_x, start_y, hm_w, hm_h


def gather_heatmap_windows(heatmaps, centers, heatmap_size):
    """Gather a WINDOW x WINDOW patch per keypoint with a validity mask.

    Out-of-range indices are clamped before gather and then zeroed.
    Returns ``patches [B,K,WINDOW*WINDOW]`` and ``mask`` of the same shape.
    """
    b, k, h, w = heatmaps.shape
    start_x, start_y, hm_w, hm_h = _window_origin(centers, heatmap_size)
    device = heatmaps.device
    offset = torch.arange(WINDOW, device=device, dtype=centers.dtype)
    xs = start_x[..., None] + offset.view(1, 1, WINDOW)
    ys = start_y[..., None] + offset.view(1, 1, WINDOW)
    grid_x = xs[:, :, None, :].expand(b, k, WINDOW, WINDOW)
    grid_y = ys[:, :, :, None].expand(b, k, WINDOW, WINDOW)
    valid = ((grid_x >= 0.0) & (grid_x < float(hm_w))
             & (grid_y >= 0.0) & (grid_y < float(hm_h))
             & torch.isfinite(grid_x) & torch.isfinite(grid_y))
    ix = grid_x.clamp(0, hm_w - 1).long()
    iy = grid_y.clamp(0, hm_h - 1).long()
    batch_idx = torch.arange(b, device=device)[:, None, None, None]
    kpt_idx = torch.arange(k, device=device)[None, :, None, None]
    gathered = heatmaps[batch_idx, kpt_idx, iy, ix]
    gathered = torch.where(valid, gathered, torch.zeros_like(gathered))
    flat = gathered.reshape(b, k, WINDOW * WINDOW)
    mask = valid.reshape(b, k, WINDOW * WINDOW)
    pix_x = grid_x.reshape(b, k, WINDOW * WINDOW)
    pix_y = grid_y.reshape(b, k, WINDOW * WINDOW)
    return flat, mask, pix_x, pix_y


def gaussian_center_derivatives(g_flat, pix_x, pix_y, centers, mask, sigma):
    """``D_i`` columns: ``G*(x-u)/sigma^2`` and ``G*(y-v)/sigma^2``."""
    sigma2 = float(sigma) * float(sigma)
    u = centers[..., 0].unsqueeze(-1)
    v = centers[..., 1].unsqueeze(-1)
    g = torch.where(mask, g_flat, torch.zeros_like(g_flat))
    dx = g * (pix_x - u) / sigma2
    dy = g * (pix_y - v) / sigma2
    d = torch.stack((dx, dy), dim=-1)
    d = torch.where(mask.unsqueeze(-1), d, torch.zeros_like(d))
    return d


def _safe_reduced_qr(d_i):
    """Reduced QR of ``D_i [N,2]``; zero matrices stay zero."""
    energy = d_i.square().sum(dim=(-2, -1))
    q, r = torch.linalg.qr(d_i, mode='reduced')
    dead = energy <= 0.0
    q = torch.where(dead[..., None, None], torch.zeros_like(q), q)
    r = torch.where(dead[..., None, None], torch.zeros_like(r), r)
    return q, r


def _orth_basis(matrix, s_ref, rel=REL_RANK, abs_floor=ABS_RANK):
    """Thin SVD left basis with relative / absolute rank tests.

    ``matrix`` is ``[B, M, N]``.  Invalid columns of ``U`` are zeroed so a
    later multiply stays finite.  Returns ``Q [B, M, N]`` and rank ``[B]``.
    """
    u, s, _ = torch.linalg.svd(matrix, full_matrices=False)
    thresh = torch.maximum(rel * s_ref, torch.full_like(s_ref, abs_floor))
    keep = s > thresh.unsqueeze(-1)
    q = u * keep.unsqueeze(-2).to(dtype=u.dtype)
    rank = keep.to(dtype=s.dtype).sum(dim=-1)
    return q, rank


def compress_residual_and_jacobian(pred, gt, centers, p_i, sigma, heatmap_size):
    """22-D residual and Jacobian used by the rotation projection.

    Returns ``e_small [B,22]``, ``j_small [B,22,6]`` and the per-keypoint QR
    factors needed by the high-dimensional reference check.
    """
    g_flat, mask, pix_x, pix_y = gather_heatmap_windows(
        gt, centers, heatmap_size)
    e_flat, _, _, _ = gather_heatmap_windows(pred, centers, heatmap_size)
    d_i = gaussian_center_derivatives(
        g_flat, pix_x, pix_y, centers, mask, sigma)
    q_i, r_i = _safe_reduced_qr(d_i)
    e_small_i = torch.matmul(q_i.transpose(-1, -2), e_flat.unsqueeze(-1))
    e_small_i = e_small_i.squeeze(-1)  # [B, K, 2]
    j_small_i = torch.matmul(r_i, p_i)  # [B, K, 2, 6]
    b = pred.shape[0]
    e_small = e_small_i.reshape(b, NUM_KEYPOINTS * 2)
    j_small = j_small_i.reshape(b, NUM_KEYPOINTS * 2, 6)
    return e_small, j_small, q_i, r_i, d_i, e_flat


def rotation_projection_from_small(e_small, j_small):
    """Translation removal + rotation projection on the 22-D representation."""
    j_r = j_small[:, :, :3]
    j_t = j_small[:, :, 3:]
    # Rank tests and bases in FP64; residual stays connected in the working dtype.
    j_r64 = j_r.detach().double()
    j_t64 = j_t.detach().double()
    _, s_t, _ = torch.linalg.svd(j_t64, full_matrices=False)
    s_t_max = s_t[:, 0]
    q_t, _ = _orth_basis(j_t64, s_t_max)
    proj_t = torch.matmul(q_t.transpose(-1, -2), j_r64)
    a_r = j_r64 - torch.matmul(q_t, proj_t)
    _, s_r, _ = torch.linalg.svd(j_r64, full_matrices=False)
    s_r_max = s_r[:, 0]
    q_r, rank = _orth_basis(a_r, s_r_max)
    q_r = q_r.to(dtype=e_small.dtype)
    coeff = torch.matmul(q_r.transpose(-1, -2), e_small.unsqueeze(-1)).squeeze(-1)
    energy = coeff.square().sum(dim=-1)
    # Rank-0 samples contribute a differentiable zero.
    energy = torch.where(rank > 0, energy, torch.zeros_like(energy))
    return energy, rank


def highdim_rotation_projection(pred, gt, centers, p_i, sigma, heatmap_size):
    """Full heatmap-space reference used only by the no-data verify script."""
    b, k, h, w = pred.shape
    e = (pred - gt).reshape(b, k * h * w)
    j_cols = []
    yy, xx = torch.meshgrid(
        torch.arange(h, device=pred.device, dtype=pred.dtype),
        torch.arange(w, device=pred.device, dtype=pred.dtype),
        indexing='ij')
    sigma2 = float(sigma) * float(sigma)
    for idx in range(k):
        g = gt[:, idx]
        u = centers[:, idx, 0].view(b, 1, 1)
        v = centers[:, idx, 1].view(b, 1, 1)
        d_x = g * (xx - u) / sigma2
        d_y = g * (yy - v) / sigma2
        # Outside the generator window G is already 0.
        d = torch.stack((d_x, d_y), dim=-1).reshape(b, h * w, 2)
        j_i = torch.matmul(d, p_i[:, idx])  # [B, HW, 6]
        j_cols.append(j_i)
    j_full = torch.cat(j_cols, dim=1)  # [B, K*HW, 6]
    energy, rank = rotation_projection_from_small(e, j_full)
    return energy, rank


class LossHeatmapMSERotationProjection(nn.Module):
    """Original heatmap MSE plus the rotation-projection residual term."""

    uses_rotation_projection = True

    def __init__(self, weight=1.0, sigma=SIGMA_DEFAULT, input_size=None,
                 heatmap_size=None, keypoints_3d=None, camera_matrix=None,
                 dist_coeffs=None, point_weights=None):
        super(LossHeatmapMSERotationProjection, self).__init__()
        value = float(weight)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                'ROTATION_PROJECTION_WEIGHT must be finite and nonnegative')
        self.weight = value
        self.sigma = float(sigma)
        if self.sigma <= 0.0:
            raise ValueError('sigma must be positive')
        if input_size is None or heatmap_size is None:
            raise ValueError(
                'rotation projection loss requires input_size and heatmap_size')
        self.input_size = (float(input_size[0]), float(input_size[1]))
        self.heatmap_size = (int(heatmap_size[0]), int(heatmap_size[1]))
        if point_weights is None:
            self.register_buffer('point_weights', None, persistent=False)
        else:
            weights = torch.as_tensor(point_weights, dtype=torch.float32)
            self.register_buffer('point_weights', weights, persistent=False)
        if keypoints_3d is None or camera_matrix is None or dist_coeffs is None:
            raise ValueError(
                'rotation projection loss requires CAD keypoints and camera')
        self.register_buffer(
            'keypoints_3d',
            torch.as_tensor(_as_numpy_points(keypoints_3d), dtype=torch.float32),
            persistent=False)
        self.register_buffer(
            'camera_matrix',
            torch.as_tensor(camera_matrix, dtype=torch.float32).reshape(3, 3),
            persistent=False)
        dist = torch.as_tensor(dist_coeffs, dtype=torch.float32).reshape(-1)
        if dist.numel() < 5:
            padded = torch.zeros(5, dtype=torch.float32)
            padded[:dist.numel()] = dist
            dist = padded
        self.register_buffer('dist_coeffs', dist[:5], persistent=False)
        self.last_components = {}

    def set_geometry(self, keypoints_3d, camera_matrix, dist_coeffs):
        device = self.keypoints_3d.device
        self.keypoints_3d = torch.as_tensor(
            _as_numpy_points(keypoints_3d), dtype=torch.float32, device=device)
        self.camera_matrix = torch.as_tensor(
            camera_matrix, dtype=torch.float32, device=device).reshape(3, 3)
        dist = torch.as_tensor(
            dist_coeffs, dtype=torch.float32, device=device).reshape(-1)
        if dist.numel() < 5:
            padded = torch.zeros(5, dtype=torch.float32, device=device)
            padded[:dist.numel()] = dist
            dist = padded
        self.dist_coeffs = dist[:5]

    def _geometry_batch(self, batch, device, dtype):
        k = self.keypoints_3d.to(device=device, dtype=dtype)
        cam = self.camera_matrix.to(device=device, dtype=dtype)
        dist = self.dist_coeffs.to(device=device, dtype=dtype)
        cam_b = cam.view(1, 3, 3).expand(batch, 3, 3)
        dist_b = dist.view(1, 5).expand(batch, 5)
        return k, cam_b, dist_b

    def forward(self, pred, gt, keypoints, rotationmatrix, translation,
                roi_affine):
        del keypoints  # centers come from the frozen-affine pose projection
        if pred.shape != gt.shape:
            raise ValueError(
                f'heatmap prediction {tuple(pred.shape)} != target '
                f'{tuple(gt.shape)}')
        if pred.ndim != 4 or pred.shape[1] != NUM_KEYPOINTS:
            raise ValueError('rotation projection expects [B,11,H,W] heatmaps')
        device_type = pred.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            pred32 = pred.float()
            gt32 = gt.float()
            l_main = _weighted_heatmap_mse(pred32, gt32, self.point_weights)
            batch = pred32.shape[0]
            rot = rotationmatrix.float()
            trans = translation.float().reshape(batch, 3)
            affine = roi_affine.float().reshape(batch, 4)
            with torch.no_grad():
                k3d, cam_b, dist_b = self._geometry_batch(
                    batch, pred32.device, torch.float32)
                centers, p_i, _, _ = pose_to_heatmap_jacobian(
                    k3d, rot, trans, affine, cam_b, dist_b,
                    self.input_size, self.heatmap_size)
                g_flat, mask, pix_x, pix_y = gather_heatmap_windows(
                    gt32, centers, self.heatmap_size)
                d_i = gaussian_center_derivatives(
                    g_flat, pix_x, pix_y, centers, mask, self.sigma)
                q_i, r_i = _safe_reduced_qr(d_i)
            # Residual projection stays connected to the predicted heatmap.
            e_flat, _, _, _ = gather_heatmap_windows(
                pred32, centers, self.heatmap_size)
            e_small = torch.matmul(
                q_i.transpose(-1, -2), e_flat.unsqueeze(-1)).squeeze(-1)
            e_small = e_small.reshape(batch, NUM_KEYPOINTS * 2)
            j_small = torch.matmul(r_i, p_i).reshape(
                batch, NUM_KEYPOINTS * 2, 6)
            energy, rank = rotation_projection_from_small(e_small, j_small)
            l_rot = (energy / float(NUM_KEYPOINTS)).mean()
            if not torch.isfinite(l_rot):
                l_rot = torch.zeros((), device=pred32.device, dtype=pred32.dtype)
            total = l_main + self.weight * l_rot
            denom = torch.clamp(l_main.detach(), min=1e-12)
            self.last_components = {
                'rot_main': l_main.detach(),
                'rot_projection': l_rot.detach(),
                'rot_projection_over_main': (l_rot.detach() / denom),
                'rot_effective_rank': rank.mean().detach(),
            }
            return total


def camera_json_path(cfg):
    camera = str(cfg.DATASET.CAMERA)
    if camera.endswith('camera.json') or camera.endswith('.json'):
        return camera
    return join(str(cfg.DATASET.ROOT), str(cfg.DATASET.DATANAME), camera)
