#!/usr/bin/env python
"""MiDGeom-H Counterfactual Crop: frozen-weight mechanism diagnostic.

Five equal-scale windows on synthetic validation only.  Does not train,
does not change the official evaluation protocol, and does not write the
main table.  Competitor pose ``R_alt`` is a geometric intervention used
only to define crop displacement; it is never treated as ground truth.

Coordinate conventions
----------------------
* CSV quaternion is ``[qw, qx, qy, qz]``.
* Dataset ``rotationmatrix = quat2dcm(q)``; object-to-camera is
  ``R = rotationmatrix.T``.
* Crop affine ``(sx, sy, ox, oy)``: ``original = crop_pixel / (sx, sy) + (ox, oy)``.
* UDP decode uses pixel interval ``447/111``; crop affine uses 448.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import csv
import hashlib
import json
import os
import os.path as osp
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

import _init_paths  # noqa: F401
import diag_lib as D
from config import cfg as BASE_CFG, update_config
from nets import build_spnv2
from utils.metrics import error_orientation, error_translation
from utils.postprocess import (
    heatmap_to_input_pixel,
    pnp,
    project_keypoints,
    quat2dcm,
    solve_pose_from_heatmaps,
)
from utils.roi import crop_resize, points_to_crop, square_expand_box
from utils.utils import load_camera_intrinsics, load_tango_3d_keypoints

try:
    from diag_midgeom_coarse_aux_perframe import (
        filenames as coarse_filenames,
        load_mat as coarse_load_mat,
        pair_by_filename as coarse_pair_by_filename,
    )
except ImportError:  # pragma: no cover - fallback if the helper is absent
    coarse_filenames = None
    coarse_load_mat = None
    coarse_pair_by_filename = None


REPO = Path(__file__).resolve().parents[3]
CFG_PATH = 'configs/active/zznet-S-midgeom-h.yaml'
EXP_NAME = 'zznet-S_baseline_v2_midgeom_h_261220_seed2025'
CKPT = REPO / 'checkpoints' / EXP_NAME / 'model_final.pth.tar'
H_TABLE = REPO / 'results/tables/baseline_s' / EXP_NAME
C_EXP = 'zznet-S_baseline_v2.2_midgeom_coarse_aux_261230_seed2025'
C_TABLE = REPO / 'results/tables/baseline_s' / C_EXP
DEFAULT_OUT = REPO / 'results/diagnostics/midgeom_counterfactual_crop_261231'

INPUT_SIZE = (448, 448)
HEATMAP_SIZE = (112, 112)
IMAGE_SIZE = (1920, 1200)
VAL_K = 1.2
MIN_SIDE = 1.0
SIGMA = 2.0
N_VAL = 11994
SEED = 2025
BOOTSTRAP_REPEATS = 10000
HIST_EQ = 0.596417
HIST_FAIL30 = 5
HIST_REJECT = 0

WINDOW_NAMES = (
    'original', 'toward', 'away', 'orthogonal_pos', 'orthogonal_neg')
SWAP_BODY = {0: 3, 3: 0, 1: 2, 2: 1, 4: 7, 7: 4, 5: 6, 6: 5}
S_REFLECT = np.diag([-1.0, 1.0, 1.0]).astype(np.float64)
J_ROT = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
EPS_L0 = 1e-6
EPS_U = 1e-6
EPS_D = 1e-6
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(jsonable(payload), handle, indent=2, ensure_ascii=False)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dist_stats(values):
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return {'n': 0, 'n_finite': 0, 'mean': None, 'median': None,
                'p25': None, 'p75': None, 'p95': None, 'max': None,
                'min': None, 'positive_share': None}
    return {
        'n': int(x.size),
        'n_finite': int(finite.size),
        'mean': float(finite.mean()),
        'median': float(np.median(finite)),
        'p25': float(np.percentile(finite, 25)),
        'p75': float(np.percentile(finite, 75)),
        'p95': float(np.percentile(finite, 95)),
        'max': float(finite.max()),
        'min': float(finite.min()),
        'positive_share': float(np.mean(finite > 0.0)),
    }


def bootstrap_mean(values, seed=SEED, repeats=BOOTSTRAP_REPEATS):
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return {'n': 0, 'mean': None, 'low': None, 'high': None}
    rng = np.random.default_rng(int(seed))
    n = int(finite.size)
    means = np.empty(int(repeats), dtype=np.float64)
    chunk = 1000
    for start in range(0, int(repeats), chunk):
        stop = min(int(repeats), start + chunk)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = finite[idx].mean(axis=1)
    return {
        'n': n,
        'mean': float(finite.mean()),
        'low': float(np.percentile(means, 2.5)),
        'high': float(np.percentile(means, 97.5)),
        'repeats': int(repeats),
        'seed': int(seed),
    }


def metric_block(values, seed=SEED):
    out = dist_stats(values)
    out['bootstrap_95ci'] = bootstrap_mean(values, seed=seed)
    return out


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def quat2dcm64(q):
    """Float64 copy of ``utils.postprocess.quat2dcm``; q = [qw, qx, qy, qz]."""
    q = np.asarray(q, dtype=np.float64).reshape(4)
    q = q / np.linalg.norm(q)
    q0, q1, q2, q3 = q
    dcm = np.zeros((3, 3), dtype=np.float64)
    dcm[0, 0] = 2 * q0 ** 2 - 1 + 2 * q1 ** 2
    dcm[1, 1] = 2 * q0 ** 2 - 1 + 2 * q2 ** 2
    dcm[2, 2] = 2 * q0 ** 2 - 1 + 2 * q3 ** 2
    dcm[0, 1] = 2 * q1 * q2 + 2 * q0 * q3
    dcm[0, 2] = 2 * q1 * q3 - 2 * q0 * q2
    dcm[1, 0] = 2 * q1 * q2 - 2 * q0 * q3
    dcm[1, 2] = 2 * q2 * q3 + 2 * q0 * q1
    dcm[2, 0] = 2 * q1 * q3 + 2 * q0 * q2
    dcm[2, 1] = 2 * q2 * q3 - 2 * q0 * q1
    return dcm


def object_to_camera(q):
    return quat2dcm64(q).T


def householder(n):
    n = np.asarray(n, dtype=np.float64).reshape(3)
    n = n / np.linalg.norm(n)
    return np.eye(3, dtype=np.float64) - 2.0 * np.outer(n, n)


def competitor_rotation(R, t):
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(3)
    n = t / np.linalg.norm(t)
    Hn = householder(n)
    R_alt = Hn @ R @ S_REFLECT
    return R_alt, Hn, n


def rotation_angle_deg(R_a, R_b):
    rel = np.asarray(R_a, dtype=np.float64).T @ np.asarray(R_b, dtype=np.float64)
    trace = np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace)))


def project_with_R(R, t, K, dist, xyz):
    """Pinhole + radial/tangential distortion; xyz is [N, 3] or [3, N]."""
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(3)
    K = np.asarray(K, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64).reshape(-1)
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.shape[0] == 3 and pts.shape[1] != 3:
        pts = pts.T
    cam = (R @ pts.T).T + t[None, :]
    z = cam[:, 2]
    x0 = cam[:, 0] / z
    y0 = cam[:, 1] / z
    r2 = x0 * x0 + y0 * y0
    cdist = 1.0 + dist[0] * r2 + dist[1] * r2 * r2 + dist[4] * r2 * r2 * r2
    x = x0 * cdist + dist[2] * 2.0 * x0 * y0 + dist[3] * (r2 + 2.0 * x0 * x0)
    y = y0 * cdist + dist[2] * (r2 + 2.0 * y0 * y0) + dist[3] * 2.0 * x0 * y0
    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]
    return np.stack((u, v), axis=-1), z, cam


def aabb_center_scale(points):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    center = 0.5 * (mn + mx)
    scale = float(max(mx[0] - mn[0], mx[1] - mn[1]))
    return center, scale, np.array([mn[0], mn[1], mx[0], mx[1]], dtype=np.float64)


def production_raw_box(kp_px):
    pts = np.asarray(kp_px, dtype=np.float64).reshape(-1, 2)
    return np.array([pts[:, 0].min(), pts[:, 1].min(),
                     pts[:, 0].max(), pts[:, 1].max()], dtype=np.float64)


def window_from_center(center, side):
    cx, cy = float(center[0]), float(center[1])
    half = 0.5 * float(side)
    return np.array([cx - half, cy - half, cx + half, cy + half],
                    dtype=np.float64)


def five_windows(a0, d, w0):
    a0 = np.asarray(a0, dtype=np.float64).reshape(2)
    d = np.asarray(d, dtype=np.float64).reshape(2)
    centers = {
        'original': a0,
        'toward': a0 + d,
        'away': a0 - d,
        'orthogonal_pos': a0 + (J_ROT @ d),
        'orthogonal_neg': a0 - (J_ROT @ d),
    }
    boxes = {name: window_from_center(centers[name], w0) for name in WINDOW_NAMES}
    return centers, boxes


def crop_depends_on_reflect(box, width, height):
    x1, y1, x2, y2 = [float(v) for v in np.asarray(box, dtype=np.float64)]
    return bool(x1 < 0.0 or y1 < 0.0 or x2 > float(width) or y2 > float(height))


def keypoints_inside_crop(kp_px, affine, out_size=INPUT_SIZE):
    crop = D.original_to_crop(kp_px, affine)
    lo, hi = 0.0, float(out_size[0] - 1)
    inside = np.all((crop >= lo) & (crop <= hi), axis=1)
    return bool(np.all(inside)), crop, inside


def vec8(points):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)[:8]
    return pts.reshape(-1)


def similarity_basis(points8):
    pts = np.asarray(points8, dtype=np.float64).reshape(8, 2)
    centroid = pts.mean(axis=0)
    tx = np.tile(np.array([1.0, 0.0]), 8)
    ty = np.tile(np.array([0.0, 1.0]), 8)
    centered = pts - centroid[None, :]
    ts = centered.reshape(-1)
    tr = np.stack((-centered[:, 1], centered[:, 0]), axis=1).reshape(-1)
    B = np.stack((tx, ty, ts, tr), axis=1)
    return B, centroid


def orthonormal_complement(B, rank_tol=1e-10):
    B = np.asarray(B, dtype=np.float64)
    u, s, _ = np.linalg.svd(B, full_matrices=False)
    rank = int(np.sum(s > rank_tol * max(float(s[0]), 1.0)))
    Q = u[:, :rank]
    P = np.eye(B.shape[0], dtype=np.float64) - Q @ Q.T
    return P, Q, s, rank


def direction_response(delta16, P, u, l0, project=True):
    delta16 = np.asarray(delta16, dtype=np.float64).reshape(-1)
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    nu = float(np.linalg.norm(u))
    if (not np.isfinite(nu)) or nu <= EPS_U or (not np.isfinite(l0)) or l0 <= EPS_L0:
        return float('nan'), 'degenerate_u_or_l0'
    vec = P @ delta16 if project else delta16
    if not np.isfinite(vec).all():
        return float('nan'), 'nonfinite_delta'
    return float(np.dot(vec, u) / (nu * float(l0))), None


# ---------------------------------------------------------------------------
# Decode / pose
# ---------------------------------------------------------------------------
def decode_and_solve(heatmaps, affine, camera, xyz_pnp, q_gt, t_gt, gt_px):
    hm = heatmaps.detach().float().cpu() if torch.is_tensor(heatmaps) else torch.as_tensor(
        np.asarray(heatmaps, dtype=np.float32))
    keypts, q_pr, t_pr, reject = solve_pose_from_heatmaps(
        hm, list(INPUT_SIZE), None, camera, xyz_pnp,
        udp=True, roi_affine=tuple(float(v) for v in affine),
        use_ransac=False, camera_check=False, sigma=SIGMA)
    decode = D.decode_heatmaps(hm.numpy(), sigma=SIGMA, input_size=INPUT_SIZE)
    peak_orig = D.crop_to_original(decode['peak_px'], affine)
    dark_orig = np.asarray(keypts.numpy(), dtype=np.float64)
    gt_px = np.asarray(gt_px, dtype=np.float64)
    peak_err = np.linalg.norm(peak_orig - gt_px, axis=1)
    dark_err = np.linalg.norm(dark_orig - gt_px, axis=1)
    row = {
        'reject': bool(reject or q_pr is None),
        'peak_orig': peak_orig,
        'dark_orig': dark_orig,
        'peak_err_orig': peak_err,
        'dark_err_orig': dark_err,
        'q': None if q_pr is None else np.asarray(q_pr, dtype=np.float64),
        't': None if t_pr is None else np.asarray(t_pr, dtype=np.float64),
    }
    if row['reject']:
        row.update({
            'eq': float('nan'), 'er': float('nan'), 'et': float('nan'),
            'et_norm': float('nan'), 'epose': float('nan'),
            'fail30': True, 'reproj': float('nan'),
        })
        return row
    er = float(error_orientation(q_pr, q_gt, 'quaternion'))
    et = float(error_translation(t_pr, t_gt))
    t_norm = float(np.linalg.norm(np.asarray(t_gt, dtype=np.float64)))
    et_norm = et / max(t_norm, 1e-12)
    reproj = project_keypoints(
        q_pr, t_pr, camera['cameraMatrix'], camera['distCoeffs'],
        np.asarray(xyz_pnp, dtype=np.float64).T
        if np.asarray(xyz_pnp).shape[0] != 3 else xyz_pnp)
    reproj = np.asarray(reproj, dtype=np.float64).T
    row.update({
        'eq': er,  # synthetic: no HIL threshold
        'er': er,
        'et': et,
        'et_norm': et_norm,
        'epose': float(np.deg2rad(er) + et_norm),
        'fail30': bool(er > 30.0),
        'reproj': float(np.mean(np.linalg.norm(reproj - dark_orig, axis=1))),
    })
    return row


def normalize_crops(crops, device):
    array = np.stack(crops, axis=0).astype(np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(array.transpose(0, 3, 1, 2)).to(device)
    return tensor


# ---------------------------------------------------------------------------
# Unit checks (no SPEED+ images / labels)
# ---------------------------------------------------------------------------
def _record(results, name, ok, detail):
    results.append({'name': name, 'ok': bool(ok), 'detail': detail})
    return bool(ok)


def run_self_check(xyz, camera=None):
    results = []
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.shape[0] == 3:
        xyz = xyz.T

    # 1. Reflection / competitor legality and involution.
    pair_ok = True
    pair_detail = {}
    for i, j in SWAP_BODY.items():
        err = float(np.linalg.norm(S_REFLECT @ xyz[i] - xyz[j]))
        pair_detail['%d_to_%d' % (i, j)] = err
        pair_ok = pair_ok and err < 1e-12
    d89 = float(np.linalg.norm(S_REFLECT @ xyz[8] - xyz[9]))
    d10 = min(float(np.linalg.norm(S_REFLECT @ xyz[10] - xyz[k])) for k in range(11))
    _record(results, 'body_mirror_pairs', pair_ok, pair_detail)
    _record(results, 'attachment_8_9_approx', d89 < 0.01, {'rms_m': d89})
    _record(results, 'point10_no_mirror', d10 > 0.2, {'min_m': d10})
    _record(results, 'S_involution',
            np.max(np.abs(S_REFLECT @ S_REFLECT - np.eye(3))) < 1e-15,
            {'max_abs': float(np.max(np.abs(S_REFLECT @ S_REFLECT - np.eye(3))))})

    rng = np.random.RandomState(2025)
    legality = []
    for _ in range(32):
        q = rng.normal(size=4)
        q = q / np.linalg.norm(q)
        t = rng.normal(size=3)
        t[2] = abs(t[2]) + 3.0
        R = object_to_camera(q)
        R_alt, Hn, n = competitor_rotation(R, t)
        ortho = float(np.max(np.abs(R_alt.T @ R_alt - np.eye(3))))
        det = float(np.linalg.det(R_alt))
        invol = float(np.max(np.abs(Hn @ R_alt @ S_REFLECT - R)))
        Hn2 = float(np.max(np.abs(Hn @ Hn - np.eye(3))))
        legality.append((ortho, det, invol, Hn2, float(np.linalg.det(Hn))))
    ortho_max = max(v[0] for v in legality)
    det_err = max(abs(v[1] - 1.0) for v in legality)
    invol_max = max(v[2] for v in legality)
    _record(results, 'competitor_rotation_legal',
            ortho_max < 1e-10 and det_err < 1e-10 and invol_max < 1e-10,
            {'ortho_max': ortho_max, 'det_err': det_err, 'invol_max': invol_max})

    q_ref = np.array([0.9, 0.1, -0.2, 0.3], dtype=np.float64)
    q_ref = q_ref / np.linalg.norm(q_ref)
    dcm_err = float(np.max(np.abs(
        quat2dcm64(q_ref) - quat2dcm(q_ref.astype(np.float32)).astype(np.float64))))
    _record(results, 'quat2dcm64_matches_repo', dcm_err < 1e-6, {'max_abs': dcm_err})

    # 2. Parallel projection: swapped competitor body points match original.
    q = np.array([0.8, -0.2, 0.3, 0.4], dtype=np.float64)
    q = q / np.linalg.norm(q)
    t = np.array([0.15, -0.25, 6.0], dtype=np.float64)
    R = object_to_camera(q)
    R_alt, Hn, n = competitor_rotation(R, t)

    def ortho_proj(Rm, pts):
        cam = (Rm @ pts.T).T + t[None, :]
        return cam - np.outer(cam @ n, n)

    orig_b = ortho_proj(R, xyz[:8])
    alt_b = ortho_proj(R_alt, xyz[:8])
    swap_err = [float(np.linalg.norm(alt_b[SWAP_BODY[i]] - orig_b[i]))
                for i in range(8)]
    noswap = [float(np.linalg.norm(alt_b[i] - orig_b[i])) for i in range(8)]
    _record(results, 'parallel_projection_swap_match',
            max(swap_err) < 1e-10 and float(np.mean(noswap)) > 0.05,
            {'swap_max': max(swap_err), 'noswap_mean': float(np.mean(noswap))})

    # Dummy camera for later projection / window tests.
    if camera is None:
        K = np.array([[1000.0, 0.0, 960.0],
                      [0.0, 1000.0, 600.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.zeros(5, dtype=np.float64)
    else:
        K = np.asarray(camera['cameraMatrix'], dtype=np.float64)
        dist = np.asarray(camera['distCoeffs'], dtype=np.float64).reshape(-1)

    p, z, _ = project_with_R(R, t, K, dist, xyz)
    p_alt, z_alt, _ = project_with_R(R_alt, t, K, dist, xyz)
    _record(results, 'projection_finite_positive_depth',
            bool(np.isfinite(p).all() and np.isfinite(p_alt).all()
                 and np.all(z > 0) and np.all(z_alt > 0)),
            {'z_min': float(z.min()), 'z_alt_min': float(z_alt.min())})

    if camera is not None:
        prod = project_keypoints(q, t, camera['cameraMatrix'],
                                 camera['distCoeffs'], xyz.T).T
        proj_err = float(np.max(np.abs(prod.astype(np.float64) - p)))
        _record(results, 'float64_projector_matches_repo',
                proj_err < 1e-3, {'max_abs_px': proj_err})

    # 3-4. Five windows: equal scale, equal move, opposite / orthogonal, d=0.
    b0, l0, _ = aabb_center_scale(p[:8])
    b1, l1, _ = aabb_center_scale(p_alt[:8])
    a0, _, raw = aabb_center_scale(p)
    a1, _, _ = aabb_center_scale(p_alt)
    c0 = (a0 - b0) / l0
    c1 = (a1 - b1) / l1
    d = l0 * (c1 - c0)
    box0 = square_expand_box(production_raw_box(p), VAL_K, MIN_SIDE)
    w0 = float(box0[2] - box0[0])
    a0_box = np.array([0.5 * (box0[0] + box0[2]), 0.5 * (box0[1] + box0[3])])
    centers, boxes = five_windows(a0_box, d, w0)
    sides = [float(boxes[n][2] - boxes[n][0]) for n in WINDOW_NAMES]
    moves = [float(np.linalg.norm(centers[n] - a0_box))
             for n in WINDOW_NAMES if n != 'original']
    toward_away = centers['toward'] - centers['away']
    orth_dot = float(np.dot(centers['orthogonal_pos'] - a0_box, d))
    _record(results, 'five_windows_equal_scale',
            max(abs(s - w0) for s in sides) < 1e-12, {'sides': sides, 'w0': w0})
    _record(results, 'intervention_moves_equal',
            max(moves) - min(moves) < 1e-10, {'moves': moves, 'd_norm': float(np.linalg.norm(d))})
    _record(results, 'toward_away_opposite',
            float(np.linalg.norm(toward_away - 2.0 * d)) < 1e-10,
            {'toward_minus_away': toward_away.tolist()})
    _record(results, 'orthogonal_perp_to_d',
            abs(orth_dot) < 1e-10, {'dot': orth_dot})
    centers0, boxes0 = five_windows(a0_box, np.zeros(2), w0)
    same = all(np.max(np.abs(boxes0[n] - boxes0['original'])) < 1e-12
               for n in WINDOW_NAMES)
    _record(results, 'zero_d_windows_identical', same, {})

    # 5. Affine round-trip; UDP 447/111 is not the crop-affine 448 scale.
    dummy = np.zeros((1200, 1920, 3), dtype=np.uint8)
    crop, affine = crop_resize(dummy, boxes['original'], INPUT_SIZE,
                               interpolation=cv2.INTER_LINEAR,
                               border_mode='reflect101')
    sx, sy, ox, oy = affine
    pts = p.copy()
    crop_px = D.original_to_crop(pts, affine)
    back = D.crop_to_original(crop_px, affine)
    rt = float(np.max(np.abs(back - pts)))
    udp_from_hm = heatmap_to_input_pixel(
        np.array([[10.0, 20.0]]), INPUT_SIZE, HEATMAP_SIZE, True)[0]
    wrong_448 = np.array([10.0 * 448.0 / 112.0, 20.0 * 448.0 / 112.0])
    udp_ok = abs(udp_from_hm[0] - 10.0 * 447.0 / 111.0) < 1e-12
    mixed = float(np.linalg.norm(udp_from_hm - wrong_448))
    _record(results, 'affine_roundtrip', rt < 1e-9, {'max_abs_px': rt, 'sx': float(sx)})
    _record(results, 'udp_scale_not_448',
            udp_ok and mixed > 0.1,
            {'udp': udp_from_hm.tolist(), 'mixed_diff': mixed})

    # 6. Constant original-frame prediction: window change yields zero response.
    xhat = p[:8].copy()
    recovered = []
    for name in WINDOW_NAMES:
        _, aff = crop_resize(dummy, boxes[name], INPUT_SIZE,
                             border_mode='reflect101')
        crop_pred = D.original_to_crop(xhat, aff)
        recovered.append(D.crop_to_original(crop_pred, aff))
    rec_err = max(float(np.max(np.abs(r - xhat))) for r in recovered)
    B, _ = similarity_basis(p[:8])
    P, _, _, rank = orthonormal_complement(B)
    u = P @ (vec8(p_alt) - vec8(p))
    s_zero = []
    for rec in recovered[1:]:
        s, reason = direction_response(vec8(rec) - vec8(recovered[0]), P, u, l0)
        s_zero.append(s)
    _record(results, 'constant_prediction_zero_response',
            rec_err < 1e-9 and max(abs(v) for v in s_zero) < 1e-12,
            {'recover_err': rec_err, 's': s_zero, 'rank': rank})

    # 7. Similarity transforms are removed by P.
    centroid = p[:8].mean(axis=0)
    trans = p[:8] + np.array([3.5, -2.25])
    scaled = centroid + 1.07 * (p[:8] - centroid)
    ang = np.deg2rad(8.0)
    rotm = np.array([[np.cos(ang), -np.sin(ang)],
                     [np.sin(ang), np.cos(ang)]])
    rotated = (rotm @ (p[:8] - centroid).T).T + centroid
    sim_norms = []
    for changed in (trans, scaled, rotated):
        delta = vec8(changed) - vec8(p[:8])
        sim_norms.append(float(np.linalg.norm(P @ delta)))
    raw_norms = [
        float(np.linalg.norm(vec8(trans) - vec8(p[:8]))),
        float(np.linalg.norm(vec8(scaled) - vec8(p[:8]))),
        float(np.linalg.norm(vec8(rotated) - vec8(p[:8]))),
    ]
    _record(results, 'similarity_removed_by_P',
            max(sim_norms) < 1e-8 and min(raw_norms) > 1.0,
            {'P_delta': sim_norms, 'raw_delta': raw_norms})

    # 8. Signed competitor change.
    delta_pos = 0.25 * (P @ (vec8(p_alt) - vec8(p)))
    s_pos, _ = direction_response(delta_pos, P, u, l0)
    s_neg, _ = direction_response(-delta_pos, P, u, l0)
    _record(results, 'signed_competitor_response',
            s_pos > 0.0 and s_neg < 0.0,
            {'s_pos': s_pos, 's_neg': s_neg, 'u_norm': float(np.linalg.norm(u))})

    ok = all(item['ok'] for item in results)
    return {'ok': ok, 'n_checks': len(results),
            'n_failed': int(sum(not item['ok'] for item in results)),
            'checks': results}


# ---------------------------------------------------------------------------
# CoarseAux saved-result analysis
# ---------------------------------------------------------------------------
def _rmse(err):
    err = np.asarray(err, dtype=np.float64)
    return np.sqrt(np.mean(np.square(err), axis=1))


def _group_terms(peak, dark, step, idx):
    peak = np.asarray(peak, dtype=np.float64)
    dark = np.asarray(dark, dtype=np.float64)
    step = np.asarray(step, dtype=np.float64)
    a = np.square(peak)
    b = np.square(dark)
    t = np.square(step)
    alignment = a + t - b
    peak_rmse = _rmse(peak)
    dark_rmse = _rmse(dark)
    denom = peak_rmse + dark_rmse
    n = peak.shape[0]
    align_mean = alignment[:, idx].sum(axis=1) / 11.0
    step_mean = t[:, idx].sum(axis=1) / 11.0
    align_term = np.zeros(n, dtype=np.float64)
    step_term = np.zeros(n, dtype=np.float64)
    nz = denom > 0
    align_term[nz] = align_mean[nz] / denom[nz]
    step_term[nz] = step_mean[nz] / denom[nz]
    return {
        'peak_rmse': peak_rmse,
        'dark_rmse': dark_rmse,
        'align_term': align_term,
        'step_term': step_term,
        'identity_residual': (peak_rmse - dark_rmse) - (
            (alignment.mean(axis=1) / np.where(denom > 0, denom, 1.0))
            - (t.mean(axis=1) / np.where(denom > 0, denom, 1.0))
        ) * (denom > 0),
    }


def _partition_summary(mask, h_peak, h_dark, c_peak, c_dark, h_terms, c_terms):
    n = int(mask.sum())
    if n == 0:
        return {'n': 0}
    out = {
        'n': n,
        'H_peak_rmse': float(h_peak[mask].mean()),
        'H_dark_rmse': float(h_dark[mask].mean()),
        'CoarseAux_peak_rmse': float(c_peak[mask].mean()),
        'CoarseAux_dark_rmse': float(c_dark[mask].mean()),
        'delta_peak_CoarseAux_minus_H': float((c_peak[mask] - h_peak[mask]).mean()),
        'delta_dark_CoarseAux_minus_H': float((c_dark[mask] - h_dark[mask]).mean()),
        'H_dark_gain': float((h_peak[mask] - h_dark[mask]).mean()),
        'CoarseAux_dark_gain': float((c_peak[mask] - c_dark[mask]).mean()),
        'H_align_term': float(h_terms['align_all'][mask].mean()),
        'H_step_term': float(h_terms['step_all'][mask].mean()),
        'CoarseAux_align_term': float(c_terms['align_all'][mask].mean()),
        'CoarseAux_step_term': float(c_terms['step_all'][mask].mean()),
        'delta_align_term': float(
            (c_terms['align_all'][mask] - h_terms['align_all'][mask]).mean()),
        'delta_step_term': float(
            (c_terms['step_all'][mask] - h_terms['step_all'][mask]).mean()),
        'H_body_align': float(h_terms['align_body'][mask].mean()),
        'H_att_align': float(h_terms['align_att'][mask].mean()),
        'CoarseAux_body_align': float(c_terms['align_body'][mask].mean()),
        'CoarseAux_att_align': float(c_terms['align_att'][mask].mean()),
        'H_body_step': float(h_terms['step_body'][mask].mean()),
        'H_att_step': float(h_terms['step_att'][mask].mean()),
        'CoarseAux_body_step': float(c_terms['step_body'][mask].mean()),
        'CoarseAux_att_step': float(c_terms['step_att'][mask].mean()),
        'delta_body_peak': float(
            (_rmse_group_delta(c_terms, h_terms, mask, 'peak_body'))),
        'delta_att_peak': float(
            (_rmse_group_delta(c_terms, h_terms, mask, 'peak_att'))),
        'delta_body_dark': float(
            (_rmse_group_delta(c_terms, h_terms, mask, 'dark_body'))),
        'delta_att_dark': float(
            (_rmse_group_delta(c_terms, h_terms, mask, 'dark_att'))),
    }
    return out


def _rmse_group_delta(c_terms, h_terms, mask, key):
    return float((c_terms[key][mask] - h_terms[key][mask]).mean())


def analyze_coarse_aux():
    if coarse_load_mat is None:
        return {'ok': False, 'reason': 'missing diag_midgeom_coarse_aux_perframe helpers'}
    domains = ('lightbox', 'sunlamp', 'synthetic')
    report = {'ok': True, 'domains': {}, 'missing': []}
    for domain in domains:
        h_path = H_TABLE / domain / 'per_sample_performance.mat'
        c_path = C_TABLE / domain / 'per_sample_performance.mat'
        if not h_path.is_file() or not c_path.is_file():
            report['missing'].append(str(h_path if not h_path.is_file() else c_path))
            report['ok'] = False
            continue
        h_mat = coarse_load_mat(str(h_path))
        c_mat = coarse_load_mat(str(c_path))
        needed = ('filename', 'heat_eR', 'peak_error_px', 'dark_error_px',
                  'dark_step_px')
        miss = [f for f in needed if f not in h_mat or f not in c_mat]
        if miss:
            report['missing'].extend(['%s.%s' % (domain, f) for f in miss])
            report['domains'][domain] = {'missing_fields': miss}
            continue
        pair = coarse_pair_by_filename(h_mat, c_mat)
        hi, ci = pair['h_idx'], pair['c_idx']
        h_peak = np.asarray(h_mat['peak_error_px'], dtype=np.float64)[hi]
        h_dark = np.asarray(h_mat['dark_error_px'], dtype=np.float64)[hi]
        h_step = np.asarray(h_mat['dark_step_px'], dtype=np.float64)[hi]
        c_peak = np.asarray(c_mat['peak_error_px'], dtype=np.float64)[ci]
        c_dark = np.asarray(c_mat['dark_error_px'], dtype=np.float64)[ci]
        c_step = np.asarray(c_mat['dark_step_px'], dtype=np.float64)[ci]
        er_h = np.asarray(h_mat['heat_eR'], dtype=np.float64).reshape(-1)[hi]
        er_c = np.asarray(c_mat['heat_eR'], dtype=np.float64).reshape(-1)[ci]
        fail_h = er_h > 30.0
        fail_c = er_c > 30.0
        parts = {
            'both_success': (~fail_h) & (~fail_c),
            'H_fail_CoarseAux_success': fail_h & (~fail_c),
            'H_success_CoarseAux_fail': (~fail_h) & fail_c,
            'both_fail': fail_h & fail_c,
        }

        def pack(peak, dark, step):
            all_idx = list(range(11))
            body = list(range(8))
            att = [8, 9, 10]
            full = _group_terms(peak, dark, step, all_idx)
            body_t = _group_terms(peak, dark, step, body)
            att_t = _group_terms(peak, dark, step, att)
            return {
                'align_all': full['align_term'],
                'step_all': full['step_term'],
                'align_body': body_t['align_term'],
                'align_att': att_t['align_term'],
                'step_body': body_t['step_term'],
                'step_att': att_t['step_term'],
                'peak_body': np.sqrt(np.mean(np.square(peak[:, body]), axis=1)),
                'peak_att': np.sqrt(np.mean(np.square(peak[:, att]), axis=1)),
                'dark_body': np.sqrt(np.mean(np.square(dark[:, body]), axis=1)),
                'dark_att': np.sqrt(np.mean(np.square(dark[:, att]), axis=1)),
                'identity_max_abs': float(np.max(np.abs(full['identity_residual']))),
            }

        h_terms = pack(h_peak, h_dark, h_step)
        c_terms = pack(c_peak, c_dark, c_step)
        h_peak_rmse = _rmse(h_peak)
        h_dark_rmse = _rmse(h_dark)
        c_peak_rmse = _rmse(c_peak)
        c_dark_rmse = _rmse(c_dark)
        domain_out = {
            'n_matched': pair['n_matched'],
            'order_equal': pair['order_equal'],
            'identity_max_abs_H': h_terms['identity_max_abs'],
            'identity_max_abs_CoarseAux': c_terms['identity_max_abs'],
            'partitions': {},
        }
        for name, mask in parts.items():
            domain_out['partitions'][name] = _partition_summary(
                mask, h_peak_rmse, h_dark_rmse, c_peak_rmse, c_dark_rmse,
                h_terms, c_terms)
            domain_out['partitions'][name]['share'] = float(mask.mean())
        report['domains'][domain] = domain_out
    return report


# ---------------------------------------------------------------------------
# Model / data
# ---------------------------------------------------------------------------
def load_h_config():
    c = BASE_CFG.clone()
    update_config(c, SimpleNamespace(
        cfg=str(REPO / CFG_PATH),
        opts=['SEED', str(SEED), 'EXP_NAME', EXP_NAME]))
    return c


def load_h_model(cfg, device):
    init = cfg.clone()
    init.defrost()
    init.MODEL.BACKBONE.PRETRAINED = None
    init.MODEL.PRETRAIN_FILE = None
    init.freeze()
    model = build_spnv2(init)
    state = torch.load(str(CKPT), map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'state_dict' in state and not any(
            k.startswith('backbone') or k.startswith('heads') for k in state):
        state = state['state_dict']
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model


def load_val_csv(cfg):
    root = Path(cfg.DATASET.ROOT) / cfg.DATASET.DATANAME
    csv_path = root / cfg.TRAIN.VAL_CSV
    table = pd.read_csv(csv_path, header=None)
    return table, root


def csv_keypoints_px(row, image_size=IMAGE_SIZE):
    kp = np.asarray(row[14:], dtype=np.float64).reshape(11, 2)
    return kp * np.array([image_size[0], image_size[1]], dtype=np.float64)


def prepare_frame_geometry(row, camera, xyz, image_size=IMAGE_SIZE):
    q = np.asarray(row[5:9], dtype=np.float64)
    t = np.asarray(row[9:12], dtype=np.float64)
    csv_px = csv_keypoints_px(row, image_size)
    R = object_to_camera(q)
    K = np.asarray(camera['cameraMatrix'], dtype=np.float64)
    dist = np.asarray(camera['distCoeffs'], dtype=np.float64).reshape(-1)
    p, z, _ = project_with_R(R, t, K, dist, xyz)
    R_alt, Hn, n = competitor_rotation(R, t)
    p_alt, z_alt, _ = project_with_R(R_alt, t, K, dist, xyz)
    ortho = float(np.max(np.abs(R_alt.T @ R_alt - np.eye(3))))
    det = float(np.linalg.det(R_alt))
    invol = float(np.max(np.abs(Hn @ R_alt @ S_REFLECT - R)))
    legal = bool(ortho < 1e-8 and abs(det - 1.0) < 1e-8 and invol < 1e-8
                 and np.isfinite(p).all() and np.isfinite(p_alt).all()
                 and np.all(z > 0) and np.all(z_alt > 0))
    raw_box = production_raw_box(csv_px)
    box0 = square_expand_box(raw_box, VAL_K, MIN_SIDE)
    a0 = np.array([0.5 * (box0[0] + box0[2]), 0.5 * (box0[1] + box0[3])])
    w0 = float(max(box0[2] - box0[0], box0[3] - box0[1]))
    b0, l0, _ = aabb_center_scale(p[:8])
    b1, l1, _ = aabb_center_scale(p_alt[:8])
    a0_p, _, _ = aabb_center_scale(p)
    a1, _, _ = aabb_center_scale(p_alt)
    degenerate_geom = (not legal) or l0 <= EPS_L0 or l1 <= EPS_L0
    if degenerate_geom:
        c0 = np.array([np.nan, np.nan])
        c1 = np.array([np.nan, np.nan])
        d = np.array([np.nan, np.nan])
    else:
        c0 = (a0_p - b0) / l0
        c1 = (a1 - b1) / l1
        d = l0 * (c1 - c0)
    centers, boxes = five_windows(a0, d if np.isfinite(d).all() else np.zeros(2), w0)
    # Original window must be the production box, not reconstructed from p.
    boxes['original'] = box0.copy()
    centers['original'] = a0.copy()
    swap_alt = p_alt[:8].copy()
    swapped = np.zeros_like(swap_alt)
    for i, j in SWAP_BODY.items():
        swapped[i] = p_alt[j]
    mirror_rms = float(np.sqrt(np.mean(np.sum((swapped - p[:8]) ** 2, axis=1))))
    reproj_diff = np.linalg.norm(p - csv_px, axis=1)
    B, _ = similarity_basis(p[:8])
    P, Q, sv, rank = orthonormal_complement(B)
    u = P @ (vec8(p_alt) - vec8(p))
    u_raw = vec8(p_alt) - vec8(p)
    u_norm = float(np.linalg.norm(u))
    d_norm = float(np.linalg.norm(d)) if np.isfinite(d).all() else float('nan')
    degenerate_dir = (not np.isfinite(u_norm)) or u_norm <= EPS_U or l0 <= EPS_L0
    degenerate_disp = (not np.isfinite(d_norm)) or d_norm <= EPS_D
    return {
        'filename': str(row[0]),
        'q': q, 't': t, 'R': R, 'R_alt': R_alt,
        'csv_px': csv_px, 'p': p, 'p_alt': p_alt,
        'z_min': float(np.min(z)), 'z_alt_min': float(np.min(z_alt)),
        'legal': legal, 'ortho': ortho, 'det': det, 'invol': invol,
        'raw_box': raw_box, 'box0': box0, 'a0': a0, 'w0': w0,
        'b0': b0, 'b1': b1, 'l0': l0, 'l1': l1,
        'c0': c0, 'c1': c1, 'd': d, 'd_norm': d_norm,
        'centers': centers, 'boxes': boxes,
        'reproj_diff': reproj_diff,
        'mirror_rms': mirror_rms,
        'rot_diff_deg': rotation_angle_deg(R, R_alt),
        'P': P, 'u': u, 'u_raw': u_raw, 'u_norm': u_norm,
        'rank': rank, 'sv': sv,
        'degenerate_geom': degenerate_geom,
        'degenerate_dir': degenerate_dir,
        'degenerate_disp': degenerate_disp,
    }


# ---------------------------------------------------------------------------
# Analysis of completed forwards
# ---------------------------------------------------------------------------
def crop_scale(w0):
    return 448.0 / float(w0)


def summarize_windows(per_window, mask, tag):
    rows = {}
    for name in WINDOW_NAMES:
        sub = per_window[(per_window['window'] == name) & mask]
        eq = sub['eq'].to_numpy(dtype=np.float64)
        er = sub['er'].to_numpy(dtype=np.float64)
        finite = np.isfinite(eq)
        fail30 = sub['fail30'].to_numpy(dtype=bool)
        reject = sub['reject'].to_numpy(dtype=bool)

        def _nanmean(col):
            arr = sub[col].to_numpy(dtype=np.float64)
            finite_arr = arr[np.isfinite(arr)]
            return float(finite_arr.mean()) if finite_arr.size else None

        rows[name] = {
            'n': int(len(sub)),
            'n_finite_eq': int(finite.sum()),
            'E_q': float(eq[finite].mean()) if finite.any() else None,
            'E_q_median': float(np.median(eq[finite])) if finite.any() else None,
            'raw_angular_mean': float(er[np.isfinite(er)].mean())
            if np.isfinite(er).any() else None,
            'E_t': _nanmean('et_norm'),
            'E_pose': _nanmean('epose'),
            'fail30_count': int(fail30.sum()) if len(sub) else 0,
            'fail30_share': float(fail30.mean()) if len(sub) else None,
            'reject': int(reject.sum()) if len(sub) else 0,
            'peak_rmse_crop': _nanmean('peak_rmse_crop'),
            'dark_rmse_crop': _nanmean('dark_rmse_crop'),
            'j6_count': int(sub['j6'].sum()) if len(sub) else 0,
            'j6_share': float(sub['j6'].mean()) if len(sub) else None,
            'reproj_mean': _nanmean('reproj'),
        }
    return {'set': tag, 'windows': rows}


def paired_from_frames(frame, mask, key, seed=SEED):
    values = frame.loc[mask, key].to_numpy(dtype=np.float64)
    return metric_block(values, seed=seed)


def contribution_block(frame, mask_primary, mask_full):
    out = {}
    for tag, mask in (('primary', mask_primary), ('full', mask_full)):
        sub = frame.loc[mask]
        d_ang = sub['D_angle'].to_numpy(dtype=np.float64)
        finite = np.isfinite(d_ang)
        if finite.any():
            order = np.argsort(-np.abs(d_ang[finite]))
            top = max(1, int(np.ceil(0.05 * finite.sum())))
            share = float(np.sum(np.abs(d_ang[finite][order[:top]]))
                          / max(np.sum(np.abs(d_ang[finite])), 1e-12))
        else:
            share = None
        toward_fail = sub['fail30_toward'].to_numpy(dtype=bool)
        orig_fail = sub['fail30_original'].to_numpy(dtype=bool)
        out[tag] = {
            'n': int(mask.sum()),
            'new_fail30_toward': int((~orig_fail & toward_fail).sum()),
            'rescued_fail30_toward': int((orig_fail & ~toward_fail).sum()),
            'persist_fail30_toward': int((orig_fail & toward_fail).sum()),
            'top5pct_abs_D_angle_share': share,
            'D_angle_without_new_fail30': dist_stats(
                sub.loc[~(~orig_fail & toward_fail), 'D_angle']),
            'D_direction_fail_original': dist_stats(
                sub.loc[orig_fail, 'D_direction']),
            'D_direction_success_original': dist_stats(
                sub.loc[~orig_fail, 'D_direction']),
        }
    return out


def decide(primary_dir, primary_ang, extra):
    dir_ci = primary_dir.get('bootstrap_95ci', {})
    ang_ci = primary_ang.get('bootstrap_95ci', {})
    dir_low = dir_ci.get('low')
    ang_low = ang_ci.get('low')
    dir_pos = dir_low is not None and dir_low > 0.0
    ang_pos = ang_low is not None and ang_low > 0.0
    toward_minus_orig = extra.get('E_q_toward_minus_original_primary')
    toward_away_ok = extra.get('toward_away_direction_ok')
    dominated = extra.get('dominated_by_severe')
    boundary_main = extra.get('boundary_or_fail_main')
    reasons = []
    if (not dir_pos) or (not toward_away_ok):
        case = 'A'
        reasons.append('Primary D_direction 无稳定正向证据，或 Toward 与 Away 无方向性差异')
    elif dir_pos and (not ang_pos):
        case = 'B'
        reasons.append('存在方向性响应，但 Primary D_angle 无稳定正向证据')
    elif boundary_main:
        case = 'C'
        reasons.append('方向性或精度损失主要出现在出框、边界填充或严重失败样本')
    elif (dir_pos and ang_pos and toward_minus_orig is not None
          and toward_minus_orig > 0.0 and toward_away_ok and not dominated):
        case = 'D'
        reasons.append('Primary 上方向性与精度损失的 95% CI 下界均大于 0，且 Toward 相对 Original 误差增加')
    else:
        case = 'B'
        reasons.append('未同时满足情形 D 的全部预注册条件')
    train = case == 'D'
    return {
        'case': case,
        'recommend_training_intervention': train,
        'reasons': reasons,
        'dir_ci_low': dir_low,
        'ang_ci_low': ang_low,
        'toward_minus_original': toward_minus_orig,
        'toward_away_direction_ok': toward_away_ok,
        'dominated_by_severe': dominated,
        'boundary_or_fail_main': boundary_main,
    }


# ---------------------------------------------------------------------------
# Main diagnostic loop
# ---------------------------------------------------------------------------
def run_diagnostic(args):
    out_dir = Path(args.out_dir)
    protected = {
        'per_frame.csv', 'per_window.csv', 'summary.json', 'report.md',
        'paired_statistics.csv', 'coverage_statistics.csv', 'manifest.json',
    }
    if out_dir.exists() and not args.allow_existing:
        existing = {p.name for p in out_dir.iterdir()}
        if existing & protected:
            raise FileExistsError(
                'Refusing to overwrite existing diagnostic directory: %s'
                % out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_h_config()
    camera = load_camera_intrinsics(cfg.DATASET.CAMERA)
    xyz = D.load_xyz(cfg)
    xyz_pnp = load_tango_3d_keypoints(cfg.DATASET.KEYPOINTS)

    self_check = run_self_check(xyz, camera=camera)
    write_json(out_dir / 'self_check.json', self_check)
    if not self_check['ok']:
        raise RuntimeError('Self-check failed; refusing to run the diagnostic')

    coarse = analyze_coarse_aux()
    write_json(out_dir / 'coarse_aux_saved.json', coarse)

    table, data_root = load_val_csv(cfg)
    n_all = len(table)
    if n_all != N_VAL and args.frames is None:
        raise RuntimeError('Expected %d validation frames, got %d' % (N_VAL, n_all))
    n_run = n_all if args.frames is None else min(int(args.frames), n_all)

    # Geometry pass first: abort on systematic reprojection bias.
    geoms = []
    reproj_all = []
    t0 = time.time()
    for i in range(n_run):
        geom = prepare_frame_geometry(table.iloc[i], camera, xyz)
        geoms.append(geom)
        reproj_all.append(geom['reproj_diff'])
    reproj_all = np.concatenate(reproj_all)
    reproj_stats = dist_stats(reproj_all)
    write_json(out_dir / 'reprojection_check.json', {
        'n_frames': n_run,
        'per_point': reproj_stats,
        'elapsed_s': time.time() - t0,
    })
    if (reproj_stats['median'] is not None and reproj_stats['median'] > 1.0) or (
            reproj_stats['max'] is not None and reproj_stats['max'] > 5.0):
        raise RuntimeError(
            'Systematic reprojection bias vs CSV keypoints: %s' % reproj_stats)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = load_h_model(cfg, device)

    hist_mat = None
    hist_path = H_TABLE / 'synthetic' / 'per_sample_performance.mat'
    if hist_path.is_file() and coarse_load_mat is not None:
        hist_mat = coarse_load_mat(str(hist_path))
        hist_fn = {str(n): i for i, n in enumerate(coarse_filenames(hist_mat))}
    else:
        hist_fn = {}

    frame_rows = []
    window_rows = []
    image_dir = data_root / 'synthetic' / 'images'
    batch_frames = int(args.batch_frames)
    orig_eq = []
    orig_fail = []
    orig_reject = 0
    match_eq = []

    idx = 0
    t_fwd = time.time()
    while idx < n_run:
        sl = list(range(idx, min(n_run, idx + batch_frames)))
        crops = []
        metas = []
        for i in sl:
            geom = geoms[i]
            img_path = image_dir / geom['filename']
            image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(str(img_path))
            if image.shape[1] != IMAGE_SIZE[0] or image.shape[0] != IMAGE_SIZE[1]:
                raise ValueError('Unexpected image size %s' % (image.shape,))
            for name in WINDOW_NAMES:
                crop, affine = crop_resize(
                    image, geom['boxes'][name], INPUT_SIZE,
                    interpolation=cv2.INTER_LINEAR, border_mode='reflect101')
                crops.append(crop)
                metas.append((i, name, affine, geom))
        tensor = normalize_crops(crops, device)
        with torch.no_grad():
            outputs = model(tensor, is_train=False, gpu=device)
        heatmaps = outputs[0].detach().float().cpu()

        solved = []
        for b, (i, name, affine, geom) in enumerate(metas):
            row = decode_and_solve(
                heatmaps[b], affine, camera, xyz_pnp,
                geom['q'], geom['t'], geom['csv_px'])
            solved.append(row)
            w0 = geom['w0']
            scale = crop_scale(w0)
            peak_rmse_orig = float(np.sqrt(np.mean(np.square(row['peak_err_orig']))))
            dark_rmse_orig = float(np.sqrt(np.mean(np.square(row['dark_err_orig']))))
            dark_err_crop = row['dark_err_orig'] * scale
            j6 = bool(int(np.sum(dark_err_crop > 10.0)) >= 6)
            inside, crop_gt, inside_pts = keypoints_inside_crop(
                geom['csv_px'], affine)
            reflect = crop_depends_on_reflect(
                geom['boxes'][name], IMAGE_SIZE[0], IMAGE_SIZE[1])
            window_rows.append({
                'filename': geom['filename'],
                'frame_idx': i,
                'window': name,
                'cx': float(geom['centers'][name][0]),
                'cy': float(geom['centers'][name][1]),
                'w0': w0,
                'sx': float(affine[0]),
                'sy': float(affine[1]),
                'ox': float(affine[2]),
                'oy': float(affine[3]),
                'eq': row['eq'],
                'er': row['er'],
                'et_norm': row['et_norm'],
                'epose': row['epose'],
                'fail30': int(row['fail30']),
                'reject': int(row['reject']),
                'peak_rmse_orig': peak_rmse_orig,
                'dark_rmse_orig': dark_rmse_orig,
                'peak_rmse_crop': peak_rmse_orig * scale,
                'dark_rmse_crop': dark_rmse_orig * scale,
                'j6': int(j6),
                'reproj': row['reproj'],
                'gt_inside_crop': int(inside),
                'n_gt_out_of_crop': int((~inside_pts).sum()),
                'uses_reflect_pad': int(reflect),
                'interior_window': int(inside and (not reflect)),
            })
            if name == 'original':
                orig_eq.append(row['eq'] if np.isfinite(row['eq']) else np.nan)
                orig_fail.append(bool(row['fail30']))
                orig_reject += int(row['reject'])
                if geom['filename'] in hist_fn:
                    href = float(hist_mat['heat_eR'][hist_fn[geom['filename']]])
                    if np.isfinite(row['eq']):
                        match_eq.append(abs(row['eq'] - href))

        # Per-frame mechanism metrics need all five windows.
        by_frame = {}
        for (i, name, affine, geom), row in zip(metas, solved):
            by_frame.setdefault(i, {})[name] = (row, affine, geom)
        for i, pack in by_frame.items():
            geom = pack['original'][2]
            dark = {n: pack[n][0]['dark_orig'] for n in WINDOW_NAMES}
            peak = {n: pack[n][0]['peak_orig'] for n in WINDOW_NAMES}
            P, u, l0 = geom['P'], geom['u'], geom['l0']
            s = {}
            s_raw = {}
            s_peak = {}
            reasons = {}
            for n in WINDOW_NAMES:
                if n == 'original':
                    s[n] = 0.0
                    s_raw[n] = 0.0
                    s_peak[n] = 0.0
                    reasons[n] = None
                    continue
                delta = vec8(dark[n]) - vec8(dark['original'])
                s[n], reasons[n] = direction_response(delta, P, u, l0, True)
                s_raw[n], _ = direction_response(delta, P, u, l0, False)
                delta_p = vec8(peak[n]) - vec8(peak['original'])
                s_peak[n], _ = direction_response(delta_p, P, u, l0, True)
            d_dir = (s['toward'] - 0.5 * (s['orthogonal_pos'] + s['orthogonal_neg'])
                     if np.isfinite([s['toward'], s['orthogonal_pos'],
                                     s['orthogonal_neg']]).all()
                     else float('nan'))
            d_rev = (0.5 * (s['toward'] - s['away'])
                     if np.isfinite([s['toward'], s['away']]).all()
                     else float('nan'))
            d_dir_raw = (s_raw['toward'] - 0.5 * (
                s_raw['orthogonal_pos'] + s_raw['orthogonal_neg'])
                         if np.isfinite([s_raw['toward'], s_raw['orthogonal_pos'],
                                         s_raw['orthogonal_neg']]).all()
                         else float('nan'))
            d_dir_peak = (s_peak['toward'] - 0.5 * (
                s_peak['orthogonal_pos'] + s_peak['orthogonal_neg'])
                          if np.isfinite([s_peak['toward'], s_peak['orthogonal_pos'],
                                          s_peak['orthogonal_neg']]).all()
                          else float('nan'))
            eqs = {n: pack[n][0]['eq'] for n in WINDOW_NAMES}
            d_ang = (eqs['toward'] - 0.5 * (eqs['orthogonal_pos'] + eqs['orthogonal_neg'])
                     if np.isfinite([eqs['toward'], eqs['orthogonal_pos'],
                                     eqs['orthogonal_neg']]).all()
                     else float('nan'))
            interior_flags = []
            out_flags = []
            pad_flags = []
            for n in WINDOW_NAMES:
                aff = pack[n][1]
                inside, _, _ = keypoints_inside_crop(geom['csv_px'], aff)
                reflect = crop_depends_on_reflect(
                    geom['boxes'][n], IMAGE_SIZE[0], IMAGE_SIZE[1])
                interior_flags.append(inside and (not reflect))
                out_flags.append(not inside)
                pad_flags.append(reflect)
            interior = all(interior_flags)
            orig_success = (not pack['original'][0]['fail30']
                            and np.isfinite(pack['original'][0]['er']))
            orig_fail_flag = bool(pack['original'][0]['fail30'])
            all_success = all(
                (not pack[n][0]['fail30']) and np.isfinite(pack[n][0]['er'])
                for n in WINDOW_NAMES)
            nondeg = (not geom['degenerate_geom'] and not geom['degenerate_dir']
                      and not geom['degenerate_disp'])
            primary = bool(interior and orig_success and nondeg)
            rec = {
                'filename': geom['filename'],
                'frame_idx': i,
                'w0': geom['w0'],
                'l0': geom['l0'],
                'd_x': float(geom['d'][0]) if np.isfinite(geom['d'][0]) else np.nan,
                'd_y': float(geom['d'][1]) if np.isfinite(geom['d'][1]) else np.nan,
                'd_norm': geom['d_norm'],
                'd_norm_crop': (geom['d_norm'] * crop_scale(geom['w0'])
                                if np.isfinite(geom['d_norm']) else np.nan),
                'u_norm': geom['u_norm'],
                'u_over_l0': (geom['u_norm'] / geom['l0']
                              if geom['l0'] > EPS_L0 else np.nan),
                'rot_diff_deg': geom['rot_diff_deg'],
                'mirror_rms': geom['mirror_rms'],
                'reproj_mean': float(np.mean(geom['reproj_diff'])),
                'reproj_max': float(np.max(geom['reproj_diff'])),
                'legal': int(geom['legal']),
                'rank_B': geom['rank'],
                'degenerate_geom': int(geom['degenerate_geom']),
                'degenerate_dir': int(geom['degenerate_dir']),
                'degenerate_disp': int(geom['degenerate_disp']),
                'interior': int(interior),
                'any_gt_out': int(any(out_flags)),
                'any_reflect_pad': int(any(pad_flags)),
                'original_success': int(orig_success),
                'original_failure': int(orig_fail_flag),
                'all_success': int(all_success),
                'primary': int(primary),
                'D_direction': d_dir,
                'D_reverse': d_rev,
                'D_direction_raw': d_dir_raw,
                'D_direction_peak': d_dir_peak,
                'D_angle': d_ang,
            }
            for n in WINDOW_NAMES:
                rec['s_%s' % n] = s[n]
                rec['s_raw_%s' % n] = s_raw[n]
                rec['s_peak_%s' % n] = s_peak[n]
                rec['eq_%s' % n] = eqs[n]
                rec['er_%s' % n] = pack[n][0]['er']
                rec['et_%s' % n] = pack[n][0]['et_norm']
                rec['epose_%s' % n] = pack[n][0]['epose']
                rec['fail30_%s' % n] = int(pack[n][0]['fail30'])
                rec['reject_%s' % n] = int(pack[n][0]['reject'])
                rec['dark_rmse_crop_%s' % n] = float(np.sqrt(np.mean(
                    np.square(pack[n][0]['dark_err_orig'])))) * crop_scale(geom['w0'])
                rec['peak_rmse_crop_%s' % n] = float(np.sqrt(np.mean(
                    np.square(pack[n][0]['peak_err_orig'])))) * crop_scale(geom['w0'])
            rec['eq_toward_minus_original'] = (
                eqs['toward'] - eqs['original']
                if np.isfinite([eqs['toward'], eqs['original']]).all()
                else np.nan)
            rec['eq_away_minus_original'] = (
                eqs['away'] - eqs['original']
                if np.isfinite([eqs['away'], eqs['original']]).all()
                else np.nan)
            rec['eq_toward_minus_away'] = (
                eqs['toward'] - eqs['away']
                if np.isfinite([eqs['toward'], eqs['away']]).all()
                else np.nan)
            rec['dark_toward_minus_original'] = (
                rec['dark_rmse_crop_toward'] - rec['dark_rmse_crop_original'])
            rec['et_toward_minus_original'] = (
                rec['et_toward'] - rec['et_original']
                if np.isfinite([rec['et_toward'], rec['et_original']]).all()
                else np.nan)
            rec['epose_toward_minus_original'] = (
                rec['epose_toward'] - rec['epose_original']
                if np.isfinite([rec['epose_toward'], rec['epose_original']]).all()
                else np.nan)
            frame_rows.append(rec)
        idx += len(sl)
        if idx % max(batch_frames * 10, 1) == 0 or idx == n_run:
            print('processed %d / %d  elapsed %.1fs' % (
                idx, n_run, time.time() - t_fwd), flush=True)

    frame = pd.DataFrame(frame_rows)
    windows = pd.DataFrame(window_rows)
    frame.to_csv(out_dir / 'per_frame.csv', index=False)
    windows.to_csv(out_dir / 'per_window.csv', index=False)

    orig_eq = np.asarray(orig_eq, dtype=np.float64)
    orig_finite = orig_eq[np.isfinite(orig_eq)]
    orig_mean = float(orig_finite.mean()) if orig_finite.size else None
    orig_fail30 = int(np.sum(orig_fail))
    match_eq = np.asarray(match_eq, dtype=np.float64)
    consistency = {
        'n': n_run,
        'E_q': orig_mean,
        'fail30': orig_fail30,
        'reject': orig_reject,
        'hist_E_q': HIST_EQ,
        'hist_fail30': HIST_FAIL30,
        'hist_reject': HIST_REJECT,
        'abs_E_q_diff': None if orig_mean is None else abs(orig_mean - HIST_EQ),
        'paired_abs_eq_max': float(match_eq.max()) if match_eq.size else None,
        'paired_abs_eq_mean': float(match_eq.mean()) if match_eq.size else None,
        'n_paired_hist': int(match_eq.size),
    }
    write_json(out_dir / 'original_consistency.json', consistency)

    full_mask = np.ones(len(frame), dtype=bool)
    interior_mask = frame['interior'].to_numpy(dtype=bool)
    success_mask = frame['original_success'].to_numpy(dtype=bool)
    fail_mask = frame['original_failure'].to_numpy(dtype=bool)
    primary_mask = frame['primary'].to_numpy(dtype=bool)
    all_success_mask = frame['all_success'].to_numpy(dtype=bool)
    boundary_mask = (~interior_mask)
    nondeg_mask = ((frame['degenerate_geom'] == 0)
                   & (frame['degenerate_dir'] == 0)
                   & (frame['degenerate_disp'] == 0)).to_numpy(dtype=bool)

    coverage = []
    for name, mask in (
            ('full', full_mask),
            ('interior', interior_mask),
            ('original_success', success_mask),
            ('original_failure', fail_mask),
            ('primary', primary_mask),
            ('all_five_success', all_success_mask),
            ('boundary_or_out', boundary_mask),
            ('nondegenerate', nondeg_mask),
    ):
        coverage.append({
            'set': name,
            'n': int(mask.sum()),
            'share': float(mask.mean()) if len(frame) else None,
        })
    pd.DataFrame(coverage).to_csv(out_dir / 'coverage_statistics.csv', index=False)

    paired_rows = []
    sets = {
        'full': full_mask,
        'interior': interior_mask,
        'original_success': success_mask,
        'original_failure': fail_mask,
        'primary': primary_mask,
        'all_five_success': all_success_mask,
        'boundary_or_out': boundary_mask,
    }
    keys = [
        'D_direction', 'D_reverse', 'D_direction_raw', 'D_direction_peak',
        'D_angle', 'eq_toward_minus_original', 'eq_away_minus_original',
        'eq_toward_minus_away', 'dark_toward_minus_original',
        'et_toward_minus_original', 'epose_toward_minus_original',
        's_toward', 's_away', 's_orthogonal_pos', 's_orthogonal_neg',
        's_raw_toward', 's_peak_toward',
    ]
    paired_summary = {}
    for set_name, mask in sets.items():
        paired_summary[set_name] = {}
        for key in keys:
            block = paired_from_frames(frame, mask, key)
            paired_summary[set_name][key] = block
            ci = block['bootstrap_95ci']
            paired_rows.append({
                'set': set_name,
                'metric': key,
                'n': block['n_finite'],
                'mean': block['mean'],
                'median': block['median'],
                'p25': block['p25'],
                'p75': block['p75'],
                'positive_share': block['positive_share'],
                'ci_low': ci.get('low'),
                'ci_high': ci.get('high'),
            })
    pd.DataFrame(paired_rows).to_csv(out_dir / 'paired_statistics.csv', index=False)

    window_tables = {
        name: summarize_windows(
            windows,
            windows['filename'].isin(frame.loc[mask, 'filename']),
            name)
        for name, mask in sets.items()
    }

    # Displacement quartile bins on Full, explanatory only.
    d_crop = frame['d_norm_crop'].to_numpy(dtype=np.float64)
    finite_d = d_crop[np.isfinite(d_crop)]
    edges = (np.quantile(finite_d, [0.25, 0.5, 0.75]).tolist()
             if finite_d.size else [None, None, None])
    bins = []
    if finite_d.size:
        labels = np.digitize(d_crop, edges, right=True)
        for b in range(4):
            mask = (labels == b) & np.isfinite(d_crop)
            bins.append({
                'bin': b,
                'n': int(mask.sum()),
                'D_direction': dist_stats(frame.loc[mask, 'D_direction']),
                'D_angle': dist_stats(frame.loc[mask, 'D_angle']),
            })

    contrib = contribution_block(frame, primary_mask, full_mask)
    primary_dir = paired_summary['primary']['D_direction']
    primary_ang = paired_summary['primary']['D_angle']
    toward_away = paired_summary['primary']['D_reverse']
    extra = {
        'E_q_toward_minus_original_primary': paired_summary['primary'][
            'eq_toward_minus_original']['mean'],
        'toward_away_direction_ok': bool(
            toward_away['mean'] is not None and toward_away['mean'] > 0.0
            and paired_summary['primary']['s_toward']['mean'] is not None
            and paired_summary['primary']['s_away']['mean'] is not None
            and paired_summary['primary']['s_toward']['mean']
            > paired_summary['primary']['s_away']['mean']),
        'dominated_by_severe': bool(
            contrib['primary']['top5pct_abs_D_angle_share'] is not None
            and contrib['primary']['top5pct_abs_D_angle_share'] > 0.5),
        'boundary_or_fail_main': bool(
            (paired_summary['boundary_or_out']['D_direction']['mean'] or 0) > 0
            and (primary_dir['mean'] is None or primary_dir['mean'] <= 0)
        ),
    }
    decision = decide(primary_dir, primary_ang, extra)

    # Original consistency gate for the full split.
    consistent = True
    if n_run == N_VAL:
        if orig_mean is None or abs(orig_mean - HIST_EQ) > 1e-4:
            consistent = False
        if orig_fail30 != HIST_FAIL30 or orig_reject != HIST_REJECT:
            consistent = False
        if match_eq.size and float(match_eq.max()) > 1e-3:
            consistent = False

    summary = {
        'experiment': 'MiDGeom-H Counterfactual Crop',
        'cfg': CFG_PATH,
        'exp_name': EXP_NAME,
        'checkpoint': str(CKPT),
        'n': n_run,
        'device': str(device),
        'self_check_ok': self_check['ok'],
        'reprojection': reproj_stats,
        'original_consistency': consistency,
        'original_matches_history': consistent,
        'coverage': coverage,
        'geometry': {
            'd_norm_crop': dist_stats(frame['d_norm_crop']),
            'rot_diff_deg': dist_stats(frame['rot_diff_deg']),
            'mirror_rms': dist_stats(frame['mirror_rms']),
            'u_over_l0': dist_stats(frame['u_over_l0']),
            'n_illegal': int((frame['legal'] == 0).sum()),
            'n_degenerate_geom': int(frame['degenerate_geom'].sum()),
            'n_degenerate_dir': int(frame['degenerate_dir'].sum()),
            'n_degenerate_disp': int(frame['degenerate_disp'].sum()),
            'n_any_gt_out': int(frame['any_gt_out'].sum()),
            'n_any_reflect_pad': int(frame['any_reflect_pad'].sum()),
        },
        'windows': window_tables,
        'paired': paired_summary,
        'displacement_bins_explanatory': {'edges_crop_px': edges, 'bins': bins},
        'contribution': contrib,
        'decision': decision,
        'coarse_aux': coarse,
        'elapsed_forward_s': time.time() - t_fwd,
    }
    write_json(out_dir / 'summary.json', summary)

    # Manifest / config snapshot
    shutil.copyfile(str(REPO / CFG_PATH), str(out_dir / 'config_snapshot.yaml'))
    manifest = {
        'experiment': 'MiDGeom-H Counterfactual Crop',
        'date': time.strftime('%Y-%m-%d'),
        'cfg': CFG_PATH,
        'exp_name': EXP_NAME,
        'checkpoint': str(CKPT),
        'checkpoint_sha256': sha256_file(CKPT),
        'script': 'src/tools/diagnostics/diag_midgeom_counterfactual_crop.py',
        'script_sha256': sha256_file(Path(__file__)),
        'dataset': 'synthetic validation',
        'n': n_run,
        'windows': list(WINDOW_NAMES),
        'seed': SEED,
        'bootstrap_repeats': BOOTSTRAP_REPEATS,
        'device': str(device),
        'command': args.command,
        'git_head': args.git_head,
        'notes': [
            'Diagnostic only; not a main-table result.',
            'R_alt is not ground truth.',
            'Five windows are independent forwards; predictions are not fused.',
        ],
    }
    write_json(out_dir / 'manifest.json', manifest)
    write_report(out_dir, summary)
    return summary


def write_report(out_dir, summary):
    d = summary['decision']
    cons = summary['original_consistency']
    prim = summary['paired']['primary']
    lines = []
    rec = ('建议进入下一轮训练侧裁剪干预实验'
           if d['recommend_training_intervention']
           else '当前证据不足以支持立即投入新的正式训练')
    lines.append('# MiDGeom-H Counterfactual Crop')
    lines.append('')
    lines.append('结论：情形 %s。%s。' % (d['case'], rec))
    lines.append('')
    lines.append('本诊断不进入正式性能主表，不替换 H 基线。')
    lines.append('')
    lines.append('## Original 复现')
    lines.append('')
    lines.append('- n = %s' % cons['n'])
    lines.append('- E_q* = %s （历史 %s）' % (cons['E_q'], cons['hist_E_q']))
    lines.append('- fail30 = %s （历史 %s）' % (cons['fail30'], cons['hist_fail30']))
    lines.append('- reject = %s （历史 %s）' % (cons['reject'], cons['hist_reject']))
    lines.append('- 与历史逐帧 |ΔE_q| max = %s' % cons['paired_abs_eq_max'])
    lines.append('- 一致性：%s' % summary['original_matches_history'])
    lines.append('')
    lines.append('## 五窗口 Full 性能')
    lines.append('')
    lines.append('| window | E_q* | E_t* | E_pose* | fail30 | reject | DARK RMSE | peak RMSE | J6 |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for name in WINDOW_NAMES:
        w = summary['windows']['full']['windows'][name]
        lines.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            name, w['E_q'], w['E_t'], w['E_pose'], w['fail30_count'],
            w['reject'], w['dark_rmse_crop'], w['peak_rmse_crop'], w['j6_count']))
    lines.append('')
    lines.append('## Primary 主判据')
    lines.append('')
    for key in ('D_direction', 'D_angle', 'D_reverse', 'D_direction_peak',
                'eq_toward_minus_original', 'eq_away_minus_original',
                'eq_toward_minus_away'):
        b = prim[key]
        ci = b['bootstrap_95ci']
        lines.append(
            '- %s: mean=%s median=%s P25/P75=%s/%s pos=%s CI=[%s, %s] n=%s'
            % (key, b['mean'], b['median'], b['p25'], b['p75'],
               b['positive_share'], ci.get('low'), ci.get('high'),
               b['n_finite']))
    lines.append('')
    lines.append('## 覆盖')
    lines.append('')
    for row in summary['coverage']:
        lines.append('- %s: n=%s share=%s' % (row['set'], row['n'], row['share']))
    lines.append('')
    lines.append('## 决策依据')
    lines.append('')
    for reason in d['reasons']:
        lines.append('- %s' % reason)
    lines.append('')
    lines.append('证据路径：`%s`' % out_dir)
    Path(out_dir, 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(
        description='MiDGeom-H counterfactual crop diagnostic')
    parser.add_argument('--stage', default='all',
                        choices=('selfcheck', 'coarseaux', 'run', 'all'))
    parser.add_argument('--out-dir', default=str(DEFAULT_OUT))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-frames', type=int, default=8)
    parser.add_argument('--frames', type=int, default=None)
    parser.add_argument('--allow-existing', action='store_true')
    parser.add_argument('--command', default='')
    parser.add_argument('--git-head', default='')
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    if args.stage in ('selfcheck', 'all'):
        cfg = load_h_config()
        xyz = D.load_xyz(cfg)
        camera = load_camera_intrinsics(cfg.DATASET.CAMERA)
        result = run_self_check(xyz, camera=camera)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / 'self_check.json', result)
        print(json.dumps({'self_check_ok': result['ok'],
                          'n_failed': result['n_failed']}, indent=2))
        if not result['ok']:
            failed = [c for c in result['checks'] if not c['ok']]
            print(json.dumps(jsonable(failed), indent=2))
            raise SystemExit(1)
        if args.stage == 'selfcheck':
            return
    if args.stage in ('coarseaux', 'all'):
        coarse = analyze_coarse_aux()
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / 'coarse_aux_saved.json', coarse)
        print(json.dumps({'coarse_ok': coarse.get('ok'),
                          'missing': coarse.get('missing')}, indent=2))
        if args.stage == 'coarseaux':
            return
    if args.stage in ('run', 'all'):
        summary = run_diagnostic(args)
        print(json.dumps({
            'decision': summary['decision']['case'],
            'original_E_q': summary['original_consistency']['E_q'],
            'original_fail30': summary['original_consistency']['fail30'],
            'primary_n': next(r['n'] for r in summary['coverage']
                              if r['set'] == 'primary'),
        }, indent=2))


if __name__ == '__main__':
    main()
