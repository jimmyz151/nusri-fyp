"""Dense P decoder and single transparent PnP solver (solver extension).

Output channel layout for F=64 fragments (total 257 channels):

    [0]                 foreground logit (BCEWithLogits)
    [1 : 1+F]           per-fragment conditional logits (softmax over F)
    [1+F : 1+4F]        per-fragment local offsets (F x 3), indexed as
                        1 + F + 3*f + d   (d = x, y, z)

A candidate pixel uses ``p_fg >= FG_THRESHOLD``; its top-1 fragment is
``argmax`` of the conditional logits (smallest fragment index on ties), with
conditional probability ``softmax``.  The decoded 3D point is
``X = a_f + r_f * offset_f``.  Candidates are ordered by
``p_fg * p(f|fg)`` descending and then by row-major pixel index ascending
(stable deterministic tie break); at most ``MAX_CANDIDATES`` distinct pixels
are kept.  A top-2 candidate interface is returned for future archived
variants, but this solver uses only top-1 and never averages multi-modal
coordinates or counts a second candidate of the same pixel as an independent
point.

The 2D pixel is mapped back to the original image with the shared dense grid
and RoI affine, then PnP uses the original camera K and distCoeffs (no second
undistortion).  For a square/isotropic RoI the RANSAC threshold is
``REPROJ_PX / sx`` original pixels.  If ``sx != sy`` the equivalent updated
camera matrix is built in crop pixels and the threshold is ``REPROJ_PX`` crop
pixels.  RANSAC uses EPnP, 256 iterations, confidence 0.99, at least 6 unique
correspondences and 6 inliers; LM refinement runs once on the same inliers for
at most 10 iterations and is accepted only if the solution stays legal and the
inlier reprojection error does not increase.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import hashlib
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from utils.dense_geometry import (
    DENSE_GRID_SIZE,
    DENSE_INPUT_SIZE,
    crop_to_original_points,
    grid_to_crop_coords,
    valid_grid_geometry,
)

FAIL_OK = 0
FAIL_INSUFFICIENT_CORRESPONDENCES = 1
FAIL_DEGENERATE_COLLINEAR = 2
FAIL_NONFINITE = 3
FAIL_RANSAC = 4
FAIL_INSUFFICIENT_INLIERS = 5
FAIL_NONPOSITIVE_DEPTH = 6
FAIL_POSE_INVALID = 7
FAIL_EXCEPTION = 8

FAILURE_NAMES = {
    FAIL_OK: 'ok',
    FAIL_INSUFFICIENT_CORRESPONDENCES: 'insufficient_correspondences',
    FAIL_DEGENERATE_COLLINEAR: 'degenerate_collinear',
    FAIL_NONFINITE: 'nonfinite',
    FAIL_RANSAC: 'ransac_failed',
    FAIL_INSUFFICIENT_INLIERS: 'insufficient_inliers',
    FAIL_NONPOSITIVE_DEPTH: 'nonpositive_depth',
    FAIL_POSE_INVALID: 'pose_invalid',
    FAIL_EXCEPTION: 'exception',
}


def default_solver_params():
    return {
        'fg_threshold': 0.5,
        'max_candidates': 1024,
        'topk': 2,
        'ransac_iters': 256,
        'ransac_confidence': 0.99,
        'reproj_px': 4.0,
        'min_correspondences': 6,
        'min_inliers': 6,
        'lm_max_iters': 10,
    }


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _to_numpy_logits(logits):
    if hasattr(logits, 'detach'):
        arr = logits.detach().float().cpu().numpy()
    else:
        arr = np.asarray(logits)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f'dense logits must be [C,H,W] or [1,C,H,W], got {arr.shape}')
    return arr


def decode_dense_logits(logits, anchors, radii, affine, camera=None,
                        image_size=None, valid_mask=None,
                        fg_threshold=0.5, max_candidates=1024, topk=2,
                        grid_size=DENSE_GRID_SIZE,
                        input_size=DENSE_INPUT_SIZE):
    """Decode dense logits into ordered top-1 correspondences + top-k interface."""
    start = time.perf_counter()
    arr = _to_numpy_logits(logits)
    anchors = np.asarray(anchors, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64).reshape(-1)
    F = anchors.shape[0]
    if radii.shape[0] != F:
        raise ValueError('anchors/radii fragment count mismatch')
    expected_channels = 1 + 4 * F
    if arr.shape[0] != expected_channels:
        raise ValueError(
            f'dense logits must have {expected_channels} channels, got {arr.shape[0]}')
    if arr.shape[1] != int(grid_size) or arr.shape[2] != int(grid_size):
        raise ValueError(
            f'dense logits grid must be {grid_size}x{grid_size}, got {arr.shape[1:]}')
    if not np.isfinite(arr).all():
        # Keep failure transparent: non-finite logits invalidate all candidates.
        arr = arr.copy()
        finite_pixel = np.isfinite(arr).all(axis=0)
        arr[:, ~finite_pixel] = 0.0
        arr[0, ~finite_pixel] = -np.inf
    if valid_mask is None:
        if camera is None or image_size is None or affine is None:
            raise ValueError('valid_mask or (camera, image_size, affine) is required')
        valid_mask = valid_grid_geometry(
            affine, camera, image_size, grid_size=grid_size,
            input_size=input_size)['valid']
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if valid_mask.shape != (grid_size, grid_size):
        raise ValueError(f'valid_mask must be [{grid_size},{grid_size}]')

    fg_logits = arr[0]
    p_fg = _sigmoid(fg_logits)
    frag_logits = arr[1:1 + F]
    max_logit = np.max(frag_logits, axis=0, keepdims=True)
    exp_logits = np.exp(frag_logits - max_logit)
    frag_probs = exp_logits / np.sum(exp_logits, axis=0, keepdims=True)

    top_frag = []
    top_prob = []
    remaining = frag_logits.copy()
    for _ in range(max(1, int(topk))):
        idx = np.argmax(remaining, axis=0)  # first index on exact ties
        prob = np.take_along_axis(frag_probs, idx[None, ...], axis=0)[0]
        top_frag.append(idx.astype(np.int64))
        top_prob.append(prob)
        np.put_along_axis(remaining, idx[None, ...], -np.inf, axis=0)
    top_frag = np.stack(top_frag, axis=0)  # [K,H,W]
    top_prob = np.stack(top_prob, axis=0)

    offsets = arr[1 + F:].reshape(F, 3, grid_size, grid_size)
    top_xyz = []
    for k in range(top_frag.shape[0]):
        f_idx = top_frag[k]
        xyz_k = np.empty((grid_size, grid_size, 3), dtype=np.float64)
        for d in range(3):
            off_d = np.take_along_axis(
                offsets[:, d, :, :], f_idx[None, ...], axis=0)[0]
            xyz_k[..., d] = anchors[f_idx, d] + radii[f_idx] * off_d
        top_xyz.append(xyz_k)
    top_xyz = np.stack(top_xyz, axis=0)

    scores = p_fg * top_prob[0]
    xyz0 = top_xyz[0]
    sel = (valid_mask & np.isfinite(p_fg) & (p_fg >= float(fg_threshold)) &
           np.isfinite(top_prob[0]) & np.isfinite(scores) &
           np.isfinite(xyz0).all(axis=-1) & np.isfinite(top_frag[0]))
    flat_sel = sel.reshape(-1)
    num_valid_pixels = int(valid_mask.sum())
    num_tail = int(flat_sel.sum())
    flat_scores = scores.reshape(-1)
    pixel_linear = np.flatnonzero(flat_sel)
    if pixel_linear.size:
        order = np.lexsort((pixel_linear, -flat_scores[pixel_linear]))
        pixel_linear = pixel_linear[order]
        if max_candidates is not None:
            pixel_linear = pixel_linear[:int(max_candidates)]
    ys = (pixel_linear // grid_size).astype(np.int64)
    xs = (pixel_linear % grid_size).astype(np.int64)

    def gather(field):
        if field.ndim == 2:
            return field[ys, xs]
        return field[:, ys, xs]

    p_fg_sel = p_fg[ys, xs]
    frag_top = top_frag[:, ys, xs]  # [K,M]
    prob_top = top_prob[:, ys, xs]  # [K,M]
    xyz_top = top_xyz[:, ys, xs]     # [K,M,3]
    score_top = scores[ys, xs]       # [M]
    grid_yx = np.stack((xs, ys), axis=-1).astype(np.float64)
    crop_px = grid_to_crop_coords(grid_yx, grid_size=grid_size,
                                  input_size=input_size)
    if affine is not None:
        orig_px = crop_to_original_points(crop_px, affine)
    else:
        orig_px = crop_px.copy()

    # Clean non-finite and exact duplicate correspondences after ranking.
    keep = []
    seen = set()
    for i in range(pixel_linear.size):
        row_ok = (np.isfinite(p_fg_sel[i]) and np.isfinite(score_top[i]) and
                  np.isfinite(frag_top[0, i]) and
                  np.isfinite(prob_top[:, i]).all() and
                  np.isfinite(xyz_top[:, i, :]).all() and
                  np.isfinite(crop_px[i]).all() and np.isfinite(orig_px[i]).all())
        if not row_ok:
            continue
        key = (int(pixel_linear[i]),
               float(orig_px[i, 0]), float(orig_px[i, 1]),
               float(xyz_top[0, i, 0]), float(xyz_top[0, i, 1]),
               float(xyz_top[0, i, 2]))
        if key in seen:
            continue
        seen.add(key)
        keep.append(i)
    keep = np.asarray(keep, dtype=np.int64)
    pixel_linear = pixel_linear[keep]
    ys = ys[keep]
    xs = xs[keep]
    p_fg_sel = p_fg_sel[keep]
    frag_top = frag_top[:, keep]
    prob_top = prob_top[:, keep]
    xyz_top = xyz_top[:, keep]
    score_top = score_top[keep]
    crop_px = crop_px[keep]
    orig_px = orig_px[keep]

    decode_ms = (time.perf_counter() - start) * 1000.0
    return {
        'uv_crop': crop_px,
        'uv_orig': orig_px,
        'xyz': xyz_top[0],
        'p_fg': p_fg_sel,
        'fragment': frag_top[0],
        'p_fragment': prob_top[0],
        'score': score_top,
        'pixel_linear': pixel_linear,
        'pixel_yx': np.stack((ys, xs), axis=-1),
        'top2': {
            'fragment': frag_top,
            'prob': prob_top,
            'xyz': xyz_top,
            'note': 'top-k interface for archived variants; solver uses rank-0 only',
        },
        'num_valid_pixels': num_valid_pixels,
        'num_threshold_pass': num_tail,
        'num_after_clean': int(pixel_linear.size),
        'decode_ms': decode_ms,
        'logits_nonfinite': bool(not np.isfinite(_to_numpy_logits(logits)).all()),
    }


def _crop_camera_matrix(camera_matrix, affine):
    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    sx, sy, ox, oy = [float(v) for v in affine]
    Kc = np.array([
        [sx * K[0, 0], sx * K[0, 1], sx * (K[0, 2] - ox)],
        [sy * K[1, 0], sy * K[1, 1], sy * (K[1, 2] - oy)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return Kc


def _pose_legal(rvec, tvec, points3d):
    if rvec is None or tvec is None:
        return False, 'none'
    rvec = np.asarray(rvec, dtype=np.float64).reshape(-1)
    tvec = np.asarray(tvec, dtype=np.float64).reshape(-1)
    if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        return False, FAIL_NONFINITE
    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    if not np.isfinite(R).all():
        return False, FAIL_NONFINITE
    if abs(float(np.linalg.det(R)) - 1.0) > 1e-4:
        return False, FAIL_POSE_INVALID
    if np.max(np.abs(R @ R.T - np.eye(3))) > 1e-4:
        return False, FAIL_POSE_INVALID
    if tvec[2] <= 0.0:
        return False, FAIL_NONPOSITIVE_DEPTH
    pts = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    depth = (pts @ R.T)[:, 2] + tvec[2]
    if not np.isfinite(depth).all() or np.any(depth <= 0.0):
        return False, FAIL_NONPOSITIVE_DEPTH
    return True, FAIL_OK


def _reprojection_error(rvec, tvec, points3d, points2d, K, dist):
    try:
        proj, _ = cv2.projectPoints(
            np.ascontiguousarray(points3d, dtype=np.float64).reshape(-1, 1, 3),
            np.asarray(rvec, dtype=np.float64).reshape(3, 1),
            np.asarray(tvec, dtype=np.float64).reshape(3, 1),
            np.asarray(K, dtype=np.float64).reshape(3, 3),
            np.asarray(dist, dtype=np.float64).reshape(-1, 1))
    except cv2.error:
        return float('inf')
    proj = proj.reshape(-1, 2)
    if not np.isfinite(proj).all():
        return float('inf')
    diff = proj - np.asarray(points2d, dtype=np.float64).reshape(-1, 2)
    return float(np.mean(np.linalg.norm(diff, axis=1)))


def _stabilise_rng(image_id):
    digest = hashlib.blake2b(str(image_id).encode('utf-8'), digest_size=4).digest()
    return int.from_bytes(digest, 'little') & 0x7FFFFFFF


def solve_dense_pose_from_correspondences(uv_crop, uv_orig, xyz, affine,
                                          camera, params=None, image_id=''):
    """Single transparent PnP solve from decoded top-1 correspondences."""
    p = default_solver_params()
    if params:
        p.update({k: v for k, v in params.items() if k in p})
    t_total = time.perf_counter()
    uv_crop = np.asarray(uv_crop, dtype=np.float64).reshape(-1, 2)
    uv_orig = np.asarray(uv_orig, dtype=np.float64).reshape(-1, 2)
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    n = xyz.shape[0]
    info = {
        'reject': True,
        'q': None,
        't': None,
        'n_candidates': int(n),
        'n_unique_correspondences': int(n),
        'n_inliers': 0,
        'inlier_indices': np.zeros(0, dtype=np.int64),
        'refinement_accepted': False,
        'refinement_reason': 'not_attempted',
        'planar': False,
        'collinear': False,
        'failure_code': FAIL_OK,
        'failure_reason': 'ok',
        'coord_mode': None,
        'ransac_threshold': None,
        'ransac_seed': _stabilise_rng(image_id),
        'reproj_error_initial': float('nan'),
        'reproj_error_final': float('nan'),
        'pnp_ms': 0.0,
        'refine_ms': 0.0,
        'total_solver_ms': 0.0,
    }
    if n < int(p['min_correspondences']):
        info['failure_code'] = FAIL_INSUFFICIENT_CORRESPONDENCES
        info['failure_reason'] = FAILURE_NAMES[FAIL_INSUFFICIENT_CORRESPONDENCES]
        info['total_solver_ms'] = (time.perf_counter() - t_total) * 1000.0
        return info
    finite = (np.isfinite(uv_crop).all(axis=1) & np.isfinite(uv_orig).all(axis=1) &
              np.isfinite(xyz).all(axis=1))
    if not np.all(finite):
        # Remove non-finite rows deterministically.
        uv_crop, uv_orig, xyz = uv_crop[finite], uv_orig[finite], xyz[finite]
        n = xyz.shape[0]
        if n < int(p['min_correspondences']):
            info['failure_code'] = FAIL_NONFINITE
            info['failure_reason'] = FAILURE_NAMES[FAIL_NONFINITE]
            info['total_solver_ms'] = (time.perf_counter() - t_total) * 1000.0
            return info

    # Spatial degeneracy: collinear 3D/2D points are unsolvable; coplanar
    # (rank 2) 3D points are flagged but passed to EPnP/RANSAC.
    Xc = xyz - xyz.mean(axis=0, keepdims=True)
    sv3 = np.linalg.svd(Xc, compute_uv=False)
    if sv3.size < 2 or not np.isfinite(sv3).all() or sv3[0] <= 0.0 or \
            sv3[1] / sv3[0] < 1e-6:
        info['collinear'] = True
        info['failure_code'] = FAIL_DEGENERATE_COLLINEAR
        info['failure_reason'] = FAILURE_NAMES[FAIL_DEGENERATE_COLLINEAR]
        info['total_solver_ms'] = (time.perf_counter() - t_total) * 1000.0
        return info
    info['planar'] = bool(sv3.size < 3 or sv3[2] / sv3[0] < 1e-6)
    Uc = uv_orig - uv_orig.mean(axis=0, keepdims=True)
    sv2 = np.linalg.svd(Uc, compute_uv=False)
    if sv2.size < 2 or not np.isfinite(sv2).all() or sv2[0] <= 0.0 or \
            sv2[1] / sv2[0] < 1e-6:
        info['collinear'] = True
        info['failure_code'] = FAIL_DEGENERATE_COLLINEAR
        info['failure_reason'] = FAILURE_NAMES[FAIL_DEGENERATE_COLLINEAR]
        info['total_solver_ms'] = (time.perf_counter() - t_total) * 1000.0
        return info

    K = np.asarray(camera['cameraMatrix'], dtype=np.float64).reshape(3, 3)
    dist = np.asarray(camera['distCoeffs'], dtype=np.float64).reshape(-1, 1)
    sx, sy = float(affine[0]), float(affine[1])
    isotropic = abs(sx - sy) <= 1e-9 * max(abs(sx), abs(sy), 1.0)
    if isotropic:
        K_use = K
        points2d = uv_orig
        threshold = float(p['reproj_px']) / abs(sx)
        info['coord_mode'] = 'original'
    else:
        K_use = _crop_camera_matrix(K, affine)
        points2d = uv_crop
        threshold = float(p['reproj_px'])
        info['coord_mode'] = 'crop_updated_K'
    info['ransac_threshold'] = float(threshold)

    seed = info['ransac_seed']
    cv2.setRNGSeed(int(seed))
    p3 = np.ascontiguousarray(xyz.reshape(-1, 1, 3), dtype=np.float64)
    p2 = np.ascontiguousarray(points2d.reshape(-1, 1, 2), dtype=np.float64)
    t_pnp = time.perf_counter()
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            p3, p2, K_use, dist,
            iterationsCount=int(p['ransac_iters']),
            reprojectionError=float(threshold),
            confidence=float(p['ransac_confidence']),
            flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        ok, rvec, tvec, inliers = False, None, None, None
    if not ok or rvec is None or tvec is None or inliers is None:
        info['pnp_ms'] = (time.perf_counter() - t_pnp) * 1000.0
        info['failure_code'] = FAIL_RANSAC
        info['failure_reason'] = FAILURE_NAMES[FAIL_RANSAC]
        info['total_solver_ms'] = (time.perf_counter() - t_total) * 1000.0
        return info
    inlier_idx = np.unique(np.asarray(inliers, dtype=np.int64).reshape(-1))
    if inlier_idx.size < int(p['min_inliers']):
        info['pnp_ms'] = (time.perf_counter() - t_pnp) * 1000.0
        info['n_inliers'] = int(inlier_idx.size)
        info['failure_code'] = FAIL_INSUFFICIENT_INLIERS
        info['failure_reason'] = FAILURE_NAMES[FAIL_INSUFFICIENT_INLIERS]
        info['total_solver_ms'] = (time.perf_counter() - t_total) * 1000.0
        return info
    info['n_inliers'] = int(inlier_idx.size)
    info['inlier_indices'] = inlier_idx

    legal, why = _pose_legal(rvec, tvec, xyz[inlier_idx])
    if not legal:
        info['pnp_ms'] = (time.perf_counter() - t_pnp) * 1000.0
        info['failure_code'] = int(why)
        info['failure_reason'] = FAILURE_NAMES.get(int(why), 'pose_invalid')
        info['total_solver_ms'] = (time.perf_counter() - t_total) * 1000.0
        return info
    err_init = _reprojection_error(
        rvec, tvec, xyz[inlier_idx], points2d[inlier_idx], K_use, dist)
    info['pnp_ms'] = (time.perf_counter() - t_pnp) * 1000.0
    if not np.isfinite(err_init):
        info['failure_code'] = FAIL_NONFINITE
        info['failure_reason'] = FAILURE_NAMES[FAIL_NONFINITE]
        info['total_solver_ms'] = (time.perf_counter() - t_total) * 1000.0
        return info
    info['reproj_error_initial'] = float(err_init)
    info['reproj_error_final'] = float(err_init)

    # Single LM refinement on the same RANSAC inlier set, <= 10 iterations.
    rvec_final = np.asarray(rvec, dtype=np.float64).copy()
    tvec_final = np.asarray(tvec, dtype=np.float64).copy()
    t_ref = time.perf_counter()
    refinement_accepted = False
    reason = 'not_accepted'
    try:
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                    int(p['lm_max_iters']), 1e-12)
        rv_ref, tv_ref = cv2.solvePnPRefineLM(
            np.ascontiguousarray(xyz[inlier_idx].reshape(-1, 1, 3)),
            np.ascontiguousarray(points2d[inlier_idx].reshape(-1, 1, 2)),
            K_use, dist, rvec.copy(), tvec.copy(), criteria)
        legal_ref, why_ref = _pose_legal(rv_ref, tv_ref, xyz[inlier_idx])
        if not legal_ref:
            reason = f'invalid_refined_{FAILURE_NAMES.get(int(why_ref), "pose_invalid")}'
        else:
            err_ref = _reprojection_error(
                rv_ref, tv_ref, xyz[inlier_idx], points2d[inlier_idx], K_use, dist)
            if not np.isfinite(err_ref):
                reason = 'nonfinite_refined'
            elif err_ref <= err_init + 1e-12:
                rvec_final = np.asarray(rv_ref, dtype=np.float64).reshape(3, 1)
                tvec_final = np.asarray(tv_ref, dtype=np.float64).reshape(3, 1)
                refinement_accepted = True
                reason = 'accepted'
                info['reproj_error_final'] = float(err_ref)
            else:
                reason = 'error_increased'
                info['reproj_error_final'] = float(err_init)
    except cv2.error:
        reason = 'exception'
    info['refine_ms'] = (time.perf_counter() - t_ref) * 1000.0
    info['refinement_accepted'] = bool(refinement_accepted)
    info['refinement_reason'] = reason

    legal_final, why_final = _pose_legal(rvec_final, tvec_final, xyz[inlier_idx])
    if not legal_final:
        info['failure_code'] = int(why_final)
        info['failure_reason'] = FAILURE_NAMES.get(int(why_final), 'pose_invalid')
        info['total_solver_ms'] = (time.perf_counter() - t_total) * 1000.0
        return info
    R_final, _ = cv2.Rodrigues(rvec_final.reshape(3, 1))
    q_scipy = Rot.from_matrix(R_final).as_quat()  # [x,y,z,w]
    q_repo = np.array([q_scipy[3], q_scipy[0], q_scipy[1], q_scipy[2]],
                      dtype=np.float64)
    info['q'] = q_repo
    info['t'] = np.asarray(tvec_final, dtype=np.float64).reshape(3)
    info['reject'] = False
    info['failure_code'] = FAIL_OK
    info['failure_reason'] = 'ok'
    info['total_solver_ms'] = (time.perf_counter() - t_total) * 1000.0
    return info


def solve_dense_pose_from_logits(logits, affine, camera, anchors, radii,
                                 image_size, image_id='', params=None,
                                 valid_mask=None, grid_size=DENSE_GRID_SIZE,
                                 input_size=DENSE_INPUT_SIZE):
    """Decode one dense prediction and run the fixed PnP solver."""
    p = default_solver_params()
    if params:
        p.update({k: v for k, v in params.items() if k in p})
    decoded = decode_dense_logits(
        logits, anchors, radii, affine, camera=camera, image_size=image_size,
        valid_mask=valid_mask, fg_threshold=p['fg_threshold'],
        max_candidates=p['max_candidates'], topk=p['topk'],
        grid_size=grid_size, input_size=input_size)
    solved = solve_dense_pose_from_correspondences(
        decoded['uv_crop'], decoded['uv_orig'], decoded['xyz'], affine, camera,
        params=p, image_id=image_id)
    out = dict(solved)
    out.update({
        'num_valid_pixels': decoded['num_valid_pixels'],
        'num_threshold_pass': decoded['num_threshold_pass'],
        'num_after_clean': decoded['num_after_clean'],
        'n_candidates': decoded['num_after_clean'],
        'n_unique_correspondences': decoded['num_after_clean'],
        'decode_ms': decoded['decode_ms'],
        'top2': decoded['top2'],
        'decoded': decoded,
    })
    return out
