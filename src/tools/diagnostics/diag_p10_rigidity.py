"""P10: rigid-geometry error decomposition (frozen zznet_v1.1).

Linear projection-Jacobian decomposition, nonlinear rigid fit from GT and EPnP
initialisations, matched-magnitude random-direction control, view/keypoint/group
strata, and joint identity/geometry analysis using P8 assignments.

Diagnostic only: synthetic validation frames, frozen model predictions reused
from the existing clean .mat and the shared P8 stress cache.  No training, no
HIL, no model/solver/protocol change.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
import os.path as osp
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import spearmanr

import _init_paths
import diag_lib as D
import diag_p_common as C
import diag_p81012_common as P
from utils.metrics import error_translation
from utils.postprocess import project_keypoints

EPS_R = 1.0e-5
EPS_T = 1.0e-4
RANDOM_REPS = 20
RANDOM_SEED = 20261218
NEAR_SIDE_GAP_M = 0.02


def _project_crop(R, t, xyz, camera, affine):
    """Project object points with the same convention as project_keypoints."""
    Xc = R @ xyz.T + np.asarray(t, dtype=np.float64)[:, None]
    Z = Xc[2]
    x0 = Xc[0] / Z
    y0 = Xc[1] / Z
    K = camera['cameraMatrix']
    dist = np.asarray(camera['distCoeffs'], dtype=np.float64).reshape(-1)
    r2 = x0 * x0 + y0 * y0
    cdist = 1.0 + dist[0] * r2 + dist[1] * r2 * r2 + dist[4] * r2 * r2 * r2
    x = x0 * cdist + dist[2] * 2.0 * x0 * y0 + dist[3] * (r2 + 2.0 * x0 * x0)
    y = y0 * cdist + dist[2] * (r2 + 2.0 * y0 * y0) + dist[3] * 2.0 * x0 * y0
    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]
    orig = np.stack((u, v), axis=1)
    sx, sy, ox, oy = [float(a) for a in affine]
    return np.stack(((orig[:, 0] - ox) * sx, (orig[:, 1] - oy) * sy), axis=1)


def _project_rt_flat(x, xyz, camera, affine):
    R = Rot.from_rotvec(x[:3]).as_matrix()
    return _project_crop(R, x[3:6], xyz, camera, affine)


def _jackobian_at_gt(R_gt, t_gt, xyz, camera, affine):
    rvec = Rot.from_matrix(R_gt).as_rotvec()
    J = np.empty((2 * len(xyz), 6), dtype=np.float64)
    for k in range(3):
        xp = rvec.copy(); xp[k] += EPS_R
        xm = rvec.copy(); xm[k] -= EPS_R
        pp = _project_crop(Rot.from_rotvec(xp).as_matrix(), t_gt, xyz, camera, affine)
        pm = _project_crop(Rot.from_rotvec(xm).as_matrix(), t_gt, xyz, camera, affine)
        J[:, k] = ((pp - pm) / (2.0 * EPS_R)).reshape(-1)
    for k in range(3):
        tp = t_gt.copy(); tp[k] += EPS_T
        tm = t_gt.copy(); tm[k] -= EPS_T
        pp = _project_crop(R_gt, tp, xyz, camera, affine)
        pm = _project_crop(R_gt, tm, xyz, camera, affine)
        J[:, 3 + k] = ((pp - pm) / (2.0 * EPS_T)).reshape(-1)
    return J


def _nonlinear_fit(x0, pred_flat, xyz, camera, affine, max_nfev=120):
    def fun(x):
        return _project_rt_flat(x, xyz, camera, affine).reshape(-1) - pred_flat
    try:
        res = least_squares(fun, np.asarray(x0, dtype=np.float64),
                            method='lm', max_nfev=int(max_nfev),
                            ftol=1e-10, xtol=1e-10, gtol=1e-10)
        energy = float(np.sum(res.fun ** 2))
        return {
            'success': bool(res.success), 'status': int(res.status),
            'nfev': int(res.nfev), 'energy_sq': energy,
            'rmse_px': float(np.sqrt(max(energy, 0.0) / len(pred_flat) * 2.0)),
            'x': np.asarray(res.x, dtype=np.float64),
            'message': str(res.message),
        }
    except Exception as exc:  # noqa: BLE001
        return {'success': False, 'status': -1, 'nfev': 0,
                'energy_sq': float('nan'), 'rmse_px': float('nan'),
                'x': None, 'message': str(exc)}


def _epnp_pose(pred_orig, camera, xyz):
    q, t = D.pnp(xyz, pred_orig, camera['cameraMatrix'],
                 camera['distCoeffs'], use_ransac=False)
    if q is None:
        return None
    R = D.rot_from_quat(q)
    return Rot.from_matrix(R).as_rotvec(), np.asarray(t, dtype=np.float64)


def _frame_metadata_table(cfg, split, camera, xyz):
    """Per-frame view/size/depth metadata and point group labels (no images)."""
    normal_obj = None
    pts = np.asarray(xyz[list(D.UPPER_PANEL)], dtype=np.float64)
    _, _, vt = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
    normal_obj = vt[-1] / (np.linalg.norm(vt[-1]) + 1e-12)
    rows = []
    for index in range(len(split)):
        row = split.iloc[index]
        q = np.asarray(row[5:9], dtype=np.float64)
        t = np.asarray(row[9:12], dtype=np.float64)
        gt = D.project_gt(row, camera, xyz)
        R = D.rot_from_quat(q)
        depth = (R @ xyz.T + t[:, None])[2]
        labels, _, _, gap = D.group_labels(depth)
        normal_cam = R @ normal_obj
        edge_angle = float(np.degrees(np.arccos(np.clip(abs(normal_cam[2]), 0.0, 1.0))))
        cam_obj = -(R.T @ t)
        view = cam_obj / max(np.linalg.norm(cam_obj), 1e-12)
        rows.append({
            'frame_idx': int(index), 'filename': str(row[0]),
            'size_px': float(max(np.ptp(gt[:, 0]), np.ptp(gt[:, 1]))),
            'distance_m': float(np.linalg.norm(t)),
            'depth_gap': float(gap),
            'near_side': bool(gap < NEAR_SIDE_GAP_M),
            'edge_angle_deg': edge_angle,
            'view_az_deg': float(np.degrees(np.arctan2(view[1], view[0]))),
            'view_el_deg': float(np.degrees(np.arcsin(np.clip(view[2], -1.0, 1.0)))),
            'near_group_labels': labels.astype(int),
        })
    return pd.DataFrame(rows)


def _decompose_frame(pred_crop, gt_crop, row, camera, xyz, affine_fn, max_nfev=120):
    """Linear, nonlinear and random-direction geometry decomposition for a frame."""
    xyz_n = len(xyz)
    R_gt = D.rot_from_quat(np.asarray(row[5:9], dtype=np.float64))
    t_gt = np.asarray(row[9:12], dtype=np.float64)
    gt_crop_n = np.asarray(gt_crop, dtype=np.float64)
    pred_crop_n = np.asarray(pred_crop, dtype=np.float64)
    affine = np.asarray(affine_fn, dtype=np.float64)

    # Verify our crop projection agrees with the published projection at GT.
    proj_gt = _project_crop(R_gt, t_gt, xyz, camera, affine)
    proj_pub = project_keypoints(
        np.asarray(row[5:9], dtype=np.float64), t_gt,
        camera['cameraMatrix'], camera['distCoeffs'], xyz).T
    sx, sy, ox, oy = affine
    pub_crop = np.stack(((proj_pub[:, 0] - ox) * sx,
                         (proj_pub[:, 1] - oy) * sy), axis=1)

    e = (pred_crop_n - gt_crop_n).reshape(-1)
    J = _jackobian_at_gt(R_gt, t_gt, xyz, camera, affine)
    pinv = np.linalg.pinv(J, rcond=1e-10)
    # rank / conditioning
    s = np.linalg.svd(J, compute_uv=False)
    e_rigid = J @ (pinv @ e)
    e_nonrigid = e - e_rigid
    total_sq = float(np.sum(e ** 2))
    rigid_sq = float(np.sum(e_rigid ** 2))
    nonrigid_sq = float(np.sum(e_nonrigid ** 2))
    ratio = float(nonrigid_sq / total_sq) if total_sq > 1e-18 else float('nan')

    # Random-direction control with identical per-point error norms.
    rng = np.random.default_rng(
        [RANDOM_SEED, int(row.name) if hasattr(row, 'name') else 0])
    # Use a stable seed supplied by caller through frame_idx if present.
    point_norms = np.linalg.norm((pred_crop_n - gt_crop_n), axis=1)
    Q = np.eye(2 * xyz_n) - J @ pinv
    rand_ratios = []
    rand_nonrigid = []
    for _ in range(RANDOM_REPS):
        ang = rng.uniform(0.0, 2.0 * np.pi, size=xyz_n)
        er = np.stack((point_norms * np.cos(ang),
                       point_norms * np.sin(ang)), axis=1).reshape(-1)
        nr = float(er @ Q @ er)
        rand_nonrigid.append(nr)
        rand_ratios.append(nr / total_sq if total_sq > 1e-18 else float('nan'))
    rand_ratio_mean = float(np.mean(rand_ratios)) if rand_ratios else float('nan')
    rand_nr_mean = float(np.mean(rand_nonrigid)) if rand_nonrigid else float('nan')

    # Nonlinear rigid fit: GT init and EPnP init.
    pred_flat = pred_crop_n.reshape(-1)
    x_gt = np.concatenate([Rot.from_matrix(R_gt).as_rotvec(), t_gt])
    nl_gt = _nonlinear_fit(x_gt, pred_flat, xyz, camera, affine, max_nfev)
    pred_orig = pred_crop_n / affine[:2] + affine[2:]
    epnp_init = _epnp_pose(pred_orig, camera, xyz)
    if epnp_init is None:
        nl_epnp = {'success': False, 'status': -1, 'nfev': 0,
                   'energy_sq': float('nan'), 'rmse_px': float('nan'),
                   'x': None, 'message': 'EPnP failed'}
    else:
        x_ep = np.concatenate([epnp_init[0], epnp_init[1]])
        nl_epnp = _nonlinear_fit(x_ep, pred_flat, xyz, camera, affine, max_nfev)
    energies = [v for v in (nl_gt['energy_sq'], nl_epnp['energy_sq'])
                if np.isfinite(v)]
    nl_best = float(min(energies)) if energies else float('nan')
    nl_diff = float(abs(nl_gt['energy_sq'] - nl_epnp['energy_sq'])) \
        if np.isfinite(nl_gt['energy_sq']) and np.isfinite(nl_epnp['energy_sq']) \
        else float('nan')
    # Per-point components.
    e_pt = (pred_crop_n - gt_crop_n)
    er_pt = e_rigid.reshape(-1, 2)
    enr_pt = e_nonrigid.reshape(-1, 2)
    return {
        'proj_gt_mismatch_px': float(np.max(np.abs(proj_gt - pub_crop))),
        'gt_crop_roundtrip_px': float(np.max(np.abs(proj_gt - gt_crop_n))),
        'jacobian_smin': float(s.min()) if s.size else float('nan'),
        'jacobian_smax': float(s.max()) if s.size else float('nan'),
        'jacobian_rank': int(np.sum(s > 1e-10 * (s[0] if s.size else 1.0))),
        'err_total_sq': total_sq,
        'err_rmse_px': float(np.sqrt(total_sq / xyz_n)),
        'rigid_sq': rigid_sq,
        'nonrigid_sq': nonrigid_sq,
        'nonrigid_ratio': ratio,
        'rigid_ratio': float(rigid_sq / total_sq) if total_sq > 1e-18 else float('nan'),
        'random_nonrigid_ratio_mean': rand_ratio_mean,
        'random_nonrigid_sq_mean': rand_nr_mean,
        'nonrigid_ratio_minus_random': ratio - rand_ratio_mean,
        'nonrigid_sq_minus_random': nonrigid_sq - rand_nr_mean,
        'nonrigid_ratio_ge_random': bool(ratio >= rand_ratio_mean) if ratio == ratio else False,
        'nl_gt_energy_sq': nl_gt['energy_sq'],
        'nl_gt_rmse_px': nl_gt['rmse_px'],
        'nl_gt_success': nl_gt['success'],
        'nl_gt_nfev': nl_gt['nfev'],
        'nl_epnp_energy_sq': nl_epnp['energy_sq'],
        'nl_epnp_rmse_px': nl_epnp['rmse_px'],
        'nl_epnp_success': nl_epnp['success'],
        'nl_epnp_nfev': nl_epnp['nfev'],
        'nl_best_energy_sq': nl_best,
        'nl_best_ratio': (nl_best / total_sq) if total_sq > 1e-18 and np.isfinite(nl_best) else float('nan'),
        'nl_gt_vs_epnp_abs_diff_sq': nl_diff,
        'nl_gt_init_better': bool(nl_gt['energy_sq'] < nl_epnp['energy_sq'])
        if np.isfinite(nl_gt['energy_sq']) and np.isfinite(nl_epnp['energy_sq']) else False,
        'linear_vs_nl_gap_sq': float(nonrigid_sq - nl_best)
        if np.isfinite(nl_best) else float('nan'),
        'point_err_sq': np.sum(e_pt ** 2, axis=1).tolist(),
        'point_rigid_sq': np.sum(er_pt ** 2, axis=1).tolist(),
        'point_nonrigid_sq': np.sum(enr_pt ** 2, axis=1).tolist(),
    }


def _load_clean_predictions(cfg, cache, mat, mat_index, split):
    """Return per-split-order DARK crop predictions from existing mat (clean)."""
    rows = []
    names = [str(v) for v in cache['filename']]
    frame_idx = np.asarray(cache['frame_idx'], dtype=np.int64)
    affine = np.asarray(cache['affine'], dtype=np.float64)
    gt_crop = np.asarray(cache['gt_crop'], dtype=np.float64)
    dark_crop = np.asarray(cache['dark_crop'], dtype=np.float64)
    for n, filename in enumerate(names):
        mi = mat_index.get(filename)
        if mi is None:
            raise KeyError(filename)
        pts_orig = np.asarray(mat['points_original_px'][mi], dtype=np.float64)
        dark_crop_existing = (pts_orig - affine[n, 2:]) * affine[n, :2]
        rows.append({
            'filename': filename, 'frame_idx': int(frame_idx[n]),
            'pred_crop': dark_crop_existing, 'gt_crop': gt_crop[n],
            'affine': affine[n],
        })
    return rows


def _load_stress_predictions(cache, condition):
    names = [str(v) for v in cache['filename']]
    frame_idx = np.asarray(cache['frame_idx'], dtype=np.int64)
    affine = np.asarray(cache[f'{condition}__affine'], dtype=np.float64)
    gt_crop = np.asarray(cache[f'{condition}__gt_crop'], dtype=np.float64)
    dark_crop = np.asarray(cache[f'{condition}__dark_crop'], dtype=np.float64)
    rows = []
    for n, filename in enumerate(names):
        rows.append({
            'filename': filename, 'frame_idx': int(frame_idx[n]),
            'pred_crop': dark_crop[n], 'gt_crop': gt_crop[n],
            'affine': affine[n],
        })
    return rows


def _pose_error_from_crop(pred_crop, affine, row, camera, xyz):
    pred_orig = pred_crop / affine[:2] + affine[2:]
    q, t = D.pnp(xyz, pred_orig, camera['cameraMatrix'],
                 camera['distCoeffs'], use_ransac=False)
    if q is None:
        return float('nan'), float('nan'), float('nan'), True
    er = D.angular_error(q, np.asarray(row[5:9], dtype=np.float64))
    t_gt = np.asarray(row[9:12], dtype=np.float64)
    et = float(error_translation(t, t_gt) / max(np.linalg.norm(t_gt), 1e-12))
    return er, et, float(np.deg2rad(er) + et), bool(er > 30.0)


def _analyze_rows(rows, dataset, condition, split, meta_table, camera, xyz,
                  p8_assign=None, max_nfev=120, progress_every=500):
    out_rows = []
    point_rows = []
    for n, item in enumerate(rows):
        frame_idx = int(item['frame_idx'])
        row = split.iloc[frame_idx]
        row = row.copy()
        row.name = frame_idx
        pred_crop = np.asarray(item['pred_crop'], dtype=np.float64)
        gt_crop = np.asarray(item['gt_crop'], dtype=np.float64)
        affine = np.asarray(item['affine'], dtype=np.float64)
        dec = _decompose_frame(pred_crop, gt_crop, row, camera, xyz, affine,
                               max_nfev=max_nfev)
        er, et, epose, f30 = _pose_error_from_crop(
            pred_crop, affine, row, camera, xyz)
        mrow = meta_table.loc[frame_idx]
        rec = {
            'dataset': dataset, 'condition': condition,
            'frame_idx': frame_idx, 'filename': str(item['filename']),
            'er': er, 'et_norm': et, 'epose': epose, 'fail30': f30,
            'size_px': float(mrow['size_px']),
            'distance_m': float(mrow['distance_m']),
            'depth_gap': float(mrow['depth_gap']),
            'near_side': bool(mrow['near_side']),
            'edge_angle_deg': float(mrow['edge_angle_deg']),
            'view_az_deg': float(mrow['view_az_deg']),
            'view_el_deg': float(mrow['view_el_deg']),
        }
        for k in ('proj_gt_mismatch_px', 'gt_crop_roundtrip_px',
                  'jacobian_smin', 'jacobian_smax', 'jacobian_rank',
                  'err_total_sq', 'err_rmse_px', 'rigid_sq', 'nonrigid_sq',
                  'nonrigid_ratio', 'rigid_ratio',
                  'random_nonrigid_ratio_mean', 'random_nonrigid_sq_mean',
                  'nonrigid_ratio_minus_random', 'nonrigid_sq_minus_random',
                  'nonrigid_ratio_ge_random',
                  'nl_gt_energy_sq', 'nl_gt_rmse_px', 'nl_gt_success', 'nl_gt_nfev',
                  'nl_epnp_energy_sq', 'nl_epnp_rmse_px', 'nl_epnp_success',
                  'nl_epnp_nfev', 'nl_best_energy_sq', 'nl_best_ratio',
                  'nl_gt_vs_epnp_abs_diff_sq', 'nl_gt_init_better',
                  'linear_vs_nl_gap_sq'):
            rec[k] = dec[k]

        # Joint identity: per-point decomposed components and mismatch flags.
        assign = p8_assign.get(frame_idx) if p8_assign is not None else None
        if assign is not None:
            mism = np.asarray(assign) >= 0
            # assign is pred->gt; convert to per-GT mismatch flags
            gt_for_pred = np.asarray(assign, dtype=np.int64)
            mismatch_pred = np.array([
                int(gt_for_pred[i] >= 0 and int(gt_for_pred[i]) != i)
                for i in range(D.NUM_KEYPOINTS)])
            # Reassigned error vector (pred i placed at assigned gt j).
            new_pred = pred_crop.copy()
            for i, j in enumerate(gt_for_pred):
                if j >= 0:
                    new_pred[int(j)] = pred_crop[i]
            e_new = (new_pred - gt_crop).reshape(-1)
            # reuse J by recomputing quickly (same GT).
            R_gt = D.rot_from_quat(np.asarray(row[5:9], dtype=np.float64))
            t_gt = np.asarray(row[9:12], dtype=np.float64)
            J = _jackobian_at_gt(R_gt, t_gt, xyz, camera, affine)
            e_new_rigid = J @ (np.linalg.pinv(J, rcond=1e-10) @ e_new)
            e_new_nr = e_new - e_new_rigid
            total_new = float(np.sum(e_new ** 2))
            nr_new = float(np.sum(e_new_nr ** 2))
            rec['identity_mismatch_count'] = int(mismatch_pred.sum())
            rec['identity_reassigned_total_sq'] = total_new
            rec['identity_reassigned_nonrigid_sq'] = nr_new
            rec['identity_reassigned_nonrigid_ratio'] = (
                nr_new / total_new if total_new > 1e-18 else float('nan'))
            rec['identity_nonrigid_delta_sq'] = rec['nonrigid_sq'] - nr_new
            # point-level mismatch flags for per-keypoint summaries
            for kp in range(D.NUM_KEYPOINTS):
                point_rows.append({
                    'dataset': dataset, 'condition': condition,
                    'frame_idx': frame_idx, 'keypoint': kp,
                    'physical_group': 0 if kp < 4 else (1 if kp < 8 else 2),
                    'near_group': int(mrow['near_group_labels'][kp]),
                    'err_sq': dec['point_err_sq'][kp],
                    'rigid_sq': dec['point_rigid_sq'][kp],
                    'nonrigid_sq': dec['point_nonrigid_sq'][kp],
                    'nonrigid_ratio': (dec['point_nonrigid_sq'][kp] /
                                       dec['point_err_sq'][kp])
                    if dec['point_err_sq'][kp] > 1e-18 else float('nan'),
                    'mismatched_pred': int(mismatch_pred[kp]),
                    'er': er, 'epose': epose, 'fail30': f30,
                })
        else:
            rec['identity_mismatch_count'] = -1
            for kp in range(D.NUM_KEYPOINTS):
                point_rows.append({
                    'dataset': dataset, 'condition': condition,
                    'frame_idx': frame_idx, 'keypoint': kp,
                    'physical_group': 0 if kp < 4 else (1 if kp < 8 else 2),
                    'near_group': int(mrow['near_group_labels'][kp]),
                    'err_sq': dec['point_err_sq'][kp],
                    'rigid_sq': dec['point_rigid_sq'][kp],
                    'nonrigid_sq': dec['point_nonrigid_sq'][kp],
                    'nonrigid_ratio': (dec['point_nonrigid_sq'][kp] /
                                       dec['point_err_sq'][kp])
                    if dec['point_err_sq'][kp] > 1e-18 else float('nan'),
                    'mismatched_pred': -1,
                    'er': er, 'epose': epose, 'fail30': f30,
                })
        out_rows.append(rec)
        if progress_every and n > 0 and n % progress_every == 0:
            print(f'{dataset}/{condition} {n}/{len(rows)}', flush=True)
    return pd.DataFrame(out_rows), pd.DataFrame(point_rows)


def _summarize_frame(frame):
    out = {'frames': int(len(frame))}
    if not len(frame):
        return out
    for k in ('err_total_sq', 'err_rmse_px', 'rigid_sq', 'nonrigid_sq',
              'nonrigid_ratio', 'rigid_ratio', 'random_nonrigid_ratio_mean',
              'random_nonrigid_sq_mean', 'nonrigid_ratio_minus_random',
              'nonrigid_sq_minus_random', 'nl_gt_energy_sq', 'nl_gt_rmse_px',
              'nl_epnp_energy_sq', 'nl_epnp_rmse_px', 'nl_best_energy_sq',
              'nl_best_ratio', 'nl_gt_vs_epnp_abs_diff_sq',
              'linear_vs_nl_gap_sq', 'er', 'epose'):
        v = frame[k].to_numpy(dtype=np.float64)
        v = v[np.isfinite(v)]
        out[k + '_mean'] = float(v.mean()) if v.size else None
        out[k + '_median'] = float(np.median(v)) if v.size else None
    out['energy_total_sq_sum'] = float(frame['err_total_sq'].sum())
    out['nonrigid_sq_sum'] = float(frame['nonrigid_sq'].sum())
    out['rigid_sq_sum'] = float(frame['rigid_sq'].sum())
    out['nl_best_energy_sq_sum'] = float(
        frame['nl_best_energy_sq'].sum(skipna=True))
    out['energy_nonrigid_share'] = (
        out['nonrigid_sq_sum'] / out['energy_total_sq_sum']
        if out['energy_total_sq_sum'] > 1e-18 else None)
    out['nl_nonrigid_share'] = (
        out['nl_best_energy_sq_sum'] / out['energy_total_sq_sum']
        if out['energy_total_sq_sum'] > 1e-18 else None)
    out['random_nonrigid_share'] = (
        float(frame['random_nonrigid_sq_mean'].sum()) /
        out['energy_total_sq_sum']
        if out['energy_total_sq_sum'] > 1e-18 else None)
    out['fail30_count'] = int(frame['fail30'].sum())
    out['nl_gt_success'] = int(frame['nl_gt_success'].sum())
    out['nl_epnp_success'] = int(frame['nl_epnp_success'].sum())
    out['nl_gt_init_better'] = int(frame['nl_gt_init_better'].sum())
    out['nl_init_disagree_gt_1e-6'] = int(
        (frame['nl_gt_vs_epnp_abs_diff_sq'] > 1e-6).sum())
    out['nl_init_disagree_gt_1e-3'] = int(
        (frame['nl_gt_vs_epnp_abs_diff_sq'] > 1e-3).sum())
    out['nonrigid_ratio_ge_random_count'] = int(frame['nonrigid_ratio_ge_random'].sum())
    out['proj_gt_mismatch_max_px'] = float(
        np.nanmax(frame['proj_gt_mismatch_px'].to_numpy(dtype=np.float64)))
    out['gt_crop_roundtrip_max_px'] = float(
        np.nanmax(frame['gt_crop_roundtrip_px'].to_numpy(dtype=np.float64)))
    out['jacobian_rank_min'] = int(frame['jacobian_rank'].min())
    return out


def _corr_summary(frame):
    out = {}
    targets = ['er', 'epose', 'err_rmse_px', 'nonrigid_sq', 'nonrigid_ratio']
    drivers = ['nonrigid_ratio', 'nonrigid_sq', 'err_total_sq',
               'nl_best_energy_sq', 'nl_best_ratio']
    for d in drivers:
        for t in targets:
            if d == t:
                continue
            out[f'{d}__vs__{t}'] = P.bootstrap_corr(
                frame[d].to_numpy(dtype=np.float64),
                frame[t].to_numpy(dtype=np.float64), seed=20261218, repeats=100)
    return out


def _strata(frame, point_frame):
    out = {}
    if frame.empty:
        return out
    qt = np.linspace(0, 1, 5)[1:-1]
    size_edges = np.quantile(frame['size_px'].to_numpy(), qt)
    dist_edges = np.quantile(frame['distance_m'].to_numpy(), qt)
    frame = frame.copy()
    frame['size_q'] = np.digitize(frame['size_px'], size_edges)
    frame['dist_q'] = np.digitize(frame['distance_m'], dist_edges)
    frame['edge_bin'] = pd.cut(frame['edge_angle_deg'],
                               bins=[-1, 80, 85, 90, 91],
                               labels=['<80', '80-85', '85-90', '>=90'])
    frame['view_az_bin'] = np.clip(
        np.floor((frame['view_az_deg'].to_numpy() + 180.0) / 45.0).astype(int), 0, 7)
    frame['view_el_bin'] = pd.cut(frame['view_el_deg'],
                                  bins=[-91, -20, 20, 91], labels=['<-20', '-20..20', '>20'])
    frame['err_bin'] = pd.cut(frame['er'],
                              bins=[-0.01, 5, 10, 30, 1e9],
                              labels=['<=5', '5-10', '10-30', '>30'])
    for col in ('size_q', 'dist_q', 'edge_bin', 'near_side',
                'view_az_bin', 'view_el_bin', 'err_bin'):
        block = {}
        for val, sub in frame.groupby(col, observed=True):
            block[str(val)] = _summarize_frame(sub)
        out[col] = block
    # Point groups / keypoints
    if not point_frame.empty:
        p = point_frame.copy()
        p['error_bin'] = pd.cut(np.sqrt(p['err_sq']),
                                bins=[-0.01, 5, 10, 1e9],
                                labels=['<=5', '5-10', '>10'])
        pg = {}
        for key, sub in p.groupby(['physical_group', 'near_group'], observed=True):
            pg[f'{key[0]}_{key[1]}'] = {
                'points': int(len(sub)),
                'err_sq_mean': float(sub['err_sq'].mean()),
                'rigid_sq_mean': float(sub['rigid_sq'].mean()),
                'nonrigid_sq_mean': float(sub['nonrigid_sq'].mean()),
                'err_rmse_px': float(np.sqrt(sub['err_sq'].mean())),
                'mismatched_rate': float((sub['mismatched_pred'] > 0).mean())
                if (sub['mismatched_pred'] >= 0).any() else None,
            }
        out['point_groups'] = pg
        kb = {}
        for kp, sub in p.groupby('keypoint'):
            kb[str(int(kp))] = {
                'points': int(len(sub)),
                'err_sq_mean': float(sub['err_sq'].mean()),
                'err_rmse_px': float(np.sqrt(sub['err_sq'].mean())),
                'rigid_sq_mean': float(sub['rigid_sq'].mean()),
                'nonrigid_sq_mean': float(sub['nonrigid_sq'].mean()),
                'mismatched_rate': float((sub['mismatched_pred'] > 0).mean())
                if (sub['mismatched_pred'] >= 0).any() else None,
            }
        out['per_keypoint'] = kb
    return out


def _joint_identity(frame):
    if not len(frame) or (frame['identity_mismatch_count'] < 0).all():
        return {}
    sub = frame[frame['identity_mismatch_count'] >= 0].copy()
    out = {
        'frames': int(len(sub)),
        'frames_with_mismatch': int((sub['identity_mismatch_count'] > 0).sum()),
        'mismatch_points_total': int(sub['identity_mismatch_count'].sum()),
        'orig_nonrigid_sq_mean': float(sub['nonrigid_sq'].mean()),
        'reassigned_nonrigid_sq_mean': float(
            sub['identity_reassigned_nonrigid_sq'].mean()),
        'orig_nonrigid_ratio_mean': float(sub['nonrigid_ratio'].mean()),
        'reassigned_nonrigid_ratio_mean': float(
            sub['identity_reassigned_nonrigid_ratio'].mean()),
        'nonrigid_delta_sq_mean': float(sub['identity_nonrigid_delta_sq'].mean()),
    }
    if (sub['identity_mismatch_count'] > 0).any():
        mm = sub[sub['identity_mismatch_count'] > 0]
        nom = sub[sub['identity_mismatch_count'] == 0]
        out['mismatch_frames'] = {
            'frames': int(len(mm)),
            'orig_nonrigid_ratio_mean': float(mm['nonrigid_ratio'].mean()),
            'reassigned_nonrigid_ratio_mean': float(
                mm['identity_reassigned_nonrigid_ratio'].mean()),
            'orig_nonrigid_sq_mean': float(mm['nonrigid_sq'].mean()),
            'reassigned_nonrigid_sq_mean': float(
                mm['identity_reassigned_nonrigid_sq'].mean()),
            'er_mean': float(mm['er'].mean()),
        }
        out['matched_frames'] = {
            'frames': int(len(nom)),
            'orig_nonrigid_ratio_mean': float(nom['nonrigid_ratio'].mean()),
            'orig_nonrigid_sq_mean': float(nom['nonrigid_sq'].mean()),
            'er_mean': float(nom['er'].mean()),
        }
        delta = (mm['identity_reassigned_nonrigid_sq'] -
                 mm['nonrigid_sq']).to_numpy(dtype=np.float64)
        out['mismatch_frames_reassigned_minus_orig_nonrigid_sq'] = \
            C.bootstrap_paired(delta, seed=20261218, repeats=10000)
    out['corr_mismatch_count_nonrigid_ratio'] = P.bootstrap_corr(
        sub['identity_mismatch_count'].to_numpy(dtype=np.float64),
        sub['nonrigid_ratio'].to_numpy(dtype=np.float64),
        seed=20261218, repeats=100)
    out['corr_mismatch_count_er'] = P.bootstrap_corr(
        sub['identity_mismatch_count'].to_numpy(dtype=np.float64),
        sub['er'].to_numpy(dtype=np.float64), seed=20261218, repeats=100)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='results/diagnostics/p10_rigidity')
    parser.add_argument('--cache-dir', default='results/diagnostics/p81012_cache')
    parser.add_argument('--p8-dir', default='results/diagnostics/p8_identity')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--max-nfev', type=int, default=120)
    args = parser.parse_args()
    out = D.ensure_dir(args.out)
    cfg = D.load_config(P.SEED)
    split = D.load_split(cfg)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    clean_cache = dict(np.load(Path(args.cache_dir) / 'predictions_clean_full.npz'))
    stress_cache = dict(np.load(Path(args.cache_dir) / 'predictions_stress512.npz'))
    # import the existing mat helper without circular coupling
    from diag_p8_identity import _load_existing_mat
    mat, mat_index = _load_existing_mat(cfg)
    meta_table = _frame_metadata_table(cfg, split, camera, xyz).set_index('frame_idx')

    clean_rows = _load_clean_predictions(cfg, clean_cache, mat, mat_index, split)
    if args.limit:
        clean_rows = clean_rows[:int(args.limit)]
    clean_assign = {}
    p8_clean_path = Path(args.p8_dir) / 'assignments_clean_full.npz'
    if p8_clean_path.exists():
        p8a = np.load(p8_clean_path)
        for n, filename in enumerate([str(v) for v in p8a['filename']]):
            clean_assign[int(p8a['frame_idx'][n])] = p8a['assign_u10'][n]
    clean_frame, clean_points = _analyze_rows(
        clean_rows, 'clean_full', 'clean', split, meta_table, camera, xyz,
        p8_assign=clean_assign if clean_assign else None,
        max_nfev=args.max_nfev)
    clean_frame.to_csv(out / 'per_frame_clean_full.csv', index=False)
    clean_points.to_csv(out / 'per_point_clean_full.csv', index=False)
    # Which worst-error point group per frame, and its pose error impact.
    worst_rows = []
    frame_group = clean_points.assign(group=clean_points['physical_group']).groupby(
        ['frame_idx', 'group'])['err_sq'].max().unstack('group')
    worst = frame_group.idxmax(axis=1)
    for g in sorted(worst.unique()):
        idx = worst.index[worst == g]
        subf = clean_frame[clean_frame['frame_idx'].isin(idx)]
        worst_rows.append({
            'worst_point_group': int(g), 'frames': int(len(subf)),
            'er_mean': float(subf['er'].mean()),
            'epose_mean': float(subf['epose'].mean()),
            'fail30': int(subf['fail30'].sum()),
            'err_total_sq_mean': float(subf['err_total_sq'].mean()),
            'nonrigid_sq_mean': float(subf['nonrigid_sq'].mean()),
            'energy_nonrigid_share': float(
                subf['nonrigid_sq'].sum() / max(subf['err_total_sq'].sum(), 1e-18)),
        })
    pd.DataFrame(worst_rows).to_csv(out / 'worst_point_group_clean_full.csv', index=False)
    large = clean_frame[clean_frame['fail30'].to_numpy(dtype=bool)]
    large.to_csv(out / 'large_error_frames_clean_full.csv', index=False)

    summary = {
        'version': 'p10-rigidity-v1-20261218',
        'diagnostic_only': True,
        'model_seed': P.SEED, 'arm': P.ARM,
        'model_weight_sha256': P.sha256(str(
            D.resolve_path(D.load_config(P.SEED).OUTPUT_DIR) /
            D.load_config(P.SEED).EXP_NAME / 'model_final.pth.tar')),
        'notes': [
            'Absolute squared energy (px^2) is reported together with rigid and '
            'nonrigid fractions; a ratio cannot be interpreted without energy.',
            'Nonlinear fit uses full 11-point reprojection least squares from both '
            'the GT pose and the EPnP pose, taking the lower residual as the '
            'best rigid fit and recording init disagreement.',
            'Random-direction control keeps each point error norm and re-samples '
            'its 2D direction (20 deterministic draws per frame).',
            'Joint identity/geometry results use P8 assignments from the same '
            'frozen predictions and keep coordinates fixed.',
        ],
        'config': {'eps_r': EPS_R, 'eps_t': EPS_T, 'random_reps': RANDOM_REPS,
                   'random_seed': RANDOM_SEED, 'max_nfev': args.max_nfev},
        'clean_full': _summarize_frame(clean_frame),
        'stress512': {},
        'joint_identity': {},
    }
    summary['clean_full']['correlations'] = _corr_summary(clean_frame)
    summary['clean_full']['strata'] = _strata(clean_frame, clean_points)
    summary['joint_identity']['clean_full'] = _joint_identity(clean_frame)

    stress_assign_all = {}
    p8_stress_path = Path(args.p8_dir) / 'assignments_stress512.npz'
    if p8_stress_path.exists():
        p8s = np.load(p8_stress_path)
        stress_fidx = np.asarray(p8s['frame_idx'], dtype=np.int64)
        for cond in P.ALL_CONDITIONS:
            d = {}
            for n in range(len(stress_fidx)):
                if f'{cond}__u10' in p8s:
                    d[int(stress_fidx[n])] = p8s[f'{cond}__u10'][n]
            stress_assign_all[cond] = d

    per_point_all = []
    for cond in P.ALL_CONDITIONS:
        rows = _load_stress_predictions(stress_cache, cond)
        if args.limit:
            rows = rows[:int(args.limit)]
        f, p = _analyze_rows(
            rows, 'stress512', cond, split, meta_table, camera, xyz,
            p8_assign=stress_assign_all.get(cond) if stress_assign_all.get(cond) else None,
            max_nfev=args.max_nfev, progress_every=0)
        f.to_csv(out / f'per_frame_stress512_{cond}.csv', index=False)
        per_point_all.append(p)
        summary['stress512'][cond] = _summarize_frame(f)
        summary['stress512'][cond]['correlations'] = _corr_summary(f)
        summary['stress512'][cond]['strata'] = _strata(f, p)
        summary['joint_identity'][cond] = _joint_identity(f)
        if cond == 'clean':
            p.to_csv(out / 'per_point_stress512_clean.csv', index=False)

    # Combined per-keypoint / group summaries for clean full.
    clean_points['condition'] = 'clean'
    point_summary = clean_points.groupby(
        ['keypoint', 'physical_group', 'near_group']).agg(
        points=('err_sq', 'size'),
        err_rmse_px=('err_sq', lambda x: float(np.sqrt(np.mean(x)))),
        rigid_sq_mean=('rigid_sq', 'mean'),
        nonrigid_sq_mean=('nonrigid_sq', 'mean'),
        mismatched_rate=('mismatched_pred', lambda x: float((x > 0).mean())),
    ).reset_index()
    point_summary.to_csv(out / 'per_keypoint_clean_full.csv', index=False)

    # strata long CSV for clean
    strata_rows = []
    for col, block in summary['clean_full']['strata'].items():
        if isinstance(block, dict) and col not in ('point_groups', 'per_keypoint'):
            for val, st in block.items():
                if isinstance(st, dict):
                    row = {'stratum_type': col, 'stratum': val}
                    for k, v in st.items():
                        if not isinstance(v, (dict, list)):
                            row[k] = v
                    strata_rows.append(row)
    pd.DataFrame(strata_rows).to_csv(out / 'strata_clean_full.csv', index=False)
    D.write_json(out / 'summary.json', P.json_safe(summary))
    print(json.dumps({
        'out': str(out),
        'clean_frames': int(len(clean_frame)),
        'nonrigid_ratio_mean': summary['clean_full'].get('nonrigid_ratio_mean'),
        'nonrigid_sq_mean': summary['clean_full'].get('nonrigid_sq_mean'),
        'err_total_sq_mean': summary['clean_full'].get('err_total_sq_mean'),
        'nl_best_energy_sq_mean': summary['clean_full'].get('nl_best_energy_sq_mean'),
        'random_nonrigid_ratio_mean': summary['clean_full'].get('random_nonrigid_ratio_mean_mean'),
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
