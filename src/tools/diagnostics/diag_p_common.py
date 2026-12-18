"""Shared helpers for the P1/P2/P3 pre-training diagnostics.

Diagnostic-only code: frozen zznet_v1.1 weights, strict spnv3 decode, no
training, no change to any reported table or protocol.  Everything writes
under results/diagnostics/p*.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import os.path as osp
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import diag_lib as D
from utils.metrics import error_translation


def bootstrap_paired(values, seed=20261217, repeats=10000):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {'n': 0, 'mean': float('nan'), 'low': float('nan'),
                'high': float('nan')}
    rng = np.random.default_rng(seed)
    n = values.size
    means = np.empty(repeats, dtype=np.float64)
    chunk = 1000
    for start in range(0, repeats, chunk):
        stop = min(repeats, start + chunk)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = values[idx].mean(axis=1)
    return {
        'n': int(n),
        'mean': float(values.mean()),
        'low': float(np.percentile(means, 2.5)),
        'high': float(np.percentile(means, 97.5)),
    }


def mcnemar_exact(old_fail, new_fail):
    """Exact two-sided McNemar on paired binary failure events.

    a = old failed, new passed (rescued); b = old passed, new failed (new).
    """
    old_fail = np.asarray(old_fail, dtype=bool)
    new_fail = np.asarray(new_fail, dtype=bool)
    rescued = int(np.sum(old_fail & ~new_fail))
    newly = int(np.sum(~old_fail & new_fail))
    discordant = rescued + newly
    p = 1.0 if discordant == 0 else float(
        binomtest(rescued, discordant, 0.5).pvalue)
    return {'rescued': rescued, 'newly_failed': newly,
            'discordant': discordant, 'mcnemar_p': p}


def _empty_eval():
    return {
        'er': float('nan'), 'et_norm': float('nan'), 'epose': float('nan'),
        'fail30': True, 'j6': True, 'pnp_fail': True,
        'dark_mean': float('nan'), 'peak_mean': float('nan'),
        'n_dark_gt10': 11,
        'dark_px': None, 'q_pred': None,
    }


def eval_heatmap(hm, meta, camera, xyz):
    """Strict spnv3 decode of one [11,112,112] heatmap against GT meta.

    Synthetic and synthetic-stress frames use raw angular error (no HIL
    zeroing thresholds), matching existing diagnostics.  Failures keep the
    full denominator and count as fail30/J6/n_dark_gt10=11.
    """
    decode = D.decode_heatmaps(hm)
    dark = decode['dark_px']
    peak = decode['peak_px']
    dark_err = np.linalg.norm(dark - meta['gt_crop'], axis=1)
    peak_err = np.linalg.norm(peak - meta['gt_crop'], axis=1)
    q, t, _ = D.solve_pose(dark, meta['affine'], camera, xyz)
    pnp_fail = q is None
    if pnp_fail:
        row = _empty_eval()
        row['dark_px'] = dark
        row['dark_mean'] = float(dark_err.mean())
        row['peak_mean'] = float(peak_err.mean())
        row['n_dark_gt10'] = int((dark_err > 10.0).sum())
        row['dark_px'] = dark
        return row
    er = float(D.angular_error(q, meta['q_gt']))
    t_gt = np.asarray(meta['t_gt'], dtype=np.float64)
    et_norm = float(error_translation(t, t_gt) / max(np.linalg.norm(t_gt), 1e-12))
    return {
        'er': er,
        'et_norm': et_norm,
        'epose': float(np.deg2rad(er) + et_norm),
        'fail30': bool(er > 30.0),
        'j6': bool(int((dark_err > 10.0).sum()) >= 6),
        'pnp_fail': False,
        'dark_mean': float(dark_err.mean()),
        'peak_mean': float(peak_err.mean()),
        'n_dark_gt10': int((dark_err > 10.0).sum()),
        'dark_px': dark,
        'q_pred': np.asarray(q, dtype=np.float64),
    }


def summarize_column(frame, prefix):
    er = frame[f'{prefix}_er'].to_numpy(dtype=np.float64)
    et = frame[f'{prefix}_et_norm'].to_numpy(dtype=np.float64)
    ep = frame[f'{prefix}_epose'].to_numpy(dtype=np.float64)
    f30 = frame[f'{prefix}_fail30'].to_numpy(dtype=bool)
    j6 = frame[f'{prefix}_j6'].to_numpy(dtype=bool)
    pnp = frame[f'{prefix}_pnp_fail'].to_numpy(dtype=bool)
    dark = frame[f'{prefix}_dark_mean'].to_numpy(dtype=np.float64)
    nd10 = frame[f'{prefix}_n_dark_gt10'].to_numpy(dtype=np.int64)
    finite = er[np.isfinite(er)]
    return {
        'n': int(len(frame)),
        'er_mean': float(finite.mean()) if finite.size else None,
        'er_median': float(np.median(finite)) if finite.size else None,
        'er_p95': float(np.percentile(finite, 95)) if finite.size else None,
        'et_norm_mean': float(np.nanmean(et)),
        'epose_mean': float(np.nanmean(ep)),
        'fail30_count': int(f30.sum()),
        'fail30_rate': float(f30.mean()),
        'j6_count': int(j6.sum()),
        'j6_rate': float(j6.mean()),
        'pnp_fail_count': int(pnp.sum()),
        'dark_mean_px': float(np.nanmean(dark)),
        'n_dark_gt10_total': int(nd10.sum()),
        'n_points': int(len(frame) * 11),
    }


def paired_compare(frame, old_prefix, new_prefix, seed=20261217):
    old_er = frame[f'{old_prefix}_er'].to_numpy(dtype=np.float64)
    new_er = frame[f'{new_prefix}_er'].to_numpy(dtype=np.float64)
    old_f = frame[f'{old_prefix}_fail30'].to_numpy(dtype=bool)
    new_f = frame[f'{new_prefix}_fail30'].to_numpy(dtype=bool)
    return {
        'er_diff_new_minus_old': bootstrap_paired(new_er - old_er, seed=seed),
        'fail30': mcnemar_exact(old_f, new_f),
        'j6': mcnemar_exact(frame[f'{old_prefix}_j6'].to_numpy(dtype=bool),
                            frame[f'{new_prefix}_j6'].to_numpy(dtype=bool)),
    }


def load_split_root(cfg):
    return osp.join(cfg.DATASET.ROOT, cfg.DATASET.DATANAME)


def load_frame_meta(cfg, split, camera, xyz, index, condition=None):
    """Load one synthetic validation frame and build the 448 crop + meta.

    condition=None or 'clean' -> no photometric perturbation.  Otherwise the
    frozen diag_lib.STRESS condition is applied (box terms before resampling,
    photometric terms on the 448 crop), identical to diag_s1/diag_nearside.
    """
    root = load_split_root(cfg)
    row = split.iloc[int(index)]
    filename = str(row[0])
    image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                       cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(filename)
    gt = D.project_gt(row, camera, xyz)
    if condition is None or condition == 'clean':
        shift, scale = (0.0, 0.0), 1.0
    else:
        shift, scale = D.stress_box(condition)
    crop, affine, kp_norm, box = D.prepare_crop(
        image, gt, shift=shift, scale=scale)
    if condition is not None and condition != 'clean':
        crop = D.apply_photometric(crop, condition)
    meta = {
        'filename': filename,
        'gt': gt,
        'affine': affine,
        'gt_crop': kp_norm * np.asarray(D.INPUT_SIZE),
        'q_gt': np.asarray(row[5:9], dtype=np.float64),
        't_gt': np.asarray(row[9:12], dtype=np.float64),
    }
    return crop, meta


def load_frame_batch(cfg, split, camera, xyz, indices, condition=None,
                     workers=4):
    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            results = list(pool.map(
                lambda idx: load_frame_meta(cfg, split, camera, xyz, idx,
                                            condition),
                indices))
    else:
        results = [load_frame_meta(cfg, split, camera, xyz, idx, condition)
                   for idx in indices]
    crops = [r[0] for r in results]
    metas = [r[1] for r in results]
    return crops, metas


def keypoint_spread(dark_list):
    """Feature dispersion of [M,11,2] predicted keypoints (crop px).

    Returns mean and max over keypoints of the mean pairwise distance to the
    keypoint centroid across the M views/models.
    """
    points = np.asarray(dark_list, dtype=np.float64)
    if points.ndim != 3 or points.shape[0] == 0:
        return float('nan'), float('nan'), 0.0
    centroid = points.mean(axis=0)
    deviations = np.linalg.norm(points - centroid[None], axis=2)  # [M,11]
    spread = deviations.mean(axis=0)  # [11]
    return (float(spread.mean()), float(spread.max()),
            float((spread > 10.0).mean()))


def pose_dispersion_deg(q_list):
    """Mean pairwise double-cover angular distance among predicted quats."""
    valid = [np.asarray(q, dtype=np.float64) for q in q_list if q is not None]
    if len(valid) < 2:
        return float('nan')
    angles = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            dot = abs(float(np.dot(valid[i], valid[j])))
            dot = min(1.0, dot)
            angles.append(float(np.rad2deg(2.0 * np.arccos(dot))))
    return float(np.mean(angles)) if angles else float('nan')


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    return value


def read_manifest_indices(path, frames=None):
    import json
    with open(path, 'r', encoding='utf-8') as handle:
        manifest = json.load(handle)
    indices = list(manifest['selection']['indices'])
    if frames is not None:
        indices = indices[:int(frames)]
    return indices, manifest
