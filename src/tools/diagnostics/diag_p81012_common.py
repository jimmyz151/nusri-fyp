"""Shared helpers for the frozen-model P8/P10/P12 diagnostics.

Diagnostic only: frozen zznet_v1.1 (seed 2025, arm noflip_shift), strict spnv3
decode, synthetic validation data only.  No training, no model change, no HIL.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import hashlib
import json
import os
import os.path as osp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

import diag_lib as D
import diag_p_common as C

SEED = 2025
ARM = 'noflip_shift'
INPUT_SIZE = D.INPUT_SIZE
HEATMAP_SIZE = D.HEATMAP_SIZE
GROUPS = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10))
GROUP_NAMES = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10))
ALL_CONDITIONS = tuple(D.STRESS.keys())
STRESS_CONDITIONS = tuple(c for c in ALL_CONDITIONS if c != 'clean')
GEOMETRY_CONDITIONS = tuple(
    c for c in ALL_CONDITIONS
    if any(op in ('box',) for op in D.STRESS[c].get('ops', ())))
PEAK_RATIO = 0.10
PEAK_K = 3
EQUAL_COUNT_K = 33


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def frame_crop_meta(cfg, row, image, condition=None, camera=None, xyz=None):
    """Build the diagnostic 448 crop for one row and optional fixed stress."""
    if camera is None:
        camera = D.load_camera(cfg)
    if xyz is None:
        xyz = D.load_xyz(cfg)
    gt = D.project_gt(row, camera, xyz)
    if condition is None or condition == 'clean':
        shift, scale = (0.0, 0.0), 1.0
    else:
        shift, scale = D.stress_box(condition)
    crop, affine, kp_norm, box = D.prepare_crop(
        image, gt, shift=shift, scale=scale, out_size=INPUT_SIZE)
    if condition is not None and condition != 'clean':
        crop = D.apply_photometric(crop, condition)
    meta = {
        'filename': str(row[0]),
        'gt': gt,
        'affine': np.asarray(affine, dtype=np.float64),
        'gt_crop': kp_norm * np.asarray(INPUT_SIZE, dtype=np.float64),
        'q_gt': np.asarray(row[5:9], dtype=np.float64),
        't_gt': np.asarray(row[9:12], dtype=np.float64),
        'box': np.asarray(box, dtype=np.float64),
    }
    return crop, meta


def cond_crop_meta(cfg, row, image, condition, align_to_clean=False,
                   camera=None, xyz=None):
    """Condition crop; optional warp of box geometry back to clean geometry."""
    if camera is None:
        camera = D.load_camera(cfg)
    if xyz is None:
        xyz = D.load_xyz(cfg)
    gt = D.project_gt(row, camera, xyz)
    clean_crop, clean_affine, clean_kp_norm, clean_box = D.prepare_crop(
        image, gt, out_size=INPUT_SIZE)
    clean_gt_crop = clean_kp_norm * np.asarray(INPUT_SIZE, dtype=np.float64)
    if condition is None or condition == 'clean':
        meta = {
            'filename': str(row[0]), 'gt': gt,
            'affine': np.asarray(clean_affine, dtype=np.float64),
            'gt_crop': clean_gt_crop, 'q_gt': np.asarray(row[5:9], dtype=np.float64),
            't_gt': np.asarray(row[9:12], dtype=np.float64),
            'geometry_aligned': False,
        }
        return clean_crop, meta
    shift, scale = D.stress_box(condition)
    crop, affine, kp_norm, box = D.prepare_crop(
        image, gt, shift=shift, scale=scale, out_size=INPUT_SIZE)
    crop = D.apply_photometric(crop, condition)
    geom = condition in GEOMETRY_CONDITIONS
    if align_to_clean and geom:
        sx_c, sy_c, ox_c, oy_c = [float(v) for v in clean_affine]
        sx_d, sy_d, ox_d, oy_d = [float(v) for v in affine]
        mat = np.array([
            [sx_c / sx_d, 0.0, (ox_d - ox_c) * sx_c],
            [0.0, sy_c / sy_d, (oy_d - oy_c) * sy_c],
        ], dtype=np.float64)
        crop = cv2.warpAffine(
            crop, mat, (int(INPUT_SIZE[0]), int(INPUT_SIZE[1])),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        used_affine = np.asarray(clean_affine, dtype=np.float64)
        used_gt_crop = clean_gt_crop
    else:
        used_affine = np.asarray(affine, dtype=np.float64)
        used_gt_crop = kp_norm * np.asarray(INPUT_SIZE, dtype=np.float64)
    meta = {
        'filename': str(row[0]), 'gt': gt,
        'affine': used_affine, 'gt_crop': used_gt_crop,
        'source_affine': np.asarray(affine, dtype=np.float64),
        'q_gt': np.asarray(row[5:9], dtype=np.float64),
        't_gt': np.asarray(row[9:12], dtype=np.float64),
        'geometry_aligned': bool(align_to_clean and geom),
    }
    return crop, meta


def load_clean_batch(cfg, split, camera, xyz, indices, workers=8):
    """Threaded clean frame load matching diag_p_common.load_frame_meta."""
    root = C.load_split_root(cfg)
    rows = [split.iloc[int(i)] for i in indices]

    def one(row):
        filename = str(row[0])
        image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                           cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(filename)
        return frame_crop_meta(cfg, row, image, None, camera=camera, xyz=xyz)

    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            results = list(pool.map(one, rows))
    else:
        results = [one(row) for row in rows]
    crops = [r[0] for r in results]
    metas = [r[1] for r in results]
    return crops, metas


def load_condition_batch(cfg, split, camera, xyz, indices, condition,
                         align_to_clean=False, workers=8):
    root = C.load_split_root(cfg)
    rows = [split.iloc[int(i)] for i in indices]

    def one(row):
        filename = str(row[0])
        image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                           cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(filename)
        return cond_crop_meta(cfg, row, image, condition,
                              align_to_clean=False if condition == 'clean'
                              else align_to_clean, camera=camera, xyz=xyz)

    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            results = list(pool.map(one, rows))
    else:
        results = [one(row) for row in rows]
    return [r[0] for r in results], [r[1] for r in results]


def load_clean_condition_pair_batch(cfg, split, camera, xyz, indices,
                                    condition, align_to_clean=True, workers=8):
    """Read each image once and return clean + condition crops (optionally aligned)."""
    root = C.load_split_root(cfg)
    rows = [split.iloc[int(i)] for i in indices]

    def one(row):
        filename = str(row[0])
        image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                           cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(filename)
        clean = frame_crop_meta(cfg, row, image, None, camera=camera, xyz=xyz)
        cond = cond_crop_meta(cfg, row, image, condition,
                              align_to_clean=align_to_clean,
                              camera=camera, xyz=xyz)
        return clean, cond

    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            results = list(pool.map(one, rows))
    else:
        results = [one(row) for row in rows]
    clean_crops = [r[0][0] for r in results]
    clean_metas = [r[0][1] for r in results]
    cond_crops = [r[1][0] for r in results]
    cond_metas = [r[1][1] for r in results]
    return clean_crops, clean_metas, cond_crops, cond_metas


def load_condition_batch_from_images(cfg, split, camera, xyz, indices,
                                     conditions, workers=8):
    """Read each image once and build every requested condition crop."""
    root = C.load_split_root(cfg)
    rows = [split.iloc[int(i)] for i in indices]

    def one(row):
        filename = str(row[0])
        image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                           cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(filename)
        per = {}
        for condition in conditions:
            per[condition] = frame_crop_meta(cfg, row, image, condition,
                                             camera=camera, xyz=xyz)
        return per

    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            results = list(pool.map(one, rows))
    else:
        results = [one(row) for row in rows]
    out = {}
    for condition in conditions:
        out[condition] = ([r[condition][0] for r in results],
                          [r[condition][1] for r in results])
    return out


@torch.no_grad()
def forward_heatmaps_and_caps(model, crops, device, caps=None, hooks=None):
    """Forward a list of uint8 crops, return heatmap and optional captured maps."""
    if caps is not None:
        caps.clear()
    images = D.normalize_crops(crops, device)
    out = model(images, is_train=False, gpu=torch.device(device))[0]
    heat = out.detach().float().cpu().numpy()
    captured = None
    if caps is not None:
        captured = {name: value.detach().float().cpu().numpy()
                    for name, value in caps.items()}
    return heat, captured


def local_peaks_from_heatmaps(heatmaps, k=PEAK_K, min_ratio=PEAK_RATIO):
    """Top-k local peaks per channel -> crop pixel coordinates and values."""
    n_k = heatmaps.shape[0]
    peaks = np.full((n_k, k, 2), np.nan, dtype=np.float32)
    values = np.full((n_k, k), np.nan, dtype=np.float32)
    for kp in range(n_k):
        p = D.local_peaks(heatmaps[kp], k=k, min_distance=2,
                          min_ratio=float(min_ratio))
        valid = np.isfinite(p[:, 0])
        if valid.any():
            px = D.heatmap_to_input_pixel(
                p[valid, :2], INPUT_SIZE, HEATMAP_SIZE, True)
            peaks[kp, :int(valid.sum())] = px
            values[kp, :int(valid.sum())] = p[valid, 2]
    return peaks, values


def decode_heatmaps_full(hm):
    dec = D.decode_heatmaps(hm)
    p3, v3 = local_peaks_from_heatmaps(hm, k=PEAK_K, min_ratio=PEAK_RATIO)
    p33, v33 = local_peaks_from_heatmaps(hm, k=EQUAL_COUNT_K, min_ratio=0.0)
    return {
        'dark_crop': np.asarray(dec['dark_px'], dtype=np.float32),
        'peak_crop': np.asarray(dec['peak_px'], dtype=np.float32),
        'peaks3': p3, 'values3': v3,
        'peaks33': p33, 'values33': v33,
    }


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if value is None or isinstance(value, str):
        return value
    return str(value)


def bootstrap_mean(values, seed=20261218, repeats=10000):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {'n': 0, 'mean': None, 'low': None, 'high': None}
    rng = np.random.default_rng(seed)
    n = values.size
    means = np.empty(repeats, dtype=np.float64)
    chunk = 1000
    for start in range(0, repeats, chunk):
        stop = min(repeats, start + chunk)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = values[idx].mean(axis=1)
    return {'n': int(n), 'mean': float(values.mean()),
            'low': float(np.percentile(means, 2.5)),
            'high': float(np.percentile(means, 97.5))}


def _spearman_fast(x, y):
    from scipy.stats import rankdata
    rx = rankdata(x)
    ry = rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    if denom <= 1e-15:
        return None
    return float(np.dot(rx, ry) / denom)


def bootstrap_corr(a, b, seed=20261218, repeats=100):
    """Exploratory Spearman correlation with frame-level bootstrap CI."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 4:
        return {'n': int(a.size), 'rho': None, 'low': None, 'high': None}
    rho = _spearman_fast(a, b)
    if rho is None:
        return {'n': int(a.size), 'rho': None, 'low': None, 'high': None}
    rng = np.random.default_rng(seed)
    vals = []
    n = a.size
    for _ in range(repeats):
        idx = rng.integers(0, n, n)
        val = _spearman_fast(a[idx], b[idx])
        if val is not None and np.isfinite(val):
            vals.append(float(val))
    if not vals:
        return {'n': int(n), 'rho': float(rho), 'low': None, 'high': None}
    return {'n': int(n), 'rho': float(rho),
            'low': float(np.percentile(vals, 2.5)),
            'high': float(np.percentile(vals, 97.5))}
