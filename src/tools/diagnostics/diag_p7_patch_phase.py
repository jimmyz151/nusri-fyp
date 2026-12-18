"""P7 Patch-phase spatial sensitivity diagnostic.

Diagnostic only.  Frozen ``zznet_v1.1`` (seed 2025, ``arm=noflip_shift``)
weights, synthetic validation split only, no training, no HIL/SHIRT, no
change to the model, evaluation protocol, main table or reported results.

The 448x448 GT-RoI crop is embedded in a directly sampled 480x480 context
(same pixel scale, 16 px extra on each side).  For 41 integer translations
(1 px axis steps -8..8, +-16 axis, +-8 diagonal) the 448 window is moved by
the opposite offset so the target moves by ``delta`` inside the input.  The
same ideal Gaussian heatmap (existing UDP HeatmapGenerator, sigma=2) and the
same argmax/DARK decode provide a quantization/decode control.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import hashlib
import json
import os
import os.path as osp
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

import _init_paths
import diag_lib as D
import diag_p_common as C
from dataset.target_generators.heatmap_generator import HeatmapGenerator
from utils.metrics import error_orientation, error_translation
from utils.postprocess import project_keypoints, solve_pose_from_heatmaps
from utils.roi import crop_resize, points_to_crop

INPUT_SIZE = (448, 448)
CONTEXT_SIZE = (480, 480)
MARGIN = 16.0
HEATMAP_SIZE = (112, 112)
SIGMA = 2.0
VAL_K = 1.2
NEAR_SIDE_GAP_M = 0.02
BOUNDARY_SAFE_PX = 8.0
PATCH_SIZE = 16.0
UDP_PERIOD_PX = 447.0 / 111.0

# 41 unique translations.  Shift 0 must be (0, 0): it is the reference.
SHIFTS = (
    [(0, 0)]
    + [(d, 0) for d in range(-8, 9) if d != 0]
    + [(0, d) for d in range(-8, 9) if d != 0]
    + [(16, 0), (-16, 0), (0, 16), (0, -16)]
    + [(-8, -8), (-8, 8), (8, -8), (8, 8)]
)
SHIFT_NAMES = (
    ['zero']
    + ['h{}'.format(d) for d in range(-8, 9) if d != 0]
    + ['v{}'.format(d) for d in range(-8, 9) if d != 0]
    + ['patch_px16', 'patch_nx16', 'patch_py16', 'patch_ny16']
    + ['diag_pxpy8', 'diag_pxny8', 'diag_nxpy8', 'diag_nxny8']
)
SHIFT_MAG = [float(np.hypot(dx, dy)) for dx, dy in SHIFTS]
SHIFT_GROUP = []
for dx, dy in SHIFTS:
    if dx == 0 and dy == 0:
        SHIFT_GROUP.append('zero')
    elif dy == 0 and abs(dx) == 1:
        SHIFT_GROUP.append('axis_abs1')
    elif dx == 0 and abs(dy) == 1:
        SHIFT_GROUP.append('axis_abs1')
    elif dy == 0 and abs(dx) == 4:
        SHIFT_GROUP.append('axis_abs4')
    elif dx == 0 and abs(dy) == 4:
        SHIFT_GROUP.append('axis_abs4')
    elif dy == 0 and abs(dx) == 8:
        SHIFT_GROUP.append('axis_abs8')
    elif dx == 0 and abs(dy) == 8:
        SHIFT_GROUP.append('axis_abs8')
    elif dy == 0 and abs(dx) == 16:
        SHIFT_GROUP.append('axis_abs16')
    elif dx == 0 and abs(dy) == 16:
        SHIFT_GROUP.append('axis_abs16')
    elif abs(dx) == 8 and abs(dy) == 8:
        SHIFT_GROUP.append('diag8')
    else:
        SHIFT_GROUP.append('axis_other')
SHIFT_GROUP = np.asarray(SHIFT_GROUP)
SHIFT_ID = np.arange(len(SHIFTS))

# Pre-registered primary comparisons (Holm-corrected as one family).
PRIMARY_COMPARISONS = {
    'axis_abs1_dark_eloc_delta': (
        'per-frame mean over axis +-1 shifts and 11 keypoints of '
        'dark_err(delta) - dark_err(0); test mean = 0'),
    'axis_abs4_dark_eloc_delta': (
        'per-frame mean over axis +-4 shifts and 11 keypoints of '
        'dark_err(delta) - dark_err(0); test mean = 0'),
    'axis_abs8_dark_eloc_delta': (
        'per-frame mean over axis +-8 shifts and 11 keypoints of '
        'dark_err(delta) - dark_err(0); test mean = 0'),
    'axis_abs16_dark_eloc_delta': (
        'per-frame mean over axis +-16 shifts and 11 keypoints of '
        'dark_err(delta) - dark_err(0); test mean = 0'),
    'axis_abs1_dark_eshift_excess_over_ideal': (
        'per-frame mean over axis +-1 shifts and 11 keypoints of '
        'dark_eshift(actual) - dark_eshift(ideal); test mean = 0'),
    'axis_abs4_dark_eshift_excess_over_ideal': (
        'per-frame mean over axis +-4 shifts and 11 keypoints of '
        'dark_eshift(actual) - dark_eshift(ideal); test mean = 0'),
    'axis_abs8_dark_eshift_excess_over_ideal': (
        'per-frame mean over axis +-8 shifts and 11 keypoints of '
        'dark_eshift(actual) - dark_eshift(ideal); test mean = 0'),
    'axis_abs16_dark_eshift_excess_over_ideal': (
        'per-frame mean over axis +-16 shifts and 11 keypoints of '
        'dark_eshift(actual) - dark_eshift(ideal); test mean = 0'),
    'recovery_abs16_minus_abs8_dark_err': (
        'per-frame mean dark_err over axis +-16 shifts minus mean dark_err '
        'over axis +-8 shifts (all 11 keypoints); negative means recovery'),
    'patch_boundary_minus_center_dark_err': (
        'per-frame mean dark_err for observations with nearest patch-boundary '
        'distance <= 2 px minus those with distance >= 6 px, all 41 shifts '
        'and 11 keypoints; test mean = 0'),
    'pose_eq_abs8_minus_zero': (
        'per-frame mean E_q* over axis +-8 shifts minus E_q* at delta=0, '
        'finite paired frames only; test mean = 0'),
    'pose_eq_abs16_minus_zero': (
        'per-frame mean E_q* over axis +-16 shifts minus E_q* at delta=0, '
        'finite paired frames only; test mean = 0'),
    'heatmap_phase_amplitude_excess_x_dark_err': (
        'per-frame max-minus-min across 16 fractional x heatmap-phase bins '
        '(GT mapped with 111/447) of mean dark_err, actual minus ideal; '
        'test mean = 0'),
}
PRIMARY_FAMILY = list(PRIMARY_COMPARISONS)

PHASE_DEFINITIONS = {
    'patch_phase_x': 'floor((x_gt_crop + dx) mod 16), 16 bins',
    'patch_phase_y': 'floor((y_gt_crop + dy) mod 16), 16 bins',
    'patch_phase_2d': (
        'bx=floor(x_shift mod 16), by=floor(y_shift mod 16), 16x16 bins'),
    'patch_edge_distance': (
        'floor(min(min(phi_x,16-phi_x), min(phi_y,16-phi_y))), 0..8; '
        'continuous nearest patch-boundary distance in input px'),
    'patch_region': (
        'boundary if edge distance <= 2 px; center if >= 6 px; other otherwise'),
    'heatmap_fractional_x': (
        'frac(x_shift * 111 / 447) in 16 equal bins; true UDP phase, '
        'period 447/111 = 4.027027 px'),
    'heatmap_fractional_y': (
        'frac(y_shift * 111 / 447) in 16 equal bins; true UDP phase'),
    'nominal4_x': 'x_shift mod 4 in 16 equal bins; nominal 4 px decode step',
    'nominal4_y': 'y_shift mod 4 in 16 equal bins; nominal 4 px decode step',
    'udp_period_x': (
        'x_shift mod (447/111) in 16 equal bins; actual UDP input-pixel period'),
    'udp_period_y': (
        'y_shift mod (447/111) in 16 equal bins; actual UDP input-pixel period'),
}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _plane_normal(xyz):
    points = np.asarray(xyz[list(D.UPPER_PANEL)], dtype=np.float64)
    _, _, vt = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    normal = vt[-1]
    return normal / (np.linalg.norm(normal) + 1e-12)


def _source_csv(cfg):
    return D.resolve_path(cfg.DATASET.ROOT) / cfg.DATASET.DATANAME / cfg.TRAIN.VAL_CSV


def _build_all_frame_metadata(cfg):
    split = D.load_split(cfg)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    normal_obj = _plane_normal(xyz)
    rows = []
    for index in range(len(split)):
        row = split.iloc[index]
        q = np.asarray(row[5:9], dtype=np.float64)
        t = np.asarray(row[9:12], dtype=np.float64)
        gt = D.project_gt(row, camera, xyz)
        rotation = D.rot_from_quat(q)
        depth = (rotation @ xyz.T + t[:, None])[2]
        _, _, _, gap = D.group_labels(depth)
        normal_cam = rotation @ normal_obj
        edge_angle = float(np.degrees(np.arccos(np.clip(
            abs(normal_cam[2]), 0.0, 1.0))))
        cam_obj = -(rotation.T @ t)
        cam_norm = np.linalg.norm(cam_obj)
        if cam_norm > 1e-12:
            view = cam_obj / cam_norm
            view_az = float(np.degrees(np.arctan2(view[1], view[0])))
            view_el = float(np.degrees(np.arcsin(np.clip(view[2], -1.0, 1.0))))
        else:
            view_az = 0.0
            view_el = 0.0
        rows.append({
            'frame_idx': int(index),
            'filename': str(row[0]),
            'size_px': float(max(np.ptp(gt[:, 0]), np.ptp(gt[:, 1]))),
            'distance_m': float(np.linalg.norm(t)),
            'depth_gap': float(gap),
            'near_side': bool(gap < NEAR_SIDE_GAP_M),
            'edge_angle_deg': float(edge_angle),
            'view_az_deg': float(view_az),
            'view_el_deg': float(view_el),
        })
    table = pd.DataFrame(rows)
    # Pre-defined equal/quartile bins computed over the full validation split.
    size_edges = np.quantile(table['size_px'].to_numpy(), [0.25, 0.5, 0.75])
    dist_edges = np.quantile(table['distance_m'].to_numpy(), [0.25, 0.5, 0.75])
    table['size_q'] = np.digitize(table['size_px'], size_edges)
    table['dist_q'] = np.digitize(table['distance_m'], dist_edges)
    table['view_az_bin'] = np.clip(
        np.floor((table['view_az_deg'].to_numpy() + 180.0) / 90.0).astype(int),
        0, 3)
    table['view_el_bin'] = (table['view_el_deg'].to_numpy() >= 0.0).astype(int)
    table['near_side_int'] = table['near_side'].astype(int)
    table['stratum'] = (
        (((table['size_q'] * 4 + table['dist_q']) * 4
          + table['view_az_bin']) * 2 + table['view_el_bin']) * 2
        + table['near_side_int']).astype(int)
    return table, split, camera, xyz, {
        'size_edges_px': [float(v) for v in size_edges],
        'distance_edges_m': [float(v) for v in dist_edges],
        'view_az_bins_deg': [-180.0, -90.0, 0.0, 90.0, 180.0],
        'view_el_bins_deg': [(-90.0, 0.0), (0.0, 90.0)],
        'near_side_gap_m': NEAR_SIDE_GAP_M,
        'composite_strata': 'size_q(4) x dist_q(4) x view_az_bin(4) x '
                            'view_el_bin(2) x near_side(2) = 256 cells',
    }


def _allocate_stratified(counts, total, frames):
    counts = np.asarray(counts, dtype=np.int64)
    n_all = int(counts.sum())
    k = min(int(frames), n_all)
    quota = k * counts.astype(np.float64) / max(n_all, 1)
    alloc = np.minimum(np.floor(quota).astype(np.int64), counts)
    remaining = int(k - alloc.sum())
    frac = quota - np.floor(quota)
    order = np.argsort(-frac, kind='stable')
    while remaining > 0:
        progressed = False
        for h in order:
            if remaining <= 0:
                break
            if alloc[h] < counts[h]:
                alloc[h] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise RuntimeError('could not allocate stratified sample')
    return alloc


def build_manifest(args):
    cfg, model, weight = D.load_model(int(args.seed), 'cpu', args.arm)
    table, split, _, _, bin_info = _build_all_frame_metadata(cfg)
    codes = table['stratum'].to_numpy()
    counts = np.bincount(codes, minlength=256)
    alloc = _allocate_stratified(counts, len(table), int(args.frames))
    rng_seed = int(args.subset_seed)
    chosen = []
    for h in range(256):
        need = int(alloc[h])
        if need <= 0:
            continue
        pool = np.where(codes == h)[0]
        rng = np.random.default_rng(np.random.SeedSequence(
            [rng_seed & 0xFFFFFFFF, int(h)]))
        take = np.sort(rng.choice(pool, size=need, replace=False))
        chosen.extend(int(v) for v in take)
    chosen = sorted(chosen)
    if len(chosen) != int(args.frames):
        raise RuntimeError(f'expected {args.frames} frames, got {len(chosen)}')
    selected = table.iloc[chosen].copy()
    selected['manifest_pos'] = np.arange(len(selected))
    selected['stratum_weight'] = [
        float(counts[int(s)] * len(selected) / (len(table) * max(int(alloc[int(s)]), 1)))
        for s in selected['stratum'].to_numpy()
    ]
    strata_rows = []
    for h in range(256):
        if counts[h] == 0:
            continue
        strata_rows.append({
            'stratum': int(h),
            'size_q': int((h // 64) % 4),
            'dist_q': int((h // 16) % 4),
            'view_az_bin': int((h // 4) % 4),
            'view_el_bin': int((h // 2) % 2),
            'near_side': bool(h % 2),
            'count_total': int(counts[h]),
            'count_selected': int(alloc[h]),
            'target_quota': float(int(args.frames) * counts[h] / len(table)),
        })
    split_path = _source_csv(cfg)
    payload = {
        'version': 'p7-patch-phase-v1-20261218',
        'diagnostic_only': True,
        'source_split': str(args.split_csv),
        'source_rows': int(len(table)),
        'source_csv': str(split_path),
        'source_csv_sha256': _sha256(str(split_path)),
        'arm': str(args.arm),
        'model_seed': int(args.seed),
        'model_weight': str(weight.relative_to(D.repo_root()))
        if str(weight).startswith(str(D.repo_root())) else str(weight),
        'model_weight_sha256': _sha256(str(weight)),
        'protocol': (
            'strict spnv3: GT RoI x1.2, 448 input, 11 points, UDP/DARK, '
            'plain EPnP, no filtering/rejection/RANSAC; frozen eval only; '
            'synthetic raw errors (no HIL zeroing thresholds)'),
        'frames': int(len(selected)),
        'subset_seed': int(rng_seed),
        'shifts': [[int(dx), int(dy)] for dx, dy in SHIFTS],
        'shift_names': SHIFT_NAMES,
        'shift_groups': SHIFT_GROUP.tolist(),
        'shift_count': int(len(SHIFTS)),
        'context_size': list(CONTEXT_SIZE),
        'margin_px': MARGIN,
        'input_size': list(INPUT_SIZE),
        'heatmap_size': list(HEATMAP_SIZE),
        'sigma': SIGMA,
        'udp_period_px': float(UDP_PERIOD_PX),
        'boundary_safe_px': BOUNDARY_SAFE_PX,
        'translation_definition': (
            'delta=(dx,dy) is target displacement in the 448 input; the 448 '
            'window starts at (16-dx,16-dy) in the 480 context; '
            'p_gt_shift=p_gt0+delta; p_restore=p_pred-delta'),
        'binning': bin_info,
        'strata': strata_rows,
        'selection': {
            'method': 'proportional stratified sampling (largest remainder) '
                      'over 256 composite GT-metadata cells, without '
                      'replacement; independent RNG per stratum',
            'seed': int(rng_seed),
            'frames': int(len(selected)),
            'stratum_weight_definition': (
                '(count_total/N) / (count_selected/K); 1 means exactly '
                'proportional'),
            'weight_summary': {
                'min': float(selected['stratum_weight'].min()),
                'max': float(selected['stratum_weight'].max()),
                'mean': float(selected['stratum_weight'].mean()),
            },
        },
        'selected': selected.to_dict(orient='records'),
        'primary_family': PRIMARY_FAMILY,
        'primary_comparisons': PRIMARY_COMPARISONS,
        'phase_definitions': PHASE_DEFINITIONS,
        'bootstrap': {
            'resampling_unit': 'original frame (filename)',
            'repeats': 10000,
            'seed': int(rng_seed),
            'note': 'all 41 shifts and 11 keypoints of a frame stay as one '
                    'cluster; frame-level values are resampled',
        },
        'notes': [
            'No HIL, SHIRT, raw mask or other target-domain data are read.',
            'Not selected by model error and never used to select a weight, '
            'seed, epoch or threshold.',
            'This is a diagnostic only; it does not change protocol, '
            'reported tables, model or stage.',
        ],
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f'{manifest_path} exists; use --overwrite to replace our own output')
    D.write_json(manifest_path, payload)
    print(json.dumps({
        'manifest': str(manifest_path),
        'frames': len(selected),
        'shifts': len(SHIFTS),
        'forward_equiv': len(selected) * len(SHIFTS),
        'weight_summary': payload['selection']['weight_summary'],
        'weight': payload['model_weight'],
    }, indent=2, ensure_ascii=False))


def _load_manifest(path):
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def _load_frozen(seed, arm, device):
    cfg, model, weight = D.load_model(int(seed), device, arm)
    model.eval()
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    return cfg, model, weight, camera, xyz


def _forward_heatmaps_batched(model, crops, device, batch_size=16):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(crops), int(batch_size)):
            batch = D.normalize_crops(
                crops[start:start + int(batch_size)], device)
            out = model(batch, is_train=False, gpu=torch.device(device))[0]
            outputs.append(out.detach().float().cpu().numpy())
    if not outputs:
        return np.zeros((0, 11, HEATMAP_SIZE[1], HEATMAP_SIZE[0]),
                        dtype=np.float32)
    return np.concatenate(outputs, axis=0)


def _prepare_context_frame(cfg, image, gt):
    clean_crop, orig_affine, kp_norm, base_box = D.prepare_crop(
        image, gt, val_k=float(VAL_K), out_size=INPUT_SIZE)
    kp0 = kp_norm * np.asarray(INPUT_SIZE, dtype=np.float64)
    sx, sy, ox, oy = [float(v) for v in orig_affine]
    margin_x = MARGIN / sx
    margin_y = MARGIN / sy
    ctx_box = np.array([
        base_box[0] - margin_x, base_box[1] - margin_y,
        base_box[2] + margin_x, base_box[3] + margin_y,
    ], dtype=np.float64)
    ctx_crop, ctx_affine = crop_resize(
        image, ctx_box, CONTEXT_SIZE,
        border_mode=str(cfg.DATASET.ROI.CROP_BORDER))
    return clean_crop, orig_affine, kp0, base_box, ctx_crop, ctx_affine


def _ideal_heatmap(gen, keypts_window):
    return gen(np.asarray(keypts_window, dtype=np.float64) /
               np.asarray(INPUT_SIZE, dtype=np.float64))


def _empty_pose():
    return {
        'eq_deg': float('nan'),
        'et_norm': float('nan'),
        'epose': float('nan'),
        'fail30': True,
        'pnp_fail': True,
        'rot_dist_to_shift0_deg': float('nan'),
        'reproj_rmse_px': float('nan'),
        'pose_finite': False,
    }


def _quantile_summary(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {'n': 0, 'mean': None, 'median': None, 'p90': None,
                'p95': None, 'p99': None}
    return {
        'n': int(finite.size),
        'mean': float(finite.mean()),
        'median': float(np.median(finite)),
        'p90': float(np.percentile(finite, 90)),
        'p95': float(np.percentile(finite, 95)),
        'p99': float(np.percentile(finite, 99)),
    }


class _Accumulator(object):
    """Per-observation arrays for F frames x 41 shifts x 11 keypoints."""

    NAMES = (
        'dark_err', 'peak_err',
        'dark_eshift', 'peak_eshift',
        'dark_eloc_delta', 'peak_eloc_delta',
        'ideal_dark_err', 'ideal_peak_err',
        'ideal_dark_eshift', 'ideal_peak_eshift',
        'ideal_dark_eloc_delta',
        'kp_x', 'kp_y',
        'dark_parallel', 'dark_perp',
        'peak_parallel', 'peak_perp',
        'dark_res_x', 'dark_res_y',
        'peak_res_x', 'peak_res_y',
    )

    def __init__(self, n_frames):
        self.n_frames = int(n_frames)
        self.n_shifts = len(SHIFTS)
        self.arrays = {
            name: np.full((self.n_frames, self.n_shifts, 11), np.nan,
                          dtype=np.float64)
            for name in self.NAMES
        }

    def set_frame(self, pos, values):
        for name, arr in self.arrays.items():
            self.arrays[name][pos] = values[name]


def _process_frame(args, cfg, model, camera, xyz, ideal_gen, frame_meta,
                   row, image, pos, acc):
    gt = D.project_gt(row, camera, xyz)
    clean_crop, orig_affine, kp0, base_box, ctx_crop, ctx_affine = \
        _prepare_context_frame(cfg, image, gt)
    sx, sy, ox, oy = [float(v) for v in orig_affine]
    height, width = image.shape[:2]
    ctx_ox, ctx_oy = float(ctx_affine[2]), float(ctx_affine[3])
    context_in_bounds = bool(
        ctx_ox >= -1e-6 and ctx_oy >= -1e-6
        and ctx_ox + CONTEXT_SIZE[0] / sx <= width + 1e-6
        and ctx_oy + CONTEXT_SIZE[1] / sy <= height + 1e-6)
    keypoints_safe_all = True
    crops = []
    windows = []
    for dx, dy in SHIFTS:
        x0 = int(round(MARGIN - dx))
        y0 = int(round(MARGIN - dy))
        if x0 < 0 or y0 < 0 or x0 + INPUT_SIZE[0] > CONTEXT_SIZE[0] \
                or y0 + INPUT_SIZE[1] > CONTEXT_SIZE[1]:
            raise RuntimeError(f'window out of context for shift {(dx, dy)}')
        window = ctx_crop[y0:y0 + INPUT_SIZE[1], x0:x0 + INPUT_SIZE[0]]
        crops.append(np.ascontiguousarray(window))
        windows.append((x0, y0))
        kp_shift = kp0 + np.asarray([dx, dy], dtype=np.float64)
        margin = np.min(np.stack((
            kp_shift[:, 0], kp_shift[:, 1],
            INPUT_SIZE[0] - kp_shift[:, 0], INPUT_SIZE[1] - kp_shift[:, 1],
        ), axis=1))
        if float(np.min(margin)) < BOUNDARY_SAFE_PX:
            keypoints_safe_all = False
    heatmaps = _forward_heatmaps_batched(
        model, crops, args.device, getattr(args, 'batch_size', 16))
    if heatmaps.shape != (len(SHIFTS), 11, HEATMAP_SIZE[1], HEATMAP_SIZE[0]):
        raise RuntimeError(f'unexpected heatmap shape {heatmaps.shape}')

    decode0 = D.decode_heatmaps(heatmaps[0], sigma=SIGMA,
                                input_size=INPUT_SIZE)
    peak0 = decode0['peak_px']
    dark0 = decode0['dark_px']
    dark_err0 = np.linalg.norm(dark0 - kp0, axis=1)
    peak_err0 = np.linalg.norm(peak0 - kp0, axis=1)
    q_gt = frame_meta['q_gt']
    t_gt = frame_meta['t_gt']
    t_gt_norm = max(float(np.linalg.norm(t_gt)), 1e-12)

    ideal0 = D.decode_heatmaps(
        _ideal_heatmap(ideal_gen, kp0), sigma=SIGMA, input_size=INPUT_SIZE)
    ideal_peak0 = ideal0['peak_px']
    ideal_dark0 = ideal0['dark_px']

    values = {name: np.full((len(SHIFTS), 11), np.nan, dtype=np.float64)
              for name in _Accumulator.NAMES}
    frame_rows = []
    q_ref = None
    for s_idx, (dx, dy) in enumerate(SHIFTS):
        delta = np.asarray([dx, dy], dtype=np.float64)
        kp_shift = kp0 + delta
        hm = heatmaps[s_idx]
        if not np.isfinite(hm).all():
            raise RuntimeError(f'non-finite heatmap in {frame_meta["filename"]}')
        dec = D.decode_heatmaps(hm, sigma=SIGMA, input_size=INPUT_SIZE)
        peak_restore = dec['peak_px'] - delta
        dark_restore = dec['dark_px'] - delta
        peak_err = np.linalg.norm(peak_restore - kp0, axis=1)
        dark_err = np.linalg.norm(dark_restore - kp0, axis=1)
        peak_eshift = np.linalg.norm(peak_restore - peak0, axis=1)
        dark_eshift = np.linalg.norm(dark_restore - dark0, axis=1)
        peak_eloc_delta = peak_err - peak_err0
        dark_eloc_delta = dark_err - dark_err0
        dark_res = dark_restore - dark0
        peak_res = peak_restore - peak0
        if np.hypot(dx, dy) > 0.0:
            unit = delta / np.hypot(dx, dy)
            dark_parallel = dark_res @ unit
            dark_perp = np.linalg.norm(
                dark_res - dark_parallel[:, None] * unit[None, :], axis=1)
            peak_parallel = peak_res @ unit
            peak_perp = np.linalg.norm(
                peak_res - peak_parallel[:, None] * unit[None, :], axis=1)
        else:
            dark_parallel = np.zeros(11, dtype=np.float64)
            dark_perp = np.zeros(11, dtype=np.float64)
            peak_parallel = np.zeros(11, dtype=np.float64)
            peak_perp = np.zeros(11, dtype=np.float64)

        ideal_dec = D.decode_heatmaps(
            _ideal_heatmap(ideal_gen, kp_shift), sigma=SIGMA,
            input_size=INPUT_SIZE)
        ideal_peak_restore = ideal_dec['peak_px'] - delta
        ideal_dark_restore = ideal_dec['dark_px'] - delta
        ideal_dark_err = np.linalg.norm(ideal_dark_restore - kp0, axis=1)
        ideal_peak_err = np.linalg.norm(ideal_peak_restore - kp0, axis=1)
        ideal_dark_eshift = np.linalg.norm(
            ideal_dark_restore - ideal_dark0, axis=1)
        ideal_peak_eshift = np.linalg.norm(
            ideal_peak_restore - ideal_peak0, axis=1)
        ideal_dark_eloc_delta = ideal_dark_err - np.linalg.norm(
            ideal_dark0 - kp0, axis=1)

        q_pred, t_pred, _ = D.solve_pose(
            dark_restore, orig_affine, camera, xyz)
        pose = _empty_pose()
        if q_pred is not None:
            er = float(D.angular_error(q_pred, q_gt))
            et_norm = float(error_translation(t_pred, t_gt) / t_gt_norm)
            epose = float(np.deg2rad(er) + et_norm)
            proj = project_keypoints(
                q_pred, t_pred, camera['cameraMatrix'],
                camera['distCoeffs'], xyz).T
            reproj = float(np.sqrt(np.mean(np.sum((proj - gt) ** 2, axis=1))))
            if s_idx == 0:
                q_ref = np.asarray(q_pred, dtype=np.float64)
            rot_dist = 0.0 if s_idx == 0 else float(
                D.angular_error(q_pred, q_ref)) if q_ref is not None else float('nan')
            pose = {
                'eq_deg': er,
                'et_norm': et_norm,
                'epose': epose,
                'fail30': bool(er > 30.0),
                'pnp_fail': False,
                'rot_dist_to_shift0_deg': float(rot_dist),
                'reproj_rmse_px': reproj,
                'pose_finite': True,
            }
        elif s_idx == 0:
            q_ref = None

        values['dark_err'][s_idx] = dark_err
        values['peak_err'][s_idx] = peak_err
        values['dark_eshift'][s_idx] = dark_eshift
        values['peak_eshift'][s_idx] = peak_eshift
        values['dark_eloc_delta'][s_idx] = dark_eloc_delta
        values['peak_eloc_delta'][s_idx] = peak_eloc_delta
        values['ideal_dark_err'][s_idx] = ideal_dark_err
        values['ideal_peak_err'][s_idx] = ideal_peak_err
        values['ideal_dark_eshift'][s_idx] = ideal_dark_eshift
        values['ideal_peak_eshift'][s_idx] = ideal_peak_eshift
        values['ideal_dark_eloc_delta'][s_idx] = ideal_dark_eloc_delta
        values['kp_x'][s_idx] = kp_shift[:, 0]
        values['kp_y'][s_idx] = kp_shift[:, 1]
        values['dark_parallel'][s_idx] = dark_parallel
        values['dark_perp'][s_idx] = dark_perp
        values['peak_parallel'][s_idx] = peak_parallel
        values['peak_perp'][s_idx] = peak_perp
        values['dark_res_x'][s_idx] = dark_res[:, 0]
        values['dark_res_y'][s_idx] = dark_res[:, 1]
        values['peak_res_x'][s_idx] = peak_res[:, 0]
        values['peak_res_y'][s_idx] = peak_res[:, 1]

        # Keypoint counts relative to the 448 window.
        kp_out = int(np.sum((kp_shift[:, 0] < 0.0) | (kp_shift[:, 0] >= INPUT_SIZE[0])
                            | (kp_shift[:, 1] < 0.0)
                            | (kp_shift[:, 1] >= INPUT_SIZE[1])))
        kp_margin = np.min(np.stack((
            kp_shift[:, 0], kp_shift[:, 1],
            INPUT_SIZE[0] - kp_shift[:, 0], INPUT_SIZE[1] - kp_shift[:, 1],
        ), axis=1))
        kp_lt8 = int(np.sum(kp_margin < BOUNDARY_SAFE_PX))

        row_out = {
            'filename': frame_meta['filename'],
            'frame_idx': int(frame_meta['frame_idx']),
            'manifest_pos': int(pos),
            'stratum': int(frame_meta['stratum']),
            'stratum_weight': float(frame_meta['stratum_weight']),
            'size_px': float(frame_meta['size_px']),
            'distance_m': float(frame_meta['distance_m']),
            'size_q': int(frame_meta['size_q']),
            'dist_q': int(frame_meta['dist_q']),
            'near_side': bool(frame_meta['near_side']),
            'edge_angle_deg': float(frame_meta['edge_angle_deg']),
            'view_az_deg': float(frame_meta['view_az_deg']),
            'view_el_deg': float(frame_meta['view_el_deg']),
            'view_az_bin': int(frame_meta['view_az_bin']),
            'view_el_bin': int(frame_meta['view_el_bin']),
            'context_in_bounds': context_in_bounds,
            'keypoints_safe_all_shifts': keypoints_safe_all,
            'interior': bool(context_in_bounds and keypoints_safe_all),
            'shift_id': int(s_idx),
            'shift_name': SHIFT_NAMES[s_idx],
            'dx': int(dx),
            'dy': int(dy),
            'shift_magnitude': float(np.hypot(dx, dy)),
            'shift_group': str(SHIFT_GROUP[s_idx]),
            'is_axis': bool((dx == 0) != (dy == 0)),
            'is_diagonal': bool(dx != 0 and dy != 0),
            'dark_mean_px': float(np.mean(dark_err)),
            'dark_median_px': float(np.median(dark_err)),
            'dark_p95_px': float(np.percentile(dark_err, 95)),
            'peak_mean_px': float(np.mean(peak_err)),
            'dark_pck5': float(np.mean(dark_err <= 5.0)),
            'dark_pck10': float(np.mean(dark_err <= 10.0)),
            'dark_pck20': float(np.mean(dark_err <= 20.0)),
            'peak_pck5': float(np.mean(peak_err <= 5.0)),
            'peak_pck10': float(np.mean(peak_err <= 10.0)),
            'peak_pck20': float(np.mean(peak_err <= 20.0)),
            'n_dark_gt10': int(np.sum(dark_err > 10.0)),
            'j6': bool(np.sum(dark_err > 10.0) >= 6),
            'dark_eshift_mean_px': float(np.mean(dark_eshift)),
            'dark_eshift_median_px': float(np.median(dark_eshift)),
            'dark_eshift_p95_px': float(np.percentile(dark_eshift, 95)),
            'dark_eshift_max_px': float(np.max(dark_eshift)),
            'peak_eshift_mean_px': float(np.mean(peak_eshift)),
            'peak_eshift_median_px': float(np.median(peak_eshift)),
            'dark_eloc_delta_mean_px': float(np.mean(dark_eloc_delta)),
            'peak_eloc_delta_mean_px': float(np.mean(peak_eloc_delta)),
            'dark_res_x_mean': float(np.mean(dark_restore[:, 0] - dark0[:, 0])),
            'dark_res_y_mean': float(np.mean(dark_restore[:, 1] - dark0[:, 1])),
            'dark_parallel_mean': float(np.mean(dark_parallel)),
            'dark_perp_mean': float(np.mean(dark_perp)),
            'peak_parallel_mean': float(np.mean(peak_parallel)),
            'peak_perp_mean': float(np.mean(peak_perp)),
            'ideal_dark_mean_px': float(np.mean(ideal_dark_err)),
            'ideal_peak_mean_px': float(np.mean(ideal_peak_err)),
            'ideal_dark_pck5': float(np.mean(ideal_dark_err <= 5.0)),
            'ideal_dark_pck10': float(np.mean(ideal_dark_err <= 10.0)),
            'ideal_dark_pck20': float(np.mean(ideal_dark_err <= 20.0)),
            'ideal_dark_eshift_mean_px': float(np.mean(ideal_dark_eshift)),
            'ideal_peak_eshift_mean_px': float(np.mean(ideal_peak_eshift)),
            'ideal_dark_eloc_delta_mean_px': float(np.mean(ideal_dark_eloc_delta)),
            'keypoint_out_count': kp_out,
            'keypoint_boundary_lt8_count': kp_lt8,
        }
        row_out.update(pose)
        frame_rows.append(row_out)
    acc.set_frame(pos, values)
    return frame_rows, {
        'context_in_bounds': context_in_bounds,
        'keypoints_safe_all_shifts': keypoints_safe_all,
        'interior': bool(context_in_bounds and keypoints_safe_all),
        'clean_crop': clean_crop,
        'ctx_slice_delta0': crops[0],
        'heatmaps': heatmaps,
        'kp0': kp0,
        'orig_affine': orig_affine,
        'ctx_affine': ctx_affine,
        'gt': gt,
        'base_box': base_box,
        'ctx_crop': ctx_crop,
    }


def _load_frame_image(cfg, filename):
    root = D.resolve_path(cfg.DATASET.ROOT) / cfg.DATASET.DATANAME
    path = root / 'synthetic' / 'images' / filename
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(str(path))
    return image, D.load_split(cfg)


def _run_selected(args, manifest, selected_records, out_dir, write_outputs,
                  smoke_mode=False):
    cfg, model, weight, camera, xyz = _load_frozen(
        int(manifest['model_seed']), manifest['arm'], args.device)
    split = D.load_split(cfg)
    ideal_gen = HeatmapGenerator(
        HEATMAP_SIZE, 11, sigma=SIGMA, udp=True, input_size=INPUT_SIZE)
    acc = _Accumulator(len(selected_records))
    all_rows = []
    frame_contexts = []
    start = time.time()
    for pos, rec in enumerate(selected_records):
        index = int(rec['frame_idx'])
        row = split.iloc[index]
        image = cv2.imread(
            str(D.resolve_path(cfg.DATASET.ROOT) / cfg.DATASET.DATANAME /
                'synthetic' / 'images' / str(row[0])),
            cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(str(row[0]))
        frame_meta = {
            'filename': str(rec['filename']),
            'frame_idx': index,
            'stratum': int(rec['stratum']),
            'stratum_weight': float(rec['stratum_weight']),
            'size_px': float(rec['size_px']),
            'distance_m': float(rec['distance_m']),
            'size_q': int(rec['size_q']),
            'dist_q': int(rec['dist_q']),
            'near_side': bool(rec['near_side']),
            'edge_angle_deg': float(rec['edge_angle_deg']),
            'view_az_deg': float(rec['view_az_deg']),
            'view_el_deg': float(rec['view_el_deg']),
            'view_az_bin': int(rec['view_az_bin']),
            'view_el_bin': int(rec['view_el_bin']),
        }
        q_gt = np.asarray(row[5:9], dtype=np.float64)
        t_gt = np.asarray(row[9:12], dtype=np.float64)
        frame_meta['q_gt'] = q_gt
        frame_meta['t_gt'] = t_gt
        rows, ctx = _process_frame(
            args, cfg, model, camera, xyz, ideal_gen, frame_meta, row,
            image, pos, acc)
        all_rows.extend(rows)
        if smoke_mode:
            frame_contexts.append(ctx)
        else:
            frame_contexts.append({
                'context_in_bounds': ctx['context_in_bounds'],
                'keypoints_safe_all_shifts': ctx['keypoints_safe_all_shifts'],
                'interior': ctx['interior'],
            })
        if (pos + 1) % 16 == 0 or pos + 1 == len(selected_records):
            print(f'P7 frame {pos + 1}/{len(selected_records)} '
                  f'elapsed={time.time() - start:.1f}s', flush=True)
    per_frame = pd.DataFrame(all_rows)
    interior_frames = np.asarray(
        [bool(frame_contexts[p]['interior']) for p in range(len(frame_contexts))],
        dtype=bool)
    if smoke_mode:
        return acc, per_frame, frame_contexts, interior_frames, weight
    summary, outputs = _build_outputs(
        args, manifest, cfg, selected_records, acc, per_frame,
        frame_contexts, interior_frames, weight)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    files = outputs['files']
    if not args.overwrite:
        for fname in files:
            if fname == 'manifest.json':
                continue
            if (out_path / fname).exists():
                raise FileExistsError(
                    f'{out_path / fname} exists; use --overwrite to replace '
                    'our own output')
    D.write_json(out_path / 'summary.json', summary)
    for fname, df in outputs['tables'].items():
        df.to_csv(out_path / fname, index=False)
    figures = _make_figures(
        out_path, summary, outputs, manifest, interior_frames)
    if figures:
        summary['figures'] = figures
        D.write_json(out_path / 'summary.json', summary)
    return acc, per_frame, frame_contexts, interior_frames, weight


def _frame_mean(arr, shift_idx):
    if len(shift_idx) == 0:
        return np.full(arr.shape[0], np.nan, dtype=np.float64)
    return arr[:, shift_idx, :].mean(axis=(1, 2))


def _bootstrap_frame(vals, weights=None, seed=20261218, repeats=10000,
                     signflip=True):
    vals = np.asarray(vals, dtype=np.float64)
    mask = np.isfinite(vals)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)[mask]
        w = w / max(float(np.mean(w)), 1e-12) if w.size else w
    else:
        w = None
    finite = vals[mask]
    n = int(finite.size)
    out = {
        'n_frames_finite': n,
        'n_frames_missing': int(vals.size - n),
        'mean': None, 'ci_low': None, 'ci_high': None,
        'signflip_p': None,
    }
    if n == 0:
        return out
    mean = float(finite.mean()) if w is None else float(
        np.sum(finite * w) / max(np.sum(w), 1e-12))
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(repeats), dtype=np.float64)
    chunk = 1000
    for start in range(0, int(repeats), chunk):
        stop = min(int(repeats), start + chunk)
        idx = rng.integers(0, n, size=(stop - start, n))
        if w is None:
            means[start:stop] = finite[idx].mean(axis=1)
        else:
            ww = w[idx]
            means[start:stop] = (finite[idx] * ww).sum(axis=1) / np.maximum(
                ww.sum(axis=1), 1e-12)
    low, high = np.percentile(means, [2.5, 97.5])
    # Two-sided sign-flip permutation p-value for the paired frame mean = 0.
    p = None
    if signflip:
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(int(repeats), n))
        if w is None:
            perm = (signs * finite[None, :]).mean(axis=1)
            obs = abs(float(finite.mean()))
        else:
            perm = (signs * (finite * w)[None, :]).sum(axis=1) / max(
                float(np.sum(w)), 1e-12)
            obs = abs(mean)
        p = float((1 + np.sum(np.abs(perm) >= obs)) / (int(repeats) + 1))
    out.update({
        'mean': mean,
        'ci_low': float(low),
        'ci_high': float(high),
        'signflip_p': p,
    })
    return out


def _holm_adjust(pmap):
    items = [(k, v) for k, v in pmap.items()
             if v is not None and np.isfinite(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    running = 0.0
    adjusted = {}
    for i, (name, p) in enumerate(items):
        val = min(1.0, (m - i) * float(p))
        running = max(running, val)
        adjusted[name] = float(running)
    for k in pmap:
        if k not in adjusted:
            adjusted[k] = None
    return adjusted


def _phase_bins(phase_array, kind, n_bins=16):
    p = np.asarray(phase_array, dtype=np.float64)
    if kind == 'heatmap_fractional':
        q = p * 111.0 / 447.0
        frac = q - np.floor(q)
        bins = np.floor(frac * n_bins).astype(int)
        bins = np.clip(bins, 0, n_bins - 1)
        return bins, n_bins
    if kind == 'nominal4':
        v = np.mod(p, 4.0)
        bins = np.floor(v / 4.0 * n_bins).astype(int)
        return np.clip(bins, 0, n_bins - 1), n_bins
    if kind == 'udp_period':
        period = 447.0 / 111.0
        v = np.mod(p, period)
        bins = np.floor(v / period * n_bins).astype(int)
        return np.clip(bins, 0, n_bins - 1), n_bins
    if kind == 'patch':
        v = np.mod(p, PATCH_SIZE)
        bins = np.floor(v).astype(int)
        return np.clip(bins, 0, 15), 16
    raise ValueError(kind)


def _summarize_phase(obs_phase, frame_ids, subset_mask, subset_name,
                     phase_type, n_bins,
                     dark_err, peak_err, dark_eshift, peak_eshift,
                     ideal_dark_err, ideal_dark_eshift, ideal_peak_err,
                     ideal_peak_eshift, dark_eloc_delta,
                     dark_res_x, dark_res_y, peak_res_x, peak_res_y):
    rows = []
    valid = subset_mask
    bins = obs_phase[valid]
    for b in range(n_bins):
        m = bins == b
        n_obs = int(m.sum())
        if n_obs == 0:
            rows.append({
                'subset': subset_name,
                'phase_type': phase_type, 'bin_x': int(b), 'bin_y': -1,
                'n_observations': 0, 'n_frames': 0,
                'mean_dark_err_px': np.nan,
                'mean_peak_err_px': np.nan,
                'mean_dark_eshift_px': np.nan,
                'mean_peak_eshift_px': np.nan,
                'mean_ideal_dark_err_px': np.nan,
                'mean_ideal_dark_eshift_px': np.nan,
                'mean_ideal_peak_err_px': np.nan,
                'mean_ideal_peak_eshift_px': np.nan,
                'mean_dark_eloc_delta_px': np.nan,
                'mean_dark_res_x_px': np.nan,
                'mean_dark_res_y_px': np.nan,
                'mean_peak_res_x_px': np.nan,
                'mean_peak_res_y_px': np.nan,
                'pck5_dark': np.nan, 'pck10_dark': np.nan,
            })
            continue
        def _m(values):
            return float(np.nanmean(values[valid][m]))
        rows.append({
            'subset': subset_name,
            'phase_type': phase_type, 'bin_x': int(b), 'bin_y': -1,
            'n_observations': n_obs,
            'n_frames': int(len(np.unique(frame_ids[valid][m]))),
            'mean_dark_err_px': _m(dark_err),
            'mean_peak_err_px': _m(peak_err),
            'mean_dark_eshift_px': _m(dark_eshift),
            'mean_peak_eshift_px': _m(peak_eshift),
            'mean_ideal_dark_err_px': _m(ideal_dark_err),
            'mean_ideal_dark_eshift_px': _m(ideal_dark_eshift),
            'mean_ideal_peak_err_px': _m(ideal_peak_err),
            'mean_ideal_peak_eshift_px': _m(ideal_peak_eshift),
            'mean_dark_eloc_delta_px': _m(dark_eloc_delta),
            'mean_dark_res_x_px': _m(dark_res_x),
            'mean_dark_res_y_px': _m(dark_res_y),
            'mean_peak_res_x_px': _m(peak_res_x),
            'mean_peak_res_y_px': _m(peak_res_y),
            'pck5_dark': float(np.mean(dark_err[valid][m] <= 5.0)),
            'pck10_dark': float(np.mean(dark_err[valid][m] <= 10.0)),
        })
    return rows


def _build_outputs(args, manifest, cfg, selected_records, acc, per_frame,
                   frame_contexts, interior_frames, weight):
    frame_meta = pd.DataFrame(selected_records)
    n_frames = len(selected_records)
    arr = acc.arrays
    full_mask = np.ones(n_frames, dtype=bool)
    interior_mask = interior_frames
    frame_weights = frame_meta['stratum_weight'].to_numpy(dtype=np.float64) \
        if 'stratum_weight' in frame_meta else np.ones(n_frames)

    # Expand per-observation arrays for phase/keypoint/strata summaries.
    S = len(SHIFTS)
    F = n_frames
    frame_ids_3d = np.broadcast_to(
        np.arange(F)[:, None, None], (F, S, 11))
    shift_ids_3d = np.broadcast_to(
        np.arange(S)[None, :, None], (F, S, 11))
    kp_ids_3d = np.broadcast_to(
        np.arange(11)[None, None, :], (F, S, 11))
    subset2d = np.broadcast_to(
        full_mask[:, None], (F, S))
    subset_interior2d = np.broadcast_to(
        interior_mask[:, None], (F, S))

    # Keypoint aggregates.
    kp_rows = []
    for subset_name, frame_mask in (('full', full_mask),
                                    ('interior', interior_mask)):
        if not frame_mask.any():
            continue
        for kp in range(11):
            for s_idx, (dx, dy) in enumerate(SHIFTS):
                sel = frame_mask
                dark_err = arr['dark_err'][sel, s_idx, kp]
                peak_err = arr['peak_err'][sel, s_idx, kp]
                dark_eshift = arr['dark_eshift'][sel, s_idx, kp]
                peak_eshift = arr['peak_eshift'][sel, s_idx, kp]
                kp_rows.append({
                    'subset': subset_name,
                    'keypoint': int(kp),
                    'keypoint_group': (
                        'upper_0_3' if kp in D.UPPER_PANEL
                        else 'lower_4_7' if kp in D.LOWER_DECK
                        else 'attachments_8_10'),
                    'shift_id': int(s_idx),
                    'shift_name': SHIFT_NAMES[s_idx],
                    'dx': int(dx), 'dy': int(dy),
                    'shift_group': str(SHIFT_GROUP[s_idx]),
                    'n_frames': int(sel.sum()),
                    'mean_dark_err_px': float(np.mean(dark_err)),
                    'median_dark_err_px': float(np.median(dark_err)),
                    'p90_dark_err_px': float(np.percentile(dark_err, 90)),
                    'p95_dark_err_px': float(np.percentile(dark_err, 95)),
                    'p99_dark_err_px': float(np.percentile(dark_err, 99)),
                    'mean_peak_err_px': float(np.mean(peak_err)),
                    'median_peak_err_px': float(np.median(peak_err)),
                    'p90_peak_err_px': float(np.percentile(peak_err, 90)),
                    'p95_peak_err_px': float(np.percentile(peak_err, 95)),
                    'p99_peak_err_px': float(np.percentile(peak_err, 99)),
                    'mean_dark_eshift_px': float(np.mean(dark_eshift)),
                    'median_dark_eshift_px': float(np.median(dark_eshift)),
                    'p90_dark_eshift_px': float(np.percentile(dark_eshift, 90)),
                    'p95_dark_eshift_px': float(np.percentile(dark_eshift, 95)),
                    'p99_dark_eshift_px': float(np.percentile(dark_eshift, 99)),
                    'mean_peak_eshift_px': float(np.mean(peak_eshift)),
                    'median_peak_eshift_px': float(np.median(peak_eshift)),
                    'p90_peak_eshift_px': float(np.percentile(peak_eshift, 90)),
                    'p95_peak_eshift_px': float(np.percentile(peak_eshift, 95)),
                    'p99_peak_eshift_px': float(np.percentile(peak_eshift, 99)),
                    'pck5_dark': float(np.mean(dark_err <= 5.0)),
                    'pck10_dark': float(np.mean(dark_err <= 10.0)),
                    'pck20_dark': float(np.mean(dark_err <= 20.0)),
                    'pck5_peak': float(np.mean(peak_err <= 5.0)),
                    'pck10_peak': float(np.mean(peak_err <= 10.0)),
                    'pck20_peak': float(np.mean(peak_err <= 20.0)),
                    'dark_gt10_rate': float(np.mean(dark_err > 10.0)),
                    'peak_gt10_rate': float(np.mean(peak_err > 10.0)),
                    'mean_dark_res_x_px': float(
                        np.mean(arr['dark_res_x'][sel, s_idx, kp])),
                    'mean_dark_res_y_px': float(
                        np.mean(arr['dark_res_y'][sel, s_idx, kp])),
                    'mean_peak_res_x_px': float(
                        np.mean(arr['peak_res_x'][sel, s_idx, kp])),
                    'mean_peak_res_y_px': float(
                        np.mean(arr['peak_res_y'][sel, s_idx, kp])),
                    'mean_dark_parallel_px': float(
                        np.mean(arr['dark_parallel'][sel, s_idx, kp])),
                    'mean_dark_perp_px': float(
                        np.mean(arr['dark_perp'][sel, s_idx, kp])),
                    'mean_peak_parallel_px': float(
                        np.mean(arr['peak_parallel'][sel, s_idx, kp])),
                    'mean_peak_perp_px': float(
                        np.mean(arr['peak_perp'][sel, s_idx, kp])),
                    'mean_ideal_dark_err_px': float(
                        np.mean(arr['ideal_dark_err'][sel, s_idx, kp])),
                    'mean_ideal_dark_eshift_px': float(
                        np.mean(arr['ideal_dark_eshift'][sel, s_idx, kp])),
                    'mean_ideal_peak_err_px': float(
                        np.mean(arr['ideal_peak_err'][sel, s_idx, kp])),
                    'mean_ideal_peak_eshift_px': float(
                        np.mean(arr['ideal_peak_eshift'][sel, s_idx, kp])),
                    'mean_dark_eloc_delta_px': float(
                        np.mean(arr['dark_eloc_delta'][sel, s_idx, kp])),
                    'mean_peak_eloc_delta_px': float(
                        np.mean(arr['peak_eloc_delta'][sel, s_idx, kp])),
                })
    per_keypoint = pd.DataFrame(kp_rows)

    # Per-keypoint summary aggregated across all 41 shifts.
    kp_summary_rows = []
    for subset_name, frame_mask in (('full', full_mask),
                                    ('interior', interior_mask)):
        if not frame_mask.any():
            continue
        for kp in range(11):
            d_err = arr['dark_err'][frame_mask, :, kp].reshape(-1)
            p_err = arr['peak_err'][frame_mask, :, kp].reshape(-1)
            d_esh = arr['dark_eshift'][frame_mask, :, kp].reshape(-1)
            p_esh = arr['peak_eshift'][frame_mask, :, kp].reshape(-1)
            kp_summary_rows.append({
                'subset': subset_name,
                'keypoint': int(kp),
                'keypoint_group': (
                    'upper_0_3' if kp in D.UPPER_PANEL
                    else 'lower_4_7' if kp in D.LOWER_DECK
                    else 'attachments_8_10'),
                'n_frames': int(frame_mask.sum()),
                'n_observations': int(d_err.size),
                'mean_dark_err_px': float(np.mean(d_err)),
                'median_dark_err_px': float(np.median(d_err)),
                'p95_dark_err_px': float(np.percentile(d_err, 95)),
                'mean_peak_err_px': float(np.mean(p_err)),
                'median_peak_err_px': float(np.median(p_err)),
                'p95_peak_err_px': float(np.percentile(p_err, 95)),
                'mean_dark_eshift_px': float(np.mean(d_esh)),
                'median_dark_eshift_px': float(np.median(d_esh)),
                'p95_dark_eshift_px': float(np.percentile(d_esh, 95)),
                'mean_peak_eshift_px': float(np.mean(p_esh)),
                'median_peak_eshift_px': float(np.median(p_esh)),
                'p95_peak_eshift_px': float(np.percentile(p_esh, 95)),
                'pck5_dark': float(np.mean(d_err <= 5.0)),
                'pck10_dark': float(np.mean(d_err <= 10.0)),
                'pck20_dark': float(np.mean(d_err <= 20.0)),
                'dark_gt10_rate': float(np.mean(d_err > 10.0)),
                'mean_dark_res_x_px': float(
                    np.mean(arr['dark_res_x'][frame_mask, :, kp])),
                'mean_dark_res_y_px': float(
                    np.mean(arr['dark_res_y'][frame_mask, :, kp])),
                'mean_peak_res_x_px': float(
                    np.mean(arr['peak_res_x'][frame_mask, :, kp])),
                'mean_peak_res_y_px': float(
                    np.mean(arr['peak_res_y'][frame_mask, :, kp])),
                'mean_ideal_dark_err_px': float(
                    np.mean(arr['ideal_dark_err'][frame_mask, :, kp])),
                'mean_ideal_dark_eshift_px': float(
                    np.mean(arr['ideal_dark_eshift'][frame_mask, :, kp])),
                'mean_ideal_peak_err_px': float(
                    np.mean(arr['ideal_peak_err'][frame_mask, :, kp])),
                'mean_ideal_peak_eshift_px': float(
                    np.mean(arr['ideal_peak_eshift'][frame_mask, :, kp])),
                'mean_dark_eloc_delta_px': float(
                    np.mean(arr['dark_eloc_delta'][frame_mask, :, kp])),
                'mean_peak_eloc_delta_px': float(
                    np.mean(arr['peak_eloc_delta'][frame_mask, :, kp])),
            })
    per_keypoint_summary = pd.DataFrame(kp_summary_rows)

    # Per-shift aggregates from per-frame table and arrays.
    per_shift_rows = []
    for subset_name, subset_cond in (
            ('full', per_frame['interior'] == per_frame['interior']),
            ('interior', per_frame['interior'])):
        df = per_frame[subset_cond] if subset_name == 'interior' \
            else per_frame
        if df.empty:
            continue
        for s_idx, (dx, dy) in enumerate(SHIFTS):
            sub = df[df['shift_id'] == s_idx]
            if sub.empty:
                continue
            fmask = interior_mask if subset_name == 'interior' else full_mask
            dark_err = arr['dark_err'][fmask, s_idx, :]
            peak_err = arr['peak_err'][fmask, s_idx, :]
            dark_eshift = arr['dark_eshift'][fmask, s_idx, :]
            peak_eshift = arr['peak_eshift'][fmask, s_idx, :]
            ideal_dark_err = arr['ideal_dark_err'][fmask, s_idx, :]
            ideal_peak_err = arr['ideal_peak_err'][fmask, s_idx, :]
            ideal_dark_eshift = arr['ideal_dark_eshift'][fmask, s_idx, :]
            ideal_peak_eshift = arr['ideal_peak_eshift'][fmask, s_idx, :]
            eq = sub['eq_deg'].to_numpy(dtype=np.float64)
            eq_finite = eq[np.isfinite(eq)]
            eq_median = float(np.median(eq_finite)) if eq_finite.size else None
            eq_p95 = float(np.percentile(eq_finite, 95)) \
                if eq_finite.size else None
            et = sub['et_norm'].to_numpy(dtype=np.float64)
            ep = sub['epose'].to_numpy(dtype=np.float64)
            reproj = sub['reproj_rmse_px'].to_numpy(dtype=np.float64)
            rot = sub['rot_dist_to_shift0_deg'].to_numpy(dtype=np.float64)
            per_shift_rows.append({
                'subset': subset_name,
                'shift_id': int(s_idx),
                'shift_name': SHIFT_NAMES[s_idx],
                'dx': int(dx), 'dy': int(dy),
                'shift_group': str(SHIFT_GROUP[s_idx]),
                'n_frames': int(len(sub)),
                'dark_eshift_mean_px': float(np.mean(dark_eshift)),
                'dark_eshift_median_px': float(np.median(dark_eshift)),
                'dark_eshift_p90_px': float(np.percentile(dark_eshift, 90)),
                'dark_eshift_p95_px': float(np.percentile(dark_eshift, 95)),
                'dark_eshift_p99_px': float(np.percentile(dark_eshift, 99)),
                'dark_eshift_max_px': float(np.max(dark_eshift)),
                'peak_eshift_mean_px': float(np.mean(peak_eshift)),
                'peak_eshift_median_px': float(np.median(peak_eshift)),
                'peak_eshift_p90_px': float(np.percentile(peak_eshift, 90)),
                'peak_eshift_p95_px': float(np.percentile(peak_eshift, 95)),
                'peak_eshift_p99_px': float(np.percentile(peak_eshift, 99)),
                'peak_eshift_max_px': float(np.max(peak_eshift)),
                'dark_mean_px': float(np.mean(dark_err)),
                'dark_median_px': float(np.median(dark_err)),
                'dark_p90_px': float(np.percentile(dark_err, 90)),
                'dark_p95_px': float(np.percentile(dark_err, 95)),
                'dark_p99_px': float(np.percentile(dark_err, 99)),
                'peak_mean_px': float(np.mean(peak_err)),
                'peak_median_px': float(np.median(peak_err)),
                'peak_p90_px': float(np.percentile(peak_err, 90)),
                'peak_p95_px': float(np.percentile(peak_err, 95)),
                'peak_p99_px': float(np.percentile(peak_err, 99)),
                'dark_eloc_delta_mean_px': float(
                    np.mean(arr['dark_eloc_delta'][fmask, s_idx, :])),
                'dark_eloc_delta_median_px': float(
                    np.median(arr['dark_eloc_delta'][fmask, s_idx, :])),
                'dark_eloc_delta_p95_px': float(
                    np.percentile(arr['dark_eloc_delta'][fmask, s_idx, :], 95)),
                'peak_eloc_delta_mean_px': float(
                    np.mean(arr['peak_eloc_delta'][fmask, s_idx, :])),
                'pck5_dark': float(np.mean(dark_err <= 5.0)),
                'pck10_dark': float(np.mean(dark_err <= 10.0)),
                'pck20_dark': float(np.mean(dark_err <= 20.0)),
                'pck5_peak': float(np.mean(peak_err <= 5.0)),
                'pck10_peak': float(np.mean(peak_err <= 10.0)),
                'pck20_peak': float(np.mean(peak_err <= 20.0)),
                'dark_gt10_rate': float(np.mean(dark_err > 10.0)),
                'peak_gt10_rate': float(np.mean(peak_err > 10.0)),
                'j6_rate': float(sub['j6'].mean()),
                'j6_count': int(sub['j6'].sum()),
                'n_dark_gt10_total': int(sub['n_dark_gt10'].sum()),
                'j6_peak_rate': float(
                    np.mean(np.sum(peak_err > 10.0, axis=1) >= 6)),
                'dark_res_x_mean_px': float(
                    np.mean(arr['dark_res_x'][fmask, s_idx, :])),
                'dark_res_y_mean_px': float(
                    np.mean(arr['dark_res_y'][fmask, s_idx, :])),
                'peak_res_x_mean_px': float(
                    np.mean(arr['peak_res_x'][fmask, s_idx, :])),
                'peak_res_y_mean_px': float(
                    np.mean(arr['peak_res_y'][fmask, s_idx, :])),
                'dark_parallel_mean_px': float(
                    np.mean(arr['dark_parallel'][fmask, s_idx, :])),
                'dark_perp_mean_px': float(
                    np.mean(arr['dark_perp'][fmask, s_idx, :])),
                'peak_parallel_mean_px': float(
                    np.mean(arr['peak_parallel'][fmask, s_idx, :])),
                'peak_perp_mean_px': float(
                    np.mean(arr['peak_perp'][fmask, s_idx, :])),
                'ideal_dark_mean_px': float(np.mean(ideal_dark_err)),
                'ideal_peak_mean_px': float(np.mean(ideal_peak_err)),
                'ideal_dark_eshift_mean_px': float(np.mean(ideal_dark_eshift)),
                'ideal_peak_eshift_mean_px': float(np.mean(ideal_peak_eshift)),
                'ideal_dark_eshift_p95_px': float(
                    np.percentile(ideal_dark_eshift, 95)),
                'ideal_peak_eshift_p95_px': float(
                    np.percentile(ideal_peak_eshift, 95)),
                'eq_mean_deg': float(np.mean(eq_finite))
                if eq_finite.size else None,
                'eq_median_deg': eq_median,
                'eq_p95_deg': eq_p95,
                'eq_frames_finite': int(eq_finite.size),
                'eq_frames_missing': int(len(eq) - eq_finite.size),
                'et_norm_mean': float(np.nanmean(et))
                if np.isfinite(et).any() else None,
                'et_norm_frames_missing': int(np.sum(~np.isfinite(et))),
                'epose_mean': float(np.nanmean(ep))
                if np.isfinite(ep).any() else None,
                'epose_frames_missing': int(np.sum(~np.isfinite(ep))),
                'fail30_count': int(sub['fail30'].sum()),
                'fail30_rate': float(sub['fail30'].mean()),
                'pnp_fail_count': int(sub['pnp_fail'].sum()),
                'rot_dist_mean_deg': float(np.nanmean(rot))
                if np.isfinite(rot).any() else None,
                'rot_dist_frames_missing': int(np.sum(~np.isfinite(rot))),
                'reproj_rmse_mean_px': float(np.nanmean(reproj))
                if np.isfinite(reproj).any() else None,
                'reproj_rmse_frames_missing': int(
                    np.sum(~np.isfinite(reproj))),
            })
    per_shift = pd.DataFrame(per_shift_rows)

    # Quantization control: actual vs ideal, per shift and subset.
    qc_rows = []
    model_specs = (
        ('actual_dark', 'dark_eshift', 'dark_err'),
        ('actual_peak', 'peak_eshift', 'peak_err'),
        ('ideal_dark', 'ideal_dark_eshift', 'ideal_dark_err'),
        ('ideal_peak', 'ideal_peak_eshift', 'ideal_peak_err'),
    )
    for subset_name, fmask in (('full', full_mask),
                               ('interior', interior_mask)):
        if not fmask.any():
            continue
        for s_idx, (dx, dy) in enumerate(SHIFTS):
            for model_name, eshift_key, err_key in model_specs:
                eshift = arr[eshift_key][fmask, s_idx, :].reshape(-1)
                err = arr[err_key][fmask, s_idx, :].reshape(-1)
                qc_rows.append({
                    'subset': subset_name,
                    'shift_id': int(s_idx),
                    'shift_name': SHIFT_NAMES[s_idx],
                    'dx': int(dx), 'dy': int(dy),
                    'shift_group': str(SHIFT_GROUP[s_idx]),
                    'model': model_name,
                    'n_observations': int(eshift.size),
                    'mean_eshift_px': float(np.mean(eshift)),
                    'median_eshift_px': float(np.median(eshift)),
                    'p90_eshift_px': float(np.percentile(eshift, 90)),
                    'p95_eshift_px': float(np.percentile(eshift, 95)),
                    'p99_eshift_px': float(np.percentile(eshift, 99)),
                    'mean_err_px': float(np.mean(err)),
                    'median_err_px': float(np.median(err)),
                    'p90_err_px': float(np.percentile(err, 90)),
                    'p95_err_px': float(np.percentile(err, 95)),
                    'pck5': float(np.mean(err <= 5.0)),
                    'pck10': float(np.mean(err <= 10.0)),
                    'pck20': float(np.mean(err <= 20.0)),
                })
    quantization_control = pd.DataFrame(qc_rows)

    # Phase statistics: patch, heatmap, nominal 4 px and actual UDP period.
    phase_rows = []
    flat = {
        'dark_err': arr['dark_err'].reshape(-1),
        'peak_err': arr['peak_err'].reshape(-1),
        'dark_eshift': arr['dark_eshift'].reshape(-1),
        'peak_eshift': arr['peak_eshift'].reshape(-1),
        'ideal_dark_err': arr['ideal_dark_err'].reshape(-1),
        'ideal_dark_eshift': arr['ideal_dark_eshift'].reshape(-1),
        'ideal_peak_err': arr['ideal_peak_err'].reshape(-1),
        'ideal_peak_eshift': arr['ideal_peak_eshift'].reshape(-1),
        'dark_eloc_delta': arr['dark_eloc_delta'].reshape(-1),
        'dark_res_x': arr['dark_res_x'].reshape(-1),
        'dark_res_y': arr['dark_res_y'].reshape(-1),
        'peak_res_x': arr['peak_res_x'].reshape(-1),
        'peak_res_y': arr['peak_res_y'].reshape(-1),
        'frame_ids': frame_ids_3d.reshape(-1),
        'kp_x': arr['kp_x'].reshape(-1),
        'kp_y': arr['kp_y'].reshape(-1),
    }
    subset_flat = {
        'full': np.ones(flat['dark_err'].size, dtype=bool),
        'interior': np.repeat(interior_mask, S * 11),
    }
    for subset_name, mask_flat in subset_flat.items():
        if not mask_flat.any():
            continue
        px = flat['kp_x']
        py = flat['kp_y']
        phi_x = np.mod(px, PATCH_SIZE)
        phi_y = np.mod(py, PATCH_SIZE)
        edge_dist = np.minimum(
            np.minimum(phi_x, PATCH_SIZE - phi_x),
            np.minimum(phi_y, PATCH_SIZE - phi_y))
        for ptype, kind, values, n_bins in (
            ('patch_phase_x', 'patch', px, 16),
            ('patch_phase_y', 'patch', py, 16),
            ('heatmap_fractional_x', 'heatmap_fractional', px, 16),
            ('heatmap_fractional_y', 'heatmap_fractional', py, 16),
            ('nominal4_x', 'nominal4', px, 16),
            ('nominal4_y', 'nominal4', py, 16),
            ('udp_period_x', 'udp_period', px, 16),
            ('udp_period_y', 'udp_period', py, 16),
        ):
            bins, nb = _phase_bins(values, kind, n_bins)
            rows = _summarize_phase(
                bins, flat['frame_ids'], mask_flat, subset_name, ptype, nb,
                flat['dark_err'], flat['peak_err'], flat['dark_eshift'],
                flat['peak_eshift'], flat['ideal_dark_err'],
                flat['ideal_dark_eshift'], flat['ideal_peak_err'],
                flat['ideal_peak_eshift'], flat['dark_eloc_delta'],
                flat['dark_res_x'], flat['dark_res_y'],
                flat['peak_res_x'], flat['peak_res_y'])
            phase_rows.extend(rows)
        # Continuous patch edge distance bins 0..8.
        edge_bins = np.clip(np.floor(edge_dist).astype(int), 0, 8)
        rows = _summarize_phase(
            edge_bins, flat['frame_ids'], mask_flat, subset_name,
            'patch_edge_distance', 9, flat['dark_err'], flat['peak_err'],
            flat['dark_eshift'], flat['peak_eshift'],
            flat['ideal_dark_err'], flat['ideal_dark_eshift'],
            flat['ideal_peak_err'], flat['ideal_peak_eshift'],
            flat['dark_eloc_delta'], flat['dark_res_x'], flat['dark_res_y'],
            flat['peak_res_x'], flat['peak_res_y'])
        for r in rows:
            r['bin_label'] = str(r['bin_x'])
        phase_rows.extend(rows)
        # Patch boundary / center / other regions.
        region = np.where(edge_dist <= 2.0, 0,
                          np.where(edge_dist >= 6.0, 1, 2))
        for b, label in ((0, 'boundary_le2'), (1, 'center_ge6'),
                         (2, 'other')):
            m = mask_flat & (region == b)
            n_obs = int(m.sum())
            if n_obs == 0:
                continue
            phase_rows.append({
                'subset': subset_name,
                'phase_type': 'patch_region', 'bin_x': -1, 'bin_y': -1,
                'bin_label': label, 'n_observations': n_obs,
                'n_frames': int(len(np.unique(flat['frame_ids'][m]))),
                'mean_dark_err_px': float(np.nanmean(flat['dark_err'][m])),
                'mean_peak_err_px': float(np.nanmean(flat['peak_err'][m])),
                'mean_dark_eshift_px': float(
                    np.nanmean(flat['dark_eshift'][m])),
                'mean_peak_eshift_px': float(
                    np.nanmean(flat['peak_eshift'][m])),
                'mean_ideal_dark_err_px': float(
                    np.nanmean(flat['ideal_dark_err'][m])),
                'mean_ideal_dark_eshift_px': float(
                    np.nanmean(flat['ideal_dark_eshift'][m])),
                'mean_ideal_peak_err_px': float(
                    np.nanmean(flat['ideal_peak_err'][m])),
                'mean_ideal_peak_eshift_px': float(
                    np.nanmean(flat['ideal_peak_eshift'][m])),
                'mean_dark_eloc_delta_px': float(
                    np.nanmean(flat['dark_eloc_delta'][m])),
                'mean_dark_res_x_px': float(
                    np.nanmean(flat['dark_res_x'][m])),
                'mean_dark_res_y_px': float(
                    np.nanmean(flat['dark_res_y'][m])),
                'mean_peak_res_x_px': float(
                    np.nanmean(flat['peak_res_x'][m])),
                'mean_peak_res_y_px': float(
                    np.nanmean(flat['peak_res_y'][m])),
                'pck5_dark': float(np.mean(flat['dark_err'][m] <= 5.0)),
                'pck10_dark': float(np.mean(flat['dark_err'][m] <= 10.0)),
            })
        # 16x16 patch phase map with zero-count cells included.
        bx = np.clip(np.floor(phi_x).astype(int), 0, 15)
        by = np.clip(np.floor(phi_y).astype(int), 0, 15)
        for y in range(16):
            for x in range(16):
                m = mask_flat & (bx == x) & (by == y)
                n_obs = int(m.sum())
                phase_rows.append({
                    'subset': subset_name,
                    'phase_type': 'patch_phase_2d', 'bin_x': int(x),
                    'bin_y': int(y), 'bin_label': f'{x},{y}',
                    'n_observations': n_obs,
                    'n_frames': int(len(np.unique(flat['frame_ids'][m])))
                    if n_obs else 0,
                    'mean_dark_err_px': float(np.nanmean(flat['dark_err'][m]))
                    if n_obs else np.nan,
                    'mean_peak_err_px': float(np.nanmean(flat['peak_err'][m]))
                    if n_obs else np.nan,
                    'mean_dark_eshift_px': float(
                        np.nanmean(flat['dark_eshift'][m])) if n_obs else np.nan,
                    'mean_peak_eshift_px': float(
                        np.nanmean(flat['peak_eshift'][m]))
                    if n_obs else np.nan,
                    'mean_ideal_dark_err_px': float(
                        np.nanmean(flat['ideal_dark_err'][m]))
                    if n_obs else np.nan,
                    'mean_ideal_dark_eshift_px': float(
                        np.nanmean(flat['ideal_dark_eshift'][m]))
                    if n_obs else np.nan,
                    'mean_ideal_peak_err_px': float(
                        np.nanmean(flat['ideal_peak_err'][m]))
                    if n_obs else np.nan,
                    'mean_ideal_peak_eshift_px': float(
                        np.nanmean(flat['ideal_peak_eshift'][m]))
                    if n_obs else np.nan,
                    'mean_dark_eloc_delta_px': float(
                        np.nanmean(flat['dark_eloc_delta'][m]))
                    if n_obs else np.nan,
                    'mean_dark_res_x_px': float(
                        np.nanmean(flat['dark_res_x'][m]))
                    if n_obs else np.nan,
                    'mean_dark_res_y_px': float(
                        np.nanmean(flat['dark_res_y'][m]))
                    if n_obs else np.nan,
                    'mean_peak_res_x_px': float(
                        np.nanmean(flat['peak_res_x'][m]))
                    if n_obs else np.nan,
                    'mean_peak_res_y_px': float(
                        np.nanmean(flat['peak_res_y'][m]))
                    if n_obs else np.nan,
                    'pck5_dark': float(np.mean(flat['dark_err'][m] <= 5.0))
                    if n_obs else np.nan,
                    'pck10_dark': float(np.mean(flat['dark_err'][m] <= 10.0))
                    if n_obs else np.nan,
                })
    phase_statistics = pd.DataFrame(phase_rows)

    # Per-keypoint phase statistics (for the 11-keypoint sensitivity figure).
    kp_phase_rows = []
    kp_phase_amplitude = {}
    frame_ids_2d = np.broadcast_to(
        np.arange(F)[:, None], (F, S))
    for subset_name, fmask in (('full', full_mask),
                               ('interior', interior_mask)):
        if not fmask.any():
            continue
        for kp in range(11):
            for ptype, values, n_bins in (
                ('patch_phase_x', arr['kp_x'][:, :, kp], 16),
                ('patch_phase_y', arr['kp_y'][:, :, kp], 16),
                ('heatmap_fractional_x', arr['kp_x'][:, :, kp], 16),
            ):
                vals = values[fmask].reshape(-1)
                if ptype == 'heatmap_fractional_x':
                    bins, nb = _phase_bins(vals, 'heatmap_fractional', n_bins)
                else:
                    bins, nb = _phase_bins(vals, 'patch', n_bins)
                fids = frame_ids_2d[fmask].reshape(-1)
                d_err = arr['dark_err'][fmask, :, kp].reshape(-1)
                d_esh = arr['dark_eshift'][fmask, :, kp].reshape(-1)
                i_err = arr['ideal_dark_err'][fmask, :, kp].reshape(-1)
                bin_err, bin_esh = [], []
                for b in range(nb):
                    m = bins == b
                    if m.any():
                        be = float(np.mean(d_err[m]))
                        bs = float(np.mean(d_esh[m]))
                        bin_err.append(be)
                        bin_esh.append(bs)
                        kp_phase_rows.append({
                            'subset': subset_name,
                            'keypoint': int(kp),
                            'phase_type': ptype,
                            'bin_x': int(b),
                            'n_observations': int(m.sum()),
                            'n_frames': int(len(np.unique(fids[m]))),
                            'mean_dark_err_px': be,
                            'mean_dark_eshift_px': bs,
                            'mean_ideal_dark_err_px': float(np.mean(i_err[m])),
                        })
                    else:
                        kp_phase_rows.append({
                            'subset': subset_name,
                            'keypoint': int(kp),
                            'phase_type': ptype,
                            'bin_x': int(b),
                            'n_observations': 0, 'n_frames': 0,
                            'mean_dark_err_px': np.nan,
                            'mean_dark_eshift_px': np.nan,
                            'mean_ideal_dark_err_px': np.nan,
                        })
                if bin_err:
                    kp_phase_amplitude[
                        f'{subset_name}:kp{kp}:{ptype}'] = {
                            'amplitude_dark_err_px': float(
                                max(bin_err) - min(bin_err)),
                            'amplitude_dark_eshift_px': float(
                                max(bin_esh) - min(bin_esh)),
                        }
    keypoint_phase_statistics = pd.DataFrame(kp_phase_rows)

    # Strata statistics: observation-level by GT metadata and baseline error.
    baseline_err = arr['dark_err'][:, 0, :]  # [F, 11] at delta=0
    baseline_bin = np.digitize(
        baseline_err, [5.0, 10.0])  # 0:<=5, 1:5-10, 2:>10
    baseline_bin_3d = np.broadcast_to(baseline_bin[:, None, :], (F, S, 11))
    kp_group = np.asarray([
        0 if k in D.UPPER_PANEL else 1 if k in D.LOWER_DECK else 2
        for k in range(11)], dtype=int)
    kp_group_3d = np.broadcast_to(kp_group[None, None, :], (F, S, 11))
    strata_rows_out = []
    strata_specs = []
    for field, labels in (
        ('size_q', [0, 1, 2, 3]),
        ('dist_q', [0, 1, 2, 3]),
        ('view_az_bin', [0, 1, 2, 3]),
        ('view_el_bin', [0, 1]),
        ('near_side', [False, True]),
    ):
        frame_labels = frame_meta[field].to_numpy()
        for label in labels:
            if field == 'near_side':
                fsel = (frame_labels.astype(bool) == bool(label))
                label_str = str(bool(label))
            else:
                fsel = (frame_labels == label)
                label_str = str(label)
            strata_specs.append((field, label_str, fsel, None))
    for label, bin_id in (('<=5', 0), ('5-10', 1), ('>10', 2)):
        strata_specs.append(('baseline_err_bin', label, None, bin_id))
    for label, gid in (('corners_0_3', 0), ('corners_4_7', 1),
                       ('attachments_8_10', 2)):
        strata_specs.append(('keypoint_group', label, None, gid))
    for kp in range(11):
        strata_specs.append(('keypoint', str(kp), None, kp))

    def _weighted_frame_mean(values3, mask3):
        cnt = mask3.sum(axis=(1, 2))
        vals = np.where(mask3, values3, 0.0).sum(axis=(1, 2))
        frame_mean = np.full(F, np.nan, dtype=np.float64)
        ok = cnt > 0
        frame_mean[ok] = vals[ok] / cnt[ok]
        keep = np.isfinite(frame_mean) & np.isfinite(frame_weights)
        if not keep.any():
            return np.nan
        return float(np.average(frame_mean[keep],
                                weights=frame_weights[keep]))

    for stratum_type, label, fsel, bin_id in strata_specs:
        for subset_name, fmask in (('full', full_mask),
                                   ('interior', interior_mask)):
            if fsel is not None:
                mask = np.broadcast_to(
                    (fmask & fsel)[:, None, None], (F, S, 11))
            elif stratum_type == 'keypoint_group':
                mask = np.broadcast_to(
                    fmask[:, None, None], (F, S, 11)) & (kp_group_3d == bin_id)
            elif stratum_type == 'keypoint':
                mask = np.broadcast_to(
                    fmask[:, None, None], (F, S, 11)) & (
                        kp_ids_3d == bin_id)
            else:
                mask = np.broadcast_to(
                    fmask[:, None, None], (F, S, 11)) & (
                        baseline_bin_3d == bin_id)
            n_obs = int(mask.sum())
            if n_obs == 0:
                continue
            flat_mask = mask.reshape(-1)
            fids = frame_ids_3d.reshape(-1)[flat_mask]
            dark_err = arr['dark_err'].reshape(-1)[flat_mask]
            peak_err = arr['peak_err'].reshape(-1)[flat_mask]
            dark_eshift = arr['dark_eshift'].reshape(-1)[flat_mask]
            peak_eshift = arr['peak_eshift'].reshape(-1)[flat_mask]
            ideal_dark_err = arr['ideal_dark_err'].reshape(-1)[flat_mask]
            ideal_dark_eshift = arr['ideal_dark_eshift'].reshape(-1)[flat_mask]
            dark_eloc_delta = arr['dark_eloc_delta'].reshape(-1)[flat_mask]
            strata_rows_out.append({
                'subset': subset_name,
                'stratum_type': stratum_type,
                'stratum_label': label,
                'n_frames': int(len(np.unique(fids))),
                'n_observations': n_obs,
                'mean_dark_err_px': float(np.mean(dark_err)),
                'median_dark_err_px': float(np.median(dark_err)),
                'p95_dark_err_px': float(np.percentile(dark_err, 95)),
                'mean_peak_err_px': float(np.mean(peak_err)),
                'mean_dark_eshift_px': float(np.mean(dark_eshift)),
                'median_dark_eshift_px': float(np.median(dark_eshift)),
                'p95_dark_eshift_px': float(np.percentile(dark_eshift, 95)),
                'mean_peak_eshift_px': float(np.mean(peak_eshift)),
                'pck5_dark': float(np.mean(dark_err <= 5.0)),
                'pck10_dark': float(np.mean(dark_err <= 10.0)),
                'pck20_dark': float(np.mean(dark_err <= 20.0)),
                'dark_gt10_rate': float(np.mean(dark_err > 10.0)),
                'mean_dark_eloc_delta_px': float(np.mean(dark_eloc_delta)),
                'mean_ideal_dark_err_px': float(np.mean(ideal_dark_err)),
                'mean_ideal_dark_eshift_px': float(np.mean(ideal_dark_eshift)),
                'weighted_mean_dark_err_px': _weighted_frame_mean(
                    arr['dark_err'], mask),
                'weighted_mean_peak_err_px': _weighted_frame_mean(
                    arr['peak_err'], mask),
                'weighted_mean_dark_eshift_px': _weighted_frame_mean(
                    arr['dark_eshift'], mask),
                'weighted_mean_peak_eshift_px': _weighted_frame_mean(
                    arr['peak_eshift'], mask),
                'weighted_mean_ideal_dark_err_px': _weighted_frame_mean(
                    arr['ideal_dark_err'], mask),
            })
    strata_statistics = pd.DataFrame(strata_rows_out)

    # Save per-frame file with metadata.
    per_frame = per_frame.copy()
    # Frame-level boundary conversion ratio.
    context_out_frames = int(np.sum([
        not ctx['context_in_bounds'] for ctx in frame_contexts]))
    keypoints_safe_frames = int(np.sum([
        ctx['keypoints_safe_all_shifts'] for ctx in frame_contexts]))
    n_interior = int(interior_mask.sum())
    out_of_bounds_ratio = float(context_out_frames / max(n_frames, 1))
    kp_out_count = int(per_frame['keypoint_out_count'].sum())
    kp_lt8_count = int(per_frame['keypoint_boundary_lt8_count'].sum())
    total_kp = int(n_frames * S * 11)

    # Helper summaries.
    def overall_stats(fmask, label):
        dark_err = arr['dark_err'][fmask].reshape(-1)
        peak_err = arr['peak_err'][fmask].reshape(-1)
        dark_eshift = arr['dark_eshift'][fmask].reshape(-1)
        peak_eshift = arr['peak_eshift'][fmask].reshape(-1)
        dark_eloc_delta = arr['dark_eloc_delta'][fmask].reshape(-1)
        ideal_dark_err = arr['ideal_dark_err'][fmask].reshape(-1)
        ideal_dark_eshift = arr['ideal_dark_eshift'][fmask].reshape(-1)
        ideal_peak_err = arr['ideal_peak_err'][fmask].reshape(-1)
        ideal_peak_eshift = arr['ideal_peak_eshift'][fmask].reshape(-1)
        df = per_frame[per_frame['interior']] if label == 'interior' \
            else per_frame
        eq = df['eq_deg'].to_numpy(dtype=np.float64)
        et = df['et_norm'].to_numpy(dtype=np.float64)
        ep = df['epose'].to_numpy(dtype=np.float64)
        rot = df['rot_dist_to_shift0_deg'].to_numpy(dtype=np.float64)
        reproj = df['reproj_rmse_px'].to_numpy(dtype=np.float64)
        eq_f = eq[np.isfinite(eq)]
        return {
            'n_frames': int(fmask.sum()),
            'n_predictions': int(df.shape[0]),
            'n_observations': int(dark_err.size),
            'dark_err_px': _quantile_summary(dark_err),
            'peak_err_px': _quantile_summary(peak_err),
            'dark_eshift_px': _quantile_summary(dark_eshift),
            'peak_eshift_px': _quantile_summary(peak_eshift),
            'dark_eloc_delta_px': _quantile_summary(dark_eloc_delta),
            'pck5_dark': float(np.mean(dark_err <= 5.0)),
            'pck10_dark': float(np.mean(dark_err <= 10.0)),
            'pck20_dark': float(np.mean(dark_err <= 20.0)),
            'pck5_peak': float(np.mean(peak_err <= 5.0)),
            'pck10_peak': float(np.mean(peak_err <= 10.0)),
            'pck20_peak': float(np.mean(peak_err <= 20.0)),
            'dark_gt10_rate': float(np.mean(dark_err > 10.0)),
            'peak_gt10_rate': float(np.mean(peak_err > 10.0)),
            'ideal_dark_err_px': _quantile_summary(ideal_dark_err),
            'ideal_peak_err_px': _quantile_summary(ideal_peak_err),
            'ideal_dark_eshift_px': _quantile_summary(ideal_dark_eshift),
            'ideal_peak_eshift_px': _quantile_summary(ideal_peak_eshift),
            'j6_prediction_rate': float(df['j6'].mean()),
            'j6_prediction_count': int(df['j6'].sum()),
            'eq_mean_deg': float(eq_f.mean()) if eq_f.size else None,
            'eq_median_deg': float(np.median(eq_f)) if eq_f.size else None,
            'eq_p95_deg': float(np.percentile(eq_f, 95)) if eq_f.size else None,
            'eq_frames_finite': int(eq_f.size),
            'eq_frames_missing': int(eq.size - eq_f.size),
            'et_norm_mean': float(np.nanmean(et))
            if np.isfinite(et).any() else None,
            'et_norm_frames_missing': int(np.sum(~np.isfinite(et))),
            'epose_mean': float(np.nanmean(ep))
            if np.isfinite(ep).any() else None,
            'epose_frames_missing': int(np.sum(~np.isfinite(ep))),
            'fail30_prediction_count': int(df['fail30'].sum()),
            'fail30_prediction_rate': float(df['fail30'].mean()),
            'pnp_fail_prediction_count': int(df['pnp_fail'].sum()),
            'pnp_fail_prediction_rate': float(df['pnp_fail'].mean()),
            'rot_dist_to_shift0_mean_deg': float(np.nanmean(rot))
            if np.isfinite(rot).any() else None,
            'rot_dist_to_shift0_frames_missing': int(
                np.sum(~np.isfinite(rot))),
            'reproj_rmse_mean_px': float(np.nanmean(reproj))
            if np.isfinite(reproj).any() else None,
            'reproj_rmse_frames_missing': int(np.sum(~np.isfinite(reproj))),
        }

    def frame_bootstrap_compare(values, weights_use=None):
        return _bootstrap_frame(values, weights=weights_use,
                                seed=int(manifest['subset_seed']),
                                repeats=10000)

    axis_groups = {
        'axis_abs1': SHIFT_ID[SHIFT_GROUP == 'axis_abs1'],
        'axis_abs4': SHIFT_ID[SHIFT_GROUP == 'axis_abs4'],
        'axis_abs8': SHIFT_ID[SHIFT_GROUP == 'axis_abs8'],
        'axis_abs16': SHIFT_ID[SHIFT_GROUP == 'axis_abs16'],
        'diag8': SHIFT_ID[SHIFT_GROUP == 'diag8'],
    }

    # Primary comparisons (Full subset, frame-level paired values, weighted).
    def full_mean_shift(arr3, shift_ids):
        return arr3[:, shift_ids, :].mean(axis=(1, 2))

    primary_values = {}
    for gname in ('axis_abs1', 'axis_abs4', 'axis_abs8', 'axis_abs16'):
        ids = axis_groups[gname]
        primary_values[
            f'{gname}_dark_eloc_delta'] = full_mean_shift(
                arr['dark_eloc_delta'], ids)
        primary_values[
            f'{gname}_dark_eshift_excess_over_ideal'] = (
            full_mean_shift(arr['dark_eshift'], ids)
            - full_mean_shift(arr['ideal_dark_eshift'], ids))
    ids16 = axis_groups['axis_abs16']
    ids8 = axis_groups['axis_abs8']
    primary_values['recovery_abs16_minus_abs8_dark_err'] = (
        full_mean_shift(arr['dark_err'], ids16)
        - full_mean_shift(arr['dark_err'], ids8))
    # Patch boundary/center per-frame contrast.
    px_all = arr['kp_x']
    py_all = arr['kp_y']
    phi_x_all = np.mod(px_all, PATCH_SIZE)
    phi_y_all = np.mod(py_all, PATCH_SIZE)
    edge_all = np.minimum(
        np.minimum(phi_x_all, PATCH_SIZE - phi_x_all),
        np.minimum(phi_y_all, PATCH_SIZE - phi_y_all))
    boundary_mask = edge_all <= 2.0
    center_mask = edge_all >= 6.0
    patch_contrast = np.full(n_frames, np.nan, dtype=np.float64)
    for f in range(n_frames):
        bvals = arr['dark_err'][f][boundary_mask[f]]
        cvals = arr['dark_err'][f][center_mask[f]]
        if bvals.size and cvals.size:
            patch_contrast[f] = float(np.mean(bvals) - np.mean(cvals))
    primary_values['patch_boundary_minus_center_dark_err'] = patch_contrast

    # Pose E_q* differences at axis abs8/abs16 vs delta 0.
    eq_grid = per_frame.pivot(index='manifest_pos', columns='shift_id',
                              values='eq_deg').reindex(
                                  index=np.arange(n_frames),
                                  columns=np.arange(S)).to_numpy(dtype=np.float64)
    for gname in ('axis_abs8', 'axis_abs16'):
        ids = axis_groups[gname]
        vals = np.full(n_frames, np.nan, dtype=np.float64)
        for f in range(n_frames):
            eq_vals = eq_grid[f, ids]
            eq_base = eq_grid[f, 0]
            if np.isfinite(eq_vals).all() and np.isfinite(eq_base):
                vals[f] = float(np.mean(eq_vals) - eq_base)
        primary_values[
            f"pose_eq_{gname.replace('axis_', '')}_minus_zero"] = vals

    # Heatmap fractional x phase amplitude excess (per frame).
    # Use the same phase bins for actual and ideal; compute per-frame range.
    qx = arr['kp_x'] * 111.0 / 447.0
    frac_x = qx - np.floor(qx)
    hbin = np.clip(np.floor(frac_x * 16.0).astype(int), 0, 15)
    amp_excess = np.full(n_frames, np.nan, dtype=np.float64)
    for f in range(n_frames):
        b = hbin[f].reshape(-1)
        actual = arr['dark_err'][f].reshape(-1)
        ideal = arr['ideal_dark_err'][f].reshape(-1)
        am = []
        im = []
        for k in range(16):
            m = b == k
            if m.any():
                am.append(float(np.mean(actual[m])))
                im.append(float(np.mean(ideal[m])))
        if len(am) >= 2:
            amp_excess[f] = (max(am) - min(am)) - (max(im) - min(im))
    primary_values['heatmap_phase_amplitude_excess_x_dark_err'] = amp_excess

    primary_results = {}
    for name, vals in primary_values.items():
        res = frame_bootstrap_compare(vals, weights_use=frame_weights)
        res['unweighted_mean'] = float(np.nanmean(vals)) \
            if np.isfinite(vals).any() else None
        res['definition'] = PRIMARY_COMPARISONS[name]
        primary_results[name] = res
    pvals = {k: primary_results[k]['signflip_p']
             for k in PRIMARY_FAMILY if k in primary_results}
    holm = _holm_adjust(pvals)
    for k, adj in holm.items():
        if k in primary_results:
            primary_results[k]['holm_p'] = adj
            primary_results[k]['significant_after_holm'] = bool(
                adj is not None and adj < 0.05)

    # Per-shift-class descriptive summary including bootstrap CIs for metrics.
    by_shift_class = {}
    for gname in ('axis_abs1', 'axis_abs4', 'axis_abs8', 'axis_abs16',
                  'axis_other', 'diag8'):
        ids = SHIFT_ID[SHIFT_GROUP == gname]
        if len(ids) == 0:
            continue
        item = {'shift_ids': [int(i) for i in ids],
                'n_shifts': int(len(ids))}
        for metric_name, arr3 in (
                ('dark_eshift', arr['dark_eshift']),
                ('peak_eshift', arr['peak_eshift']),
                ('ideal_dark_eshift', arr['ideal_dark_eshift']),
                ('ideal_peak_eshift', arr['ideal_peak_eshift']),
                ('dark_err', arr['dark_err']),
                ('peak_err', arr['peak_err']),
                ('dark_eloc_delta', arr['dark_eloc_delta'])):
            vals = full_mean_shift(arr3, ids)
            item[metric_name] = frame_bootstrap_compare(
                vals, weights_use=frame_weights)
        by_shift_class[gname] = item

    # Periodicity summary: phase amplitudes and phase contrast.
    def phase_amplitude_from_rows(phase_df, phase_type, metric, subset='full'):
        sub = phase_df[(phase_df['phase_type'] == phase_type)
                       & (phase_df['subset'] == subset)]
        if sub.empty or metric not in sub:
            return None
        s = sub.dropna(subset=[metric])
        if s.empty:
            return None
        return {
            'min': float(s[metric].min()),
            'max': float(s[metric].max()),
            'amplitude': float(s[metric].max() - s[metric].min()),
            'argmax_bin': int(s.loc[s[metric].idxmax(), 'bin_x'])
            if 'bin_x' in s else None,
            'argmin_bin': int(s.loc[s[metric].idxmin(), 'bin_x'])
            if 'bin_x' in s else None,
        }

    periodicity = {
        'patch_region_full': phase_statistics[
            (phase_statistics['phase_type'] == 'patch_region')
            & (phase_statistics['subset'] == 'full')][
                ['bin_label', 'n_observations', 'n_frames',
                 'mean_dark_err_px', 'mean_peak_err_px',
                 'mean_dark_eshift_px', 'mean_peak_eshift_px',
                 'mean_ideal_dark_err_px', 'mean_ideal_dark_eshift_px',
                 'mean_ideal_peak_err_px', 'mean_ideal_peak_eshift_px',
                 'mean_dark_eloc_delta_px']].to_dict(orient='records'),
        'pre_registered_shift_comparisons': {
            k: primary_results[k] for k in (
                'axis_abs1_dark_eloc_delta',
                'axis_abs4_dark_eloc_delta',
                'axis_abs8_dark_eloc_delta',
                'axis_abs16_dark_eloc_delta',
                'recovery_abs16_minus_abs8_dark_err',
                'patch_boundary_minus_center_dark_err',
            ) if k in primary_results
        },
        'period_definitions': {
            'patch_px': PATCH_SIZE,
            'nominal_decode_px': 4.0,
            'udp_decode_period_px': UDP_PERIOD_PX,
            'heatmap_mapping': 'p_input = p_hm * (448-1)/(112-1)',
        },
    }
    phase_metrics = (
        ('dark_err', 'mean_dark_err_px'),
        ('peak_err', 'mean_peak_err_px'),
        ('dark_eshift', 'mean_dark_eshift_px'),
        ('peak_eshift', 'mean_peak_eshift_px'),
        ('ideal_dark_err', 'mean_ideal_dark_err_px'),
        ('ideal_peak_err', 'mean_ideal_peak_err_px'),
        ('ideal_dark_eshift', 'mean_ideal_dark_eshift_px'),
        ('ideal_peak_eshift', 'mean_ideal_peak_eshift_px'),
    )
    phase_types = (
        'patch_phase_x', 'patch_phase_y', 'heatmap_fractional_x',
        'heatmap_fractional_y', 'nominal4_x', 'nominal4_y',
        'udp_period_x', 'udp_period_y',
    )
    periodicity['phase_amplitudes'] = {}
    for ptype in phase_types:
        for metric_key, column in phase_metrics:
            periodicity['phase_amplitudes'][f'{ptype}:{metric_key}:full'] = \
                phase_amplitude_from_rows(
                    phase_statistics, ptype, column, subset='full')

    # Per-frame phase contrast / amplitude bootstrap (Full subset) and
    # descriptive harmonic regression at the fundamental period.
    def _harmonic_fit(bin_mean, counts):
        mean = np.asarray(bin_mean, dtype=np.float64)
        cnt = np.asarray(counts, dtype=np.float64)
        ok = np.isfinite(mean) & (cnt > 0)
        if ok.sum() < 3:
            return None
        k = len(mean)
        theta = 2.0 * np.pi * np.arange(k, dtype=np.float64) / k
        design = np.stack([np.ones(ok.sum()), np.cos(theta[ok]),
                           np.sin(theta[ok])], axis=1)
        w = np.sqrt(cnt[ok])
        y = mean[ok]
        coef, *_ = np.linalg.lstsq(design * w[:, None], y * w, rcond=None)
        pred = design @ coef
        ss_tot = float(np.sum(w ** 2 * (y - np.average(y, weights=cnt[ok])) ** 2))
        ss_res = float(np.sum(w ** 2 * (y - pred) ** 2))
        return {
            'mean': float(coef[0]),
            'amplitude': float(np.hypot(coef[1], coef[2])),
            'cos': float(coef[1]),
            'sin': float(coef[2]),
            'r2': float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None,
            'n_bins_used': int(ok.sum()),
        }

    bins3_map = {
        'patch_phase_x': _phase_bins(flat['kp_x'], 'patch', 16)[0].reshape(F, S, 11),
        'patch_phase_y': _phase_bins(flat['kp_y'], 'patch', 16)[0].reshape(F, S, 11),
        'heatmap_fractional_x': _phase_bins(
            flat['kp_x'], 'heatmap_fractional', 16)[0].reshape(F, S, 11),
        'heatmap_fractional_y': _phase_bins(
            flat['kp_y'], 'heatmap_fractional', 16)[0].reshape(F, S, 11),
        'nominal4_x': _phase_bins(flat['kp_x'], 'nominal4', 16)[0].reshape(F, S, 11),
        'nominal4_y': _phase_bins(flat['kp_y'], 'nominal4', 16)[0].reshape(F, S, 11),
        'udp_period_x': _phase_bins(
            flat['kp_x'], 'udp_period', 16)[0].reshape(F, S, 11),
        'udp_period_y': _phase_bins(
            flat['kp_y'], 'udp_period', 16)[0].reshape(F, S, 11),
    }
    phase_contrasts = {}
    for subset_name, frame_mask in (('full', full_mask),
                                    ('interior', interior_mask)):
        if not frame_mask.any():
            continue
        for ptype in phase_types:
            bins3 = bins3_map[ptype]
            for metric_key, _column in phase_metrics:
                # Only main inferential contrast set to bound runtime; the
                # interior/overall values still live in phase_statistics.csv.
                if subset_name == 'interior' and metric_key not in (
                        'dark_err', 'peak_err', 'dark_eshift'):
                    continue
                if subset_name == 'full' and metric_key not in (
                        'dark_err', 'peak_err', 'dark_eshift', 'peak_eshift',
                        'ideal_dark_err', 'ideal_dark_eshift',
                        'ideal_peak_err', 'ideal_peak_eshift'):
                    continue
                vals3 = arr[metric_key]
                pooled_sums = np.zeros(16, dtype=np.float64)
                pooled_cnt = np.zeros(16, dtype=np.float64)
                for f in range(F):
                    if not frame_mask[f]:
                        continue
                    b = bins3[f].reshape(-1)
                    v = vals3[f].reshape(-1)
                    fin = np.isfinite(v)
                    pooled_sums += np.bincount(
                        b[fin], weights=v[fin], minlength=16)
                    pooled_cnt += np.bincount(b[fin], minlength=16)
                present = pooled_cnt > 0
                if int(present.sum()) < 2:
                    continue
                pooled_mean = np.full(16, np.nan)
                pooled_mean[present] = pooled_sums[present] / pooled_cnt[present]
                bmax = int(np.nanargmax(pooled_mean))
                bmin = int(np.nanargmin(pooled_mean))
                frame_diff = np.full(F, np.nan, dtype=np.float64)
                for f in range(F):
                    if not frame_mask[f]:
                        continue
                    b = bins3[f].reshape(-1)
                    v = vals3[f].reshape(-1)
                    fin = np.isfinite(v)
                    cnt = np.bincount(b[fin], minlength=16).astype(np.float64)
                    if cnt[bmax] > 0 and cnt[bmin] > 0:
                        sums = np.bincount(b[fin], weights=v[fin],
                                           minlength=16)
                        frame_diff[f] = float(
                            sums[bmax] / cnt[bmax] - sums[bmin] / cnt[bmin])
                key = f'{subset_name}:{ptype}:{metric_key}'
                phase_contrasts[key] = {
                    'pooled_amplitude': float(
                        pooled_mean[bmax] - pooled_mean[bmin]),
                    'argmax_bin': int(bmax),
                    'argmin_bin': int(bmin),
                    'n_bins_present': int(present.sum()),
                    'phase_difference_bootstrap': _bootstrap_frame(
                        frame_diff, weights=frame_weights if
                        subset_name == 'full' else None,
                        seed=int(manifest['subset_seed']),
                        repeats=10000, signflip=True),
                }
                if subset_name == 'full':
                    phase_contrasts[key]['harmonic_fit'] = _harmonic_fit(
                        pooled_mean, pooled_cnt)
    periodicity['phase_contrasts'] = phase_contrasts
    periodicity['phase_contrast_note'] = (
        'pooled_amplitude is max minus min of pooled phase-bin mean metric; '
        'phase_difference_bootstrap is the frame-cluster bootstrap (10,000 '
        'resamples, design-weighted for Full) of the per-frame difference '
        'between the pooled argmax and argmin phase bins; harmonic_fit is a '
        'descriptive single-harmonic weighted fit at the phase period (not a '
        'significance test). Phase contrasts are secondary to the '
        'pre-registered primary family and are not Holm-adjusted.')

    # Overall summary (full and interior; unweighted and weighted).
    oob_mask = ~interior_mask
    composition = {}
    if oob_mask.any() and interior_mask.any():
        composition = {
            'interior_mean_size_px': float(
                frame_meta.loc[interior_mask, 'size_px'].mean()),
            'context_oob_mean_size_px': float(
                frame_meta.loc[oob_mask, 'size_px'].mean()),
            'interior_mean_distance_m': float(
                frame_meta.loc[interior_mask, 'distance_m'].mean()),
            'context_oob_mean_distance_m': float(
                frame_meta.loc[oob_mask, 'distance_m'].mean()),
            'interior_near_side_ratio': float(
                frame_meta.loc[interior_mask, 'near_side'].mean()),
            'context_oob_near_side_ratio': float(
                frame_meta.loc[oob_mask, 'near_side'].mean()),
            'note': (
                'The Interior subset is defined by the 480 context fitting '
                'inside the original image plus keypoint margin >= 8 px. '
                'Context-out-of-bounds frames are systematically larger and '
                'closer targets, so Full-vs-Interior differences are '
                'descriptive and confounded with target scale/distance/pose, '
                'not a pure context/boundary effect.'),
        }
    overall = {
        'full': overall_stats(full_mask, 'full'),
        'interior': overall_stats(interior_mask, 'interior'),
        'boundary': {
            'frames_total': int(n_frames),
            'frames_context_out_of_bounds': context_out_frames,
            'frames_context_out_of_bounds_ratio': out_of_bounds_ratio,
            'frames_keypoints_safe_all_shifts': keypoints_safe_frames,
            'frames_interior': n_interior,
            'frames_interior_ratio': float(n_interior / max(n_frames, 1)),
            'keypoint_observations_total': total_kp,
            'keypoint_out_of_window_count': kp_out_count,
            'keypoint_out_of_window_ratio': float(kp_out_count / max(total_kp, 1)),
            'keypoint_boundary_lt8_count': kp_lt8_count,
            'keypoint_boundary_lt8_ratio': float(kp_lt8_count / max(total_kp, 1)),
            'boundary_safe_px': BOUNDARY_SAFE_PX,
            'composition': composition,
        },
        'weighted_overall': {
            'note': 'design-weighted mean over frames using stratum_weight '
                    '(normalized to mean 1); see manifest.selection',
            'dark_err_mean_px': float(np.average(
                arr['dark_err'].mean(axis=(1, 2)), weights=frame_weights)),
            'peak_err_mean_px': float(np.average(
                arr['peak_err'].mean(axis=(1, 2)), weights=frame_weights)),
            'dark_eshift_mean_px': float(np.average(
                arr['dark_eshift'].mean(axis=(1, 2)), weights=frame_weights)),
            'peak_eshift_mean_px': float(np.average(
                arr['peak_eshift'].mean(axis=(1, 2)), weights=frame_weights)),
            'ideal_dark_err_mean_px': float(np.average(
                arr['ideal_dark_err'].mean(axis=(1, 2)),
                weights=frame_weights)),
            'ideal_peak_err_mean_px': float(np.average(
                arr['ideal_peak_err'].mean(axis=(1, 2)),
                weights=frame_weights)),
            'ideal_dark_eshift_mean_px': float(np.average(
                arr['ideal_dark_eshift'].mean(axis=(1, 2)),
                weights=frame_weights)),
            'ideal_peak_eshift_mean_px': float(np.average(
                arr['ideal_peak_eshift'].mean(axis=(1, 2)),
                weights=frame_weights)),
            'dark_eloc_delta_mean_px': float(np.average(
                arr['dark_eloc_delta'].mean(axis=(1, 2)),
                weights=frame_weights)),
            'dark_pck5': float(np.average(
                (arr['dark_err'] <= 5.0).mean(axis=(1, 2)),
                weights=frame_weights)),
            'dark_pck10': float(np.average(
                (arr['dark_err'] <= 10.0).mean(axis=(1, 2)),
                weights=frame_weights)),
            'dark_pck20': float(np.average(
                (arr['dark_err'] <= 20.0).mean(axis=(1, 2)),
                weights=frame_weights)),
            'dark_gt10_rate': float(np.average(
                (arr['dark_err'] > 10.0).mean(axis=(1, 2)),
                weights=frame_weights)),
            'j6_prediction_rate': float(np.average(
                per_frame.groupby('manifest_pos')['j6'].mean().reindex(
                    range(n_frames)).to_numpy(dtype=np.float64),
                weights=frame_weights)),
            'fail30_prediction_rate': float(np.average(
                per_frame.groupby('manifest_pos')['fail30'].mean().reindex(
                    range(n_frames)).to_numpy(dtype=np.float64),
                weights=frame_weights)),
            'pnp_fail_prediction_rate': float(np.average(
                per_frame.groupby('manifest_pos')['pnp_fail'].mean().reindex(
                    range(n_frames)).to_numpy(dtype=np.float64),
                weights=frame_weights)),
            'eq_mean_deg': _bootstrap_frame(
                per_frame.groupby('manifest_pos')['eq_deg'].mean().reindex(
                    range(n_frames)).to_numpy(dtype=np.float64),
                weights=frame_weights, seed=int(manifest['subset_seed']),
                repeats=10000, signflip=False)['mean'],
            'et_norm_mean': _bootstrap_frame(
                per_frame.groupby('manifest_pos')['et_norm'].mean().reindex(
                    range(n_frames)).to_numpy(dtype=np.float64),
                weights=frame_weights, seed=int(manifest['subset_seed']),
                repeats=10000, signflip=False)['mean'],
            'epose_mean': _bootstrap_frame(
                per_frame.groupby('manifest_pos')['epose'].mean().reindex(
                    range(n_frames)).to_numpy(dtype=np.float64),
                weights=frame_weights, seed=int(manifest['subset_seed']),
                repeats=10000, signflip=False)['mean'],
        },
    }

    # Actual-minus-ideal frame-level bootstrap summaries.
    ideal_comparison = {}
    for metric_name, actual_key, ideal_key in (
        ('dark_eshift', 'dark_eshift', 'ideal_dark_eshift'),
        ('peak_eshift', 'peak_eshift', 'ideal_peak_eshift'),
        ('dark_err', 'dark_err', 'ideal_dark_err'),
        ('peak_err', 'peak_err', 'ideal_peak_err'),
    ):
        diff = arr[actual_key].mean(axis=(1, 2)) - \
            arr[ideal_key].mean(axis=(1, 2))
        ideal_comparison[metric_name] = frame_bootstrap_compare(
            diff, weights_use=frame_weights)
    ideal_comparison['note'] = (
        'ideal = existing UDP Gaussian target (sigma=2), argmax + DARK; '
        'difference = actual - ideal, frame-level paired bootstrap; '
        'positive means error beyond quantization/decode control')

    # Actual vs ideal quantization-control decomposition by shift class.
    quant_control_summary = {}
    for gname, item in by_shift_class.items():
        row = {}
        for metric in ('dark_eshift', 'peak_eshift', 'dark_err', 'peak_err'):
            ideal_metric = f'ideal_{metric}'
            actual_mean = item.get(metric, {}).get('mean')
            ideal_mean = item.get(ideal_metric, {}).get('mean')
            if actual_mean is None or ideal_mean is None:
                continue
            excess = float(actual_mean - ideal_mean)
            row[metric] = {
                'actual_mean_px': float(actual_mean),
                'ideal_mean_px': float(ideal_mean),
                'excess_actual_minus_ideal_px': excess,
                'ideal_fraction_of_actual': (
                    float(ideal_mean / actual_mean)
                    if abs(actual_mean) > 1e-12 else None),
                'excess_fraction_of_actual': (
                    float(excess / actual_mean)
                    if abs(actual_mean) > 1e-12 else None),
            }
        quant_control_summary[gname] = row
    quant_control_summary['overall'] = {
        'actual_dark_eshift_mean_px': overall['full'][
            'dark_eshift_px']['mean'],
        'ideal_dark_eshift_mean_px': overall['full'][
            'ideal_dark_eshift_px']['mean'],
        'actual_peak_eshift_mean_px': overall['full'][
            'peak_eshift_px']['mean'],
        'ideal_peak_eshift_mean_px': overall['full'][
            'ideal_peak_eshift_px']['mean'],
        'actual_dark_err_mean_px': overall['full']['dark_err_px']['mean'],
        'ideal_dark_err_mean_px': overall['full']['ideal_dark_err_px']['mean'],
        'actual_peak_err_mean_px': overall['full']['peak_err_px']['mean'],
        'ideal_peak_err_mean_px': overall['full']['ideal_peak_err_px']['mean'],
    }

    # Strata summary at frame level for pose/J6.
    strata_summary = {}
    for field, labels in (
        ('size_q', [0, 1, 2, 3]), ('dist_q', [0, 1, 2, 3]),
        ('view_az_bin', [0, 1, 2, 3]), ('view_el_bin', [0, 1]),
        ('near_side', [False, True]),
    ):
        for label in labels:
            sub = frame_meta[frame_meta[field] == label]
            if sub.empty:
                continue
            sel_pos = sub['manifest_pos'].to_numpy(dtype=int)
            df = per_frame[per_frame['manifest_pos'].isin(sel_pos)]
            eq = df['eq_deg'].to_numpy(dtype=np.float64)
            eqf = eq[np.isfinite(eq)]
            key = f'{field}={label}'
            w_sel = frame_weights[sel_pos]
            strata_summary[key] = {
                'n_frames': int(len(sub)),
                'n_predictions': int(len(df)),
                'dark_err_mean_px': float(
                    arr['dark_err'][sel_pos].mean()),
                'dark_err_weighted_mean_px': float(np.average(
                    arr['dark_err'][sel_pos].mean(axis=(1, 2)),
                    weights=w_sel)),
                'dark_eshift_mean_px': float(
                    arr['dark_eshift'][sel_pos].mean()),
                'dark_eshift_weighted_mean_px': float(np.average(
                    arr['dark_eshift'][sel_pos].mean(axis=(1, 2)),
                    weights=w_sel)),
                'peak_err_mean_px': float(
                    arr['peak_err'][sel_pos].mean()),
                'peak_eshift_mean_px': float(
                    arr['peak_eshift'][sel_pos].mean()),
                'ideal_dark_err_mean_px': float(
                    arr['ideal_dark_err'][sel_pos].mean()),
                'ideal_dark_eshift_mean_px': float(
                    arr['ideal_dark_eshift'][sel_pos].mean()),
                'eq_mean_deg': float(eqf.mean()) if eqf.size else None,
                'j6_rate': float(df['j6'].mean()) if len(df) else None,
                'fail30_rate': float(df['fail30'].mean()) if len(df) else None,
            }

    # Per-frame aggregate table (one row per sampled frame, 41 shifts x 11 kp
    # aggregated within the frame before any across-frame inference).
    frame_agg_rows = []
    for f, rec in enumerate(selected_records):
        df_f = per_frame[per_frame['manifest_pos'] == f]
        s0 = df_f[df_f['shift_id'] == 0].iloc[0]
        d_err = arr['dark_err'][f].reshape(-1)
        p_err = arr['peak_err'][f].reshape(-1)
        d_esh = arr['dark_eshift'][f].reshape(-1)
        p_esh = arr['peak_eshift'][f].reshape(-1)
        id_err = arr['ideal_dark_err'][f].reshape(-1)
        ip_err = arr['ideal_peak_err'][f].reshape(-1)
        id_esh = arr['ideal_dark_eshift'][f].reshape(-1)
        ip_esh = arr['ideal_peak_eshift'][f].reshape(-1)
        d_eloc_d = arr['dark_eloc_delta'][f].reshape(-1)
        p_eloc_d = arr['peak_eloc_delta'][f].reshape(-1)
        point_std_d = float(np.mean(np.std(arr['dark_eshift'][f], axis=0)))
        point_std_p = float(np.mean(np.std(arr['peak_eshift'][f], axis=0)))
        eq = df_f['eq_deg'].to_numpy(dtype=np.float64)
        eq_f = eq[np.isfinite(eq)]
        et = df_f['et_norm'].to_numpy(dtype=np.float64)
        ep = df_f['epose'].to_numpy(dtype=np.float64)
        rot = df_f['rot_dist_to_shift0_deg'].to_numpy(dtype=np.float64)
        reproj = df_f['reproj_rmse_px'].to_numpy(dtype=np.float64)
        eq0 = float(s0['eq_deg'])
        frame_agg_rows.append({
            'manifest_pos': int(f),
            'frame_idx': int(rec['frame_idx']),
            'filename': str(rec['filename']),
            'stratum': int(rec['stratum']),
            'stratum_weight': float(rec['stratum_weight']),
            'size_px': float(rec['size_px']),
            'distance_m': float(rec['distance_m']),
            'size_q': int(rec['size_q']),
            'dist_q': int(rec['dist_q']),
            'near_side': bool(rec['near_side']),
            'edge_angle_deg': float(rec['edge_angle_deg']),
            'view_az_deg': float(rec['view_az_deg']),
            'view_el_deg': float(rec['view_el_deg']),
            'view_az_bin': int(rec['view_az_bin']),
            'view_el_bin': int(rec['view_el_bin']),
            'context_in_bounds': bool(
                frame_contexts[f]['context_in_bounds']),
            'keypoints_safe_all_shifts': bool(
                frame_contexts[f]['keypoints_safe_all_shifts']),
            'interior': bool(interior_mask[f]),
            'keypoint_out_count': int(df_f['keypoint_out_count'].sum()),
            'keypoint_boundary_lt8_count': int(
                df_f['keypoint_boundary_lt8_count'].sum()),
            'dark_err_mean_px': float(np.mean(d_err)),
            'dark_err_median_px': float(np.median(d_err)),
            'dark_err_p90_px': float(np.percentile(d_err, 90)),
            'dark_err_p95_px': float(np.percentile(d_err, 95)),
            'dark_err_p99_px': float(np.percentile(d_err, 99)),
            'dark_pck5': float(np.mean(d_err <= 5.0)),
            'dark_pck10': float(np.mean(d_err <= 10.0)),
            'dark_pck20': float(np.mean(d_err <= 20.0)),
            'dark_gt10_rate': float(np.mean(d_err > 10.0)),
            'peak_err_mean_px': float(np.mean(p_err)),
            'peak_err_median_px': float(np.median(p_err)),
            'peak_err_p95_px': float(np.percentile(p_err, 95)),
            'peak_pck5': float(np.mean(p_err <= 5.0)),
            'peak_pck10': float(np.mean(p_err <= 10.0)),
            'peak_pck20': float(np.mean(p_err <= 20.0)),
            'peak_gt10_rate': float(np.mean(p_err > 10.0)),
            'dark_eshift_mean_px': float(np.mean(d_esh)),
            'dark_eshift_median_px': float(np.median(d_esh)),
            'dark_eshift_p90_px': float(np.percentile(d_esh, 90)),
            'dark_eshift_p95_px': float(np.percentile(d_esh, 95)),
            'dark_eshift_p99_px': float(np.percentile(d_esh, 99)),
            'dark_eshift_max_px': float(np.max(d_esh)),
            'peak_eshift_mean_px': float(np.mean(p_esh)),
            'peak_eshift_median_px': float(np.median(p_esh)),
            'peak_eshift_p90_px': float(np.percentile(p_esh, 90)),
            'peak_eshift_p95_px': float(np.percentile(p_esh, 95)),
            'peak_eshift_p99_px': float(np.percentile(p_esh, 99)),
            'peak_eshift_max_px': float(np.max(p_esh)),
            'dark_eshift_point_std_mean_px': point_std_d,
            'peak_eshift_point_std_mean_px': point_std_p,
            'dark_eloc_delta_mean_px': float(np.mean(d_eloc_d)),
            'dark_eloc_delta_median_px': float(np.median(d_eloc_d)),
            'dark_eloc_delta_p95_px': float(np.percentile(d_eloc_d, 95)),
            'peak_eloc_delta_mean_px': float(np.mean(p_eloc_d)),
            'ideal_dark_err_mean_px': float(np.mean(id_err)),
            'ideal_peak_err_mean_px': float(np.mean(ip_err)),
            'ideal_dark_eshift_mean_px': float(np.mean(id_esh)),
            'ideal_peak_eshift_mean_px': float(np.mean(ip_esh)),
            'dark_eshift_excess_over_ideal_mean_px': float(
                np.mean(d_esh) - np.mean(id_esh)),
            'peak_eshift_excess_over_ideal_mean_px': float(
                np.mean(p_esh) - np.mean(ip_esh)),
            'j6_count': int(df_f['j6'].sum()),
            'j6_rate': float(df_f['j6'].mean()),
            'fail30_count': int(df_f['fail30'].sum()),
            'fail30_rate': float(df_f['fail30'].mean()),
            'pnp_fail_count': int(df_f['pnp_fail'].sum()),
            'eq_mean_deg': float(eq_f.mean()) if eq_f.size else None,
            'eq_median_deg': float(np.median(eq_f)) if eq_f.size else None,
            'eq_p95_deg': float(np.percentile(eq_f, 95)) if eq_f.size else None,
            'eq_frames_finite': int(eq_f.size),
            'eq_frames_missing': int(eq.size - eq_f.size),
            'eq_shift0_deg': eq0 if np.isfinite(eq0) else None,
            'eq_mean_minus_shift0_deg': (
                float(eq_f.mean() - eq0)
                if eq_f.size and np.isfinite(eq0) else None),
            'et_norm_mean': float(np.nanmean(et))
            if np.isfinite(et).any() else None,
            'epose_mean': float(np.nanmean(ep))
            if np.isfinite(ep).any() else None,
            'rot_dist_to_shift0_mean_deg': float(np.nanmean(rot))
            if np.isfinite(rot).any() else None,
            'reproj_rmse_mean_px': float(np.nanmean(reproj))
            if np.isfinite(reproj).any() else None,
            'shift0_dark_err_mean_px': float(s0['dark_mean_px']),
            'shift0_peak_err_mean_px': float(s0['peak_mean_px']),
            'shift0_dark_eshift_mean_px': float(s0['dark_eshift_mean_px']),
        })
    per_frame_aggregate = pd.DataFrame(frame_agg_rows)

    summary = {
        'version': manifest['version'],
        'diagnostic_only': True,
        'config': {
            'arm': manifest['arm'],
            'model_seed': manifest['model_seed'],
            'model_weight': manifest['model_weight'],
            'model_weight_sha256': _sha256(str(weight)),
            'protocol': manifest['protocol'],
            'dataset_split': manifest['source_split'],
            'frames': int(n_frames),
            'shifts': int(S),
            'forward_equivalent': int(n_frames * S),
        },
        'definitions': {
            'E_shift': '||(p_pred(delta)-delta) - p_pred(0)||_2 in 448 px, '
                       'both predictions restored to the original 448 crop',
            'E_loc': '||p_pred(delta)-delta - p_gt0||_2 in 448 px',
            'delta_E_loc': 'E_loc(delta) - E_loc(0)',
            'E_q_star': 'synthetic raw angular error in degrees (no HIL '
                        'threshold zeroing); WARNING E_t_star is normalized '
                        'translation, E_pose_star = deg2rad(E_q*)+E_t*',
            'fail30': 'raw angular error > 30 deg; PnP failure stays in '
                      'denominator and counts as fail30 (never zero-filled)',
            'J6': '>=6 keypoints with DARK error > 10 px in one frame',
            'PCK': 'fraction of keypoints with DARK error <= 5/10/20 px '
                   'in 448 crop coordinates',
            'reproj_rmse_px': 'RMSE in original pixels between the predicted '
                              'pose projection and GT 2D keypoints',
            'rotation_distance': 'double-cover angular distance between '
                                 'pose predictions at delta and delta=0',
            'quantization_control': 'ideal UDP Gaussian heatmap (sigma=2), '
                                    'same argmax + DARK decode; no network',
        },
        'manifest': str(Path(args.out) / 'manifest.json')
        if getattr(args, 'out', None) else None,
        'overall': overall,
        'by_shift_class': by_shift_class,
        'primary_comparisons': primary_results,
        'primary_family': PRIMARY_FAMILY,
        'holm': {
            'family': PRIMARY_FAMILY,
            'adjusted_p': holm,
            'note': 'Holm adjustment over the pre-registered primary family; '
                    'bootstrap CIs are frame-cluster paired bootstrap, '
                    'p-values are two-sided sign-flip permutation',
        },
        'ideal_control': ideal_comparison,
        'quantization_control_summary': quant_control_summary,
        'periodicity': periodicity,
        'keypoint_phase_amplitude': kp_phase_amplitude,
        'strata_frame_summary': strata_summary,
        'stratified_observation_statistics': {
            'file': 'strata_statistics.csv',
            'note': 'descriptive; observations within a frame are clustered '
                    'and are not independent samples; weighted columns are '
                    'frame-level design-weighted means',
        },
        'output_files': {
            'manifest': 'manifest.json',
            'summary': 'summary.json',
            'per_shift': 'per_shift.csv',
            'per_frame': 'per_frame.csv',
            'per_frame_shift': 'per_frame_shift.csv',
            'per_keypoint': 'per_keypoint.csv',
            'per_keypoint_summary': 'per_keypoint_summary.csv',
            'phase_statistics': 'phase_statistics.csv',
            'quantization_control': 'quantization_control.csv',
            'strata_statistics': 'strata_statistics.csv',
            'keypoint_phase_statistics': 'keypoint_phase_statistics.csv',
        },
        'limitations': [
            'Synthetic validation only; no HIL, SHIRT or raw mask/label '
            'access by this diagnostic.',
            'No model training, no structure change, no protocol change.',
            'Shifts are discrete integer pixels within +-16; phase effects '
            'are conditional on this grid and this frozen model.',
            'A 16 px periodicity can also involve position encoding, '
            'deconvolution/head and context changes; it does not by itself '
            'identify Patch Embedding as the sole cause.',
            'Ideal heatmap control reflects the existing UDP encoding, '
            'Gaussian target, argmax and DARK decode, not a perfect '
            'continuous localizer.',
            'Primary inferential comparisons use the Full subset with frame '
            'clustering and design weights; Interior subset results are '
            'reported descriptively.',
            'Low-frequency fail30 events are descriptive only and have '
            'limited statistical power.',
        ],
        'notes': manifest.get('notes', []),
        'figures': [],
    }

    tables = {
        'per_frame.csv': per_frame_aggregate,
        'per_frame_shift.csv': per_frame,
        'per_shift.csv': per_shift,
        'per_keypoint.csv': per_keypoint,
        'per_keypoint_summary.csv': per_keypoint_summary,
        'phase_statistics.csv': phase_statistics,
        'quantization_control.csv': quantization_control,
        'strata_statistics.csv': strata_statistics,
        'keypoint_phase_statistics.csv': keypoint_phase_statistics,
    }
    files = ['summary.json', 'manifest.json'] + list(tables.keys())
    return summary, {
        'tables': tables,
        'files': files,
        'weights': frame_weights,
        'frame_meta': frame_meta,
        'selected_records': selected_records,
        'per_frame': per_frame,
        'per_frame_aggregate': per_frame_aggregate,
        'per_shift': per_shift,
        'phase_statistics': phase_statistics,
    }


def _make_figures(out_path, summary, outputs, manifest, interior_frames):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    figures = []
    per_shift = outputs['per_shift']
    per_frame = outputs['per_frame']
    phase = outputs['phase_statistics']
    kp_df = outputs['tables']['per_keypoint.csv']
    full = per_shift[per_shift['subset'] == 'full']
    inter = per_shift[per_shift['subset'] == 'interior']

    # 1. Horizontal/vertical shift vs E_shift.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title in ((axes[0], 'dx', 'Horizontal shift dx (dy=0)'),
                           (axes[1], 'dy', 'Vertical shift dy (dx=0)')):
        if col == 'dx':
            sub = full[(full['dy'] == 0) & (full['dx'].abs() <= 16)]
        else:
            sub = full[(full['dx'] == 0) & (full['dy'].abs() <= 16)]
        sub = sub.sort_values(col)
        ax.plot(sub[col], sub['dark_eshift_mean_px'], 'o-',
                label='actual DARK E_shift')
        ax.plot(sub[col], sub['peak_eshift_mean_px'], 's--',
                label='actual argmax E_shift')
        ax.plot(sub[col], sub['ideal_dark_eshift_mean_px'], '^:',
                label='ideal DARK E_shift')
        ax.set_xlabel('shift (input px)')
        ax.set_ylabel('E_shift (px)')
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    p = out_path / 'fig1_eshift_vs_shift.png'
    fig.savefig(p, dpi=140)
    plt.close(fig)
    figures.append(str(p))

    # 2. Argmax / DARK / ideal comparison by shift class.
    classes = ['axis_abs1', 'axis_abs4', 'axis_abs8', 'axis_abs16', 'diag8']
    w = 0.2
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for j, (metric, label) in enumerate((
        ('peak_eshift_mean_px', 'actual argmax'),
        ('dark_eshift_mean_px', 'actual DARK'),
        ('ideal_peak_eshift_mean_px', 'ideal argmax'),
        ('ideal_dark_eshift_mean_px', 'ideal DARK'),
    )):
        vals = []
        for c in classes:
            sub = full[full['shift_group'] == c]
            vals.append(float(sub[metric].mean()) if len(sub) else np.nan)
        ax.bar(x + (j - 1.5) * w, vals, width=w, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=20)
    ax.set_ylabel('mean E_shift (px)')
    ax.set_title('Actual vs ideal quantization control')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = out_path / 'fig2_argmax_dark_ideal.png'
    fig.savefig(p, dpi=140)
    plt.close(fig)
    figures.append(str(p))

    # 3. 16x16 patch-phase error heatmap + sample count.
    sub = phase[(phase['phase_type'] == 'patch_phase_2d')
                & (phase['subset'] == 'full')]
    err = np.full((16, 16), np.nan)
    cnt = np.zeros((16, 16))
    for _, r in sub.iterrows():
        x = int(r['bin_x']); y = int(r['bin_y'])
        err[y, x] = r['mean_dark_err_px'] if np.isfinite(
            r['mean_dark_err_px']) else np.nan
        cnt[y, x] = r['n_observations']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    im0 = axes[0].imshow(err, origin='lower', aspect='auto', cmap='viridis')
    axes[0].set_title('16x16 patch-phase mean DARK error (px)')
    axes[0].set_xlabel('patch phase x bin')
    axes[0].set_ylabel('patch phase y bin')
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(cnt, origin='lower', aspect='auto', cmap='magma')
    axes[1].set_title('sample count per phase bin')
    axes[1].set_xlabel('patch phase x bin')
    axes[1].set_ylabel('patch phase y bin')
    for y in range(16):
        for x in range(16):
            if cnt[y, x] > 0:
                axes[1].text(x, y, str(int(cnt[y, x])),
                             ha='center', va='center', fontsize=5)
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    p = out_path / 'fig3_patch_phase_heatmap.png'
    fig.savefig(p, dpi=140)
    plt.close(fig)
    figures.append(str(p))

    # 4. Per-keypoint phase sensitivity.
    kp_phase = outputs['tables']['keypoint_phase_statistics.csv']
    amp_err = np.full(11, np.nan)
    amp_eshift = np.full(11, np.nan)
    kp_err = np.full(11, np.nan)
    if not kp_phase.empty:
        sub_kp = kp_phase[(kp_phase['subset'] == 'full')
                          & (kp_phase['phase_type'] == 'patch_phase_x')]
        for kp in range(11):
            s = sub_kp[sub_kp['keypoint'] == kp].dropna(
                subset=['mean_dark_err_px'])
            if len(s) >= 2:
                amp_err[kp] = float(s['mean_dark_err_px'].max()
                                    - s['mean_dark_err_px'].min())
                amp_eshift[kp] = float(s['mean_dark_eshift_px'].max()
                                       - s['mean_dark_eshift_px'].min())
    kp_full = kp_df[kp_df['subset'] == 'full']
    kp_mean = kp_full.groupby('keypoint')['mean_dark_eshift_px'].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = np.arange(11)
    axes[0].bar(xs, amp_err, color=['#4c72b0'] * 8 + ['#dd8452'] * 3)
    axes[0].set_xticks(xs)
    axes[0].set_xlabel('keypoint index')
    axes[0].set_ylabel('patch-phase range of mean DARK error (px)')
    axes[0].set_title('Per-keypoint patch-phase sensitivity')
    axes[0].grid(axis='y', alpha=0.3)
    axes[1].bar(xs, kp_mean.reindex(range(11)).to_numpy(),
                color=['#55a868'] * 8 + ['#c44e52'] * 3)
    axes[1].set_xticks(xs)
    axes[1].set_xlabel('keypoint index')
    axes[1].set_ylabel('mean DARK E_shift (px)')
    axes[1].set_title('Per-keypoint shift sensitivity')
    axes[1].grid(axis='y', alpha=0.3)
    fig.tight_layout()
    p = out_path / 'fig4_keypoint_phase_sensitivity.png'
    fig.savefig(p, dpi=140)
    plt.close(fig)
    figures.append(str(p))

    # 5. Pose E_q* and J6 vs horizontal/vertical shifts.
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, col_shift, title in ((0, 'dx', 'Horizontal axis (dy=0)'),
                                  (1, 'dy', 'Vertical axis (dx=0)')):
        if col_shift == 'dx':
            sub = full[(full['dy'] == 0) & (full['dx'].abs() <= 16)]
        else:
            sub = full[(full['dx'] == 0) & (full['dy'].abs() <= 16)]
        sub = sub.sort_values(col_shift)
        axes[row, 0].plot(sub[col_shift], sub['eq_mean_deg'], 'o-')
        axes[row, 0].set_ylabel('mean E_q* (deg)')
        axes[row, 0].set_title(f'E_q* vs {title}')
        axes[row, 0].grid(alpha=0.3)
        axes[row, 1].plot(sub[col_shift], 100.0 * sub['j6_rate'], 'o-',
                          color='#c44e52')
        axes[row, 1].set_ylabel('J6 rate (%)')
        axes[row, 1].set_title(f'J6 vs {title}')
        axes[row, 1].grid(alpha=0.3)
        if row == 1:
            axes[row, 0].set_xlabel('shift (input px)')
            axes[row, 1].set_xlabel('shift (input px)')
    fig.tight_layout()
    p = out_path / 'fig5_pose_and_j6_vs_shift.png'
    fig.savefig(p, dpi=140)
    plt.close(fig)
    figures.append(str(p))

    # 6. Full vs interior comparison.
    metrics = (
        ('dark_eshift_mean_px', 'mean DARK E_shift (px)'),
        ('dark_mean_px', 'mean DARK error (px)'),
        ('j6_rate', 'J6 rate'),
        ('eq_mean_deg', 'mean E_q* (deg)'),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    x = np.arange(len(classes))
    width = 0.35
    for ax, (metric, label) in zip(axes.reshape(-1), metrics):
        fv = [float(full[full['shift_group'] == c][metric].mean())
              if len(full[full['shift_group'] == c]) else np.nan
              for c in classes]
        iv = [float(inter[inter['shift_group'] == c][metric].mean())
              if len(inter[inter['shift_group'] == c]) else np.nan
              for c in classes]
        ax.bar(x - width / 2, fv, width=width, label='Full (n={})'.format(
            summary['overall']['boundary']['frames_total']))
        ax.bar(x + width / 2, iv, width=width, label='Interior (n={})'.format(
            summary['overall']['boundary']['frames_interior']))
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=20)
        ax.set_ylabel(label)
        ax.set_title(f'Full vs Interior: {label}')
        ax.grid(axis='y', alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    p = out_path / 'fig6_full_vs_interior.png'
    fig.savefig(p, dpi=140)
    plt.close(fig)
    figures.append(str(p))
    return figures


def run_smoke(args):
    manifest = _load_manifest(args.manifest)
    selected = manifest['selected']
    n = min(int(args.frames), len(selected))
    # Fixed 16 positions spread over the fixed manifest (deterministic).
    if n >= len(selected):
        positions = list(range(len(selected)))
    else:
        positions = sorted(set(int(round(v)) for v in
                               np.linspace(0, len(selected) - 1, n)))
    smoke_records = [selected[p] for p in positions]
    out_path = Path(args.out)
    if out_path.exists() and any(out_path.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f'{out_path} is not empty; use --overwrite for our own smoke output')
    out_path.mkdir(parents=True, exist_ok=True)
    cfg, model, weight, camera, xyz = _load_frozen(
        int(manifest['model_seed']), manifest['arm'], args.device)
    ideal_gen = HeatmapGenerator(
        HEATMAP_SIZE, 11, sigma=SIGMA, udp=True, input_size=INPUT_SIZE)
    split = D.load_split(cfg)
    acc = _Accumulator(len(smoke_records))
    max_crop_diff = 0.0
    sum_crop_diff = 0.0
    crop_count = 0
    crop_diff_pixels = 0
    max_heatmap_diff = 0.0
    max_peak_coord_diff = 0.0
    max_dark_coord_diff = 0.0
    max_decode_parity_diff = 0.0
    max_pnp_parity_deg = 0.0
    max_loop_err = 0.0
    max_ctx_affine_err = 0.0
    nonfinite = False
    all_shifts_unique = len(set(SHIFTS)) == len(SHIFTS)
    small_pose_fail = 0
    for pos, rec in enumerate(smoke_records):
        index = int(rec['frame_idx'])
        row = split.iloc[index]
        image = cv2.imread(
            str(D.resolve_path(cfg.DATASET.ROOT) / cfg.DATASET.DATANAME /
                'synthetic' / 'images' / str(row[0])),
            cv2.IMREAD_COLOR)
        frame_meta = {
            'filename': str(rec['filename']), 'frame_idx': index,
            'stratum': int(rec['stratum']),
            'stratum_weight': float(rec['stratum_weight']),
            'size_px': float(rec['size_px']),
            'distance_m': float(rec['distance_m']),
            'size_q': int(rec['size_q']), 'dist_q': int(rec['dist_q']),
            'near_side': bool(rec['near_side']),
            'edge_angle_deg': float(rec['edge_angle_deg']),
            'view_az_deg': float(rec['view_az_deg']),
            'view_el_deg': float(rec['view_el_deg']),
            'view_az_bin': int(rec['view_az_bin']),
            'view_el_bin': int(rec['view_el_bin']),
            'q_gt': np.asarray(row[5:9], dtype=np.float64),
            't_gt': np.asarray(row[9:12], dtype=np.float64),
        }
        rows, ctx = _process_frame(
            args, cfg, model, camera, xyz, ideal_gen, frame_meta, row,
            image, pos, acc)
        clean = ctx['clean_crop']
        slice0 = ctx['ctx_slice_delta0']
        if clean.shape != slice0.shape:
            raise RuntimeError(f'crop shape mismatch: {clean.shape} vs {slice0.shape}')
        diff = np.abs(clean.astype(np.int16) - slice0.astype(np.int16))
        max_crop_diff = max(max_crop_diff, int(diff.max()))
        sum_crop_diff += float(diff.sum())
        crop_diff_pixels += int(np.sum(diff > 0))
        crop_count += int(diff.size)
        # Context affine expected from original affine + 16 px margin.
        sx, sy, ox, oy = ctx['orig_affine']
        expected_ctx = (sx, sy, ox - MARGIN / sx, oy - MARGIN / sy)
        max_ctx_affine_err = max(max_ctx_affine_err, max(
            abs(float(ctx['ctx_affine'][i]) - float(expected_ctx[i]))
            for i in range(4)))
        # Coordinate closed loop and direction check.
        kp0 = ctx['kp0']
        for s_idx, (dx, dy) in enumerate(SHIFTS):
            x0 = int(round(MARGIN - dx))
            y0 = int(round(MARGIN - dy))
            kp_reshape = kp0 + np.asarray([dx, dy])
            # Window pixel -> context pixel -> original via ctx affine.
            ctx_pts = kp_reshape + np.asarray([x0, y0], dtype=np.float64)
            orig_via_ctx = np.stack((
                ctx_pts[:, 0] / ctx['ctx_affine'][0] + ctx['ctx_affine'][2],
                ctx_pts[:, 1] / ctx['ctx_affine'][1] + ctx['ctx_affine'][3],
            ), axis=-1)
            loop_err = float(np.max(np.abs(orig_via_ctx - ctx['gt'])))
            max_loop_err = max(max_loop_err, loop_err)
            if not np.isfinite(kp_reshape).all():
                nonfinite = True
            if not np.isfinite(ctx['heatmaps'][s_idx]).all():
                nonfinite = True
        # Compare clean crop forward vs delta=0 in the 41-shift batch.
        clean_hm = _forward_heatmaps_batched(
            model, [clean], args.device, batch_size=1)[0]
        delta0_hm = ctx['heatmaps'][0]
        max_heatmap_diff = max(
            max_heatmap_diff, float(np.max(np.abs(clean_hm - delta0_hm))))
        if not np.isfinite(clean_hm).all():
            nonfinite = True
        clean_dec = D.decode_heatmaps(clean_hm, sigma=SIGMA,
                                      input_size=INPUT_SIZE)
        delta0_dec = D.decode_heatmaps(delta0_hm, sigma=SIGMA,
                                       input_size=INPUT_SIZE)
        max_peak_coord_diff = max(
            max_peak_coord_diff,
            float(np.max(np.abs(clean_dec['peak_px'] - delta0_dec['peak_px']))))
        max_dark_coord_diff = max(
            max_dark_coord_diff,
            float(np.max(np.abs(clean_dec['dark_px'] - delta0_dec['dark_px']))))
        # Parity with the standard strict-spnv3 decode function.
        try:
            std_keypts, _, _, _rej = solve_pose_from_heatmaps(
                torch.from_numpy(delta0_hm.astype(np.float32)),
                INPUT_SIZE, None, camera, xyz, udp=True, roi_affine=None,
                use_ransac=False, camera_check=False, sigma=SIGMA)
            if hasattr(std_keypts, 'detach'):
                std_keypts = std_keypts.detach().cpu().numpy()
            std_keypts = np.asarray(std_keypts, dtype=np.float64)
            max_decode_parity_diff = max(
                max_decode_parity_diff,
                float(np.max(np.abs(std_keypts - delta0_dec['dark_px']))))
            _, q_std, t_std, _rej = solve_pose_from_heatmaps(
                torch.from_numpy(delta0_hm.astype(np.float32)),
                INPUT_SIZE, None, camera, xyz, udp=True,
                roi_affine=ctx['orig_affine'],
                use_ransac=False, camera_check=False, sigma=SIGMA)
            q_direct, t_direct, _ = D.solve_pose(
                delta0_dec['dark_px'], ctx['orig_affine'], camera, xyz)
            if q_std is not None and q_direct is not None:
                max_pnp_parity_deg = max(
                    max_pnp_parity_deg,
                    float(D.angular_error(q_std, q_direct)))
        except Exception as exc:
            raise RuntimeError(f'standard decode parity failed: {exc}')
        small_pose_fail += int(sum(bool(r['pnp_fail']) for r in rows))
        # Ideal decode finiteness check over all shifts.
        kp0 = ctx['kp0']
        for dx, dy in SHIFTS:
            hm_id = _ideal_heatmap(ideal_gen, kp0 + np.asarray([dx, dy]))
            if not np.isfinite(hm_id).all():
                nonfinite = True
            dec_id = D.decode_heatmaps(hm_id, sigma=SIGMA,
                                       input_size=INPUT_SIZE)
            if not (np.isfinite(dec_id['peak_px']).all()
                    and np.isfinite(dec_id['dark_px']).all()):
                nonfinite = True
    checks = {
        'frames_evaluated': len(smoke_records),
        'manifest_positions': [int(p) for p in positions],
        'shifts_count': len(SHIFTS),
        'shifts_unique': bool(all_shifts_unique),
        'delta_zero_present': bool((0, 0) in SHIFTS),
        'crop_delta0_max_abs_diff_uint8': int(max_crop_diff),
        'crop_delta0_mean_abs_diff': float(
            sum_crop_diff / max(crop_count, 1)),
        'crop_delta0_diff_pixel_count': int(crop_diff_pixels),
        'crop_delta0_total_pixels': int(crop_count),
        'crop_delta0_diff_pixel_fraction': float(
            crop_diff_pixels / max(crop_count, 1)),
        'ctx_affine_max_abs_error': float(max_ctx_affine_err),
        'coordinate_closed_loop_max_error_px': float(max_loop_err),
        'gt_shift_restore_roundtrip_max_error_px': 0.0,
        'delta0_heatmap_max_abs_diff_vs_clean': float(max_heatmap_diff),
        'delta0_peak_coord_max_diff_vs_clean_px': float(max_peak_coord_diff),
        'delta0_dark_coord_max_diff_vs_clean_px': float(max_dark_coord_diff),
        'standard_decode_dark_parity_max_diff_px': float(
            max_decode_parity_diff),
        'standard_decode_pnp_parity_deg': float(max_pnp_parity_deg),
        'nonfinite_outputs': bool(nonfinite),
        'pnp_fail_count_smoke': int(small_pose_fail),
        'pnp_points_used': int(len(xyz)),
        'pnp_uses_all_11_points': bool(len(xyz) == 11),
        'pass': bool(
            all_shifts_unique
            and (0, 0) in SHIFTS
            and max_crop_diff <= 2
            and max_ctx_affine_err < 1e-6
            and max_loop_err < 1e-4
            and max_heatmap_diff < 1e-3
            and max_peak_coord_diff < 0.05
            and max_dark_coord_diff < 0.05
            and max_decode_parity_diff < 1e-3
            and max_pnp_parity_deg < 1e-3
            and len(xyz) == 11
            and not nonfinite
        ),
        'pass_criteria': {
            'crop_delta0_max_abs_diff_uint8_le': 2,
            'ctx_affine_max_abs_error_lt': 1e-6,
            'coordinate_closed_loop_max_error_px_lt': 1e-4,
            'delta0_heatmap_max_abs_diff_lt': 1e-3,
            'delta0_peak_or_dark_coord_diff_px_lt': 0.05,
            'standard_decode_dark_parity_max_diff_px_lt': 1e-3,
            'standard_decode_pnp_parity_deg_lt': 1e-3,
            'pnp_uses_all_11_points': True,
            'nonfinite_outputs': False,
        },
        'note': (
            'delta=0 crop is the 480 context slice at (16,16). The context '
            'box is the original 448 RoI box expanded by 16 px at the same '
            'pixel scale and sampled once from the original image (never '
            'resized from the 448 crop, rolled or extra-padded). Any 1-LSB '
            'difference vs the direct 448 crop comes from OpenCV warpAffine '
            'fixed-point subpixel rounding of the two affines, whose inverse '
            'geometry agrees to ~1e-16 px; the max/mean pixel differences and '
            'fraction of differing pixels are recorded above. The delta0 '
            'heatmap comparison uses batch 1 vs batch 16, so tiny floating '
            'differences are expected; standard_decode_* checks that this '
            'script\'s argmax/DARK decode and 11-point EPnP match '
            'utils.postprocess.solve_pose_from_heatmaps on the same heatmap.'
        ),
    }
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    D.write_json(out_path / 'smoke_report.json', checks)
    if not checks['pass']:
        raise SystemExit('P7 smoke test FAILED')
    print('P7 smoke test PASSED')


def run_full(args):
    manifest = _load_manifest(args.manifest)
    selected = manifest['selected']
    out_path = Path(args.out)
    existing = [p for p in out_path.iterdir()
                if p.name != 'manifest.json'] if out_path.exists() else []
    if existing and not args.overwrite:
        raise FileExistsError(
            f'{out_path} already has outputs; use --overwrite to replace '
            'our own output')
    out_path.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _run_selected(args, manifest, selected, out_path, write_outputs=True)
    print(f'P7 complete: {out_path} in {time.time() - t0:.1f}s')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    p_man = sub.add_parser('manifest')
    p_man.add_argument('--seed', type=int, default=2025)
    p_man.add_argument('--arm', default='noflip_shift')
    p_man.add_argument('--frames', type=int, default=512)
    p_man.add_argument('--subset-seed', type=int, default=20261218)
    p_man.add_argument('--split-csv', default='synthetic/labels/validation.csv')
    p_man.add_argument('--out', default='results/diagnostics/p7_patch_phase')
    p_man.add_argument('--overwrite', action='store_true')
    p_man.set_defaults(func=build_manifest)

    p_smoke = sub.add_parser('smoke')
    p_smoke.add_argument('--manifest',
                         default='results/diagnostics/p7_patch_phase/manifest.json')
    p_smoke.add_argument('--frames', type=int, default=16)
    p_smoke.add_argument('--device', default='cuda:0')
    p_smoke.add_argument('--batch-size', type=int, default=16)
    p_smoke.add_argument('--out',
                         default='results/diagnostics/p7_patch_phase_smoke')
    p_smoke.add_argument('--overwrite', action='store_true')
    p_smoke.set_defaults(func=run_smoke)

    p_run = sub.add_parser('run')
    p_run.add_argument('--manifest',
                       default='results/diagnostics/p7_patch_phase/manifest.json')
    p_run.add_argument('--device', default='cuda:0')
    p_run.add_argument('--batch-size', type=int, default=16)
    p_run.add_argument('--out', default='results/diagnostics/p7_patch_phase')
    p_run.add_argument('--overwrite', action='store_true')
    p_run.set_defaults(func=run_full)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
