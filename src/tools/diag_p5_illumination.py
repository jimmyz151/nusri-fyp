"""P5 frozen-model illumination sensitivity diagnostic for D2.

Diagnostic only.  Frozen zznet_v1.1 weights (eval, no gradients), strict spnv3
decode, fixed synthetic split frames only (default: a fixed subset of the
synthetic training split whose Legrand surface masks are aligned), no HIL data,
no training, no change to any reported table or protocol.

It compares:
  * clean crop: clean, real physical-surface exposure (D2-B), paired
    area-matched random-region exposure (D2-A), including shadow-only,
    highlight-only and both;
  * full v1.1 training augmentation on the training geometry crop:
    train_aug, train_aug + D2-A, train_aug + D2-B.

The primary analysis is the localisation change on **untouched keypoints**:
keypoints whose KEYPOINT_RADIUS neighbourhood has zero soft-mask support.  It
also reports full-frame E_q*, E_t*, E_pose*, fail30/J6, photometric and region
morphology statistics.  A/B share the same per-frame seed and exposure
parameters; forced trigger is the default so every frame is exposed once.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import hashlib
import json
import os
import os.path as osp
import random
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

import _init_paths
import diag_lib as D
import diag_p_common as C
from config import cfg, update_config
from dataset.transforms.local_exposure import apply_local_exposure_once
from utils.roi import (
    bbox_to_crop, crop_resize, points_to_crop, shift_box, square_expand_box,
)
from utils.surface import load_surface_mask, warp_surface_mask

CONDITIONS = (
    'clean',
    'surface_both', 'random_both',
    'surface_highlight', 'random_highlight',
    'surface_shadow', 'random_shadow',
    'train_aug', 'train_aug_d2a', 'train_aug_d2b',
)
TRAIN_AUG_CONDITIONS = ('train_aug', 'train_aug_d2a', 'train_aug_d2b')
TRAIN_AUG_D2_REGION = {
    'train_aug_d2a': 'random',
    'train_aug_d2b': 'surface',
}
EV_KEYS = (
    'er', 'et_norm', 'epose', 'fail30', 'j6', 'pnp_fail',
    'dark_mean', 'peak_mean', 'n_dark_gt10',
)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _load_cfg(path):
    run_cfg = cfg.clone()
    update_config(run_cfg, SimpleNamespace(
        cfg=path, opts=['CUDA', 'False', 'PIN_MEMORY', 'False']))
    return run_cfg


def _condition_spec(name):
    """Return (region, role_or_None) or (None, None) for non-D2 conditions."""
    if name in ('clean', 'train_aug'):
        return None, None
    if name in TRAIN_AUG_D2_REGION:
        return TRAIN_AUG_D2_REGION[name], None
    parts = name.split('_', 1)
    if len(parts) != 2 or parts[0] not in ('surface', 'random'):
        raise ValueError(f'unknown P5 condition: {name}')
    region = parts[0]
    suffix = parts[1]
    if suffix == 'both':
        return region, None
    if suffix in ('highlight', 'shadow'):
        return region, suffix
    raise ValueError(f'unknown P5 condition: {name}')


def _condition_cfg(base_cfg, name):
    region, role = _condition_spec(name)
    if region is None:
        return None, None
    c = base_cfg.clone()
    c.defrost()
    c.LOCAL_EXPOSURE.ENABLE = True
    c.LOCAL_EXPOSURE.REGION = region
    c.freeze()
    return c.LOCAL_EXPOSURE, role


def _base_condition(name):
    if name in ('clean', 'train_aug'):
        return None
    if name in TRAIN_AUG_D2_REGION:
        return 'train_aug'
    return 'clean'


def _train_crop(cfg, image, gt, index, subset_seed):
    """Same training geometry crop recipe as P4/v1.1 (K 1.0-1.5, jitter 10%)."""
    geom_seed = int((int(subset_seed) * 1000003 + int(index) * 7919 + 31)
                    % (2 ** 31))
    rng = random.Random(geom_seed)
    points = np.asarray(gt, dtype=np.float64).reshape(-1, 2)
    raw_box = np.array([points[:, 0].min(), points[:, 1].min(),
                        points[:, 0].max(), points[:, 1].max()],
                       dtype=np.float64)
    k = rng.uniform(float(cfg.DATASET.ROI.K_MIN),
                    float(cfg.DATASET.ROI.K_MAX))
    box = square_expand_box(raw_box, k, float(cfg.DATASET.ROI.MIN_SIDE))
    jitter = float(cfg.DATASET.ROI.CENTER_JITTER) * (box[2] - box[0])
    if jitter > 0:
        box = shift_box(box, rng.uniform(-jitter, jitter),
                        rng.uniform(-jitter, jitter))
    input_size = tuple(map(int, cfg.DATASET.INPUT_SIZE))
    crop, affine = crop_resize(
        image, box, input_size,
        border_mode=str(cfg.DATASET.ROI.CROP_BORDER))
    kp_norm = points_to_crop(gt, affine, input_size)
    bbox = np.clip(bbox_to_crop(raw_box, affine, input_size),
                   0.0, 1.0).astype(np.float32)
    return crop, affine, kp_norm, bbox


def _mean_summary(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {'n': 0, 'mean': None, 'median': None, 'p95': None}
    return {
        'n': int(values.size),
        'mean': float(values.mean()),
        'median': float(np.median(values)),
        'p95': float(np.percentile(values, 95)),
    }


def _stats_summary(records):
    keys = (
        'saturation_rate', 'underexposure_rate',
        'saturation_rate_support', 'underexposure_rate_support',
        'gradient_energy_retention',
        'keypoint_damage_count', 'keypoint_original_damage_count',
        'keypoint_new_damage_count',
        'keypoint_original_sat_damage_count',
        'keypoint_original_under_damage_count',
        'keypoint_new_sat_damage_count', 'keypoint_new_under_damage_count',
        'keypoint_new_gradient_damage_count',
        'keypoint_touched_count', 'keypoint_evaluated',
        'region_area_px', 'region_area_frac', 'weighted_area_px',
        'support_area_frac',
        'brightness_change_mean_image', 'brightness_change_abs_mean_image',
        'brightness_change_mean_support', 'brightness_change_abs_mean_support',
        'outside_foreground_weight_px', 'outside_foreground_weight_share',
        'outside_foreground_support_px', 'outside_foreground_support_share',
        'region_perimeter_mean', 'region_compactness_mean',
        'region_solidity_mean', 'region_components_mean',
        'region_fill_ratio_mean', 'region_bbox_area_mean',
        'field_sigma_mean', 'outside_support_changed_px',
    )
    out = {'triggered_frames': 0, 'direction_violation_frames': 0}
    for key in keys:
        out[key] = []
    for rec in records:
        stats = rec.get('stats')
        if not stats or not stats.get('triggered'):
            continue
        out['triggered_frames'] += 1
        if not stats.get('direction_constraint_ok', True):
            out['direction_violation_frames'] += 1
        for key in keys:
            out[key].append(float(stats.get(key, 0.0)))
    for key in keys:
        out[key] = _mean_summary(out[key])
    return out


def _prefixed(combined, prefix, frame):
    for key in EV_KEYS:
        combined[f'{prefix}_{key}'] = frame[key].to_numpy()


def _frame_metrics(frame):
    combined = {}
    _prefixed(combined, 'cond', frame)
    return C.summarize_column(pd.DataFrame(combined), 'cond')


def _untouched_analysis(records, base_records, seed=20261217):
    base_by_idx = {rec['frame_idx']: rec for rec in base_records}
    unint_frame_means = []
    all_frame_means = []
    touched_frame_means = []
    untouched_count = 0
    touched_count = 0
    triggered_frames = 0
    frames_with_untouched = 0
    all_untouched_frames = 0
    worsened = {'2px': 0, '5px': 0, '10px': 0}
    improved = {'2px': 0, '5px': 0, '10px': 0}
    abs_deltas = []
    for rec in records:
        stats = rec.get('stats')
        if not stats or not stats.get('triggered'):
            continue
        triggered_frames += 1
        base = base_by_idx.get(rec['frame_idx'])
        if base is None:
            continue
        touched = rec['touched']
        valid = np.isfinite(rec['dark_err']) & np.isfinite(base['dark_err'])
        untouched = (~touched) & valid
        hit_touched = touched & valid
        if untouched.any():
            frames_with_untouched += 1
            delta = rec['dark_err'][untouched] - base['dark_err'][untouched]
            untouched_count += int(untouched.sum())
            unint_frame_means.append(float(np.mean(delta)))
            abs_deltas.extend(np.abs(delta).tolist())
            worsened['2px'] += int(np.sum(delta > 2.0))
            worsened['5px'] += int(np.sum(delta > 5.0))
            worsened['10px'] += int(np.sum(delta > 10.0))
            improved['2px'] += int(np.sum(delta < -2.0))
            improved['5px'] += int(np.sum(delta < -5.0))
            improved['10px'] += int(np.sum(delta < -10.0))
        if (~untouched & valid).sum() == 0:
            all_untouched_frames += 1
        if hit_touched.any():
            touched_count += int(hit_touched.sum())
            delta_t = rec['dark_err'][hit_touched] - base['dark_err'][hit_touched]
            touched_frame_means.append(float(np.mean(delta_t)))
        if valid.any():
            delta_all = rec['dark_err'][valid] - base['dark_err'][valid]
            all_frame_means.append(float(np.mean(delta_all)))
    return {
        'triggered_frames': int(triggered_frames),
        'frames_with_untouched': int(frames_with_untouched),
        'frames_all_keypoints_untouched': int(all_untouched_frames),
        'untouched_keypoint_count': int(untouched_count),
        'touched_keypoint_count': int(touched_count),
        'untouched_abs_delta_px_keypoint': _mean_summary(abs_deltas),
        'untouched_frame_delta_px': C.bootstrap_paired(
            unint_frame_means, seed=seed),
        'all_point_frame_delta_px': C.bootstrap_paired(
            all_frame_means, seed=seed),
        'touched_frame_delta_px': C.bootstrap_paired(
            touched_frame_means, seed=seed),
        'untouched_worsened': {k: int(v) for k, v in worsened.items()},
        'untouched_improved': {k: int(v) for k, v in improved.items()},
    }


def _paired_region(records, base_records, a_name, b_name, seed):
    base_idx = {rec['frame_idx']: rec for rec in base_records}
    a_idx = {rec['frame_idx']: rec for rec in records[a_name]}
    b_idx = {rec['frame_idx']: rec for rec in records[b_name]}
    common = sorted(set(a_idx) & set(b_idx) & set(base_idx))
    frame_b, frame_a, frame_pair_diff, frame_common_diff = [], [], [], []
    n_triggered = 0
    for idx in common:
        ca = base_idx[idx]
        ra = a_idx[idx]
        rb = b_idx[idx]
        if not (ra.get('stats') or {}).get('triggered'):
            continue
        if not (rb.get('stats') or {}).get('triggered'):
            continue
        n_triggered += 1
        valid_a = np.isfinite(ra['dark_err']) & np.isfinite(ca['dark_err'])
        valid_b = np.isfinite(rb['dark_err']) & np.isfinite(ca['dark_err'])
        ua = (~ra['touched']) & valid_a
        ub = (~rb['touched']) & valid_b
        mean_a = mean_b = None
        if ua.any():
            d = ra['dark_err'][ua] - ca['dark_err'][ua]
            mean_a = float(np.mean(d))
            frame_a.append(mean_a)
        if ub.any():
            d = rb['dark_err'][ub] - ca['dark_err'][ub]
            mean_b = float(np.mean(d))
            frame_b.append(mean_b)
        if mean_a is not None and mean_b is not None:
            frame_pair_diff.append(mean_b - mean_a)
        common_untouched = (~ra['touched']) & (~rb['touched'])
        if common_untouched.any():
            da = ra['dark_err'][common_untouched] - ca['dark_err'][common_untouched]
            db = rb['dark_err'][common_untouched] - ca['dark_err'][common_untouched]
            frame_common_diff.append(float(np.mean(db) - np.mean(da)))
    return {
        'frames_common_triggered': int(n_triggered),
        'A_untouched_frame_delta_px': C.bootstrap_paired(
            frame_a, seed=seed),
        'B_untouched_frame_delta_px': C.bootstrap_paired(
            frame_b, seed=seed),
        'B_minus_A_frame_delta_px': C.bootstrap_paired(
            frame_pair_diff, seed=seed),
        'B_minus_A_common_untouched_frame_delta_px': C.bootstrap_paired(
            frame_common_diff, seed=seed),
    }


def run_p5(args):
    run_cfg = _load_cfg(args.cfg)
    base_le = run_cfg.LOCAL_EXPOSURE
    root = Path(run_cfg.DATASET.ROOT) / run_cfg.DATASET.DATANAME
    split_path = root / args.split_csv
    split = pd.read_csv(split_path, header=None)
    mask_dir = str(args.mask_dir or run_cfg.DATASET.SURFACE_MASK_DIR)
    if not osp.isabs(mask_dir):
        mask_dir = osp.join(run_cfg.DATASET.ROOT, mask_dir)
    input_size = [int(v) for v in run_cfg.DATASET.INPUT_SIZE]

    rng_select = np.random.default_rng(int(args.subset_seed))
    n = min(int(args.frames), len(split))
    indices = np.sort(rng_select.choice(len(split), size=n, replace=False))

    camera = D.load_camera(run_cfg)
    xyz = D.load_xyz(run_cfg)
    _, model, weight = D.load_model(int(args.seed), args.device, args.arm)
    print(f'P5 arm={args.arm} weight={weight} frames={n}', flush=True)

    conditions = [c.strip() for c in args.conditions.split(',') if c.strip()]
    for cond in conditions:
        if cond not in CONDITIONS:
            raise ValueError(f'unknown condition {cond}; known: {CONDITIONS}')
    for cond in conditions:
        base_name = _base_condition(cond)
        if base_name is not None and base_name not in conditions:
            raise ValueError(
                f'condition {cond} requires its paired base {base_name}')
    cfgs = {cond: _condition_cfg(run_cfg, cond) for cond in conditions}

    use_train_aug = any(c in TRAIN_AUG_CONDITIONS for c in conditions)
    augmenter = None
    if use_train_aug:
        from diag_p4_distill import V11TrainAugmenter
        augmenter = V11TrainAugmenter(
            run_cfg, device=args.device, seed=int(args.subset_seed),
            split_id=0)
        augmenter.prepare_gates(n)
        print('P5 full v1.1 augmentation controls enabled', flush=True)

    records = {cond: [] for cond in conditions}
    batches = {cond: [] for cond in conditions}
    BATCH = max(1, int(args.batch_frames))

    def flush(cond):
        batch = batches[cond]
        if not batch:
            return
        crops = [item[0] for item in batch]
        heatmaps = D.forward_heatmaps(model, crops, args.device)
        for (crop, meta, stats, details, touched, frame_idx, filename), hm in zip(batch, heatmaps):
            ev = C.eval_heatmap(hm, meta, camera, xyz)
            dark_px = ev.get('dark_px')
            if dark_px is None:
                dark_err = np.full(len(meta['gt_crop']), np.nan, dtype=np.float64)
            else:
                dark_err = np.linalg.norm(
                    np.asarray(dark_px) - meta['gt_crop'], axis=1)
            records[cond].append({
                'frame_idx': int(frame_idx),
                'filename': filename,
                'ev': {k: ev[k] for k in EV_KEYS},
                'dark_err': dark_err,
                'stats': stats,
                'details': details,
                'touched': touched,
            })
        batches[cond] = []

    for order, index in enumerate(indices):
        row = split.iloc[int(index)]
        filename = str(row[0])
        domain = args.split_csv.split('/')[0] if '/' in args.split_csv else 'synthetic'
        image_path = root / domain / 'images' / filename
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(str(image_path))
        gt = D.project_gt(row, camera, xyz)
        mask = load_surface_mask(mask_dir, filename)
        clean_crop, clean_affine, kp_norm, _ = D.prepare_crop(image, gt)
        clean_surface = warp_surface_mask(
            mask, clean_affine, input_size, run_cfg.DATASET.IMAGE_SIZE)
        kp_clean = kp_norm * np.asarray(input_size, dtype=np.float64)
        sample_seed = int((int(args.subset_seed) * 1000003 + int(index))
                          % (2 ** 31 - 1))
        q_gt = np.asarray(row[5:9], dtype=np.float64)
        t_gt = np.asarray(row[9:12], dtype=np.float64)
        clean_meta = {
            'filename': filename, 'gt': gt, 'affine': clean_affine,
            'gt_crop': kp_clean, 'q_gt': q_gt, 't_gt': t_gt,
        }

        train_context = None
        if use_train_aug:
            train_crop, train_affine, kp_train_norm, train_bbox = _train_crop(
                run_cfg, image, gt, int(index), int(args.subset_seed))
            train_crop = np.ascontiguousarray(train_crop)
            train_surface = warp_surface_mask(
                mask, train_affine, input_size, run_cfg.DATASET.IMAGE_SIZE)
            kp_train = kp_train_norm * np.asarray(input_size, dtype=np.float64)
            train_aug_img = augmenter.augment_batch(
                [train_crop], [train_bbox], [order])[0]
            train_aug_img = np.ascontiguousarray(train_aug_img, dtype=np.uint8)
            train_meta = {
                'filename': filename, 'gt': gt, 'affine': train_affine,
                'gt_crop': kp_train, 'q_gt': q_gt, 't_gt': t_gt,
            }
            train_context = {
                'image': train_aug_img,
                'surface': train_surface,
                'keypoints': kp_train,
                'meta': train_meta,
            }

        for cond in conditions:
            le, role = cfgs[cond]
            if cond == 'clean':
                out = clean_crop
                meta = clean_meta
                stats = None
                details = None
                touched = np.zeros(len(kp_clean), dtype=bool)
            elif cond == 'train_aug':
                if train_context is None:
                    raise RuntimeError('train_aug condition is not prepared')
                out = train_context['image']
                meta = train_context['meta']
                stats = None
                details = None
                touched = np.zeros(len(train_context['keypoints']), dtype=bool)
            else:
                if cond in TRAIN_AUG_D2_REGION:
                    if train_context is None:
                        raise RuntimeError('train_aug D2 condition is not prepared')
                    source = train_context['image']
                    surface = train_context['surface']
                    keypoints = train_context['keypoints']
                    meta = train_context['meta']
                else:
                    source = clean_crop
                    surface = clean_surface
                    keypoints = kp_clean
                    meta = clean_meta
                out, stats, details = apply_local_exposure_once(
                    source, surface, keypoints, le, sample_seed,
                    force_trigger=(True if args.force_trigger else None),
                    force_single_role=role, return_details=True)
                if details is not None and stats.get('triggered'):
                    touched = np.asarray(
                        details.get('keypoint_touched',
                                    np.zeros(len(keypoints))),
                        dtype=bool)
                else:
                    touched = np.zeros(len(keypoints), dtype=bool)
            batches[cond].append((out, meta, stats, details, touched,
                                  int(index), filename))
            if len(batches[cond]) >= BATCH or order == len(indices) - 1:
                flush(cond)
        if (order + 1) % 64 == 0:
            print(f'P5 {order + 1}/{len(indices)} frames', flush=True)

    for cond in conditions:
        flush(cond)

    frame_tables = {}
    for cond in conditions:
        rows = []
        for rec in records[cond]:
            ev = rec['ev']
            row = {'filename': rec['filename']}
            for key in EV_KEYS:
                row[key] = ev[key]
            rows.append(row)
        frame_tables[cond] = pd.DataFrame(rows)

    clean_records = records.get('clean')
    if clean_records is None:
        raise ValueError('P5 requires the clean condition')
    summary = {
        'version': 'p5-illumination-v2-20261217',
        'config': str(args.cfg),
        'split': str(args.split_csv),
        'mask_dir': mask_dir,
        'mask_dir_note': 'synthetic training masks only; no HIL data are read',
        'frames': int(n),
        'subset_seed': int(args.subset_seed),
        'model_arm': str(args.arm),
        'model_seed': int(args.seed),
        'model_weight': str(weight),
        'model_weight_sha256': None,
        'force_trigger': bool(args.force_trigger),
        'keypoint_radius': float(base_le.KEYPOINT_RADIUS),
        'conditions': {},
        'full_v1_1_augmentation': {
            'enabled': bool(use_train_aug),
            'seed': int(args.subset_seed),
            'conditions': ['train_aug', 'train_aug_d2a', 'train_aug_d2b'],
            'note': ('training geometry crop K in [1.0,1.5], jitter 10%; '
                     'RC_mix -> DeepAugment -> online style -> 5-of-10 pixel '
                     'ops -> D2 (D2-A/D2-B paired) -> model normalization'),
        },
        'protocol': ('strict spnv3: 11 points, UDP/DARK, plain EPnP, no '
                     'filtering/rejection/RANSAC; frozen weights; eval only'),
        'note': ('Untouched keypoint = no soft-mask support within '
                 'KEYPOINT_RADIUS of the GT crop keypoint.  Repeated keypoints '
                 'within one frame are paired to the condition base; frame-level '
                 'values are bootstrapped, keypoint counts are descriptive.'),
    }
    try:
        summary['model_weight_sha256'] = _sha256(str(weight))
    except OSError:
        summary['model_weight_sha256'] = None

    for cond in conditions:
        if cond in ('clean', 'train_aug'):
            summary['conditions'][cond] = {
                'frame_metrics': _frame_metrics(frame_tables[cond]),
                'stats': _stats_summary(records[cond]),
                'untouched_keypoints': {
                    'note': 'reference condition without D2 exposure perturbation'
                },
            }
            continue

        base_name = _base_condition(cond)
        base_df = frame_tables[base_name].set_index('filename')
        cond_df = frame_tables[cond].set_index('filename').loc[base_df.index]
        combined = {}
        _prefixed(combined, base_name, base_df)
        _prefixed(combined, cond, cond_df)
        combined = pd.DataFrame(combined)
        paired = C.paired_compare(combined, base_name, cond,
                                  seed=int(args.subset_seed))
        untouched = _untouched_analysis(
            records[cond], records[base_name], seed=int(args.subset_seed))
        untouched['definition'] = (
            'untouched = zero soft-mask support inside '
            f'{float(base_le.KEYPOINT_RADIUS):.1f} px around GT crop keypoint; '
            f'delta = {cond} - {base_name} DARK pixel error')
        summary['conditions'][cond] = {
            'base_condition': base_name,
            'frame_metrics': C.summarize_column(combined, cond),
            'paired_vs_base': paired,
            'stats': _stats_summary(records[cond]),
            'untouched_keypoints': untouched,
        }

    summary['paired_region_comparison'] = {}
    pairs = (
        ('clean_both', 'random_both', 'surface_both', 'clean'),
        ('clean_highlight', 'random_highlight', 'surface_highlight', 'clean'),
        ('clean_shadow', 'random_shadow', 'surface_shadow', 'clean'),
        ('train_aug', 'train_aug_d2a', 'train_aug_d2b', 'train_aug'),
    )
    for key, a_name, b_name, base_name in pairs:
        if all(name in records for name in (a_name, b_name, base_name)):
            summary['paired_region_comparison'][key] = _paired_region(
                records, records[base_name], a_name, b_name,
                seed=int(args.subset_seed))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    D.write_json(out_dir / 'summary.json', summary)
    rows = []
    for cond in conditions:
        for rec in records[cond]:
            ev = rec['ev']
            row = {
                'condition': cond,
                'filename': rec['filename'],
                'triggered': bool((rec['stats'] or {}).get('triggered', False)),
                'keypoints_touched': int(np.sum(rec['touched'])),
            }
            for key in EV_KEYS:
                row[key] = ev[key]
            rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / 'per_frame.csv', index=False)
    print(json.dumps({
        'frames': n,
        'conditions': {
            cond: {
                'er_mean': summary['conditions'][cond]['frame_metrics'].get('er_mean'),
                'fail30_count': summary['conditions'][cond]['frame_metrics'].get(
                    'fail30_count'),
                'n_dark_gt10_total': summary['conditions'][cond]['frame_metrics'].get(
                    'n_dark_gt10_total'),
                'untouched': summary['conditions'][cond].get(
                    'untouched_keypoints', {}),
            }
            for cond in conditions
        },
        'paired_region_comparison': summary['paired_region_comparison'],
    }, indent=2, ensure_ascii=False, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg', default='configs/active/zznet-S-d2b-surface-exposure.yaml')
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--arm', default='noflip_shift')
    parser.add_argument('--split-csv', default='synthetic/labels/train.csv')
    parser.add_argument('--mask-dir', default='')
    parser.add_argument('--frames', type=int, default=512)
    parser.add_argument('--subset-seed', type=int, default=20261217)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-frames', type=int, default=8)
    parser.add_argument('--conditions', default=','.join(CONDITIONS))
    parser.add_argument('--random-trigger', dest='force_trigger',
                        action='store_false', default=True)
    parser.add_argument('--out', default='results/diagnostics/p5_illumination')
    args = parser.parse_args()
    run_p5(args)


if __name__ == '__main__':
    main()
