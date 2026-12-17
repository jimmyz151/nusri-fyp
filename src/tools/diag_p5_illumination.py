"""P5 frozen-model illumination sensitivity diagnostic for D2.

Diagnostic only.  Frozen zznet_v1.1 weights (eval, no gradients), strict spnv3
decode, fixed synthetic split frames only (default: a fixed subset of the
synthetic training split whose Legrand surface masks are aligned), no HIL data,
no training, no change to any reported table or protocol.

It compares real physical-surface exposure (D2-B) with paired area-matched
random-region exposure (D2-A), including shadow-only, highlight-only and both.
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
import json
import os
import os.path as osp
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
from utils.surface import load_surface_mask, warp_surface_mask

CONDITIONS = (
    'clean',
    'surface_both', 'random_both',
    'surface_highlight', 'random_highlight',
    'surface_shadow', 'random_shadow',
)


def _sha256(path):
    import hashlib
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
    """Return (region, role_or_None) or (None, None) for clean."""
    if name == 'clean':
        return None, None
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
        'gradient_energy_retention', 'keypoint_damage_count',
        'keypoint_touched_count', 'keypoint_evaluated',
        'region_area_px', 'region_area_frac', 'support_area_frac',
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


def run_p5(args):
    run_cfg = _load_cfg(args.cfg)
    base_le = run_cfg.LOCAL_EXPOSURE
    root = Path(run_cfg.DATASET.ROOT) / run_cfg.DATASET.DATANAME
    split_path = root / args.split_csv
    split = pd.read_csv(split_path, header=None)
    mask_dir = str(args.mask_dir or run_cfg.DATASET.SURFACE_MASK_DIR)
    if not osp.isabs(mask_dir):
        mask_dir = osp.join(run_cfg.DATASET.ROOT, mask_dir)
    width, height = [int(v) for v in run_cfg.DATASET.IMAGE_SIZE]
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
    cfgs = {cond: _condition_cfg(run_cfg, cond) for cond in conditions}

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
                'ev': {k: ev[k] for k in
                       ('er', 'et_norm', 'epose', 'fail30', 'j6', 'pnp_fail',
                        'dark_mean', 'peak_mean', 'n_dark_gt10')},
                'dark_err': dark_err,
                'stats': stats,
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
        crop, affine, kp_norm, _ = D.prepare_crop(image, gt)
        surface = warp_surface_mask(
            load_surface_mask(mask_dir, filename), affine, input_size,
            run_cfg.DATASET.IMAGE_SIZE)
        kp_crop = kp_norm * np.asarray(input_size, dtype=np.float64)
        sample_seed = int((int(args.subset_seed) * 1000003 + int(index))
                          % (2 ** 31 - 1))
        meta_base = {
            'filename': filename,
            'gt': gt,
            'affine': affine,
            'gt_crop': kp_crop,
            'q_gt': np.asarray(row[5:9], dtype=np.float64),
            't_gt': np.asarray(row[9:12], dtype=np.float64),
        }
        for cond in conditions:
            le, role = cfgs[cond]
            if cond == 'clean':
                out = crop
                stats = None
                details = None
                touched = np.zeros(len(kp_crop), dtype=bool)
            else:
                out, stats, details = apply_local_exposure_once(
                    crop, surface, kp_crop, le, sample_seed,
                    force_trigger=(True if args.force_trigger else None),
                    force_single_role=role, return_details=True)
                if details is not None and stats.get('triggered'):
                    touched = np.asarray(
                        details.get('keypoint_touched', np.zeros(len(kp_crop))),
                        dtype=bool)
                else:
                    touched = np.zeros(len(kp_crop), dtype=bool)
            batches[cond].append((out, meta_base, stats, details, touched,
                                  int(index), filename))
            if len(batches[cond]) >= BATCH or order == len(indices) - 1:
                flush(cond)
        if (order + 1) % 64 == 0:
            print(f'P5 {order + 1}/{len(indices)} frames', flush=True)

    for cond in conditions:
        flush(cond)

    # Build frame-level paired tables and per-keypoint untouched analysis.
    frame_tables = {}
    for cond in conditions:
        rows = []
        for rec in records[cond]:
            ev = rec['ev']
            rows.append({
                'filename': rec['filename'],
                'er': ev['er'], 'et_norm': ev['et_norm'],
                'epose': ev['epose'], 'fail30': ev['fail30'],
                'j6': ev['j6'], 'pnp_fail': ev['pnp_fail'],
                'dark_mean': ev['dark_mean'],
            })
        frame_tables[cond] = pd.DataFrame(rows)

    clean_records = records.get('clean')
    if clean_records is None:
        raise ValueError('P5 requires the clean condition')
    clean_by_idx = {rec['frame_idx']: rec for rec in clean_records}
    summary = {
        'version': 'p5-illumination-v1-20261217',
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
        'protocol': ('strict spnv3: 11 points, UDP/DARK, plain EPnP, no '
                     'filtering/rejection/RANSAC; frozen weights; eval only'),
        'note': ('Untouched keypoint = no soft-mask support within '
                 'KEYPOINT_RADIUS of the GT crop keypoint.  Repeated keypoints '
                 'within one frame are paired to clean; frame-level values are '
                 'bootstrapped, keypoint counts are descriptive.'),
    }
    try:
        summary['model_weight_sha256'] = _sha256(str(weight))
    except OSError:
        summary['model_weight_sha256'] = None

    for cond in conditions:
        if cond == 'clean':
            df = frame_tables[cond]
            summary['conditions'][cond] = {
                'frame_metrics': C.summarize_column(
                    df.assign(clean_er=df['er'], clean_et_norm=df['et_norm'],
                              clean_epose=df['epose'], clean_fail30=df['fail30'],
                              clean_j6=df['j6'], clean_pnp_fail=df['pnp_fail'],
                              clean_dark_mean=df['dark_mean'],
                              clean_peak_mean=0.0, clean_n_dark_gt10=0),
                    'clean'),
                'stats': _stats_summary(records[cond]),
                'untouched_keypoints': {
                    'frames_with_untouched': int(len(records[cond])),
                    'keypoints': int(len(records[cond]) * 11),
                    'note': 'clean condition has no exposure perturbation',
                },
            }
            continue

        # Frame-level paired comparison vs clean.
        clean_df = frame_tables['clean'].set_index('filename')
        cond_df = frame_tables[cond].set_index('filename').loc[clean_df.index]
        for prefix, frame in (('clean', clean_df), (cond, cond_df)):
            for key in ('er', 'et_norm', 'epose', 'fail30', 'j6',
                        'pnp_fail', 'dark_mean'):
                frame[f'{prefix}_{key}'] = frame[key]
            frame[f'{prefix}_peak_mean'] = 0.0
            frame[f'{prefix}_n_dark_gt10'] = 0
        combined = pd.DataFrame({
            c: clean_df[c] for c in clean_df.columns
        })
        for c in cond_df.columns:
            combined[c] = cond_df[c]
        paired = C.paired_compare(combined, 'clean', cond,
                                  seed=int(args.subset_seed))

        # Untouched keypoint analysis (localisation only; pose stays frame-level).
        clean_by_order = {rec['frame_idx']: rec for rec in clean_records}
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
        for rec in records[cond]:
            stats = rec.get('stats')
            if not stats or not stats.get('triggered'):
                continue
            triggered_frames += 1
            base = clean_by_order.get(rec['frame_idx'])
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

        summary['conditions'][cond] = {
            'frame_metrics': C.summarize_column(combined, cond),
            'paired_vs_clean': paired,
            'stats': _stats_summary(records[cond]),
            'untouched_keypoints': {
                'triggered_frames': int(triggered_frames),
                'frames_with_untouched': int(frames_with_untouched),
                'frames_all_keypoints_untouched': int(all_untouched_frames),
                'untouched_keypoint_count': int(untouched_count),
                'touched_keypoint_count': int(touched_count),
                'untouched_abs_delta_px_keypoint': _mean_summary(abs_deltas),
                'untouched_frame_delta_px': C.bootstrap_paired(
                    unint_frame_means, seed=int(args.subset_seed)),
                'all_point_frame_delta_px': C.bootstrap_paired(
                    all_frame_means, seed=int(args.subset_seed)),
                'touched_frame_delta_px': C.bootstrap_paired(
                    touched_frame_means, seed=int(args.subset_seed)),
                'untouched_worsened': {k: int(v) for k, v in worsened.items()},
                'untouched_improved': {k: int(v) for k, v in improved.items()},
                'definition': ('untouched = zero soft-mask support inside '
                               f'{float(base_le.KEYPOINT_RADIUS):.1f} px around '
                               'GT crop keypoint; delta = exposed - clean DARK '
                               'pixel error'),
            },
        }
    # Pair A/B on the exact same frames/keypoints for the main question.
    summary['paired_region_comparison'] = {}
    for suffix in ('both', 'highlight', 'shadow'):
        a_name = f'random_{suffix}'
        b_name = f'surface_{suffix}'
        if a_name not in records or b_name not in records:
            continue
        clean_idx = {rec['frame_idx']: rec for rec in clean_records}
        a_idx = {rec['frame_idx']: rec for rec in records[a_name]}
        b_idx = {rec['frame_idx']: rec for rec in records[b_name]}
        common = sorted(set(a_idx) & set(b_idx) & set(clean_idx))
        # Compare untouched-keypoint delta between B and A on shared frames.
        frame_b, frame_a, frame_pair_diff, frame_common_diff = [], [], [], []
        n_triggered = 0
        for idx in common:
            ca = clean_idx[idx]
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
        summary['paired_region_comparison'][suffix] = {
            'frames_common_triggered': int(n_triggered),
            'A_random_untouched_frame_delta_px': C.bootstrap_paired(
                frame_a, seed=int(args.subset_seed)),
            'B_surface_untouched_frame_delta_px': C.bootstrap_paired(
                frame_b, seed=int(args.subset_seed)),
            'B_minus_A_frame_delta_px': C.bootstrap_paired(
                frame_pair_diff, seed=int(args.subset_seed)),
            'B_minus_A_common_untouched_frame_delta_px': C.bootstrap_paired(
                frame_common_diff, seed=int(args.subset_seed)),
        }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    D.write_json(out_dir / 'summary.json', summary)
    rows = []
    for cond in conditions:
        for rec in records[cond]:
            ev = rec['ev']
            rows.append({
                'condition': cond,
                'filename': rec['filename'],
                'er': ev['er'], 'et_norm': ev['et_norm'],
                'epose': ev['epose'], 'fail30': ev['fail30'],
                'j6': ev['j6'], 'pnp_fail': ev['pnp_fail'],
                'dark_mean': ev['dark_mean'],
                'triggered': bool((rec['stats'] or {}).get('triggered', False)),
                'keypoints_touched': int(np.sum(rec['touched'])),
            })
    pd.DataFrame(rows).to_csv(out_dir / 'per_frame.csv', index=False)
    print(json.dumps({
        'frames': n,
        'conditions': {
            cond: {
                'er_mean': summary['conditions'][cond]['frame_metrics']['er_mean']
                if 'er_mean' in summary['conditions'][cond]['frame_metrics']
                else summary['conditions'][cond]['frame_metrics'].get('er_mean'),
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
