"""Re-check the S1 (geometric supervision) diagnostic on the v1 snapshot.

The original 2026-12-14 S1 diagnostic labelled the two four-corner plates as
"visible" and "backside" by their mean camera-frame depth and never used the
mesh ray-cast visibility that was already recorded in the stress table.  This
script re-runs the grouping/visibility audit on the full clean synthetic
validation set (CPU only; pose labels and mesh, no images) and re-analyses the
existing three-seed stress per-point tables with actual occlusion stratified
out.

Outputs under ``results/diagnostics/s1_recheck/``.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

import _init_paths
import diag_lib as D
from utils.roi import square_expand_box

SEEDS = (2025, 2026, 2027)
GROUPS = {0: 'visible_plate', 1: 'far_plate', 2: 'attachment'}
STRESS_GROUPS = {0: 'visible', 1: 'backside', 2: 'attachment'}
GAP_STRATA = ((0.0, 0.02), (0.02, 0.10), (0.10, np.inf))
PCK_PX = (5.0, 10.0, 20.0)


def _side_in_crop(gt_px, out_size=448):
    box = square_expand_box(np.r_[gt_px.min(axis=0), gt_px.max(axis=0)], 1.2, 1.0)
    side_x = max(box[2] - box[0], 1e-6)
    scale = out_size / side_x
    crop = (gt_px - box[0]) * scale
    return float(max(np.ptp(crop[:, 0]), np.ptp(crop[:, 1])))


def _build_full_meta(cfg, out_dir):
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    split = D.load_split(cfg)
    names = [str(v) for v in split.iloc[:, 0]]
    count = len(names)
    labels = np.empty((count, D.NUM_KEYPOINTS), dtype=np.int8)
    ray = np.empty((count, D.NUM_KEYPOINTS), dtype=bool)
    gap = np.empty(count, dtype=np.float64)
    side = np.empty(count, dtype=np.float64)
    for i in range(count):
        row = split.iloc[i]
        q = np.asarray(row.iloc[5:9], dtype=np.float64)
        t = np.asarray(row.iloc[9:12], dtype=np.float64)
        rotation = D.rot_from_quat(q)
        camera_center = -rotation.T @ t
        depth = (rotation @ xyz.T + t[:, None])[2]
        group, _, _, depth_gap = D.group_labels(depth)
        labels[i] = group
        gap[i] = depth_gap
        ray[i] = D.raycast_visible(camera_center, xyz)
        side[i] = _side_in_crop(D.project_gt(row, camera, xyz))
        if (i + 1) % 500 == 0:
            print(f'  meta {i + 1}/{count}', flush=True)
    cache = Path(out_dir) / 'full_clean_meta.npz'
    np.savez_compressed(
        cache, names=np.asarray(names), labels=labels, ray=ray,
        gap=gap, side=side)
    return {'names': names, 'labels': labels, 'ray': ray, 'gap': gap,
            'side': side}


def _load_full_meta(cfg, out_dir, rebuild=False):
    cache = Path(out_dir) / 'full_clean_meta.npz'
    if rebuild or not cache.is_file():
        return _build_full_meta(cfg, out_dir)
    data = np.load(cache, allow_pickle=False)
    return {
        'names': [str(v) for v in data['names']],
        'labels': data['labels'],
        'ray': data['ray'],
        'gap': data['gap'],
        'side': data['side'],
    }


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {'n': 0}
    return {
        'n': int(values.size),
        'mean': float(values.mean()),
        'median': float(np.median(values)),
        'p95': float(np.percentile(values, 95)),
        'gt10_rate': float((values > 10.0).mean()),
    }


def _bootstrap(values, seed=20261214, repeats=10000):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {'n': 0, 'mean': float('nan'), 'low': float('nan'),
                'high': float('nan')}
    rng = np.random.default_rng(seed)
    means = np.empty(repeats)
    for i in range(repeats):
        means[i] = values[rng.integers(0, values.size, values.size)].mean()
    return {
        'n': int(values.size),
        'mean': float(values.mean()),
        'low': float(np.percentile(means, 2.5)),
        'high': float(np.percentile(means, 97.5)),
    }


def _load_seed_clean(meta, seed, arm='base'):
    cfg = D.load_config(seed, arm)
    folder = Path('results/tables/baseline_s') / cfg.EXP_NAME / 'synthetic'
    mat = loadmat(folder / 'per_sample_performance.mat')
    names = [str(str(v).strip()) for v in mat['filename'].ravel()]
    index = {name: i for i, name in enumerate(meta['names'])}
    rows = np.asarray([index[name] for name in names])
    return {
        'names': names,
        'dark': np.asarray(mat['dark_error_px'], dtype=np.float64),
        'peak': np.asarray(mat['peak_error_px'], dtype=np.float64),
        'eR': np.asarray(mat['heat_eR'], dtype=np.float64).ravel(),
        'reject': np.asarray(mat['h_reject'], dtype=np.float64).ravel(),
        'labels': meta['labels'][rows],
        'ray': meta['ray'][rows],
        'gap': meta['gap'][rows],
        'side': meta['side'][rows],
        'rows': rows,
    }


def _group_masks(labels, ray):
    out = {}
    for gid, name in GROUPS.items():
        mask = labels == gid
        out[name] = {
            'all': mask,
            'ray': mask & ray,
            'occ': mask & ~ray,
        }
    return out


def _frame_group_mean(err, mask):
    # mean over points in mask per frame; NaN when the frame has none
    counts = mask.sum(axis=1)
    sums = np.where(mask, err, 0.0).sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(counts > 0, sums / counts, np.nan)


def _analyze_clean_seed(data):
    dark = data['dark']
    labels, ray, gap, side = data['labels'], data['ray'], data['gap'], data['side']
    masks = _group_masks(labels, ray)
    result = {
        'frames': int(dark.shape[0]),
        'f30_count': int(((data['eR'] > 30.0) | (data['reject'] > 0)).sum()),
        'groups': {},
        'paired_raw': {},
        'paired_ray': {},
        'per_keypoint': {},
        'strata': {},
        'tail': {},
    }
    for name, block in masks.items():
        result['groups'][name] = {
            'points': int(block['all'].sum()),
            'ray_fraction': float(ray[block['all']].mean()),
            'raw': _stats(dark[block['all']]),
            'ray_visible': _stats(dark[block['ray']]),
            'ray_occluded': _stats(dark[block['occ']]),
        }
    # Within-frame paired group contrasts, raw and stratified by ray visibility.
    for a, b, key in (('far_plate', 'visible_plate', 'far_minus_visible_plate'),
                      ('attachment', 'visible_plate', 'attachment_minus_visible_plate')):
        for kind, suffix in (('all', 'raw'), ('ray', 'ray'), ('occ', 'occ')):
            va = _frame_group_mean(dark, masks[a][kind])
            vb = _frame_group_mean(dark, masks[b][kind])
            result['paired_' + ('raw' if kind == 'all' else 'ray')][
                key + '_' + suffix] = _bootstrap(va - vb)
    # Same physical keypoint when its plate is near vs far (ray-visible only).
    for kp in range(8):
        block = {}
        for name in ('visible_plate', 'far_plate'):
            for vis, vname in ((True, 'ray_visible'), (False, 'ray_occluded')):
                m = (labels[:, kp] == (0 if name == 'visible_plate' else 1)) & \
                    (ray[:, kp] == vis)
                block[f'{name}_{vname}'] = _stats(dark[m, kp])
        result['per_keypoint'][str(kp)] = block
    # Depth-gap strata: raw vs ray-visible group means and occlusion prevalence.
    for low, high in GAP_STRATA:
        frame_mask = (gap >= low) & (gap < high)
        if not frame_mask.any():
            continue
        block = {'frames': int(frame_mask.sum())}
        for name, gm in masks.items():
            all_m = gm['all'] & frame_mask[:, None]
            vis_m = gm['ray'] & frame_mask[:, None]
            occ_m = gm['occ'] & frame_mask[:, None]
            block[name] = {
                'points': int(all_m.sum()),
                'ray_fraction': float(ray[all_m].mean()) if all_m.any() else None,
                'raw_mean': float(dark[all_m].mean()) if all_m.any() else None,
                'ray_mean': float(dark[vis_m].mean()) if vis_m.any() else None,
                'occ_mean': float(dark[occ_m].mean()) if occ_m.any() else None,
            }
        result['strata'][f'{low:g}-{high:g}'] = block
    # Tail / contribution: who carries >10 px errors and total squared-ish error.
    over10 = dark > 10.0
    total_pts = dark.size
    over_count = int(over10.sum())
    over_occ = int((over10 & ~ray).sum())
    total_err = float(dark.sum())
    result['tail'] = {
        'points': int(total_pts),
        'gt10_points': over_count,
        'gt10_rate': float(over10.mean()),
        'gt10_share_ray_occluded': float(over_occ / over_count) if over_count else None,
        'gt10_share_on_corners': float((over10 & (labels < 2)).sum() / over_count)
        if over_count else None,
        'error_sum_share_ray_occluded': float(dark[~ray].sum() / total_err)
        if total_err else None,
        'error_sum_share_far_plate': float(dark[labels == 1].sum() / total_err)
        if total_err else None,
        'error_sum_share_attachment': float(dark[labels == 2].sum() / total_err)
        if total_err else None,
        'error_sum_share_visible_plate': float(dark[labels == 0].sum() / total_err)
        if total_err else None,
    }
    return result


def _aggregate_clean(per_seed, seeds=SEEDS):
    out = {'groups': {}, 'paired_raw': {}, 'paired_ray': {}, 'strata': {},
           'tail': {}, 'per_keypoint': {}}
    for name in GROUPS.values():
        out['groups'][name] = {}
        for key in ('raw', 'ray_visible', 'ray_occluded'):
            rows = [per_seed[str(s)]['groups'][name][key] for s in seeds]
            out['groups'][name][key] = {
                k: float(np.mean([r[k] for r in rows]))
                for k in ('mean', 'median', 'p95', 'gt10_rate')
            }
            out['groups'][name][key]['points'] = int(rows[0]['n'])
            out['groups'][name][key]['n_per_seed'] = [r['n'] for r in rows]
        out['groups'][name]['ray_fraction'] = float(
            np.mean([per_seed[str(s)]['groups'][name]['ray_fraction']
                     for s in seeds]))
    for kind in ('paired_raw', 'paired_ray'):
        for key in per_seed[str(seeds[0])][kind]:
            rows = [per_seed[str(s)][kind][key] for s in seeds]
            out[kind][key] = {
                'per_seed': rows,
                'mean_of_seed_means': float(np.mean([r['mean'] for r in rows])),
            }
    for gap_key in per_seed[str(seeds[0])]['strata']:
        out['strata'][gap_key] = {'frames': per_seed[str(seeds[0])]['strata'][gap_key]['frames']}
        for name in GROUPS.values():
            rows = [per_seed[str(s)]['strata'][gap_key][name] for s in seeds]
            out['strata'][gap_key][name] = {
                key: float(np.mean([r[key] for r in rows]))
                for key in ('ray_fraction', 'raw_mean', 'ray_mean', 'occ_mean')
            }
    for key in per_seed[str(seeds[0])]['tail']:
        vals = [per_seed[str(s)]['tail'][key] for s in seeds]
        if isinstance(vals[0], (int, float)):
            out['tail'][key] = float(np.mean(vals))
    for kp in per_seed[str(seeds[0])]['per_keypoint']:
        out['per_keypoint'][kp] = {}
        for key in per_seed[str(seeds[0])]['per_keypoint'][kp]:
            rows = [per_seed[str(s)]['per_keypoint'][kp][key] for s in seeds]
            out['per_keypoint'][kp][key] = float(np.mean([r.get('mean', float('nan')) for r in rows]))
    return out


def _load_stress_seed(seed, meta=None, s1_dir='results/diagnostics/s1'):
    folder = Path(s1_dir) / f'seed{seed}'
    points = pd.read_csv(folder / 'per_point.csv')
    frames = pd.read_csv(folder / 'per_frame.csv')
    if meta is not None:
        # The saved per_point tables were produced before a batching bug fix:
        # all frames in a 4-frame batch inherited the last frame's group label.
        # Rebuild group and ray visibility from the per-frame pose audit.
        index = {name: i for i, name in enumerate(meta['names'])}
        rows = np.asarray([index[str(name)] for name in points['filename']])
        kp = points['kp'].to_numpy(dtype=np.int64)
        labels = meta['labels'][rows, kp]
        ray = meta['ray'][rows, kp]
        points = points.assign(
            group=np.asarray([STRESS_GROUPS[int(v)] for v in labels]),
            ray_visible=ray,
        )
    return points, frames


def _analyze_stress(meta=None, seeds=SEEDS, s1_dir='results/diagnostics/s1'):
    rows = []
    f30_rows = []
    for seed in seeds:
        points, frames = _load_stress_seed(seed, meta=meta, s1_dir=s1_dir)
        for cond in sorted(points['condition'].unique()):
            s = points[points['condition'] == cond]
            for group in ('visible', 'backside', 'attachment'):
                sg = s[s['group'] == group]
                for rv, label in ((True, 'ray_visible'), (False, 'ray_occluded')):
                    q = sg[sg['ray_visible'] == rv]
                    if len(q) == 0:
                        continue
                    rows.append({
                        'seed': seed, 'condition': cond, 'group': group,
                        'visibility': label, 'n': len(q),
                        'mean': q['dark_error'].mean(),
                        'median': q['dark_error'].median(),
                        'p95': q['dark_error'].quantile(0.95),
                        'gt10_rate': (q['dark_error'] > 10.0).mean(),
                        'ray_fraction': sg['ray_visible'].mean(),
                    })
            # Raw and ray-visible attachment minus corners within a seed/condition.
            for mode in ('raw', 'ray_visible'):
                q = s if mode == 'raw' else s[s['ray_visible']]
                a = q[q['group'] == 'attachment']['dark_error']
                c = q[q['group'] != 'attachment']['dark_error']
                rows.append({
                    'seed': seed, 'condition': cond, 'group': 'contrast',
                    'visibility': mode, 'n': len(a),
                    'mean': a.mean() - c.mean(), 'median': np.nan,
                    'p95': np.nan, 'gt10_rate': np.nan, 'ray_fraction': np.nan,
                })
        for cond, block in frames.groupby('condition'):
            f30_rows.append({
                'seed': seed, 'condition': cond,
                'frames': int(len(block)), 'f30': int(block['f30'].sum()),
            })
    table = pd.DataFrame(rows)
    summary = {'by_condition': {}, 'f30': {}}
    for cond in sorted(table['condition'].unique()):
        sub = table[table['condition'] == cond]
        block = {}
        for group in ('visible', 'backside', 'attachment'):
            block[group] = {}
            for vis in ('ray_visible', 'ray_occluded'):
                x = sub[(sub['group'] == group) & (sub['visibility'] == vis)]
                if len(x):
                    block[group][vis] = {
                        'mean': float(x['mean'].mean()),
                        'gt10_rate': float(x['gt10_rate'].mean()),
                    }
            x = sub[(sub['group'] == group) & (sub['visibility'] == 'ray_visible')]
            if len(x):
                block[group]['ray_fraction'] = float(x['ray_fraction'].mean())
        for mode in ('raw', 'ray_visible'):
            x = sub[(sub['group'] == 'contrast') & (sub['visibility'] == mode)]
            block[f'attachment_minus_corners_{mode}'] = {
                'per_seed': [float(v) for v in x['mean'].tolist()],
                'mean': float(x['mean'].mean()),
            }
        summary['by_condition'][cond] = block
    for cond in sorted(set(r['condition'] for r in f30_rows)):
        vals = [r for r in f30_rows if r['condition'] == cond]
        summary['f30'][cond] = {
            'per_seed': [r['f30'] for r in vals],
            'frames_per_seed': vals[0]['frames'],
            'total': int(sum(r['f30'] for r in vals)),
        }
    # Per-keypoint clean/blur/box_shift/overexpose_shadow 3-seed means.
    summary['per_keypoint_conditions'] = {}
    for cond in ('clean', 'blur', 'box_shift_x10', 'overexpose_shadow'):
        vals = []
        for seed in seeds:
            points, _ = _load_stress_seed(seed, meta=meta, s1_dir=s1_dir)
            s = points[(points['condition'] == cond) & (points['ray_visible'])]
            vals.append(s.groupby('kp')['dark_error'].mean())
        summary['per_keypoint_conditions'][cond] = {
            str(k): float(np.mean([v.get(k, np.nan) for v in vals]))
            for k in range(D.NUM_KEYPOINTS)
        }
    return summary


def _analyze_v1p1(meta, arm='noflip_shift', seed=2025):
    """Same full-clean check on the current zznet_v1.1 seed 2025 run."""
    cfg = D.load_config(seed, arm)
    folder = Path('results/tables/baseline_s') / cfg.EXP_NAME / 'synthetic'
    mat_path = folder / 'per_sample_performance.mat'
    if not mat_path.is_file():
        return None
    mat = loadmat(mat_path)
    names = [str(str(v).strip()) for v in mat['filename'].ravel()]
    index = {name: i for i, name in enumerate(meta['names'])}
    rows = np.asarray([index[name] for name in names])
    dark = np.asarray(mat['dark_error_px'], dtype=np.float64)
    labels, ray = meta['labels'][rows], meta['ray'][rows]
    out = {'groups': {}, 'paired_raw': {}, 'paired_ray': {}}
    for gid, name in GROUPS.items():
        m = labels == gid
        out['groups'][name] = {
            'ray_fraction': float(ray[m].mean()),
            'raw': _stats(dark[m]),
            'ray_visible': _stats(dark[m & ray]),
            'ray_occluded': _stats(dark[m & ~ray]),
        }
    for a, b, key in ((1, 0, 'far_minus_visible_plate'),
                      (2, 0, 'attachment_minus_visible_plate')):
        ma, mb = labels == a, labels == b
        out['paired_raw'][key + '_raw'] = _bootstrap(
            _frame_group_mean(dark, ma) - _frame_group_mean(dark, mb))
        out['paired_ray'][key + '_ray'] = _bootstrap(
            _frame_group_mean(dark, ma & ray) - _frame_group_mean(dark, mb & ray))
    over10 = dark > 10.0
    out['tail'] = {
        'points': int(dark.size),
        'gt10_points': int(over10.sum()),
        'gt10_share_ray_occluded': float((over10 & ~ray).sum() / over10.sum())
        if over10.any() else None,
        'error_sum_share_ray_occluded': float(dark[~ray].sum() / dark.sum()),
    }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='results/diagnostics/s1_recheck')
    parser.add_argument('--arm', default='base')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--s1', default='results/diagnostics/s1')
    parser.add_argument('--rebuild-meta', action='store_true')
    parser.add_argument('--skip-full', action='store_true')
    args = parser.parse_args()
    out = D.ensure_dir(args.out)
    cfg = D.load_config(args.seeds[0], args.arm)
    payload = {'seeds': list(args.seeds), 'arm': args.arm,
               'source': 'frozen zznet-S weights'}
    if not args.skip_full:
        meta = _load_full_meta(cfg, out, rebuild=args.rebuild_meta)
        per_seed = {}
        for seed in args.seeds:
            data = _load_seed_clean(meta, seed, args.arm)
            per_seed[str(seed)] = _analyze_clean_seed(data)
            print(f'clean seed {seed} done', flush=True)
        payload['full_clean'] = {
            'per_seed': per_seed,
            'aggregate': _aggregate_clean(per_seed, args.seeds),
        }
        payload['v1p1_seed2025'] = _analyze_v1p1(meta, args.arm, args.seeds[0])
    payload['stress_recheck'] = _analyze_stress(
        meta if not args.skip_full else _load_full_meta(cfg, out),
        args.seeds, args.s1)
    D.write_json(out / 'analysis.json', payload)
    print(json.dumps(payload.get('full_clean', {}).get('aggregate', {}),
                     indent=2, ensure_ascii=False))
    print(json.dumps(payload['stress_recheck']['by_condition'],
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
