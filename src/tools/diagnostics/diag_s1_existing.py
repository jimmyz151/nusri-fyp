"""S1 on the existing three-seed synthetic per-sample results (no GPU).

The frozen baseline already stores ``peak_error_px``, ``dark_error_px``,
``dark_step_px`` and ``reprojection_px`` for all 11,994 synthetic validation
frames (three seeds).  This script aligns those rows by filename with the
validation CSV, recomputes the visible/backside/attachment group from the GT
pose, and reports group errors, PCK and the paired backside-minus-visible
difference.  Candidate-peak recall is not in the old files; the stress script
``diag_s1.py`` provides it.

Outputs under ``results/diagnostics/s1_clean/``.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import _init_paths
import diag_lib as D
from utils.roi import square_expand_box

SEEDS = (2025, 2026, 2027)
GROUPS = {0: 'visible', 1: 'backside', 2: 'attachment'}
PCK_PX = (5.0, 10.0, 20.0)
PCK_NORM = (0.02, 0.05)
GAP_STRATA = ((0.0, 0.02), (0.02, 0.10), (0.10, np.inf))


def _side_in_crop(gt_px, out_size=448):
    box = square_expand_box(np.r_[gt_px.min(axis=0), gt_px.max(axis=0)], 1.2, 1.0)
    side_x = max(box[2] - box[0], 1e-6)
    sx = out_size / side_x
    crop = (gt_px - box[0]) * sx
    return float(max(np.ptp(crop[:, 0]), np.ptp(crop[:, 1])))


def _load_seed(cfg, seed):
    folder = Path('results/tables/baseline_s') / (
        f'zznet-S_baseline_v1_261213_seed{seed}') / 'synthetic'
    mat = loadmat(folder / 'per_sample_performance.mat')
    split = D.load_split(cfg)
    names = [str(str(v).strip()) for v in mat['filename'].ravel()]
    index = {str(name): i for i, name in enumerate(split.iloc[:, 0])}
    rows = np.asarray([index[name] for name in names])
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)

    count = len(names)
    group = np.empty((count, D.NUM_KEYPOINTS), dtype=np.int8)
    gap = np.empty(count, dtype=np.float64)
    side = np.empty(count, dtype=np.float64)
    for i, row_index in enumerate(rows):
        row = split.iloc[int(row_index)]
        q = np.asarray(row[5:9], dtype=np.float64)
        t = np.asarray(row[9:12], dtype=np.float64)
        rotation = D.rot_from_quat(q)
        depth = (rotation @ xyz.T + t[:, None])[2]
        labels, _, _, depth_gap = D.group_labels(depth)
        group[i] = labels
        gap[i] = depth_gap
        side[i] = _side_in_crop(D.project_gt(row, camera, xyz))
    return {
        'names': names,
        'peak': np.asarray(mat['peak_error_px'], dtype=np.float64),
        'dark': np.asarray(mat['dark_error_px'], dtype=np.float64),
        'step': np.asarray(mat['dark_step_px'], dtype=np.float64),
        'reproj': np.asarray(mat['reprojection_px'], dtype=np.float64),
        'eR': np.asarray(mat['heat_eR'], dtype=np.float64).ravel(),
        'reject': np.asarray(mat['h_reject'], dtype=np.float64).ravel(),
        'group': group,
        'gap': gap,
        'side': side,
    }


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {'n': 0}
    return {'n': int(values.size), 'mean': float(values.mean()),
            'median': float(np.median(values)),
            'p95': float(np.percentile(values, 95))}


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
    return {'n': int(values.size), 'mean': float(values.mean()),
            'low': float(np.percentile(means, 2.5)),
            'high': float(np.percentile(means, 97.5))}


def _summarize(seed_data):
    peak, dark = seed_data['peak'], seed_data['dark']
    group, gap, side = seed_data['group'], seed_data['gap'], seed_data['side']
    eR, reject = seed_data['eR'], seed_data['reject']
    count = dark.shape[0]
    f30 = (eR > 30.0) | (reject > 0)
    out = {
        'frames': int(count),
        'f30_count': int(f30.sum()),
        'f30_rate': float(f30.mean()),
        'reject_count': int((reject > 0).sum()),
        'f30_worst_group': {},
        'groups': {},
        'strata': {},
        'paired': {},
    }
    # Which group carries the single largest point error on F30 frames?
    frame_group = np.empty((count, 3), dtype=np.float64)
    for g in (0, 1, 2):
        mask = group == g
        frame_group[:, g] = np.where(mask.any(axis=1),
                                     np.where(mask, dark, -np.inf).max(axis=1),
                                     np.nan)
    if f30.any():
        worst = np.nanargmax(frame_group[f30], axis=1)
        for g in (0, 1, 2):
            out['f30_worst_group'][GROUPS[g]] = int((worst == g).sum())

    for g in (0, 1, 2):
        mask = group == g
        values = dark[mask]
        peak_values = peak[mask]
        normalized = values / np.maximum(np.repeat(side[:, None], D.NUM_KEYPOINTS,
                                                   axis=1)[mask], 1e-6)
        block = {
            'points': int(values.size),
            'frames_with_group': int(mask.any(axis=1).sum()),
            'dark_error': _stats(values),
            'peak_error': _stats(peak_values),
            'dark_step': _stats(seed_data['step'][mask]),
            'reprojection': _stats(seed_data['reproj'][mask]),
        }
        for tau in PCK_PX:
            block[f'pck_{int(tau)}'] = float((values <= tau).mean())
        for tau in PCK_NORM:
            block[f'pck_norm_{tau:g}'.replace('.', '')] = float(
                (normalized <= tau).mean())
        out['groups'][GROUPS[g]] = block

    for low, high in GAP_STRATA:
        subset = (gap >= low) & (gap < high)
        if not subset.any():
            continue
        key = f'{low:g}-{high:g}'
        out['strata'][key] = {'frames': int(subset.sum())}
        for g in (0, 1, 2):
            mask = subset[:, None] & (group == g)
            values = dark[mask]
            out['strata'][key][GROUPS[g]] = {
                'points': int(values.size),
                'dark_mean': float(values.mean()) if values.size else None,
                'pck_10': float((values <= 10.0).mean()) if values.size else None,
            }

    # Within-frame paired contrast: backside minus visible, attachment minus visible.
    for g_a, g_b, name in ((1, 0, 'backside_minus_visible'),
                           (2, 0, 'attachment_minus_visible')):
        a = np.where((group == g_a).any(axis=1)[:, None],
                     np.where(group == g_a, dark, np.nan), np.nan)
        b = np.where((group == g_b).any(axis=1)[:, None],
                     np.where(group == g_b, dark, np.nan), np.nan)
        with np.errstate(invalid='ignore'):
            diff = np.nanmean(a, axis=1) - np.nanmean(b, axis=1)
        out['paired'][name] = _bootstrap(diff)
    # J6 and J6 x F30 use the DARK decode, exactly like the reported mechanism block.
    j6 = (dark > 10.0).sum(axis=1) >= 6
    out['j6'] = {'count': int(j6.sum()), 'rate': float(j6.mean())}
    out['j6_f30'] = {
        'none': int((~j6 & ~f30).sum()),
        'j6_only': int((j6 & ~f30).sum()),
        'f30_only': int((~j6 & f30).sum()),
        'both': int((j6 & f30).sum()),
    }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='results/diagnostics/s1_clean')
    args = parser.parse_args()
    cfg = D.load_config(SEEDS[0])
    out = D.ensure_dir(args.out)
    per_seed = {}
    for seed in SEEDS:
        data = _load_seed(cfg, seed)
        summary = _summarize(data)
        per_seed[str(seed)] = summary
        D.write_json(out / f'seed{seed}.json', summary)
        print(f'seed {seed}: frames {summary["frames"]}, '
              f'f30 {summary["f30_count"]}', flush=True)
    keys = ('dark_error', 'pck_10', 'pck_norm_005')
    aggregate = {'seeds': list(SEEDS), 'source': 'existing per-sample .mat',
                 'groups': {}}
    for group in GROUPS.values():
        block = {}
        for key in keys:
            values = []
            for seed in SEEDS:
                node = per_seed[str(seed)]['groups'][group]
                values.append(node['dark_error']['mean'] if key == 'dark_error'
                              else node[key])
            values = np.asarray(values, dtype=np.float64)
            block[key + '_mean'] = float(values.mean())
            block[key + '_std_ddof1'] = float(values.std(ddof=1))
        aggregate['groups'][group] = block
    aggregate['paired'] = {}
    for name in ('backside_minus_visible', 'attachment_minus_visible'):
        rows = [per_seed[str(seed)]['paired'][name] for seed in SEEDS]
        aggregate['paired'][name] = {
            'per_seed': rows,
            'mean_of_seed_means': float(np.mean([row['mean'] for row in rows])),
        }
    D.write_json(out / 'summary.json', aggregate)
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
