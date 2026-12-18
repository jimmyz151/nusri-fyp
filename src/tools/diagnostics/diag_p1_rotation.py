"""P1: four-rotation (0/90/180/270) heatmap TTA diagnostic.

Diagnostic only.  Frozen zznet_v1.1 seed-2025 weights, strict spnv3 decode,
fixed synthetic validation / stress frames, no HIL data, no training, no
change to any reported table.

For each frame the 448 crop is rotated by k*90 degrees (exact integer
rotation, no interpolation), the model predicts 11 heatmaps, each heatmap is
rotated back by -k*90 degrees on the 112x112 grid (exact permutation consistent
with UDP scale), then decoded/fused.  Keypoint channel identity is never
permuted.  The fused heatmap is the arithmetic mean (primary) and a
per-channel peak-magnitude weighted mean (secondary sensitivity).
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os.path as osp

import numpy as np
import pandas as pd

import _init_paths
import diag_lib as D
import diag_p_common as C

ROTATIONS = (0, 1, 2, 3)


def _fuse_weighted(stack):
    # stack: [4,11,112,112]; per-keypoint confidence weight from channel peak.
    peaks = stack.reshape(stack.shape[0], stack.shape[1], -1).max(axis=2)
    w = np.maximum(peaks, 0.0) + 1e-6
    w = w / w.sum(axis=0, keepdims=True)
    return np.sum(stack * w[:, :, None, None], axis=0)


def _add_eval(row, prefix, result):
    row[f'{prefix}_er'] = result['er']
    row[f'{prefix}_et_norm'] = result['et_norm']
    row[f'{prefix}_epose'] = result['epose']
    row[f'{prefix}_fail30'] = result['fail30']
    row[f'{prefix}_j6'] = result['j6']
    row[f'{prefix}_pnp_fail'] = result['pnp_fail']
    row[f'{prefix}_dark_mean'] = result['dark_mean']
    row[f'{prefix}_n_dark_gt10'] = result['n_dark_gt10']


def run_condition(args, condition, model, cfg, split, camera, xyz,
                  indices, outdir):
    rows = []
    batch = int(args.batch_frames)
    for start in range(0, len(indices), batch):
        batch_indices = indices[start:start + batch]
        crops, metas = C.load_frame_batch(
            cfg, split, camera, xyz, batch_indices, condition=condition,
            workers=args.load_workers)
        n = len(crops)
        aligned = [[None] * 4 for _ in range(n)]
        for k in ROTATIONS:
            rotated = [np.ascontiguousarray(np.rot90(c, k, axes=(0, 1)))
                       for c in crops]
            hms = D.forward_heatmaps(model, rotated, args.device)
            for i in range(n):
                aligned[i][k] = np.ascontiguousarray(
                    np.rot90(hms[i], -k, axes=(1, 2)))
        for i in range(n):
            meta = metas[i]
            hm_stack = np.stack([aligned[i][k] for k in ROTATIONS], axis=0)
            fused_mean = hm_stack.mean(axis=0)
            fused_weighted = _fuse_weighted(hm_stack)
            row = {'filename': meta['filename']}
            dark_list = []
            q_list = []
            for k in ROTATIONS:
                result = C.eval_heatmap(aligned[i][k], meta, camera, xyz)
                _add_eval(row, f'rot{k}', result)
                dark_list.append(result['dark_px'])
                q_list.append(result['q_pred'])
            res_mean = C.eval_heatmap(fused_mean, meta, camera, xyz)
            _add_eval(row, 'fused_mean', res_mean)
            res_weighted = C.eval_heatmap(fused_weighted, meta, camera, xyz)
            _add_eval(row, 'fused_weighted', res_weighted)
            spread_mean, spread_max, spread_frac = C.keypoint_spread(dark_list)
            row['kp_spread_mean_px'] = spread_mean
            row['kp_spread_max_px'] = spread_max
            row['kp_spread_frac_gt10'] = spread_frac
            row['pose_dispersion_deg'] = C.pose_dispersion_deg(q_list)
            rows.append(row)
        if (start + n) % 256 == 0 or start + n == len(indices):
            print(f'P1 {condition}: {start + n}/{len(indices)} frames',
                  flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(osp.join(outdir, f'per_frame_{condition}.csv'), index=False)

    prefixes = [f'rot{k}' for k in ROTATIONS] + ['fused_mean', 'fused_weighted']
    summary = {
        'condition': condition,
        'frames': int(len(frame)),
        'metrics': {p: C.summarize_column(frame, p) for p in prefixes},
        'paired_vs_rot0': {
            p: C.paired_compare(frame, 'rot0', p)
            for p in ['rot1', 'rot2', 'rot3', 'fused_mean', 'fused_weighted']
        },
        'dispersion': {
            col: D.summarize_errors(frame[col].to_numpy(dtype=np.float64))
            for col in ['kp_spread_mean_px', 'kp_spread_max_px',
                        'kp_spread_frac_gt10', 'pose_dispersion_deg']
        },
        'failure_sets': {},
    }
    sets = {p: set(frame.loc[frame[f'{p}_fail30'].astype(bool), 'filename'])
            for p in prefixes}
    base = sets['rot0']
    summary['failure_sets'] = {
        'counts_per_predictor': {p: len(s) for p, s in sets.items()},
        'pairwise_overlap_with_rot0': {
            p: len(base & sets[p]) for p in prefixes if p != 'rot0'},
        'rot_set_intersection_all4': len(set.intersection(
            *[sets[f'rot{k}'] for k in ROTATIONS])),
        'rot_set_union_all4': len(set.union(
            *[sets[f'rot{k}'] for k in ROTATIONS])),
        'n_rotations_failed_histogram': {
            str(int(k)): int(c) for k, c in
            pd.Series(frame[[f'rot{k}_fail30' for k in ROTATIONS]]
                      .astype(bool).sum(axis=1)).value_counts().sort_index().items()
        },
        'rot0_f30_total': int(len(base)),
        'rot0_f30_rescued_by_fused_mean': int(
            sum(1 for fn in base
                if not frame.loc[frame.filename == fn,
                                 'fused_mean_fail30'].iloc[0])),
        'rot0_f30_rescued_by_fused_weighted': int(
            sum(1 for fn in base
                if not frame.loc[frame.filename == fn,
                                 'fused_weighted_fail30'].iloc[0])),
    }
    # Per-rotation rescue on the original (0-degree) severe-failure set.
    rescue = {}
    for k in ROTATIONS:
        rescued = int(sum(
            1 for fn in base
            if not frame.loc[frame.filename == fn, f'rot{k}_fail30'].iloc[0]))
        newly = int(sum(
            1 for fn in frame.loc[~frame['rot0_fail30'].astype(bool), 'filename']
            if frame.loc[frame.filename == fn, f'rot{k}_fail30'].iloc[0]))
        rescue[f'rot{k}'] = {'rescued_from_rot0_f30': rescued,
                             'new_f30_vs_rot0': newly}
    for p in ['fused_mean', 'fused_weighted']:
        rescued = int(sum(
            1 for fn in base
            if not frame.loc[frame.filename == fn, f'{p}_fail30'].iloc[0]))
        newly = int(sum(
            1 for fn in frame.loc[~frame['rot0_fail30'].astype(bool), 'filename']
            if frame.loc[frame.filename == fn, f'{p}_fail30'].iloc[0]))
        rescue[p] = {'rescued_from_rot0_f30': rescued,
                     'new_f30_vs_rot0': newly}
    summary['failure_sets']['rescue_new_vs_rot0'] = rescue
    # Rescue by changing input direction alone (any non-zero rotation).
    any_rot_rescue = 0
    any_rot_under10 = 0
    for fn in base:
        row = frame.loc[frame.filename == fn].iloc[0]
        if any(not bool(row[f'rot{k}_fail30']) for k in (1, 2, 3)):
            any_rot_rescue += 1
        if any(float(row[f'rot{k}_er']) <= 10.0 for k in (1, 2, 3)):
            any_rot_under10 += 1
    summary['failure_sets']['rot0_f30_rescued_by_any_nonzero_rotation'] = \
        int(any_rot_rescue)
    summary['failure_sets']['rot0_f30_any_nonzero_rotation_le10deg'] = \
        int(any_rot_under10)
    # Dispersion on rot0 F30 vs non-F30 frames.
    f30_mask = frame['rot0_fail30'].astype(bool)
    summary['dispersion_by_rot0_f30'] = {
        'f30': {col: D.summarize_errors(
            frame.loc[f30_mask, col].to_numpy(dtype=np.float64))
            for col in ['kp_spread_mean_px', 'kp_spread_max_px',
                        'pose_dispersion_deg']},
        'non_f30': {col: D.summarize_errors(
            frame.loc[~f30_mask, col].to_numpy(dtype=np.float64))
            for col in ['kp_spread_mean_px', 'kp_spread_max_px',
                        'pose_dispersion_deg']},
    }
    # Save the original severe-failure cases with per-rotation / fused errors.
    cols = ['filename']
    for p in prefixes:
        cols += [f'{p}_er', f'{p}_fail30', f'{p}_j6', f'{p}_dark_mean']
    cols += ['kp_spread_mean_px', 'pose_dispersion_deg']
    cases = frame.loc[f30_mask, [c for c in cols if c in frame.columns]]
    cases.to_csv(osp.join(outdir, f'rot0_f30_cases_{condition}.csv'), index=False)
    return frame, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--arm', default='noflip_shift')
    parser.add_argument('--manifest',
                        default='results/diagnostics/nearside_stress/manifest.json')
    parser.add_argument('--frames', type=int, default=2048)
    parser.add_argument('--conditions', default='overexpose_shadow,clean')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-frames', type=int, default=16)
    parser.add_argument('--load-workers', type=int, default=4)
    parser.add_argument('--out', default='results/diagnostics/p1_rotation_tta')
    args = parser.parse_args()

    outdir = D.ensure_dir(args.out)
    cfg, model, weight = D.load_model(args.seed, args.device, args.arm)
    split = D.load_split(cfg)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    indices, manifest = C.read_manifest_indices(args.manifest, args.frames)
    conditions = [c.strip() for c in args.conditions.split(',') if c.strip()]
    payload = {
        'version': 'diag-p1-rotation-v1-20261217',
        'purpose': 'four-rotation heatmap fusion diagnostic (no training)',
        'seed': int(args.seed),
        'arm': args.arm,
        'weight': str(weight),
        'manifest': args.manifest,
        'frames': int(len(indices)),
        'rotation_degrees': [0, 90, 180, 270],
        'fusion': 'arithmetic mean of inverse-rotated heatmaps (primary); '
                  'per-keypoint peak-weighted mean (secondary)',
        'conditions': conditions,
        'conditions_summary': {},
    }
    for condition in conditions:
        frame, summary = run_condition(
            args, condition, model, cfg, split, camera, xyz, indices, outdir)
        payload['conditions_summary'][condition] = summary
        print(f'P1 {condition}: rot0 E_q {summary["metrics"]["rot0"]["er_mean"]:.4f}'
              f' F30 {summary["metrics"]["rot0"]["fail30_count"]} | '
              f'fused_mean E_q {summary["metrics"]["fused_mean"]["er_mean"]:.4f}'
              f' F30 {summary["metrics"]["fused_mean"]["fail30_count"]} | '
              f'rescued(any rot) '
              f'{summary["failure_sets"]["rot0_f30_rescued_by_any_nonzero_rotation"]}'
              f'/{summary["failure_sets"]["rot0_f30_total"]}', flush=True)
    D.write_json(osp.join(outdir, 'summary.json'), C.json_safe(payload))
    print(json.dumps({c: {
        'metrics': payload['conditions_summary'][c]['metrics'],
        'failure_sets': payload['conditions_summary'][c]['failure_sets'],
    } for c in conditions}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
