"""P2: zznet_v1.1 three-seed heatmap ensemble diagnostic.

Diagnostic only.  Frozen v1.1 checkpoints for seeds 2025/2026/2027, strict
spnv3 decode, synthetic validation and fixed synthetic stress frames only.
No HIL data, no training, no change to any reported table.

The ensemble follows the existing paper-dagger protocol: arithmetic mean of
the three models' 11x112x112 heatmaps, then the same UDP/DARK + plain EPnP
decode used for every single model.  The script also records seed-to-seed
keypoint dispersion as a teacher-reliability proxy so the distillation
premise can be checked before any training.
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

SEEDS = (2025, 2026, 2027)
DISPERSION_BINS = ((0.0, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 10.0),
                   (10.0, np.inf))


def _add_eval(row, prefix, result):
    row[f'{prefix}_er'] = result['er']
    row[f'{prefix}_et_norm'] = result['et_norm']
    row[f'{prefix}_epose'] = result['epose']
    row[f'{prefix}_fail30'] = result['fail30']
    row[f'{prefix}_j6'] = result['j6']
    row[f'{prefix}_pnp_fail'] = result['pnp_fail']
    row[f'{prefix}_dark_mean'] = result['dark_mean']
    row[f'{prefix}_n_dark_gt10'] = result['n_dark_gt10']


def run_condition(args, condition, models, cfg, split, camera, xyz,
                  indices, outdir, tag):
    rows = []
    batch = int(args.batch_frames)
    for start in range(0, len(indices), batch):
        batch_indices = indices[start:start + batch]
        crops, metas = C.load_frame_batch(
            cfg, split, camera, xyz, batch_indices, condition=condition,
            workers=args.load_workers)
        n = len(crops)
        heatmaps = []
        for model in models:
            heatmaps.append(D.forward_heatmaps(model, crops, args.device))
        ensemble_hm = np.mean(np.stack(heatmaps, axis=0), axis=0)
        for i in range(n):
            meta = metas[i]
            row = {'filename': meta['filename']}
            dark_list = []
            q_list = []
            seed_errors = []
            for seed, hms in zip(SEEDS, heatmaps):
                res = C.eval_heatmap(hms[i], meta, camera, xyz)
                _add_eval(row, f'seed{seed}', res)
                dark_list.append(res['dark_px'])
                q_list.append(res['q_pred'])
                seed_errors.append(res['er'])
            res_ens = C.eval_heatmap(ensemble_hm[i], meta, camera, xyz)
            _add_eval(row, 'ensemble', res_ens)
            spread_mean, spread_max, spread_frac = C.keypoint_spread(dark_list)
            row['seed_kp_spread_mean_px'] = spread_mean
            row['seed_kp_spread_max_px'] = spread_max
            row['seed_kp_spread_frac_gt10'] = spread_frac
            row['seed_pose_dispersion_deg'] = C.pose_dispersion_deg(q_list)
            row['seed_mean_er'] = float(np.nanmean(seed_errors))
            row['seed_min_er'] = float(np.nanmin(seed_errors))
            row['seed_max_er'] = float(np.nanmax(seed_errors))
            row['seed_fail30_any'] = bool(any(
                bool(row[f'seed{s}_fail30']) for s in SEEDS))
            row['seed_fail30_all'] = bool(all(
                bool(row[f'seed{s}_fail30']) for s in SEEDS))
            rows.append(row)
        if (start + n) % 512 == 0 or start + n == len(indices):
            print(f'P2 {tag}: {start + n}/{len(indices)} frames', flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(osp.join(outdir, f'per_frame_{tag}.csv'), index=False)
    prefixes = [f'seed{s}' for s in SEEDS] + ['ensemble']
    summary = {
        'tag': tag,
        'condition': condition,
        'frames': int(len(frame)),
        'metrics': {p: C.summarize_column(frame, p) for p in prefixes},
        'paired_vs_each_seed': {
            f'seed{s}': C.paired_compare(frame, f'seed{s}', 'ensemble')
            for s in SEEDS
        },
        'ensemble_vs_seed_mean_error': C.bootstrap_paired(
            frame['ensemble_er'].to_numpy(dtype=np.float64)
            - frame['seed_mean_er'].to_numpy(dtype=np.float64)),
        'frame_fraction_ensemble_better_than_seed_mean': float(
            (frame['ensemble_er'].to_numpy(dtype=np.float64)
             < frame['seed_mean_er'].to_numpy(dtype=np.float64)).mean()),
        'oracle_min_seed_error_mean': float(
            frame['seed_min_er'].to_numpy(dtype=np.float64).mean()),
        'failure_relation': {},
        'dispersion_bins': {},
    }
    ens_f = frame['ensemble_fail30'].astype(bool).to_numpy()
    any_seed_f = frame['seed_fail30_any'].astype(bool).to_numpy()
    all_seed_f = frame['seed_fail30_all'].astype(bool).to_numpy()
    summary['failure_relation'] = {
        'any_seed_f30': int(any_seed_f.sum()),
        'all_seeds_f30': int(all_seed_f.sum()),
        'ensemble_f30': int(ens_f.sum()),
        'ensemble_f30_when_any_seed_f30': int((ens_f & any_seed_f).sum()),
        'ensemble_passes_when_any_seed_f30': int((~ens_f & any_seed_f).sum()),
        'ensemble_fails_when_all_seeds_pass': int((ens_f & ~any_seed_f).sum()),
        'ensemble_passes_when_all_seeds_f30': int((~ens_f & all_seed_f).sum()),
        'ensemble_fails_when_all_seeds_f30': int((ens_f & all_seed_f).sum()),
    }
    for low, high in DISPERSION_BINS:
        mask = ((frame['seed_kp_spread_mean_px'] >= low)
                & (frame['seed_kp_spread_mean_px'] < high)).to_numpy()
        if not mask.any():
            continue
        key = f'{low:g}-{high:g}'
        sub = frame.loc[mask]
        summary['dispersion_bins'][key] = {
            'frames': int(mask.sum()),
            'seed_mean_er': float(sub['seed_mean_er'].mean()),
            'ensemble_er': float(sub['ensemble_er'].mean()),
            'diff_ensemble_minus_seed_mean': float(
                (sub['ensemble_er'] - sub['seed_mean_er']).mean()),
            'seed_fail30_any': int(sub['seed_fail30_any'].astype(bool).sum()),
            'ensemble_fail30': int(sub['ensemble_fail30'].astype(bool).sum()),
        }
    return frame, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', default='noflip_shift')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-frames', type=int, default=16)
    parser.add_argument('--load-workers', type=int, default=4)
    parser.add_argument('--datasets', default='clean_full,stress512,stress2048')
    parser.add_argument('--stress512-manifest',
                        default='results/diagnostics/stress/manifest.json')
    parser.add_argument('--stress2048-manifest',
                        default='results/diagnostics/nearside_stress/manifest.json')
    parser.add_argument('--stress2048-frames', type=int, default=2048)
    parser.add_argument('--limit-frames', type=int, default=0)
    parser.add_argument('--out', default='results/diagnostics/p2_ensemble')
    args = parser.parse_args()

    outdir = D.ensure_dir(args.out)
    cfg = None
    models = []
    weights = []
    for seed in SEEDS:
        cfg_s, model_s, weight_s = D.load_model(seed, args.device, args.arm)
        if cfg is None:
            cfg = cfg_s
        models.append(model_s)
        weights.append(str(weight_s))
    split = D.load_split(cfg)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)

    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    payload = {
        'version': 'diag-p2-ensemble-v1-20261217',
        'purpose': 'three-seed v1.1 heatmap ensemble vs single models '
                   '(diagnostic only, no training)',
        'seeds': list(SEEDS),
        'arm': args.arm,
        'weights': weights,
        'datasets': {},
    }
    for dataset in datasets:
        payload['datasets'][dataset] = {}
        if dataset == 'clean_full':
            indices = list(range(len(split)))
            if args.limit_frames:
                indices = indices[:args.limit_frames]
            frame, summary = run_condition(
                args, None, models, cfg, split, camera, xyz, indices,
                outdir, 'clean_full')
            payload['datasets'][dataset]['conditions'] = {
                'clean': {k: v for k, v in summary.items()
                          if k not in ('tag', 'condition')}}
        elif dataset == 'stress512':
            indices, manifest = C.read_manifest_indices(
                args.stress512_manifest, args.limit_frames or None)
            for condition in D.STRESS:
                frame, summary = run_condition(
                    args, condition, models, cfg, split, camera, xyz,
                    indices, outdir, f'stress512_{condition}')
                payload['datasets'][dataset].setdefault('conditions', {})[
                    condition] = {k: v for k, v in summary.items()
                                  if k not in ('tag', 'condition')}
        elif dataset == 'stress2048':
            indices, manifest = C.read_manifest_indices(
                args.stress2048_manifest,
                args.limit_frames or args.stress2048_frames)
            condition = 'overexpose_shadow'
            frame, summary = run_condition(
                args, condition, models, cfg, split, camera, xyz, indices,
                outdir, 'stress2048_overexpose_shadow')
            payload['datasets'][dataset]['conditions'] = {
                condition: {k: v for k, v in summary.items()
                            if k not in ('tag', 'condition')}}
        else:
            raise SystemExit(f'unknown dataset {dataset}')
        conds = payload['datasets'][dataset]['conditions']
        for cond, s in conds.items():
            print(f'P2 {dataset}/{cond}: '
                  f'seed_mean E_q {np.mean([s["metrics"][f"seed{x}"]["er_mean"] for x in SEEDS]):.4f} '
                  f'F30 {[s["metrics"][f"seed{x}"]["fail30_count"] for x in SEEDS]} | '
                  f'ens E_q {s["metrics"]["ensemble"]["er_mean"]:.4f} '
                  f'F30 {s["metrics"]["ensemble"]["fail30_count"]}', flush=True)
    D.write_json(osp.join(outdir, 'summary.json'), C.json_safe(payload))
    print(json.dumps(C.json_safe(payload), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
