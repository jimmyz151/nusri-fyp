"""Near-side-view severe-failure replication diagnostic.

This is an offline diagnostic only: frozen zznet-S weights, strict spnv3
decode, no training and no change to any reported table.  Two stages:

* ``clean``  reuses the existing three-seed full synthetic validation
  per-sample ``.mat`` files (11,994 frames per seed) and stratifies F30 by the
  pre-existing near-side-view proxy ``depth_gap < 0.02 m`` and by the actual
  plane-edge angle derived from the GT pose.
* ``stress`` runs frozen forward passes on a fixed larger synthetic stress
  subset (manifest under results/diagnostics/nearside_stress) under a single
  pre-registered stress condition (default ``overexpose_shadow``).

Pre-registered near-side strata (fixed before inspecting the larger run):
    primary   depth_gap < 0.02 m      (identical to the 2026-12-14 report)
    mid       0.02 <= depth_gap < 0.10 m
    far       depth_gap >= 0.10 m
    sensitivity plane-edge angle >= 85 deg, 80-85 deg, < 80 deg

Seeds are repeated predictions on the same images, not independent samples.
The summary therefore reports both frame x seed events and image-level
"any-seed F30" counts, with Fisher exact tests on independent images.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
import os.path as osp
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import fisher_exact

import _init_paths
import diag_lib as D
from utils.postprocess import project_keypoints

SEEDS = (2025, 2026, 2027)
GROUP_NAMES = {0: 'visible', 1: 'backside', 2: 'attachment'}
GAP_STRATA = (
    ('gap_lt_0p02', 0.0, 0.02),
    ('gap_0p02_0p10', 0.02, 0.10),
    ('gap_ge_0p10', 0.10, np.inf),
)
ANGLE_STRATA = (
    ('angle_ge_85', 85.0, 90.0),
    ('angle_80_85', 80.0, 85.0),
    ('angle_lt_80', 0.0, 80.0),
)


def _split_root(cfg):
    return osp.join(cfg.DATASET.ROOT, cfg.DATASET.DATANAME)


def _plane_normal(xyz):
    points = np.asarray(xyz[list(D.UPPER_PANEL)], dtype=np.float64)
    _, _, vt = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    normal = vt[-1]
    return normal / (np.linalg.norm(normal) + 1e-12)


def _geometry(cfg, split, indices=None):
    """GT-derived group labels, depth gap and plane-edge angle per frame."""
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    normal_obj = _plane_normal(xyz)
    if indices is None:
        indices = range(len(split))
    labels_all, gap_all, angle_all = [], [], []
    for index in indices:
        row = split.iloc[int(index)]
        q = np.asarray(row[5:9], dtype=np.float64)
        t = np.asarray(row[9:12], dtype=np.float64)
        rotation = D.rot_from_quat(q)
        depth = (rotation @ xyz.T + t[:, None])[2]
        labels, _, _, gap = D.group_labels(depth)
        normal_cam = rotation @ normal_obj
        cos_edge = float(np.clip(abs(normal_cam[2]), 0.0, 1.0))
        angle = float(np.degrees(np.arccos(cos_edge)))
        labels_all.append(labels)
        gap_all.append(float(gap))
        angle_all.append(angle)
    return {
        'labels': np.asarray(labels_all, dtype=np.int8),
        'gap': np.asarray(gap_all, dtype=np.float64),
        'angle': np.asarray(angle_all, dtype=np.float64),
        'camera': camera,
        'xyz': xyz,
    }


def _frame_row(filename, seed, f30, pnp_fail, pose_error, gap, angle,
               j6, n_dark_gt10, worst_group, group_means, peak_mean=None,
               dark_mean=None):
    row = {
        'filename': filename,
        'seed': int(seed),
        'f30': bool(f30),
        'pnp_fail': bool(pnp_fail),
        'pose_error_deg': float(pose_error) if np.isfinite(pose_error) else np.nan,
        'depth_gap': float(gap),
        'edge_angle_deg': float(angle),
        'j6': bool(j6),
        'n_dark_gt10': int(n_dark_gt10),
        'worst_group': GROUP_NAMES[int(worst_group)],
    }
    for g in (0, 1, 2):
        row[f'dark_{GROUP_NAMES[g]}'] = float(group_means[g])
    if peak_mean is not None:
        row['peak_mean'] = float(peak_mean)
    if dark_mean is not None:
        row['dark_mean'] = float(dark_mean)
    return row


def _group_meta(dark, labels):
    """Per-frame group mean/max errors and worst-group id from dark [11]."""
    group_means = np.array([dark[labels == g].mean() if (labels == g).any()
                            else np.nan for g in (0, 1, 2)], dtype=np.float64)
    group_max = np.array([dark[labels == g].max() if (labels == g).any()
                          else -np.inf for g in (0, 1, 2)], dtype=np.float64)
    worst = int(np.argmax(group_max))
    return group_means, worst


def _summarize_seed(frame):
    out = {
        'frames': int(len(frame)),
        'f30_count': int(frame['f30'].sum()),
        'f30_rate': float(frame['f30'].mean()),
        'pnp_fail': int(frame['pnp_fail'].sum()),
        'j6_count': int(frame['j6'].sum()),
        'j6_rate': float(frame['j6'].mean()),
        'j6_f30_count': int((frame['j6'] & frame['f30']).sum()),
        'f30_with_j6': int((frame['f30'] & frame['j6']).sum()),
        'f30_worst_group': frame.loc[frame['f30'], 'worst_group']
                              .value_counts().to_dict(),
        'strata': {},
    }
    for name, low, high in GAP_STRATA:
        mask = (frame['depth_gap'] >= low) & (frame['depth_gap'] < high)
        out['strata'][name] = _stratum_block(frame, mask)
    # The last gap stratum uses [0.10, inf); keep the same key conventions.
    for name, low, high in ANGLE_STRATA:
        mask = (frame['edge_angle_deg'] >= low) & (
            frame['edge_angle_deg'] <= high if high == 90.0
            else frame['edge_angle_deg'] < high)
        out['strata'][name] = _stratum_block(frame, mask)
    return out


def _stratum_block(frame, mask):
    sub = frame[mask]
    if sub.empty:
        return {'frames': 0, 'f30_count': 0, 'f30_rate': None}
    f30 = sub['f30']
    return {
        'frames': int(len(sub)),
        'f30_count': int(f30.sum()),
        'f30_rate': float(f30.mean()),
        'j6_count': int(sub['j6'].sum()),
        'j6_rate': float(sub['j6'].mean()),
        'f30_with_j6': int((f30 & sub['j6']).sum()),
        'f30_worst_group': sub.loc[f30, 'worst_group'].value_counts().to_dict(),
        'dark_visible_mean': float(sub['dark_visible'].mean()),
        'dark_backside_mean': float(sub['dark_backside'].mean()),
        'dark_attachment_mean': float(sub['dark_attachment'].mean()),
        'edge_angle_median': float(sub['edge_angle_deg'].median()),
    }


def _summarize_images(frames_by_seed, stratum_name, low, high):
    """Image-level any/all-seed F30 counts and Fisher exact near vs rest."""
    first_seed = sorted(frames_by_seed)[0]
    base = frames_by_seed[first_seed][
        ['filename', 'depth_gap', 'edge_angle_deg']].copy()
    f30_counts = {}
    for seed, frame in frames_by_seed.items():
        f30_counts[seed] = frame.set_index('filename')['f30']
    f30 = pd.DataFrame(f30_counts)
    f30_any = f30.any(axis=1)
    f30_all = f30.all(axis=1)
    if stratum_name.startswith('gap_'):
        mask = (base['depth_gap'] >= low) & (base['depth_gap'] < high)
    else:
        mask = (base['edge_angle_deg'] >= low) & (
            base['edge_angle_deg'] <= high if high == 90.0
            else base['edge_angle_deg'] < high)
    near_any = int(f30_any[mask.values].sum())
    far_any = int(f30_any[~mask.values].sum())
    near_n = int(mask.sum())
    far_n = int((~mask).sum())
    odds, p_value = fisher_exact(
        [[near_any, near_n - near_any], [far_any, far_n - far_any]])
    return {
        'images': near_n,
        'images_any_f30': near_any,
        'rate_any_f30': float(near_any / near_n) if near_n else None,
        'images_all_f30': int(f30_all[mask.values].sum()),
        'rate_all_f30': float(f30_all[mask.values].mean()) if near_n else None,
        'rest_images': far_n,
        'rest_any_f30': far_any,
        'rest_rate_any_f30': float(far_any / far_n) if far_n else None,
        'risk_ratio_any': float((near_any / near_n) / (far_any / far_n))
                          if near_n and far_n and far_any > 0 else None,
        'fisher_odds_ratio': float(odds) if np.isfinite(odds) else None,
        'fisher_p_value': float(p_value),
    }


def _summarize_across_seeds(frames_by_seed, condition):
    seeds = sorted(frames_by_seed)
    base = frames_by_seed[seeds[0]][['filename', 'depth_gap', 'edge_angle_deg']].copy()
    f30_matrix = pd.DataFrame({
        seed: frames_by_seed[seed].set_index('filename')['f30']
        for seed in seeds
    }).loc[base['filename']].reset_index(drop=True)
    f30_any = f30_matrix.any(axis=1)
    f30_all = f30_matrix.all(axis=1)
    near = base['depth_gap'] < 0.02
    # Unique images with F30 at least once, by depth-gap stratum.
    image_summary = {}
    for low, high, name in ((0.0, 0.02, 'gap_lt_0p02'),
                            (0.02, 0.10, 'gap_0p02_0p10'),
                            (0.10, np.inf, 'gap_ge_0p10')):
        image_summary[name] = _summarize_images(frames_by_seed, name, low, high)
    for low, high, name in ((85.0, 90.0, 'angle_ge_85'),
                            (80.0, 85.0, 'angle_80_85'),
                            (0.0, 80.0, 'angle_lt_80')):
        image_summary[name] = _summarize_images(frames_by_seed, name, low, high)

    f30_files = {}
    for seed in seeds:
        frame = frames_by_seed[seed]
        f30_files[str(seed)] = sorted(
            frame.loc[frame['f30'], 'filename'].astype(str).tolist())
    unique_f30_files = sorted(set().union(*[set(v) for v in f30_files.values()]))
    seed_counts = f30_matrix.sum(axis=1)
    by_count = {
        str(k): int((seed_counts == k).sum()) for k in range(1, len(seeds) + 1)
    }
    near_files = sorted(base.loc[near, 'filename'].astype(str).tolist())
    near_f30_files = sorted(set(near_files) & set(unique_f30_files))
    return {
        'condition': condition,
        'seeds': [int(s) for s in seeds],
        'images': int(len(base)),
        'seed_events': int(f30_matrix.values.sum()),
        'seed_events_per_seed': {
            str(s): int(frames_by_seed[s]['f30'].sum()) for s in seeds
        },
        'seed_event_rate': float(f30_matrix.values.mean()),
        'unique_images_any_seed': int(f30_any.sum()),
        'unique_image_rate_any_seed': float(f30_any.mean()),
        'unique_images_all_seeds': int(f30_all.sum()),
        'unique_image_rate_all_seeds': float(f30_all.mean()),
        'f30_image_seed_count_distribution': by_count,
        'f30_files_per_seed': f30_files,
        'unique_f30_files': unique_f30_files,
        'near_side': {
            'definition': 'depth_gap < 0.02 m',
            'images': int(near.sum()),
            'image_share': float(near.mean()),
            'seed_events': int(f30_matrix.values[near.values].sum()),
            'seed_share_of_f30_events': float(
                f30_matrix.values[near.values].sum() /
                max(1, f30_matrix.values.sum())),
            'unique_images': len(near_f30_files),
            'unique_image_rate': float(len(near_f30_files) /
                                       max(1, int(near.sum()))),
            'unique_image_share_of_all_f30': float(
                len(near_f30_files) / max(1, len(unique_f30_files))),
            'files_any_seed': near_f30_files,
        },
        'image_level_strata': image_summary,
    }


def _make_seed_frame_from_mat(cfg, split, geometry, seed):
    folder = Path('results/tables/baseline_s') / cfg.EXP_NAME / 'synthetic'
    mat = loadmat(folder / 'per_sample_performance.mat')
    names = [str(str(v).strip()) for v in mat['filename'].ravel()]
    index = {str(name): i for i, name in enumerate(split.iloc[:, 0])}
    rows = np.asarray([index[name] for name in names], dtype=np.int64)
    dark = np.asarray(mat['dark_error_px'], dtype=np.float64)
    eR = np.asarray(mat['heat_eR'], dtype=np.float64).ravel()
    reject = np.asarray(mat['h_reject'], dtype=np.float64).ravel()
    f30 = (eR > 30.0) | (reject > 0)
    j6 = (dark > 10.0).sum(axis=1) >= 6
    records = []
    for i, filename in enumerate(names):
        r = rows[i]
        labels = geometry['labels'][r]
        group_means, worst = _group_meta(dark[i], labels)
        records.append(_frame_row(
            filename, seed, f30[i], reject[i] > 0, eR[i],
            geometry['gap'][r], geometry['angle'][r],
            j6[i], int((dark[i] > 10.0).sum()), worst, group_means,
            dark_mean=float(np.mean(dark[i]))))
    return pd.DataFrame(records)


def clean_stage(args):
    cfg = D.load_config(args.seed)
    split = D.load_split(cfg)
    geometry = _geometry(cfg, split)
    out = D.ensure_dir(args.out)
    frames_by_seed = {}
    per_seed = {}
    for seed in args.seeds:
        seed_cfg = D.load_config(seed, args.arm)
        frame = _make_seed_frame_from_mat(seed_cfg, split, geometry, seed)
        frames_by_seed[int(seed)] = frame
        per_seed[str(seed)] = _summarize_seed(frame)
        frame.to_csv(out / f'clean_per_frame_seed{seed}.csv', index=False)
        print(f'clean seed {seed}: frames {len(frame)}, '
              f'f30 {int(frame["f30"].sum())}', flush=True)
    summary = {
        'version': 'diag-nearside-clean-v1-20261214',
        'arm': str(args.arm),
        'source': 'existing full synthetic validation per-sample .mat',
        'seed_summaries': per_seed,
        'combined': _summarize_across_seeds(frames_by_seed, 'clean'),
    }
    D.write_json(out / 'clean_summary.json', summary)
    print(json.dumps(summary['combined'], indent=2, ensure_ascii=False))


def build_manifest(args):
    """Write a fixed 2048-frame nearside stress manifest (new directory only)."""
    import diag_stress
    cfg = D.load_config(args.seed)
    split = D.load_split(cfg)
    rng = np.random.default_rng(args.manifest_seed)
    indices = np.sort(rng.choice(len(split), size=min(args.frames, len(split)),
                                 replace=False))
    csv = diag_stress.source_csv(cfg)
    payload = {
        'version': 'nearside-stress-v1-20261214',
        'source_csv': str(csv),
        'source_sha256': diag_stress.sha256(csv),
        'source_rows': int(len(split)),
        'selection': {
            'frames': int(len(indices)),
            'seed': int(args.manifest_seed),
            'method': 'numpy default_rng choice without replacement, sorted',
            'indices': [int(i) for i in indices],
            'filenames': [str(split.iloc[int(i), 0]) for i in indices],
        },
        'conditions': D.STRESS,
        'condition_order': list(D.STRESS),
        'sampled_stats': diag_stress.frame_stats(cfg, split, indices),
        'note': ('Fixed larger synthetic validation subset for near-side-view '
                 'failure replication; not built from HIL failures and not '
                 'used to select weights, seeds, epochs or thresholds.'),
    }
    out = D.ensure_dir(args.out)
    D.write_json(out / 'manifest.json', payload)
    print(json.dumps({k: payload[k] for k in
                      ('version', 'source_rows', 'selection', 'sampled_stats')},
                     indent=2, ensure_ascii=False))


def _flush_stress_batch(model, crops, metas, camera, xyz, device, seed,
                        condition, records):
    heatmaps = D.forward_heatmaps(model, crops, device)
    for hm, meta in zip(heatmaps, metas):
        decode = D.decode_heatmaps(hm)
        q_pr, t_pr, _ = D.solve_pose(decode['dark_px'], meta['affine'],
                                     camera, xyz)
        pnp_fail = q_pr is None
        pose_error = (float('nan') if pnp_fail
                      else D.angular_error(q_pr, meta['q_gt']))
        dark = np.linalg.norm(decode['dark_px'] - meta['gt_crop'], axis=1)
        peak = np.linalg.norm(decode['peak_px'] - meta['gt_crop'], axis=1)
        group_means, worst = _group_meta(dark, meta['labels'])
        j6 = int((dark > 10.0).sum()) >= 6
        f30 = bool(pnp_fail or (np.isfinite(pose_error) and pose_error > 30.0))
        records.append(_frame_row(
            meta['filename'], seed, f30, pnp_fail, pose_error,
            meta['gap'], meta['angle'], j6, int((dark > 10.0).sum()), worst,
            group_means, peak_mean=float(np.mean(peak)),
            dark_mean=float(np.mean(dark))))


def stress_stage(args):
    with open(args.manifest, 'r', encoding='utf-8') as handle:
        manifest = json.load(handle)
    indices = manifest['selection']['indices'][:args.frames]
    cfg = D.load_config(args.seed)
    split = D.load_split(cfg)
    geometry = _geometry(cfg, split, indices)
    out = D.ensure_dir(args.out)
    root = _split_root(cfg)
    frames_by_seed = {}
    per_seed = {}
    for seed in args.seeds:
        _, model, weight = D.load_model(seed, args.device, args.arm)
        records = []
        batch_crops = []
        batch_meta = []
        for pos, index in enumerate(indices):
            row = split.iloc[int(index)]
            filename = str(row[0])
            image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                               cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(filename)
            gt = D.project_gt(row, geometry['camera'], geometry['xyz'])
            shift, scale = D.stress_box(args.condition)
            crop, affine, kp_norm, _ = D.prepare_crop(
                image, gt, shift=shift, scale=scale)
            crop = D.apply_photometric(crop, args.condition)
            batch_crops.append(crop)
            batch_meta.append({
                'filename': filename, 'gt': gt, 'affine': affine,
                'gt_crop': kp_norm * np.asarray(D.INPUT_SIZE),
                'q_gt': np.asarray(row[5:9], dtype=np.float64),
                'gap': geometry['gap'][pos],
                'angle': geometry['angle'][pos],
                'labels': geometry['labels'][pos],
                'pos': pos,
            })
            if len(batch_meta) < args.batch_frames and pos != len(indices) - 1:
                continue
            _flush_stress_batch(model, batch_crops, batch_meta,
                                geometry['camera'], geometry['xyz'],
                                args.device, seed, args.condition, records)
            batch_crops, batch_meta = [], []
            if (pos + 1) % 128 == 0:
                print(f'stress seed {seed}: {pos + 1}/{len(indices)} frames',
                      flush=True)
        frame = pd.DataFrame(records)
        frames_by_seed[int(seed)] = frame
        per_seed[str(seed)] = _summarize_seed(frame)
        frame.to_csv(out / f'stress_per_frame_seed{seed}.csv', index=False)
        print(f'stress seed {seed}: frames {len(frame)}, condition '
              f'{args.condition}, f30 {int(frame["f30"].sum())}', flush=True)
    summary = {
        'version': 'diag-nearside-stress-v1-20261214',
        'arm': str(args.arm),
        'manifest': str(args.manifest),
        'condition': args.condition,
        'frames': int(len(indices)),
        'source': 'fixed synthetic validation subset, frozen zznet-S weights',
        'seed_summaries': per_seed,
        'combined': _summarize_across_seeds(frames_by_seed, args.condition),
    }
    D.write_json(out / f'stress_summary_{args.condition}.json', summary)
    print(json.dumps(summary['combined'], indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    p_clean = sub.add_parser('clean')
    p_clean.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p_clean.add_argument('--seed', type=int, default=SEEDS[0])
    p_clean.add_argument('--arm', default='base')
    p_clean.add_argument('--out', default='results/diagnostics/nearside')
    p_manifest = sub.add_parser('manifest')
    p_manifest.add_argument('--frames', type=int, default=2048)
    p_manifest.add_argument('--manifest-seed', type=int, default=20261215)
    p_manifest.add_argument('--seed', type=int, default=SEEDS[0])
    p_manifest.add_argument('--out', default='results/diagnostics/nearside_stress')
    p_stress = sub.add_parser('stress')
    p_stress.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p_stress.add_argument('--seed', type=int, default=SEEDS[0])
    p_stress.add_argument('--arm', default='base')
    p_stress.add_argument('--manifest', default='results/diagnostics/nearside_stress/manifest.json')
    p_stress.add_argument('--condition', default='overexpose_shadow')
    p_stress.add_argument('--frames', type=int, default=2048)
    p_stress.add_argument('--batch-frames', type=int, default=8)
    p_stress.add_argument('--device', default='cuda:0')
    p_stress.add_argument('--out', default='results/diagnostics/nearside_stress')
    args = parser.parse_args()
    if args.stage == 'clean':
        clean_stage(args)
    elif args.stage == 'manifest':
        build_manifest(args)
    else:
        stress_stage(args)


if __name__ == '__main__':
    main()
