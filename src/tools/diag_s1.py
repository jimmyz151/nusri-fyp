"""Task 3 (S1): visible / backside / attachment point diagnostics.

Frozen zznet-S weights, strict spnv3 decode.  For every frame and every fixed
stress condition the script records the raw peak, the DARK-corrected point, the
EPnP reprojection and the local candidate peaks.  The 0-3 and 4-7 four-point
sets are ordered by mean camera-frame depth: the nearer set is the visible
corner group, the farther set is the backside group.  Antenna tips 8-10 are the
attachment group.  Ray-cast hard occlusion and the part classes are recorded
separately and never folded into that grouping.

Outputs under ``results/diagnostics/s1/seed<seed>/``:
    per_point.csv   one row per frame x condition x keypoint
    per_frame.csv   one row per frame x condition (F30, pose, gap)
    summary.json    group / keypoint aggregates and depth-gap strata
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

import _init_paths
import diag_lib as D
from utils.postprocess import normalized_to_heatmap, project_keypoints

GROUP_NAMES = {0: 'visible', 1: 'backside', 2: 'attachment'}
PCK_PX = (5.0, 10.0, 20.0)
PCK_NORM = (0.02, 0.05)
RANK_TAU = (5.0, 10.0, 20.0)
GAP_STRATA = ((0.0, 0.02), (0.02, 0.10), (0.10, np.inf))


def _window_response(heatmap, hm_xy, radius=2):
    x = int(round(float(hm_xy[0])))
    y = int(round(float(hm_xy[1])))
    height, width = heatmap.shape
    if not (0 <= x < width and 0 <= y < height):
        return 0.0
    return float(heatmap[max(0, y - radius):y + radius + 1,
                         max(0, x - radius):x + radius + 1].max())


def _point_record(heatmap, gt_crop, gt_norm, kp, group, meta, condition,
                  decode, pose_error, reproj, anomalies, competitor):
    peak = decode['peak_px']
    dark = decode['dark_px']
    peak_error = float(np.linalg.norm(peak[kp] - gt_crop[kp]))
    dark_error = float(np.linalg.norm(dark[kp] - gt_crop[kp]))
    dark_step = float(np.linalg.norm(dark[kp] - peak[kp]))
    peaks = D.local_peaks(heatmap[kp], k=3, min_distance=2, min_ratio=0.10)
    peak_px, _ = D.peaks_to_pixels(peaks)
    distances = np.linalg.norm(peak_px - gt_crop[kp], axis=1)
    recall = {}
    for tau in RANK_TAU:
        for rank in (1, 2, 3):
            recall[f'r{rank}_{int(tau)}'] = bool(np.nanmin(distances[:rank]) <= tau)
    within = np.where(distances <= 10.0)[0]
    nearest_rank = int(within[0] + 1) if within.size else 4

    comp_ratio = float('nan')
    confused = False
    if competitor is not None:
        comp_xy = normalized_to_heatmap(gt_norm[competitor], D.INPUT_SIZE,
                                        D.HEATMAP_SIZE, udp=True, reflect=False)
        comp_response = _window_response(heatmap[kp], comp_xy)
        comp_ratio = comp_response / max(float(decode['peak_value'][kp]), 1e-9)
        nearest = int(np.argmin(np.linalg.norm(dark[kp][None, :] - gt_crop,
                                               axis=1)))
        confused = bool(nearest != kp and dark_error > 10.0
                        and np.linalg.norm(dark[kp] - gt_crop[nearest]) < 10.0)
    row = {
        'filename': meta['filename'],
        'condition': condition,
        'kp': kp,
        'group': GROUP_NAMES[int(group)],
        'part_class': int(meta['part_class'][kp]),
        'ray_visible': bool(meta['ray'][kp]),
        'surface_score': float(meta['surface'][kp]),
        'depth_gap': float(meta['depth_gap']),
        'gt_roi_side': float(meta['roi_side']),
        'peak_error': peak_error,
        'dark_error': dark_error,
        'dark_step': dark_step,
        'reprojection': float(reproj[kp]),
        'pose_error_deg': float(pose_error),
        'nearest_rank10': nearest_rank,
        'competitor': -1 if competitor is None else int(competitor),
        'competitor_response_ratio': comp_ratio,
        'confused': confused,
    }
    for key, value in recall.items():
        row[key] = value
    for key, value in anomalies[kp].items():
        row['anom_' + key] = bool(value)
    return row


def _frame_record(filename, condition, meta, pose_error, pnp_fail,
                  n_confused, n_anom):
    row = {
        'filename': filename,
        'condition': condition,
        'pose_error_deg': float(pose_error),
        'f30': bool(pnp_fail or (np.isfinite(pose_error) and pose_error > 30.0)),
        'pnp_fail': bool(pnp_fail),
        'depth_gap': float(meta['depth_gap']),
        'visible_points': int(np.sum(meta['labels'] == 0)),
        'backside_points': int(np.sum(meta['labels'] == 1)),
        'attachment_points': int(np.sum(meta['labels'] == 2)),
        'n_confused': int(n_confused),
        'n_anom_nonfinite': int(n_anom['nonfinite']),
        'n_anom_dark_step': int(n_anom['dark_step_diag']),
        'n_anom_dark_worse': int(n_anom['dark_worse10']),
        'n_anom_reproj': int(n_anom['reproj20']),
    }
    return row


def _aggregate(per_point, per_frame, conditions):
    out = {'conditions': {}, 'f30': {}, 'strata': {}}
    for condition in conditions:
        frame_rows = per_frame[per_frame['condition'] == condition]
        n_frames = len(frame_rows)
        out['f30'][condition] = {
            'frames': int(n_frames),
            'f30_count': int(frame_rows['f30'].sum()),
            'f30_rate': float(frame_rows['f30'].mean()) if n_frames else None,
            'pnp_fail': int(frame_rows['pnp_fail'].sum()),
            'pose_error_mean': float(frame_rows['pose_error_deg'].mean())
            if n_frames else None,
        }
        block = {}
        for group, rows in per_point[per_point['condition'] == condition].groupby('group'):
            n = len(rows)
            block[group] = {
                'points': int(n),
                'frames': int(rows['filename'].nunique()),
                'peak_error_mean': float(rows['peak_error'].mean()),
                'dark_error_mean': float(rows['dark_error'].mean()),
                'dark_error_median': float(rows['dark_error'].median()),
                'dark_error_p95': float(np.percentile(rows['dark_error'], 95)),
                'dark_step_mean': float(rows['dark_step'].mean()),
                'reprojection_mean': float(rows['reprojection'].mean()),
                'confusion_rate': float(rows['confused'].mean()),
                'nearest_rank10_mean': float(rows['nearest_rank10'].mean()),
            }
            for tau in PCK_PX:
                block[group][f'pck_{int(tau)}'] = float(
                    (rows['dark_error'] <= tau).mean())
            norm_error = rows['dark_error'] / np.maximum(rows['gt_roi_side'], 1e-6)
            for tau in PCK_NORM:
                key = 'pck_norm_' + ('%g' % tau).replace('.', '')
                block[group][key] = float((norm_error <= tau).mean())
            for tau in RANK_TAU:
                for rank in (1, 2, 3):
                    col = f'r{rank}_{int(tau)}'
                    block[group][col] = float(rows[col].mean())
        out['conditions'][condition] = block

        point_block = {}
        for kp, rows in per_point[per_point['condition'] == condition].groupby('kp'):
            point_block[str(int(kp))] = {
                'points': int(len(rows)),
                'group_share': {GROUP_NAMES[g]: float((rows['group'] == GROUP_NAMES[g]).mean())
                                for g in (0, 1, 2)},
                'peak_error_mean': float(rows['peak_error'].mean()),
                'dark_error_mean': float(rows['dark_error'].mean()),
                'pck_10': float((rows['dark_error'] <= 10.0).mean()),
                'confusion_rate': float(rows['confused'].mean()),
            }
        out.setdefault('per_keypoint', {})[condition] = point_block

    # Depth-gap strata: the front/back ordering is only meaningful when the two
    # four-point sets really differ in depth.
    for condition in conditions:
        rows = per_point[per_point['condition'] == condition]
        strata = {}
        for low, high in GAP_STRATA:
            subset = rows[(rows['depth_gap'] >= low) & (rows['depth_gap'] < high)]
            if subset.empty:
                continue
            key = f'{low:g}-{high:g}'
            strata[key] = {}
            for group, block in subset.groupby('group'):
                strata[key][group] = {
                    'points': int(len(block)),
                    'dark_error_mean': float(block['dark_error'].mean()),
                    'pck_10': float((block['dark_error'] <= 10.0).mean()),
                    'r1_10': float(block['r1_10'].mean()),
                    'r3_10': float(block['r3_10'].mean()),
                    'confusion_rate': float(block['confused'].mean()),
                }
        out['strata'][condition] = strata
    return out


def _anomalies(per_point, conditions):
    block = {}
    for condition in conditions:
        rows = per_point[per_point['condition'] == condition]
        block[condition] = {
            'points': int(len(rows)),
            'nonfinite': int(rows['anom_nonfinite'].sum()),
            'dark_step_gt_diagonal': int(rows['anom_dark_step_diag'].sum()),
            'dark_worse_by_10px': int(rows['anom_dark_worse10'].sum()),
            'reprojection_gt_20px': int(rows['anom_reproj20'].sum()),
            'max_dark_step': float(rows['dark_step'].max()),
        }
    return block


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


def _paired_block(frame, metric):
    """Within-frame group means -> paired group-minus-group bootstrap."""
    frame_group = (frame.groupby(['condition', 'filename', 'group'])[metric]
                   .mean().unstack('group'))
    out = {}
    for condition in sorted(frame['condition'].unique()):
        block = frame_group.loc[condition]
        item = {}
        for a, b in (('backside', 'visible'), ('attachment', 'visible'),
                     ('attachment', 'backside')):
            if a in block and b in block:
                item[f'{a}_minus_{b}'] = _bootstrap((block[a] - block[b]).values)
        out[condition] = item
    return out


def paired_stage(seed, root):
    """Recompute paired contrasts from an existing per_point.csv (CPU only)."""
    folder = Path(root) / f'seed{seed}'
    frame = pd.read_csv(folder / 'per_point.csv')
    frames = pd.read_csv(folder / 'per_frame.csv')
    for threshold in (5, 10, 20):
        frame[f'pck_{threshold}'] = frame['dark_error'] <= float(threshold)
    f30_by_gap = {}
    for condition, rows in frames.groupby('condition'):
        block = {}
        for low, high in GAP_STRATA:
            subset = rows[(rows['depth_gap'] >= low) & (rows['depth_gap'] < high)]
            if subset.empty:
                continue
            block[f'{low:g}-{high:g}'] = {
                'frames': int(len(subset)),
                'f30': int(subset['f30'].sum()),
                'f30_rate': float(subset['f30'].mean()),
            }
        f30_by_gap[condition] = block
    payload = {
        'seed': int(seed),
        'source': str(folder / 'per_point.csv'),
        'paired_dark_error': _paired_block(frame, 'dark_error'),
        'paired_peak_error': _paired_block(frame, 'peak_error'),
        'paired_pck_10': _paired_block(frame, 'pck_10'),
        'paired_r1_10': _paired_block(frame, 'r1_10'),
        'paired_r3_10': _paired_block(frame, 'r3_10'),
        'f30_by_gap': f30_by_gap,
    }
    D.write_json(folder / 'paired.json', payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('stress', 'paired'), default='stress')
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--arm', default='base')
    parser.add_argument('--conditions', default=','.join(D.STRESS))
    parser.add_argument('--frames', type=int, default=512)
    parser.add_argument('--batch-frames', type=int, default=4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--manifest', default='results/diagnostics/stress/manifest.json')
    parser.add_argument('--out', default='results/diagnostics/s1')
    args = parser.parse_args()

    if args.stage == 'paired':
        paired_stage(args.seed, args.out)
        return

    conditions = D.parse_condition_list(args.conditions)
    with open(args.manifest, 'r', encoding='utf-8') as handle:
        manifest = json.load(handle)
    indices = manifest['selection']['indices'][:args.frames]

    cfg, model, weight = D.load_model(args.seed, args.device, args.arm)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    split = D.load_split(cfg)
    root = osp.join(cfg.DATASET.ROOT, cfg.DATASET.DATANAME)

    per_point, per_frame = [], []
    pending = []
    for frame_no, index in enumerate(indices):
        row = split.iloc[int(index)]
        filename = str(row[0])
        image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                           cv2.IMREAD_COLOR)
        gt = D.project_gt(row, camera, xyz)
        q_gt = np.asarray(row[5:9], dtype=np.float64)
        R = D.rot_from_quat(q_gt)
        t = np.asarray(row[9:12], dtype=np.float64)
        camera_center = -R.T @ t
        depth = (R @ xyz.T + t[:, None])[2]
        labels, visible, backside, gap = D.group_labels(depth)
        ray = D.raycast_visible(camera_center, xyz)
        surface = D.surface_scores(camera_center, xyz)
        part = D.part_class_at(filename, gt)

        prepared = []
        for condition in conditions:
            shift, scale = D.stress_box(condition)
            crop, affine, kp_norm, _ = D.prepare_crop(
                image, gt, shift=shift, scale=scale)
            crop = D.apply_photometric(crop, condition)
            gt_crop = kp_norm * np.asarray(D.INPUT_SIZE)
            side = float(max(np.ptp(gt_crop[:, 0]), np.ptp(gt_crop[:, 1])))
            meta = {
                'filename': filename, 'gt': gt, 'gt_crop': gt_crop,
                'kp_norm': kp_norm, 'affine': affine,
                'labels': labels, 'ray': ray, 'surface': surface,
                'part_class': part, 'depth_gap': gap, 'roi_side': side,
                'q_gt': q_gt,
            }
            prepared.append((condition, crop, meta))
        pending.append(prepared)

        if len(pending) < args.batch_frames and frame_no != len(indices) - 1:
            continue

        flat_crops = [crop for frame in pending for (_, crop, _) in frame]
        heatmaps = D.forward_heatmaps(model, flat_crops, args.device)
        cursor = 0
        for frame in pending:
            for condition, _, meta in frame:
                hm = heatmaps[cursor]
                cursor += 1
                decode = D.decode_heatmaps(hm)
                q_pr, t_pr, _ = D.solve_pose(decode['dark_px'], meta['affine'],
                                             camera, xyz)
                if q_pr is None:
                    pose_error = float('nan')
                    reproj = np.full(D.NUM_KEYPOINTS, np.nan)
                else:
                    pose_error = D.angular_error(q_pr, meta['q_gt'])
                    projected = project_keypoints(
                        q_pr, t_pr, camera['cameraMatrix'],
                        camera['distCoeffs'], xyz).T
                    reproj = np.linalg.norm(
                        D.original_to_crop(projected, meta['affine'])
                        - decode['dark_px'], axis=1)
                anomalies = {}
                for kp in range(D.NUM_KEYPOINTS):
                    step = np.linalg.norm(decode['dark_px'][kp]
                                          - decode['peak_px'][kp])
                    anomalies[kp] = {
                        'nonfinite': not np.isfinite(decode['dark_px'][kp]).all(),
                        'dark_step_diag': step > D.DIAGONAL_PX,
                        'dark_worse10': (np.linalg.norm(decode['dark_px'][kp]
                                                        - meta['gt_crop'][kp])
                                         > 10.0 + np.linalg.norm(
                                             decode['peak_px'][kp]
                                             - meta['gt_crop'][kp])),
                        'reproj20': bool(np.isfinite(reproj[kp]) and reproj[kp] > 20.0),
                    }
                # Nearest competitor with a clear separation; closer pairs are
                # ambiguous and are left without a competitor label.
                confusion_count = 0
                for kp in range(D.NUM_KEYPOINTS):
                    others = [j for j in range(D.NUM_KEYPOINTS) if j != kp]
                    distances = np.linalg.norm(meta['gt_crop'][others]
                                               - meta['gt_crop'][kp], axis=1)
                    order = int(np.argmin(distances))
                    competitor = others[order] if distances[order] > 15.0 else None
                    record = _point_record(
                        hm, meta['gt_crop'], meta['kp_norm'], kp, meta['labels'][kp],
                        meta, condition, decode, pose_error, reproj, anomalies,
                        competitor)
                    if record['confused']:
                        confusion_count += 1
                    per_point.append(record)
                per_frame.append(_frame_record(
                    meta['filename'], condition, meta, pose_error,
                    q_pr is None, confusion_count,
                    {key: sum(anomalies[kp][key]
                              for kp in range(D.NUM_KEYPOINTS))
                     for key in next(iter(anomalies.values()))}))
        pending = []
        if (frame_no + 1) % 50 == 0:
            print(f'  seed {args.seed}: {frame_no + 1}/{len(indices)} frames',
                  flush=True)

    point_frame = pd.DataFrame(per_point)
    frame_frame = pd.DataFrame(per_frame)
    summary = {
        'version': 'diag-s1-v1-20261214',
        'seed': int(args.seed),
        'arm': str(args.arm),
        'weight': str(weight),
        'frames': int(len(indices)),
        'conditions': conditions,
        'group_definition': {
            'visible': 'nearer of the 0-3 / 4-7 four-point sets by mean camera-frame z',
            'backside': 'farther of the two four-point sets',
            'attachment': 'antenna tips 8-10',
            'ray_occlusion': 'mesh ray cast, clearance 35 mm; recorded separately',
        },
        'aggregate': _aggregate(point_frame, frame_frame, conditions),
        'anomalies': _anomalies(point_frame, conditions),
    }
    out = D.ensure_dir(Path(args.out) / f'seed{args.seed}')
    point_frame.to_csv(out / 'per_point.csv', index=False)
    frame_frame.to_csv(out / 'per_frame.csv', index=False)
    D.write_json(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
