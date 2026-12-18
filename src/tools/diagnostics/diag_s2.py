"""Task 4 (S2): attachment identity under occlusion and fixed stress.

Frozen zznet-S weights, clean GT RoI (the only variable is the occlusion), the
strict spnv3 decode.  Each frame picks one visible antenna as the target and its
nearest other antenna as the competitor, then runs, for every stress level,

    clean                no occlusion
    occ_attachment       target antenna region, dilated 2 px
    occ_body             equal-area disc on the body (part 1)
    occ_background       equal-area disc on background (part 0)

and, at the clean stress level only, ``occ_other_attachment`` as an extra
control.  The photometric stress is applied before the occlusion, so the
occluder itself stays crisp.

Competition is measured two ways:

* ``competitor``: the nearest other antenna, the appearance-similar pair.
* ``sym_partner``: the point that the object's mirror plane (x = 0) maps the
  target onto.  For antennas 8/9 this distance is 5.6 mm, i.e. the pair is a
  near-exact mirror; for antenna 10 and the corners the mirror distance is
  large and the pair is marked invalid.

Reported per condition: response at own / competitor / symmetry GT, competing
local peak, DARK error, identity confusion, EPnP reprojection and F30.
``report`` recomputes the aggregate from ``per_frame.csv``.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import math
import os
import os.path as osp
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import _init_paths
import diag_lib as D
from utils.postprocess import normalized_to_heatmap, project_keypoints

OCCLUSIONS = ('clean', 'occ_attachment', 'occ_body', 'occ_background')
EXTRA = ('occ_other_attachment',)
DEFAULT_STRESS = ('clean', 'overexpose_shadow', 'blur')
SYM_MAX_M = 0.02
METRICS = ('own_response', 'comp_response', 'sym_response', 'comp_ratio',
           'sym_ratio', 'dark_error_target', 'dark_error_competitor',
           'confused_target', 'confused_sym', 'f30', 'pose_error_deg')
RATE_METRICS = ('confused_target', 'confused_sym', 'f30')


def symmetry_map(xyz):
    """Mirror across the object x = 0 plane -> nearest distinct keypoint."""
    mirrored = xyz * np.array([-1.0, 1.0, 1.0])
    partner, distance = [], []
    for k in range(len(xyz)):
        d = np.linalg.norm(xyz - mirrored[k][None, :], axis=1)
        d[k] = np.inf
        j = int(np.argmin(d))
        partner.append(j)
        distance.append(float(d[j]))
    return np.asarray(partner), np.asarray(distance)


def _nearest_component(mask, class_id, point, max_distance=45.0):
    binary = (mask == int(class_id)).astype(np.uint8)
    if not binary.any():
        return None
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8)
    best = None
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < 20:
            continue
        distance = float(np.linalg.norm(centroids[index] - np.asarray(point)))
        if distance > max_distance:
            continue
        if best is None or distance < best[0]:
            best = (distance, index, area)
    if best is None:
        return None
    return {'index': int(best[1]), 'area': int(best[2]),
            'distance': float(best[0])}


def _disc_kernel(radius):
    side = int(2 * math.ceil(radius) + 1)
    yy, xx = np.mgrid[0:side, 0:side]
    center = side // 2
    return ((xx - center) ** 2 + (yy - center) ** 2
            <= radius ** 2).astype(np.float32)


def _equal_area_disc(mask, class_id, area, point, avoid, preferred, step=3):
    """Disc of ``class_id`` whose class area is closest to ``area``."""
    class_mask = (mask == int(class_id)).astype(np.float32)
    if class_mask.sum() < area:
        return None
    radius = max(3.0, math.sqrt(float(area) / math.pi))
    kernel = _disc_kernel(radius)
    counts = cv2.filter2D(class_mask, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    overlap = cv2.filter2D(avoid.astype(np.float32), -1, kernel,
                           borderType=cv2.BORDER_CONSTANT)
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    distance = np.hypot(xx - point[0], yy - point[1])
    score = (np.abs(counts - float(area)) / max(float(area), 1.0)
             + 0.5 * np.abs(distance - float(preferred))
             / max(float(preferred), 1.0)
             + 5.0 * overlap / max(float(area), 1.0))
    score[class_mask < 0.5] = np.inf
    grid = np.zeros_like(score, dtype=bool)
    grid[::step, ::step] = True
    score[~grid] = np.inf
    if not np.isfinite(score).any():
        score[class_mask < 0.5] = np.inf
    index = int(np.argmin(score))
    if not np.isfinite(score.flat[index]):
        return None
    cy, cx = np.unravel_index(index, score.shape)
    side = kernel.shape[0] // 2
    y0, y1 = max(0, cy - side), min(mask.shape[0], cy + side + 1)
    x0, x1 = max(0, cx - side), min(mask.shape[1], cx + side + 1)
    region = np.zeros(mask.shape, dtype=bool)
    region[y0:y1, x0:x1] = kernel[y0 - (cy - side):y1 - (cy - side),
                                  x0 - (cx - side):x1 - (cx - side)] > 0
    region &= (mask == int(class_id))
    return {'region': region, 'area': int(region.sum()),
            'center': (float(cx), float(cy)),
            'distance_to_target': float(np.hypot(cx - point[0], cy - point[1]))}


def _window_value(heatmap, hm_xy, radius=2):
    x = int(round(float(hm_xy[0])))
    y = int(round(float(hm_xy[1])))
    height, width = heatmap.shape
    if not (0 <= x < width and 0 <= y < height):
        return 0.0
    return float(heatmap[max(0, y - radius):y + radius + 1,
                         max(0, x - radius):x + radius + 1].max())


def _nearest_gt(point, gt_crop):
    distances = np.linalg.norm(gt_crop - point[None, :], axis=1)
    return int(np.argmin(distances)), float(distances.min())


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


def _run_batch(pending, rows, model, camera, xyz, device):
    flat = [crop for item in pending for crop in item['crops']]
    heatmaps = D.forward_heatmaps(model, flat, device)
    cursor = 0
    for item in pending:
        target, competitor = item['target'], item['competitor']
        partner, partner_distance = item['sym_partner'], item['sym_distance']
        own_hm = normalized_to_heatmap(
            item['gt_crop'][target] / np.asarray(D.INPUT_SIZE),
            D.INPUT_SIZE, D.HEATMAP_SIZE, udp=True, reflect=False)
        comp_hm = normalized_to_heatmap(
            item['gt_crop'][competitor] / np.asarray(D.INPUT_SIZE),
            D.INPUT_SIZE, D.HEATMAP_SIZE, udp=True, reflect=False)
        sym_hm = normalized_to_heatmap(
            item['gt_crop'][partner] / np.asarray(D.INPUT_SIZE),
            D.INPUT_SIZE, D.HEATMAP_SIZE, udp=True, reflect=False)
        for stress, occlusion in item['conditions']:
            hm = heatmaps[cursor]
            cursor += 1
            decode = D.decode_heatmaps(hm)
            own = _window_value(hm[target], own_hm)
            comp = _window_value(hm[target], comp_hm)
            sym = _window_value(hm[target], sym_hm)
            peaks = D.local_peaks(hm[target], k=3, min_distance=2,
                                  min_ratio=0.10)
            peak_px, _ = D.peaks_to_pixels(peaks)
            comp_peak = 0.0
            distances = np.linalg.norm(peak_px - item['gt_crop'][competitor],
                                       axis=1)
            if distances.size and np.isfinite(distances).any():
                index = int(np.nanargmin(distances))
                if distances[index] <= 8.0:
                    comp_peak = float(peaks[index, 2])

            q_pr, t_pr, _ = D.solve_pose(decode['dark_px'], item['affine'],
                                         camera, xyz)
            pnp_fail = q_pr is None
            if pnp_fail:
                pose_error = float('nan')
                reproj = np.full(D.NUM_KEYPOINTS, np.nan)
            else:
                pose_error = D.angular_error(q_pr, item['q_gt'])
                projected = project_keypoints(
                    q_pr, t_pr, camera['cameraMatrix'],
                    camera['distCoeffs'], xyz).T
                reproj = np.linalg.norm(
                    D.original_to_crop(projected, item['affine'])
                    - decode['dark_px'], axis=1)

            dark = decode['dark_px'][target]
            nearest, distance = _nearest_gt(dark, item['gt_crop'])
            own_distance = float(np.linalg.norm(dark - item['gt_crop'][target]))
            confused_target = bool(
                own_distance > 10.0 and distance < 10.0 and nearest == competitor)
            confused_sym = bool(
                own_distance > 10.0 and distance < 10.0 and nearest == partner)
            rows.append({
                'filename': item['filename'],
                'stress': stress,
                'occlusion': occlusion,
                'target': int(target),
                'competitor': int(competitor),
                'sym_partner': int(partner),
                'sym_distance_m': float(partner_distance),
                'sym_valid': bool(partner_distance <= SYM_MAX_M),
                'target_area': item['target_area'],
                'body_area': item['body']['area'],
                'background_area': item['background']['area'],
                'own_response': own,
                'comp_response': comp,
                'sym_response': sym,
                'comp_ratio': comp / own if own > 1e-6 else float('nan'),
                'sym_ratio': sym / own if own > 1e-6 else float('nan'),
                'comp_peak_ratio': comp_peak / max(float(decode['peak_value'][target]), 1e-9),
                'dark_error_target': own_distance,
                'dark_error_competitor': float(np.linalg.norm(
                    decode['dark_px'][competitor] - item['gt_crop'][competitor])),
                'confused_target': confused_target,
                'confused_sym': confused_sym,
                'pose_error_deg': float(pose_error),
                'f30': bool(pnp_fail or (np.isfinite(pose_error) and pose_error > 30.0)),
                'pnp_fail': bool(pnp_fail),
                'reprojection_target': float(reproj[target]),
                'depth_gap': float(item['depth_gap']),
            })


def aggregate(frame_rows, stresses):
    output = {'conditions': {}, 'paired': {}, 'specificity': {}, 'f30_by_gap': {}}
    baseline = frame_rows[frame_rows['occlusion'] == 'clean'].set_index(
        ['stress', 'filename'])
    for stress in stresses:
        for occlusion in OCCLUSIONS + (EXTRA if stress == 'clean' else ()):
            rows = frame_rows[(frame_rows['stress'] == stress)
                              & (frame_rows['occlusion'] == occlusion)]
            if rows.empty:
                continue
            block = {'frames': int(len(rows)),
                     'f30': int(rows['f30'].sum()),
                     'pnp_fail': int(rows['pnp_fail'].sum())}
            for metric in METRICS:
                values = rows[metric].astype(float)
                if metric in RATE_METRICS:
                    block[metric + '_rate'] = float(values.mean())
                else:
                    block[metric + '_mean'] = float(values.mean())
            output['conditions'][f'{stress}/{occlusion}'] = block
            if occlusion == 'clean':
                continue
            index = rows.set_index(['stress', 'filename']).index
            common = baseline.index.intersection(index)
            pair = {}
            for metric in METRICS:
                delta = (rows.set_index(['stress', 'filename']).loc[common, metric].astype(float).values
                         - baseline.loc[common, metric].astype(float).values)
                pair[metric] = _bootstrap(delta)
            output['paired'][f'{stress}/{occlusion}'] = pair

        # Specificity within one stress level.
        def delta(occlusion, metric):
            rows = frame_rows[(frame_rows['stress'] == stress)
                              & (frame_rows['occlusion'] == occlusion)].set_index(
                ['stress', 'filename'])
            common = baseline.index.intersection(rows.index)
            return (rows.loc[common, metric].astype(float).values
                    - baseline.loc[common, metric].astype(float).values)

        block = {}
        try:
            attachment = delta('occ_attachment', 'dark_error_target')
        except KeyError:
            attachment = None
        if attachment is not None:
            for control in ('occ_body', 'occ_background'):
                other = delta(control, 'dark_error_target')
                n = min(len(attachment), len(other))
                block[control] = _bootstrap(attachment[:n] - other[:n])
            output['specificity'][stress] = block

        for low, high in ((0.0, 0.02), (0.02, 0.10), (0.10, np.inf)):
            subset = frame_rows[(frame_rows['stress'] == stress)
                                & (frame_rows['occlusion'] == 'clean')]
            subset = subset[(subset['depth_gap'] >= low) & (subset['depth_gap'] < high)]
            if subset.empty:
                continue
            output['f30_by_gap'].setdefault(stress, {})[f'{low:g}-{high:g}'] = {
                'frames': int(len(subset)),
                'f30': int(subset['f30'].sum()),
                'f30_rate': float(subset['f30'].mean()),
            }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--arm', default='base')
    parser.add_argument('--frames', type=int, default=512)
    parser.add_argument('--batch-frames', type=int, default=4)
    parser.add_argument('--stress', default=','.join(DEFAULT_STRESS))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--manifest', default='results/diagnostics/stress/manifest.json')
    parser.add_argument('--out', default='results/diagnostics/s2')
    args = parser.parse_args()

    stresses = D.parse_condition_list(args.stress)
    with open(args.manifest, 'r', encoding='utf-8') as handle:
        manifest = json.load(handle)
    indices = manifest['selection']['indices'][:args.frames]

    cfg, model, weight = D.load_model(args.seed, args.device, args.arm)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    split = D.load_split(cfg)
    root = osp.join(cfg.DATASET.ROOT, cfg.DATASET.DATANAME)
    sym_partner, sym_distance = symmetry_map(xyz)

    rows = []
    pending = []
    skipped = 0
    for frame_no, index in enumerate(indices):
        row = split.iloc[int(index)]
        filename = str(row[0])
        image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                           cv2.IMREAD_COLOR)
        gt = D.project_gt(row, camera, xyz)
        q_gt = np.asarray(row[5:9], dtype=np.float64)
        rotation = D.rot_from_quat(q_gt)
        translation = np.asarray(row[9:12], dtype=np.float64)
        camera_center = -rotation.T @ translation
        ray = D.raycast_visible(camera_center, xyz)
        depth = (rotation @ xyz.T + translation[:, None])[2]
        _, _, _, depth_gap = D.group_labels(depth)

        crops, transforms = {}, []
        for stress in stresses:
            shift, scale = D.stress_box(stress)
            crop, affine, kp_norm, _ = D.prepare_crop(
                image, gt, shift=shift, scale=scale)
            crops[stress] = D.apply_photometric(crop, stress)
            transforms.append((stress, affine, kp_norm))
        affine = transforms[0][1]
        gt_crop = transforms[0][2] * np.asarray(D.INPUT_SIZE)

        part = D.mask_to_crop(filename, affine)
        if part is None:
            skipped += 1
            continue
        components = {}
        for kp in D.ATTACHMENTS:
            component = _nearest_component(part, D.ATTACHMENT_PART[kp],
                                           gt_crop[kp], max_distance=45.0)
            if component is not None:
                components[kp] = component
        candidates = [kp for kp in D.ATTACHMENTS if kp in components and ray[kp]]
        if not candidates:
            skipped += 1
            continue
        target = max(candidates, key=lambda kp: components[kp]['area'])
        others = [kp for kp in D.ATTACHMENTS
                  if kp != target and kp in components
                  and np.linalg.norm(gt_crop[kp] - gt_crop[target]) > 15.0]
        if not others:
            skipped += 1
            continue
        competitor = min(others, key=lambda kp: np.linalg.norm(
            gt_crop[kp] - gt_crop[target]))

        target_region = cv2.dilate(
            (part == D.ATTACHMENT_PART[target]).astype(np.uint8),
            np.ones((5, 5), np.uint8)) > 0
        other_region = cv2.dilate(
            (part == D.ATTACHMENT_PART[competitor]).astype(np.uint8),
            np.ones((5, 5), np.uint8)) > 0
        target_area = int(target_region.sum())
        if target_area < 20:
            skipped += 1
            continue
        avoid = target_region | other_region
        roi_side = float(max(np.ptp(gt_crop[:, 0]), np.ptp(gt_crop[:, 1])))
        preferred = 0.22 * roi_side
        body = _equal_area_disc(part, 1, target_area, gt_crop[target], avoid,
                                preferred)
        background = _equal_area_disc(part, 0, target_area, gt_crop[target],
                                      avoid, preferred)
        if body is None or background is None:
            skipped += 1
            continue

        variants, conditions = [], []
        for stress in stresses:
            source = crops[stress]
            occlusions = OCCLUSIONS + (EXTRA if stress == 'clean' else ())
            for occlusion in occlusions:
                if occlusion == 'clean':
                    variant = source
                elif occlusion == 'occ_attachment':
                    variant = D.occlude_mask(source, target_region)
                elif occlusion == 'occ_other_attachment':
                    variant = D.occlude_mask(source, other_region)
                elif occlusion == 'occ_body':
                    variant = D.occlude_mask(source, body['region'])
                else:
                    variant = D.occlude_mask(source, background['region'])
                variants.append(variant)
                conditions.append((stress, occlusion))
        pending.append({
            'filename': filename, 'gt_crop': gt_crop, 'affine': affine,
            'q_gt': q_gt, 'target': target, 'competitor': competitor,
            'sym_partner': int(sym_partner[target]),
            'sym_distance': float(sym_distance[target]),
            'target_area': target_area,
            'body': body, 'background': background,
            'depth_gap': depth_gap, 'crops': variants,
            'conditions': conditions,
        })

        if len(pending) >= args.batch_frames:
            _run_batch(pending, rows, model, camera, xyz, args.device)
            pending = []
            if (frame_no + 1) % 100 == 0:
                print(f'  seed {args.seed}: {frame_no + 1}/{len(indices)} frames, '
                      f'{len(rows)} rows', flush=True)
    if pending:
        _run_batch(pending, rows, model, camera, xyz, args.device)

    frame_frame = pd.DataFrame(rows)
    summary = {
        'version': 'diag-s2-v2-20261214',
        'seed': int(args.seed),
        'arm': str(args.arm),
        'weight': str(weight),
        'frames_requested': int(len(indices)),
        'frames_used': int(frame_frame['filename'].nunique()) if len(frame_frame) else 0,
        'frames_skipped': int(skipped),
        'stress': stresses,
        'occlusions': list(OCCLUSIONS),
        'symmetry': {
            'plane': 'object x = 0',
            'partner': sym_partner.tolist(),
            'distance_m': sym_distance.tolist(),
            'valid_max_m': SYM_MAX_M,
        },
        'aggregate': aggregate(frame_frame, stresses) if len(frame_frame) else {},
    }
    out = D.ensure_dir(Path(args.out) / f'seed{args.seed}')
    frame_frame.to_csv(out / 'per_frame.csv', index=False)
    D.write_json(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
