"""Task 1: audit crop / keypoint / CAE / segmentation-label alignment.

The audit is CPU-light except the CAE phase.  It never changes the reported
protocol and writes only under ``results/diagnostics/alignment``.

Checks
------
1. Crop round trip: GT keypoints original -> 448 crop -> original, against the
   stored 3D projection.  Also compares the harness crop with the shipped
   ``ROISPEEDPLUSDataset`` crop pixel by pixel.
2. Heatmap round trip: UDP encode -> argmax -> decode for in-crop points.
3. CAE spatial motion: phase correlation between the 448 crop and the CAE
   output, for the shift-only option 8 and for random options.  Large motion
   would move appearance relative to the heatmap target and would be a
   supervision misalignment.
4. Segmentation labels: warp the part mask with the same affine, compare part
   class at the keypoint in mask space and in crop space, and aggregate the
   per-keypoint part histogram.
5. Face topology: plane fit of the 0-3 and 4-7 sets plus the nearest mesh face
   labels and normals.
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

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import _init_paths
import diag_lib as D
from dataset.ROISPEEDPLUSDataset import ROISPEEDPLUSDataset
from utils.deepaugment import OnlineDeepAugmentor
from utils.postprocess import normalized_to_heatmap


def _subset(frame_count, count, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(frame_count, size=min(count, frame_count),
                              replace=False))


def _crop_roundtrip(cfg, camera, xyz, split, indices):
    root = osp.join(cfg.DATASET.ROOT, cfg.DATASET.DATANAME)
    errors = []
    out_of_crop = 0
    total = 0
    mismatch = []
    for index in indices:
        row = split.iloc[int(index)]
        name = str(row[0])
        image = cv2.imread(osp.join(root, 'synthetic/images', name),
                           cv2.IMREAD_COLOR)
        gt = D.project_gt(row, camera, xyz)
        _, affine, kp_norm, _ = D.prepare_crop(image, gt)
        back = D.crop_to_original(kp_norm * np.asarray(D.INPUT_SIZE), affine)
        errors.append(np.linalg.norm(back - gt, axis=1))
        outside = np.any((kp_norm < 0) | (kp_norm > 1), axis=1)
        out_of_crop += int(outside.sum())
        total += len(outside)
        # Heatmap encode/decode on the in-crop points only.
        for point in kp_norm[~outside]:
            hm_xy = normalized_to_heatmap(point, D.INPUT_SIZE, D.HEATMAP_SIZE,
                                           udp=True, reflect=False)
            pixel = np.asarray(D.heatmap_to_input_pixel(
                hm_xy[None, :], D.INPUT_SIZE, D.HEATMAP_SIZE, True))[0]
            mismatch.append(np.linalg.norm(pixel - point * np.asarray(D.INPUT_SIZE)))
    errors = np.concatenate(errors)
    mismatch = np.asarray(mismatch)
    return {
        'frames': len(indices),
        'crop_roundtrip_px_max': float(errors.max()),
        'crop_roundtrip_px_mean': float(errors.mean()),
        'points_outside_crop_share': float(out_of_crop / max(total, 1)),
        'heatmap_roundtrip_px_max': float(mismatch.max()) if mismatch.size else None,
        'heatmap_roundtrip_px_mean': float(mismatch.mean()) if mismatch.size else None,
    }


def _crop_parity(cfg, indices):
    from dataset.target_generators import HeatmapGenerator
    generator = HeatmapGenerator(
        [int(size / cfg.DATASET.OUTPUT_SIZE[0])
         for size in cfg.DATASET.INPUT_SIZE],
        cfg.DATASET.NUM_KEYPOINTS, cfg.DATASET.SIGMA, udp=cfg.DATASET.UDP,
        input_size=cfg.DATASET.INPUT_SIZE,
        reflect_roi=cfg.DATASET.ROI.REFLECT_KEYPOINTS)
    dataset = ROISPEEDPLUSDataset(cfg, split='val', transforms=None,
                                  target_generators=[generator])
    root = osp.join(cfg.DATASET.ROOT, cfg.DATASET.DATANAME)
    differences = []
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    split = D.load_split(cfg)
    for index in indices[:20]:
        row = split.iloc[int(index)]
        image = cv2.imread(osp.join(root, 'synthetic/images', str(row[0])),
                           cv2.IMREAD_COLOR)
        gt = D.project_gt(row, camera, xyz)
        harness, _, _, _ = D.prepare_crop(image, gt)
        shipped = dataset[int(index)]
        if isinstance(shipped, tuple):
            shipped = shipped[0]
        differences.append(int(np.abs(harness.astype(np.int16)
                                      - np.asarray(shipped).astype(np.int16)).max()))
    return {'frames': len(differences),
            'crop_max_abs_diff': int(max(differences)) if differences else None}


def _phase_shift(before, after):
    gray_before = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_after = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY).astype(np.float32)
    (dx, dy), response = cv2.phaseCorrelate(gray_before, gray_after)
    return float(np.hypot(dx, dy)), float(response), (float(dx), float(dy))


def _cae_shift(cfg, indices, device):
    split = D.load_split(cfg)
    root = osp.join(cfg.DATASET.ROOT, cfg.DATASET.DATANAME)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    crops = []
    for index in indices[:32]:
        row = split.iloc[int(index)]
        image = cv2.imread(osp.join(root, 'synthetic/images', str(row[0])),
                           cv2.IMREAD_COLOR)
        gt = D.project_gt(row, camera, xyz)
        crop, _, _, _ = D.prepare_crop(image, gt)
        crops.append(crop)
    weight = D.resolve_path(cfg.AUGMENT.DEEPAUGMENT.WEIGHTS)
    augmentor = OnlineDeepAugmentor(
        str(weight), prob=1.0, device=device,
        input_size=int(cfg.AUGMENT.DEEPAUGMENT.INPUT_SIZE),
        resample_prob=1.0, resample_scope='image',
        skip_global_flip=bool(cfg.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP),
        shift_only=bool(cfg.AUGMENT.DEEPAUGMENT.SHIFT_ONLY))

    tensor = torch.from_numpy(np.stack(crops).transpose(0, 3, 1, 2)).float().div(255.0)
    tensor = tensor.to(device)

    original_crops = crops

    def summarize(rows):
        magnitudes = np.asarray([row[0] for row in rows])
        responses = np.asarray([row[1] for row in rows])
        valid = responses > 0.05
        return {
            'n': int(magnitudes.size),
            'valid_phase_response': int(valid.sum()),
            'shift_px_mean': float(magnitudes.mean()),
            'shift_px_median': float(np.median(magnitudes)),
            'shift_px_p95': float(np.percentile(magnitudes, 95)),
            'shift_px_max': float(magnitudes.max()),
            'shift_px_median_valid': float(np.median(magnitudes[valid]))
            if valid.any() else None,
            'phase_response_median': float(np.median(responses)),
            'shift_xy_median': [float(np.median([row[2][0] for row in rows])),
                                float(np.median([row[2][1] for row in rows]))],
        }

    per_option = {}
    for option in range(9):
        augmentor._redraw()
        with torch.no_grad():
            scaled = F.interpolate(tensor, size=(512, 512), mode='bilinear',
                                   align_corners=False)
            output = augmentor.cae(
                scaled, augmentor._perturbed, option=option,
                skip_global_flip=bool(cfg.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP),
                shift_only=bool(cfg.AUGMENT.DEEPAUGMENT.SHIFT_ONLY))
            output = F.interpolate(output, size=D.INPUT_SIZE,
                                   mode='bilinear', align_corners=False).clamp(0.0, 1.0)
        shifts = []
        for before, after in zip(original_crops, output.cpu().numpy()):
            after_uint8 = np.clip(np.round(after.transpose(1, 2, 0) * 255.0),
                                  0, 255).astype(np.uint8)
            shifts.append(_phase_shift(before, after_uint8))
        per_option[str(option)] = summarize(shifts)

    random.seed(41)
    np.random.seed(41)
    random_shifts = []
    with torch.no_grad():
        output = augmentor(tensor, normalized=False).cpu().numpy()
    for before, after in zip(crops, output):
        after_uint8 = np.clip(np.round(after.transpose(1, 2, 0) * 255.0),
                              0, 255).astype(np.uint8)
        random_shifts.append(_phase_shift(before, after_uint8))

    # Compare against the original crop: zero-shift response is a floor.
    identity = [(0.0, 1.0, (0.0, 0.0)) for _ in crops]
    return {
        'note': ('CAE runs after the 448 RoI crop; keypoints are not resampled by it. '
                 'Shift measures appearance movement relative to the heatmap target.'),
        'option8_shift_only': per_option['8'],
        'per_option': per_option,
        'random_options': summarize(random_shifts),
        'identity_floor': summarize(identity),
    }


def _boundary_distance(warped, gt_crop, search=3):
    """Distance from keypoints to the nearest class boundary, plus best shift."""
    if warped is None:
        return None
    boundary = np.zeros(warped.shape, dtype=np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    for class_id in np.unique(warped):
        binary = (warped == class_id).astype(np.uint8)
        boundary |= cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)
    distance = cv2.distanceTransform(1 - boundary, cv2.DIST_L2, 3)
    zero_values = []
    for point in np.asarray(gt_crop):
        x = int(round(point[0]))
        y = int(round(point[1]))
        if 0 <= x < distance.shape[1] and 0 <= y < distance.shape[0]:
            zero_values.append(float(distance[y, x]))
    if not zero_values:
        return None
    best = None
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            values = []
            for point in np.asarray(gt_crop):
                x = int(round(point[0] + dx))
                y = int(round(point[1] + dy))
                if 0 <= x < distance.shape[1] and 0 <= y < distance.shape[0]:
                    values.append(float(distance[y, x]))
            mean = float(np.mean(values)) if values else float('inf')
            if best is None or mean < best[0]:
                best = (mean, dx, dy)
    return {
        'zero': float(np.mean(zero_values)),
        'best': best[0],
        'shift': (best[1], best[2]),
    }


def _part_alignment(cfg, indices):
    split = D.load_split(cfg)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    root = osp.join(cfg.DATASET.ROOT, cfg.DATASET.DATANAME)
    hist = np.zeros((D.NUM_KEYPOINTS, 6), dtype=np.int64)
    crop_mismatch = 0
    crop_total = 0
    interior_mismatch = 0
    interior_total = 0
    boundary_mismatch = 0
    boundary_total = 0
    frames_with_mask = 0
    part_zero, part_best, binary_zero, binary_best = [], [], [], []
    part_shifts, binary_shifts = [], []
    for index in indices:
        row = split.iloc[int(index)]
        name = str(row[0])
        image = cv2.imread(osp.join(root, 'synthetic/images', name),
                           cv2.IMREAD_COLOR)
        gt = D.project_gt(row, camera, xyz)
        crop, affine, kp_norm, _ = D.prepare_crop(image, gt)
        mask = D.load_part_mask(name)
        if mask is None:
            continue
        frames_with_mask += 1
        gt_crop = kp_norm * np.asarray(D.INPUT_SIZE)
        warped = D.mask_to_crop(name, affine)
        part_metric = _boundary_distance(warped, gt_crop)
        if part_metric is not None:
            part_zero.append(part_metric['zero'])
            part_best.append(part_metric['best'])
            part_shifts.append(part_metric['shift'])
        binary = D.load_binary_mask(name)
        if binary is not None:
            warped_binary = D.warp_mask_to_crop(binary, affine)
            binary_metric = _boundary_distance(warped_binary, gt_crop)
            if binary_metric is not None:
                binary_zero.append(binary_metric['zero'])
                binary_best.append(binary_metric['best'])
                binary_shifts.append(binary_metric['shift'])
        height, width = mask.shape[:2]
        for k in range(D.NUM_KEYPOINTS):
            x = int(round(gt[k, 0] * width / 1920.0))
            y = int(round(gt[k, 1] * height / 1200.0))
            if not (0 <= x < width and 0 <= y < height):
                continue
            window = mask[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
            values, counts = np.unique(window, return_counts=True)
            non_background = values != 0
            if non_background.any():
                values = values[non_background]
                counts = counts[non_background]
            majority = int(values[np.argmax(counts)])
            hist[k, majority] += 1
            is_interior = len([v for v in np.unique(window) if v != 0]) == 1
            if warped is not None:
                cx = int(round(gt_crop[k, 0]))
                cy = int(round(gt_crop[k, 1]))
                if 0 <= cx < warped.shape[1] and 0 <= cy < warped.shape[0]:
                    crop_total += 1
                    mismatch = int(warped[cy, cx]) != majority
                    crop_mismatch += int(mismatch)
                    if is_interior:
                        interior_total += 1
                        interior_mismatch += int(mismatch)
                    else:
                        boundary_total += 1
                        boundary_mismatch += int(mismatch)
    rates = {}
    for k in range(D.NUM_KEYPOINTS):
        row = hist[k]
        if row.sum():
            rates[str(k)] = {D.PART_NAMES[i]: float(row[i] / row.sum())
                             for i in range(len(D.PART_NAMES)) if row[i]}
    def _mean(values):
        return float(np.mean(values)) if values else None

    def _mode(values):
        return list(max(set(values), key=values.count)) if values else None

    return {
        'frames_with_mask': frames_with_mask,
        'per_keypoint_part_share': rates,
        'crop_vs_mask_class_mismatch_rate': (
            float(crop_mismatch / crop_total) if crop_total else None),
        'crop_vs_mask_class_samples': crop_total,
        'interior_mismatch_rate': (
            float(interior_mismatch / interior_total) if interior_total else None),
        'interior_samples': interior_total,
        'part_boundary_mismatch_rate': (
            float(boundary_mismatch / boundary_total) if boundary_total else None),
        'part_boundary_samples': boundary_total,
        'part_boundary_distance_px': _mean(part_zero),
        'part_boundary_distance_at_best_px': _mean(part_best),
        'part_boundary_best_shift_px': (
            [float(np.mean([s[0] for s in part_shifts])),
             float(np.mean([s[1] for s in part_shifts]))]
            if part_shifts else None),
        'part_boundary_best_shift_mode': _mode(part_shifts),
        'binary_boundary_distance_px': _mean(binary_zero),
        'binary_boundary_distance_at_best_px': _mean(binary_best),
        'binary_boundary_best_shift_mode': _mode(binary_shifts),
        'note': ('The keypoints sit on object/part corners by construction. A '
                 'single-pixel class comparison at the keypoint is unstable; '
                 'the boundary distance and best-shift search are the alignment '
                 'evidence. Interior means one non-background class in the '
                 '7x7 mask window.'),
    }


def _face_topology(cfg):
    xyz = D.load_xyz(cfg)
    output = {}
    for name, group in (('upper_0_3', D.UPPER_PANEL), ('lower_4_7', D.LOWER_DECK)):
        points = xyz[list(group)]
        center = points.mean(axis=0)
        _, _, vh = np.linalg.svd(points - center)
        normal = vh[-1]
        if np.dot(normal, center - xyz.mean(axis=0)) < 0:
            normal = -normal
        residual = np.abs((points - center) @ normal)
        projected = (points - center) @ vh[:2].T
        sides = np.sort(projected.max(axis=0) - projected.min(axis=0))
        output[name] = {
            'points': list(map(int, group)),
            'center': center.tolist(),
            'normal': normal.tolist(),
            'plane_residual_m_max': float(residual.max()),
            'side_lengths_m': [float(sides[0]), float(sides[1])],
            'diagonal_m': float(np.hypot(sides[0], sides[1])),
        }
    output['plane_separation_m'] = float(np.linalg.norm(
        np.asarray(output['upper_0_3']['center'])
        - np.asarray(output['lower_4_7']['center'])))
    output['normal_dot'] = float(np.dot(np.asarray(output['upper_0_3']['normal']),
                                        np.asarray(output['lower_4_7']['normal'])))
    # Nearest mesh face labels, an independent check of the part identity.
    from scipy.io import loadmat
    _, _, _, normals, centroids = D._mesh()
    labels = np.load(D.repo_root() / 'src/utils/models/tango_mesh_face_labels.npy')
    mesh = {}
    for k, point in enumerate(xyz):
        distance = np.linalg.norm(centroids - point, axis=1)
        select = np.argsort(distance)[:30]
        values, counts = np.unique(labels[select], return_counts=True)
        mesh[str(k)] = {
            'nearest_face_distance_m': float(distance.min()),
            'neighbour_part_share': {D.PART_NAMES[int(v)]: float(c / counts.sum())
                                     for v, c in zip(values, counts)},
        }
    output['mesh_nearest_faces'] = mesh
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=200)
    parser.add_argument('--seed', type=int, default=20261214)
    parser.add_argument('--arm', default='base')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out', default='results/diagnostics/alignment')
    args = parser.parse_args()

    cfg, _, weight = D.load_model(2025, args.device, args.arm)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    split = D.load_split(cfg)
    indices = _subset(len(split), args.frames, args.seed)
    digest = hashlib.sha256()
    with open(weight, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)

    payload = {
        'version': 'diag-alignment-v1-20261214',
        'arm': str(args.arm),
        'weight': str(weight),
        'weight_sha256': digest.hexdigest(),
        'frames': len(indices),
        'seed': args.seed,
        'protocol': 'strict spnv3; GT RoI x1.2; 448 crop',
        'crop': _crop_roundtrip(cfg, camera, xyz, split, indices),
        'crop_parity_with_dataset': _crop_parity(cfg, indices),
        'cae': _cae_shift(cfg, indices, args.device),
        'segmentation': _part_alignment(cfg, indices),
        'face_topology': _face_topology(cfg),
    }
    out = D.ensure_dir(args.out)
    D.write_json(out / 'audit.json', payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
