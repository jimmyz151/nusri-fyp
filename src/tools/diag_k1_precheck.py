"""K1 pre-training diagnostic: weak teacher reliability on random training RoI.

Diagnostic only.  Frozen zznet_v1.1 seed 2025/2026/2027 teachers, synthetic
train frames only (no HIL data, no training, no evaluation protocol change).
It checks the teacher ensemble on the same random training RoI crop/target the
student receives, looks at crop scale/shift strata, out-of-crop keypoints,
visibility groups, heatmap peak/width, gradient overlap of GT vs KD losses on
an official-pretrained student, and optional teacher forward cost.

Nothing in this script writes a reported table or an experiment record.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import hashlib
import json
import math
import os
import os.path as osp
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

import _init_paths
import diag_lib as D
import diag_p_common as C
from diag_p2_ensemble import SEEDS
from diag_p4_distill import V11TrainAugmenter, _heatmap_generator
from nets.build import build_spnv2
from nets.loss.heatmap_loss import _weighted_heatmap_mse
from utils.distill import build_teacher_ensemble, preserve_rng_state
from utils.utils import set_seeds_cudnn
from utils.roi import (
    bbox_to_crop, crop_resize, points_to_crop, shift_box, square_expand_box,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MODEL_NAMES = [f'seed{s}' for s in SEEDS] + ['ensemble']
HEATMAP_STRIDE = 4.0  # 448 / 112


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _load_train(cfg):
    path = Path(cfg.DATASET.ROOT) / cfg.DATASET.DATANAME / cfg.TRAIN.TRAIN_CSV
    return pd.read_csv(path, header=None), path


def _select(total, frames, seed):
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(int(total), size=min(int(frames), int(total)),
                              replace=False))


def _select_positions(total, count, seed):
    """Independently sample sorted positions inside the 512-frame stream."""
    total = int(total)
    count = min(int(count), total)
    if count <= 0:
        return np.zeros((0,), dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(total, size=count, replace=False))


def _sample_train_crop(cfg, image, gt, geom_rng):
    """Exact dataset random training crop + geometry metadata."""
    points = np.asarray(gt, dtype=np.float64).reshape(-1, 2)
    raw_box = np.array([points[:, 0].min(), points[:, 1].min(),
                        points[:, 0].max(), points[:, 1].max()],
                       dtype=np.float64)
    base_side = max(raw_box[2] - raw_box[0], raw_box[3] - raw_box[1])
    k = geom_rng.uniform(float(cfg.DATASET.ROI.K_MIN),
                         float(cfg.DATASET.ROI.K_MAX))
    box = square_expand_box(raw_box, k, float(cfg.DATASET.ROI.MIN_SIDE))
    jitter = float(cfg.DATASET.ROI.CENTER_JITTER) * (box[2] - box[0])
    dx = geom_rng.uniform(-jitter, jitter) if jitter > 0 else 0.0
    dy = geom_rng.uniform(-jitter, jitter) if jitter > 0 else 0.0
    if jitter > 0:
        box = shift_box(box, dx, dy)
    crop_side = box[2] - box[0]
    crop, affine = crop_resize(
        image, box, tuple(map(int, cfg.DATASET.INPUT_SIZE)),
        border_mode=str(cfg.DATASET.ROI.CROP_BORDER))
    kp_norm = points_to_crop(gt, affine, cfg.DATASET.INPUT_SIZE)
    bbox = np.clip(bbox_to_crop(raw_box, affine, cfg.DATASET.INPUT_SIZE),
                   0.0, 1.0).astype(np.float32)
    realized_k = float(crop_side / max(base_side, 1e-9))
    offset_frac = float(math.hypot(dx, dy) / max(crop_side, 1e-9))
    return {
        'crop': np.ascontiguousarray(crop),
        'affine': affine,
        'kp_norm': kp_norm,
        'bbox': bbox,
        'crop_k': realized_k,
        'center_offset_frac': offset_frac,
        'center_offset_px': float(math.hypot(dx, dy)),
        'crop_side_px': float(crop_side),
    }


def _prepare_item(cfg, split, row_index, geom_rng, camera, xyz, generator):
    row = split.iloc[int(row_index)]
    filename = str(row[0])
    root = osp.join(cfg.DATASET.ROOT, cfg.DATASET.DATANAME)
    image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                       cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(filename)
    gt = D.project_gt(row, camera, xyz)
    crop_info = _sample_train_crop(cfg, image, gt, geom_rng)
    kp_norm = crop_info['kp_norm']
    gt_crop = kp_norm * np.asarray(D.INPUT_SIZE)
    gt_hm = generator(kp_norm)
    q_gt = np.asarray(row[5:9], dtype=np.float64)
    t_gt = np.asarray(row[9:12], dtype=np.float64)
    rotation = D.rot_from_quat(q_gt)
    camera_center = -rotation.T @ t_gt
    ray = D.raycast_visible(camera_center, xyz)
    depth = (rotation @ xyz.T + t_gt[:, None])[2]
    labels, _, _, gap = D.group_labels(depth)
    out_mask = (kp_norm[:, 0] < 0.0) | (kp_norm[:, 0] > 1.0) | \
        (kp_norm[:, 1] < 0.0) | (kp_norm[:, 1] > 1.0)
    return {
        'filename': filename,
        'crop': crop_info['crop'],
        'affine': crop_info['affine'],
        'kp_norm': kp_norm,
        'gt_crop': gt_crop,
        'gt_hm': gt_hm,
        'bbox': crop_info['bbox'],
        'crop_k': crop_info['crop_k'],
        'center_offset_frac': crop_info['center_offset_frac'],
        'center_offset_px': crop_info['center_offset_px'],
        'q_gt': q_gt,
        't_gt': t_gt,
        'ray': ray,
        'depth_gap': float(gap),
        'out_mask': out_mask,
        'labels': labels,
    }


def _prepare_batch(cfg, split, indices, positions, camera, xyz, generator,
                   seed, workers):
    def one(pos):
        rng = random.Random(int((seed * 1000003 + int(pos) * 7919 + 31)
                                % (2 ** 31)))
        return _prepare_item(cfg, split, indices[pos], rng, camera, xyz,
                             generator)
    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            return list(pool.map(one, positions))
    return [one(pos) for pos in positions]


def _bchw(crops):
    return torch.from_numpy(
        np.stack([np.ascontiguousarray(c).transpose(2, 0, 1)
                  for c in crops], axis=0)).to(torch.uint8)


def _decode_stats(hm, gt_crop, camera, xyz, affine, q_gt):
    decode = D.decode_heatmaps(hm)
    dark = decode['dark_px']
    error = np.linalg.norm(dark - gt_crop, axis=1)
    q, t, _ = D.solve_pose(dark, affine, camera, xyz)
    if q is None:
        er = float('nan')
        fail30 = True
    else:
        er = float(D.angular_error(q, q_gt))
        fail30 = bool(er > 30.0)
    j6 = bool(int((error > 10.0).sum()) >= 6)
    return error, er, fail30, j6, dark


def _heatmap_shape_stats(hm):
    # hm [K,H,W]; peak, sum and a half-max area width in 448-crop pixels.
    peaks = hm.reshape(hm.shape[0], -1).max(axis=1)
    sums = hm.reshape(hm.shape[0], -1).sum(axis=1)
    half_area = (hm >= 0.5 * peaks[:, None, None]).reshape(
        hm.shape[0], -1).sum(axis=1)
    width_crop = 2.0 * np.sqrt(half_area / np.pi) * HEATMAP_STRIDE
    return peaks, sums, width_crop


def _heatmap_mse(hm, gt_hm):
    # Same reduction as training: spatial sum, keypoint mean.
    return float(np.mean(np.sum((hm - gt_hm) ** 2, axis=(1, 2))))


def _mean_or_none(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(finite.mean())


def _median_p95(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {'n': 0, 'median': None, 'p95': None, 'mean': None}
    return {'n': int(finite.size), 'median': float(np.median(finite)),
            'p95': float(np.percentile(finite, 95)),
            'mean': float(finite.mean())}


def _summarize_frame_strata(frame):
    blocks = {}
    # (low, high, label); a None high means an open-ended top bucket.
    k_bins = [(1.0, 1.1, '1.0-1.1'), (1.1, 1.2, '1.1-1.2'),
              (1.2, 1.3, '1.2-1.3'), (1.3, 1.4, '1.3-1.4'),
              (1.4, None, '1.4+')]
    offset_bins = [(0.0, 0.025, '0.0-0.025'), (0.025, 0.05, '0.025-0.05'),
                   (0.05, 0.075, '0.05-0.075'), (0.075, None, '0.075+')]
    for name, bins, column in (
            ('crop_k', k_bins, 'crop_k'),
            ('center_offset_frac', offset_bins, 'center_offset_frac')):
        strata = {}
        for low, high, key in bins:
            if high is None:
                mask = frame[column] >= low
            else:
                mask = (frame[column] >= low) & (frame[column] < high)
            sub = frame.loc[mask]
            if sub.empty:
                continue
            strata[key] = {
                'frames': int(len(sub)),
                'ensemble_keypoint_error_mean': float(
                    sub['ensemble_dark_mean_px'].mean()),
                'ensemble_heatmap_mse_mean': float(
                    sub['ensemble_heatmap_mse'].mean()),
                'ensemble_er_mean': float(sub['ensemble_er_deg'].mean()),
                'teachers': {
                    m: {
                        'keypoint_error_mean': float(
                            sub[f'{m}_dark_mean_px'].mean()),
                        'heatmap_mse_mean': float(
                            sub[f'{m}_heatmap_mse'].mean()),
                    } for m in MODEL_NAMES if m != 'ensemble'
                },
            }
        blocks[name] = {'bins': strata}
    return blocks


def run_teacher_stats(args, cfg, teachers, split, indices, camera, xyz,
                      generator, outdir):
    frame_rows = []
    point_rows = []
    batch = int(args.batch_frames)
    for start in range(0, len(indices), batch):
        positions = list(range(start, min(start + batch, len(indices))))
        items = _prepare_batch(cfg, split, indices, positions, camera, xyz,
                               generator, args.seed, args.load_workers)
        crops = [item['crop'] for item in items]
        members, mean_hm = teachers.forward_with_members(
            _bchw(crops), device=args.device)
        all_hms = [h.cpu().numpy() for h in members] + [mean_hm.cpu().numpy()]
        for i, item in enumerate(items):
            row = {
                'filename': item['filename'],
                'crop_k': float(item['crop_k']),
                'center_offset_frac': float(item['center_offset_frac']),
                'center_offset_px': float(item['center_offset_px']),
                'n_out_points': int(item['out_mask'].sum()),
                'any_out': bool(item['out_mask'].any()),
            }
            for model, hms in zip(MODEL_NAMES, all_hms):
                hm = hms[i]
                error, er, fail30, j6, dark = _decode_stats(
                    hm, item['gt_crop'], camera, xyz, item['affine'],
                    item['q_gt'])
                mse = _heatmap_mse(hm, item['gt_hm'])
                peaks, sums, widths = _heatmap_shape_stats(hm)
                row[f'{model}_er_deg'] = er
                row[f'{model}_fail30'] = fail30
                row[f'{model}_j6'] = j6
                row[f'{model}_dark_mean_px'] = float(error.mean())
                row[f'{model}_heatmap_mse'] = mse
                row[f'{model}_peak_median'] = float(np.median(peaks))
                row[f'{model}_width_median_px'] = float(np.median(widths))
                for kp in range(D.NUM_KEYPOINTS):
                    group = ('attachment' if kp in D.ATTACHMENTS
                             else ('visible' if item['ray'][kp] else 'occluded'))
                    gt_hm_k = item['gt_hm'][kp]
                    hm_k = hm[kp]
                    point_rows.append({
                        'filename': item['filename'],
                        'model': model,
                        'kp': int(kp),
                        'group': group,
                        'ray_visible': bool(item['ray'][kp]),
                        'out_of_crop': bool(item['out_mask'][kp]),
                        'dark_error_px': float(error[kp]),
                        'dark_x': float(dark[kp, 0]),
                        'dark_y': float(dark[kp, 1]),
                        'peak': float(hm_k.max()),
                        'heatmap_sum': float(hm_k.sum()),
                        'width_px': float(widths[kp]),
                        'gt_heatmap_max': float(gt_hm_k.max()),
                        'gt_heatmap_sum': float(gt_hm_k.sum()),
                        'gt_heatmap_mse_contribution': float(
                            np.sum((hm_k - gt_hm_k) ** 2)),
                    })
            frame_rows.append(row)
        done = min(start + batch, len(indices))
        if done % 128 == 0 or done == len(indices):
            print(f'K1 precheck teacher: {done}/{len(indices)} frames',
                  flush=True)
    frame = pd.DataFrame(frame_rows)
    points = pd.DataFrame(point_rows)
    frame.to_csv(osp.join(outdir, 'per_frame.csv'), index=False)
    points.to_csv(osp.join(outdir, 'per_point.csv'), index=False)

    summary = {
        'frames': int(len(frame)),
        'models': {},
        'groups': {},
        'crop_strata': _summarize_frame_strata(frame),
        'out_of_crop': {},
        'teacher_dispersion': {},
        'teacher_heatmap_vs_gt': {},
        'peak_width': {},
    }
    for model in MODEL_NAMES:
        summary['models'][model] = {
            'keypoint_error_px': _median_p95(
                frame[f'{model}_dark_mean_px'].to_numpy()),
            'heatmap_mse_spatial_sum': _median_p95(
                frame[f'{model}_heatmap_mse'].to_numpy()),
            'er_deg_mean': _mean_or_none(frame[f'{model}_er_deg'].to_numpy()),
            'fail30_count': int(frame[f'{model}_fail30'].astype(bool).sum()),
            'j6_count': int(frame[f'{model}_j6'].astype(bool).sum()),
        }
        sub = points[points['model'] == model]
        summary['groups'][model] = {}
        in_crop = ~sub['out_of_crop'].astype(bool)
        group_masks = {
            'all': np.ones(len(sub), dtype=bool),
            'in_crop': in_crop.to_numpy(),
            'out_of_crop': (~in_crop).to_numpy(),
            'visible_in_crop': ((sub['group'] == 'visible') & in_crop).to_numpy(),
            'occluded_in_crop': ((sub['group'] == 'occluded') & in_crop).to_numpy(),
            'attachment_in_crop': ((sub['group'] == 'attachment') & in_crop).to_numpy(),
            'visible_all': (sub['group'] == 'visible').to_numpy(),
            'occluded_all': (sub['group'] == 'occluded').to_numpy(),
            'attachment_all': (sub['group'] == 'attachment').to_numpy(),
            'attachment_visible_in_crop': (
                (sub['kp'] >= 8) & sub['ray_visible'] & in_crop).to_numpy(),
            'attachment_occluded_in_crop': (
                (sub['kp'] >= 8) & ~sub['ray_visible'] & in_crop).to_numpy(),
        }
        for group, mask in group_masks.items():
            g = sub.loc[mask]
            summary['groups'][model][group] = {
                'points': int(len(g)),
                'dark_error_px': _median_p95(g['dark_error_px'].to_numpy()),
                'pck_5': float((g['dark_error_px'] <= 5).mean())
                if len(g) else None,
                'pck_10': float((g['dark_error_px'] <= 10).mean())
                if len(g) else None,
                'pck_20': float((g['dark_error_px'] <= 20).mean())
                if len(g) else None,
                'heatmap_mse_contribution': _median_p95(
                    g['gt_heatmap_mse_contribution'].to_numpy()),
                'peak': _median_p95(g['peak'].to_numpy()),
                'heatmap_sum': _median_p95(g['heatmap_sum'].to_numpy()),
                'gt_heatmap_max_mean': _mean_or_none(
                    g['gt_heatmap_max'].to_numpy()),
                'gt_heatmap_sum_mean': _mean_or_none(
                    g['gt_heatmap_sum'].to_numpy()),
            }
        summary['peak_width'][model] = {
            'peak': _median_p95(sub['peak'].to_numpy()),
            'heatmap_sum': _median_p95(sub['heatmap_sum'].to_numpy()),
            'width_px': _median_p95(sub['width_px'].to_numpy()),
        }
        summary['teacher_heatmap_vs_gt'][model] = {
            'frame_mse': _median_p95(
                frame[f'{model}_heatmap_mse'].to_numpy()),
            'gt_heatmap_sum_median': float(sub['gt_heatmap_sum'].median()),
        }
    seed_model_names = [f'seed{s}' for s in SEEDS]
    summary['models']['teacher_mean'] = {
        'keypoint_error_px_per_frame_mean': float(np.mean([
            frame[f'{m}_dark_mean_px'].to_numpy() for m in seed_model_names])),
        'heatmap_mse_spatial_sum_per_frame_mean': float(np.mean([
            frame[f'{m}_heatmap_mse'].to_numpy() for m in seed_model_names])),
        'note': 'mean over the three individual teachers; compare with ensemble',
    }
    any_out = frame['any_out'].astype(bool)
    ens_points = points[points['model'] == 'ensemble']
    out_pts = ens_points[ens_points['out_of_crop'].astype(bool)]
    in_pts = ens_points[~ens_points['out_of_crop'].astype(bool)]
    out_summary = {
        'frames_any_out': int(any_out.sum()),
        'frames_any_out_share': float(any_out.mean()) if len(frame) else None,
        'points_out_of_crop': int(ens_points['out_of_crop'].sum()),
        'points_total': int(len(ens_points)),
        'out_points_share': float(len(out_pts) / max(1, len(ens_points))),
        'out_points_gt_heatmap_sum_mean': _mean_or_none(
            out_pts['gt_heatmap_sum'].to_numpy()),
        'in_points_gt_heatmap_sum_mean': _mean_or_none(
            in_pts['gt_heatmap_sum'].to_numpy()),
        'out_points_gt_heatmap_max_mean': _mean_or_none(
            out_pts['gt_heatmap_max'].to_numpy()),
        'out_points_gt_heatmap_no_peak_share': float(
            (out_pts['gt_heatmap_max'] < 1e-3).mean()) if len(out_pts) else None,
        'out_points_dark_error_mean': _mean_or_none(
            out_pts['dark_error_px'].to_numpy()),
        'in_points_dark_error_mean': _mean_or_none(
            in_pts['dark_error_px'].to_numpy()),
        'out_points_heatmap_mse_contribution_mean': _mean_or_none(
            out_pts['gt_heatmap_mse_contribution'].to_numpy()),
        'in_points_heatmap_mse_contribution_mean': _mean_or_none(
            in_pts['gt_heatmap_mse_contribution'].to_numpy()),
        'out_points_peak_median': float(out_pts['peak'].median())
        if len(out_pts) else None,
        'in_points_peak_median': float(in_pts['peak'].median())
        if len(in_pts) else None,
        'out_points_heatmap_sum_median': float(out_pts['heatmap_sum'].median())
        if len(out_pts) else None,
        'in_points_heatmap_sum_median': float(in_pts['heatmap_sum'].median())
        if len(in_pts) else None,
        'by_frame': {},
    }
    for key, mask in (('any_out', any_out), ('no_out', ~any_out)):
        sub = frame.loc[mask]
        if sub.empty:
            continue
        out_summary['by_frame'][key] = {
            'frames': int(len(sub)),
            'ensemble_dark_mean_px': float(sub['ensemble_dark_mean_px'].mean()),
            'ensemble_heatmap_mse': float(sub['ensemble_heatmap_mse'].mean()),
            'ensemble_er_deg': float(sub['ensemble_er_deg'].mean()),
        }
    summary['out_of_crop'] = out_summary
    seed_names = [f'seed{s}' for s in SEEDS]
    spreads = []
    for (filename, kp), group in points[
            points['model'].isin(seed_names)].groupby(['filename', 'kp']):
        coords = group[['dark_x', 'dark_y']].to_numpy(dtype=np.float64)
        if len(coords) != len(SEEDS):
            continue
        centroid = coords.mean(axis=0)
        spreads.append(float(np.linalg.norm(coords - centroid, axis=1).mean()))
    summary['teacher_dispersion'] = _median_p95(spreads)
    return frame, points, summary


def _normalize_tensor_hwc(crops):
    array = np.stack(crops, axis=0).astype(np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(array.transpose(0, 3, 1, 2))


def _state_dict_digest(model):
    """Deterministic SHA-256 of the initial state dict (CPU float tensors)."""
    digest = hashlib.sha256()
    for key in sorted(model.state_dict().keys()):
        tensor = model.state_dict()[key].detach().cpu().float().contiguous()
        digest.update(key.encode('utf-8'))
        digest.update(str(tuple(tensor.shape)).encode('utf-8'))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _grad_norm(grads):
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float((grad.detach().float() ** 2).sum().item())
    return math.sqrt(total)


def _module_parameter_groups(student, params):
    """Parameter index groups: full, backbone, last ViT block, head, 1x1 head."""
    index = {id(p): i for i, p in enumerate(params)}
    groups = {name: [] for name in
              ('full', 'backbone', 'backbone_last_block', 'head',
               'head_final_1x1')}
    blocks = getattr(getattr(getattr(student, 'backbone', None), 'model', None),
                     'blocks', None)
    last_block_ids = {id(p) for p in blocks[-1].parameters()} if blocks else set()
    head_modules = getattr(student, 'heads', None)
    head = head_modules[0] if head_modules else None
    head_ids = {id(p) for p in head.parameters()} if head is not None else set()
    final = getattr(head, 'head', None)
    final_ids = {id(p) for p in final.parameters()} if final is not None else set()
    for name, param in student.named_parameters():
        if not param.requires_grad or id(param) not in index:
            continue
        i = index[id(param)]
        groups['full'].append(i)
        if name.startswith('backbone.'):
            groups['backbone'].append(i)
        if id(param) in last_block_ids:
            groups['backbone_last_block'].append(i)
        if id(param) in head_ids:
            groups['head'].append(i)
        if id(param) in final_ids:
            groups['head_final_1x1'].append(i)
    return groups


def _subset_grad_metrics(g_gt, g_kd, indices, lam, eps=1e-12):
    n_gt2 = 0.0
    n_kd2 = 0.0
    dot = 0.0
    total2 = 0.0
    total_dot_gt = 0.0
    effective2 = 0.0
    if len(indices) == 0:
        return {'grad_norm_gt': 0.0, 'grad_norm_kd': 0.0,
                'grad_cosine_gt_kd': 0.0, 'weighted_kd_norm': 0.0,
                'weighted_kd_share_of_grad_terms': 0.0,
                'total_grad_norm': 0.0, 'total_grad_norm_over_gt': 0.0,
                'cosine_total_vs_gt': 0.0, 'angle_total_vs_gt_deg': 0.0,
                'effective_grad_change_relative_to_gt': 0.0,
                'effective_grad_change_relative_to_total': 0.0}
    scale = 1.0 / (1.0 + lam)
    for i in indices:
        a = g_gt[i]
        b = g_kd[i]
        if a is None and b is None:
            continue
        aa = torch.zeros_like(b) if a is None else a.detach().float()
        bb = torch.zeros_like(a) if b is None else b.detach().float()
        n_gt2 += float((aa * aa).sum().item())
        n_kd2 += float((bb * bb).sum().item())
        dot += float((aa * bb).sum().item())
        tot = (aa + lam * bb) * scale
        diff = tot - aa
        total2 += float((tot * tot).sum().item())
        total_dot_gt += float((tot * aa).sum().item())
        effective2 += float((diff * diff).sum().item())
    n_gt = math.sqrt(n_gt2)
    n_kd = math.sqrt(n_kd2)
    total_norm = math.sqrt(total2)
    effective_norm = math.sqrt(effective2)
    cos = dot / max(n_gt * n_kd, eps)
    cos_total_gt = total_dot_gt / max(n_gt * total_norm, eps)
    out = {
        'grad_norm_gt': n_gt,
        'grad_norm_kd': n_kd,
        'grad_cosine_gt_kd': float(cos),
        'weighted_kd_norm': float(lam * n_kd),
        'weighted_kd_share_of_grad_terms': float(
            (lam * n_kd) / max(n_gt + lam * n_kd, eps)),
        'total_grad_norm': float(total_norm),
        'total_grad_norm_over_gt': float(total_norm / max(n_gt, eps)),
        'cosine_total_vs_gt': float(cos_total_gt),
        'angle_total_vs_gt_deg': float(np.degrees(np.arccos(
            np.clip(cos_total_gt, -1.0, 1.0)))),
        'effective_grad_change_relative_to_gt': float(
            effective_norm / max(n_gt, eps)),
        'effective_grad_change_relative_to_total': float(
            effective_norm / max(total_norm, eps)),
    }
    return out


def _grad_stats(student, params, images, gt_hm, teacher_hm, lam):
    features = student.backbone(images)
    features = student.neck(features)
    hm = student.heads[0].decode(features)
    loss_gt = _weighted_heatmap_mse(hm, gt_hm, None)
    loss_kd = _weighted_heatmap_mse(hm, teacher_hm, None)
    g_gt = torch.autograd.grad(loss_gt, params, retain_graph=True,
                               allow_unused=True)
    g_kd = torch.autograd.grad(loss_kd, params, retain_graph=True,
                               allow_unused=True)
    groups = _module_parameter_groups(student, params)
    result = {
        'loss_gt': float(loss_gt.detach()),
        'loss_kd': float(loss_kd.detach()),
    }
    for name, indices in groups.items():
        metrics = _subset_grad_metrics(g_gt, g_kd, indices, lam)
        for key, value in metrics.items():
            result[f'{name}_{key}'] = float(value)
    return result


def _load_weights_into(student, path):
    state = torch.load(str(path), map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    student.load_state_dict(state, strict=True)


def run_gradient_probe(args, cfg, teachers, split, indices, positions, camera,
                       xyz, generator, outdir, tag='initialization',
                       student_weights=None):
    """Gradient norm / cosine of L_gt vs L_kd on a seeded student.

    ``indices`` is the sorted 512-frame teacher sample; ``positions`` are the
    independently sampled positions inside that stream, so each gradient frame
    keeps its original crop/augmentation seed while the subset is unbiased.
    With ``student_weights=None`` the official DeiT III-S/16 init is used with
    the formal training seed; with a path, those weights are loaded as a
    converged-student mechanism reference.
    """
    if len(positions) == 0:
        return None
    with preserve_rng_state():
        # Match the formal training initialisation (seed 2025): official
        # DeiT III-S/16 weights plus the same seeded random deconv/head init.
        set_seeds_cudnn(cfg, seed=cfg.SEED)
        student = build_spnv2(cfg)
        if student_weights is not None:
            weight_path = D.resolve_path(str(student_weights))
            if not weight_path.is_file():
                raise FileNotFoundError(weight_path)
            _load_weights_into(student, weight_path)
            init_digest = _state_dict_digest(student)
            weight_sha = _sha256(weight_path)
            weight_str = str(weight_path)
            note = ('converged zznet_v1.1 seed-2025 student; mechanism '
                    'reference only (the weights are one of the teachers)')
        else:
            weight_str = str(cfg.MODEL.BACKBONE.PRETRAINED)
            weight_sha = (_sha256(D.resolve_path(cfg.MODEL.BACKBONE.PRETRAINED))
                          if D.resolve_path(cfg.MODEL.BACKBONE.PRETRAINED).is_file()
                          else None)
            init_digest = _state_dict_digest(student)
            note = ('official DeiT III-S/16 init + seeded head init; no '
                    'trained v1.1 weights loaded')
    student.to(args.device)
    student.eval()
    params = [p for p in student.parameters() if p.requires_grad]
    augmenter = None
    if args.grad_view == 'augmented':
        augmenter = V11TrainAugmenter(cfg, args.device, args.aug_seed,
                                      split_id=0)
        augmenter.prepare_gates(len(indices))
    stats = []
    batch = int(args.grad_batch_frames)
    for start in range(0, len(positions), batch):
        batch_positions = list(map(int, positions[start:start + batch]))
        items = _prepare_batch(cfg, split, indices, batch_positions, camera,
                               xyz, generator, args.aug_seed,
                               args.load_workers)
        clean_crops = [it['crop'] for it in items]
        _, mean_hm = teachers.forward_with_members(
            _bchw(clean_crops), device=args.device)
        teacher_hm = mean_hm.detach()
        if augmenter is not None:
            student_crops = augmenter.augment_batch(
                clean_crops, [it['bbox'] for it in items], batch_positions)
        else:
            student_crops = clean_crops
        images = _normalize_tensor_hwc(student_crops).to(args.device)
        gt_hm = torch.from_numpy(
            np.stack([it['gt_hm'] for it in items], axis=0)).float().to(
                args.device)
        with torch.enable_grad():
            row = _grad_stats(student, params, images, gt_hm, teacher_hm,
                              float(cfg.DISTILL.LAMBDA))
        row['positions'] = batch_positions
        row['filenames'] = [it['filename'] for it in items]
        stats.append(row)
        done = min(start + len(batch_positions), len(positions))
        if done % 16 == 0 or done == len(positions):
            print(f'K1 precheck gradient ({tag}): {done}/{len(positions)} frames',
                  flush=True)
    summary = {
        'tag': tag,
        'student_init': {
            'seed': int(cfg.SEED),
            'seed_logic': 'set_seeds_cudnn(cfg, seed=cfg.SEED) before build_spnv2',
            'weights_loaded': student_weights is not None,
            'weights_path': weight_str,
            'weights_sha256': weight_sha,
            'state_sha256': init_digest,
            'note': note,
        },
        'student_mode': 'eval',
        'student_view': args.grad_view,
        'lambda': float(cfg.DISTILL.LAMBDA),
        'precision': 'fp32',
        'training_precision': str(cfg.TRAIN.AMP_DTYPE),
        'gradient_batch_frames': int(batch),
        'training_batch_frames': int(cfg.TRAIN.IMAGES_PER_GPU),
        'note': ('gradient probe runs FP32 eval with the specified mini '
                 'gradient batch; formal training runs BF16 autocast with '
                 'TRAIN.IMAGES_PER_GPU, so absolute norms are comparable only '
                 'within this probe; use ratios/cosines for interpretation'),
        'frames': int(len(positions)),
        'positions': [int(p) for p in positions],
        'filenames': [str(split.iloc[int(indices[int(p)]), 0])
                      for p in positions],
        'batch_frames': int(batch),
        'batches': stats,
        'mean': {},
    }
    keys = [k for k in stats[0].keys() if k not in ('positions', 'filenames')]
    for key in keys:
        vals = np.asarray([row[key] for row in stats], dtype=np.float64)
        summary['mean'][key] = {
            'mean': float(vals.mean()), 'min': float(vals.min()),
            'max': float(vals.max())}
    with open(osp.join(outdir, f'gradient_probe_{tag}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


@torch.no_grad()
def run_cost_probe(args, cfg, teachers, split, indices, camera, xyz,
                   generator, outdir):
    if len(indices) == 0:
        return None
    train_batch = int(cfg.TRAIN.IMAGES_PER_GPU)
    requested = int(args.cost_batch_frames) if int(args.cost_batch_frames) > 0 \
        else train_batch
    count = min(requested, len(indices))
    items = _prepare_batch(cfg, split, indices, list(range(count)), camera,
                           xyz, generator, args.seed, args.load_workers)
    batch_tensor = _bchw([it['crop'] for it in items]).to(args.device)
    cuda = torch.cuda.is_available() and str(args.device).startswith('cuda')
    if cuda:
        torch.cuda.synchronize(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    for _ in range(2):
        teachers(batch_tensor, device=args.device)
    times = []
    for _ in range(int(args.cost_repeats)):
        if cuda:
            torch.cuda.synchronize(args.device)
        start = time.perf_counter()
        teachers(batch_tensor, device=args.device)
        if cuda:
            torch.cuda.synchronize(args.device)
        times.append((time.perf_counter() - start) * 1000.0)
    peak = None
    if cuda:
        peak = float(torch.cuda.max_memory_allocated(args.device)
                     / (1024.0 ** 2))
    result = {
        'batch_frames': int(batch_tensor.shape[0]),
        'training_batch_frames': train_batch,
        'uses_training_batch': bool(count == train_batch),
        'teacher_models': teachers.num_teachers,
        'teacher_params': int(teachers.teacher_params),
        'teacher_weight_bytes': int(sum(
            p.numel() * p.element_size() for t in teachers.teachers
            for p in t.parameters())),
        'teacher_forward_ms_per_batch': _median_p95(times),
        'teacher_forward_peak_cuda_mb': peak,
        'repeats': int(args.cost_repeats),
        'note': ('teacher forward only, FP32 eval no_grad; student graph and '
                 'augmentation overhead are not included'),
    }
    with open(osp.join(outdir, 'cost_probe.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg', default='configs/active/zznet-S-k1-kd.yaml')
    parser.add_argument('--frames', type=int, default=512)
    parser.add_argument('--seed', type=int, default=20261217)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-frames', type=int, default=16)
    parser.add_argument('--load-workers', type=int, default=4)
    parser.add_argument('--grad-frames', type=int, default=32)
    parser.add_argument('--grad-seed', type=int, default=20261218,
                        help='independent seed sampling gradient positions from --frames')
    parser.add_argument('--grad-batch-frames', type=int, default=4)
    parser.add_argument('--grad-view', choices=('augmented', 'clean'),
                        default='augmented')
    parser.add_argument('--aug-seed', type=int, default=20261217)
    parser.add_argument('--skip-gradient', action='store_true')
    parser.add_argument('--skip-converged-gradient', action='store_true')
    parser.add_argument('--converged-weights',
                        default='checkpoints/zznet-S_baseline_v1_noflip_shift_261213_seed2025/model_final.pth.tar',
                        help='converged v1.1 seed-2025 weights as mechanism reference')
    parser.add_argument('--skip-cost', action='store_true')
    parser.add_argument('--cost-repeats', type=int, default=5)
    parser.add_argument('--cost-batch-frames', type=int, default=0,
                        help='0 uses TRAIN.IMAGES_PER_GPU (actual training batch)')
    parser.add_argument('--overwrite', action='store_true',
                        help='allow writing into an existing non-empty output directory')
    parser.add_argument('--out', default='results/diagnostics/k1_precheck')
    args = parser.parse_args()

    from config import cfg, update_config
    run_cfg = cfg.clone()
    update_config(run_cfg, SimpleNamespace(cfg=args.cfg, opts=[]))
    if not run_cfg.DISTILL.ENABLE:
        raise SystemExit('K1 precheck expects DISTILL.ENABLE True in --cfg')
    out_dir_path = Path(args.out)
    if out_dir_path.exists() and any(out_dir_path.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f'K1 precheck output directory already exists and is non-empty: '
            f'{out_dir_path}; choose a fresh --out or pass --overwrite')
    outdir = D.ensure_dir(args.out)
    split, csv_path = _load_train(run_cfg)
    indices = _select(len(split), args.frames, args.seed)
    grad_positions = _select_positions(len(indices), args.grad_frames,
                                       args.grad_seed)
    camera = D.load_camera(run_cfg)
    xyz = D.load_xyz(run_cfg)
    generator = _heatmap_generator(run_cfg)

    manifest = {
        'version': 'diag-k1-precheck-v1-20261217',
        'purpose': 'K1 weak-teacher / strong-student pre-training diagnostic',
        'source': {
            'csv': str(csv_path), 'sha256': _sha256(csv_path),
            'rows': int(len(split)),
            'split': 'synthetic train only (no HIL)',
        },
        'selection': {
            'seed': int(args.seed), 'requested_frames': int(args.frames),
            'frames': int(len(indices)),
            'method': 'numpy default_rng choice without replacement, sorted',
            'indices': [int(i) for i in indices],
            'filenames': [str(split.iloc[int(i), 0]) for i in indices],
        },
        'teacher_models': [str(p) for p in run_cfg.DISTILL.TEACHER_MODELS],
        'teacher_weights_sha256': [
            _sha256(D.resolve_path(p)) for p in run_cfg.DISTILL.TEACHER_MODELS
            if D.resolve_path(p).is_file()],
        'gradient_subset': {
            'seed': int(args.grad_seed),
            'requested_frames': int(args.grad_frames),
            'frames': int(len(grad_positions)),
            'method': ('numpy default_rng choice without replacement from the '
                       '512-frame stream positions, sorted'),
            'positions': [int(p) for p in grad_positions],
            'indices': [int(indices[int(p)]) for p in grad_positions],
            'filenames': [str(split.iloc[int(indices[int(p)]), 0])
                          for p in grad_positions],
            'crop_seed_policy': ('position-based crop/augmentation seeds from '
                                 'the parent 512-frame stream are preserved'),
        },
        'lambda': float(run_cfg.DISTILL.LAMBDA),
        'gradient_probe_setting': {
            'initialization_seed': int(run_cfg.SEED),
            'student_init': 'official DeiT III-S/16 + seeded head init',
            'converged_reference_weights': str(args.converged_weights),
            'precision': 'fp32',
            'training_precision': str(run_cfg.TRAIN.AMP_DTYPE),
            'gradient_batch_frames': int(args.grad_batch_frames),
            'training_batch_frames': int(run_cfg.TRAIN.IMAGES_PER_GPU),
            'note': ('FP32 evaluation with a smaller gradient batch; matches '
                     'formal seed/TRAIN_BATCH only for initialization/data '
                     'geometry, not precision/batch'),
        },
        'cost_probe_setting': {
            'batch_frames': (int(args.cost_batch_frames)
                             if int(args.cost_batch_frames) > 0
                             else int(run_cfg.TRAIN.IMAGES_PER_GPU)),
        },
        'crop_distribution': {
            'K_MIN': float(run_cfg.DATASET.ROI.K_MIN),
            'K_MAX': float(run_cfg.DATASET.ROI.K_MAX),
            'CENTER_JITTER': float(run_cfg.DATASET.ROI.CENTER_JITTER),
            'REFLECT_KEYPOINTS': bool(run_cfg.DATASET.ROI.REFLECT_KEYPOINTS),
            'KEEP_KEYPOINTS': bool(run_cfg.DATASET.ROI.KEEP_KEYPOINTS),
        },
        'config_snapshot': None,
    }
    config_path = Path(outdir) / 'config_snapshot.txt'
    config_path.write_text(str(run_cfg), encoding='utf-8')
    manifest['config_snapshot'] = {
        'path': str(config_path), 'sha256': _sha256(config_path)}
    D.write_json(osp.join(outdir, 'manifest.json'), C.json_safe(manifest))

    teachers = build_teacher_ensemble(run_cfg, device=args.device)
    frame, points, teacher_summary = run_teacher_stats(
        args, run_cfg, teachers, split, indices, camera, xyz, generator,
        outdir)
    payload = {
        'version': 'diag-k1-precheck-v1-20261217',
        'manifest': {'path': osp.join(outdir, 'manifest.json'),
                     'sha256': _sha256(osp.join(outdir, 'manifest.json'))},
        'teacher_performance': teacher_summary,
        'gradient_probe': None,
        'cost_probe': None,
    }
    if not args.skip_gradient and args.grad_frames > 0:
        gradient = {
            'initialization': run_gradient_probe(
                args, run_cfg, teachers, split, indices, grad_positions,
                camera, xyz, generator, outdir, tag='initialization'),
        }
        if not args.skip_converged_gradient:
            gradient['converged_v11_seed2025'] = run_gradient_probe(
                args, run_cfg, teachers, split, indices, grad_positions,
                camera, xyz, generator, outdir,
                tag='converged_v11_seed2025',
                student_weights=args.converged_weights)
        payload['gradient_probe'] = gradient
        with open(osp.join(outdir, 'gradient_probe.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(C.json_safe(gradient), f, indent=2, ensure_ascii=False)
    if not args.skip_cost:
        payload['cost_probe'] = run_cost_probe(
            args, run_cfg, teachers, split, indices, camera, xyz, generator,
            outdir)
    D.write_json(osp.join(outdir, 'summary.json'), C.json_safe(payload))
    print(json.dumps(C.json_safe(payload), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
