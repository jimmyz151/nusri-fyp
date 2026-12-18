"""Pre-training purity coverage audit for the surface consistency arms.

Reads only the synthetic *training* split (fixed random subset) and writes
aggregate statistics; no HIL domain, no model, no training and no raw-mask
output.  Mirrors the ROISPEEDPLUSDataset training crop distribution.

    $PY src/tools/diagnostics/audit_consistency.py \
        --cfg configs/active/zznet-S-consist-surface.yaml --frames 512
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
import os.path as osp
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.io import loadmat

import _init_paths
from config import cfg, update_config
from utils.postprocess import quat2dcm
from utils.roi import square_expand_box, shift_box
from utils.surface import (
    load_surface_mask, surface_tokens_from_warped, warp_surface_mask,
)

PURITY_GRID = (0.50, 0.625, 0.75, 0.875)
SMALL_FACE_SHARE = 0.05


def _affine_for_box(box, out_size):
    x1, y1, x2, y2 = [float(v) for v in box]
    sx = float(out_size[0]) / max(x2 - x1, 1e-6)
    sy = float(out_size[1]) / max(y2 - y1, 1e-6)
    return (sx, sy, x1, y1)


def _depth_gap(row, xyz):
    q = np.asarray(row[5:9], dtype=np.float64)
    t = np.asarray(row[9:12], dtype=np.float64)
    R = quat2dcm(q)
    depth = (R @ xyz.T + t[:, None])[2]
    return abs(float(depth[:4].mean() - depth[4:8].mean()))


def _train_box(row, cfg, rng):
    width, height = [int(v) for v in cfg.DATASET.IMAGE_SIZE]
    kp = np.asarray(row[14:14 + 2 * int(cfg.DATASET.NUM_KEYPOINTS)],
                    dtype=np.float64).reshape(-1, 2)
    kp_px = kp * np.array([width, height], dtype=np.float64)
    raw_box = np.array([kp_px[:, 0].min(), kp_px[:, 1].min(),
                        kp_px[:, 0].max(), kp_px[:, 1].max()],
                       dtype=np.float64)
    roi = cfg.DATASET.ROI
    k = rng.uniform(float(roi.K_MIN), float(roi.K_MAX))
    box = square_expand_box(raw_box, k, float(roi.MIN_SIDE))
    jitter = float(roi.CENTER_JITTER) * (box[2] - box[0])
    if jitter > 0:
        if roi.KEEP_KEYPOINTS:
            size = np.asarray(cfg.DATASET.INPUT_SIZE, dtype=np.float64)
            span = raw_box[2:] - raw_box[:2]
            side = max(box[2] - box[0], np.max(span * size / (size - 1)))
            margin = (side * (size - 1) / size - span) / 2
            bounds = np.clip(margin, 0, jitter)
            offset = [rng.uniform(-d, d) for d in bounds]
            origin = raw_box[:2] - margin + offset
            box = np.r_[origin, origin + side]
        else:
            box = shift_box(box, rng.uniform(-jitter, jitter),
                            rng.uniform(-jitter, jitter))
    return box


def _empty_accumulator():
    return {
        'frames': 0,
        'valid_tokens': [],
        'valid_surfaces': [],
        'original_surfaces': [],
        'coverage_r': [],
        'empty': 0,
        'face_tokens': {str(c): [] for c in range(1, 7)},
        'face_with_token': {str(c): 0 for c in range(1, 7)},
        'face_occurrences': {str(c): 0 for c in range(1, 7)},
        'small_face_occurrences': 0,
        'small_face_retained': 0,
        'near_frames': 0,
        'near_empty': 0,
        'near_valid_tokens': [],
        'near_valid_surfaces': [],
        'near_coverage_r': [],
    }


def _summarize(acc, threshold):
    mean = lambda v: float(np.mean(v)) if v else None
    median = lambda v: float(np.median(v)) if v else None
    p10 = lambda v: float(np.percentile(v, 10)) if v else None
    frames = acc['frames']
    orig_total = sum(acc['original_surfaces'])
    kept_total = sum(len(v) for v in acc['face_tokens'].values())
    del kept_total
    retained_face_occurrences = sum(acc['face_with_token'].values())
    return {
        'threshold': float(threshold),
        'definition': {
            'valid_token': '16x16 patch single surface share >= threshold',
            'small_face': f'full-mask face area < {SMALL_FACE_SHARE:.0%} of surface pixels in the frame',
            'coverage_R': 'frames with >=1 valid token per original visible face',
            'near_side': 'depth_gap < 0.02 m (diagnostic definition)',
        },
        'frames': int(frames),
        'empty_frames': int(acc['empty']),
        'empty_rate': float(acc['empty'] / frames) if frames else None,
        'mean_valid_tokens': mean(acc['valid_tokens']),
        'median_valid_tokens': median(acc['valid_tokens']),
        'p10_valid_tokens': p10(acc['valid_tokens']),
        'mean_valid_surfaces': mean(acc['valid_surfaces']),
        'mean_original_surfaces': mean(acc['original_surfaces']),
        'coverage_R_mean': mean(acc['coverage_r']),
        'coverage_R_pooled': (float(retained_face_occurrences / orig_total)
                              if orig_total else None),
        'face_occurrences': dict(acc['face_occurrences']),
        'face_with_token': dict(acc['face_with_token']),
        'mean_valid_tokens_by_face': {
            k: mean(v) for k, v in acc['face_tokens'].items()},
        'small_face_occurrences': int(acc['small_face_occurrences']),
        'small_face_retained': int(acc['small_face_retained']),
        'small_face_retention': (
            float(acc['small_face_retained'] / acc['small_face_occurrences'])
            if acc['small_face_occurrences'] else None),
        'near_side': {
            'frames': int(acc['near_frames']),
            'empty_rate': (
                float(acc['near_empty'] / acc['near_frames'])
                if acc['near_frames'] else None),
            'mean_valid_tokens': mean(acc['near_valid_tokens']),
            'mean_valid_surfaces': mean(acc['near_valid_surfaces']),
            'coverage_R_mean': mean(acc['near_coverage_r']),
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg', default='configs/active/zznet-S-consist-surface.yaml')
    parser.add_argument('--frames', type=int, default=512)
    parser.add_argument('--seed', type=int, default=20261215)
    parser.add_argument('--out', default='results/diagnostics/consistency_purity_261215.json')
    return parser.parse_args()


def main():
    args = parse_args()
    run_cfg = cfg.clone()
    update_config(run_cfg, SimpleNamespace(cfg=args.cfg, opts=[]))
    if not run_cfg.DATASET.SURFACE_MASK_DIR:
        raise ValueError('CONSISTENCY audit needs DATASET.SURFACE_MASK_DIR')
    mask_dir = str(run_cfg.DATASET.SURFACE_MASK_DIR)
    if not osp.isabs(mask_dir):
        mask_dir = osp.join(run_cfg.DATASET.ROOT, mask_dir)
    split_path = osp.join(run_cfg.DATASET.ROOT, run_cfg.DATASET.DATANAME,
                          run_cfg.TRAIN.TRAIN_CSV)
    csv = pd.read_csv(split_path, header=None)
    rng_select = np.random.default_rng(int(args.seed))
    n = min(int(args.frames), len(csv))
    indices = np.sort(rng_select.choice(len(csv), size=n, replace=False))
    xyz = loadmat(run_cfg.DATASET.KEYPOINTS)['tango3Dpoints'].astype(np.float64).T
    image_size = [int(v) for v in run_cfg.DATASET.IMAGE_SIZE]
    input_size = [int(v) for v in run_cfg.DATASET.INPUT_SIZE]

    accumulators = {p: _empty_accumulator() for p in PURITY_GRID}
    mask_area = None
    for index in indices:
        row = csv.iloc[int(index)]
        filename = str(row[0])
        mask = load_surface_mask(mask_dir, filename)
        if mask_area is None:
            mask_area = float(mask.size)
        rng = random.Random(int(args.seed) * 1000003 + int(index))
        box = _train_box(row, run_cfg, rng)
        affine = _affine_for_box(box, input_size)
        warped = warp_surface_mask(mask, affine, input_size, image_size)
        full_surfaces = [int(c) for c in np.unique(mask) if 1 <= int(c) <= 6]
        total_surface_px = sum(int((mask == c).sum()) for c in range(1, 7))
        small = {c for c in full_surfaces
                 if total_surface_px > 0 and
                 float((mask == c).sum()) / float(total_surface_px) < SMALL_FACE_SHARE}
        gap = _depth_gap(row, xyz)
        near = gap < 0.02
        for threshold in PURITY_GRID:
            tokens = surface_tokens_from_warped(warped, threshold)
            acc = accumulators[threshold]
            acc['frames'] += 1
            flat = tokens.reshape(-1)
            valid_total = int((flat > 0).sum())
            present = [c for c in full_surfaces
                       if int((flat == c).sum()) > 0]
            acc['valid_tokens'].append(valid_total)
            acc['valid_surfaces'].append(len(present))
            acc['original_surfaces'].append(len(full_surfaces))
            if full_surfaces:
                acc['coverage_r'].append(len(present) / len(full_surfaces))
            if valid_total == 0:
                acc['empty'] += 1
            for c in range(1, 7):
                key = str(c)
                count = int((flat == c).sum())
                acc['face_tokens'][key].append(count)
                if c in full_surfaces:
                    acc['face_occurrences'][key] += 1
                    if count > 0:
                        acc['face_with_token'][key] += 1
                if c in small:
                    acc['small_face_occurrences'] += 1
                    if count > 0:
                        acc['small_face_retained'] += 1
            if near:
                acc['near_frames'] += 1
                acc['near_valid_tokens'].append(valid_total)
                acc['near_valid_surfaces'].append(len(present))
                if full_surfaces:
                    acc['near_coverage_r'].append(len(present) / len(full_surfaces))
                if valid_total == 0:
                    acc['near_empty'] += 1

    payload = {
        'version': 'consistency-purity-audit-v1-20261215',
        'config': args.cfg,
        'split': run_cfg.TRAIN.TRAIN_CSV,
        'frames': int(n),
        'seed': int(args.seed),
        'mask_dir': mask_dir,
        'mask_area': mask_area,
        'results': [_summarize(accumulators[p], p) for p in PURITY_GRID],
    }
    out = args.out
    if out:
        os.makedirs(osp.dirname(osp.abspath(out)), exist_ok=True)
        with open(out, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
