"""Offline D2-A / D2-B audit on a fixed synthetic training subset.

Diagnostic only: reads synthetic training RGB + aligned Legrand masks, never HIL
images/masks/labels, never trains, never writes a reported table.  It emits an
aggregate JSON only (no raw mask/image dumps) and checks:

* D2 disabled path is absent from the transform pipeline;
* mask alignment, eligible surface / trigger / region statistics;
* paired fairness: A/B share trigger, region count, roles and exposure params;
  perturbed areas match the selected physical surfaces;
* region morphology differences: random low-frequency regions vs physical
  surfaces (area, perimeter, compactness, solidity, components, bbox fill,
  IoU with the paired physical surface union);
* photometric and keypoint metrics: saturation rate, under-exposure rate,
  gradient-energy retention, keypoint-neighbourhood damage/touched counts;
* locality/reproducibility: pixels outside the soft support stay unchanged,
  same seed reproduces bit-identical output.

Run after the code review and before training; do not train in the same step.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
import os.path as osp
import random
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

import _init_paths
from config import cfg, update_config
from dataset.transforms import build_transforms
from dataset.transforms.local_exposure import apply_local_exposure_once
from tools.diagnostics.audit_consistency import _affine_for_box, _train_box
from utils.roi import crop_resize, points_to_crop
from utils.surface import load_surface_mask, warp_surface_mask


def _load_cfg(path, opts=()):
    run_cfg = cfg.clone()
    update_config(run_cfg, SimpleNamespace(
        cfg=path, opts=['CUDA', 'False', 'PIN_MEMORY', 'False', *opts]))
    return run_cfg


def _summarize(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {'n': 0, 'mean': None, 'median': None, 'min': None, 'max': None}
    return {
        'n': int(values.size),
        'mean': float(values.mean()),
        'median': float(np.median(values)),
        'min': float(values.min()),
        'max': float(values.max()),
    }


def _mean_or_none(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def _empty_accumulator():
    return {
        'frames': 0, 'triggered': 0, 'triggered_stats': [],
        'region_counts': {str(i): 0 for i in range(4)},
        'face_counts': {str(i): 0 for i in range(1, 7)},
        'role_counts': {'highlight': 0, 'shadow': 0},
        'eligible_faces': [],
        'area_abs_diff_px': [],
        'area_match_exact': 0,
        'support_area_abs_diff_px': [],
        'weighted_area_abs_diff_px': [],
        'params_match': 0,
        'roles_match': 0,
        'direction_ok': 0,
        'region_count_match': 0,
        'iou_with_paired_surface': [],
        'outside_foreground_px': [],
        'area_shortfall_px': [],
        'times_ms': [],
        'region_area_px': [], 'region_area_frac': [],
        'weighted_area_px': [],
        'brightness_change_mean_image': [], 'brightness_change_abs_mean_image': [],
        'brightness_change_mean_support': [],
        'brightness_change_abs_mean_support': [],
        'outside_foreground_weight_px': [],
        'outside_foreground_weight_share': [],
        'outside_foreground_support_px': [],
        'outside_foreground_support_share': [],
        'support_area_frac': [], 'foreground_area_px': [],
        'saturation_rate': [], 'underexposure_rate': [],
        'saturation_rate_support': [], 'underexposure_rate_support': [],
        'gradient_energy_retention': [],
        'keypoint_evaluated': [], 'keypoint_touched_count': [],
        'keypoint_damage_count': [],
        'keypoint_original_damage_count': [], 'keypoint_new_damage_count': [],
        'keypoint_sat_damage_count': [],
        'keypoint_under_damage_count': [],
        'keypoint_gradient_damage_count': [],
        'keypoint_original_sat_damage_count': [],
        'keypoint_original_under_damage_count': [],
        'keypoint_new_sat_damage_count': [],
        'keypoint_new_under_damage_count': [],
        'keypoint_new_gradient_damage_count': [],
        'region_perimeter_mean': [], 'region_compactness_mean': [],
        'region_solidity_mean': [], 'region_components_mean': [],
        'region_fill_ratio_mean': [], 'region_bbox_area_mean': [],
        'field_sigma_mean': [], 'outside_support_changed_px': [],
    }


NUMERIC_KEYS = (
    'region_area_px', 'region_area_frac', 'weighted_area_px',
    'support_area_frac', 'foreground_area_px',
    'brightness_change_mean_image', 'brightness_change_abs_mean_image',
    'brightness_change_mean_support', 'brightness_change_abs_mean_support',
    'outside_foreground_weight_px', 'outside_foreground_weight_share',
    'outside_foreground_support_px', 'outside_foreground_support_share',
    'saturation_rate', 'underexposure_rate',
    'saturation_rate_support', 'underexposure_rate_support',
    'gradient_energy_retention', 'keypoint_evaluated',
    'keypoint_touched_count', 'keypoint_damage_count',
    'keypoint_original_damage_count', 'keypoint_new_damage_count',
    'keypoint_sat_damage_count', 'keypoint_under_damage_count',
    'keypoint_gradient_damage_count',
    'keypoint_original_sat_damage_count',
    'keypoint_original_under_damage_count',
    'keypoint_new_sat_damage_count', 'keypoint_new_under_damage_count',
    'keypoint_new_gradient_damage_count', 'region_perimeter_mean',
    'region_compactness_mean', 'region_solidity_mean',
    'region_components_mean', 'region_fill_ratio_mean',
    'region_bbox_area_mean', 'field_sigma_mean',
    'outside_support_changed_px',
)


def _region_union(details):
    masks = details.get('region_masks') or []
    if not masks:
        return np.zeros((1, 1), dtype=bool)
    out = np.zeros_like(masks[0], dtype=bool)
    for mask in masks:
        out |= mask
    return out


def _accumulate(acc, stats, details, elapsed_ms):
    acc['frames'] += 1
    acc['eligible_faces'].append(stats.get('eligible_faces', 0))
    acc['times_ms'].append(elapsed_ms)
    if not stats.get('triggered'):
        return
    acc['triggered'] += 1
    region_count = int(stats.get('region_count', 0))
    acc['region_counts'][str(min(3, region_count))] += 1
    for face in stats.get('faces', []):
        acc['face_counts'][str(int(face))] += 1
    for role in stats.get('roles', []):
        acc['role_counts'][str(role)] += 1
    acc['direction_ok'] += int(bool(stats.get('direction_constraint_ok', True)))
    for key in NUMERIC_KEYS:
        if key in acc:
            acc[key].append(float(stats.get(key, 0.0)))
    acc['area_shortfall_px'].append(float(stats.get('area_shortfall_px', 0)))


def _summary(acc):
    means = {key: _mean_or_none(acc[key]) for key in NUMERIC_KEYS if key in acc}
    return {
        'frames': acc['frames'],
        'triggered': acc['triggered'],
        'trigger_rate': (float(acc['triggered'] / acc['frames'])
                         if acc['frames'] else 0.0),
        'triggered_means': means,
        'numeric_stats': {key: _summarize(acc[key])
                          for key in NUMERIC_KEYS if key in acc},
        'region_counts': acc['region_counts'],
        'face_counts': acc['face_counts'],
        'role_counts': acc['role_counts'],
        'eligible_faces': _summarize(acc['eligible_faces']),
        'direction_ok_rate': (float(acc['direction_ok'] / acc['triggered'])
                              if acc['triggered'] else None),
        'area_abs_diff_px': _summarize(acc['area_abs_diff_px']),
        'area_match_exact_rate': (float(acc['area_match_exact'] / acc['triggered'])
                                  if acc['triggered'] else None),
        'support_area_abs_diff_px': _summarize(acc['support_area_abs_diff_px']),
        'weighted_area_abs_diff_px': _summarize(acc['weighted_area_abs_diff_px']),
        'exposure_params_match_rate': (float(acc['params_match'] / acc['triggered'])
                                       if acc['triggered'] else None),
        'roles_match_rate': (float(acc['roles_match'] / acc['triggered'])
                             if acc['triggered'] else None),
        'region_count_match_rate': (float(acc['region_count_match'] / acc['triggered'])
                                    if acc['triggered'] else None),
        'iou_with_paired_surface': _summarize(acc['iou_with_paired_surface']),
        'outside_foreground_px': _summarize(acc['outside_foreground_px']),
        'area_shortfall_px': _summarize(acc['area_shortfall_px']),
        'time_ms_per_frame': _summarize(acc['times_ms']),
    }


def _shape_morphology(acc_a, acc_b):
    fields = ('region_area_frac', 'weighted_area_px', 'support_area_frac',
              'brightness_change_mean_image', 'brightness_change_abs_mean_image',
              'brightness_change_mean_support',
              'brightness_change_abs_mean_support',
              'outside_foreground_weight_px',
              'outside_foreground_weight_share',
              'outside_foreground_support_share',
              'saturation_rate', 'underexposure_rate',
              'gradient_energy_retention',
              'keypoint_original_damage_count', 'keypoint_new_damage_count',
              'region_perimeter_mean',
              'region_compactness_mean', 'region_solidity_mean',
              'region_components_mean', 'region_fill_ratio_mean',
              'region_bbox_area_mean', 'field_sigma_mean')
    out = {}
    for field in fields:
        a = _mean_or_none(acc_a[field]) if field in acc_a else None
        b = _mean_or_none(acc_b[field]) if field in acc_b else None
        out[field] = {
            'D2_A_random': a, 'D2_B_surface': b,
            'A_minus_B': (a - b) if a is not None and b is not None else None,
        }
    return out


def _check_transform_absent(cfg_b):
    c = cfg_b.clone()
    c.defrost()
    c.LOCAL_EXPOSURE.ENABLE = False
    c.freeze()
    compose = build_transforms(c, is_train=True, defer_online=False)
    return getattr(compose, '_local_exposure_transform', None) is None


def run_audit(args):
    cfg_a = _load_cfg(args.cfg_a)
    cfg_b = _load_cfg(args.cfg_b)
    if not cfg_a.LOCAL_EXPOSURE.ENABLE or not cfg_b.LOCAL_EXPOSURE.ENABLE:
        raise ValueError('Both D2 configs must have LOCAL_EXPOSURE.ENABLE True')
    if str(cfg_a.LOCAL_EXPOSURE.REGION) != 'random':
        raise ValueError('cfg-a must be the D2-A random-region config')
    if str(cfg_b.LOCAL_EXPOSURE.REGION) != 'surface':
        raise ValueError('cfg-b must be the D2-B surface config')

    root = Path(cfg_b.DATASET.ROOT) / cfg_b.DATASET.DATANAME
    split_path = root / cfg_b.TRAIN.TRAIN_CSV
    csv = pd.read_csv(split_path, header=None)
    rng_select = np.random.default_rng(int(args.seed))
    n = min(int(args.frames), len(csv))
    indices = np.sort(rng_select.choice(len(csv), size=n, replace=False))
    width, height = [int(v) for v in cfg_b.DATASET.IMAGE_SIZE]
    input_size = [int(v) for v in cfg_b.DATASET.INPUT_SIZE]
    mask_dir = str(cfg_b.DATASET.SURFACE_MASK_DIR)
    if not osp.isabs(mask_dir):
        mask_dir = osp.join(cfg_b.DATASET.ROOT, mask_dir)

    acc_a = _empty_accumulator()
    acc_b = _empty_accumulator()
    checks = {
        'd2_disabled_transform_absent': bool(_check_transform_absent(cfg_b)),
        'outside_support_changed_max': 0,
        'reproducible_frames': 0,
        'reproducibility_checked_frames': 0,
        'ab_trigger_mismatch': 0,
        'ab_region_count_mismatch': 0,
        'ab_exposure_param_mismatch': 0,
        'ab_role_mismatch': 0,
        'ab_area_mismatch': 0,
    }
    reproducible_limit = min(int(args.repro_frames), n)

    for order, index in enumerate(indices):
        row = csv.iloc[int(index)]
        filename = str(row[0])
        image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                           cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(filename)
        mask = load_surface_mask(mask_dir, filename)
        rng_crop = random.Random(int(args.seed) * 1000003 + int(index))
        box = _train_box(row, cfg_b, rng_crop)
        crop, affine = crop_resize(image, box, input_size,
                                   border_mode=str(cfg_b.DATASET.ROI.CROP_BORDER))
        surface = warp_surface_mask(mask, affine, input_size, cfg_b.DATASET.IMAGE_SIZE)
        kp = np.asarray(row[14:14 + 2 * int(cfg_b.DATASET.NUM_KEYPOINTS)],
                        dtype=np.float64).reshape(-1, 2)
        kp_px = kp * np.array([width, height], dtype=np.float64)
        kp_crop = points_to_crop(kp_px, affine, input_size) * np.asarray(
            input_size, dtype=np.float64)
        seed = int((args.seed * 1000003 + int(index)) % (2 ** 31 - 1))

        t0 = time.perf_counter()
        out_b, stats_b, details_b = apply_local_exposure_once(
            crop, surface, kp_crop, cfg_b.LOCAL_EXPOSURE, seed,
            return_details=True)
        elapsed_b = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        out_a, stats_a, details_a = apply_local_exposure_once(
            crop, surface, kp_crop, cfg_a.LOCAL_EXPOSURE, seed,
            return_details=True)
        elapsed_a = (time.perf_counter() - t0) * 1000.0

        _accumulate(acc_a, stats_a, details_a, elapsed_a)
        _accumulate(acc_b, stats_b, details_b, elapsed_b)
        checks['outside_support_changed_max'] = max(
            checks['outside_support_changed_max'],
            int(stats_a.get('outside_support_changed_px', 0)),
            int(stats_b.get('outside_support_changed_px', 0)))

        if order < reproducible_limit:
            checks['reproducibility_checked_frames'] += 1
            out_a2, stats_a2, _ = apply_local_exposure_once(
                crop, surface, kp_crop, cfg_a.LOCAL_EXPOSURE, seed)
            out_b2, stats_b2, _ = apply_local_exposure_once(
                crop, surface, kp_crop, cfg_b.LOCAL_EXPOSURE, seed)
            if (np.array_equal(out_a, out_a2)
                    and np.array_equal(out_b, out_b2)
                    and stats_a.get('params') == stats_a2.get('params')
                    and stats_b.get('params') == stats_b2.get('params')):
                checks['reproducible_frames'] += 1

        if bool(stats_a.get('triggered')) != bool(stats_b.get('triggered')):
            checks['ab_trigger_mismatch'] += 1
            continue
        if not stats_b.get('triggered'):
            continue
        if int(stats_a.get('region_count', 0)) != int(stats_b.get('region_count', 0)):
            checks['ab_region_count_mismatch'] += 1
        if stats_a.get('params') != stats_b.get('params'):
            checks['ab_exposure_param_mismatch'] += 1
        if stats_a.get('roles') != stats_b.get('roles'):
            checks['ab_role_mismatch'] += 1

        area_diff = abs(int(stats_a['region_area_px']) - int(stats_b['region_area_px']))
        acc_a['area_abs_diff_px'].append(float(area_diff))
        acc_b['area_abs_diff_px'].append(float(area_diff))
        if area_diff == 0:
            acc_a['area_match_exact'] += 1
            acc_b['area_match_exact'] += 1
        else:
            checks['ab_area_mismatch'] += 1
        support_diff = abs(int(stats_a['support_area_px']) - int(stats_b['support_area_px']))
        acc_a['support_area_abs_diff_px'].append(float(support_diff))
        acc_b['support_area_abs_diff_px'].append(float(support_diff))
        weighted_diff = abs(float(stats_a.get('weighted_area_px', 0.0))
                            - float(stats_b.get('weighted_area_px', 0.0)))
        acc_a['weighted_area_abs_diff_px'].append(float(weighted_diff))
        acc_b['weighted_area_abs_diff_px'].append(float(weighted_diff))
        if (stats_a.get('params') == stats_b.get('params')):
            acc_a['params_match'] += 1
            acc_b['params_match'] += 1
        if (stats_a.get('roles') == stats_b.get('roles')):
            acc_a['roles_match'] += 1
            acc_b['roles_match'] += 1
        if (int(stats_a.get('region_count', 0)) == int(stats_b.get('region_count', 0))):
            acc_a['region_count_match'] += 1
            acc_b['region_count_match'] += 1

        union_a = _region_union(details_a)
        union_b = _region_union(details_b)
        denom = int(np.logical_or(union_a, union_b).sum())
        iou = (float(np.logical_and(union_a, union_b).sum() / denom)
               if denom else 1.0)
        acc_a['iou_with_paired_surface'].append(iou)
        acc_b['iou_with_paired_surface'].append(1.0)
        foreground = surface > 0
        acc_a['outside_foreground_px'].append(
            float(np.logical_and(union_a, ~foreground).sum()))
        acc_b['outside_foreground_px'].append(
            float(np.logical_and(union_b, ~foreground).sum()))

    payload = {
        'version': 'd2-audit-v1-20261217',
        'config_a': str(args.cfg_a),
        'config_b': str(args.cfg_b),
        'split': cfg_b.TRAIN.TRAIN_CSV,
        'frames': int(n),
        'seed': int(args.seed),
        'checks': checks,
        'reproducibility_rate': (
            float(checks['reproducible_frames']
                  / max(1, checks['reproducibility_checked_frames']))),
        'D2_A_random': _summary(acc_a),
        'D2_B_surface': _summary(acc_b),
        'region_morphology_difference': _shape_morphology(acc_a, acc_b),
        'notes': {
            'A_B_pairing': ('Both arms derive region/exposure/shape RNG from the '
                            'same per-image seed; exposure parameters and roles '
                            'must match on triggered frames.'),
            'area_match': 'D2-A creates disjoint regions with exactly the selected '
                          'physical surfaces\' pixel areas inside the visible body.',
            'morphology': ('D2-A uses a low-frequency random field inside surface>0; '
                           'no rotate/shift/wrap control is used.'),
            'outside_support_changed': 'Pixels with zero soft-mask weight must stay '
                                       'bit-identical to the augmented input.',
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(json.dumps({
        'checks': checks,
        'A_summary': {k: payload['D2_A_random'][k] for k in
                      ('frames', 'triggered', 'trigger_rate',
                       'area_match_exact_rate', 'exposure_params_match_rate',
                       'roles_match_rate', 'time_ms_per_frame')},
        'B_summary': {k: payload['D2_B_surface'][k] for k in
                      ('frames', 'triggered', 'trigger_rate',
                       'area_match_exact_rate', 'exposure_params_match_rate',
                       'roles_match_rate', 'time_ms_per_frame')},
        'morphology': payload['region_morphology_difference'],
    }, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg-a', default='configs/active/zznet-S-d2a-random-exposure.yaml')
    parser.add_argument('--cfg-b', default='configs/active/zznet-S-d2b-surface-exposure.yaml')
    parser.add_argument('--frames', type=int, default=512)
    parser.add_argument('--seed', type=int, default=20261217)
    parser.add_argument('--repro-frames', type=int, default=16)
    parser.add_argument('--out', default='results/diagnostics/d2_audit/audit.json')
    args = parser.parse_args()
    run_audit(args)


if __name__ == '__main__':
    main()
