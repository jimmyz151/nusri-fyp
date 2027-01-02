#!/usr/bin/env python
"""No-data verification for MiDGeom-SurfaceReflectance.

Uses artificial images, artificial surface masks and fixed seeds. Never reads
/opt/data/private/SPEED+ images, masks, styles or labels and never starts
training or official tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import copy
import json
import os
from types import SimpleNamespace

import numpy as np

import _init_paths
from config import cfg, update_config
from dataset.transforms.local_exposure import (
    apply_local_exposure_once, _surface_reflectance_residual)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
PARENT_CFG = 'configs/active/zznet-S-midgeom-layer-decay95-randconv75.yaml'
METHOD_CFG = 'configs/active/zznet-S-midgeom-surface-reflectance.yaml'
OUT_DIR = os.path.join(ROOT, 'results', 'diagnostics',
                       'midgeom_surface_reflectance_verify_270102')
EPS = 1e-12


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_cfg(path, opts=()):
    local = cfg.clone()
    update_config(local, SimpleNamespace(
        cfg=_abs(path), opts=['CUDA', 'False', 'PIN_MEMORY', 'False', *opts]))
    return local


def _surface(height=64, width=64):
    surface = np.zeros((height, width), dtype=np.int32)
    surface[8:40, 8:40] = 1
    surface[24:56, 24:56] = 2
    return surface


def _images(height=64, width=64):
    rng = np.random.default_rng(0)
    yy = np.linspace(0, 255, height, dtype=np.float32)[:, None]
    xx = np.linspace(0, 255, width, dtype=np.float32)[None, :]
    gradient = np.stack([
        np.broadcast_to(yy, (height, width)),
        np.broadcast_to(xx, (height, width)),
        np.broadcast_to(0.5 * (yy + xx), (height, width)),
    ], axis=2)
    return {
        'black': np.zeros((height, width, 3), dtype=np.uint8),
        'white': np.full((height, width, 3), 255, dtype=np.uint8),
        'gray': np.full((height, width, 3), 128, dtype=np.uint8),
        'gradient': np.clip(np.round(gradient), 0, 255).astype(np.uint8),
        'random': rng.integers(0, 256, (height, width, 3), dtype=np.uint8),
    }


def _clone_le(le, **kwargs):
    cloned = copy.deepcopy(le)
    cloned.defrost()
    for key, value in kwargs.items():
        setattr(cloned, key, value)
    cloned.freeze()
    return cloned


def _finite(array):
    array = np.asarray(array)
    return bool(np.isfinite(array).all())


def _parent_d2(image, surface_map, keypoints_px, cfg, sample_seed,
               force_trigger=None, force_single_role=None):
    """Replay the parent D2 path with reflectance forced off."""
    parent_cfg = _clone_le(cfg, SURFACE_REFLECTANCE=False)
    return apply_local_exposure_once(
        image, surface_map, keypoints_px, parent_cfg, sample_seed,
        force_trigger=force_trigger, force_single_role=force_single_role,
        return_details=True)


def _record(results, name, ok, detail=None):
    results.append({'name': name, 'ok': bool(ok), 'detail': detail})
    status = 'PASS' if ok else 'FAIL'
    print('[{}] {}'.format(status, name))
    if (not ok) and detail is not None:
        print('    ', detail)


def _float_parent_and_method(image, le_parent, le_method, seed, role):
    out_p, stats_p, det_p = apply_local_exposure_once(
        image, _surface(), None, le_parent, seed,
        force_trigger=True, force_single_role=role, return_details=True)
    out_m, stats_m, det_m = apply_local_exposure_once(
        image, _surface(), None, le_method, seed,
        force_trigger=True, force_single_role=role, return_details=True)
    return out_p, stats_p, det_p, out_m, stats_m, det_m


def run_checks():
    parent = load_cfg(PARENT_CFG)
    method = load_cfg(METHOD_CFG)
    le_parent = parent.LOCAL_EXPOSURE
    le_method = method.LOCAL_EXPOSURE
    results = []

    _record(results, 'default_off',
            bool(getattr(le_parent, 'SURFACE_REFLECTANCE', False)) is False)
    _record(results, 'method_on',
            bool(le_method.SURFACE_REFLECTANCE) is True
            and str(le_method.ALLOCATION) == 'off'
            and str(le_method.SURFACE_PAIR_MODE) == 'off'
            and str(method.MODE) == 'research')
    _record(results, 'parent_recipe_kept',
            float(le_method.PROB) == 0.3
            and int(le_method.MIN_REGIONS) == 1
            and int(le_method.MAX_REGIONS) == 2
            and float(le_method.MIN_AREA) == 0.02
            and float(method.AUGMENT.RANDOM_CONV_PROB) == 0.75
            and float(method.TRAIN.LAYER_DECAY) == 0.95)

    images = _images()
    surface = _surface()
    empty = np.zeros((64, 64), dtype=np.int32)
    seeds = (1, 7, 2025, 78102)

    # Parent identity when the switch is off: method YAML with the flag
    # forced False must match the parent YAML on the same artificial inputs.
    le_method_off = _clone_le(le_method, SURFACE_REFLECTANCE=False)
    identity_ok = True
    identity_detail = None
    for name, image in images.items():
        for seed in seeds:
            out_a, stats_a, det_a = apply_local_exposure_once(
                image, surface, None, le_parent, seed, return_details=True)
            out_b, stats_b, det_b = apply_local_exposure_once(
                image, surface, None, le_method_off, seed, return_details=True)
            same = (np.array_equal(out_a, out_b)
                    and stats_a['faces'] == stats_b['faces']
                    and stats_a['roles'] == stats_b['roles']
                    and stats_a['params'] == stats_b['params']
                    and det_a.get('light_dir') == det_b.get('light_dir'))
            if not same:
                identity_ok = False
                identity_detail = {'image': name, 'seed': seed}
                break
        if not identity_ok:
            break
    _record(results, 'switch_off_parent_identity', identity_ok, identity_detail)

    # Untriggered and no eligible surface stay unchanged.
    img = images['random']
    out_off, stats_off, _ = apply_local_exposure_once(
        img, surface, None, le_method, 11, force_trigger=False)
    _record(results, 'untriggered_identity',
            np.array_equal(out_off, img) and (not stats_off['triggered'])
            and int(stats_off.get('reflectance_nonzero', 0)) == 0)
    out_empty, stats_empty, _ = apply_local_exposure_once(
        img, empty, None, le_method, 11, force_trigger=True)
    _record(results, 'no_surface_identity',
            np.array_equal(out_empty, img)
            and stats_empty.get('trigger_reason') == 'no_eligible_surface')

    # Shadow-only matches parent even with the switch on.
    shadow_ok = True
    shadow_detail = None
    for name, image in images.items():
        for seed in seeds:
            out_p, stats_p, det_p, out_m, stats_m, det_m = _float_parent_and_method(
                image, le_parent, le_method, seed, 'shadow')
            same = (np.array_equal(out_p, out_m)
                    and stats_p['params'] == stats_m['params']
                    and stats_p['faces'] == stats_m['faces']
                    and det_p.get('light_dir') == det_m.get('light_dir')
                    and int(stats_m.get('reflectance_nonzero', 0)) == 0)
            if not same:
                shadow_ok = False
                shadow_detail = {'image': name, 'seed': seed}
                break
        if not shadow_ok:
            break
    _record(results, 'shadow_only_parent_identity', shadow_ok, shadow_detail)

    # Highlight path: RNG identity, residual constraints, reverse light.
    highlight_ok = True
    highlight_detail = None
    nonzero_seen = False
    bound_ok = True
    conserve_ok = True
    reverse_ok = True
    support_ok = True
    sat_ok = True
    finite_ok = True
    quant_float = []
    quant_u8 = []
    for name, image in images.items():
        for seed in seeds:
            out_p, stats_p, det_p, out_m, stats_m, det_m = _float_parent_and_method(
                image, le_parent, le_method, seed, 'highlight')
            if not (stats_p['params'] == stats_m['params']
                    and stats_p['faces'] == stats_m['faces']
                    and stats_p['roles'] == stats_m['roles']
                    and det_p.get('light_dir') == det_m.get('light_dir')):
                highlight_ok = False
                highlight_detail = {'rng': name, 'seed': seed}
                break
            residual = np.asarray(det_m['reflectance_residual'], dtype=np.float32)
            available = np.asarray(det_m['reflectance_available'], dtype=np.float32)
            weight = np.asarray(det_m['highlight_weight'], dtype=np.float32)
            if not (_finite(residual) and _finite(available) and _finite(out_m)):
                finite_ok = False
            if float(np.max(np.abs(residual))) > 0.0:
                nonzero_seen = True
            support = weight > 1e-6
            if support.any():
                for channel in range(3):
                    mean_abs = abs(float(residual[..., channel][support].mean()))
                    if mean_abs >= 1e-6:
                        conserve_ok = False
            outside = weight <= 1e-6
            if outside.any() and float(np.max(np.abs(residual[outside]))) > 0.0:
                support_ok = False
            img_f = image.astype(np.float32) / 255.0
            param = stats_m['params'][0]
            transformed = np.clip(
                param['gain'] * np.power(np.maximum(img_f, 0.0), param['gamma'])
                + param['bias'], 0.0, 1.0)
            transformed = np.maximum(transformed, img_f)
            lower = -weight[..., None] * (transformed - img_f)
            upper = weight[..., None] * (1.0 - transformed)
            if (np.any(residual < lower - 1e-5)
                    or np.any(residual > upper + 1e-5)):
                bound_ok = False
            sat = (transformed >= 1.0 - 1e-7)
            if sat.any() and float(np.max(np.abs(residual[sat]))) > 1e-6:
                sat_ok = False
            residual_rev = _surface_reflectance_residual(
                img_f, transformed, weight,
                (-det_m['light_dir'][0], -det_m['light_dir'][1]),
                param['sigma'], seed)
            if float(np.max(np.abs(residual_rev + residual))) > 1e-5:
                reverse_ok = False
            parent_f = out_p.astype(np.float32) / 255.0
            method_f = out_m.astype(np.float32) / 255.0
            # Reconstruct float parent/method from residual for quant stats.
            quant_u8.append(float(np.mean(method_f) - np.mean(parent_f)))
            # Float brightness delta uses residual itself.
            quant_float.append(float(np.mean(residual)))
        if not highlight_ok:
            break
    _record(results, 'highlight_rng_identity', highlight_ok, highlight_detail)
    _record(results, 'finite_outputs', finite_ok)
    _record(results, 'nonzero_residual_on_nondegenerate', nonzero_seen)
    _record(results, 'residual_bounds', bound_ok)
    _record(results, 'support_zero_outside', support_ok)
    _record(results, 'conservation_support_mean', conserve_ok)
    _record(results, 'saturated_highlight_zero', sat_ok)
    _record(results, 'light_reverse', reverse_ok)
    _record(results, 'quant_stats_recorded', True, {
        'float_residual_mean': float(np.mean(quant_float) if quant_float else 0.0),
        'uint8_mean_delta': float(np.mean(quant_u8) if quant_u8 else 0.0),
        'uint8_mean_delta_abs': float(np.mean(np.abs(quant_u8)) if quant_u8 else 0.0),
    })

    # Repeatability.
    image = images['random']
    out1, stats1, det1 = apply_local_exposure_once(
        image, surface, None, le_method, 2025,
        force_trigger=True, force_single_role='highlight', return_details=True)
    out2, stats2, det2 = apply_local_exposure_once(
        image, surface, None, le_method, 2025,
        force_trigger=True, force_single_role='highlight', return_details=True)
    _record(results, 'repeat_seed',
            np.array_equal(out1, out2)
            and stats1['params'] == stats2['params']
            and np.array_equal(det1['reflectance_residual'],
                               det2['reflectance_residual']))

    # Overlap: highlight + shadow. Residual only on highlight; no second
    # exposure of the already-updated canvas as transform input.
    overlap_ok = True
    overlap_detail = None
    image = images['gradient']
    for seed in seeds:
        out_p, stats_p, det_p = apply_local_exposure_once(
            image, surface, None, le_parent, seed,
            force_trigger=True, return_details=True)
        out_m, stats_m, det_m = apply_local_exposure_once(
            image, surface, None, le_method, seed,
            force_trigger=True, return_details=True)
        if stats_p['params'] != stats_m['params'] or stats_p['roles'] != stats_m['roles']:
            overlap_ok = False
            overlap_detail = {'rng': seed}
            break
        residual = np.asarray(det_m['reflectance_residual'], dtype=np.float32)
        weight = np.asarray(det_m['highlight_weight'], dtype=np.float32)
        if 'highlight' not in stats_m['roles']:
            if not np.array_equal(out_p, out_m):
                overlap_ok = False
                overlap_detail = {'no_highlight_changed': seed}
                break
            continue
        if float(np.max(np.abs(residual[weight <= 1e-6]))) > 0.0:
            overlap_ok = False
            overlap_detail = {'outside': seed}
            break
        weights_sum = np.asarray(det_m['weights'], dtype=np.float32)
        if float(weights_sum.max()) > 1.0 + 1e-5:
            overlap_ok = False
            overlap_detail = {'weight_sum': float(weights_sum.max())}
            break
        img_f = image.astype(np.float32) / 255.0
        out_f = img_f.copy()
        for w, param in zip(det_m['soft_masks'], stats_m['params']):
            transformed = np.clip(
                param['gain'] * np.power(np.maximum(img_f, 0.0), param['gamma'])
                + param['bias'], 0.0, 1.0)
            if param['role'] == 'shadow':
                transformed = np.minimum(transformed, img_f)
            else:
                transformed = np.maximum(transformed, img_f)
            out_f = out_f + w[..., None] * (transformed - img_f)
            if param['role'] == 'highlight' and bool(le_method.SURFACE_REFLECTANCE):
                out_f = out_f + _surface_reflectance_residual(
                    img_f, transformed, w, det_m['light_dir'],
                    param['sigma'], seed)
        recon = np.clip(np.round(np.clip(out_f, 0.0, 1.0) * 255.0),
                        0, 255).astype(np.uint8)
        if not np.array_equal(recon, out_m):
            overlap_ok = False
            overlap_detail = {'recon_mismatch': seed}
            break
        if not _finite(out_m):
            overlap_ok = False
            overlap_detail = {'nonfinite': seed}
            break
    _record(results, 'overlap_no_double_exposure', overlap_ok, overlap_detail)

    # White image highlight: T saturates or residual stays bounded / finite.
    out_w, stats_w, det_w = apply_local_exposure_once(
        images['white'], surface, None, le_method, 2025,
        force_trigger=True, force_single_role='highlight', return_details=True)
    residual_w = np.asarray(det_w['reflectance_residual'], dtype=np.float32)
    _record(results, 'white_highlight_finite',
            _finite(out_w) and _finite(residual_w)
            and float(np.max(np.abs(residual_w))) <= 1e-5)

    failed = [item['name'] for item in results if not item['ok']]
    summary = {
        'n_checks': len(results),
        'n_failed': len(failed),
        'failed': failed,
        'results': results,
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=OUT_DIR)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = run_checks()
    out_path = os.path.join(args.out, 'summary.json')
    with open(out_path, 'w') as handle:
        json.dump(summary, handle, indent=2)
    print('wrote', out_path)
    if summary['n_failed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
