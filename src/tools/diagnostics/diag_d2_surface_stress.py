"""Surface-aligned stress-set re-examination for D2.

Motivation: the two existing synthetic stress sets (``overexpose_shadow`` soft
disc and ``d2_independent_polygon_ellipse`` polygon/ellipse) failed to predict
D2-B's real-domain Sunlamp gain.  Both apply geometry-agnostic photometric
perturbations that ignore physical surfaces, while D2-B is trained with aligned
Legrand surface masks and directional constraints.  This diagnostic builds and
evaluates an additional stress family on the same 2,048 synthetic validation
frames used by the independent stress manifest, driven by the validation
Legrand surface masks
(``mask_sets/legrand_surface_mask/synthetic/validation/faces``):

  * ``surface_aligned_exposure`` : D2-B-style exposure on selected physical
    surfaces (same transform/parameter ranges as training, forced trigger).
  * ``random_aligned_exposure``  : paired D2-A random-region exposure with the
    same per-frame seed, matched area/roles/parameters.

Only synthetic validation frames and synthetic validation masks are read; no
HIL image, mask or label is read.  Diagnostic only: no training, no change to
any reported table or evaluation protocol.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import hashlib
import json
import os
import os.path as osp
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

import _init_paths
import diag_lib as D
import diag_p_common as C
from config import cfg, update_config
from dataset.transforms.local_exposure import apply_local_exposure_once
from utils.surface import load_surface_mask, warp_surface_mask

NEW_MANIFEST_DEFAULT = 'results/diagnostics/d2_independent_stress/manifest.json'
VALIDATION_MASK_DEFAULT = (
    '/opt/data/private/SPEED+/mask_sets/legrand_surface_mask/synthetic/validation/faces')
OUT_DEFAULT = 'results/diagnostics/d2_surface_stress'
SURFACE_CONDITION = 'surface_aligned_exposure'
RANDOM_CONDITION = 'random_aligned_exposure'
CONDITIONS = (SURFACE_CONDITION, RANDOM_CONDITION)
CONFIG_B = 'configs/active/zznet-S-d2b-surface-exposure.yaml'
CONFIG_A = 'configs/active/zznet-S-d2a-random-exposure.yaml'


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _load_cfg(path):
    run_cfg = cfg.clone()
    update_config(run_cfg, SimpleNamespace(
        cfg=path, opts=['CUDA', 'False', 'PIN_MEMORY', 'False']))
    return run_cfg


def _frame_seed(index, seed=20261217):
    return int((int(seed) * 1000003 + int(index) * 7919 + 17) % (2 ** 31 - 1))


def _surface_for_crop(run_cfg, mask_dir, filename, affine, input_size):
    mask = load_surface_mask(mask_dir, filename)
    return warp_surface_mask(mask, affine, input_size, run_cfg.DATASET.IMAGE_SIZE)


def build_manifest(args):
    run_cfg = _load_cfg(CONFIG_B)
    cfg_a = _load_cfg(CONFIG_A)
    if str(run_cfg.LOCAL_EXPOSURE.REGION) != 'surface':
        raise ValueError('CFG_B must be the D2-B surface config')
    if str(cfg_a.LOCAL_EXPOSURE.REGION) != 'random':
        raise ValueError('CFG_A must be the D2-A random config')
    with open(args.source_manifest, 'r', encoding='utf-8') as handle:
        source = json.load(handle)
    indices = [int(i) for i in source['selection']['indices']]
    mask_dir = str(args.mask_dir)
    out = D.ensure_dir(args.out)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f'{manifest_path} already exists; pass --overwrite only if you '
            'intend to rebuild this diagnostic manifest')

    split = D.load_split(run_cfg)
    frames = []
    for index in indices:
        filename = str(split.iloc[int(index), 0])
        frames.append({
            'index': int(index),
            'filename': filename,
            'seed': int(_frame_seed(index, args.seed)),
        })
    payload = {
        'version': 'd2-surface-stress-v1-20261218',
        'conditions': list(CONDITIONS),
        'source_manifest': str(args.source_manifest),
        'source_manifest_sha256': _sha256(args.source_manifest),
        'mask_dir': mask_dir,
        'cfg_surface': CONFIG_B,
        'cfg_random': CONFIG_A,
        'frames': int(len(frames)),
        'selection': {
            'frames': int(len(frames)),
            'indices': indices,
            'filenames': [str(split.iloc[int(i), 0]) for i in indices],
            'seed': int(args.seed),
            'definition': ('same 2,048 validation frames as d2_independent_stress; '
                           'exposure applied to synthetic validation Legrand masks '
                           '(surface_aligned_exposure) or paired random regions '
                           '(random_aligned_exposure), forced trigger, D2 config ranges'),
        },
        'config_notes': {
            'prob_forced': True,
            'min_area': float(run_cfg.LOCAL_EXPOSURE.MIN_AREA),
            'shadow_gain': [float(run_cfg.LOCAL_EXPOSURE.SHADOW_GAIN_MIN),
                            float(run_cfg.LOCAL_EXPOSURE.SHADOW_GAIN_MAX)],
            'highlight_gain': [float(run_cfg.LOCAL_EXPOSURE.HIGHLIGHT_GAIN_MIN),
                               float(run_cfg.LOCAL_EXPOSURE.HIGHLIGHT_GAIN_MAX)],
            'highlight_bias': [float(run_cfg.LOCAL_EXPOSURE.HIGHLIGHT_BIAS_MIN),
                               float(run_cfg.LOCAL_EXPOSURE.HIGHLIGHT_BIAS_MAX)],
            'gamma': [float(run_cfg.LOCAL_EXPOSURE.GAMMA_MIN),
                      float(run_cfg.LOCAL_EXPOSURE.GAMMA_MAX)],
            'sigma': [float(run_cfg.LOCAL_EXPOSURE.SIGMA_MIN),
                      float(run_cfg.LOCAL_EXPOSURE.SIGMA_MAX)],
            'direction_ramp': float(run_cfg.LOCAL_EXPOSURE.DIRECTION_RAMP),
        },
        'frame_seeds': frames,
        'note': ('Synthetic validation only; no HIL images, masks or labels. '
                 'Diagnostic re-examination of the stress set after the '
                 'real-domain Sunlamp result; not used to choose weights, '
                 'seeds, epochs or thresholds.'),
    }
    D.write_json(manifest_path, payload)
    print(json.dumps({
        'version': payload['version'],
        'conditions': payload['conditions'],
        'frames': len(frames),
        'manifest': str(manifest_path),
    }, indent=2, ensure_ascii=False))


def _load_arm(spec):
    if '@' in spec:
        arm, seed = spec.split('@', 1)
        return arm, int(seed)
    return spec, 2025


def _geometry_for_indices(run_cfg, split, indices):
    from diag_nearside import _geometry
    return _geometry(run_cfg, split, indices)


def _eval_condition(run_cfg, split, frames, condition, arm_label, model,
                    camera, xyz, device, batch_frames, mask_dir):
    geometry = _geometry_for_indices(run_cfg, split,
                                     [int(f['index']) for f in frames])
    root = osp.join(run_cfg.DATASET.ROOT, run_cfg.DATASET.DATANAME)
    input_size = [int(v) for v in run_cfg.DATASET.INPUT_SIZE]
    cfg_b = _load_cfg(CONFIG_B)
    cfg_a = _load_cfg(CONFIG_A)
    le = cfg_b.LOCAL_EXPOSURE if condition == SURFACE_CONDITION else cfg_a.LOCAL_EXPOSURE
    rows = []
    batch_crops, batch_meta = [], []

    def flush():
        if not batch_crops:
            return
        heatmaps = D.forward_heatmaps(model, batch_crops, device)
        for hm, meta in zip(heatmaps, batch_meta):
            ev = C.eval_heatmap(hm, meta, camera, xyz)
            dark_px = ev.get('dark_px')
            if dark_px is None:
                dark_err = np.full(len(meta['gt_crop']), np.nan, dtype=np.float64)
            else:
                dark_err = np.linalg.norm(
                    np.asarray(dark_px) - meta['gt_crop'], axis=1)
            rows.append({
                'filename': meta['filename'],
                'arm': arm_label,
                'set': condition,
                'er': ev['er'],
                'et_norm': ev['et_norm'],
                'epose': ev['epose'],
                'fail30': bool(ev['fail30']),
                'j6': bool(ev['j6']),
                'pnp_fail': bool(ev['pnp_fail']),
                'dark_mean': float(np.nanmean(dark_err)),
                'n_dark_gt10': int(np.sum(dark_err > 10.0)),
                'depth_gap': float(meta['depth_gap']),
                'edge_angle_deg': float(meta['edge_angle_deg']),
            })
        batch_crops.clear()
        batch_meta.clear()

    for pos, frame in enumerate(frames):
        index = int(frame['index'])
        filename = str(frame['filename'])
        seed = int(frame['seed'])
        row = split.iloc[index]
        image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                           cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(filename)
        gt = D.project_gt(row, geometry['camera'], geometry['xyz'])
        crop, affine, kp_norm, _ = D.prepare_crop(image, gt)
        surface = _surface_for_crop(run_cfg, mask_dir, filename, affine,
                                    input_size)
        kp_crop = kp_norm * np.asarray(input_size, dtype=np.float64)
        out_crop, _, _ = apply_local_exposure_once(
            crop, surface, kp_crop, le, seed, force_trigger=True)
        meta = {
            'filename': filename,
            'gt': gt,
            'affine': affine,
            'gt_crop': kp_crop,
            'q_gt': np.asarray(row[5:9], dtype=np.float64),
            't_gt': np.asarray(row[9:12], dtype=np.float64),
            'depth_gap': float(geometry['gap'][pos]),
            'edge_angle_deg': float(geometry['angle'][pos]),
        }
        batch_crops.append(out_crop)
        batch_meta.append(meta)
        if len(batch_meta) >= batch_frames or pos == len(frames) - 1:
            flush()
        if (pos + 1) % 256 == 0:
            print(f'  {arm_label} / {condition}: {pos + 1}/{len(frames)}',
                  flush=True)
    return pd.DataFrame(rows)


def _summary_frame(frame):
    er = frame['er'].to_numpy(dtype=np.float64)
    finite = er[np.isfinite(er)]
    f30 = frame['fail30'].to_numpy(dtype=bool)
    near = frame['depth_gap'] < 0.02
    grazing = frame['edge_angle_deg'] >= 85.0
    return {
        'n': int(len(frame)),
        'er_mean': float(finite.mean()) if finite.size else None,
        'er_median': float(np.median(finite)) if finite.size else None,
        'er_p95': float(np.percentile(finite, 95)) if finite.size else None,
        'et_norm_mean': float(np.nanmean(frame['et_norm'].to_numpy(dtype=np.float64))),
        'epose_mean': float(np.nanmean(frame['epose'].to_numpy(dtype=np.float64))),
        'fail30_count': int(f30.sum()),
        'fail30_rate': float(f30.mean()),
        'j6_count': int(frame['j6'].to_numpy(dtype=bool).sum()),
        'pnp_fail_count': int(frame['pnp_fail'].to_numpy(dtype=bool).sum()),
        'near_side': {
            'definition': 'depth_gap < 0.02 m',
            'frames': int(near.sum()),
            'fail30_count': int(f30[near.to_numpy()].sum()),
            'fail30_rate': float(f30[near.to_numpy()].mean()) if near.any() else None,
        },
        'edge_angle_ge_85': {
            'definition': 'plane-edge angle >= 85 deg',
            'frames': int(grazing.sum()),
            'fail30_count': int(f30[grazing.to_numpy()].sum()),
            'fail30_rate': float(f30[grazing.to_numpy()].mean()) if grazing.any() else None,
        },
    }


def eval_stress(args):
    run_cfg = _load_cfg(CONFIG_B)
    split = D.load_split(run_cfg)
    with open(args.manifest, 'r', encoding='utf-8') as handle:
        manifest = json.load(handle)
    frames = manifest['frame_seeds']
    if len(frames) != int(manifest['frames']):
        raise ValueError('manifest frame_seeds length mismatch')
    spec_arms = [_load_arm(spec) for spec in args.arms]
    conditions = [c.strip() for c in args.conditions.split(',') if c.strip()]
    for cond in conditions:
        if cond not in CONDITIONS:
            raise ValueError(f'unknown condition {cond}; known: {CONDITIONS}')
    mask_dir = str(args.mask_dir)
    camera = D.load_camera(run_cfg)
    xyz = D.load_xyz(run_cfg)
    frames_by = {}
    for arm, seed in spec_arms:
        label = f'{arm}@{seed}'
        _, model, weight = D.load_model(seed, args.device, arm)
        print(f'arm {label}: {weight}', flush=True)
        for cond in conditions:
            frames_by[(label, cond)] = _eval_condition(
                run_cfg, split, frames, cond, label, model, camera, xyz,
                args.device, int(args.batch_frames), mask_dir)
        del model

    summary = {
        'version': 'd2-surface-stress-eval-v1-20261218',
        'manifest': str(args.manifest),
        'conditions': conditions,
        'arms': [f'{a}@{s}' for a, s in spec_arms],
        'mask_dir': mask_dir,
        'baseline_arm': args.baseline_arm,
        'metrics': {},
        'paired_vs_baseline': {},
    }
    for cond in conditions:
        summary['metrics'][cond] = {}
        for arm, seed in spec_arms:
            label = f'{arm}@{seed}'
            summary['metrics'][cond][label] = _summary_frame(
                frames_by[(label, cond)])

    for cond in conditions:
        summary['paired_vs_baseline'][cond] = {}
        base_label = args.baseline_arm
        if (base_label, cond) not in frames_by:
            continue
        base = frames_by[(base_label, cond)].set_index('filename')
        for arm, seed in spec_arms:
            label = f'{arm}@{seed}'
            if label == base_label:
                continue
            frame = frames_by[(label, cond)].set_index('filename').loc[base.index]
            diff = C.bootstrap_paired(
                frame['er'].to_numpy(dtype=np.float64)
                - base['er'].to_numpy(dtype=np.float64), seed=20261217)
            summary['paired_vs_baseline'][cond][label] = {
                'n_paired': int(len(base)),
                'er_diff_new_minus_old': diff,
                'fail30': C.mcnemar_exact(
                    base['fail30'].to_numpy(dtype=bool),
                    frame['fail30'].to_numpy(dtype=bool)),
                'fail30_delta_count': int(
                    frame['fail30'].to_numpy(dtype=bool).sum()
                    - base['fail30'].to_numpy(dtype=bool).sum()),
                'j6': C.mcnemar_exact(
                    base['j6'].to_numpy(dtype=bool),
                    frame['j6'].to_numpy(dtype=bool)),
            }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_frame = pd.concat(
        [frames_by[(f'{a}@{s}', cond)] for a, s in spec_arms for cond in conditions],
        ignore_index=True)
    per_frame.to_csv(out_dir / 'per_frame.csv', index=False)
    D.write_json(out_dir / 'summary.json', summary)
    print(json.dumps({
        'metrics': summary['metrics'],
        'paired_vs_baseline': summary['paired_vs_baseline'],
    }, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    p_build = sub.add_parser('build')
    p_build.add_argument('--source-manifest', default=NEW_MANIFEST_DEFAULT)
    p_build.add_argument('--mask-dir', default=VALIDATION_MASK_DEFAULT)
    p_build.add_argument('--seed', type=int, default=20261217)
    p_build.add_argument('--out', default=OUT_DEFAULT)
    p_build.add_argument('--overwrite', action='store_true')
    p_eval = sub.add_parser('eval')
    p_eval.add_argument('--manifest', default=OUT_DEFAULT + '/manifest.json')
    p_eval.add_argument('--mask-dir', default=VALIDATION_MASK_DEFAULT)
    p_eval.add_argument('--arms', nargs='+', default=[
        'noflip_shift@2025', 'noflip_shift@2026', 'noflip_shift@2027',
        'd2a@2025', 'd2b@2025'])
    p_eval.add_argument('--baseline-arm', default='noflip_shift@2025')
    p_eval.add_argument('--conditions', default=','.join(CONDITIONS))
    p_eval.add_argument('--device', default='cuda:0')
    p_eval.add_argument('--batch-frames', type=int, default=8)
    p_eval.add_argument('--out', default=OUT_DEFAULT)
    args = parser.parse_args()
    if args.stage == 'build':
        build_manifest(args)
    else:
        eval_stress(args)


if __name__ == '__main__':
    main()
