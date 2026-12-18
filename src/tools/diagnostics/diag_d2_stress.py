"""D2 independent synthetic stress set and two-set direction-consistency eval.

Stages:
  build  build a new 2,048-frame validation subset disjoint from the frozen
         512-frame stress manifest and the 2,048-frame nearside stress manifest;
         each frame has its own random off-centre convex-polygon highlight and
         rotated-ellipse shadow.  No Legrand mask, HIL image or HIL label is
         used.  The manifest records every parameter and refuses overwrite.
  eval   evaluate frozen/checkpoint weights on both stress sets:
         1) existing 2,048-frame ``overexpose_shadow`` set
         2) the new independent polygon/ellipse set
         and report E_q*, E_t*, E_pose*, fail30, near-side/grazing strata,
         paired bootstrap and exact McNemar vs the v1.1 baseline, plus the
         pre-registered two-set direction-consistency screen.

This tool is diagnostic only.  It never changes the reported table or protocol.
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

OLD_STRESS_DEFAULT = 'results/diagnostics/nearside_stress/manifest.json'
NEW_STRESS_DEFAULT = 'results/diagnostics/d2_independent_stress/manifest.json'
OLD_STRESS_CONDITION = 'overexpose_shadow'
NEW_CONDITION = 'd2_independent_polygon_ellipse'
NEW_FRAMES = 2048
NEW_SEED = 20261217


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


def _frame_spec(index, seed):
    """Deterministic per-frame polygon highlight + rotated ellipse shadow."""
    rng = np.random.default_rng(np.random.SeedSequence(
        [int(seed) & 0xFFFFFFFF, int(index) & 0xFFFFFFFF]))
    # Highlight convex polygon: off-centre, 5-7 vertices, irregular radii.
    n_vertices = int(rng.integers(5, 8))
    center_x = float(rng.uniform(-0.20, 0.20))
    center_y = float(rng.uniform(-0.20, 0.20))
    base_radius = float(rng.uniform(0.16, 0.24))
    angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, size=n_vertices))
    radii = base_radius * rng.uniform(0.82, 1.18, size=n_vertices)
    points = np.stack((center_x + radii * np.cos(angles),
                       center_y + radii * np.sin(angles)), axis=1)
    # Coordinates are offsets around the crop centre; add 0.5 before scaling
    # to 448 pixels so the polygon actually lies inside the 448x448 crop.
    points = cv2.convexHull(
        ((points + 0.5) * 448.0).astype(np.float32)).reshape(-1, 2)
    polygon = [[float(x), float(y)] for x, y in points]

    # Shadow rotated ellipse: different centre and shape.
    shadow_center_x = float(np.clip(-center_x + rng.uniform(-0.10, 0.10),
                                    -0.28, 0.28))
    shadow_center_y = float(np.clip(-center_y + rng.uniform(-0.10, 0.10),
                                    -0.28, 0.28))
    major = float(rng.uniform(0.30, 0.42))
    minor = float(rng.uniform(0.10, 0.18))
    rotation_deg = float(rng.uniform(0.0, 180.0))
    return {
        'filename': None,
        'highlight_polygon': polygon,
        'highlight_feather_px': 6.0,
        'highlight_target': 250.0,
        'shadow_center': [shadow_center_x, shadow_center_y],
        'shadow_axes': [major, minor],
        'shadow_angle_deg': rotation_deg,
        'shadow_feather_px': 8.0,
        'shadow_factor': 0.25,
    }


def _frame_coverage_448(spec):
    """Binary highlight/shadow coverage fractions on the 448x448 crop grid."""
    height = width = 448
    hl_mask = np.zeros((height, width), dtype=np.uint8)
    polygon = np.asarray(spec['highlight_polygon'], dtype=np.float32)
    polygon[:, 0] = polygon[:, 0] / 448.0 * width
    polygon[:, 1] = polygon[:, 1] / 448.0 * height
    cv2.fillConvexPoly(hl_mask, np.round(polygon).astype(np.int32), 1)
    sh_mask = np.zeros((height, width), dtype=np.uint8)
    cx = (spec['shadow_center'][0] + 0.5) * width
    cy = (spec['shadow_center'][1] + 0.5) * height
    major = spec['shadow_axes'][0] * float(min(height, width))
    minor = spec['shadow_axes'][1] * float(min(height, width))
    cv2.ellipse(sh_mask, (int(round(cx)), int(round(cy))),
                (max(1, int(round(major))), max(1, int(round(minor)))),
                float(spec.get('shadow_angle_deg', 0.0)), 0, 360, 1, -1)
    return {
        'highlight_coverage': float(hl_mask.mean()),
        'shadow_coverage': float(sh_mask.mean()),
        'highlight_centroid_x': float(polygon[:, 0].mean()),
        'highlight_centroid_y': float(polygon[:, 1].mean()),
    }


def _coverage_summary(frames):
    def summarize(key):
        values = np.asarray([float(f[key]) for f in frames], dtype=np.float64)
        return {
            'n': int(values.size),
            'mean': float(values.mean()),
            'median': float(np.median(values)),
            'min': float(values.min()),
            'max': float(values.max()),
            'nonzero_frames': int((values > 0).sum()),
        }
    return {
        'highlight_coverage': summarize('highlight_coverage'),
        'shadow_coverage': summarize('shadow_coverage'),
        'highlight_centroid_x': summarize('highlight_centroid_x'),
        'highlight_centroid_y': summarize('highlight_centroid_y'),
    }


def apply_frame_spec(crop, spec, input_size=D.INPUT_SIZE):
    """Apply one new stress frame spec to a 448x448 uint8 crop."""
    height, width = crop.shape[:2]
    scale = float(min(height, width))
    out = crop.astype(np.float32)

    hl_mask = np.zeros((height, width), dtype=np.uint8)
    polygon = np.asarray(spec['highlight_polygon'], dtype=np.float32)
    polygon[:, 0] = polygon[:, 0] / 448.0 * width
    polygon[:, 1] = polygon[:, 1] / 448.0 * height
    cv2.fillConvexPoly(hl_mask, np.round(polygon).astype(np.int32), 1)
    hl = cv2.GaussianBlur(
        hl_mask.astype(np.float32), (0, 0),
        float(spec.get('highlight_feather_px', 6.0)),
        borderType=cv2.BORDER_CONSTANT)
    hl = np.clip(hl, 0.0, 1.0)[..., None]
    out = out * (1.0 - hl) + float(spec.get('highlight_target', 250.0)) * hl

    sh_mask = np.zeros((height, width), dtype=np.uint8)
    cx = (spec['shadow_center'][0] + 0.5) * width
    cy = (spec['shadow_center'][1] + 0.5) * height
    major = spec['shadow_axes'][0] * scale
    minor = spec['shadow_axes'][1] * scale
    angle = float(spec.get('shadow_angle_deg', 0.0))
    cv2.ellipse(sh_mask, (int(round(cx)), int(round(cy))),
                (max(1, int(round(major))), max(1, int(round(minor)))),
                angle, 0, 360, 1, -1)
    sh = cv2.GaussianBlur(
        sh_mask.astype(np.float32), (0, 0),
        float(spec.get('shadow_feather_px', 8.0)),
        borderType=cv2.BORDER_CONSTANT)
    sh = np.clip(sh, 0.0, 1.0)[..., None]
    out = out * (1.0 - sh) + out * float(spec.get('shadow_factor', 0.25)) * sh
    return np.clip(out, 0.0, 255.0).round().astype(np.uint8)


def build_manifest(args):
    run_cfg = _load_cfg(args.cfg)
    split = D.load_split(run_cfg)
    exclusion = []
    excluded = set()
    for path in args.exclude:
        if not osp.isfile(path):
            raise FileNotFoundError(
                f'exclusion manifest not found: {path}; build the existing '
                'stress manifests first to keep the new set independent')
        with open(path, 'r', encoding='utf-8') as handle:
            manifest = json.load(handle)
        idx = set(int(i) for i in manifest['selection']['indices'])
        excluded |= idx
        exclusion.append({
            'path': str(path),
            'version': manifest.get('version'),
            'frames': len(idx),
            'sha256': _sha256(path),
        })
    all_indices = np.arange(len(split), dtype=np.int64)
    remaining = np.asarray([i for i in all_indices if int(i) not in excluded],
                           dtype=np.int64)
    if len(remaining) < int(args.frames):
        raise ValueError('not enough remaining validation frames for the new set')
    rng = np.random.default_rng(int(args.seed))
    selected = np.sort(rng.choice(remaining, size=int(args.frames),
                                  replace=False))
    frames = []
    for index in selected:
        filename = str(split.iloc[int(index), 0])
        spec = _frame_spec(int(index), int(args.seed))
        spec['filename'] = filename
        coverage = _frame_coverage_448(spec)
        if coverage['highlight_coverage'] <= 0.0 or coverage['shadow_coverage'] <= 0.0:
            raise ValueError(
                f'degenerate stress geometry for index {int(index)}: {coverage}')
        frames.append({'index': int(index), **spec, **coverage})
    coverage_check = _coverage_summary(frames)
    out = D.ensure_dir(args.out)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f'{manifest_path} already exists; pass --overwrite only if you '
            'intend to rebuild this pre-registered diagnostic manifest')
    source_csv = Path(run_cfg.DATASET.ROOT) / run_cfg.DATASET.DATANAME / run_cfg.TRAIN.VAL_CSV
    payload = {
        'version': 'd2-independent-stress-v1-20261217',
        'condition': NEW_CONDITION,
        'source_csv': str(source_csv),
        'source_sha256': _sha256(source_csv),
        'source_rows': int(len(split)),
        'selection': {
            'frames': int(len(selected)),
            'seed': int(args.seed),
            'method': ('numpy default_rng choice without replacement from the '
                       'validation rows not used by earlier frozen stress sets'),
            'excluded': sorted(int(i) for i in excluded),
            'exclusion_manifests': exclusion,
            'indices': [int(i) for i in selected],
            'filenames': [str(split.iloc[int(i), 0]) for i in selected],
        },
        'definition': {
            'highlight': ('off-centre convex polygon around crop centre '
                          '((offset + 0.5) * 448), 5-7 vertices, radius '
                          '0.16-0.24 of crop side, feather 6 px, mix toward 250'),
            'shadow': ('rotated ellipse, major 0.30-0.42 / minor 0.10-0.18 '
                       'of crop side, feather 8 px, factor 0.25'),
            'geometry_independent_of_surface_masks': True,
            'applied_to_448_roi_crop': True,
        },
        'geometry_check': coverage_check,
        'frames': frames,
        'note': ('Independent synthetic validation stress set. Does not use '
                 'Legrand surface masks, HIL images, HIL masks or HIL labels; '
                 'not used to choose weights, seeds, epochs or thresholds.'),
    }
    D.write_json(manifest_path, payload)
    print(json.dumps({
        'version': payload['version'],
        'condition': payload['condition'],
        'frames': len(frames),
        'excluded_rows': len(excluded),
        'source_sha256': payload['source_sha256'],
        'geometry_check': coverage_check,
        'manifest': str(manifest_path),
    }, indent=2, ensure_ascii=False))


def _geometry_for_indices(run_cfg, split, indices):
    from diag_nearside import _geometry
    return _geometry(run_cfg, split, indices)


def _load_manifest(path, expected_condition=None):
    with open(path, 'r', encoding='utf-8') as handle:
        manifest = json.load(handle)
    if expected_condition and manifest.get('condition') not in (None, expected_condition):
        raise ValueError(f'{path}: condition {manifest.get("condition")} != {expected_condition}')
    return manifest


def _eval_one_set(run_cfg, split, indices, frame_specs, run_condition, arm,
                  model, camera, xyz, device, batch_frames):
    geometry = _geometry_for_indices(run_cfg, split, indices)
    root = osp.join(run_cfg.DATASET.ROOT, run_cfg.DATASET.DATANAME)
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
                dark_err = np.full(11, np.nan, dtype=np.float64)
            else:
                dark_err = np.linalg.norm(
                    np.asarray(dark_px) - meta['gt_crop'], axis=1)
            rows.append({
                'filename': meta['filename'],
                'arm': arm,
                'set': run_condition,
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

    for pos, index in enumerate(indices):
        row = split.iloc[int(index)]
        filename = str(row[0])
        image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                           cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(filename)
        gt = D.project_gt(row, geometry['camera'], geometry['xyz'])
        crop, affine, kp_norm, _ = D.prepare_crop(image, gt)
        if run_condition == OLD_STRESS_CONDITION:
            crop = D.apply_photometric(crop, OLD_STRESS_CONDITION)
        elif run_condition == NEW_CONDITION:
            crop = apply_frame_spec(crop, frame_specs[pos])
        else:
            raise ValueError(f'unknown stress condition: {run_condition}')
        meta = {
            'filename': filename,
            'gt': gt,
            'affine': affine,
            'gt_crop': kp_norm * np.asarray(D.INPUT_SIZE),
            'q_gt': np.asarray(row[5:9], dtype=np.float64),
            't_gt': np.asarray(row[9:12], dtype=np.float64),
            'depth_gap': float(geometry['gap'][pos]),
            'edge_angle_deg': float(geometry['angle'][pos]),
        }
        batch_crops.append(crop)
        batch_meta.append(meta)
        if len(batch_meta) >= batch_frames or pos == len(indices) - 1:
            flush()
        if (pos + 1) % 256 == 0:
            print(f'  {arm} / {run_condition}: {pos + 1}/{len(indices)}', flush=True)
    return pd.DataFrame(rows)


def _summarize_frame(frame):
    er = frame['er'].to_numpy(dtype=np.float64)
    finite = er[np.isfinite(er)]
    near = frame['depth_gap'] < 0.02
    grazing = frame['edge_angle_deg'] >= 85.0
    f30 = frame['fail30'].to_numpy(dtype=bool)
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
    run_cfg = _load_cfg(args.cfg)
    split = D.load_split(run_cfg)
    baseline_arm = str(args.baseline_arm)
    arms = [baseline_arm]
    for arm in args.arms:
        if arm not in arms:
            arms.append(arm)
    old_manifest = _load_manifest(args.old_manifest, OLD_STRESS_CONDITION)
    new_manifest = _load_manifest(args.new_manifest, NEW_CONDITION)
    old_indices = [int(i) for i in old_manifest['selection']['indices']]
    new_indices = [int(i) for i in new_manifest['selection']['indices']]
    new_specs = [f for f in new_manifest['frames']]
    if [int(f['index']) for f in new_specs] != new_indices:
        raise ValueError('new manifest frames must align with selection indices')
    if set(old_indices) & set(new_indices):
        raise ValueError('old and new stress manifests must be disjoint')

    frames_by = {}
    for arm in arms:
        _, model, weight = D.load_model(int(args.seed), args.device, arm)
        print(f'arm {arm}: {weight}', flush=True)
        old_frame = _eval_one_set(
            run_cfg, split, old_indices, None, OLD_STRESS_CONDITION, arm,
            model, D.load_camera(run_cfg), D.load_xyz(run_cfg),
            args.device, int(args.batch_frames))
        new_frame = _eval_one_set(
            run_cfg, split, new_indices, new_specs, NEW_CONDITION, arm,
            model, D.load_camera(run_cfg), D.load_xyz(run_cfg),
            args.device, int(args.batch_frames))
        frames_by[(arm, 'old_2048_overexpose_shadow')] = old_frame
        frames_by[(arm, 'new_2048_polygon_ellipse')] = new_frame
        del model

    set_names = ('old_2048_overexpose_shadow', 'new_2048_polygon_ellipse')
    summary = {
        'version': 'd2-stress-eval-v1-20261217',
        'seed': int(args.seed),
        'baseline_arm': baseline_arm,
        'arms': arms,
        'sets': {
            'old_2048_overexpose_shadow': str(args.old_manifest),
            'new_2048_polygon_ellipse': str(args.new_manifest),
        },
        'metrics': {},
        'paired_vs_baseline': {},
        'direction_consistency': {},
        'expected_targets': {
            'fail30_le_20_on_old_set': None,
            'edge_angle_ge_85_fail30_le_6_on_old_set': None,
            'note': ('Expected targets only, not the primary screen. The primary '
                     'screen is direction consistency across both stress sets. '
                     'near_side (depth_gap < 0.02 m) and edge_angle >= 85 deg '
                     'are reported separately; F30<=6 refers to edge_angle>=85 deg.'),
        },
    }
    for set_name in set_names:
        summary['metrics'][set_name] = {}
        for arm in arms:
            frame = frames_by[(arm, set_name)]
            summary['metrics'][set_name][arm] = _summarize_frame(frame)

    for arm in arms:
        if arm == baseline_arm:
            continue
        summary['paired_vs_baseline'][arm] = {}
        for set_name in set_names:
            old_frame = frames_by[(baseline_arm, set_name)].set_index('filename')
            new_frame = frames_by[(arm, set_name)].set_index('filename')
            common = old_frame.index.intersection(new_frame.index)
            old_frame = old_frame.loc[common]
            new_frame = new_frame.loc[common]
            old_er = old_frame['er'].to_numpy(dtype=np.float64)
            new_er = new_frame['er'].to_numpy(dtype=np.float64)
            diff = C.bootstrap_paired(new_er - old_er, seed=int(args.seed))
            old_f30 = old_frame['fail30'].to_numpy(dtype=bool)
            new_f30 = new_frame['fail30'].to_numpy(dtype=bool)
            summary['paired_vs_baseline'][arm][set_name] = {
                'n_paired': int(len(common)),
                'er_diff_new_minus_old': diff,
                'fail30': C.mcnemar_exact(old_f30, new_f30),
                'fail30_delta_count': int(new_f30.sum() - old_f30.sum()),
                'j6': C.mcnemar_exact(
                    old_frame['j6'].to_numpy(dtype=bool),
                    new_frame['j6'].to_numpy(dtype=bool)),
            }
        paired = summary['paired_vs_baseline'][arm]
        old_p = paired['old_2048_overexpose_shadow']
        new_p = paired['new_2048_polygon_ellipse']
        old_delta = old_p['er_diff_new_minus_old']['mean']
        new_delta = new_p['er_diff_new_minus_old']['mean']
        old_f30_delta = int(old_p['fail30_delta_count'])
        new_f30_delta = int(new_p['fail30_delta_count'])
        er_improved_both = (old_delta is not None and new_delta is not None
                            and old_delta < 0 and new_delta < 0)
        fail30_noninferior_both = (old_f30_delta <= 0 and new_f30_delta <= 0)
        summary['direction_consistency'][arm] = {
            'old_set_er_delta': old_delta,
            'new_set_er_delta': new_delta,
            'old_set_fail30_delta_count': old_f30_delta,
            'new_set_fail30_delta_count': new_f30_delta,
            'er_improved_on_both': bool(er_improved_both),
            'fail30_noninferior_on_both': bool(fail30_noninferior_both),
            'main_screen_direction_consistent': bool(
                er_improved_both and fail30_noninferior_both),
        }

    # Attribution: D2-B relative to D2-A, same two-set direction consistency.
    if 'd2a' in arms and 'd2b' in arms:
        attr = {}
        for set_name in set_names:
            a = frames_by[('d2a', set_name)].set_index('filename')
            b = frames_by[('d2b', set_name)].set_index('filename')
            common = a.index.intersection(b.index)
            a, b = a.loc[common], b.loc[common]
            diff = C.bootstrap_paired(
                b['er'].to_numpy(dtype=np.float64)
                - a['er'].to_numpy(dtype=np.float64), seed=int(args.seed))
            attr[set_name] = {
                'er_diff_B_minus_A': diff,
                'fail30': C.mcnemar_exact(
                    a['fail30'].to_numpy(dtype=bool),
                    b['fail30'].to_numpy(dtype=bool)),
                'fail30_delta_count': int(
                    b['fail30'].to_numpy(dtype=bool).sum()
                    - a['fail30'].to_numpy(dtype=bool).sum()),
            }
        old_delta = attr['old_2048_overexpose_shadow']['er_diff_B_minus_A']['mean']
        new_delta = attr['new_2048_polygon_ellipse']['er_diff_B_minus_A']['mean']
        attr['er_improved_on_both'] = bool(
            old_delta is not None and new_delta is not None
            and old_delta < 0 and new_delta < 0)
        attr['fail30_noninferior_on_both'] = bool(
            attr['old_2048_overexpose_shadow']['fail30_delta_count'] <= 0
            and attr['new_2048_polygon_ellipse']['fail30_delta_count'] <= 0)
        summary['direction_consistency']['D2_B_vs_D2_A'] = attr

    expected = summary['expected_targets']
    for arm in ('d2a', 'd2b', baseline_arm):
        if arm in arms:
            m = summary['metrics']['old_2048_overexpose_shadow'][arm]
            expected[f'{arm}_fail30_le_20_on_old_set'] = bool(m['fail30_count'] <= 20)
            expected[f'{arm}_edge_angle_ge_85_fail30_le_6_on_old_set'] = bool(
                m['edge_angle_ge_85']['fail30_count'] <= 6)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_frame = pd.concat([frames_by[(arm, set_name)]
                           for arm in arms for set_name in set_names],
                          ignore_index=True)
    per_frame.to_csv(out_dir / 'per_frame.csv', index=False)
    D.write_json(out_dir / 'summary.json', summary)
    print(json.dumps({
        'metrics': summary['metrics'],
        'direction_consistency': summary['direction_consistency'],
        'expected_targets': summary['expected_targets'],
    }, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    p_build = sub.add_parser('build')
    p_build.add_argument('--cfg', default='configs/active/zznet-S-d2b-surface-exposure.yaml')
    p_build.add_argument('--frames', type=int, default=NEW_FRAMES)
    p_build.add_argument('--seed', type=int, default=NEW_SEED)
    p_build.add_argument('--exclude', nargs='*', default=[
        'results/diagnostics/stress/manifest.json',
        OLD_STRESS_DEFAULT])
    p_build.add_argument('--out', default='results/diagnostics/d2_independent_stress')
    p_build.add_argument('--overwrite', action='store_true')
    p_eval = sub.add_parser('eval')
    p_eval.add_argument('--cfg', default='configs/active/zznet-S-d2b-surface-exposure.yaml')
    p_eval.add_argument('--seed', type=int, default=2025)
    p_eval.add_argument('--arms', nargs='+', default=['noflip_shift', 'd2a', 'd2b'])
    p_eval.add_argument('--baseline-arm', default='noflip_shift')
    p_eval.add_argument('--old-manifest', default=OLD_STRESS_DEFAULT)
    p_eval.add_argument('--new-manifest', default=NEW_STRESS_DEFAULT)
    p_eval.add_argument('--device', default='cuda:0')
    p_eval.add_argument('--batch-frames', type=int, default=8)
    p_eval.add_argument('--out', default='results/diagnostics/d2_stress_eval')
    args = parser.parse_args()
    if args.stage == 'build':
        build_manifest(args)
    else:
        eval_stress(args)


if __name__ == '__main__':
    main()
