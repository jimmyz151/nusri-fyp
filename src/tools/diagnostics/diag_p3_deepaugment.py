"""P3: DeepAugment CAE latent-option geometric pollution diagnostic.

Diagnostic only.  Frozen zznet_v1.1 seed-2025 model and CAE weights, strict
spnv3 decode, synthetic validation / fixed stress frames, no HIL data, no
training, no change to any reported table.

For each latent option 0..8 (v1.1 flags skip_global_flip=True,
shift_only=False) plus the no-CAE control:
  * geometry on clean frames: global phase-correlation shift, keypoint-patch
    local appearance shift (11 patches), silhouette-contour patch shift and
    contour-to-edge chamfer distance;
  * model prediction: angular error, fail30, J6, per-keypoint DARK error, and
    keypoint displacement relative to the same frame's no-CAE prediction.

The model-prediction failure frequency is evaluated on the fixed 2,048-frame
overexpose_shadow stress set (and a 512-frame clean control).  Geometry is
evaluated on the 512-frame clean set.  CAE is applied on the CPU-built 448
crop, exactly the same place as the online training pipeline.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os.path as osp
import random

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import _init_paths
import diag_lib as D
import diag_p_common as C
from utils.deepaugment import OnlineDeepAugmentor

OPTIONS = tuple(range(9))
PATCH_SIZE = 64


def _gray(crop):
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _patch(gray, cx, cy, size=PATCH_SIZE):
    half = size // 2
    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half
    pad = size
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad,
                                cv2.BORDER_REFLECT_101)
    return padded[y0 + pad:y0 + pad + size, x0 + pad:x0 + pad + size]


def _patch_shift(before, after, x, y):
    p0 = _patch(before, x, y)
    p1 = _patch(after, x, y)
    (dx, dy), response = cv2.phaseCorrelate(p0, p1)
    return float(np.hypot(dx, dy)), float(response)


def _global_shift(before, after):
    (dx, dy), response = cv2.phaseCorrelate(before, after)
    return float(np.hypot(dx, dy)), float(response), float(dx), float(dy)


def _contour_points(mask, n=24):
    if mask is None:
        return np.zeros((0, 2), dtype=np.float64)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    points = []
    for contour in contours:
        if contour.size:
            points.append(contour.reshape(-1, 2))
    if not points:
        return np.zeros((0, 2), dtype=np.float64)
    pts = np.concatenate(points, axis=0).astype(np.float64)
    if len(pts) <= n:
        return pts
    idx = np.linspace(0, len(pts) - 1, n).round().astype(int)
    return pts[idx]


def _edge_chamfer(contour_pts, after_uint8):
    if contour_pts.size == 0:
        return float('nan')
    edges = cv2.Canny(after_uint8, 50, 150)
    if not edges.any():
        return float('nan')
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8),
                                 cv2.DIST_L2, 3)
    values = []
    h, w = edges.shape
    for x, y in contour_pts:
        xi = int(round(x))
        yi = int(round(y))
        if 0 <= xi < w and 0 <= yi < h:
            values.append(float(dist[yi, xi]))
    return float(np.mean(values)) if values else float('nan')


def _geometry_row(before_bgr, after_bgr, gt_crop, contour_pts):
    before = _gray(before_bgr)
    after = _gray(after_bgr)
    gmag, gresp, gdx, gdy = _global_shift(before, after)
    kp_mag, kp_resp = [], []
    for point in gt_crop:
        mag, resp = _patch_shift(before, after, point[0], point[1])
        kp_mag.append(mag)
        kp_resp.append(resp)
    outline_mag, outline_resp = [], []
    for point in contour_pts:
        mag, resp = _patch_shift(before, after, point[0], point[1])
        outline_mag.append(mag)
        outline_resp.append(resp)
    row = {
        'global_shift_px': gmag,
        'global_response': gresp,
        'global_dx': gdx,
        'global_dy': gdy,
        'kp_shift_median_px': float(np.median(kp_mag)) if kp_mag else float('nan'),
        'kp_shift_mean_px': float(np.mean(kp_mag)) if kp_mag else float('nan'),
        'kp_shift_p95_px': float(np.percentile(kp_mag, 95)) if kp_mag else float('nan'),
        'kp_shift_max_px': float(np.max(kp_mag)) if kp_mag else float('nan'),
        'kp_shift_valid_frac': float(np.mean(np.asarray(kp_resp) > 0.05))
        if kp_resp else float('nan'),
        'kp_shift_gt4_frac': float(np.mean(np.asarray(kp_mag) > 4.0))
        if kp_mag else float('nan'),
        'kp_shift_gt8_frac': float(np.mean(np.asarray(kp_mag) > 8.0))
        if kp_mag else float('nan'),
        'kp_shift_gt16_frac': float(np.mean(np.asarray(kp_mag) > 16.0))
        if kp_mag else float('nan'),
        'outline_shift_median_px': float(np.median(outline_mag))
        if outline_mag else float('nan'),
        'outline_shift_mean_px': float(np.mean(outline_mag))
        if outline_mag else float('nan'),
        'outline_shift_p95_px': float(np.percentile(outline_mag, 95))
        if outline_mag else float('nan'),
        'outline_shift_valid_frac': float(np.mean(np.asarray(outline_resp) > 0.05))
        if outline_resp else float('nan'),
        'outline_shift_gt4_frac': float(np.mean(np.asarray(outline_mag) > 4.0))
        if outline_mag else float('nan'),
        'outline_shift_gt8_frac': float(np.mean(np.asarray(outline_mag) > 8.0))
        if outline_mag else float('nan'),
        'outline_chamfer_px': _edge_chamfer(contour_pts, after_bgr),
        'contour_points': int(len(contour_pts)),
    }
    return row, np.asarray(kp_mag, dtype=np.float64), np.asarray(
        kp_resp, dtype=np.float64)


@torch.no_grad()
def _cae_to_uint8(crops, augmentor, option, seed, cfg, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    x = torch.from_numpy(
        np.stack(crops).transpose(0, 3, 1, 2)).float().to(device) / 255.0
    out_size = x.shape[-2:]
    x = F.interpolate(x, size=(int(cfg.AUGMENT.DEEPAUGMENT.INPUT_SIZE),) * 2,
                      mode='bilinear', align_corners=False)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=True):
        out = augmentor.cae(
            x, augmentor.base_weights, option=int(option),
            skip_global_flip=bool(cfg.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP),
            shift_only=bool(cfg.AUGMENT.DEEPAUGMENT.SHIFT_ONLY))
    out = F.interpolate(out.float(), size=out_size, mode='bilinear',
                        align_corners=False).clamp(0.0, 1.0)
    return np.clip(np.round(out.cpu().numpy().transpose(0, 2, 3, 1) * 255.0),
                   0, 255).astype(np.uint8)


def _nan_pct(values, q):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(np.percentile(finite, q))


def run_condition(args, condition, tag, model, augmentor, cfg, split,
                  camera, xyz, indices, outdir, compute_geometry,
                  cae_first=False):
    rows = []
    kp_shifts = {o: [] for o in OPTIONS}
    kp_resps = {o: [] for o in OPTIONS}
    batch = int(args.batch_frames)
    for start in range(0, len(indices), batch):
        batch_indices = indices[start:start + batch]
        if cae_first:
            # Stress perturbation is applied after the CAE augmentation, so
            # the control is the existing stress image without CAE.
            crops_clean, metas = C.load_frame_batch(
                cfg, split, camera, xyz, batch_indices, condition=None,
                workers=args.load_workers)
            crops = [D.apply_photometric(c, condition) for c in crops_clean]
        else:
            crops_clean = None
            crops, metas = C.load_frame_batch(
                cfg, split, camera, xyz, batch_indices, condition=condition,
                workers=args.load_workers)
        n = len(crops)
        hms_none = D.forward_heatmaps(model, crops, args.device)
        none_evals = []
        for i in range(n):
            res = C.eval_heatmap(hms_none[i], metas[i], camera, xyz)
            none_evals.append(res)
            row = {'filename': metas[i]['filename'], 'option': 'none'}
            for key in ('er', 'et_norm', 'epose', 'fail30', 'j6', 'pnp_fail',
                        'dark_mean', 'n_dark_gt10'):
                row[key] = res[key]
            row['pred_disp_mean_px'] = 0.0
            row['pred_disp_max_px'] = 0.0
            row['pred_disp_gt10_frac'] = 0.0
            rows.append(row)
        for option in OPTIONS:
            seed = 20261217 + start * 100 + option
            source_crops = crops_clean if cae_first else crops
            aug_crops = _cae_to_uint8(source_crops, augmentor, option, seed,
                                      cfg, args.device)
            if cae_first:
                aug_crops = np.stack(
                    [D.apply_photometric(c, condition) for c in aug_crops])
            hms = D.forward_heatmaps(model, aug_crops, args.device)
            for i in range(n):
                meta = metas[i]
                res = C.eval_heatmap(hms[i], meta, camera, xyz)
                row = {'filename': meta['filename'], 'option': f'opt{option}'}
                for key in ('er', 'et_norm', 'epose', 'fail30', 'j6',
                            'pnp_fail', 'dark_mean', 'n_dark_gt10'):
                    row[key] = res[key]
                disp = np.linalg.norm(
                    res['dark_px'] - none_evals[i]['dark_px'], axis=1)
                row['pred_disp_mean_px'] = float(disp.mean())
                row['pred_disp_max_px'] = float(disp.max())
                row['pred_disp_gt10_frac'] = float((disp > 10.0).mean())
                if compute_geometry:
                    mask = D.load_binary_mask(meta['filename'])
                    warped = D.warp_mask_to_crop(mask, meta['affine']) \
                        if mask is not None else None
                    contour_pts = _contour_points(warped)
                    geo, kp_mag, kp_resp = _geometry_row(
                        crops[i], aug_crops[i], meta['gt_crop'], contour_pts)
                    row.update(geo)
                    kp_shifts[option].append(kp_mag)
                    kp_resps[option].append(kp_resp)
                rows.append(row)
        if (start + n) % 128 == 0 or start + n == len(indices):
            print(f'P3 {tag}: {start + n}/{len(indices)} frames', flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(osp.join(outdir, f'per_frame_{tag}.csv'), index=False)
    option_labels = ['none'] + [f'opt{o}' for o in OPTIONS]
    summary = {
        'tag': tag,
        'condition': condition,
        'frames': int(len(indices)),
        'options': {},
    }
    base = frame[frame['option'] == 'none'].set_index('filename')
    for label in option_labels:
        sub = frame[frame['option'] == label]
        block = {
            'n': int(len(sub)),
            'er_mean': float(sub['er'].mean()),
            'er_median': float(sub['er'].median()),
            'er_p95': float(np.percentile(sub['er'], 95)),
            'et_norm_mean': float(sub['et_norm'].mean()),
            'epose_mean': float(sub['epose'].mean()),
            'fail30_count': int(sub['fail30'].astype(bool).sum()),
            'fail30_rate': float(sub['fail30'].astype(bool).mean()),
            'j6_count': int(sub['j6'].astype(bool).sum()),
            'j6_rate': float(sub['j6'].astype(bool).mean()),
            'pnp_fail_count': int(sub['pnp_fail'].astype(bool).sum()),
            'dark_mean_px': float(sub['dark_mean'].mean()),
            'n_dark_gt10_total': int(sub['n_dark_gt10'].sum()),
            'pred_disp_mean_px': float(sub['pred_disp_mean_px'].mean()),
            'pred_disp_mean_px_median': float(sub['pred_disp_mean_px'].median()),
            'pred_disp_mean_px_p95': float(
                np.percentile(sub['pred_disp_mean_px'], 95)),
            'pred_disp_max_px_mean': float(sub['pred_disp_max_px'].mean()),
            'pred_disp_gt10_frac': float(sub['pred_disp_gt10_frac'].mean()),
        }
        aligned = sub.set_index('filename').reindex(base.index)
        for event in ('j6', 'fail30'):
            old = base[event].astype(bool)
            new = aligned[event].astype(bool)
            block[f'new_{event}_vs_none'] = int((~old & new).sum())
            block[f'rescued_{event}_vs_none'] = int((old & ~new).sum())
        if compute_geometry and label != 'none' and int(label[3:]) in kp_shifts:
            opt = int(label[3:])
            geo_cols = [c for c in sub.columns
                        if c.startswith(('global_', 'kp_shift_', 'outline_'))]
            block['geometry'] = {
                c: {'mean': float(sub[c].mean()),
                    'median': float(sub[c].median()) if sub[c].notna().any()
                    else None,
                    'p95': _nan_pct(sub[c], 95)}
                for c in geo_cols
            }
            if kp_shifts[opt]:
                mags = np.stack(kp_shifts[opt], axis=0)
                resps = np.stack(kp_resps[opt], axis=0)
                per_kp = {}
                for k in range(11):
                    vals = np.where(resps[:, k] > 0.05, mags[:, k], np.nan)
                    finite = vals[np.isfinite(vals)]
                    per_kp[str(k)] = {
                        'median_shift_px': float(np.median(finite))
                        if finite.size else None,
                        'p95_shift_px': float(np.percentile(finite, 95))
                        if finite.size else None,
                        'gt8_px_frac': float(np.mean(finite > 8.0))
                        if finite.size else None,
                        'valid_response_frac': float(
                            np.mean(resps[:, k] > 0.05)),
                    }
                block['geometry_per_keypoint'] = per_kp
        summary['options'][label] = block
    return frame, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--arm', default='noflip_shift')
    parser.add_argument('--manifest',
                        default='results/diagnostics/nearside_stress/manifest.json')
    parser.add_argument('--clean-frames', type=int, default=512)
    parser.add_argument('--stress-frames', type=int, default=2048)
    parser.add_argument('--stress-condition', default='overexpose_shadow')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-frames', type=int, default=16)
    parser.add_argument('--load-workers', type=int, default=4)
    parser.add_argument('--stress-order', choices=('stress_then_cae', 'cae_then_stress'),
                        default='stress_then_cae')
    parser.add_argument('--skip-clean', action='store_true')
    parser.add_argument('--out', default='results/diagnostics/p3_deepaugment')
    args = parser.parse_args()

    outdir = D.ensure_dir(args.out)
    cfg, model, weight = D.load_model(args.seed, args.device, args.arm)
    split = D.load_split(cfg)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    all_indices, manifest = C.read_manifest_indices(args.manifest, None)
    clean_indices = all_indices[:min(args.clean_frames, len(all_indices))]
    stress_indices = all_indices[:min(args.stress_frames, len(all_indices))]
    cae_weight = D.resolve_path(cfg.AUGMENT.DEEPAUGMENT.WEIGHTS)
    augmentor = OnlineDeepAugmentor(
        str(cae_weight), prob=1.0, device=args.device,
        input_size=int(cfg.AUGMENT.DEEPAUGMENT.INPUT_SIZE),
        resample_prob=1.0, resample_scope='image',
        skip_global_flip=bool(cfg.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP),
        shift_only=bool(cfg.AUGMENT.DEEPAUGMENT.SHIFT_ONLY))
    payload = {
        'version': 'diag-p3-deepaugment-v1-20261217',
        'purpose': 'DeepAugment CAE latent-option geometry / prediction '
                   'pollution (diagnostic only, no training)',
        'seed': int(args.seed),
        'arm': args.arm,
        'weight': str(weight),
        'cae_weight': str(cae_weight),
        'cae_flags': {
            'skip_global_flip': bool(cfg.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP),
            'shift_only': bool(cfg.AUGMENT.DEEPAUGMENT.SHIFT_ONLY),
            'resample_scope': str(cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE),
            'resample_prob': float(cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_PROB),
            'prob': float(cfg.AUGMENT.DEEPAUGMENT.PROB),
        },
        'manifest': args.manifest,
        'options': list(OPTIONS),
        'patch_size_px': PATCH_SIZE,
        'stress_order': args.stress_order,
        'conditions_summary': {},
    }
    if not args.skip_clean:
        _, summary = run_condition(
            args, 'clean', 'clean', model, augmentor, cfg, split, camera, xyz,
            clean_indices, outdir, compute_geometry=True)
        payload['conditions_summary']['clean'] = summary
        print(f'P3 clean: none E_q {summary["options"]["none"]["er_mean"]:.4f} '
              f'F30 {summary["options"]["none"]["fail30_count"]} '
              f'J6 {summary["options"]["none"]["j6_count"]}', flush=True)
    _, summary = run_condition(
        args, args.stress_condition, 'stress', model, augmentor, cfg, split,
        camera, xyz, stress_indices, outdir, compute_geometry=False,
        cae_first=(args.stress_order == 'cae_then_stress'))
    payload['conditions_summary']['stress'] = summary
    print(f'P3 stress: none E_q {summary["options"]["none"]["er_mean"]:.4f} '
          f'F30 {summary["options"]["none"]["fail30_count"]} '
          f'J6 {summary["options"]["none"]["j6_count"]}', flush=True)
    D.write_json(osp.join(outdir, 'summary.json'), C.json_safe(payload))
    print(json.dumps(C.json_safe(payload), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
