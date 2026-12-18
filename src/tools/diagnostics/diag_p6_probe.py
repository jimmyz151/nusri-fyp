"""P6: per-layer keypoint decodability probe (frozen zznet_v1.1 backbone).

Diagnostic only.  Frozen zznet_v1.1 seed 2025 (`noflip_shift`) backbone, strict
spnv3 decode, synthetic train/validation only.  Six independent lightweight
probes read Block 2/4/6/8/10/12 outputs (before the final backbone LayerNorm)
and are trained with identical v1.1 train augmentation / crops for 30 epochs.
No reported model, protocol or main table is changed; no HIL/SHIRT is read.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import copy
import hashlib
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
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import maximum_filter

import _init_paths
import diag_lib as D
import diag_p_common as C
import diag_p81012_common as P
from config import cfg as base_cfg, update_config
from dataset import get_dataloader
from nets import build_spnv2
from nets.layers import LayerNorm2d
from nets.loss import build_loss
from utils.metrics import error_translation
from utils.utils import set_seeds_cudnn

LAYER_BLOCKS = (2, 4, 6, 8, 10, 12)
LAYER_NAMES = tuple(f'block{b}' for b in LAYER_BLOCKS)
NUM_KEYPOINTS = 11
PCK_TAUS = (5.0, 10.0, 20.0)
UNORDERED_TAU = 10.0
CANDIDATE_TAU = 10.0
NEAR_GAP = 0.02


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


class ProbeHead(nn.Module):
    """Identical lightweight probe: Input LayerNorm -> two Deconv/LN/GELU -> 1x1."""

    def __init__(self, in_channels=384, mid_channels=128,
                 num_keypoints=NUM_KEYPOINTS):
        super(ProbeHead, self).__init__()
        self.input_norm = nn.LayerNorm(in_channels)
        self.deconv1 = nn.ConvTranspose2d(
            in_channels, mid_channels, kernel_size=4, stride=2, padding=1,
            bias=False)
        self.norm1 = LayerNorm2d(mid_channels)
        self.act1 = nn.GELU()
        self.deconv2 = nn.ConvTranspose2d(
            mid_channels, mid_channels, kernel_size=4, stride=2, padding=1,
            bias=False)
        self.norm2 = LayerNorm2d(mid_channels)
        self.act2 = nn.GELU()
        self.head = nn.Conv2d(mid_channels, num_keypoints, kernel_size=1)

    def forward(self, x):
        # x: [B, C, H, W] (H=W=28)
        x = x.permute(0, 2, 3, 1)
        x = self.input_norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act1(self.norm1(self.deconv1(x)))
        x = self.act2(self.norm2(self.deconv2(x)))
        return self.head(x)


class FeatureCapturer:
    """Capture six block outputs from the frozen timm ViT backbone."""

    def __init__(self, backbone_module):
        self.captured = {}
        self.handles = []
        blocks = backbone_module.model.blocks
        for b in LAYER_BLOCKS:
            self.handles.append(
                blocks[b - 1].register_forward_hook(self._hook(b)))

    def _hook(self, block_index):
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            self.captured[block_index] = output
        return hook

    def clear(self):
        self.captured.clear()

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def maps(self, output, batch_size):
        """Return dict block -> [B, C, 28, 28] float tensor (detached)."""
        out = {}
        for b in LAYER_BLOCKS:
            tokens = self.captured[b]
            # timm ViT block output is [B, 1 + 14*14, C] with CLS first.
            tokens = tokens[:, 1:, :]
            h = w = int(round(np.sqrt(tokens.shape[1])))
            if h * w != tokens.shape[1]:
                raise ValueError(f'unexpected token count {tokens.shape[1]}')
            feat = tokens.reshape(batch_size, h, w, tokens.shape[-1])
            feat = feat.permute(0, 3, 1, 2).contiguous()
            out[f'block{b}'] = feat.detach()
        return out


@torch.no_grad()
def _backbone_maps(model, capturer, images, device, use_amp):
    capturer.clear()
    if use_amp:
        with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
            model.backbone(images.to(device, non_blocking=True))
    else:
        model.backbone(images.to(device, non_blocking=True))
    return capturer.maps(images, images.shape[0])


def _probe_state_equal(probes):
    ref = probes[0].state_dict()
    for p in probes[1:]:
        sd = p.state_dict()
        for k in ref:
            if not torch.equal(ref[k], sd[k]):
                return False
    return True


def _metrics_from_heatproof(hm, meta, camera, xyz, keypoints,
                            anchors_pose=True, compute_candidates=True):
    """Strict spnv3 decode of one [11,112,112] heatmap -> metrics dict."""
    dec = D.decode_heatmaps(hm)
    dark = np.asarray(dec['dark_px'], dtype=np.float64)
    peak = np.asarray(dec['peak_px'], dtype=np.float64)
    gt = np.asarray(meta['gt_crop'], dtype=np.float64)
    dark_err = np.linalg.norm(dark - gt, axis=1)
    peak_err = np.linalg.norm(peak - gt, axis=1)
    row = {
        'dark_mean': float(dark_err.mean()),
        'peak_mean': float(peak_err.mean()),
        'n_dark_gt10': int((dark_err > 10.0).sum()),
    }
    for t in PCK_TAUS:
        row[f'dark_pck_{int(t)}'] = float((dark_err <= t).mean())
    row['peak_pck_10'] = float((peak_err <= 10.0).mean())
    # Unordered PCK (Hungarian min-distance assignment, identity agnostic).
    dist = np.linalg.norm(dark[:, None, :] - gt[None, :, :], axis=2)
    r, c = linear_sum_assignment(dist)
    matched = dist[r, c]
    row['unordered_pck_10'] = float((matched <= UNORDERED_TAU).mean())
    row['identity_gap_10'] = float(row['dark_pck_10'] - row['unordered_pck_10'])
    # R@1@10 is exactly whether the argmax/raw peak is within 10 px.
    row['r_at_1_10'] = float((peak_err <= CANDIDATE_TAU).mean())
    row['r_at_3_10'] = float('nan')  # filled by vectorized batch helper

    q = t = None
    if anchors_pose:
        q, t, _ = D.solve_pose(dark, meta['affine'], camera, xyz)
    if q is None:
        row.update({'er': float('nan'), 'et_norm': float('nan'),
                    'epose': float('nan'), 'fail30': True, 'pnp_fail': True})
    else:
        er = D.angular_error(q, meta['q_gt'])
        t_gt = np.asarray(meta['t_gt'], dtype=np.float64)
        et = float(error_translation(t, t_gt) /
                   max(np.linalg.norm(t_gt), 1e-12))
        row.update({'er': float(er), 'et_norm': et,
                    'epose': float(np.deg2rad(er) + et),
                    'fail30': bool(er > 30.0), 'pnp_fail': False})
    return row, dark, dark_err, peak, peak_err


def _fast_candidate_r3_batch(hm_batch, metas, tau=CANDIDATE_TAU):
    """Vectorized top-3 local-peak recall@tau (own channel) for a batch.

    Equivalent in spirit to D.local_peaks (3x3 local maxima, >=0.1*channel max,
    top-3 by response) but evaluated with numpy maximum_filter + argpartition.
    Returns mean recall per frame over 11 keypoints.
    """
    hm = np.asarray(hm_batch, dtype=np.float32)
    bsz, n_k, h, w = hm.shape
    thr = np.maximum(1e-6, 0.10 * hm.max(axis=(2, 3), keepdims=True))
    dil = maximum_filter(hm, size=(1, 1, 3, 3), mode='nearest')
    mask = (hm >= dil - 1e-7) & (hm >= thr)
    vals = np.where(mask, hm, -1.0).reshape(bsz, n_k, -1)
    k = min(3, vals.shape[-1])
    idx = np.argpartition(vals, -k, axis=-1)[:, :, -k:]
    topv = np.take_along_axis(vals, idx, axis=-1)
    coords = np.stack((idx % w, idx // w), axis=-1).astype(np.float64)
    px = D.heatmap_to_input_pixel(coords, P.INPUT_SIZE, P.HEATMAP_SIZE, True)
    gt = np.stack([m['gt_crop'] for m in metas], axis=0).astype(np.float64)
    d = np.linalg.norm(px - gt[:, :, None, :], axis=-1)
    valid = (topv >= 0.0) & np.isfinite(d)
    r3 = np.any(valid & (d <= float(tau)), axis=-1)  # [B,K]
    return r3.mean(axis=1)


def _oracle_from_predictions(pred_dark, errors, gt, metas, camera, xyz,
                             keypoints):
    """GT-assisted per-point best-layer oracle (diagnostic only)."""
    n_frames, n_layers = errors.shape[0], errors.shape[1]
    # pred_dark: [N, L, 11, 2]; errors: [N, L, 11]
    best_layer = np.argmin(errors, axis=1)  # [N,11]
    sel = np.empty((n_frames, NUM_KEYPOINTS, 2), dtype=np.float64)
    sel_err = np.empty((n_frames, NUM_KEYPOINTS), dtype=np.float64)
    for f in range(n_frames):
        for k in range(NUM_KEYPOINTS):
            l = int(best_layer[f, k])
            sel[f, k] = pred_dark[f, l, k]
            sel_err[f, k] = errors[f, l, k]
    qs = []
    fail30 = 0
    er_list = []
    et_list = []
    for f in range(n_frames):
        q, t, _ = D.solve_pose(sel[f], metas[f]['affine'], camera, xyz)
        if q is None:
            fail30 += 1
            er_list.append(float('nan'))
            et_list.append(float('nan'))
            continue
        er = D.angular_error(q, metas[f]['q_gt'])
        t_gt = np.asarray(metas[f]['t_gt'], dtype=np.float64)
        et = float(error_translation(t, t_gt) /
                   max(np.linalg.norm(t_gt), 1e-12))
        fail30 += int(er > 30.0)
        er_list.append(float(er))
        et_list.append(float(et))
    er_arr = np.asarray(er_list, dtype=np.float64)
    et_arr = np.asarray(et_list, dtype=np.float64)
    epose_arr = np.deg2rad(er_arr) + et_arr
    usage = np.bincount(best_layer.ravel(), minlength=n_layers).tolist()
    out = {
        'frames': int(n_frames),
        'oracle_dark_pck_5': float(np.mean(sel_err <= 5.0)),
        'oracle_dark_pck_10': float(np.mean(sel_err <= 10.0)),
        'oracle_dark_pck_20': float(np.mean(sel_err <= 20.0)),
        'oracle_dark_mean': float(np.mean(sel_err)),
        'oracle_er_mean': float(np.nanmean(er_arr)),
        'oracle_et_norm_mean': float(np.nanmean(et_arr)),
        'oracle_epose_mean': float(np.nanmean(epose_arr)),
        'oracle_fail30': int(fail30),
        'oracle_layer_usage_points': usage,
        'oracle_layer_usage_share': [u / max(float(sel_err.size), 1.0)
                                      for u in usage],
        'note': 'GT-assisted per-point best layer selection; diagnostic only, '
                'not a model result; uses standard decode and EPnP.',
    }
    return out


def _overlap_tables(errors, layer_names, threshold=10.0):
    """Pairwise co-failure / complementarity across layers."""
    # errors: [N, L, 11]
    bad = errors > threshold
    n_layers = errors.shape[1]
    rows = []
    for i in range(n_layers):
        for j in range(n_layers):
            a = bad[:, i, :].ravel()
            b = bad[:, j, :].ravel()
            union = int((a | b).sum())
            both = int((a & b).sum())
            rows.append({
                'layer_a': layer_names[i], 'layer_b': layer_names[j],
                'points': int(a.size),
                'bad_a': int(a.sum()), 'bad_b': int(b.sum()),
                'both_bad': both, 'either_bad': union,
                'jaccard_bad': float(both / union) if union else 0.0,
                'cofail_rate_of_a': float(both / max(int(a.sum()), 1)),
                'cofail_rate_of_b': float(both / max(int(b.sum()), 1)),
            })
    return pd.DataFrame(rows)


def _summarize_eval(rows):
    frame = pd.DataFrame(rows)
    keys = ('dark_mean', 'peak_mean', 'dark_pck_5', 'dark_pck_10',
            'dark_pck_20', 'peak_pck_10', 'unordered_pck_10',
            'identity_gap_10', 'r_at_1_10', 'r_at_3_10',
            'er', 'et_norm', 'epose')

    def block_for(sub):
        block = {'frames': int(len(sub))}
        for k in keys:
            v = sub[k].to_numpy(dtype=np.float64)
            v = v[np.isfinite(v)]
            block[k + '_mean'] = float(v.mean()) if v.size else None
            block[k + '_median'] = float(np.median(v)) if v.size else None
        block['fail30_count'] = int(sub['fail30'].sum())
        block['j6_count'] = int(sub['j6'].sum())
        block['pnp_fail_count'] = int(sub['pnp_fail'].sum())
        return block

    out = {'frames': int(len(frame)), 'conditions': {}}
    for cond, csub in frame.groupby('condition'):
        cblock = {'frames': int(len(csub)), 'layers': {}}
        for layer, sub in csub.groupby('layer'):
            cblock['layers'][str(layer)] = block_for(sub)
        out['conditions'][str(cond)] = cblock
    return out


# Per-layer maps in one place.
LAYER_BLOCK_INDEX = {f'block{b}': b for b in LAYER_BLOCKS}


def _eval_one_corpus(probes, model, capturer, cfg, split, camera, xyz,
                     device, args, indices, condition, crops_override=None,
                     metas_override=None, compute_candidates=True,
                     anchors_pose_capture=True):
    """Evaluate six probes and return rows, pred arrays, errors."""
    rows = []
    pred_chunks = []
    err_chunks = []
    peak_err_chunks = []
    metas_all = []
    batch = args.eval_batch_size
    for start in range(0, len(indices), batch):
        chunk = indices[start:start + batch]
        if condition == 'clean' and crops_override is None:
            crops, metas = P.load_clean_batch(
                cfg, split, camera, xyz, chunk, workers=args.load_workers)
        elif condition == 'clean' and crops_override is not None:
            crops = [crops_override[start + k] for k in range(len(chunk))]
            metas = [metas_override[start + k] for k in range(len(chunk))]
        else:
            crops, metas = P.load_condition_batch(
                cfg, split, camera, xyz, chunk, condition,
                align_to_clean=False, workers=args.load_workers)
        images = D.normalize_crops(crops, device)
        caps = _backbone_maps(model, capturer, images, device,
                              use_amp=False)
        bsz = len(chunk)
        cond_pred = {layer: np.empty((bsz, NUM_KEYPOINTS, 2), dtype=np.float32)
                     for layer in LAYER_NAMES}
        cond_err = {layer: np.empty((bsz, NUM_KEYPOINTS), dtype=np.float32)
                    for layer in LAYER_NAMES}
        cond_peak = {layer: np.empty((bsz, NUM_KEYPOINTS, 2), dtype=np.float32)
                     for layer in LAYER_NAMES}
        cond_perr = {layer: np.empty((bsz, NUM_KEYPOINTS), dtype=np.float32)
                     for layer in LAYER_NAMES}
        for li, layer in enumerate(LAYER_NAMES):
            feat = caps[layer]
            with torch.no_grad():
                hm_batch = probes[li](feat).detach().float().cpu().numpy()
            r3_arr = (_fast_candidate_r3_batch(hm_batch, metas)
                      if compute_candidates else None)
            for b in range(bsz):
                meta = metas[b]
                row, dark, derr, peak, perr = _metrics_from_heatproof(
                    hm_batch[b], meta, camera, xyz, None,
                    anchors_pose=anchors_pose_capture,
                    compute_candidates=compute_candidates)
                if compute_candidates:
                    row['r_at_3_10'] = float(r3_arr[b])
                row.update({
                    'condition': condition, 'layer': layer,
                    'filename': meta['filename'],
                    'frame_idx': int(chunk[b]),
                    'j6': bool(row['n_dark_gt10'] >= 6),
                })
                rows.append(row)
                cond_pred[layer][b] = dark.astype(np.float32)
                cond_err[layer][b] = derr.astype(np.float32)
                cond_peak[layer][b] = peak.astype(np.float32)
                cond_perr[layer][b] = perr.astype(np.float32)
        pred_chunks.append(np.stack([cond_pred[l] for l in LAYER_NAMES], axis=1))
        err_chunks.append(np.stack([cond_err[l] for l in LAYER_NAMES], axis=1))
        peak_err_chunks.append(np.stack([cond_perr[l] for l in LAYER_NAMES], axis=1))
        metas_all.extend(metas)
        del caps, images
        if start == 0 or (start // batch) % 25 == 0:
            print(f'  eval {condition} {start + bsz}/{len(indices)}', flush=True)
    # stack layers: [N, L, 11, 2], [N, L, 11]
    pred = np.concatenate(pred_chunks, axis=0)
    err = np.concatenate(err_chunks, axis=0)
    peak_err = np.concatenate(peak_err_chunks, axis=0)
    return rows, pred, err, peak_err, metas_all


def evaluate_and_save(probes, model, capturer, cfg, split, camera, xyz,
                      out, device, args, fixed_indices, fixed_crops, fixed_metas):
    """Full clean + fixed 512 x 9 stress evaluation, oracle, overlap."""
    # clean full
    all_indices = list(range(len(split)))
    if int(getattr(args, 'eval_clean_limit', 0)) > 0:
        all_indices = all_indices[:int(args.eval_clean_limit)]
    print(f'final eval clean full: {len(all_indices)} frames', flush=True)
    rows, pred, err, peak_err, metas = _eval_one_corpus(
        probes, model, capturer, cfg, split, camera, xyz, device, args,
        all_indices, 'clean', compute_candidates=bool(getattr(args, 'full_candidates', False)))
    frame_df = pd.DataFrame(rows)
    frame_df.to_csv(out / 'per_frame_clean_full.csv', index=False)
    summary_clean = _summarize_eval(rows)
    oracle_clean = _oracle_from_predictions(
        pred, err, [m['gt_crop'] for m in metas], metas, camera, xyz, None)
    overlap_clean = _overlap_tables(err, LAYER_NAMES, 10.0)
    overlap_clean.to_csv(out / 'layer_error_overlap_clean_full.csv', index=False)
    # save compact prediction/error arrays for audit
    np.savez_compressed(
        str(out / 'predictions_clean_full.npz'),
        filename=np.asarray([m['filename'] for m in metas]),
        pred_dark=pred.astype(np.float32),
        dark_err=err.astype(np.float32),
        layers=np.asarray(LAYER_NAMES))

    # stress fixed 512 x 9 conditions
    stress_rows = []
    stress_pred = {}
    stress_err = {}
    stress_metas = {}
    stress_overlaps = {}
    stress_oracles = {}
    groups = None
    for cond in P.ALL_CONDITIONS:
        print(f'final eval stress {cond}: {len(fixed_indices)} frames', flush=True)
        rows_c, pred_c, err_c, _, metas_c = _eval_one_corpus(
            probes, model, capturer, cfg, split, camera, xyz, device, args,
            fixed_indices, cond, crops_override=fixed_crops,
            metas_override=fixed_metas, compute_candidates=True)
        stress_rows.extend(rows_c)
        stress_pred[cond] = pred_c
        stress_err[cond] = err_c
        stress_metas[cond] = metas_c
        stress_overlaps[cond] = _overlap_tables(err_c, LAYER_NAMES, 10.0)
        stress_overlaps[cond].to_csv(
            out / f'layer_error_overlap_stress_{cond}.csv', index=False)
        stress_oracles[cond] = _oracle_from_predictions(
            pred_c, err_c, [m['gt_crop'] for m in metas_c], metas_c,
            camera, xyz, None)
    stress_df = pd.DataFrame(stress_rows)
    stress_df.to_csv(out / 'per_frame_stress512.csv', index=False)
    summary_stress = _summarize_eval(stress_rows)
    np.savez_compressed(
        str(out / 'predictions_stress512.npz'),
        filename=np.asarray([m['filename'] for m in stress_metas['clean']]),
        **{f'{c}__pred_dark': stress_pred[c].astype(np.float32)
           for c in P.ALL_CONDITIONS},
        **{f'{c}__dark_err': stress_err[c].astype(np.float32)
           for c in P.ALL_CONDITIONS})
    # clean vs stress delta per layer quick summary file
    delta_rows = []
    clean_cond = summary_stress['conditions'].get('clean', {})
    for cond in P.ALL_CONDITIONS:
        if cond == 'clean':
            continue
        row = {'condition': cond}
        for layer in LAYER_NAMES:
            sub_c = stress_df[(stress_df.condition == cond) &
                              (stress_df.layer == layer)]
            sub_b = stress_df[(stress_df.condition == 'clean') &
                              (stress_df.layer == layer)]
            row[f'{layer}_delta_dark_mean'] = float(
                sub_c['dark_mean'].mean() - sub_b['dark_mean'].mean())
            row[f'{layer}_delta_er_mean'] = float(
                np.nanmean(sub_c['er'].to_numpy(dtype=np.float64)) -
                np.nanmean(sub_b['er'].to_numpy(dtype=np.float64)))
        delta_rows.append(row)
    pd.DataFrame(delta_rows).to_csv(out / 'stress_minus_clean.csv', index=False)
    return {
        'clean_full': summary_clean,
        'oracle_clean_full': oracle_clean,
        'stress512': summary_stress,
        'oracle_stress512': stress_oracles,
        'overlap_clean_full_path': str(out / 'layer_error_overlap_clean_full.csv'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='results/diagnostics/p6_probe')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--load-workers', type=int, default=8)
    parser.add_argument('--eval-batch-size', type=int, default=32)
    parser.add_argument('--limit-train-batches', type=int, default=0)
    parser.add_argument('--train-subset', type=int, default=0,
                        help='optional cap on train dataset length for smoke')
    parser.add_argument('--val-subset', type=int, default=512,
                        help='fixed clean validation frames for convergence')
    parser.add_argument('--eval-clean-limit', type=int, default=0)
    parser.add_argument('--full-candidates', action='store_true')
    parser.add_argument('--skip-train', action='store_true',
                        help='evaluate saved probes without training')
    parser.add_argument('--skip-final-eval', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    if args.smoke:
        if args.out == 'results/diagnostics/p6_probe':
            args.out = 'results/diagnostics/p6_probe_smoke'
        args.epochs = 2
        args.limit_train_batches = 4
        args.val_subset = 16
        args.batch_size = 8
        args.eval_batch_size = 8
        args.workers = 2
        args.load_workers = 2
        args.eval_clean_limit = 64

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and not args.overwrite and (out / 'summary.json').exists():
        raise FileExistsError(f'{out} already has summary.json')
    cv2.setNumThreads(1)
    device = torch.device(args.device)

    cfg = D.load_config(P.SEED, P.ARM)
    cfg.defrost()
    cfg.TRAIN.IMAGES_PER_GPU = int(args.batch_size)
    cfg.TRAIN.WORKERS = int(args.workers)
    cfg.TRAIN.AUGMENT_WORKERS = int(args.workers)
    cfg.freeze()
    # seed exactly like v1.1 config seed
    set_seeds_cudnn(cfg, seed=cfg.SEED)
    torch.cuda.set_device(device)

    split = D.load_split(cfg)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)

    # Freeze the full model and load its exact v1.1 weights.
    cfg_model, model, weight = D.load_model(P.SEED, args.device, P.ARM)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.backbone.eval()
    capturer = FeatureCapturer(model.backbone)

    # Six identical probes, independent copies and optimizers.
    base_probe = ProbeHead()
    probes = [copy.deepcopy(base_probe).to(device) for _ in range(len(LAYER_NAMES))]
    assert _probe_state_equal(probes)
    optimizers = []
    for p in probes:
        opt = torch.optim.AdamW(
            p.parameters(), lr=float(cfg.TRAIN.LR),
            betas=(float(cfg.TRAIN.GAMMA1), float(cfg.TRAIN.GAMMA2)),
            weight_decay=float(cfg.TRAIN.WD),
            eps=float(cfg.TRAIN.ADAM_EPS)
            if cfg.TRAIN.ADAM_EPS is not None else 1e-4)
        optimizers.append(opt)
    criterion = build_loss('mse')
    summary_cfg = {
        'version': 'p6-probe-v1-20261218',
        'diagnostic_only': True,
        'model_seed': P.SEED, 'arm': P.ARM,
        'model_weight': str(Path(weight).relative_to(D.repo_root()))
        if str(weight).startswith(str(D.repo_root())) else str(weight),
        'model_weight_sha256': _sha256(str(weight)),
        'backbone_frozen': True,
        'layers': list(LAYER_NAMES),
        'layer_extraction': 'timm ViT block 2/4/6/8/10/12 direct outputs, '
                            'CLS dropped, 28x28x384; Block 12 before final LN',
        'probe_architecture': 'Input LayerNorm(384) -> Deconv(384->128,k4,s2,p1,'
                              'bias=False)+LayerNorm2d+GELU -> Deconv(128->128,k4,'
                              's2,p1,bias=False)+LayerNorm2d+GELU -> Conv2d(128->11,1)',
        'probe_init': 'shared initial copy; PyTorch default init; identical across layers',
        'probe_param_count': int(sum(p.numel() for p in probes[0].parameters())),
        'training': {
            'epochs': int(args.epochs),
            'batch_size': int(args.batch_size),
            'optimizer': 'AdamW',
            'lr': float(cfg.TRAIN.LR),
            'weight_decay': float(cfg.TRAIN.WD),
            'schedule': 'cosine + 1-epoch linear warmup (same as v1.1)',
            'amp_dtype': 'bf16' if cfg.TRAIN.AMP_DTYPE == 'bf16' else str(cfg.TRAIN.AMP_DTYPE),
            'augmentation': 'identical v1.1 training pipeline: K 1.0-1.5 + '
                            'jitter 10% + RC_mix + DeepAugment v1.1 + online '
                            'style + 5-of-10 pixel ops + ImageNet normalization',
            'shared_data_and_forward': True,
            'cross_probe_fusion': False,
            'cross_probe_grad': False,
            'epoch_selection': 'fixed epoch 30; no validation-based layer/epoch selection',
            'train_frames': int(len(split)) if False else None,
        },
        'decode': 'strict spnv3: GT RoI x1.2, 448 input, 11 points, UDP/DARK, '
                  'plain EPnP, no filtering/rejection/RANSAC; synthetic raw errors',
        'notes': [
            'GT-assisted per-point best-layer oracle is diagnostic only and is '
            'not a model result.',
            'Train/validation splitation uses synthetic data only; no HIL/SHIRT.',
            'Clean full validation is 11,994 frames; stress is the existing '
            'fixed 512-frame synthetic subset with all 9 diag_lib conditions.',
            'Convergence curve validates on a fixed clean validation subset each epoch.',
            'R@1/R@3 candidate peaks are evaluated on the fixed 512-frame stress '
            'set (all 9 conditions); clean full reports PCK/pose/J6. R@3 uses '
            'vectorized 3x3 local-maxima top-3 with the 0.1 relative threshold.',
        ],
    }
    # ensure train_frames recorded
    train_loader = get_dataloader(cfg, split='train', load_labels=True)
    train_len = len(train_loader.dataset)
    if args.train_subset:
        # only for smoke; build a Subset before augmentation? Keep loader size
        pass
    summary_cfg['training']['train_frames'] = int(train_len)

    # Fixed convergence validation crops (clean 512 or smoke 16).
    val_indices = list(range(len(split)))
    manifest = json.load(open('results/diagnostics/stress/manifest.json'))
    stress_indices = list(manifest['selection']['indices'])
    if args.smoke:
        stress_indices = stress_indices[:args.val_subset]
        fixed_indices = stress_indices
    else:
        fixed_indices = stress_indices
    # Precompute clean crops for convergence subset (first val_subset from
    # stress manifest if full; for smoke a tiny subset).
    conv_indices = fixed_indices[:int(args.val_subset)]
    conv_crops, conv_metas = P.load_condition_batch(
        cfg, split, camera, xyz, conv_indices, 'clean',
        align_to_clean=False, workers=args.load_workers)
    print(f'prepared convergence subset {len(conv_crops)} frames', flush=True)

    # Style-first v1.1 training pipeline, exactly as train.py.
    from utils.style_augment import OnlineStyleAugmentor
    from utils.deepaugment import OnlineDeepAugmentor
    from utils.style_pipeline import StyleBeforeAugment
    style_augmentor = None
    deepaugment = None
    if cfg.AUGMENT.ONLINE_TEXTURE:
        style_augmentor = OnlineStyleAugmentor(
            cfg.AUGMENT.RANDOM_TEXTURE.ALPHA, device)
    if cfg.AUGMENT.DEEPAUGMENT.ENABLE:
        deepaugment = OnlineDeepAugmentor(
            cfg.AUGMENT.DEEPAUGMENT.WEIGHTS,
            prob=1.0, device=device,
            input_size=cfg.AUGMENT.DEEPAUGMENT.INPUT_SIZE,
            resample_prob=cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_PROB,
            resample_scope=cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE,
            skip_global_flip=cfg.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP,
            shift_only=cfg.AUGMENT.DEEPAUGMENT.SHIFT_ONLY)
    style_before = style_augmentor is not None and \
        cfg.AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT
    style_pipeline = StyleBeforeAugment(
        cfg,
        style_augmentor if style_before else None,
        deepaugment,
        workers=cfg.TRAIN.AUGMENT_WORKERS,
        prefetch=cfg.TRAIN.AUGMENT_PREFETCH,
        device=device,
        seed=cfg.SEED)
    train_loader_wrapped = style_pipeline.wrap(train_loader)
    if style_before:
        style_augmentor = None
    print(f'style pipeline ready: train_frames={train_len} '
          f'batches={len(train_loader_wrapped)}', flush=True)

    amp_enabled = bool(cfg.FP16 and cfg.CUDA and torch.cuda.is_available())
    amp_dtype = torch.bfloat16 if cfg.TRAIN.AMP_DTYPE == 'bf16' else torch.float16
    warmup_iters = 0
    if cfg.TRAIN.SCHEDULER == 'cosine' and cfg.TRAIN.WARMUP_EPOCHS > 0:
        warmup_iters = int(cfg.TRAIN.WARMUP_EPOCHS) * max(1, len(train_loader_wrapped))

    start_epoch = 0
    conv_path = out / 'convergence.csv'
    ckpt_path = out / 'checkpoint.pt'
    if (args.resume or args.skip_train) and ckpt_path.exists():
        state = torch.load(str(ckpt_path), map_location='cpu')
        for p, sd in zip(probes, state['probes']):
            p.load_state_dict(sd)
        for opt, sd in zip(optimizers, state['optimizers']):
            opt.load_state_dict(sd)
        start_epoch = int(state.get('epoch', 0))
        if args.skip_train:
            start_epoch = 0
            if conv_path.exists():
                pass
        print(f'resumed probes from epoch {start_epoch}', flush=True)
    elif args.skip_train:
        raise FileNotFoundError(f'no checkpoint at {ckpt_path}')

    if not args.skip_train:
        # overwrite convergence on fresh run
        if start_epoch == 0 and conv_path.exists() and not args.resume:
            conv_path.unlink()
        for epoch in range(start_epoch, int(args.epochs)):
            t_epoch = time.time()
            # set lr: cosine + linear warmup in first epoch, same formula as v1.1
            progress = max(0.0, (epoch - int(cfg.TRAIN.WARMUP_EPOCHS)) /
                           max(1, int(args.epochs) - int(cfg.TRAIN.WARMUP_EPOCHS)))
            if epoch < int(cfg.TRAIN.WARMUP_EPOCHS):
                lr = float(cfg.TRAIN.LR)
            else:
                lr = float(cfg.TRAIN.LR) * 0.5 * (1.0 + np.cos(np.pi * progress))
            for opt in optimizers:
                for group in opt.param_groups:
                    group['lr'] = lr
            loss_sums = [0.0] * len(probes)
            n_batches = 0
            for idx, (images, targets) in enumerate(train_loader_wrapped):
                if args.limit_train_batches and idx >= args.limit_train_batches:
                    break
                # per-iteration warmup in epoch 0
                if warmup_iters > 0 and epoch * max(1, len(train_loader_wrapped)) + idx < warmup_iters:
                    factor = (epoch * max(1, len(train_loader_wrapped)) + idx + 1) / warmup_iters
                    cur_lr = float(cfg.TRAIN.LR) * factor
                    for opt in optimizers:
                        for group in opt.param_groups:
                            group['lr'] = cur_lr
                target = targets['heatmap'].to(device, non_blocking=True)
                images = images.to(device, non_blocking=True)
                caps = _backbone_maps(model, capturer, images, device,
                                      use_amp=amp_enabled)
                for li, layer in enumerate(LAYER_NAMES):
                    p = probes[li]
                    opt = optimizers[li]
                    opt.zero_grad(set_to_none=True)
                    feat = caps[layer]
                    if amp_enabled:
                        with torch.amp.autocast('cuda', enabled=amp_enabled,
                                                dtype=amp_dtype):
                            hm = p(feat)
                            loss = criterion(hm, target)
                    else:
                        hm = p(feat)
                        loss = criterion(hm, target)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        p.parameters(), float(cfg.TRAIN.CLIP_GRAD_NORM))
                    opt.step()
                    loss_sums[li] += float(loss.detach().item())
                n_batches += 1
                if idx % 10 == 0 or args.limit_train_batches:
                    print(f'epoch {epoch + 1}/{args.epochs} batch {idx + 1} '
                          f'loss ' + ' '.join(f'{v:.4f}' for v in
                                              [loss_sums[j] / max(n_batches, 1)
                                               for j in range(len(probes))]),
                          flush=True)
            train_losses = [v / max(n_batches, 1) for v in loss_sums]
            # Lightweight fixed-subset validation every epoch for convergence.
            conv_rows = []
            with torch.no_grad():
                for start in range(0, len(conv_crops), args.eval_batch_size):
                    chunk_crops = conv_crops[start:start + args.eval_batch_size]
                    chunk_metas = conv_metas[start:start + args.eval_batch_size]
                    images = D.normalize_crops(chunk_crops, device)
                    caps = _backbone_maps(model, capturer, images, device,
                                          use_amp=False)
                    for li, layer in enumerate(LAYER_NAMES):
                        hm_batch = probes[li](caps[layer]).detach().float().cpu().numpy()
                        for b, meta in enumerate(chunk_metas):
                            row, _, _, _, _ = _metrics_from_heatproof(
                                hm_batch[b], meta, camera, xyz, None,
                                compute_candidates=False)
                            conv_rows.append({
                                'epoch': epoch + 1, 'layer': layer,
                                'filename': meta['filename'],
                                'dark_mean': row['dark_mean'],
                                'dark_pck_10': row['dark_pck_10'],
                                'er': row['er'], 'fail30': row['fail30'],
                            })
            conv_df = pd.DataFrame(conv_rows)
            conv_summary = conv_df.groupby('layer').agg(
                frames=('dark_mean', 'size'),
                dark_mean=('dark_mean', 'mean'),
                dark_pck_10=('dark_pck_10', 'mean'),
                er_mean=('er', lambda s: float(np.nanmean(s))),
                fail30=('fail30', 'sum'),
            ).reset_index()
            conv_summary['train_loss'] = [
                train_losses[LAYER_NAMES.index(x)]
                for x in conv_summary['layer']]
            conv_summary['lr'] = lr
            conv_summary['epoch'] = epoch + 1
            if conv_path.exists():
                conv_summary.to_csv(conv_path, mode='a', header=False, index=False)
            else:
                conv_summary.to_csv(conv_path, index=False)
            # save latest checkpoint every epoch
            torch.save({
                'epoch': epoch + 1,
                'probes': [p.state_dict() for p in probes],
                'optimizers': [o.state_dict() for o in optimizers],
                'layers': list(LAYER_NAMES),
            }, str(ckpt_path))
            print(f'epoch {epoch + 1} done in {time.time() - t_epoch:.1f}s: '
                  + ' | '.join(
                      f'{conv_summary.loc[conv_summary.layer == lay, "dark_pck_10"].values[0]:.4f}'
                      for lay in LAYER_NAMES), flush=True)

    # Save final probe state dicts independently
    probes_dir = out / 'probes'
    probes_dir.mkdir(exist_ok=True)
    for li, layer in enumerate(LAYER_NAMES):
        torch.save(probes[li].state_dict(), str(probes_dir / f'probe_{layer}.pt'))
    # Evaluate final clean + stress
    if args.skip_final_eval:
        eval_summary = {'skipped': True, 'clean_full': {'conditions': {'clean': {'layers': {}}}},
                        'oracle_clean_full': {}, 'stress512': {'conditions': {}},
                        'oracle_stress512': {}}
    else:
        eval_summary = evaluate_and_save(
            probes, model, capturer, cfg, split, camera, xyz, out, device, args,
            fixed_indices, None, None)
    # convergence diagnostics: last vs previous epochs
    conv_diag = {}
    if conv_path.exists():
        cdf = pd.read_csv(conv_path)
        for layer in LAYER_NAMES:
            sub = cdf[cdf.layer == layer].sort_values('epoch')
            if len(sub):
                last = sub.iloc[-1]
                prev = sub.iloc[max(0, len(sub) - 2)]
                first = sub.iloc[0]
                conv_diag[layer] = {
                    'epochs': int(len(sub)),
                    'train_loss_first': float(first['train_loss']),
                    'train_loss_last': float(last['train_loss']),
                    'train_loss_last_change': float(last['train_loss'] - prev['train_loss']),
                    'val_dark_pck10_first': float(first['dark_pck_10']),
                    'val_dark_pck10_last': float(last['dark_pck_10']),
                    'val_dark_pck10_last_change': float(last['dark_pck_10'] - prev['dark_pck_10']),
                    'val_dark_mean_last': float(last['dark_mean']),
                    'val_er_mean_last': float(last['er_mean']),
                }
    summary = dict(summary_cfg)
    summary['convergence_diagnostics'] = conv_diag
    summary['final'] = eval_summary
    summary['artifacts'] = {
        'checkpoint': str(ckpt_path),
        'convergence_csv': str(conv_path),
        'probe_dir': str(probes_dir),
        'per_frame_clean_full': str(out / 'per_frame_clean_full.csv'),
        'per_frame_stress512': str(out / 'per_frame_stress512.csv'),
        'predictions_clean_full_npz': str(out / 'predictions_clean_full.npz'),
        'predictions_stress512_npz': str(out / 'predictions_stress512.npz'),
    }
    D.write_json(out / 'summary.json', P.json_safe(summary))
    style_pipeline.close()
    capturer.close()
    print(json.dumps({
        'out': str(out),
        'done': True,
        'clean_layers': {
            layer: {k: round(v, 4) if isinstance(v, float) else v
                    for k, v in blk.items() if k in (
                        'dark_pck_10_mean', 'er_mean', 'fail30_count',
                        'unordered_pck_10_mean', 'identity_gap_10_mean')}
            for layer, blk in eval_summary['clean_full']['conditions']['clean'][
                'layers'].items()
        },
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
