"""P12: per-layer feature stability diagnostic (frozen zznet_v1.1).

Fixed 512-frame synthetic stress subset, paired clean vs each existing fixed
perturbation condition.  Features: Patch Embedding, Block 2/4/6/8/10/12,
Backbone Final LayerNorm, and both ViTPose Head Deconv stages.  Geometry-changing
conditions (box shift/scale) are spatially warped to the clean crop geometry
before feature extraction.  Identity separability is evaluated with cross-frame
leave-one-frame-out prototypes, position-only baselines, spatial/shared-patch
controls and cross-fitted position residualisation.

Diagnostic only: no training, no HIL, no model/protocol change.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os.path as osp
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import _init_paths
import diag_lib as D
import diag_p_common as C
import diag_p81012_common as P
from utils.metrics import error_translation

LAYER_NAMES = ['patch_embed', 'block2', 'block4', 'block6', 'block8',
               'block10', 'block12', 'final_ln', 'deconv1', 'deconv2']
VIT_NAMES = LAYER_NAMES[:8]
DECONV_NAMES = LAYER_NAMES[8:]
LAYER_DIM = {n: (128 if n in DECONV_NAMES else 384) for n in LAYER_NAMES}
POS_PCS = 32
RIDGE = 1.0e-2
FOLDS = 5
PATCH_PX = 16.0


def register_hooks(model):
    caps = {}
    handles = []

    def capture(name):
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            caps[name] = output
        return hook

    handles.append(model.backbone.model.patch_embed.register_forward_hook(
        capture('patch_embed')))
    for b in (2, 4, 6, 8, 10, 12):
        handles.append(model.backbone.model.blocks[b - 1].register_forward_hook(
            capture(f'block{b}')))
    handles.append(model.backbone.model.norm.register_forward_hook(
        capture('final_ln')))
    handles.append(model.heads[0].act1.register_forward_hook(capture('deconv1')))
    handles.append(model.heads[0].act2.register_forward_hook(capture('deconv2')))
    return caps, handles


def to_map(layer, arr, num_prefix=1):
    """[B,...] captured array -> [B,C,H,W] feature map."""
    arr = np.asarray(arr)
    if layer == 'patch_embed':
        # timm dynamic PatchEmbed returns [B,H,W,C]
        if arr.ndim == 4 and arr.shape[-1] == LAYER_DIM[layer]:
            return np.transpose(arr, (0, 3, 1, 2))
        # fallback token layout
        b, n, c = arr.shape
        h = w = int(round(np.sqrt(n)))
        return arr.transpose(0, 2, 1).reshape(b, c, h, w)
    if layer in VIT_NAMES:
        b, n, c = arr.shape
        if n > 1:
            arr = arr[:, num_prefix:, :]
        h = w = int(round(np.sqrt(arr.shape[1])))
        return arr.reshape(b, h, w, c).transpose(0, 3, 1, 2)
    return arr


def sample_keypoint_features(fmap, gt_crop):
    """Nearest spatial-cell feature at each GT crop keypoint."""
    fmap = np.asarray(fmap, dtype=np.float32)
    gt_crop = np.asarray(gt_crop, dtype=np.float64)
    b, c, h, w = fmap.shape
    ix = np.floor(gt_crop[:, :, 0] * w / P.INPUT_SIZE[0]).astype(np.int64)
    iy = np.floor(gt_crop[:, :, 1] * h / P.INPUT_SIZE[1]).astype(np.int64)
    ix = np.clip(ix, 0, w - 1)
    iy = np.clip(iy, 0, h - 1)
    fn = fmap.transpose(0, 2, 3, 1)  # B,H,W,C
    bi = np.arange(b)[:, None]
    return fn[bi, iy, ix, :].astype(np.float32)


def _sample_pos_embed(pos_grid, gt_crop):
    """Bilinear sample of the 14x14 model position grid at clean GT locations."""
    grid = np.asarray(pos_grid, dtype=np.float64)
    if grid.ndim == 4:
        grid = grid.reshape(grid.shape[0], grid.shape[1], grid.shape[2], grid.shape[3])
    if grid.ndim == 3 and grid.shape[0] == 1:
        n = int(round(np.sqrt(grid.shape[1])))
        grid = grid.reshape(n, n, grid.shape[2])
    else:
        n = int(round(np.sqrt(grid.shape[0])))
        grid = grid.reshape(n, n, grid.shape[-1])
    h, w, c = grid.shape
    gt = np.asarray(gt_crop, dtype=np.float64)
    u = gt[:, :, 0] / P.INPUT_SIZE[0] * w - 0.5
    v = gt[:, :, 1] / P.INPUT_SIZE[1] * h - 0.5
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    wx = u - x0
    wy = v - y0
    x0 = np.clip(x0, 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    out = (grid[y0, x0, :] * (1.0 - wx)[..., None] * (1.0 - wy)[..., None]
           + grid[y0, x1, :] * wx[..., None] * (1.0 - wy)[..., None]
           + grid[y1, x0, :] * (1.0 - wx)[..., None] * wy[..., None]
           + grid[y1, x1, :] * wx[..., None] * wy[..., None])
    return out.astype(np.float32)


def _loo_identity(feat):
    """Cross-frame leave-one-frame-out prototype classifier (cosine)."""
    feat = np.asarray(feat, dtype=np.float64)
    n, k, d = feat.shape
    if n < 2:
        pred = np.zeros((n, k), dtype=np.int64)
        return {'accuracy': float('nan'), 'frame_acc': np.full(n, np.nan),
                'correct': np.zeros((n, k), dtype=bool), 'pred': pred,
                'confusion': np.zeros((k, k), dtype=np.int64),
                'sim': np.zeros((n, k, k), dtype=np.float64)}
    norm = np.linalg.norm(feat, axis=2, keepdims=True)
    q = feat / (norm + 1e-12)
    total = feat.sum(axis=0)  # K,D
    norm_t2 = np.sum(total * total, axis=1)
    norm_f2 = np.sum(feat * feat, axis=2)  # N,K
    q_dot_t = np.einsum('nkd,cd->nkc', q, total)
    self_dot = np.einsum('nkd,ncd->nkc', q, feat)
    f_dot_t = np.einsum('nkd,kd->nk', feat, total)
    pnorm2 = norm_t2[None, :] + norm_f2 - 2.0 * f_dot_t
    pnorm = np.sqrt(np.clip(pnorm2, 0.0, None)) / (n - 1)
    num = (q_dot_t - self_dot) / (n - 1)
    sim = num / (pnorm[:, None, :] + 1e-12)
    pred = sim.argmax(axis=2)
    true = np.arange(k)[None, :]
    correct = pred == true
    conf = np.zeros((k, k), dtype=np.int64)
    np.add.at(conf, (np.broadcast_to(true, pred.shape).ravel(),
                     pred.ravel()), 1)
    return {
        'accuracy': float(correct.mean()),
        'frame_acc': correct.mean(axis=1),
        'correct': correct, 'pred': pred, 'confusion': conf,
        'sim': sim,
    }


def _identity_block(feat, gt_crop, shared_any, pos_baselines=None):
    """Raw + spatial/patch controlled identity metrics plus confusion stats."""
    n, k, d = feat.shape
    res = _loo_identity(feat)
    correct = res['correct']
    pred = res['pred']
    pt = np.asarray(gt_crop, dtype=np.float64)
    pairdist = np.linalg.norm(pt[:, :, None, :] - pt[:, None, :, :], axis=3)
    off = ~np.eye(k, dtype=bool)
    wrong = ~correct
    # spatial distances for wrong predictions / overall
    n_idx, k_idx = np.where(wrong)
    if n_idx.size:
        wrong_dist = pairdist[n_idx, k_idx, pred[n_idx, k_idx]]
        wrong_spatial_mean = float(wrong_dist.mean())
    else:
        wrong_spatial_mean = None
    all_dist = pairdist[:, off]
    # nearest-other class per frame/keypoint
    tmp = pairdist.copy()
    tmp[:, np.arange(k), np.arange(k)] = np.inf
    nearest = tmp.argmin(axis=2)
    if n_idx.size:
        wrong_to_nearest = float((pred[n_idx, k_idx] == nearest[n_idx, k_idx]).mean())
    else:
        wrong_to_nearest = None
    # confusion vs spatial distance across keypoint pairs
    mean_dist_pair = pairdist.mean(axis=0)
    conf = res['confusion']
    coords_i, coords_j = np.where(off)
    cvals = conf[coords_i, coords_j].astype(np.float64)
    dvals = mean_dist_pair[coords_i, coords_j]
    if cvals.size and cvals.std() > 0 and dvals.std() > 0:
        conf_spatial = float(spearmanr(cvals, dvals).statistic)
    else:
        conf_spatial = None
    overall = {
        'accuracy': float(correct.mean()),
        'frame_acc': res['frame_acc'],
        'confusion': conf,
        'acc_shared_patch': float(correct[shared_any].mean())
        if shared_any.any() else None,
        'acc_unique_patch': float(correct[~shared_any].mean())
        if (~shared_any).any() else None,
        'shared_patch_query_fraction': float(shared_any.mean()),
        'pairwise_spatial_distance_mean_px': float(all_dist.mean()),
        'wrong_spatial_distance_mean_px': wrong_spatial_mean,
        'wrong_to_nearest_spatial_class_rate': wrong_to_nearest,
        'confusion_spatial_distance_spearman': conf_spatial,
        'margin_mean': float(np.mean(
            np.take_along_axis(res['sim'], np.arange(k)[None, :, None], axis=2)
            - res['sim'].max(axis=2, keepdims=True))) if False else None,
    }
    # Correct-class similarity minus best wrong-class similarity.
    sim_true = np.einsum('nkk->nk', res['sim'])
    sim_masked = res['sim'].copy()
    sim_masked[:, np.arange(k), np.arange(k)] = -np.inf
    margin = sim_true - sim_masked.max(axis=2)
    overall['margin_mean'] = float(margin.mean())
    overall['margin_frame'] = margin.mean(axis=1)
    return overall


def _position_basis(pos_feat, gt_crop):
    """PCA positional-encoding basis + normalized coordinates for residualisation."""
    x = pos_feat.reshape(-1, pos_feat.shape[-1]).astype(np.float64)
    mean = x.mean(axis=0, keepdims=True)
    xc = x - mean
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    comps = vt[:POS_PCS].T
    pcs = xc @ comps
    pcs = pcs / (pcs.std(axis=0, keepdims=True) + 1e-12)
    pcs = pcs.reshape(pos_feat.shape[0], pos_feat.shape[1], -1)
    gx = np.asarray(gt_crop, dtype=np.float64)
    xy = gx / float(P.INPUT_SIZE[0])
    basis = [
        pcs,
        xy[..., :1], xy[..., 1:],
        xy[..., :1] ** 2, xy[..., 1:] ** 2, xy[..., :1] * xy[..., 1:],
    ]
    return np.concatenate(basis, axis=2).astype(np.float64)


def _residualize(feat, basis, ridge=RIDGE):
    """Cross-fitted (by frame fold) ridge removal of position basis."""
    feat = np.asarray(feat, dtype=np.float64)
    n, k, d = feat.shape
    folds = np.arange(n) % FOLDS
    dp = basis.shape[-1]
    out = np.empty_like(feat)
    for f in range(FOLDS):
        tr = folds != f
        te = ~tr
        X = basis[tr].reshape(-1, dp)
        X = np.column_stack([X, np.ones(X.shape[0])])
        Y = feat[tr].reshape(-1, d)
        xtx = X.T @ X
        lam = ridge * (np.trace(xtx) / (dp + 1) + 1e-9)
        beta = np.linalg.solve(xtx + lam * np.eye(dp + 1), X.T @ Y)
        Xt = basis[te].reshape(-1, dp)
        Xt = np.column_stack([Xt, np.ones(Xt.shape[0])])
        out[te] = (feat[te].reshape(-1, d) - Xt @ beta).reshape(int(te.sum()), k, d)
    return out


def _shared_patch_any(gt_crop):
    gt = np.asarray(gt_crop, dtype=np.float64)
    px = np.floor(gt[:, :, 0] / PATCH_PX).astype(np.int64)
    py = np.floor(gt[:, :, 1] / PATCH_PX).astype(np.int64)
    same = ((px[:, :, None] == px[:, None, :]) &
            (py[:, :, None] == py[:, None, :]) &
            (~np.eye(gt.shape[1], dtype=bool)[None, :, :]))
    return same.any(axis=2)


def _gram_relation(feat):
    f = np.asarray(feat, dtype=np.float64)
    q = f / (np.linalg.norm(f, axis=2, keepdims=True) + 1e-12)
    return np.einsum('nkd,nld->nkl', q, q)


def _relation_stability(clean_feat, cond_feat):
    gc = _gram_relation(clean_feat)
    gd = _gram_relation(cond_feat)
    idx = np.triu_indices(clean_feat.shape[1], 1)
    a = gc[:, idx[0], idx[1]]
    b = gd[:, idx[0], idx[1]]
    diff = np.mean(np.abs(a - b), axis=1)
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1)
    corr = np.where(denom > 1e-12, np.sum(ac * bc, axis=1) / np.maximum(denom, 1e-12),
                    np.nan)
    return diff, corr


def _eval_heatmap(hm, meta, camera, xyz):
    dec = D.decode_heatmaps(hm)
    dark = np.asarray(dec['dark_px'], dtype=np.float64)
    err = np.linalg.norm(dark - np.asarray(meta['gt_crop'], dtype=np.float64), axis=1)
    q, t, _ = D.solve_pose(dark, meta['affine'], camera, xyz)
    if q is None:
        return {'dark_mean': float(err.mean()), 'peak_mean': float('nan'),
                'er': float('nan'), 'et_norm': float('nan'),
                'epose': float('nan'), 'fail30': True, 'pnp_fail': True}
    er = D.angular_error(q, meta['q_gt'])
    et = float(error_translation(t, meta['t_gt']) /
               max(np.linalg.norm(meta['t_gt']), 1e-12))
    return {'dark_mean': float(err.mean()), 'peak_mean': float('nan'),
            'er': float(er), 'et_norm': et,
            'epose': float(np.deg2rad(er) + et),
            'fail30': bool(er > 30.0), 'pnp_fail': False}


def _bootstrap_frame_diff(a, b, seed=20261218):
    return C.bootstrap_paired(np.asarray(a) - np.asarray(b),
                              seed=seed, repeats=10000)


def _bootstrap_acc(frame_acc, seed=20261218):
    return P.bootstrap_mean(frame_acc, seed=seed, repeats=10000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='results/diagnostics/p12_layers')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--batch-frames', type=int, default=8)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--post-only', action='store_true')
    args = parser.parse_args()
    out = D.ensure_dir(args.out)
    if args.post_only:
        frame_path = out / 'per_frame_layer.csv'
        df = pd.read_csv(frame_path)
        rows_corr = []
        colmap = {'map_rel': 'map_rel_l2', 'kp_rel': 'kp_rel_l2',
                  'relation_diff': 'relation_abs_diff'}
        endmap = {'cond_dark': 'cond_dark_mean'}
        for (condition, layer), sub in df.groupby(['condition', 'layer']):
            for drift in ('map_rel', 'kp_rel', 'relation_diff'):
                for endp in ('cond_dark', 'delta_dark', 'cond_er', 'delta_er'):
                    a = sub[colmap[drift]].to_numpy(dtype=np.float64)
                    b = sub[endmap.get(endp, endp)].to_numpy(dtype=np.float64)
                    ok = np.isfinite(a) & np.isfinite(b)
                    if ok.sum() >= 4 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
                        res_sp = spearmanr(a[ok], b[ok])
                        rho = float(res_sp.statistic); pval = float(res_sp.pvalue)
                    else:
                        rho = float('nan'); pval = float('nan')
                    rows_corr.append({'condition': condition, 'layer': layer,
                                      'drift_metric': drift, 'error_metric': endp,
                                      'n': int(ok.sum()), 'spearman_rho': rho,
                                      'p_value': pval})
        pd.DataFrame(rows_corr).to_csv(out / 'error_correlation.csv', index=False)
        print(f'wrote {out / "error_correlation.csv"} rows={len(rows_corr)}')
        return
    cfg = D.load_config(P.SEED)
    split = D.load_split(cfg)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    manifest = json.load(open('results/diagnostics/stress/manifest.json'))
    indices = list(manifest['selection']['indices'])
    if args.limit:
        indices = indices[:int(args.limit)]
    n_frames = len(indices)
    filenames = [str(v) for v in split.iloc[indices, 0].tolist()]
    cfg_model, model, weight = D.load_model(P.SEED, args.device, P.ARM)
    model.eval()
    caps, handles = register_hooks(model)

    conditions = list(P.STRESS_CONDITIONS)
    # preallocated per-condition per-layer feature arrays
    clean_feat = None
    clean_errors = None
    clean_feat_ref = None
    all_rows = []
    layer_rows = []
    error_corr_rows = []
    confusion_rows = []
    per_keypoint_rows = []
    summary = {
        'version': 'p12-layers-v1-20261218',
        'diagnostic_only': True,
        'model_seed': P.SEED, 'arm': P.ARM,
        'model_weight': str(Path(weight).relative_to(D.repo_root()))
        if str(weight).startswith(str(D.repo_root())) else str(weight),
        'model_weight_sha256': P.sha256(str(weight)),
        'frames': int(n_frames),
        'conditions': conditions,
        'layer_names': LAYER_NAMES,
        'geometry_conditions_aligned': list(P.GEOMETRY_CONDITIONS),
        'notes': [
            'Geometry-changing conditions (box_shift_x10, box_scale09, '
            'blur_box_shift) are warped back to the clean crop geometry before '
            'feature extraction; GT keypoints therefore align across conditions.',
            'Identity separability uses cross-frame leave-one-frame-out prototypes; '
            'position-only baselines use sampled model pos_embed and GT coordinates; '
            'residualised accuracy removes a cross-fitted 32-PC pos_embed + '
            'quadratic-coordinate basis.',
            'Shared-patch queries and spatial distances are reported; confusion is '
            'correlated with pairwise keypoint spatial distance.',
            'Feature-drift/localisation-error correlations are mechanism clues, not '
            'proof that a layer is the causal failure source.',
            'Smoke/full per-frame CSVs can be large; main conclusions use summary.json.',
        ],
        'pos_baselines': {},
    }
    # Global clean metadata / position baselines from first paired batch; we need
    # all frames' GT keypoints, so load them once from deterministic crops.
    # We compute them lazily from clean crops in the first condition pass.
    pos_feat_all = None
    gt_crop_clean_all = None
    shared_any_all = None
    basis_all = None
    clean_identity_global = {}

    for ci, condition in enumerate(conditions):
        print(f'P12 condition {ci + 1}/{len(conditions)}: {condition}', flush=True)
        feat_cond = {name: np.empty((n_frames, D.NUM_KEYPOINTS, LAYER_DIM[name]),
                                    dtype=np.float32) for name in LAYER_NAMES}
        map_cos = {name: np.empty(n_frames, dtype=np.float64) for name in LAYER_NAMES}
        map_rel = {name: np.empty(n_frames, dtype=np.float64) for name in LAYER_NAMES}
        kp_cos = {name: np.empty(n_frames, dtype=np.float64) for name in LAYER_NAMES}
        kp_rel = {name: np.empty(n_frames, dtype=np.float64) for name in LAYER_NAMES}
        err_clean = np.empty(n_frames, dtype=object)
        err_cond = np.empty(n_frames, dtype=object)
        if clean_feat is None:
            clean_feat = {name: np.empty((n_frames, D.NUM_KEYPOINTS, LAYER_DIM[name]),
                                         dtype=np.float32) for name in LAYER_NAMES}

        t_cond = time.time()
        for start in range(0, n_frames, args.batch_frames):
            chunk_indices = indices[start:start + args.batch_frames]
            clean_crops, clean_metas, cond_crops, cond_metas = \
                P.load_clean_condition_pair_batch(
                    cfg, split, camera, xyz, chunk_indices, condition,
                    align_to_clean=True, workers=args.workers)
            bsz = len(chunk_indices)
            crops = clean_crops + cond_crops
            heat, captured = P.forward_heatmaps_and_caps(
                model, crops, args.device, caps=caps, hooks=handles)
            gt_crop = np.stack([m['gt_crop'] for m in clean_metas], axis=0)
            if gt_crop_clean_all is None:
                # store GT grid for all frames later in order
                pass
            for b in range(bsz):
                global_idx = start + b
                err_clean[global_idx] = _eval_heatmap(
                    heat[b], clean_metas[b], camera, xyz)
                err_cond[global_idx] = _eval_heatmap(
                    heat[b + bsz], cond_metas[b], camera, xyz)
            for name in LAYER_NAMES:
                arr = captured[name]
                clean_map = to_map(name, arr[:bsz])
                cond_map = to_map(name, arr[bsz:])
                clean_kp = sample_keypoint_features(clean_map, gt_crop)
                cond_kp = sample_keypoint_features(cond_map, gt_crop)
                if ci == 0:
                    clean_feat[name][start:start + bsz] = clean_kp
                feat_cond[name][start:start + bsz] = cond_kp
                # full-map cosine / relative L2 drift
                b_, c_, h_, w_ = clean_map.shape
                F = clean_map.reshape(b_, c_, -1)
                G = cond_map.reshape(b_, c_, -1)
                fn = np.linalg.norm(F, axis=1)
                gn = np.linalg.norm(G, axis=1)
                map_cos[name][start:start + bsz] = (
                    (F * G).sum(axis=1) / (fn * gn + 1e-12)).mean(axis=1)
                map_rel[name][start:start + bsz] = (
                    np.linalg.norm(F - G, axis=1) / (fn + 1e-12)).mean(axis=1)
                # keypoint feature drift
                fc = clean_kp
                gc = cond_kp
                nfc = np.linalg.norm(fc, axis=2)
                ngc = np.linalg.norm(gc, axis=2)
                kp_cos[name][start:start + bsz] = (
                    (fc * gc).sum(axis=2) / (nfc * ngc + 1e-12)).mean(axis=1)
                kp_rel[name][start:start + bsz] = (
                    np.linalg.norm(fc - gc, axis=2) / (nfc + 1e-12)).mean(axis=1)
            del captured, heat
        clean_errors = err_clean if clean_errors is None else clean_errors
        # order GT crops / positions for all frames via a deterministic dir load
        # (only once, using clean crops saved directly during first condition)
        if gt_crop_clean_all is None:
            # Recompute from cache-free geometry: read 512 GT crops deterministically
            # by doing the same loads; this is CPU-only and cheap.
            gt_list = []
            for start in range(0, n_frames, args.batch_frames):
                chunk_indices = indices[start:start + args.batch_frames]
                _, metas = P.load_condition_batch(
                    cfg, split, camera, xyz, chunk_indices, 'clean',
                    align_to_clean=False, workers=args.workers)
                gt_list.extend([m['gt_crop'] for m in metas])
            gt_crop_clean_all = np.stack(gt_list, axis=0)
            shared_any_all = _shared_patch_any(gt_crop_clean_all)
            pos_grid = model.backbone.model.pos_embed.detach().float().cpu().numpy()
            pos_feat_all = _sample_pos_embed(pos_grid, gt_crop_clean_all)
            basis_all = _position_basis(pos_feat_all, gt_crop_clean_all)
            pos_res = _identity_block(pos_feat_all, gt_crop_clean_all, shared_any_all)
            xy = gt_crop_clean_all / float(P.INPUT_SIZE[0])
            xy_res = _identity_block(xy, gt_crop_clean_all, shared_any_all)
            summary['pos_baselines'] = {
                'pos_embed_loo_accuracy': pos_res['accuracy'],
                'pos_embed_frame_acc_mean': float(pos_res['frame_acc'].mean()),
                'pos_embed_acc_shared_patch': pos_res['acc_shared_patch'],
                'pos_embed_acc_unique_patch': pos_res['acc_unique_patch'],
                'xy_loo_accuracy': xy_res['accuracy'],
                'xy_frame_acc_mean': float(xy_res['frame_acc'].mean()),
                'shared_patch_query_fraction': float(shared_any_all.mean()),
                'position_basis_dim': int(basis_all.shape[-1]),
                'positive_control_random_accuracy': 1.0 / D.NUM_KEYPOINTS,
                'spatial_pair_distance_mean_px': float(
                    np.mean(np.linalg.norm(
                        gt_crop_clean_all[:, :, None, :] -
                        gt_crop_clean_all[:, None, :, :], axis=3)[
                            :, ~np.eye(D.NUM_KEYPOINTS, dtype=bool)])),
            }
        if clean_feat_ref is None:
            clean_feat_ref = clean_feat
        t_batches = time.time()
        print(f'  batches done {t_batches - t_cond:.2f}s', flush=True)
        # Per-condition layer analyses
        clean_errors_arr = pd.DataFrame([
            {'dark_mean': e['dark_mean'], 'er': e['er'], 'epose': e['epose'],
             'fail30': e['fail30']} for e in err_clean])
        cond_errors_arr = pd.DataFrame([
            {'dark_mean': e['dark_mean'], 'er': e['er'], 'epose': e['epose'],
             'fail30': e['fail30']} for e in err_cond])
        summary.setdefault('conditions_detail', {})[condition] = {
            'frames': int(n_frames),
            'clean_dark_mean': float(clean_errors_arr['dark_mean'].mean()),
            'cond_dark_mean': float(cond_errors_arr['dark_mean'].mean()),
            'clean_er_mean': float(clean_errors_arr['er'].mean()),
            'cond_er_mean': float(cond_errors_arr['er'].mean()),
            'cond_fail30': int(cond_errors_arr['fail30'].sum()),
            'geometry_aligned': bool(condition in P.GEOMETRY_CONDITIONS),
        }
        for name in LAYER_NAMES:
            # Clean LOO metrics computed once for this layer.
            if name not in clean_identity_global:
                clean_id = _identity_block(clean_feat_ref[name], gt_crop_clean_all,
                                           shared_any_all)
                clean_resid = _residualize(clean_feat_ref[name], basis_all)
                clean_resid_id = _identity_block(clean_resid, gt_crop_clean_all,
                                                 shared_any_all)
                clean_identity_global[name] = (
                    clean_id, clean_resid_id,
                    _loo_identity(clean_feat_ref[name]),
                    _loo_identity(clean_resid))
            clean_id, clean_resid_id, clean_loo, clean_resid_loo = \
                clean_identity_global[name]
            cond_id = _identity_block(feat_cond[name], gt_crop_clean_all,
                                      shared_any_all)
            cond_resid = _residualize(feat_cond[name], basis_all)
            cond_resid_id = _identity_block(cond_resid, gt_crop_clean_all,
                                            shared_any_all)
            cond_loo = _loo_identity(feat_cond[name])
            rel_diff, rel_corr = _relation_stability(clean_feat_ref[name],
                                                     feat_cond[name])
            acc_diff = _bootstrap_frame_diff(cond_loo['frame_acc'],
                                             clean_loo['frame_acc'])
            cond_resid_loo = _loo_identity(cond_resid)
            resid_diff = _bootstrap_frame_diff(
                cond_resid_loo['frame_acc'], clean_resid_loo['frame_acc'])
            lrow = {
                'condition': condition, 'layer': name,
                'map_cosine_mean': float(map_cos[name].mean()),
                'map_rel_l2_mean': float(map_rel[name].mean()),
                'kp_cos_mean': float(kp_cos[name].mean()),
                'kp_rel_l2_mean': float(kp_rel[name].mean()),
                'relation_abs_diff_mean': float(rel_diff.mean()),
                'relation_corr_mean': float(np.nanmean(rel_corr)),
                'clean_identity_acc': float(clean_id['accuracy']),
                'cond_identity_acc': float(cond_id['accuracy']),
                'clean_identity_resid_acc': float(clean_resid_id['accuracy']),
                'cond_identity_resid_acc': float(cond_resid_id['accuracy']),
                'identity_acc_drop': float(clean_id['accuracy'] - cond_id['accuracy']),
                'identity_resid_acc_drop': float(clean_resid_id['accuracy'] -
                                                 cond_resid_id['accuracy']),
                'identity_drop_bootstrap': acc_diff,
                'identity_resid_drop_bootstrap': resid_diff,
                'cond_acc_shared_patch': cond_id['acc_shared_patch'],
                'cond_acc_unique_patch': cond_id['acc_unique_patch'],
                'cond_wrong_spatial_distance_mean_px':
                    cond_id['wrong_spatial_distance_mean_px'],
                'cond_wrong_to_nearest_spatial_class_rate':
                    cond_id['wrong_to_nearest_spatial_class_rate'],
                'cond_confusion_spatial_spearman':
                    cond_id['confusion_spatial_distance_spearman'],
                'cond_margin_mean': cond_id['margin_mean'],
                'clean_margin_mean': clean_id['margin_mean'],
            }
            layer_rows.append(lrow)
            # per-frame rows
            for f in range(n_frames):
                all_rows.append({
                    'condition': condition, 'layer': name,
                    'filename': filenames[f],
                    'frame_idx': int(indices[f]),
                    'map_cosine': float(map_cos[name][f]),
                    'map_rel_l2': float(map_rel[name][f]),
                    'kp_cos': float(kp_cos[name][f]),
                    'kp_rel_l2': float(kp_rel[name][f]),
                    'relation_abs_diff': float(rel_diff[f]),
                    'relation_corr': float(rel_corr[f]),
                    'clean_dark_mean': float(clean_errors_arr['dark_mean'][f]),
                    'cond_dark_mean': float(cond_errors_arr['dark_mean'][f]),
                    'delta_dark': float(cond_errors_arr['dark_mean'][f] -
                                        clean_errors_arr['dark_mean'][f]),
                    'clean_er': float(clean_errors_arr['er'][f]),
                    'cond_er': float(cond_errors_arr['er'][f]),
                    'delta_er': float(cond_errors_arr['er'][f] -
                                      clean_errors_arr['er'][f]),
                })
            # confusion long rows (stride keypoint)
            for t in range(D.NUM_KEYPOINTS):
                for pr in range(D.NUM_KEYPOINTS):
                    if cond_id['confusion'][t, pr] > 0 or clean_id['confusion'][t, pr] > 0:
                        confusion_rows.append({
                            'condition': condition, 'layer': name,
                            'true_kp': t, 'pred_kp': pr,
                            'clean_count': int(clean_id['confusion'][t, pr]),
                            'cond_count': int(cond_id['confusion'][t, pr]),
                        })
            # per-keypoint accuracy split by true identity
            for kp in range(D.NUM_KEYPOINTS):
                per_keypoint_rows.append({
                    'condition': condition, 'layer': name, 'keypoint': kp,
                    'clean_recall': float(clean_loo['correct'][:, kp].mean()),
                    'cond_recall': float(cond_loo['correct'][:, kp].mean()),
                    'shared_patch_query_fraction': float(shared_any_all[:, kp].mean()),
                })
            # error correlations (mechanism clues only)
            frame_df = pd.DataFrame([{
                'frame_idx': int(indices[f]),
                'map_cos': float(map_cos[name][f]),
                'map_rel': float(map_rel[name][f]),
                'kp_cos': float(kp_cos[name][f]),
                'kp_rel': float(kp_rel[name][f]),
                'relation_diff': float(rel_diff[f]),
                'cond_dark': float(cond_errors_arr['dark_mean'][f]),
                'delta_dark': float(cond_errors_arr['dark_mean'][f] -
                                    clean_errors_arr['dark_mean'][f]),
                'cond_er': float(cond_errors_arr['er'][f]),
                'delta_er': float(cond_errors_arr['er'][f] -
                                  clean_errors_arr['er'][f]),
            } for f in range(n_frames)])
            for drift in ('map_rel', 'kp_rel', 'relation_diff'):
                for endp in ('cond_dark', 'delta_dark', 'cond_er', 'delta_er'):
                    a = frame_df[drift].to_numpy(dtype=np.float64)
                    b = frame_df[endp].to_numpy(dtype=np.float64)
                    ok = np.isfinite(a) & np.isfinite(b)
                    if ok.sum() >= 4 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
                        res_sp = spearmanr(a[ok], b[ok])
                        rho = float(res_sp.statistic)
                        pval = float(res_sp.pvalue)
                    else:
                        rho = float('nan'); pval = float('nan')
                    error_corr_rows.append({
                        'condition': condition, 'layer': name,
                        'drift_metric': drift, 'error_metric': endp,
                        'n': int(ok.sum()), 'spearman_rho': rho,
                        'p_value': pval,
                    })
        print(f'  layer analysis done {time.time() - t_batches:.2f}s', flush=True)
        # free feature arrays for condition
        del feat_cond

    # Save outputs
    pd.DataFrame(layer_rows).to_csv(out / 'per_layer.csv', index=False)
    pd.DataFrame(all_rows).to_csv(out / 'per_frame_layer.csv', index=False)
    pd.DataFrame(error_corr_rows).to_csv(out / 'error_correlation.csv', index=False)
    pd.DataFrame(confusion_rows).to_csv(out / 'identity_confusion.csv', index=False)
    pd.DataFrame(per_keypoint_rows).to_csv(out / 'per_keypoint_layer.csv', index=False)
    # Layer ranking summary clean baseline identity
    summary['clean_layer_identity'] = {
        name: {
            'identity_acc': float(clean_identity_global[name][0]['accuracy']),
            'identity_resid_acc': float(clean_identity_global[name][1]['accuracy']),
            'pos_embed_loo_acc': summary['pos_baselines'].get('pos_embed_loo_accuracy'),
            'acc_shared_patch': clean_identity_global[name][0]['acc_shared_patch'],
            'acc_unique_patch': clean_identity_global[name][0]['acc_unique_patch'],
        } for name in LAYER_NAMES
    }
    D.write_json(out / 'summary.json', P.json_safe(summary))
    print(json.dumps({
        'out': str(out),
        'frames': n_frames,
        'pos_embed_loo_acc': summary['pos_baselines'].get('pos_embed_loo_accuracy'),
        'clean_layer_identity': summary['clean_layer_identity'],
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
