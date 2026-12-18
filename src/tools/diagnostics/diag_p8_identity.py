"""P8: keypoint localization vs identity diagnostics (frozen zznet_v1.1).

Diagnostic only.  Reuses existing clean per-point predictions from the frozen
model's ``per_sample_performance.mat`` and one compact clean forward pass for
candidate peaks.  Existing fixed 512-frame synthetic stress set is also
evaluated.  No training, no HIL, no model or protocol change.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
import os.path as osp
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

import _init_paths
import diag_lib as D
import diag_p_common as C
import diag_p81012_common as P
from utils.metrics import error_translation

PCK_TAUS = (5.0, 10.0, 20.0)
UNMATCHED_T10 = 10.0
UNMATCHED_T20 = 20.0
MAX_PCK_TAU = 10.0
SYM_MAX_M = 0.02


def _mat_path(cfg):
    return (D.repo_root() / 'results/tables/baseline_s' /
            f'zznet-S_baseline_v1_noflip_shift_261213_seed{P.SEED}' /
            'synthetic/per_sample_performance.mat')


def _load_existing_mat(cfg):
    mat = loadmat(str(_mat_path(cfg)))
    names = [str(str(v).strip()) for v in mat['filename'].ravel()]
    index = {name: i for i, name in enumerate(names)}
    return mat, index


def _extract_clean_cache(args, cfg, model, split, camera, xyz):
    cache_path = Path(args.cache_dir) / 'predictions_clean_full.npz'
    if cache_path.exists() and not args.overwrite:
        print(f'reuse clean cache: {cache_path}', flush=True)
        return
    if args.limit:
        manifest = json.load(open('results/diagnostics/stress/manifest.json'))
        indices = list(manifest['selection']['indices'])[:int(args.limit)]
    else:
        indices = list(range(len(split)))
    fields = {k: [] for k in (
        'frame_idx', 'filename', 'gt_crop', 'affine', 'dark_crop',
        'peak_crop', 'peaks3', 'peaks33')}
    batch = 32
    for start in range(0, len(indices), batch):
        chunk = indices[start:start + batch]
        crops, metas = P.load_clean_batch(cfg, split, camera, xyz, chunk)
        heat, _ = P.forward_heatmaps_and_caps(model, crops, args.device)
        for b, meta in enumerate(metas):
            dec = P.decode_heatmaps_full(heat[b])
            fields['frame_idx'].append(int(chunk[b]))
            fields['filename'].append(meta['filename'])
            fields['gt_crop'].append(meta['gt_crop'].astype(np.float32))
            fields['affine'].append(meta['affine'].astype(np.float32))
            fields['dark_crop'].append(dec['dark_crop'])
            fields['peak_crop'].append(dec['peak_crop'])
            fields['peaks3'].append(dec['peaks3'])
            fields['peaks33'].append(dec['peaks33'])
        print(f'clean {start + len(chunk)}/{len(indices)}', flush=True)
    payload = {}
    for k, v in fields.items():
        if k == 'filename':
            payload[k] = np.asarray(v)
        else:
            payload[k] = np.asarray(v, dtype=np.float32 if k not in ('frame_idx',) else np.int32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(cache_path), **payload)
    print(f'saved {cache_path}', flush=True)


def _extract_stress_cache(args, cfg, model, split, camera, xyz):
    cache_path = Path(args.cache_dir) / 'predictions_stress512.npz'
    if cache_path.exists() and not args.overwrite:
        print(f'reuse stress cache: {cache_path}', flush=True)
        return
    manifest = json.load(open('results/diagnostics/stress/manifest.json'))
    indices = list(manifest['selection']['indices'])
    if args.limit:
        indices = indices[:int(args.limit)]
    conditions = P.ALL_CONDITIONS
    data = {c: {k: [] for k in (
        'gt_crop', 'affine', 'dark_crop', 'peak_crop', 'peaks3', 'peaks33')}
        for c in conditions}
    filenames = []
    batch = 16
    for start in range(0, len(indices), batch):
        chunk = indices[start:start + batch]
        per = P.load_condition_batch_from_images(
            cfg, split, camera, xyz, chunk, conditions, workers=8)
        for cond in conditions:
            crops, metas = per[cond]
            heat, _ = P.forward_heatmaps_and_caps(model, crops, args.device)
            for b, meta in enumerate(metas):
                dec = P.decode_heatmaps_full(heat[b])
                data[cond]['gt_crop'].append(meta['gt_crop'].astype(np.float32))
                data[cond]['affine'].append(meta['affine'].astype(np.float32))
                data[cond]['dark_crop'].append(dec['dark_crop'])
                data[cond]['peak_crop'].append(dec['peak_crop'])
                data[cond]['peaks3'].append(dec['peaks3'])
                data[cond]['peaks33'].append(dec['peaks33'])
        if not filenames:
            # filenames same across conditions and batches
            pass
        if start == 0:
            filenames.extend([m['filename'] for m in per[conditions[0]][1]])
        else:
            filenames.extend([m['filename'] for m in per[conditions[0]][1]])
        if (start // batch) % 10 == 0:
            print(f'stress {start + len(chunk)}/{len(indices)}', flush=True)
    payload = {
        'frame_idx': np.asarray(indices, dtype=np.int32),
        'filename': np.asarray(filenames),
    }
    for cond in conditions:
        for k in ('gt_crop', 'affine', 'dark_crop', 'peak_crop', 'peaks3', 'peaks33'):
            dtype = np.float32
            payload[f'{cond}__{k}'] = np.asarray(data[cond][k], dtype=dtype)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(cache_path), **payload)
    print(f'saved {cache_path}', flush=True)


def _hungarian_full(dist):
    r, c = linear_sum_assignment(dist)
    out = np.full(dist.shape[0], -1, dtype=np.int16)
    out[r] = c
    return out


def _hungarian_unmatched(dist, threshold):
    n = dist.shape[0]
    cost = np.empty((2 * n, 2 * n), dtype=np.float64)
    cost[:n, :n] = dist
    cost[:n, n:] = threshold / 2.0
    cost[n:, :n] = threshold / 2.0
    cost[n:, n:] = 0.0
    r, c = linear_sum_assignment(cost)
    out = np.full(n, -1, dtype=np.int16)
    for i in range(n):
        j = int(c[i])
        if j < n and dist[i, j] < threshold:
            out[i] = j
    return out


def _max_pck_match(dist, tau):
    n = dist.shape[0]
    cost = np.empty((2 * n, 2 * n), dtype=np.float64)
    valid = dist <= tau
    cost[:n, :n] = np.where(valid, -1.0e6 + dist, 1.0e6)
    cost[:n, n:] = 0.0
    cost[n:, :n] = 0.0
    cost[n:, n:] = 0.0
    r, c = linear_sum_assignment(cost)
    out = np.full(n, -1, dtype=np.int16)
    for i in range(n):
        j = int(c[i])
        if j < n and dist[i, j] <= tau:
            out[i] = j
    return out


def _group_match(dist, groups=P.GROUPS):
    out = np.full(dist.shape[0], -1, dtype=np.int16)
    for g in groups:
        g = np.asarray(g, dtype=np.int64)
        sub = dist[np.ix_(g, g)]
        r, c = linear_sum_assignment(sub)
        for ri, ci in zip(r, c):
            out[int(g[ri])] = int(g[ci])
    return out


def _assignment_metrics(dist, assign, tau):
    """PCK under a prediction-to-GT assignment; -1 is unmatched."""
    n_gt = dist.shape[1]
    new_err = np.full(n_gt, np.inf, dtype=np.float64)
    for i, j in enumerate(assign):
        if j >= 0:
            new_err[int(j)] = dist[i, int(j)]
    return {
        'pck': float(np.mean(new_err <= tau)),
        'matched': int(np.sum(assign >= 0)),
        'offdiag': int(sum(1 for i, j in enumerate(assign)
                          if j >= 0 and int(j) != i)),
        'mean_err': float(np.mean(np.minimum(new_err, 1000.0))),
    }


def _reassigned_predictions(pred_orig, assign):
    """Keep predicted coordinates; map prediction i to GT identity j."""
    n = pred_orig.shape[0]
    out = pred_orig.copy()
    for i, j in enumerate(assign):
        if j >= 0:
            out[int(j)] = pred_orig[int(i)]
    return out


def _solve_pose_metrics(pred_orig, meta, camera, xyz):
    q, t = D.pnp(xyz, pred_orig, camera['cameraMatrix'],
                 camera['distCoeffs'], use_ransac=False)
    if q is None:
        return {'er': float('nan'), 'et_norm': float('nan'),
                'epose': float('nan'), 'fail30': True, 'pnp_fail': True}
    er = D.angular_error(q, meta['q_gt'])
    et = float(error_translation(t, np.asarray(meta['t_gt'], dtype=np.float64))
               / max(np.linalg.norm(meta['t_gt']), 1e-12))
    return {'er': float(er), 'et_norm': et,
            'epose': float(np.deg2rad(er) + et),
            'fail30': bool(er > 30.0), 'pnp_fail': False}


def _symmetry(xyz):
    mirrored = xyz * np.array([-1.0, 1.0, 1.0])
    partner = np.full(len(xyz), -1, dtype=np.int16)
    distance = np.full(len(xyz), np.inf)
    for k in range(len(xyz)):
        d = np.linalg.norm(xyz - mirrored[k][None, :], axis=1)
        d[k] = np.inf
        j = int(np.argmin(d))
        partner[k] = j
        distance[k] = float(d[j])
    return partner, distance


def _candidate_metrics(peaks3, peaks33, gt_crop, tau):
    """Per-frame candidate recall counts over 11 points."""
    n_k, k3, _ = peaks3.shape
    own_r1 = 0
    own_r3 = 0
    cross_r3 = 0
    own_equal = 0
    cross_only = 0
    cross_any = 0
    counts3 = int(np.isfinite(peaks3[..., 0]).sum())
    counts33 = int(np.isfinite(peaks33[..., 0]).sum())
    for j in range(n_k):
        d_own = np.linalg.norm(peaks3[j] - gt_crop[j], axis=1)
        own_r1 += int(np.isfinite(d_own[0]) and d_own[0] <= tau)
        ok_own = bool(np.any(np.isfinite(d_own) & (d_own <= tau)))
        own_r3 += int(ok_own)
        d_all = np.linalg.norm(peaks3 - gt_crop[j][None, None, :], axis=2)
        ok_cross = bool(np.any(np.isfinite(d_all) & (d_all <= tau)))
        cross_r3 += int(ok_cross)
        cross_any += int(ok_cross)
        cross_only += int(ok_cross and not ok_own)
        d_eq = np.linalg.norm(peaks33[j] - gt_crop[j], axis=1)
        own_equal += int(np.any(np.isfinite(d_eq) & (d_eq <= tau)))
    return {
        'own_r1': own_r1 / n_k, 'own_r3': own_r3 / n_k,
        'cross_r3': cross_r3 / n_k, 'cross_only': cross_only / n_k,
        'equal_count_own': own_equal / n_k,
        'candidate_count3': counts3, 'candidate_count33': counts33,
    }


def _candidate_channel_map(peaks3, gt_crop, tau=10.0):
    """Counts [GT j, channel i] where channel i top-3 has a peak near GT j."""
    n_k = peaks3.shape[0]
    out = np.zeros((n_k, n_k), dtype=np.int64)
    for j in range(n_k):
        for i in range(n_k):
            d = np.linalg.norm(peaks3[i] - gt_crop[j], axis=1)
            out[j, i] = int(np.any(np.isfinite(d) & (d <= tau)))
    return out


def _analyze_dataset(dataset, conditions, arrays, mat, mat_index, split, camera,
                     xyz, cfg, sym_partner, sym_distance):
    rows = []
    confusion = {c: np.zeros((D.NUM_KEYPOINTS, D.NUM_KEYPOINTS), dtype=np.int64)
                 for c in conditions}
    confusion_partial = {c: np.zeros((D.NUM_KEYPOINTS, D.NUM_KEYPOINTS), dtype=np.int64)
                         for c in conditions}
    candidate_map = {c: np.zeros((D.NUM_KEYPOINTS, D.NUM_KEYPOINTS), dtype=np.int64)
                     for c in conditions}
    assignments = {}
    for cond in conditions:
        arr = arrays[cond]
        filenames = [str(v) for v in arr['filename']]
        gt_crop_all = arr['gt_crop']
        affine_all = arr['affine']
        dark_crop_all = arr['dark_crop']
        peaks3_all = arr['peaks3']
        peaks33_all = arr['peaks33']
        frame_idx_all = arr['frame_idx']

        assign_full_all = np.full((len(filenames), D.NUM_KEYPOINTS), -1, dtype=np.int16)
        assign_u10_all = np.full((len(filenames), D.NUM_KEYPOINTS), -1, dtype=np.int16)
        assign_u20_all = np.full((len(filenames), D.NUM_KEYPOINTS), -1, dtype=np.int16)
        assign_max_all = np.full((len(filenames), D.NUM_KEYPOINTS), -1, dtype=np.int16)
        assign_grp_all = np.full((len(filenames), D.NUM_KEYPOINTS), -1, dtype=np.int16)

        for n, filename in enumerate(filenames):
            row_idx = int(frame_idx_all[n])
            row = split.iloc[row_idx]
            gt_crop = np.asarray(gt_crop_all[n], dtype=np.float64)
            affine = np.asarray(affine_all[n], dtype=np.float64)
            if cond is None:
                mi = mat_index.get(filename)
                if mi is None:
                    raise KeyError(filename)
                pts_orig = np.asarray(mat['points_original_px'][mi], dtype=np.float64)
                dark_crop = (pts_orig - affine[2:]) * affine[:2]
                orig_metrics = {'er': float(mat['heat_eR'][0, mi]),
                                'et_norm': float(mat['heat_eT_norm_HIL'][0, mi]),
                                'epose': float(mat['heat_pose'][0, mi]),
                                'fail30': bool(mat['heat_eR'][0, mi] > 30.0),
                                'pnp_fail': False}
            else:
                dark_crop = np.asarray(dark_crop_all[n], dtype=np.float64)
                pts_orig = dark_crop / affine[:2] + affine[2:]
                meta = {'q_gt': np.asarray(row[5:9], dtype=np.float64),
                        't_gt': np.asarray(row[9:12], dtype=np.float64)}
                orig_metrics = _solve_pose_metrics(pts_orig, meta, camera, xyz)

            # Current comparison uses cached decoded coordinates (validated vs mat).
            pred = dark_crop
            dist = np.linalg.norm(pred[:, None, :] - gt_crop[None, :, :], axis=2)
            assign_full = _hungarian_full(dist)
            assign_u10 = _hungarian_unmatched(dist, UNMATCHED_T10)
            assign_u20 = _hungarian_unmatched(dist, UNMATCHED_T20)
            assign_max = _max_pck_match(dist, MAX_PCK_TAU)
            assign_grp = _group_match(dist)
            assign_full_all[n] = assign_full
            assign_u10_all[n] = assign_u10
            assign_u20_all[n] = assign_u20
            assign_max_all[n] = assign_max
            assign_grp_all[n] = assign_grp

            orig_err = np.linalg.norm(pred - gt_crop, axis=1)
            pck_orig = {t: float(np.mean(orig_err <= t)) for t in PCK_TAUS}
            m_full = {t: _assignment_metrics(dist, assign_full, t) for t in PCK_TAUS}
            m_u10 = {t: _assignment_metrics(dist, assign_u10, t) for t in PCK_TAUS}
            m_u20 = {t: _assignment_metrics(dist, assign_u20, t) for t in PCK_TAUS}
            m_max = {t: _assignment_metrics(dist, assign_max, t) for t in PCK_TAUS}
            m_grp = {t: _assignment_metrics(dist, assign_grp, t) for t in PCK_TAUS}

            cand = _candidate_metrics(
                np.asarray(peaks3_all[n], dtype=np.float64),
                np.asarray(peaks33_all[n], dtype=np.float64),
                gt_crop, tau=10.0)
            cmap = _candidate_channel_map(
                np.asarray(peaks3_all[n], dtype=np.float64), gt_crop, 10.0)
            candidate_map[cond] += cmap
            for i, j in enumerate(assign_full):
                if j >= 0:
                    confusion[cond][int(j), i] += 1
            for i, j in enumerate(assign_u10):
                if j >= 0:
                    confusion_partial[cond][int(j), i] += 1

            sym_mismatch_full = int(sum(
                1 for i, j in enumerate(assign_full)
                if j >= 0 and int(j) != i and sym_partner[i] >= 0
                and sym_distance[i] <= SYM_MAX_M and int(j) == int(sym_partner[i])))
            sym_mismatch_u10 = int(sum(
                1 for i, j in enumerate(assign_u10)
                if j >= 0 and int(j) != i and sym_partner[i] >= 0
                and sym_distance[i] <= SYM_MAX_M and int(j) == int(sym_partner[i])))

            # EPnP after GT-assisted identity reassignment (coordinates unchanged)
            variants = {
                'full': assign_full, 'u10': assign_u10, 'u20': assign_u20,
                'maxpck10': assign_max, 'group': assign_grp,
            }
            vmetrics = {}
            for name, assign in variants.items():
                new_pred = _reassigned_predictions(pts_orig, assign)
                meta = {'q_gt': np.asarray(row[5:9], dtype=np.float64),
                        't_gt': np.asarray(row[9:12], dtype=np.float64)}
                vmetrics[name] = _solve_pose_metrics(new_pred, meta, camera, xyz)

            row_out = {
                'dataset': dataset, 'condition': 'clean' if cond is None else cond,
                'frame_idx': row_idx, 'filename': filename,
                'orig_er': orig_metrics['er'],
                'orig_et_norm': orig_metrics['et_norm'],
                'orig_epose': orig_metrics['epose'],
                'orig_fail30': orig_metrics['fail30'],
                'mismatch_full': int(m_full[10.0]['offdiag']),
                'mismatch_u10': int(m_u10[10.0]['offdiag']),
                'mismatch_u20': int(m_u20[10.0]['offdiag']),
                'mismatch_group': int(m_grp[10.0]['offdiag']),
                'match_rate_u10': m_u10[10.0]['matched'] / D.NUM_KEYPOINTS,
                'match_rate_u20': m_u20[10.0]['matched'] / D.NUM_KEYPOINTS,
                'match_rate_maxpck10': m_max[10.0]['matched'] / D.NUM_KEYPOINTS,
                'sym_mismatch_full': sym_mismatch_full,
                'sym_mismatch_u10': sym_mismatch_u10,
            }
            for t in PCK_TAUS:
                tag = f'{int(t)}'
                row_out[f'pck_orig_{tag}'] = pck_orig[t]
                row_out[f'pck_full_{tag}'] = m_full[t]['pck']
                row_out[f'pck_u10_{tag}'] = m_u10[t]['pck']
                row_out[f'pck_u20_{tag}'] = m_u20[t]['pck']
                row_out[f'pck_maxpck10_{tag}'] = m_max[t]['pck']
                row_out[f'pck_group_{tag}'] = m_grp[t]['pck']
            for key, val in cand.items():
                row_out[key] = val
            for name, m in vmetrics.items():
                row_out[f'reassign_{name}_er'] = m['er']
                row_out[f'reassign_{name}_et_norm'] = m['et_norm']
                row_out[f'reassign_{name}_epose'] = m['epose']
                row_out[f'reassign_{name}_fail30'] = m['fail30']
            rows.append(row_out)
        assignments[cond] = {
            'full': assign_full_all, 'u10': assign_u10_all,
            'u20': assign_u20_all, 'maxpck10': assign_max_all,
            'group': assign_grp_all,
        }
    frame = pd.DataFrame(rows)
    return frame, confusion, confusion_partial, candidate_map, assignments


def _summarize(frame, confusion, confusion_partial, candidate_map, dataset,
               condition, cond_key):
    sub = frame[frame['condition'] == condition]
    n = len(sub)
    out = {'dataset': dataset, 'condition': condition, 'frames': int(n),
           'points': int(n * D.NUM_KEYPOINTS)}
    if n == 0:
        return out
    for t in PCK_TAUS:
        tag = f'{int(t)}'
        for name in ('orig', 'full', 'u10', 'u20', 'maxpck10', 'group'):
            col = f'pck_{name}_{tag}'
            out[f'pck_{name}_{tag}'] = float(sub[col].mean())
    for key in ('match_rate_u10', 'match_rate_u20', 'match_rate_maxpck10',
                'own_r1', 'own_r3', 'cross_r3', 'cross_only',
                'equal_count_own', 'candidate_count3', 'candidate_count33'):
        out[key] = float(sub[key].mean())
    out['mismatch_full_points'] = int(sub['mismatch_full'].sum())
    out['mismatch_full_rate'] = float(sub['mismatch_full'].sum() /
                                      max(sub['points'] if 'points' in sub else n * D.NUM_KEYPOINTS, 1))
    out['mismatch_u10_points'] = int(sub['mismatch_u10'].sum())
    out['mismatch_u20_points'] = int(sub['mismatch_u20'].sum())
    out['mismatch_group_points'] = int(sub['mismatch_group'].sum())
    out['frames_any_mismatch_full'] = int((sub['mismatch_full'] > 0).sum())
    out['frames_any_mismatch_u10'] = int((sub['mismatch_u10'] > 0).sum())
    out['frames_sym_mismatch_full'] = int((sub['sym_mismatch_full'] > 0).sum())
    out['sym_mismatch_full_points'] = int(sub['sym_mismatch_full'].sum())
    out['sym_mismatch_u10_points'] = int(sub['sym_mismatch_u10'].sum())
    out['cross_only_points'] = int((sub['cross_only'] * D.NUM_KEYPOINTS).round().sum())
    out['orig_fail30'] = int(sub['orig_fail30'].sum())
    for name in ('full', 'u10', 'u20', 'maxpck10', 'group'):
        er_col = f'reassign_{name}_er'
        f30_col = f'reassign_{name}_fail30'
        out[f'reassign_{name}_er_mean'] = float(sub[er_col].mean())
        out[f'reassign_{name}_et_norm_mean'] = float(sub[f'reassign_{name}_et_norm'].mean())
        out[f'reassign_{name}_epose_mean'] = float(sub[f'reassign_{name}_epose'].mean())
        out[f'reassign_{name}_fail30'] = int(sub[f30_col].sum())
        out[f'reassign_{name}_er_diff'] = C.bootstrap_paired(
            sub[er_col].to_numpy() - sub['orig_er'].to_numpy(),
            seed=20261218, repeats=10000)
        out[f'reassign_{name}_epose_diff'] = C.bootstrap_paired(
            sub[f'reassign_{name}_epose'].to_numpy() - sub['orig_epose'].to_numpy(),
            seed=20261218, repeats=10000)
        out[f'reassign_{name}_fail30_rescued'] = int(
            ((sub['orig_fail30']) & (~sub[f30_col].astype(bool))).sum())
        out[f'reassign_{name}_fail30_new'] = int(
            ((~sub['orig_fail30']) & (sub[f30_col].astype(bool))).sum())

    # Confusion summaries
    cm = confusion[cond_key]
    total = int(cm.sum())
    off = int(total - np.trace(cm))
    out['confusion_total'] = total
    out['confusion_offdiag'] = off
    out['confusion_offdiag_rate'] = float(off / total) if total else None
    pairs = []
    for j in range(D.NUM_KEYPOINTS):
        for i in range(D.NUM_KEYPOINTS):
            if i != j and cm[j, i] > 0:
                pairs.append({'true': int(j), 'pred_channel': int(i),
                              'count': int(cm[j, i])})
    pairs.sort(key=lambda x: -x['count'])
    out['top_confusions'] = pairs[:12]
    cpm = confusion_partial[cond_key]
    out['partial_confusion_total'] = int(cpm.sum())
    out['partial_confusion_offdiag'] = int(cpm.sum() - np.trace(cpm))
    cmap = candidate_map[cond_key]
    out['candidate_cross_channel_total'] = int(cmap.sum())
    out['candidate_cross_channel_same'] = int(np.trace(cmap))
    out['candidate_cross_channel_other'] = int(cmap.sum() - np.trace(cmap))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='results/diagnostics/p8_identity')
    parser.add_argument('--cache-dir', default='results/diagnostics/p81012_cache')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    out = D.ensure_dir(args.out)
    cv2.setNumThreads(1)
    cfg = D.load_config(P.SEED)
    split = D.load_split(cfg)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    cfg_model, model, weight = D.load_model(P.SEED, args.device, P.ARM)
    model.eval()

    _extract_clean_cache(args, cfg_model, model, split, camera, xyz)
    _extract_stress_cache(args, cfg_model, model, split, camera, xyz)

    clean_cache = dict(np.load(Path(args.cache_dir) / 'predictions_clean_full.npz'))
    stress_cache = dict(np.load(Path(args.cache_dir) / 'predictions_stress512.npz'))
    mat, mat_index = _load_existing_mat(cfg)
    sym_partner, sym_distance = _symmetry(xyz)

    # Validation: cached clean decode vs existing mat per-point error.
    max_dark_diff = 0.0
    mean_dark_diff = 0.0
    count = 0
    for n, filename in enumerate([str(v) for v in clean_cache['filename']]):
        mi = mat_index.get(filename)
        if mi is None:
            continue
        affine = np.asarray(clean_cache['affine'][n], dtype=np.float64)
        gt_crop = np.asarray(clean_cache['gt_crop'][n], dtype=np.float64)
        dark_crop = np.asarray(clean_cache['dark_crop'][n], dtype=np.float64)
        err = np.linalg.norm(dark_crop - gt_crop, axis=1)
        old_err = np.asarray(mat['dark_error_px'][mi], dtype=np.float64)
        diff = np.abs(err - old_err)
        max_dark_diff = max(max_dark_diff, float(diff.max()))
        mean_dark_diff += float(diff.mean())
        count += 1
    mean_dark_diff = mean_dark_diff / max(count, 1)

    # Assemble clean and stress arrays.
    clean_arrays = {
        'filename': [str(v) for v in clean_cache['filename']],
        'frame_idx': np.asarray(clean_cache['frame_idx'], dtype=np.int64),
        'gt_crop': np.asarray(clean_cache['gt_crop'], dtype=np.float32),
        'affine': np.asarray(clean_cache['affine'], dtype=np.float32),
        'dark_crop': np.asarray(clean_cache['dark_crop'], dtype=np.float32),
        'peaks3': np.asarray(clean_cache['peaks3'], dtype=np.float32),
        'peaks33': np.asarray(clean_cache['peaks33'], dtype=np.float32),
    }
    clean_frame, clean_conf, clean_conf_p, clean_cmap, clean_assign = _analyze_dataset(
        'clean_full', [None], {None: clean_arrays}, mat, mat_index, split,
        camera, xyz, cfg, sym_partner, sym_distance)
    summary = {
        'version': 'p8-identity-v1-20261218',
        'diagnostic_only': True,
        'model_seed': P.SEED, 'arm': P.ARM,
        'model_weight': str(Path(weight).relative_to(D.repo_root()))
        if str(weight).startswith(str(D.repo_root())) else str(weight),
        'model_weight_sha256': P.sha256(str(weight)),
        'existing_clean_mat_sha256': P.sha256(str(_mat_path(cfg))),
        'protocol': ('strict spnv3: GT RoI x1.2, 448 input, 11 points, UDP/DARK, '
                     'plain EPnP, no filtering/rejection/RANSAC; synthetic only'),
        'notes': [
            'Unmatched threshold T=10/20 px treats pairs at or beyond T as unmatched; '
            'they are not counted as identity confusion.',
            'Max-PCK matching maximizes matched pairs within 10 px and tie-breaks '
            'by minimum total distance.',
            'Equal-candidate-count control uses top-33 local peaks from the target '
            'channel alone versus top-3 peaks from all 11 channels (33 candidates).',
            'GT-assisted reassignment keeps predicted coordinates fixed and changes '
            'only the keypoint identity before plain EPnP.',
        ],
        'data': {
            'clean_full_frames': int(len(clean_frame)),
            'stress_frames': int(len(np.asarray(stress_cache['filename']))),
            'stress_conditions': list(P.ALL_CONDITIONS),
            'cache_clean_vs_existing_dark_max_abs_px': max_dark_diff,
            'cache_clean_vs_existing_dark_mean_abs_px': mean_dark_diff,
            'cache_validation_frames': int(count),
        },
        'config': {'pck_taus_px': list(PCK_TAUS),
                   'unmatched_thresholds_px': [UNMATCHED_T10, UNMATCHED_T20],
                   'max_pck_tau_px': MAX_PCK_TAU,
                   'symmetry_max_m': SYM_MAX_M,
                   'symmetry_partner': sym_partner.tolist(),
                   'symmetry_distance_m': sym_distance.tolist(),
                   'geometry_groups': [list(g) for g in P.GROUPS]},
        'clean_full': _summarize(clean_frame, clean_conf, clean_conf_p,
                                 clean_cmap, 'clean_full', 'clean', None),
        'stress': {},
    }
    clean_frame.to_csv(out / 'per_frame_clean_full.csv', index=False)
    for name, cm in [('confusion_full', clean_conf[None]),
                     ('confusion_unmatched10', clean_conf_p[None])]:
        df = pd.DataFrame(cm, columns=[f'pred_{i}' for i in range(D.NUM_KEYPOINTS)],
                          index=[f'gt_{j}' for j in range(D.NUM_KEYPOINTS)])
        df.to_csv(out / f'{name}_clean_full.csv')
    cmap_df = pd.DataFrame(clean_cmap[None],
                           index=[f'gt_{j}' for j in range(D.NUM_KEYPOINTS)],
                           columns=[f'channel_{i}' for i in range(D.NUM_KEYPOINTS)])
    cmap_df.to_csv(out / 'candidate_channel_map_clean_full.csv')
    np.savez_compressed(
        str(out / 'assignments_clean_full.npz'),
        filename=np.asarray(clean_arrays['filename']),
        frame_idx=clean_arrays['frame_idx'],
        **{f'assign_{k}': v for k, v in clean_assign[None].items()})

    # Stress
    stress_arrays = {}
    stress_assign_all = {}
    for cond in P.ALL_CONDITIONS:
        stress_arrays[cond] = {
            'filename': [str(v) for v in stress_cache['filename']],
            'frame_idx': np.asarray(stress_cache['frame_idx'], dtype=np.int64),
            'gt_crop': np.asarray(stress_cache[f'{cond}__gt_crop'], dtype=np.float32),
            'affine': np.asarray(stress_cache[f'{cond}__affine'], dtype=np.float32),
            'dark_crop': np.asarray(stress_cache[f'{cond}__dark_crop'], dtype=np.float32),
            'peaks3': np.asarray(stress_cache[f'{cond}__peaks3'], dtype=np.float32),
            'peaks33': np.asarray(stress_cache[f'{cond}__peaks33'], dtype=np.float32),
        }
    stress_frame, stress_conf, stress_conf_p, stress_cmap, stress_assign = _analyze_dataset(
        'stress512', P.ALL_CONDITIONS, stress_arrays, mat, mat_index, split,
        camera, xyz, cfg, sym_partner, sym_distance)
    stress_frame.to_csv(out / 'per_frame_stress512.csv', index=False)
    for cond in P.ALL_CONDITIONS:
        summary['stress'][cond] = _summarize(
            stress_frame, stress_conf, stress_conf_p, stress_cmap,
            'stress512', cond, cond)
        stress_assign_all[cond] = stress_assign[cond]
        cm = stress_conf[cond]
        pd.DataFrame(cm,
                     columns=[f'pred_{i}' for i in range(D.NUM_KEYPOINTS)],
                     index=[f'gt_{j}' for j in range(D.NUM_KEYPOINTS)]
                     ).to_csv(out / f'confusion_full_stress_{cond}.csv')
        cmap = stress_cmap[cond]
        pd.DataFrame(cmap,
                     index=[f'gt_{j}' for j in range(D.NUM_KEYPOINTS)],
                     columns=[f'channel_{i}' for i in range(D.NUM_KEYPOINTS)]
                     ).to_csv(out / f'candidate_channel_map_stress_{cond}.csv')

    # Save assignments for P10 joint analysis
    npz = {'filename': np.asarray([str(v) for v in stress_cache['filename']]),
           'frame_idx': np.asarray(stress_cache['frame_idx'], dtype=np.int64)}
    for cond in P.ALL_CONDITIONS:
        for kind, arr in stress_assign_all[cond].items():
            npz[f'{cond}__{kind}'] = arr
    np.savez_compressed(str(out / 'assignments_stress512.npz'), **npz)

    # Per-keypoint summary from per-frame candidate/groups and confusion.
    per_kp_rows = []
    for tag, frame in [('clean_full', clean_frame), ('stress512', stress_frame)]:
        for cond, sub in frame.groupby('condition'):
            for kp in range(D.NUM_KEYPOINTS):
                per_kp_rows.append({
                    'dataset': tag, 'condition': cond, 'keypoint': kp,
                    'group': 0 if kp < 4 else (1 if kp < 8 else 2),
                    'mean_orig_pck10': float(sub[f'pck_orig_10'].mean()),
                })
    # Confusion-derived per-keypoint recall/confusion
    for tag, cm_dict in [('clean_full', clean_conf), ('stress512', stress_conf)]:
        for cond, cm in cm_dict.items():
            for kp in range(D.NUM_KEYPOINTS):
                row = np.sum(cm[kp])
                diag = cm[kp, kp]
                per_kp_rows.append({
                    'dataset': tag, 'condition': 'clean' if cond is None else cond,
                    'keypoint': kp, 'confusion_total': int(row),
                    'confusion_correct': int(diag),
                    'confusion_rate': float(1.0 - diag / row) if row else None,
                })
    pd.DataFrame(per_kp_rows).to_csv(out / 'per_keypoint.csv', index=False)
    D.write_json(out / 'summary.json', P.json_safe(summary))
    print(json.dumps({
        'out': str(out), 'clean_frames': len(clean_frame),
        'clean_pck_orig_10': summary['clean_full'].get('pck_orig_10'),
        'clean_pck_full_10': summary['clean_full'].get('pck_full_10'),
        'clean_pck_u10_10': summary['clean_full'].get('pck_u10_10'),
        'clean_pck_maxpck10_10': summary['clean_full'].get('pck_maxpck10_10'),
        'clean_mismatch_full_rate': summary['clean_full'].get('mismatch_full_rate'),
        'clean_cross_r3': summary['clean_full'].get('cross_r3'),
        'clean_equal_count_own': summary['clean_full'].get('equal_count_own'),
        'cache_max_diff_px': max_dark_diff,
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
