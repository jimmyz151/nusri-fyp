"""Post-process P8 artifacts into per-keypoint and symmetry tables.

Diagnostic-only helper.  Reads the frozen-model prediction caches and P8
assignment archives; performs no model forward pass.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _init_paths
import diag_lib as D
import diag_p81012_common as P
from scipy.io import loadmat

SYM_MAX_M = 0.02


def _symmetry(xyz):
    mirrored = xyz * np.array([-1.0, 1.0, 1.0])
    partner = np.full(len(xyz), -1, dtype=np.int16)
    dist = np.full(len(xyz), np.inf)
    for k in range(len(xyz)):
        d = np.linalg.norm(xyz - mirrored[k][None, :], axis=1)
        d[k] = np.inf
        j = int(np.argmin(d))
        partner[k] = j
        dist[k] = float(d[j])
    return partner, dist


def _assigned_error(dist, assign):
    n_gt = dist.shape[1]
    err = np.full(n_gt, np.inf, dtype=np.float64)
    for i, j in enumerate(assign):
        if j >= 0:
            err[int(j)] = dist[i, int(j)]
    return err


def _kp_candidates(peaks3, peaks33, gt_crop, tau=10.0):
    n = peaks3.shape[0]
    own_r1 = np.zeros(n, dtype=np.float64)
    own_r3 = np.zeros(n, dtype=np.float64)
    cross_r3 = np.zeros(n, dtype=np.float64)
    equal_own = np.zeros(n, dtype=np.float64)
    for j in range(n):
        d_own = np.linalg.norm(peaks3[j] - gt_crop[j], axis=1)
        ok = np.isfinite(d_own)
        own_r1[j] = float(ok[0] and d_own[0] <= tau)
        own_r3[j] = float(np.any(ok & (d_own <= tau)))
        d_all = np.linalg.norm(peaks3 - gt_crop[j][None, None, :], axis=2)
        cross_r3[j] = float(np.any(np.isfinite(d_all) & (d_all <= tau)))
        d_eq = np.linalg.norm(peaks33[j] - gt_crop[j], axis=1)
        equal_own[j] = float(np.any(np.isfinite(d_eq) & (d_eq <= tau)))
    return own_r1, own_r3, cross_r3, equal_own


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--p8-dir', default='results/diagnostics/p8_identity')
    parser.add_argument('--cache-dir', default='results/diagnostics/p81012_cache')
    args = parser.parse_args()
    p8 = Path(args.p8_dir)
    cfg = D.load_config(P.SEED)
    xyz = D.load_xyz(cfg)
    partner, sym_dist = _symmetry(xyz)
    clean = dict(np.load(Path(args.cache_dir) / 'predictions_clean_full.npz'))
    stress = dict(np.load(Path(args.cache_dir) / 'predictions_stress512.npz'))
    mat = loadmat(str(D.repo_root() / 'results/tables/baseline_s' /
                      f'zznet-S_baseline_v1_noflip_shift_261213_seed{P.SEED}' /
                      'synthetic/per_sample_performance.mat'))
    mat_names = [str(str(v).strip()) for v in mat['filename'].ravel()]
    mat_idx = {n: i for i, n in enumerate(mat_names)}
    clean_assign = dict(np.load(p8 / 'assignments_clean_full.npz'))
    stress_assign = np.load(p8 / 'assignments_stress512.npz')

    rows = []
    sym_rows = []

    def one_set(dataset, condition, names, gt_all, dark_all, peaks3_all,
                peaks33_all, orig_err_all, assign_dict):
        n_frames = len(names)
        n_k = D.NUM_KEYPOINTS
        pck_orig = {t: [] for t in (5.0, 10.0, 20.0)}
        pck_full = {t: [] for t in (5.0, 10.0, 20.0)}
        pck_u10 = {t: [] for t in (5.0, 10.0, 20.0)}
        own_r1_all = np.zeros((n_frames, n_k))
        own_r3_all = np.zeros((n_frames, n_k))
        cross_r3_all = np.zeros((n_frames, n_k))
        eq_all = np.zeros((n_frames, n_k))
        mismatch_true_u10 = np.zeros((n_frames, n_k))
        mismatch_pred_u10 = np.zeros((n_frames, n_k))
        mismatch_true_full = np.zeros((n_frames, n_k))
        sym_full = np.zeros((n_frames, n_k), dtype=np.int64)
        sym_u10 = np.zeros((n_frames, n_k), dtype=np.int64)
        for f in range(n_frames):
            dist = np.linalg.norm(
                np.asarray(dark_all[f], dtype=np.float64)[:, None, :] -
                np.asarray(gt_all[f], dtype=np.float64)[None, :, :], axis=2)
            for j in range(n_k):
                for t in pck_orig:
                    pck_orig[t].append(float(orig_err_all[f, j] <= t))
            af = np.asarray(assign_dict['full'][f], dtype=np.int64)
            au = np.asarray(assign_dict['u10'][f], dtype=np.int64)
            ef = _assigned_error(dist, af)
            eu = _assigned_error(dist, au)
            for j in range(n_k):
                for t in pck_full:
                    pck_full[t].append(float(ef[j] <= t))
                for t in pck_u10:
                    pck_u10[t].append(float(eu[j] <= t))
            for i in range(n_k):
                if af[i] >= 0 and int(af[i]) != i:
                    mismatch_pred_u10[f, i] = 0.0
                if af[i] >= 0 and int(af[i]) != i:
                    mismatch_true_full[f, int(af[i])] = 1.0
                if au[i] >= 0 and int(au[i]) != i:
                    mismatch_true_u10[f, int(au[i])] = 1.0
                if af[i] >= 0 and int(af[i]) != i:
                    # mismatch rate by predicted channel
                    pass
            for i in range(n_k):
                j = int(af[i])
                if j >= 0 and j != i:
                    mismatch_pred_u10[f, i] = 1.0
                    if partner[i] >= 0 and sym_dist[i] <= SYM_MAX_M and j == int(partner[i]):
                        sym_full[f, i] = 1
                j = int(au[i])
                if j >= 0 and j != i and partner[i] >= 0 and sym_dist[i] <= SYM_MAX_M \
                        and j == int(partner[i]):
                    sym_u10[f, i] = 1
            o1, o3, cr, eq = _kp_candidates(
                np.asarray(peaks3_all[f], dtype=np.float64),
                np.asarray(peaks33_all[f], dtype=np.float64),
                np.asarray(gt_all[f], dtype=np.float64), 10.0)
            own_r1_all[f] = o1
            own_r3_all[f] = o3
            cross_r3_all[f] = cr
            eq_all[f] = eq
        for j in range(n_k):
            rows.append({
                'dataset': dataset, 'condition': condition, 'keypoint': int(j),
                'physical_group': '0-3' if j < 4 else ('4-7' if j < 8 else '8-10'),
                'orig_pck5': float(np.mean(pck_orig[5.0][j::n_k])),
                'orig_pck10': float(np.mean(pck_orig[10.0][j::n_k])),
                'orig_pck20': float(np.mean(pck_orig[20.0][j::n_k])),
                'full_pck10': float(np.mean(pck_full[10.0][j::n_k])),
                'u10_pck10': float(np.mean(pck_u10[10.0][j::n_k])),
                'mismatch_true_rate_full': float(mismatch_true_full[:, j].mean()),
                'mismatch_true_rate_u10': float(mismatch_true_u10[:, j].mean()),
                'mismatch_pred_rate_u10': float(mismatch_pred_u10[:, j].mean()),
                'sym_mismatch_full_rate': float(sym_full[:, j].mean()),
                'sym_mismatch_u10_rate': float(sym_u10[:, j].mean()),
                'own_r1_10': float(own_r1_all[:, j].mean()),
                'own_r3_10': float(own_r3_all[:, j].mean()),
                'cross_r3_10': float(cross_r3_all[:, j].mean()),
                'equal_count33_own_10': float(eq_all[:, j].mean()),
            })
        # symmetry pair counts
        for i in range(n_k):
            for j in range(n_k):
                c_full = int(np.sum(
                    (np.asarray(assign_dict['full'], dtype=np.int64)[:, i] == j)))
                c_u10 = int(np.sum(
                    (np.asarray(assign_dict['u10'], dtype=np.int64)[:, i] == j)))
                if i == j:
                    continue
                if c_full == 0 and c_u10 == 0:
                    continue
                sym_rows.append({
                    'dataset': dataset, 'condition': condition,
                    'pred_channel': int(i), 'true_keypoint': int(j),
                    'count_full': c_full, 'count_u10': c_u10,
                    'is_mirror_pair': bool(partner[i] == j and
                                           sym_dist[i] <= SYM_MAX_M),
                    'pair_3d_distance_m': float(
                        np.linalg.norm(xyz[i] - xyz[j])),
                })

    # Clean full
    names = [str(v) for v in clean['filename']]
    orig_clean = np.stack([
        np.asarray(mat['dark_error_px'][mat_idx[n]], dtype=np.float64)
        for n in names], axis=0)
    clean_assign_dict = {k.replace('assign_', ''): clean_assign[k]
                         for k in ('assign_full', 'assign_u10')}
    one_set('clean_full', 'clean', names,
            np.asarray(clean['gt_crop']), np.asarray(clean['dark_crop']),
            np.asarray(clean['peaks3']), np.asarray(clean['peaks33']),
            orig_clean, clean_assign_dict)
    # Stress
    stress_names = [str(v) for v in stress['filename']]
    for cond in P.ALL_CONDITIONS:
        gt = np.asarray(stress[f'{cond}__gt_crop'])
        dark = np.asarray(stress[f'{cond}__dark_crop'])
        orig_err = np.linalg.norm(dark - gt, axis=2)
        assign_dict = {
            'full': np.asarray(stress_assign[f'{cond}__full']),
            'u10': np.asarray(stress_assign[f'{cond}__u10']),
        }
        one_set('stress512', cond, stress_names, gt, dark,
                np.asarray(stress[f'{cond}__peaks3']),
                np.asarray(stress[f'{cond}__peaks33']),
                orig_err, assign_dict)
    pd.DataFrame(rows).to_csv(p8 / 'per_keypoint.csv', index=False)
    pd.DataFrame(sym_rows).to_csv(p8 / 'symmetry_mismatch_pairs.csv', index=False)
    print(f'wrote {p8 / "per_keypoint.csv"} rows={len(rows)}')
    print(f'wrote {p8 / "symmetry_mismatch_pairs.csv"} rows={len(sym_rows)}')


if __name__ == '__main__':
    main()
