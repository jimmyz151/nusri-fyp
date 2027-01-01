#!/usr/bin/env python
"""Paired per-frame comparison for SurfaceMean / SurfaceRobust vs H.

Reads only saved per_sample_performance.mat files. Does not train, test, or
load SPEED+ images/labels.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import json
import os
import os.path as osp

import numpy as np
import scipy.io as sio

ROOT = '/opt/data/private/zznet'
H_ROOT = osp.join(ROOT, 'results/tables/baseline_s/'
                  'zznet-S_baseline_v2_midgeom_h_261220_seed2025')
MEAN_ROOT = osp.join(ROOT, 'results/tables/baseline_s/'
                     'zznet-S_baseline_v2.2_midgeom_surface_mean_261231_seed2025')
ROBUST_ROOT = osp.join(ROOT, 'results/tables/baseline_s/'
                       'zznet-S_baseline_v2.2_midgeom_surface_robust_261231_seed2025')
OUT_DIR = osp.join(ROOT, 'results/diagnostics/midgeom_surface_pair_perframe_261231')
DOMAINS = ('lightbox', 'sunlamp', 'synthetic')
FAIL30 = 30.0
BOOTSTRAP_REPEATS = 10000
BOOTSTRAP_SEED = 20261231


def load_mat(path):
    raw = sio.loadmat(path, squeeze_me=True)
    return {k: v for k, v in raw.items() if not k.startswith('__')}


def filenames(mat):
    fn = np.asarray(mat['filename'])
    if fn.ndim == 0:
        fn = fn.reshape(1)
    return np.array([str(x) for x in fn.tolist()], dtype=object)


def eq_star(mat, domain):
    if domain == 'synthetic':
        return np.asarray(mat['heat_eR'], dtype=np.float64).reshape(-1)
    return np.rad2deg(np.asarray(mat['heat_eR_HIL'], dtype=np.float64).reshape(-1))


def frame_rmse(err):
    err = np.asarray(err, dtype=np.float64)
    return np.sqrt(np.mean(np.square(err), axis=1))


def pair_by_filename(a_mat, b_mat):
    a_fn = filenames(a_mat)
    b_fn = filenames(b_mat)
    a_map = {name: i for i, name in enumerate(a_fn)}
    b_map = {name: i for i, name in enumerate(b_fn)}
    common = [name for name in a_fn if name in b_map]
    return {
        'n_a': int(a_fn.size),
        'n_b': int(b_fn.size),
        'n_matched': int(len(common)),
        'a_idx': np.array([a_map[n] for n in common], dtype=np.int64),
        'b_idx': np.array([b_map[n] for n in common], dtype=np.int64),
        'order_equal': bool(np.array_equal(a_fn, b_fn)),
        'n_a_only': int(len(set(a_map) - set(b_map))),
        'n_b_only': int(len(set(b_map) - set(a_map))),
    }


def bootstrap_paired(values, seed=BOOTSTRAP_SEED, repeats=BOOTSTRAP_REPEATS):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {'n': 0, 'mean': None, 'low': None, 'high': None}
    rng = np.random.default_rng(seed)
    n = values.size
    means = np.empty(repeats, dtype=np.float64)
    chunk = 1000
    for start in range(0, repeats, chunk):
        stop = min(repeats, start + chunk)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = values[idx].mean(axis=1)
    return {
        'n': int(n),
        'mean': float(values.mean()),
        'low': float(np.percentile(means, 2.5)),
        'high': float(np.percentile(means, 97.5)),
    }


def contrib(delta, mask, n):
    delta = np.asarray(delta, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    total = float(np.sum(delta))
    part = float(np.sum(delta[mask])) if mask.any() else 0.0
    return {
        'n': int(mask.sum()),
        'mean_delta': float(delta[mask].mean()) if mask.any() else None,
        'sum_delta': part,
        'contribution_to_domain_mean_delta': part / float(n) if n else None,
        'share_of_full_delta': (part / total) if total != 0 else None,
    }


def analyze_pair(domain, a_mat, b_mat, a_name, b_name):
    pair = pair_by_filename(a_mat, b_mat)
    ai, bi = pair['a_idx'], pair['b_idx']
    n = pair['n_matched']
    eq_a = eq_star(a_mat, domain)[ai]
    eq_b = eq_star(b_mat, domain)[bi]
    er_a = np.asarray(a_mat['heat_eR'], dtype=np.float64).reshape(-1)[ai]
    er_b = np.asarray(b_mat['heat_eR'], dtype=np.float64).reshape(-1)[bi]
    et_a = np.asarray(a_mat['heat_eT_norm_HIL'], dtype=np.float64).reshape(-1)[ai]
    et_b = np.asarray(b_mat['heat_eT_norm_HIL'], dtype=np.float64).reshape(-1)[bi]
    pose_a = np.asarray(a_mat['heat_pose'], dtype=np.float64).reshape(-1)[ai]
    pose_b = np.asarray(b_mat['heat_pose'], dtype=np.float64).reshape(-1)[bi]
    peak_a = frame_rmse(np.asarray(a_mat['peak_error_px'])[ai])
    peak_b = frame_rmse(np.asarray(b_mat['peak_error_px'])[bi])
    dark_a = frame_rmse(np.asarray(a_mat['dark_error_px'])[ai])
    dark_b = frame_rmse(np.asarray(b_mat['dark_error_px'])[bi])

    fail_a = er_a > FAIL30
    fail_b = er_b > FAIL30
    both_ok = (~fail_a) & (~fail_b)
    rescued = fail_a & (~fail_b)
    newly = (~fail_a) & fail_b
    persist = fail_a & fail_b
    a_ok = ~fail_a

    d_eq = eq_b - eq_a
    d_et = et_b - et_a
    d_pose = pose_b - pose_a
    seed = BOOTSTRAP_SEED + {'lightbox': 1, 'sunlamp': 2, 'synthetic': 3}[domain]
    if a_name != 'H':
        seed += 10
    if b_name == 'SurfaceRobust' and a_name == 'SurfaceMean':
        seed += 20

    return {
        'domain': domain,
        'a': a_name,
        'b': b_name,
        'n': n,
        'pairing': {k: pair[k] for k in pair if k not in ('a_idx', 'b_idx')},
        'full': {
            'A_Eq': float(eq_a.mean()),
            'B_Eq': float(eq_b.mean()),
            'delta_Eq_B_minus_A': float(d_eq.mean()),
            'A_Et': float(et_a.mean()),
            'B_Et': float(et_b.mean()),
            'delta_Et_B_minus_A': float(d_et.mean()),
            'A_Epose': float(pose_a.mean()),
            'B_Epose': float(pose_b.mean()),
            'delta_Epose_B_minus_A': float(d_pose.mean()),
            'A_fail30': int(fail_a.sum()),
            'B_fail30': int(fail_b.sum()),
            'A_median_Eq': float(np.median(eq_a)),
            'B_median_Eq': float(np.median(eq_b)),
            'A_p95_Eq': float(np.percentile(eq_a, 95)),
            'B_p95_Eq': float(np.percentile(eq_b, 95)),
            'A_p99_Eq': float(np.percentile(eq_a, 99)),
            'B_p99_Eq': float(np.percentile(eq_b, 99)),
            'A_peak_rmse': float(peak_a.mean()),
            'B_peak_rmse': float(peak_b.mean()),
            'A_dark_rmse': float(dark_a.mean()),
            'B_dark_rmse': float(dark_b.mean()),
        },
        'bootstrap': {
            'Eq': bootstrap_paired(d_eq, seed=seed),
            'Et': bootstrap_paired(d_et, seed=seed + 100),
            'Epose': bootstrap_paired(d_pose, seed=seed + 200),
        },
        'fixed_A_success': {
            'n': int(a_ok.sum()),
            'A_Eq': float(eq_a[a_ok].mean()) if a_ok.any() else None,
            'B_Eq': float(eq_b[a_ok].mean()) if a_ok.any() else None,
            'delta_Eq': float((eq_b[a_ok] - eq_a[a_ok]).mean()) if a_ok.any() else None,
        },
        'common_success_rotation': {
            'n': int(both_ok.sum()),
            'A_Eq': float(eq_a[both_ok].mean()) if both_ok.any() else None,
            'B_Eq': float(eq_b[both_ok].mean()) if both_ok.any() else None,
            'delta_Eq': float((eq_b[both_ok] - eq_a[both_ok]).mean()) if both_ok.any() else None,
        },
        'fail30_partition': {
            'rescued': int(rescued.sum()),
            'newly_failed': int(newly.sum()),
            'persist_fail': int(persist.sum()),
            'both_success': int(both_ok.sum()),
            'Eq_contrib_both_success': contrib(d_eq, both_ok, n),
            'Eq_contrib_rescued': contrib(d_eq, rescued, n),
            'Eq_contrib_newly_failed': contrib(d_eq, newly, n),
            'Eq_contrib_persist_fail': contrib(d_eq, persist, n),
        },
        'ordinary_vs_severe': {
            'A_fail30_share_Eq_sum': float(eq_a[fail_a].sum() / eq_a.sum()) if eq_a.sum() else None,
            'B_fail30_share_Eq_sum': float(eq_b[fail_b].sum() / eq_b.sum()) if eq_b.sum() else None,
            'nonfail_delta_Eq': float(d_eq[~fail_a & ~fail_b].mean()) if both_ok.any() else None,
        },
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    arms = {
        'H': H_ROOT,
        'SurfaceMean': MEAN_ROOT,
        'SurfaceRobust': ROBUST_ROOT,
    }
    missing = []
    mats = {name: {} for name in arms}
    for name, root in arms.items():
        for domain in DOMAINS:
            path = osp.join(root, domain, 'per_sample_performance.mat')
            if not osp.isfile(path):
                missing.append(path)
            else:
                mats[name][domain] = load_mat(path)
    if missing:
        raise FileNotFoundError('missing mats: ' + '; '.join(missing))

    comparisons = [
        ('H', 'SurfaceMean'),
        ('H', 'SurfaceRobust'),
        ('SurfaceMean', 'SurfaceRobust'),
    ]
    out = {'comparisons': {}, 'bootstrap_repeats': BOOTSTRAP_REPEATS,
           'bootstrap_seed_base': BOOTSTRAP_SEED}
    for a_name, b_name in comparisons:
        key = f'{b_name}_minus_{a_name}'
        out['comparisons'][key] = {}
        for domain in DOMAINS:
            out['comparisons'][key][domain] = analyze_pair(
                domain, mats[a_name][domain], mats[b_name][domain],
                a_name, b_name)

    json_path = osp.join(OUT_DIR, 'paired_summary.json')
    with open(json_path, 'w') as handle:
        json.dump(out, handle, indent=2)
    print('wrote', json_path)
    for key, domains in out['comparisons'].items():
        print('==', key)
        for domain, row in domains.items():
            full = row['full']
            boot = row['bootstrap']['Eq']
            part = row['fail30_partition']
            print(
                f"  {domain}: dEq {full['delta_Eq_B_minus_A']:+.6f} "
                f"CI[{boot['low']:+.6f},{boot['high']:+.6f}] "
                f"fail30 {full['A_fail30']}->{full['B_fail30']} "
                f"rescued {part['rescued']} new {part['newly_failed']} "
                f"persist {part['persist_fail']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
