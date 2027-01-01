#!/usr/bin/env python
"""Paired per-frame comparison: MiDGeom-H vs MiDGeom-CoarseAux, seed 2025.

Reads only saved ``per_sample_performance.mat`` files. Does not train, test,
or load SPEED+ images/labels. Writes JSON + text under
``results/diagnostics/midgeom_coarse_aux_perframe_261231/``.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import json
import os
import os.path as osp

import numpy as np
import scipy.io as sio

H_ROOT = ('/opt/data/private/zznet/results/tables/baseline_s/'
          'zznet-S_baseline_v2_midgeom_h_261220_seed2025')
C_ROOT = ('/opt/data/private/zznet/results/tables/baseline_s/'
          'zznet-S_baseline_v2.2_midgeom_coarse_aux_261230_seed2025')
OUT_DIR = ('/opt/data/private/zznet/results/diagnostics/'
           'midgeom_coarse_aux_perframe_261231')
DOMAINS = ('lightbox', 'sunlamp', 'synthetic')
EXPECTED_EQ = {
    'H': {'lightbox': 2.739549, 'sunlamp': 3.261023, 'synthetic': 0.596417},
    'CoarseAux': {'lightbox': 2.798608, 'sunlamp': 3.232716, 'synthetic': 0.634746},
}
FAIL30 = 30.0
PCK_PX = 10.0


def _f(x):
    if x is None:
        return None
    if isinstance(x, (np.floating, float)):
        v = float(x)
        if not np.isfinite(v):
            return None
        return v
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def _mean(a):
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return None
    return float(np.mean(a))


def _median(a):
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return None
    return float(np.median(a))


def _pct(a, q):
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return None
    return float(np.percentile(a, q))


def load_mat(path):
    raw = sio.loadmat(path, squeeze_me=True)
    out = {}
    for k, v in raw.items():
        if k.startswith('__'):
            continue
        out[k] = v
    return out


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


def pair_by_filename(h_mat, c_mat):
    h_fn = filenames(h_mat)
    c_fn = filenames(c_mat)
    h_map = {name: i for i, name in enumerate(h_fn)}
    c_map = {name: i for i, name in enumerate(c_fn)}
    h_only = sorted(set(h_map) - set(c_map))
    c_only = sorted(set(c_map) - set(h_map))
    common = [name for name in h_fn if name in c_map]
    h_idx = np.array([h_map[n] for n in common], dtype=np.int64)
    c_idx = np.array([c_map[n] for n in common], dtype=np.int64)
    return {
        'n_h': int(h_fn.size),
        'n_c': int(c_fn.size),
        'n_matched': int(len(common)),
        'n_unique_h': int(len(h_map)),
        'n_unique_c': int(len(c_map)),
        'order_equal': bool(np.array_equal(h_fn, c_fn)),
        'h_only': h_only,
        'c_only': c_only,
        'n_h_only': int(len(h_only)),
        'n_c_only': int(len(c_only)),
        'h_idx': h_idx,
        'c_idx': c_idx,
        'filenames': common,
    }


def take(mat, key, idx):
    arr = np.asarray(mat[key])
    return arr[idx]


def partition_stats(eq_h, eq_c, mask):
    n = int(mask.sum())
    return {
        'n': n,
        'share': float(n / mask.size) if mask.size else None,
        'H_mean_Eq': _mean(eq_h[mask]),
        'H_median_Eq': _median(eq_h[mask]),
        'CoarseAux_mean_Eq': _mean(eq_c[mask]),
        'CoarseAux_median_Eq': _median(eq_c[mask]),
        'paired_mean_delta_CoarseAux_minus_H': _mean(eq_c[mask] - eq_h[mask]),
    }


def loc_block(peak, dark):
    peak = np.asarray(peak, dtype=np.float64)
    dark = np.asarray(dark, dtype=np.float64)
    peak_rmse = frame_rmse(peak)
    dark_rmse = frame_rmse(dark)
    return {
        'peak_rmse_frame_mean': float(peak_rmse.mean()),
        'dark_rmse_frame_mean': float(dark_rmse.mean()),
        'peak_mean_per_point': float(peak.mean()),
        'dark_mean_per_point': float(dark.mean()),
        'peak_pck10': float(np.mean(peak <= PCK_PX)),
        'dark_pck10': float(np.mean(dark <= PCK_PX)),
        'dark_gain_rmse': float(peak_rmse.mean() - dark_rmse.mean()),
        'peak_rmse_per_frame': peak_rmse,
        'dark_rmse_per_frame': dark_rmse,
    }


def contrib(delta, mask, n_domain):
    s = float(np.sum(delta[mask])) if mask.any() else 0.0
    return {
        'n': int(mask.sum()),
        'sum_delta': s,
        'contribution_to_domain_mean_delta': s / float(n_domain),
        'partition_mean_delta': _mean(delta[mask]),
    }


def mass_block(eq, fail_mask):
    total = float(np.sum(eq))
    fail_sum = float(np.sum(eq[fail_mask])) if fail_mask.any() else 0.0
    ok_sum = float(np.sum(eq[~fail_mask])) if (~fail_mask).any() else 0.0
    n = int(eq.size)
    n_fail = int(fail_mask.sum())
    return {
        'n': n,
        'n_fail30': n_fail,
        'n_nonfail30': n - n_fail,
        'share_fail30_frames': float(n_fail / n) if n else None,
        'share_nonfail30_frames': float((n - n_fail) / n) if n else None,
        'Eq_sum_total': total,
        'Eq_sum_fail30': fail_sum,
        'Eq_sum_nonfail30': ok_sum,
        'share_Eq_sum_fail30': (fail_sum / total) if total else None,
        'share_Eq_sum_nonfail30': (ok_sum / total) if total else None,
        'mean_Eq_fail30': _mean(eq[fail_mask]),
        'mean_Eq_nonfail30': _mean(eq[~fail_mask]),
    }


def topk_share(values, k, total=None):
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    k = int(min(max(k, 0), n))
    if k == 0 or n == 0:
        return {'k': k, 'share': None, 'sum': 0.0}
    order = np.argsort(-values, kind='mergesort')
    s = float(np.sum(values[order[:k]]))
    denom = float(np.sum(values) if total is None else total)
    return {
        'k': k,
        'sum': s,
        'share': (s / denom) if denom else None,
    }


def leave_out_delta(et_h, et_c, drop_mask):
    keep = ~drop_mask
    n_keep = int(keep.sum())
    if n_keep == 0:
        return {'n_removed': int(drop_mask.sum()), 'n_kept': 0,
                'H_mean_Et': None, 'CoarseAux_mean_Et': None, 'delta': None}
    return {
        'n_removed': int(drop_mask.sum()),
        'n_kept': n_keep,
        'H_mean_Et': float(et_h[keep].mean()),
        'CoarseAux_mean_Et': float(et_c[keep].mean()),
        'delta': float((et_c[keep] - et_h[keep]).mean()),
    }


def dist_block(x):
    x = np.asarray(x, dtype=np.float64)
    return {
        'mean': _mean(x),
        'median': _median(x),
        'p95': _pct(x, 95),
        'p99': _pct(x, 99),
        'max': float(np.max(x)) if x.size else None,
        'min': float(np.min(x)) if x.size else None,
    }


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return _f(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def analyze_domain(domain, h_mat, c_mat):
    pair = pair_by_filename(h_mat, c_mat)
    hi, ci = pair['h_idx'], pair['c_idx']
    n = pair['n_matched']

    eq_h = eq_star(h_mat, domain)[hi]
    eq_c = eq_star(c_mat, domain)[ci]
    er_h = np.asarray(take(h_mat, 'heat_eR', hi), dtype=np.float64).reshape(-1)
    er_c = np.asarray(take(c_mat, 'heat_eR', ci), dtype=np.float64).reshape(-1)
    et_h = np.asarray(take(h_mat, 'heat_eT_norm_HIL', hi), dtype=np.float64).reshape(-1)
    et_c = np.asarray(take(c_mat, 'heat_eT_norm_HIL', ci), dtype=np.float64).reshape(-1)
    pose_h = np.asarray(take(h_mat, 'heat_pose', hi), dtype=np.float64).reshape(-1)
    pose_c = np.asarray(take(c_mat, 'heat_pose', ci), dtype=np.float64).reshape(-1)
    peak_h = np.asarray(take(h_mat, 'peak_error_px', hi), dtype=np.float64)
    peak_c = np.asarray(take(c_mat, 'peak_error_px', ci), dtype=np.float64)
    dark_h = np.asarray(take(h_mat, 'dark_error_px', hi), dtype=np.float64)
    dark_c = np.asarray(take(c_mat, 'dark_error_px', ci), dtype=np.float64)
    reproj_h = np.asarray(take(h_mat, 'reprojection_px', hi), dtype=np.float64)
    reproj_c = np.asarray(take(c_mat, 'reprojection_px', ci), dtype=np.float64)
    reject_h = np.asarray(take(h_mat, 'h_reject', hi)).reshape(-1)
    reject_c = np.asarray(take(c_mat, 'h_reject', ci)).reshape(-1)

    fail_h = er_h > FAIL30
    fail_c = er_c > FAIL30
    both_ok = (~fail_h) & (~fail_c)
    h_only_fail = fail_h & (~fail_c)
    c_only_fail = (~fail_h) & fail_c
    both_fail = fail_h & fail_c

    loc_h = loc_block(peak_h, dark_h)
    loc_c = loc_block(peak_c, dark_c)
    d_peak = loc_c['peak_rmse_per_frame'] - loc_h['peak_rmse_per_frame']
    d_dark = loc_c['dark_rmse_per_frame'] - loc_h['dark_rmse_per_frame']
    d_gain = ((loc_c['peak_rmse_per_frame'] - loc_c['dark_rmse_per_frame'])
              - (loc_h['peak_rmse_per_frame'] - loc_h['dark_rmse_per_frame']))

    d_eq = eq_c - eq_h
    d_et = et_c - et_h
    d_pose = pose_c - pose_h

    missing = []
    expected_fields = [
        'filename', 'heat_eR', 'heat_eR_HIL', 'heat_eT_norm_HIL', 'heat_pose',
        'peak_error_px', 'dark_error_px', 'dark_step_px', 'reprojection_px',
        'gt_roi_side_px', 'h_reject',
    ]
    for tag, mat in (('H', h_mat), ('CoarseAux', c_mat)):
        for field in expected_fields:
            if field not in mat:
                missing.append('%s.%s.%s' % (tag, domain, field))

    nonfinite = {}
    for tag, arrays in (
        ('H', {'eq': eq_h, 'er': er_h, 'et': et_h, 'pose': pose_h,
               'peak': peak_h, 'dark': dark_h, 'reproj': reproj_h}),
        ('CoarseAux', {'eq': eq_c, 'er': er_c, 'et': et_c, 'pose': pose_c,
                       'peak': peak_c, 'dark': dark_c, 'reproj': reproj_c}),
    ):
        nonfinite[tag] = {k: int((~np.isfinite(v)).sum()) for k, v in arrays.items()}

    # Localization interpretation: compare paired RMSE deltas at peak vs after DARK.
    peak_delta = float(d_peak.mean())
    dark_delta = float(d_dark.mean())
    gain_delta = float(d_gain.mean())
    if abs(peak_delta) >= abs(dark_delta) * 0.5 and np.sign(peak_delta) == np.sign(dark_delta):
        loc_note = ('paired RMSE change is already present at raw peak '
                    'and remains after DARK')
    elif abs(peak_delta) < 0.05 and abs(dark_delta) >= 0.05:
        loc_note = 'paired RMSE change appears mainly after DARK'
    elif np.sign(peak_delta) != np.sign(dark_delta) and abs(dark_delta) > 1e-6:
        loc_note = 'DARK changes the sign or substantially alters the peak RMSE delta'
    else:
        loc_note = ('peak and DARK RMSE deltas differ in magnitude; '
                    'see paired numbers')

    out = {
        'domain': domain,
        'n': n,
        'eq_definition': ('raw heat_eR deg' if domain == 'synthetic'
                          else 'rad2deg(heat_eR_HIL)'),
        'pairing': {k: pair[k] for k in pair if k not in ('h_idx', 'c_idx', 'filenames')},
        'missing_fields': missing,
        'nonfinite_counts': nonfinite,
        'h_reject_sum': {'H': int(np.sum(reject_h)), 'CoarseAux': int(np.sum(reject_c))},
        'full_domain': {
            'H_Eq': float(eq_h.mean()),
            'CoarseAux_Eq': float(eq_c.mean()),
            'delta_Eq_CoarseAux_minus_H': float(d_eq.mean()),
            'expected_H_Eq': EXPECTED_EQ['H'][domain],
            'expected_CoarseAux_Eq': EXPECTED_EQ['CoarseAux'][domain],
            'H_Eq_matches_expected_1e-6': abs(float(eq_h.mean()) - EXPECTED_EQ['H'][domain]) < 1e-6,
            'CoarseAux_Eq_matches_expected_1e-6': abs(
                float(eq_c.mean()) - EXPECTED_EQ['CoarseAux'][domain]) < 1e-6,
            'H_Et': float(et_h.mean()),
            'CoarseAux_Et': float(et_c.mean()),
            'delta_Et': float(d_et.mean()),
            'H_Epose': float(pose_h.mean()),
            'CoarseAux_Epose': float(pose_c.mean()),
            'delta_Epose': float(d_pose.mean()),
            'H_fail30_count': int(fail_h.sum()),
            'CoarseAux_fail30_count': int(fail_c.sum()),
            'H_fail30_share': float(fail_h.mean()),
            'CoarseAux_fail30_share': float(fail_c.mean()),
        },
        'joint_success': {
            'both_success': partition_stats(eq_h, eq_c, both_ok),
            'H_only_fail': partition_stats(eq_h, eq_c, h_only_fail),
            'CoarseAux_only_fail': partition_stats(eq_h, eq_c, c_only_fail),
            'both_fail': partition_stats(eq_h, eq_c, both_fail),
        },
        'localization': {
            'H': {k: loc_h[k] for k in loc_h if not k.endswith('_per_frame')},
            'CoarseAux': {k: loc_c[k] for k in loc_c if not k.endswith('_per_frame')},
            'paired_delta_CoarseAux_minus_H': {
                'peak_rmse': peak_delta,
                'dark_rmse': dark_delta,
                'dark_gain': gain_delta,
                'peak_mean_per_point': float(peak_c.mean() - peak_h.mean()),
                'dark_mean_per_point': float(dark_c.mean() - dark_h.mean()),
                'peak_pck10': float(np.mean(peak_c <= PCK_PX) - np.mean(peak_h <= PCK_PX)),
                'dark_pck10': float(np.mean(dark_c <= PCK_PX) - np.mean(dark_h <= PCK_PX)),
            },
            'interpretation': loc_note,
        },
        'delta_contributions': {
            'Eq': {
                'both_success': contrib(d_eq, both_ok, n),
                'rescued_H_fail_C_success': contrib(d_eq, h_only_fail, n),
                'newly_failed_H_success_C_fail': contrib(d_eq, c_only_fail, n),
                'persist_fail': contrib(d_eq, both_fail, n),
                'sum_contributions': float(d_eq.mean()),
            },
            'Et': {
                'both_success': contrib(d_et, both_ok, n),
                'rescued_H_fail_C_success': contrib(d_et, h_only_fail, n),
                'newly_failed_H_success_C_fail': contrib(d_et, c_only_fail, n),
                'persist_fail': contrib(d_et, both_fail, n),
                'sum_contributions': float(d_et.mean()),
            },
            'Epose': {
                'both_success': contrib(d_pose, both_ok, n),
                'rescued_H_fail_C_success': contrib(d_pose, h_only_fail, n),
                'newly_failed_H_success_C_fail': contrib(d_pose, c_only_fail, n),
                'persist_fail': contrib(d_pose, both_fail, n),
                'sum_contributions': float(d_pose.mean()),
            },
        },
        'Eq_mass': {
            'H': mass_block(eq_h, fail_h),
            'CoarseAux': mass_block(eq_c, fail_c),
        },
    }

    # Lightbox translation concentration / EPnP proxies. Computed for every
    # domain so the JSON is complete; the user question focuses on lightbox.
    reproj_mean_h = reproj_h.mean(axis=1)
    reproj_mean_c = reproj_c.mean(axis=1)
    dark_rmse_h = loc_h['dark_rmse_per_frame']
    dark_rmse_c = loc_c['dark_rmse_per_frame']
    pos_delta = np.maximum(d_et, 0.0)
    pos_sum = float(pos_delta.sum())
    et_c_sum = float(et_c.sum())
    k1pct = int(np.ceil(0.01 * n))

    rank_c = np.argsort(-et_c, kind='mergesort')
    rank_d = np.argsort(-d_et, kind='mergesort')

    def shares_for_rank(order, values, total, ks):
        block = {}
        for label, k in ks:
            idx = order[:k]
            s = float(np.sum(values[idx]))
            block[label] = {
                'k': int(k),
                'sum': s,
                'share': (s / total) if total else None,
            }
        return block

    ks = [('top1', 1), ('top5', 5), ('top10', 10), ('top1pct', k1pct)]

    # Documented EPnP-abnormal proxies. Thresholds are diagnostic cuts, not
    # protocol gates. "Removes degradation" means remaining mean Et delta <= 0
    # or remaining delta is < 10% of the full-domain delta.
    full_delta_et = float(d_et.mean())

    def proxy_eval(name, mask):
        lo = leave_out_delta(et_h, et_c, mask)
        remaining = lo['delta']
        removes = None
        if remaining is not None:
            removes = bool(remaining <= 0.0 or (
                full_delta_et > 0 and remaining < 0.1 * full_delta_et))
        return {
            'name': name,
            'n': int(mask.sum()),
            'share': float(mask.mean()),
            'H_mean_Et_on_proxy': _mean(et_h[mask]),
            'CoarseAux_mean_Et_on_proxy': _mean(et_c[mask]),
            'paired_mean_delta_on_proxy': _mean(d_et[mask]),
            'contribution_to_domain_Et_delta': (
                float(np.sum(d_et[mask]) / n) if n else None),
            'leave_out': lo,
            'removing_removes_Et_degradation': removes,
        }

    nonfinite_mask = (
        (~np.isfinite(eq_h)) | (~np.isfinite(eq_c))
        | (~np.isfinite(et_h)) | (~np.isfinite(et_c))
        | (~np.isfinite(pose_h)) | (~np.isfinite(pose_c))
        | (~np.isfinite(er_h)) | (~np.isfinite(er_c))
    )
    # Very large reprojection: frame-mean > 20 px and > 50 px (H or CoarseAux).
    reproj_gt20 = (reproj_mean_h > 20.0) | (reproj_mean_c > 20.0)
    reproj_gt50 = (reproj_mean_h > 50.0) | (reproj_mean_c > 50.0)
    # Large Et with modest Eq: Et* > 0.05 and Eq* < 5 deg, either model.
    large_et_modest_eq = (
        ((et_h > 0.05) & (eq_h < 5.0)) | ((et_c > 0.05) & (eq_c < 5.0))
    )
    large_et_modest_eq_strict = (
        ((et_h > 0.10) & (eq_h < 5.0)) | ((et_c > 0.10) & (eq_c < 5.0))
    )
    # Modest rotation also as non-fail30, so large-Et frames below 30 deg stay visible.
    large_et_nonfail30 = (
        ((et_h > 0.05) & (~fail_h)) | ((et_c > 0.05) & (~fail_c))
    )
    large_et_eq_lt10 = (
        ((et_h > 0.05) & (eq_h < 10.0)) | ((et_c > 0.05) & (eq_c < 10.0))
    )
    # Large Et with small dark RMSE: Et* > 0.05 and dark RMSE < 10 px.
    large_et_small_dark = (
        ((et_h > 0.05) & (dark_rmse_h < 10.0))
        | ((et_c > 0.05) & (dark_rmse_c < 10.0))
    )
    fail30_either = fail_h | fail_c
    fail30_h_only_mask = fail_h
    fail30_c_only_mask = fail_c

    drop_top = {}
    for k in (1, 5, 10):
        mask = np.zeros(n, dtype=bool)
        mask[rank_c[:k]] = True
        drop_top['top%d_by_CoarseAux_Et' % k] = leave_out_delta(et_h, et_c, mask)

    # fail30 contribution to Et delta
    fail_contrib = {
        'either_fail30': contrib(d_et, fail30_either, n),
        'H_fail30': contrib(d_et, fail_h, n),
        'CoarseAux_fail30': contrib(d_et, fail_c, n),
        'both_success': contrib(d_et, both_ok, n),
        'either_fail30_share_of_delta': (
            float(np.sum(d_et[fail30_either]) / np.sum(d_et))
            if np.sum(d_et) != 0 else None),
        'fail30_dominates_Et_delta': bool(
            abs(np.sum(d_et[fail30_either])) > abs(np.sum(d_et[both_ok]))
        ),
    }

    out['translation'] = {
        'H_Et': float(et_h.mean()),
        'CoarseAux_Et': float(et_c.mean()),
        'delta_Et': full_delta_et,
        'H_Et_dist': dist_block(et_h),
        'CoarseAux_Et_dist': dist_block(et_c),
        'paired_delta_Et_dist': dist_block(d_et),
        'positive_delta_sum': pos_sum,
        'n_positive_delta': int((d_et > 0).sum()),
        'n_negative_delta': int((d_et < 0).sum()),
        'n_zero_delta': int((d_et == 0).sum()),
        'concentration_CoarseAux_Et_sum_ranked_by_CoarseAux_Et': shares_for_rank(
            rank_c, et_c, et_c_sum, ks),
        'concentration_positive_delta_sum_ranked_by_paired_delta': shares_for_rank(
            rank_d, pos_delta, pos_sum, ks),
        'concentration_positive_delta_sum_ranked_by_CoarseAux_Et': shares_for_rank(
            rank_c, pos_delta, pos_sum, ks),
        'leave_out_top_k_by_CoarseAux_Et': drop_top,
        'leave_out_fail30_either': leave_out_delta(et_h, et_c, fail30_either),
        'leave_out_fail30_H': leave_out_delta(et_h, et_c, fail30_h_only_mask),
        'leave_out_fail30_CoarseAux': leave_out_delta(et_h, et_c, fail30_c_only_mask),
        'fail30_Et_delta': fail_contrib,
        'epnp_proxies': {
            'thresholds': {
                'reproj_frame_mean_px': [20.0, 50.0],
                'large_Et': [0.05, 0.10],
                'modest_Eq_deg': [5.0, 10.0],
                'nonfail30_Eq': 'raw heat_eR <= 30',
                'small_dark_rmse_px': 10.0,
                'note': ('Diagnostic cuts only. removing_removes_Et_degradation '
                         'is true if remaining mean Et delta <= 0 or, when the '
                         'full-domain delta is positive, remaining delta is '
                         '< 10% of the full-domain delta.'),
            },
            'nonfinite_pose_or_errors': proxy_eval('nonfinite_pose_or_errors',
                                                   nonfinite_mask),
            'reproj_frame_mean_gt20_either': proxy_eval(
                'reproj_frame_mean_gt20_either', reproj_gt20),
            'reproj_frame_mean_gt50_either': proxy_eval(
                'reproj_frame_mean_gt50_either', reproj_gt50),
            'large_Et_gt0.05_and_Eq_lt5_either': proxy_eval(
                'large_Et_gt0.05_and_Eq_lt5_either', large_et_modest_eq),
            'large_Et_gt0.10_and_Eq_lt5_either': proxy_eval(
                'large_Et_gt0.10_and_Eq_lt5_either', large_et_modest_eq_strict),
            'large_Et_gt0.05_and_Eq_lt10_either': proxy_eval(
                'large_Et_gt0.05_and_Eq_lt10_either', large_et_eq_lt10),
            'large_Et_gt0.05_and_nonfail30_either': proxy_eval(
                'large_Et_gt0.05_and_nonfail30_either', large_et_nonfail30),
            'large_Et_gt0.05_and_dark_rmse_lt10_either': proxy_eval(
                'large_Et_gt0.05_and_dark_rmse_lt10_either', large_et_small_dark),
            'reproj_frame_mean_dist': {
                'H': dist_block(reproj_mean_h),
                'CoarseAux': dist_block(reproj_mean_c),
            },
        },
        'top_frames_by_CoarseAux_Et': [
            {
                'rank': int(i + 1),
                'filename': pair['filenames'][int(idx)],
                'CoarseAux_Et': float(et_c[idx]),
                'H_Et': float(et_h[idx]),
                'delta_Et': float(d_et[idx]),
                'CoarseAux_Eq': float(eq_c[idx]),
                'H_Eq': float(eq_h[idx]),
                'CoarseAux_raw_eR': float(er_c[idx]),
                'H_raw_eR': float(er_h[idx]),
                'CoarseAux_dark_rmse': float(dark_rmse_c[idx]),
                'H_dark_rmse': float(dark_rmse_h[idx]),
                'CoarseAux_reproj_mean': float(reproj_mean_c[idx]),
                'H_reproj_mean': float(reproj_mean_h[idx]),
            }
            for i, idx in enumerate(rank_c[:10])
        ],
        'top_frames_by_paired_Et_delta': [
            {
                'rank': int(i + 1),
                'filename': pair['filenames'][int(idx)],
                'delta_Et': float(d_et[idx]),
                'CoarseAux_Et': float(et_c[idx]),
                'H_Et': float(et_h[idx]),
                'CoarseAux_Eq': float(eq_c[idx]),
                'H_Eq': float(eq_h[idx]),
                'CoarseAux_raw_eR': float(er_c[idx]),
                'H_raw_eR': float(er_h[idx]),
                'CoarseAux_dark_rmse': float(dark_rmse_c[idx]),
                'H_dark_rmse': float(dark_rmse_h[idx]),
                'CoarseAux_reproj_mean': float(reproj_mean_c[idx]),
                'H_reproj_mean': float(reproj_mean_h[idx]),
            }
            for i, idx in enumerate(rank_d[:10])
        ],
    }
    return out


def fmt(x, nd=6):
    if x is None:
        return 'missing'
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    return ('%%.%df' % nd) % float(x)


def render_text(summary):
    lines = []
    lines.append('MiDGeom-H seed2025 vs MiDGeom-CoarseAux seed2025 per-frame comparison')
    lines.append('H: %s' % H_ROOT)
    lines.append('CoarseAux: %s' % C_ROOT)
    lines.append('')
    lines.append('PAIRING')
    for domain in DOMAINS:
        p = summary['domains'][domain]['pairing']
        lines.append(
            '  %s nH=%d nC=%d matched=%d order_equal=%s H_only=%d C_only=%d'
            % (domain, p['n_h'], p['n_c'], p['n_matched'], p['order_equal'],
               p['n_h_only'], p['n_c_only']))
    miss = summary['missing_fields']
    lines.append('MISSING_FIELDS: %s' % ('none' if not miss else ', '.join(miss)))
    lines.append('')

    lines.append('1) JOINT SUCCESS (both raw eR <= 30) AND COMPLEMENTS')
    for domain in DOMAINS:
        d = summary['domains'][domain]
        fd = d['full_domain']
        js = d['joint_success']
        lines.append('  [%s] Eq def=%s' % (domain, d['eq_definition']))
        lines.append(
            '    full Eq H=%s CoarseAux=%s delta=%s  expected H=%s C=%s match=%s/%s'
            % (fmt(fd['H_Eq']), fmt(fd['CoarseAux_Eq']),
               fmt(fd['delta_Eq_CoarseAux_minus_H']),
               fmt(fd['expected_H_Eq']), fmt(fd['expected_CoarseAux_Eq']),
               fd['H_Eq_matches_expected_1e-6'],
               fd['CoarseAux_Eq_matches_expected_1e-6']))
        lines.append(
            '    fail30 H=%d (%.6f) CoarseAux=%d (%.6f)'
            % (fd['H_fail30_count'], fd['H_fail30_share'],
               fd['CoarseAux_fail30_count'], fd['CoarseAux_fail30_share']))
        for name in ('both_success', 'H_only_fail', 'CoarseAux_only_fail', 'both_fail'):
            b = js[name]
            lines.append(
                '    %s n=%d share=%s  H mean/med=%s/%s  C mean/med=%s/%s  paired_delta=%s'
                % (name, b['n'], fmt(b['share']),
                   fmt(b['H_mean_Eq']), fmt(b['H_median_Eq']),
                   fmt(b['CoarseAux_mean_Eq']), fmt(b['CoarseAux_median_Eq']),
                   fmt(b['paired_mean_delta_CoarseAux_minus_H'])))
    lines.append('')

    lines.append('2) HEATMAP RAW PEAK vs DARK')
    for domain in DOMAINS:
        loc = summary['domains'][domain]['localization']
        for tag in ('H', 'CoarseAux'):
            b = loc[tag]
            lines.append(
                '  [%s %s] peak_rmse=%s dark_rmse=%s peak_pt=%s dark_pt=%s '
                'PCK10 peak/dark=%s/%s DARK_gain=%s'
                % (domain, tag,
                   fmt(b['peak_rmse_frame_mean']), fmt(b['dark_rmse_frame_mean']),
                   fmt(b['peak_mean_per_point']), fmt(b['dark_mean_per_point']),
                   fmt(b['peak_pck10']), fmt(b['dark_pck10']),
                   fmt(b['dark_gain_rmse'])))
        dd = loc['paired_delta_CoarseAux_minus_H']
        lines.append(
            '  [%s delta C-H] peak_rmse=%s dark_rmse=%s DARK_gain=%s '
            'peak_pt=%s dark_pt=%s PCK10 peak/dark=%s/%s'
            % (domain, fmt(dd['peak_rmse']), fmt(dd['dark_rmse']),
               fmt(dd['dark_gain']), fmt(dd['peak_mean_per_point']),
               fmt(dd['dark_mean_per_point']), fmt(dd['peak_pck10']),
               fmt(dd['dark_pck10'])))
        lines.append('  [%s] %s' % (domain, loc['interpretation']))
    lines.append('')

    lines.append('3) PARTITION CONTRIBUTIONS TO MEAN DELTA (C-H); contrib=sum(delta_i)/N')
    for domain in DOMAINS:
        dc = summary['domains'][domain]['delta_contributions']
        for metric in ('Eq', 'Et', 'Epose'):
            block = dc[metric]
            lines.append('  [%s %s] full_delta=%s' % (
                domain, metric, fmt(block['sum_contributions'])))
            for name in ('both_success', 'rescued_H_fail_C_success',
                         'newly_failed_H_success_C_fail', 'persist_fail'):
                b = block[name]
                lines.append(
                    '    %s n=%d sum_delta=%s contrib=%s part_mean_delta=%s'
                    % (name, b['n'], fmt(b['sum_delta']),
                       fmt(b['contribution_to_domain_mean_delta']),
                       fmt(b['partition_mean_delta'])))
        mass = summary['domains'][domain]['Eq_mass']
        for tag in ('H', 'CoarseAux'):
            m = mass[tag]
            lines.append(
                '  [%s %s mass] fail30 frames share=%s Eq-sum share=%s  '
                'nonfail frames share=%s Eq-sum share=%s  '
                'meanEq fail/nonfail=%s/%s'
                % (domain, tag,
                   fmt(m['share_fail30_frames']), fmt(m['share_Eq_sum_fail30']),
                   fmt(m['share_nonfail30_frames']),
                   fmt(m['share_Eq_sum_nonfail30']),
                   fmt(m['mean_Eq_fail30']), fmt(m['mean_Eq_nonfail30'])))
    lines.append('')

    lines.append('4) LIGHTBOX TRANSLATION / EPnP-ABNORMAL PROXIES')
    t = summary['domains']['lightbox']['translation']
    lines.append('  LB Et H=%s CoarseAux=%s delta=%s' % (
        fmt(t['H_Et']), fmt(t['CoarseAux_Et']), fmt(t['delta_Et'])))
    for tag, key in (('H', 'H_Et_dist'), ('CoarseAux', 'CoarseAux_Et_dist'),
                     ('delta', 'paired_delta_Et_dist')):
        b = t[key]
        lines.append(
            '  LB Et %s median=%s p95=%s p99=%s max=%s mean=%s'
            % (tag, fmt(b['median']), fmt(b['p95']), fmt(b['p99']),
               fmt(b['max']), fmt(b['mean'])))
    lines.append(
        '  paired delta signs: +%d / -%d / 0=%d  positive_delta_sum=%s'
        % (t['n_positive_delta'], t['n_negative_delta'], t['n_zero_delta'],
           fmt(t['positive_delta_sum'])))
    lines.append('  concentration of CoarseAux Et sum, ranked by CoarseAux Et:')
    for label, b in t['concentration_CoarseAux_Et_sum_ranked_by_CoarseAux_Et'].items():
        lines.append('    %s k=%d share=%s sum=%s' % (
            label, b['k'], fmt(b['share']), fmt(b['sum'])))
    lines.append('  concentration of positive delta sum, ranked by paired delta:')
    for label, b in t['concentration_positive_delta_sum_ranked_by_paired_delta'].items():
        lines.append('    %s k=%d share=%s sum=%s' % (
            label, b['k'], fmt(b['share']), fmt(b['sum'])))
    lines.append('  concentration of positive delta sum, ranked by CoarseAux Et:')
    for label, b in t['concentration_positive_delta_sum_ranked_by_CoarseAux_Et'].items():
        lines.append('    %s k=%d share=%s sum=%s' % (
            label, b['k'], fmt(b['share']), fmt(b['sum'])))
    lines.append('  leave-out mean Et:')
    for name, b in t['leave_out_top_k_by_CoarseAux_Et'].items():
        lines.append(
            '    %s removed=%d kept=%d H=%s C=%s delta=%s'
            % (name, b['n_removed'], b['n_kept'], fmt(b['H_mean_Et']),
               fmt(b['CoarseAux_mean_Et']), fmt(b['delta'])))
    for name in ('leave_out_fail30_either', 'leave_out_fail30_H',
                 'leave_out_fail30_CoarseAux'):
        b = t[name]
        lines.append(
            '    %s removed=%d kept=%d H=%s C=%s delta=%s'
            % (name, b['n_removed'], b['n_kept'], fmt(b['H_mean_Et']),
               fmt(b['CoarseAux_mean_Et']), fmt(b['delta'])))
    fdlt = t['fail30_Et_delta']
    lines.append(
        '  fail30 Et delta: either contrib=%s share_of_full_delta=%s dominates=%s'
        % (fmt(fdlt['either_fail30']['contribution_to_domain_mean_delta']),
           fmt(fdlt['either_fail30_share_of_delta']),
           fdlt['fail30_dominates_Et_delta']))
    lines.append(
        '    both_success contrib=%s  H_fail30 contrib=%s  C_fail30 contrib=%s'
        % (fmt(fdlt['both_success']['contribution_to_domain_mean_delta']),
           fmt(fdlt['H_fail30']['contribution_to_domain_mean_delta']),
           fmt(fdlt['CoarseAux_fail30']['contribution_to_domain_mean_delta'])))
    lines.append('  EPnP-abnormal proxies (lightbox):')
    for key, b in t['epnp_proxies'].items():
        if key in ('thresholds', 'reproj_frame_mean_dist'):
            continue
        lo = b['leave_out']
        lines.append(
            '    %s n=%d share=%s  C_Et_mean=%s  delta_on=%s  contrib=%s  '
            'leaveout_delta=%s  removes_degradation=%s'
            % (key, b['n'], fmt(b['share']),
               fmt(b['CoarseAux_mean_Et_on_proxy']),
               fmt(b['paired_mean_delta_on_proxy']),
               fmt(b['contribution_to_domain_Et_delta']),
               fmt(lo['delta']), b['removing_removes_Et_degradation']))
    rd = t['epnp_proxies']['reproj_frame_mean_dist']
    for tag in ('H', 'CoarseAux'):
        b = rd[tag]
        lines.append(
            '    reproj_mean %s median=%s p95=%s p99=%s max=%s'
            % (tag, fmt(b['median']), fmt(b['p95']), fmt(b['p99']), fmt(b['max'])))
    lines.append('  top-10 lightbox frames by CoarseAux Et*:')
    for row in t['top_frames_by_CoarseAux_Et']:
        lines.append(
            '    #%d %s C_Et=%s H_Et=%s dEt=%s C_Eq=%s H_Eq=%s C_raw=%s H_raw=%s '
            'C_darkRMSE=%s C_reproj=%s'
            % (row['rank'], row['filename'], fmt(row['CoarseAux_Et']),
               fmt(row['H_Et']), fmt(row['delta_Et']), fmt(row['CoarseAux_Eq']),
               fmt(row['H_Eq']), fmt(row['CoarseAux_raw_eR']),
               fmt(row['H_raw_eR']), fmt(row['CoarseAux_dark_rmse']),
               fmt(row['CoarseAux_reproj_mean'])))
    lines.append('  top-10 lightbox frames by paired Et* delta:')
    for row in t['top_frames_by_paired_Et_delta']:
        lines.append(
            '    #%d %s dEt=%s C_Et=%s H_Et=%s C_Eq=%s H_Eq=%s C_raw=%s H_raw=%s '
            'C_darkRMSE=%s C_reproj=%s'
            % (row['rank'], row['filename'], fmt(row['delta_Et']),
               fmt(row['CoarseAux_Et']), fmt(row['H_Et']),
               fmt(row['CoarseAux_Eq']), fmt(row['H_Eq']),
               fmt(row['CoarseAux_raw_eR']), fmt(row['H_raw_eR']),
               fmt(row['CoarseAux_dark_rmse']),
               fmt(row['CoarseAux_reproj_mean'])))
    lines.append('')
    lines.append('JSON: %s' % osp.join(OUT_DIR, 'summary.json'))
    return '\n'.join(lines) + '\n'


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {
        'comparison': 'MiDGeom-H seed2025 vs MiDGeom-CoarseAux seed2025',
        'H_root': H_ROOT,
        'CoarseAux_root': C_ROOT,
        'pairing_rule': 'filename',
        'keep_all_n': True,
        'fail30_definition': 'raw heat_eR > 30',
        'eq_star': 'HIL: rad2deg(heat_eR_HIL); synthetic: raw heat_eR',
        'domains': {},
        'missing_fields': [],
    }
    for domain in DOMAINS:
        h_mat = load_mat(osp.join(H_ROOT, domain, 'per_sample_performance.mat'))
        c_mat = load_mat(osp.join(C_ROOT, domain, 'per_sample_performance.mat'))
        block = analyze_domain(domain, h_mat, c_mat)
        summary['domains'][domain] = block
        summary['missing_fields'].extend(block['missing_fields'])
    summary['missing_fields'] = sorted(set(summary['missing_fields']))

    json_path = osp.join(OUT_DIR, 'summary.json')
    txt_path = osp.join(OUT_DIR, 'summary.txt')
    with open(json_path, 'w') as f:
        json.dump(jsonable(summary), f, indent=2, sort_keys=False)
        f.write('\n')
    text = render_text(summary)
    with open(txt_path, 'w') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
