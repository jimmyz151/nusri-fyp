"""Offline analysis for the pair-R arm (no training, no inference, no raw data).

Works only on already-saved ``per_sample_performance.mat`` files from an
authorized evaluation.  It implements the prepared diagnostics for the R
report contract:

- pair assignment costs C_id / C_swap for the four fixed body pairs, body RMSE
  fixed vs per-pair minimum, count of pairs where C_swap < C_id, and per-frame
  frequency of multiple pairs simultaneously better, stratified by GT pair
  spacing (small spacing means projection overlap; interpret cautiously);
- paired frame comparison against the same-seed D2-B control by domain and
  unique filename (heat_eR already in degrees; never converted again), with
  rescued / new / persistent failures;
- dark_error_px count of points > 10 input crop pixels per frame (0..11),
  stratified by raw fail30;
- report-convention summaries: fail30 (>30 deg strict), >90, >150, P95/P99,
  worst ceil(5% * n_valid) mean, reject, invalid solve, coverage, total failure.

Missing fields are returned as ``missing``; nothing is estimated or replaced.
Missing, duplicate, rejected, or non-finite samples are counted separately and
are never dropped from the denominator or treated as successes.  Historical
mats without pair fields stay ``missing``; this script never launches a retest.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import math
import os

import numpy as np
from scipy.io import loadmat

from utils.experiment_paths import table_dir

PAIR_I = (0, 1, 4, 5)
PAIR_J = (2, 3, 6, 7)
PAIR_SPACING_BINS = ((0.0, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 10.0),
                     (10.0, float('inf')))
MISSING = 'missing'
HIL_THRESHOLD_Q_DEG = 0.169


def _read_mat(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        return loadmat(path, squeeze_me=False)
    except Exception:
        return None


def _field(mat, name):
    if mat is None or name not in mat:
        return None
    return mat[name]


def _as_1d(value):
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.dtype == object:
        if arr.size == 0:
            return None
        try:
            return np.asarray([np.asarray(x).squeeze() for x in arr.ravel()],
                              dtype=np.float64)
        except Exception:
            return None
    return arr.reshape(-1)


def _as_names(value):
    if value is None:
        return None
    arr = np.asarray(value)
    names = []
    for item in arr.ravel():
        if isinstance(item, np.ndarray):
            item = item.squeeze()
        if isinstance(item, bytes):
            item = item.decode('utf-8', errors='replace')
        names.append(str(item))
    return names


def _as_matrix(value, width=None):
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1:
        if width is not None and arr.size % width == 0:
            arr = arr.reshape(-1, width)
        elif arr.size == 0:
            arr = arr.reshape(0, width or 1)
        else:
            arr = arr.reshape(1, -1)
    return arr


def _all_finite_mean(values, n_expected=None):
    """Mean over the full vector; non-finite entries make the mean missing."""
    if values is None:
        return MISSING
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return MISSING
    if n_expected is not None and int(arr.size) != int(n_expected):
        return MISSING
    if not np.isfinite(arr).all():
        return MISSING
    return float(arr.mean())


def _reject_mask(mat, n_records):
    reject_raw = _as_1d(_field(mat, 'h_reject'))
    if reject_raw is None:
        return None, MISSING
    if int(reject_raw.size) != int(n_records):
        return None, MISSING
    mask = reject_raw.astype(bool)
    return mask, int(mask.sum())


def _eq_star_deg(eh, n_total):
    """E_q* from stored HIL rotation error in radians; convert once to degrees."""
    if eh is None:
        return MISSING
    mean_rad = _all_finite_mean(eh, n_expected=n_total)
    if mean_rad == MISSING:
        return MISSING
    return float(np.rad2deg(mean_rad))


def _heat_er_unit_check(raw, eh):
    """Confirm heat_eR is degrees by matching stored HIL radians."""
    if raw is None or eh is None:
        return {'status': MISSING, 'reason': 'heat_eR_or_HIL_missing'}
    raw = np.asarray(raw, dtype=np.float64).reshape(-1)
    eh = np.asarray(eh, dtype=np.float64).reshape(-1)
    if raw.size == 0 or raw.size != eh.size:
        return {'status': MISSING, 'reason': 'length_mismatch'}
    finite = np.isfinite(raw) & np.isfinite(eh)
    if not finite.any():
        return {'status': MISSING, 'reason': 'no_finite_pair'}
    raw_f = raw[finite]
    eh_f = eh[finite]
    recon_raw = np.deg2rad(raw_f)
    recon_hil = np.where(raw_f < HIL_THRESHOLD_Q_DEG, 0.0, recon_raw)
    err_raw = float(np.max(np.abs(eh_f - recon_raw)))
    err_hil = float(np.max(np.abs(eh_f - recon_hil)))
    matched = (err_raw <= 1e-9) or (err_hil <= 1e-9)
    return {
        'status': 'ok' if matched else 'mismatch',
        'heat_eR_unit': 'deg',
        'heat_eR_HIL_unit': 'rad',
        'max_abs_vs_deg2rad_raw': err_raw,
        'max_abs_vs_hil_threshold': err_hil,
        'n_checked': int(finite.sum()),
        'n_skipped_nonfinite': int((~finite).sum()),
    }


def _tail_summary(raw, n_total):
    raw = np.asarray(raw, dtype=np.float64).reshape(-1) if raw is not None else None
    if raw is None or raw.size == 0:
        return {'status': MISSING}
    finite = np.isfinite(raw)
    valid = raw[finite]
    denom = int(n_total) if n_total and n_total > 0 else int(raw.size)
    n_nonfinite = int((~finite).sum())
    out = {
        'n_total': denom,
        'n_valid_raw': int(valid.size),
        'n_nonfinite_raw': n_nonfinite,
    }
    if valid.size == 0:
        out.update({
            'p95_deg': MISSING, 'p99_deg': MISSING, 'worst5pct_mean_deg': MISSING,
        })
    else:
        k = int(math.ceil(0.05 * valid.size))
        worst = float(np.sort(valid)[-k:].mean())
        out.update({
            'raw_mean_deg': float(valid.mean()),
            'p95_deg': float(np.percentile(valid, 95)),
            'p99_deg': float(np.percentile(valid, 99)),
            'worst5pct_mean_deg': worst,
            'worst5pct_k': k,
        })
    # fail30 uses raw angular error in degrees; never convert again.
    # Non-finite values stay in n_total and are not counted as > threshold.
    for threshold, label in ((30.0, 'fail30'), (90.0, 'fail90'),
                             (150.0, 'fail150')):
        count = int(np.sum(finite & (raw > threshold)))
        out[f'{label}_count'] = count
        out[f'{label}_rate'] = float(count / denom) if denom else 0.0
    return out


def report_convention_metrics(mat):
    """Domain report metrics from a per_sample_performance.mat."""
    if mat is None:
        return {'status': MISSING}
    raw = _as_1d(_field(mat, 'heat_eR'))
    final_pose = _as_1d(_field(mat, 'final_pose'))
    eh = _as_1d(_field(mat, 'heat_eR_HIL'))
    et = _as_1d(_field(mat, 'heat_eT_norm_HIL'))
    if raw is None:
        return {'status': MISSING, 'missing_fields': ['heat_eR']}

    n_total = int(raw.size)
    reject_mask, reject_count = _reject_mask(mat, n_total)
    raw_finite = np.isfinite(raw)
    pose_finite = (np.isfinite(final_pose) if final_pose is not None
                   and final_pose.size == n_total else None)
    hil_finite = (np.isfinite(eh) if eh is not None and eh.size == n_total
                  else None)
    invalid_mask = ~raw_finite
    if pose_finite is not None:
        invalid_mask = invalid_mask | ~pose_finite
    if hil_finite is not None:
        invalid_mask = invalid_mask | ~hil_finite
    rejected_mask = (reject_mask if reject_mask is not None
                     else np.zeros(n_total, dtype=bool))
    valid_mask = (~invalid_mask) & ~rejected_mask
    n_valid = int(np.sum(valid_mask))
    coverage = float(n_valid / n_total) if n_total else 0.0
    fail30_mask = raw_finite & (raw > 30.0)
    full_failure_count = int(np.sum(rejected_mask | invalid_mask | fail30_mask))
    n_valid_raw = int(raw_finite.sum())
    out = {
        'n': n_total,
        'reject': reject_count,
        'invalid_solve': int(invalid_mask.sum()),
        'n_nonfinite_raw': int((~raw_finite).sum()),
        'coverage': coverage,
        'full_failure_count': full_failure_count,
        'full_failure_rate': float(full_failure_count / n_total) if n_total else 0.0,
        'E_q_star_deg': _eq_star_deg(eh, n_total),
        'E_q_star_source': ('heat_eR_HIL' if eh is not None else MISSING),
        'E_t_star': _all_finite_mean(et, n_expected=n_total) if et is not None
                    else MISSING,
        'E_pose_star': (_all_finite_mean(final_pose, n_expected=n_total)
                        if final_pose is not None else MISSING),
        'raw_deg': (float(np.mean(raw[raw_finite])) if n_valid_raw else MISSING),
        'heat_eR_unit': 'deg',
        'heat_eR_unit_check': _heat_er_unit_check(raw, eh),
        'fail30_definition': 'raw heat_eR > 30 deg; denominator is full n',
    }
    if eh is None:
        out['missing_fields'] = ['heat_eR_HIL']
        out['E_q_star_deg'] = MISSING
    out.update(_tail_summary(raw, n_total))
    return out


def pair_cost_summary(mat):
    """C_id / C_swap body-pair diagnostics; missing fields stay missing."""
    if mat is None:
        return {'status': MISSING, 'reason': 'mat_missing'}
    needed = ('pair_c_id_px2', 'pair_c_swap_px2', 'pair_gt_spacing_px')
    missing = [k for k in needed if k not in mat]
    if missing:
        return {'status': MISSING, 'missing_fields': missing}
    c_id = _as_matrix(mat['pair_c_id_px2'], width=4)
    c_swap = _as_matrix(mat['pair_c_swap_px2'], width=4)
    spacing = _as_matrix(mat['pair_gt_spacing_px'], width=4)
    if c_id is None or c_swap is None or spacing is None:
        return {'status': MISSING, 'missing_fields': list(needed)}
    n = min(c_id.shape[0], c_swap.shape[0], spacing.shape[0])
    c_id, c_swap, spacing = c_id[:n], c_swap[:n], spacing[:n]
    if n == 0:
        return {'status': MISSING, 'reason': 'empty'}
    present = np.isfinite(c_id) & np.isfinite(c_swap) & np.isfinite(spacing)
    n_nonfinite_pairs = int((~present).sum())
    swap_better = present & (c_swap < c_id)
    frame_present = present.all(axis=1)
    n_nonfinite_frames = int((~frame_present).sum())
    if not frame_present.any():
        return {
            'status': MISSING,
            'reason': 'no_finite_pair_costs',
            'n_frames': int(n),
            'n_nonfinite_pairs': n_nonfinite_pairs,
            'n_nonfinite_frames': n_nonfinite_frames,
        }
    c_id_f = np.where(present, c_id, np.nan)
    c_swap_f = np.where(present, c_swap, np.nan)
    # Keep the original n as the frame denominator; non-finite frames stay listed.
    fixed_frame_rmse = np.sqrt(np.nansum(c_id_f, axis=1) / 8.0)
    min_frame_rmse = np.sqrt(np.nansum(np.minimum(c_id_f, c_swap_f), axis=1) / 8.0)
    fixed_frame_rmse = np.where(frame_present, fixed_frame_rmse, np.nan)
    min_frame_rmse = np.where(frame_present, min_frame_rmse, np.nan)
    per_frame_count = swap_better.sum(axis=1)
    strata = []
    for lo, hi in PAIR_SPACING_BINS:
        mask = present & (spacing >= lo) & (spacing < hi)
        count = int(mask.sum())
        swap_count = int((swap_better & mask).sum())
        strata.append({
            'spacing_px': [lo, (None if math.isinf(hi) else hi)],
            'n_pairs': count,
            'swap_better_count': swap_count,
            'swap_better_rate': (float(swap_count / count) if count else MISSING),
            'mean_c_id_px2': (float(c_id[mask].mean()) if count else MISSING),
            'mean_c_min_px2': (float(np.minimum(c_id, c_swap)[mask].mean())
                               if count else MISSING),
        })
    finite_fixed = fixed_frame_rmse[frame_present]
    finite_min = min_frame_rmse[frame_present]
    return {
        'status': 'ok',
        'n_frames': int(n),
        'n_pairs': int(present.sum()),
        'n_nonfinite_pairs': n_nonfinite_pairs,
        'n_nonfinite_frames': n_nonfinite_frames,
        'fixed_body_rmse_px_frame_mean': float(finite_fixed.mean()),
        'fixed_body_rmse_px_frame_median': float(np.median(finite_fixed)),
        'fixed_body_rmse_px_pooled': float(np.sqrt(
            np.mean(np.nansum(c_id_f[frame_present], axis=1) / 8.0))),
        'min_body_rmse_px_frame_mean': float(finite_min.mean()),
        'min_body_rmse_px_frame_median': float(np.median(finite_min)),
        'min_body_rmse_px_pooled': float(np.sqrt(
            np.mean(np.nansum(np.minimum(c_id_f, c_swap_f)[frame_present],
                              axis=1) / 8.0))),
        'swap_better_count': int(swap_better.sum()),
        'swap_better_rate_per_pair': float(
            swap_better.sum() / max(1, present.sum())),
        'frames_with_any_swap_better': int(np.sum(per_frame_count >= 1)),
        'frames_with_any_swap_better_rate': float(
            np.mean(per_frame_count[frame_present] >= 1)),
        'frames_with_multi_swap_better': int(np.sum(per_frame_count >= 2)),
        'frames_with_multi_swap_better_rate': float(
            np.mean(per_frame_count[frame_present] >= 2)),
        'per_frame_swap_better_histogram': {
            str(k): int(np.sum(per_frame_count[frame_present] == k))
            for k in range(5)},
        'by_gt_spacing': strata,
        'note': ('GT spacing is in crop px; small spacing means projected '
                 'overlap; interpret C_swap<C_id cautiously. Diagnostic only, '
                 'no GT correction or prediction replacement. Non-finite pair '
                 'costs are counted separately and are not treated as swaps.'),
    }


def _frame_map(mat):
    """Return names, unique-once index, duplicate names, extra duplicate count."""
    names = _as_names(_field(mat, 'filename'))
    if names is None:
        return None
    if len(names) == 1 and isinstance(_field(mat, 'filename'), str):
        names = [names[0]]
    counts = {}
    first = {}
    for i, name in enumerate(names):
        counts[name] = counts.get(name, 0) + 1
        if name not in first:
            first[name] = i
    unique_index = {name: idx for name, idx in first.items() if counts[name] == 1}
    duplicate_names = sorted(name for name, c in counts.items() if c > 1)
    extra_count = int(sum(c - 1 for c in counts.values() if c > 1))
    return names, unique_index, duplicate_names, extra_count, counts


def _dark_histogram(mat, fail30_mask=None):
    dark = _as_matrix(_field(mat, 'dark_error_px'), width=11)
    if dark is None:
        return {'status': MISSING, 'missing_fields': ['dark_error_px']}
    finite_pts = np.isfinite(dark)
    n_nonfinite_frames = int((~finite_pts.all(axis=1)).sum())
    counts = np.where(finite_pts, dark > 10.0, False).sum(axis=1).astype(int)
    out = {
        'all': {str(k): int(np.sum(counts == k)) for k in range(12)},
        'n_frames': int(dark.shape[0]),
        'n_nonfinite_frames': n_nonfinite_frames,
    }
    if fail30_mask is not None and len(fail30_mask) >= len(counts):
        mask = np.asarray(fail30_mask[:len(counts)], dtype=bool)
        out['fail30_true'] = {
            str(k): int(np.sum(counts[mask] == k)) for k in range(12)}
        out['fail30_false'] = {
            str(k): int(np.sum(counts[~mask] == k)) for k in range(12)}
        out['fail30_true_n'] = int(mask.sum())
        out['fail30_false_n'] = int((~mask).sum())
    return out


def _fail30_identities(ref_count, candidate_count, rescued, new_fail, persistent):
    return {
        'ref_equals_rescued_plus_persistent':
            int(ref_count) == int(rescued) + int(persistent),
        'candidate_equals_new_plus_persistent':
            int(candidate_count) == int(new_fail) + int(persistent),
        'delta_equals_new_minus_rescued':
            (int(candidate_count) - int(ref_count)
             == int(new_fail) - int(rescued)),
    }


def paired_comparison(ref_mat, new_mat):
    """Pair same-seed D2-B vs R frames by unique filename, in heat_eR degrees."""
    if ref_mat is None or new_mat is None:
        return {'status': MISSING, 'reason': 'mat_missing'}
    ref_err = _as_1d(_field(ref_mat, 'heat_eR'))
    new_err = _as_1d(_field(new_mat, 'heat_eR'))
    if ref_err is None or new_err is None:
        return {'status': MISSING, 'missing_fields': ['heat_eR']}
    ref_map = _frame_map(ref_mat)
    new_map = _frame_map(new_mat)
    if ref_map is None or new_map is None:
        return {'status': MISSING, 'missing_fields': ['filename']}
    ref_names, ref_index, ref_dup_names, ref_dup_extra, _ = ref_map
    new_names, new_index, new_dup_names, new_dup_extra, _ = new_map
    if len(ref_names) != len(ref_err) or len(new_names) != len(new_err):
        return {
            'status': MISSING,
            'reason': 'length_mismatch',
            'ref_len': [len(ref_names), int(ref_err.size)],
            'new_len': [len(new_names), int(new_err.size)],
        }

    n_ref = int(ref_err.size)
    n_new = int(new_err.size)
    ref_reject_mask, ref_reject_count = _reject_mask(ref_mat, n_ref)
    new_reject_mask, new_reject_count = _reject_mask(new_mat, n_new)
    ref_nonfinite = ~np.isfinite(ref_err)
    new_nonfinite = ~np.isfinite(new_err)

    common = sorted(set(ref_index) & set(new_index))
    only_ref = sorted(set(ref_index) - set(new_index))
    only_new = sorted(set(new_index) - set(ref_index))
    unpaired_dup = sorted(set(ref_dup_names) | set(new_dup_names))

    base = {
        'n_ref': n_ref,
        'n_candidate': n_new,
        'n_common': int(len(common)),
        'only_ref_missing_in_new': len(only_ref),
        'only_new_missing_in_ref': len(only_new),
        'missing_ref_names_sample': only_ref[:10],
        'missing_new_names_sample': only_new[:10],
        'duplicates_ref': int(ref_dup_extra),
        'duplicates_new': int(new_dup_extra),
        'duplicate_names_ref': ref_dup_names[:20],
        'duplicate_names_new': new_dup_names[:20],
        'unpaired_duplicate_names': unpaired_dup[:20],
        'n_unpaired_duplicate_names': int(len(unpaired_dup)),
        'reject_ref': ref_reject_count,
        'reject_candidate': new_reject_count,
        'n_nonfinite_ref': int(ref_nonfinite.sum()),
        'n_nonfinite_candidate': int(new_nonfinite.sum()),
        'heat_eR_unit': 'deg',
        'fail30_definition': 'raw heat_eR > 30 deg',
    }
    if not common:
        base.update({
            'status': 'ok',
            'n_paired_valid': 0,
            'fully_paired_all_valid': False,
            'ref_fail30_count': 0,
            'candidate_fail30_count': 0,
            'rescued_fail30_count': 0,
            'new_fail30_count': 0,
            'persistent_fail30_count': 0,
            'both_ok_count': 0,
            'n_invalid_pair': 0,
            'fail30_identities': MISSING,
        })
        return base

    idx_ref = np.asarray([ref_index[n] for n in common], dtype=np.int64)
    idx_new = np.asarray([new_index[n] for n in common], dtype=np.int64)
    e_ref = ref_err[idx_ref]
    e_new = new_err[idx_new]
    ref_finite = np.isfinite(e_ref)
    new_finite = np.isfinite(e_new)
    if ref_reject_mask is None:
        ref_rej = np.zeros(len(common), dtype=bool)
        ref_reject_known = False
    else:
        ref_rej = ref_reject_mask[idx_ref]
        ref_reject_known = True
    if new_reject_mask is None:
        new_rej = np.zeros(len(common), dtype=bool)
        new_reject_known = False
    else:
        new_rej = new_reject_mask[idx_new]
        new_reject_known = True

    invalid_pair = (~ref_finite) | (~new_finite) | ref_rej | new_rej
    valid_pair = ~invalid_pair
    # fail30 is strict raw angular error > 30 deg; invalid pairs are not OK.
    ref_f30 = valid_pair & (e_ref > 30.0)
    new_f30 = valid_pair & (e_new > 30.0)
    rescued = valid_pair & ref_f30 & ~new_f30
    new_fail = valid_pair & ~ref_f30 & new_f30
    persistent = valid_pair & ref_f30 & new_f30
    both_ok = valid_pair & ~ref_f30 & ~new_f30

    fully_paired = (
        len(only_ref) == 0 and len(only_new) == 0
        and ref_dup_extra == 0 and new_dup_extra == 0
        and len(common) == n_ref and len(common) == n_new
    )
    all_valid = (
        bool(valid_pair.all())
        and int(ref_nonfinite.sum()) == 0
        and int(new_nonfinite.sum()) == 0
        and ref_reject_known and new_reject_known
        and ref_reject_count == 0 and new_reject_count == 0
    )
    fully_paired_all_valid = bool(fully_paired and all_valid)

    ref_fail30_count = int(ref_f30.sum())
    candidate_fail30_count = int(new_f30.sum())
    rescued_fail30_count = int(rescued.sum())
    new_fail30_count = int(new_fail.sum())
    persistent_fail30_count = int(persistent.sum())
    both_ok_count = int(both_ok.sum())
    identities = _fail30_identities(
        ref_fail30_count, candidate_fail30_count, rescued_fail30_count,
        new_fail30_count, persistent_fail30_count)

    out = dict(base)
    out.update({
        'status': 'ok',
        'n_paired_valid': int(valid_pair.sum()),
        'n_invalid_pair': int(invalid_pair.sum()),
        'invalid_pair_files': [common[i] for i in np.where(invalid_pair)[0][:50]],
        'fully_paired': bool(fully_paired),
        'all_valid': bool(all_valid),
        'fully_paired_all_valid': fully_paired_all_valid,
        'ref_fail30_count': ref_fail30_count,
        'candidate_fail30_count': candidate_fail30_count,
        'rescued_fail30_count': rescued_fail30_count,
        'rescued_files': [common[i] for i in np.where(rescued)[0][:50]],
        'new_fail30_count': new_fail30_count,
        'new_fail_files': [common[i] for i in np.where(new_fail)[0][:50]],
        'persistent_fail30_count': persistent_fail30_count,
        'persistent_fail_files': [common[i] for i in np.where(persistent)[0][:50]],
        'both_ok_count': both_ok_count,
        'fail30_identities': identities,
        'fail30_identities_hold': (
            bool(all(identities.values())) if fully_paired_all_valid
            else MISSING),
        'paired_mean_diff_deg': (float(np.mean(e_new[valid_pair] - e_ref[valid_pair]))
                                 if valid_pair.any() else MISSING),
        'n_ref_fail30_full': int(np.sum(np.isfinite(ref_err) & (ref_err > 30.0))),
        'n_candidate_fail30_full': int(
            np.sum(np.isfinite(new_err) & (new_err > 30.0))),
    })
    new_fail30_mask = np.zeros(len(new_err), dtype=bool)
    new_fail30_mask[idx_new] = new_f30
    ref_fail30_mask = np.zeros(len(ref_err), dtype=bool)
    ref_fail30_mask[idx_ref] = ref_f30
    out['dark_error_px_gt10_new_by_fail30'] = _dark_histogram(
        new_mat, new_fail30_mask)
    out['dark_error_px_gt10_ref_by_fail30'] = _dark_histogram(
        ref_mat, ref_fail30_mask)
    return out


def analyze_domain(new_mat_path, ref_mat_path=None):
    new_mat = _read_mat(new_mat_path)
    ref_mat = _read_mat(ref_mat_path) if ref_mat_path else None
    candidate_pair = pair_cost_summary(new_mat)
    reference_pair = (pair_cost_summary(ref_mat) if ref_mat_path
                      else {'status': MISSING, 'reason': 'no_reference'})
    out = {
        'report_metrics': report_convention_metrics(new_mat),
        'report_metrics_reference': (
            report_convention_metrics(ref_mat) if ref_mat_path
            else {'status': MISSING, 'reason': 'no_reference'}),
        'pair_costs': candidate_pair,
        'pair_costs_candidate': candidate_pair,
        'pair_costs_reference': reference_pair,
        'paired_vs_reference': (paired_comparison(ref_mat, new_mat)
                                if ref_mat_path else {'status': MISSING,
                                                      'reason': 'no_reference'}),
    }
    return out


def analyze_runs(run_dir, ref_dir, domains, subdir=''):
    out = {}
    for domain in domains:
        new_path = os.path.join(run_dir, subdir, domain,
                                'per_sample_performance.mat') if subdir else \
            os.path.join(run_dir, domain, 'per_sample_performance.mat')
        ref_path = (os.path.join(ref_dir, subdir, domain,
                                 'per_sample_performance.mat') if subdir else
                    os.path.join(ref_dir, domain, 'per_sample_performance.mat'))
        out[domain] = analyze_domain(
            new_path if os.path.isfile(new_path) else None,
            ref_path if os.path.isfile(ref_path) else None)
        for key in ('report_metrics', 'report_metrics_reference',
                    'pair_costs', 'pair_costs_candidate',
                    'pair_costs_reference', 'paired_vs_reference'):
            block = out[domain][key]
            if isinstance(block, dict) and block.get('status') == MISSING:
                block.setdefault('paths', {'new': new_path, 'ref': ref_path})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default=None, help='R experiment name under results/tables')
    ap.add_argument('--reference', default=None,
                    help='same-seed D2-B experiment name under results/tables')
    ap.add_argument('--run-dir', default=None, help='explicit R result directory')
    ap.add_argument('--ref-dir', default=None, help='explicit reference result directory')
    ap.add_argument('--result-root', default='results')
    ap.add_argument('--domains', nargs='+',
                    default=['lightbox', 'sunlamp', 'synthetic'])
    ap.add_argument('--json', default=None, help='optional output JSON path')
    args = ap.parse_args()
    run_dir = args.run_dir or (table_dir(args.result_root, args.run)
                               if args.run else None)
    ref_dir = args.ref_dir or (table_dir(args.result_root, args.reference)
                               if args.reference else None)
    if run_dir is None:
        ap.error('provide --run or --run-dir')
    out = {'run_dir': run_dir, 'ref_dir': ref_dir,
           'domains': analyze_runs(run_dir, ref_dir, args.domains)}
    text = json.dumps(out, indent=2)
    print(text)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, 'w') as handle:
            handle.write(text + '\n')


if __name__ == '__main__':
    main()
