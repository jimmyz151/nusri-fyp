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


def _finite_mean(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(arr.mean())


def _tail_summary(raw, n_total, extra_valid_mask=None):
    raw = np.asarray(raw, dtype=np.float64).reshape(-1) if raw is not None else None
    if raw is None or raw.size == 0:
        return {'status': MISSING}
    finite = np.isfinite(raw)
    if extra_valid_mask is not None:
        finite = finite & np.asarray(extra_valid_mask, dtype=bool)
    valid = raw[finite]
    denom = int(n_total) if n_total and n_total > 0 else int(raw.size)
    if valid.size == 0:
        return {
            'n_total': denom, 'n_valid_raw': 0,
            'fail30_count': 0, 'fail30_rate': 0.0,
            'fail90_count': 0, 'fail90_rate': 0.0,
            'fail150_count': 0, 'fail150_rate': 0.0,
            'p95_deg': MISSING, 'p99_deg': MISSING, 'worst5pct_mean_deg': MISSING,
        }
    k = int(math.ceil(0.05 * valid.size))
    worst = float(np.sort(valid)[-k:].mean())
    out = {
        'n_total': denom,
        'n_valid_raw': int(valid.size),
        'raw_mean_deg': float(valid.mean()),
        'p95_deg': float(np.percentile(valid, 95)),
        'p99_deg': float(np.percentile(valid, 99)),
        'worst5pct_mean_deg': worst,
        'worst5pct_k': k,
    }
    for threshold, label in ((30.0, 'fail30'), (90.0, 'fail90'),
                             (150.0, 'fail150')):
        count = int(np.sum(valid > threshold))
        out[f'{label}_count'] = count
        out[f'{label}_rate'] = float(count / denom)
    return out


def report_convention_metrics(mat):
    """Domain report metrics from a per_sample_performance.mat."""
    if mat is None:
        return {'status': MISSING}
    raw = _as_1d(_field(mat, 'heat_eR'))
    final_pose = _as_1d(_field(mat, 'final_pose'))
    eh = _as_1d(_field(mat, 'heat_eR_HIL'))
    et = _as_1d(_field(mat, 'heat_eT_norm_HIL'))
    reject_raw = _as_1d(_field(mat, 'h_reject'))
    if raw is None:
        return {'status': MISSING, 'missing_fields': ['heat_eR']}

    n_records = int(raw.size)
    if reject_raw is not None and reject_raw.size == n_records:
        reject_arr = reject_raw.astype(bool)
    else:
        reject_arr = None
    n_total = n_records
    finite_mask = np.isfinite(raw)
    if final_pose is not None and final_pose.size == n_records:
        finite_mask = finite_mask & np.isfinite(final_pose)
    invalid_mask = ~finite_mask
    rejected_mask = reject_arr if reject_arr is not None else np.zeros(n_total, dtype=bool)
    valid_mask = finite_mask & ~rejected_mask
    reject_count = int(rejected_mask.sum()) if reject_arr is not None else MISSING
    n_valid = int(np.sum(valid_mask))
    coverage = float(n_valid / n_total) if n_total else 0.0
    fail30_mask = valid_mask & (raw > 30.0)
    full_failure_count = int(np.sum(rejected_mask | invalid_mask | fail30_mask))
    out = {
        'n': n_total,
        'reject': reject_count,
        'invalid_solve': int(invalid_mask.sum()),
        'coverage': coverage,
        'full_failure_count': full_failure_count,
        'full_failure_rate': float(full_failure_count / n_total) if n_total else 0.0,
        'E_q_star_deg': (float(np.rad2deg(np.mean(eh))) if eh is not None
                         and eh.size and np.isfinite(eh).any() else MISSING),
        'E_t_star': _finite_mean(et) if et is not None else MISSING,
        'E_pose_star': (_finite_mean(final_pose)
                        if final_pose is not None else MISSING),
        'raw_deg': float(np.mean(raw[valid_mask])) if n_valid else MISSING,
    }
    out.update(_tail_summary(raw, n_total, extra_valid_mask=valid_mask))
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
    swap_better = c_swap < c_id
    fixed_frame_rmse = np.sqrt(np.sum(c_id, axis=1) / 8.0)
    min_frame_rmse = np.sqrt(np.sum(np.minimum(c_id, c_swap), axis=1) / 8.0)
    per_frame_count = swap_better.sum(axis=1)
    present = np.isfinite(c_id) & np.isfinite(c_swap) & np.isfinite(spacing)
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
    return {
        'status': 'ok',
        'n_frames': int(n),
        'n_pairs': int(present.sum()),
        'fixed_body_rmse_px_frame_mean': float(fixed_frame_rmse.mean()),
        'fixed_body_rmse_px_frame_median': float(np.median(fixed_frame_rmse)),
        'fixed_body_rmse_px_pooled': float(np.sqrt(
            np.mean(np.sum(c_id, axis=1) / 8.0))),
        'min_body_rmse_px_frame_mean': float(min_frame_rmse.mean()),
        'min_body_rmse_px_frame_median': float(np.median(min_frame_rmse)),
        'min_body_rmse_px_pooled': float(np.sqrt(
            np.mean(np.sum(np.minimum(c_id, c_swap), axis=1) / 8.0))),
        'swap_better_count': int(swap_better.sum()),
        'swap_better_rate_per_pair': float(swap_better.sum() / max(1, present.sum())),
        'frames_with_any_swap_better': int(np.sum(per_frame_count >= 1)),
        'frames_with_any_swap_better_rate': float(np.mean(per_frame_count >= 1)),
        'frames_with_multi_swap_better': int(np.sum(per_frame_count >= 2)),
        'frames_with_multi_swap_better_rate': float(np.mean(per_frame_count >= 2)),
        'per_frame_swap_better_histogram': {
            str(k): int(np.sum(per_frame_count == k)) for k in range(5)},
        'by_gt_spacing': strata,
        'note': ('GT spacing is in crop px; small spacing means projected '
                 'overlap; interpret C_swap<C_id cautiously. Diagnostic only, '
                 'no GT correction or prediction replacement.'),
    }


def _frame_map(mat):
    """Return (filename list, index check, duplicate list) or None."""
    names = _as_names(_field(mat, 'filename'))
    if names is None:
        return None
    if len(names) == 1 and isinstance(_field(mat, 'filename'), str):
        names = [names[0]]
    seen = {}
    duplicates = []
    for i, name in enumerate(names):
        if name in seen:
            duplicates.append(name)
        else:
            seen[name] = i
    return names, seen, duplicates


def _dark_histogram(mat, fail30_mask=None):
    dark = _as_matrix(_field(mat, 'dark_error_px'), width=11)
    if dark is None:
        return {'status': MISSING, 'missing_fields': ['dark_error_px']}
    counts = (dark > 10.0).sum(axis=1).astype(int)
    out = {
        'all': {str(k): int(np.sum(counts == k)) for k in range(12)},
        'n_frames': int(dark.shape[0]),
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
    ref_names, ref_index, ref_dup = ref_map
    new_names, new_index, new_dup = new_map
    if len(ref_names) != len(ref_err) or len(new_names) != len(new_err):
        return {
            'status': MISSING,
            'reason': 'length_mismatch',
            'ref_len': [len(ref_names), int(ref_err.size)],
            'new_len': [len(new_names), int(new_err.size)],
        }
    common = sorted(set(ref_index) & set(new_index))
    only_ref = sorted(set(ref_index) - set(new_index))
    only_new = sorted(set(new_index) - set(ref_index))
    if not common:
        return {
            'status': 'ok', 'n_common': 0, 'only_ref': len(only_ref),
            'only_new': len(only_new), 'duplicates_ref': len(ref_dup),
            'duplicates_new': len(new_dup),
        }
    idx_ref = np.asarray([ref_index[n] for n in common], dtype=np.int64)
    idx_new = np.asarray([new_index[n] for n in common], dtype=np.int64)
    e_ref = ref_err[idx_ref]
    e_new = new_err[idx_new]
    both = np.isfinite(e_ref) & np.isfinite(e_new)
    ref_f30 = np.isfinite(e_ref) & (e_ref > 30.0)
    new_f30 = np.isfinite(e_new) & (e_new > 30.0)
    rescued = both & ref_f30 & ~new_f30
    new_fail = both & ~ref_f30 & new_f30
    persistent = both & ref_f30 & new_f30
    both_ok = both & ~ref_f30 & ~new_f30
    out = {
        'status': 'ok',
        'n_common': int(len(common)),
        'only_ref_missing_in_new': len(only_ref),
        'only_new_missing_in_ref': len(only_new),
        'missing_ref_names_sample': only_ref[:10],
        'missing_new_names_sample': only_new[:10],
        'duplicates_ref': len(ref_dup),
        'duplicates_new': len(new_dup),
        'heat_eR_unit': 'deg',
        'ref_fail30_count': int(ref_f30.sum()),
        'new_fail30_count': int(new_f30.sum()),
        'rescued_fail30_count': int(rescued.sum()),
        'rescued_files': [common[i] for i in np.where(rescued)[0][:50]],
        'new_fail30_count': int(new_fail.sum()),
        'new_fail_files': [common[i] for i in np.where(new_fail)[0][:50]],
        'persistent_fail30_count': int(persistent.sum()),
        'persistent_fail_files': [common[i] for i in np.where(persistent)[0][:50]],
        'both_ok_count': int(both_ok.sum()),
        'paired_mean_diff_deg': (float(np.mean(e_new[both] - e_ref[both]))
                                 if both.any() else MISSING),
    }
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
    out = {
        'report_metrics': report_convention_metrics(new_mat),
        'pair_costs': pair_cost_summary(new_mat),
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
        for key in ('report_metrics', 'pair_costs', 'paired_vs_reference'):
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
