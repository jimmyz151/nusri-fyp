"""Dense P evaluation path (explicit solver extension, never spnv3).

Inference uses only the input image, the sanctioned GT RoI crop affine, camera
calibration and the static surface asset.  GT pose / visibility / masks are
never used to generate candidates, select points, refine or fall back; GT is
read only after the solve for offline scoring.

All N samples stay in the report.  Invalid solves are recorded as rejections,
never filled with zero and never dropped: error arrays keep NaN, and conditional
means are reported beside coverage and full-sample failure rates.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import json
import os
import time

import numpy as np
import torch
from scipy.io import savemat

from utils.dense_pnp import (
    FAIL_NONFINITE,
    default_solver_params,
    solve_dense_pose_from_logits,
)
from utils.dense_surface import get_dense_asset
from utils.metrics import error_orientation, error_translation, speed_score
from utils.utils import AverageMeter, ProgressMeter


def _params_from_cfg(cfg):
    p = default_solver_params()
    p.update({
        'fg_threshold': float(cfg.DENSE.FG_THRESHOLD),
        'max_candidates': int(cfg.DENSE.MAX_CANDIDATES),
        'topk': int(cfg.DENSE.TOPK),
        'ransac_iters': int(cfg.DENSE.RANSAC_ITERS),
        'ransac_confidence': float(cfg.DENSE.RANSAC_CONFIDENCE),
        'reproj_px': float(cfg.DENSE.REPROJ_PX),
        'min_correspondences': int(cfg.DENSE.MIN_CORRESPONDENCES),
        'min_inliers': int(cfg.DENSE.MIN_INLIERS),
        'lm_max_iters': int(cfg.DENSE.LM_MAX_ITERS),
    })
    return p


def _empty_row(domain, filename):
    return {
        'filename': str(filename),
        'domain': str(domain),
        'reject': True,
        'failure_code': int(FAIL_NONFINITE),
        'failure_reason': 'not_run',
        'n_candidates': 0,
        'n_unique_correspondences': 0,
        'n_inliers': 0,
        'refinement_accepted': False,
        'refinement_reason': 'not_attempted',
        'planar': False,
        'collinear': False,
        'coord_mode': 'original',
        'ransac_threshold': float('nan'),
        'num_valid_pixels': 0,
        'num_threshold_pass': 0,
        'num_after_clean': 0,
        'decode_ms': 0.0,
        'pnp_ms': 0.0,
        'refine_ms': 0.0,
        'total_solver_ms': 0.0,
        'heat_eR': float('nan'),
        'heat_eT': float('nan'),
        'heat_eR_HIL': float('nan'),
        'heat_eT_norm_HIL': float('nan'),
        'heat_pose': float('nan'),
        'final_pose': float('nan'),
        'eT_norm_raw': float('nan'),
        'raw_pose': float('nan'),
        'q': None,
        't': None,
    }


def _diagnostic_summary(values):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {'n': 0, 'mean': None, 'median': None, 'p95': None,
                'p99': None, 'worst5_mean': None}
    worst_n = max(1, int(np.ceil(0.05 * arr.size)))
    worst = np.sort(arr)[-worst_n:]
    return {
        'n': int(arr.size),
        'mean': float(arr.mean()),
        'median': float(np.median(arr)),
        'p95': float(np.percentile(arr, 95)),
        'p99': float(np.percentile(arr, 99)),
        'worst5_mean': float(worst.mean()),
    }


def _nanmean_valid(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else None


def _do_valid_dense(epoch, cfg, model, data_loader, camera, keypts_true_3D,
                    valid_fraction=None, log_dir=None,
                    device=torch.device('cpu'), phase='Validation',
                    save_artifacts=True, return_metrics=False,
                    show_progress=True):
    if cfg.MODE != 'dense' or cfg.TEST.POSE_PROTOCOL != 'dense_pnp':
        raise ValueError('dense evaluation requires MODE=dense and dense_pnp')
    if list(cfg.TEST.HEAD) != ['dense']:
        raise ValueError("dense evaluation requires TEST.HEAD ['dense']")

    asset = get_dense_asset(cfg)
    anchors = asset['anchors']
    radii = asset['radii']
    params = _params_from_cfg(cfg)

    num_batches = len(data_loader)
    if not num_batches:
        raise ValueError('Empty evaluation split')
    if valid_fraction is not None:
        assert 0 < valid_fraction <= 1, 'valid_fraction must be within (0, 1]'
        num_batches = max(1, int(len(data_loader) * valid_fraction))

    prefix = "{} {:02d}/{:02d}".format(phase, epoch + 1, cfg.TRAIN.END_EPOCH) \
        if phase == 'Validation' else phase
    batch_time = AverageMeter('', 'ms', ':6.1f')
    data_time = AverageMeter('', 'ms', ':6.1f')
    eigen_meter = AverageMeter('eR', 'deg', ':6.2f')
    pose_meter = AverageMeter('pose', 'rad', ':6.4f')
    progress = ProgressMeter(
        num_batches, batch_time,
        [eigen_meter, pose_meter], prefix=prefix)

    model.eval()
    metric_keys = ('heat_eR', 'heat_eT', 'heat_eR_HIL', 'heat_eT_norm_HIL',
                   'heat_pose', 'final_pose', 'eT_norm_raw', 'raw_pose')
    per_sample = {key: [] for key in metric_keys}
    rows = []
    q_hmap = []
    t_hmap = []

    end = time.time()
    for idx, (images, targets) in enumerate(data_loader):
        start = time.time()
        data_time.update((start - end) * 1000.0)
        batch_size = int(images.shape[0])
        with torch.no_grad():
            outputs = model(images, is_train=False, gpu=device)
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
            raise RuntimeError('dense model inference must return one dense output')
        pred_batch = outputs[0]
        if not torch.is_tensor(pred_batch):
            raise RuntimeError('dense model output must be a tensor')
        expected_channels = 1 + 4 * int(cfg.DENSE.NUM_ANCHORS)
        if pred_batch.ndim != 4 or pred_batch.shape[0] != batch_size or \
                pred_batch.shape[1] != expected_channels:
            raise RuntimeError(
                f'unexpected dense output shape {tuple(pred_batch.shape)}')

        for b in range(batch_size):
            row = _empty_row(targets['domain'][b], targets['imgpath'][b])
            logits = pred_batch[b].detach().float()
            row['failure_code'] = 0
            row['failure_reason'] = 'ok'
            if not bool(torch.isfinite(logits).all().item()):
                row['failure_reason'] = 'nonfinite_logits'
                row['failure_code'] = int(FAIL_NONFINITE)
            else:
                roi_affine = None
                if 'roi_affine' in targets:
                    roi_affine = tuple(float(v) for v in targets['roi_affine'][b])
                if roi_affine is None:
                    raise ValueError('dense evaluation requires crop-to-camera affine')
                solved = solve_dense_pose_from_logits(
                    logits.cpu(), roi_affine, camera, anchors, radii,
                    cfg.DATASET.IMAGE_SIZE,
                    image_id=targets['imgpath'][b], params=params)
                row.update({
                    'reject': bool(solved['reject']),
                    'failure_code': int(solved['failure_code']),
                    'failure_reason': str(solved['failure_reason']),
                    'n_candidates': int(solved['n_candidates']),
                    'n_unique_correspondences': int(solved['n_unique_correspondences']),
                    'n_inliers': int(solved['n_inliers']),
                    'refinement_accepted': bool(solved['refinement_accepted']),
                    'refinement_reason': str(solved['refinement_reason']),
                    'planar': bool(solved['planar']),
                    'collinear': bool(solved['collinear']),
                    'coord_mode': solved.get('coord_mode'),
                    'ransac_threshold': solved.get('ransac_threshold'),
                    'num_valid_pixels': int(solved.get('num_valid_pixels', 0)),
                    'num_threshold_pass': int(solved.get('num_threshold_pass', 0)),
                    'num_after_clean': int(solved.get('num_after_clean', 0)),
                    'decode_ms': float(solved.get('decode_ms', 0.0)),
                    'pnp_ms': float(solved.get('pnp_ms', 0.0)),
                    'refine_ms': float(solved.get('refine_ms', 0.0)),
                    'total_solver_ms': float(solved.get('total_solver_ms', 0.0)),
                })
                if not solved['reject'] and solved['q'] is not None \
                        and solved['t'] is not None:
                    q_pr = np.asarray(solved['q'], dtype=np.float64).reshape(4)
                    t_pr = np.asarray(solved['t'], dtype=np.float64).reshape(3)
                    q_gt = targets['quaternion'][b].numpy().astype(np.float64)
                    t_gt = targets['translation'][b].numpy().astype(np.float64)
                    domain = row['domain']
                    if not (np.isfinite(q_pr).all() and np.isfinite(t_pr).all()):
                        row['reject'] = True
                        row['failure_code'] = int(FAIL_NONFINITE)
                        row['failure_reason'] = 'nonfinite_pose'
                    else:
                        err_q = float(error_orientation(q_pr, q_gt, 'quaternion'))
                        err_t = float(error_translation(t_pr, t_gt))
                        if not (np.isfinite(err_q) and np.isfinite(err_t)):
                            row['reject'] = True
                            row['failure_code'] = int(FAIL_NONFINITE)
                            row['failure_reason'] = 'nonfinite_error'
                        else:
                            speed_t, speed_q, speed = speed_score(
                                t_pr, q_pr, t_gt, q_gt,
                                representation='quaternion',
                                applyThreshold=domain in ['lightbox', 'sunlamp'],
                                theta_q=cfg.TEST.SPEED_THRESHOLD_Q,
                                theta_t=cfg.TEST.SPEED_THRESHOLD_T)
                            if not (np.isfinite(speed_t) and np.isfinite(speed_q)
                                    and np.isfinite(speed)):
                                row['reject'] = True
                                row['failure_code'] = int(FAIL_NONFINITE)
                                row['failure_reason'] = 'nonfinite_score'
                            else:
                                t_norm_raw = err_t / max(
                                    float(np.linalg.norm(t_gt)), 1e-12)
                                row.update({
                                    'heat_eR': err_q,
                                    'heat_eT': err_t,
                                    'heat_eR_HIL': float(speed_q),
                                    'heat_eT_norm_HIL': float(speed_t),
                                    'heat_pose': float(speed),
                                    'final_pose': float(speed),
                                    'eT_norm_raw': t_norm_raw,
                                    'raw_pose': float(np.deg2rad(err_q) + t_norm_raw),
                                    'q': q_pr,
                                    't': t_pr,
                                })
            # Keep GT out of candidate/solver paths; scoring is completed.
            for key in metric_keys:
                per_sample[key].append(row[key])
            q_out = row['q']
            t_out = row['t']
            if row['reject'] or q_out is None or t_out is None:
                q_hmap.append(np.full(4, np.nan, dtype=np.float64))
                t_hmap.append(np.full(3, np.nan, dtype=np.float64))
            else:
                q_hmap.append(np.asarray(q_out, dtype=np.float64))
                t_hmap.append(np.asarray(t_out, dtype=np.float64))
            if not row['reject'] and np.isfinite(row['final_pose']):
                eigen_meter.update(row['heat_eR'], 1)
                pose_meter.update(row['final_pose'], 1)
            rows.append(row)
        batch_time.update((time.time() - end) * 1000.0)
        end = time.time()
        if cfg.VERBOSE and show_progress:
            progress.display(idx + 1)
        if idx + 1 == num_batches and show_progress:
            progress.display_summary()
        if valid_fraction and idx + 1 == num_batches:
            break

    n_total = len(rows)
    if valid_fraction is None and hasattr(data_loader, 'dataset'):
        if n_total != len(data_loader.dataset):
            raise RuntimeError(
                'Incomplete dense evaluation, refusing to publish partial report')

    raw_angle = np.asarray(per_sample['heat_eR'], dtype=np.float64)
    final_pose = np.asarray(per_sample['final_pose'], dtype=np.float64)
    raw_pose = np.asarray(per_sample['raw_pose'], dtype=np.float64)
    rejects = np.asarray([bool(r['reject']) for r in rows], dtype=bool)
    n_valid = int(np.sum(~rejects))
    reject_count = int(np.sum(rejects))
    coverage = float(n_valid / n_total) if n_total else 0.0
    valid_angle = raw_angle[np.isfinite(raw_angle)]
    fail30_mask = np.isfinite(raw_angle) & (raw_angle > 30.0)
    fail30_count = int(np.sum(fail30_mask))
    full_failure_count = int(reject_count + fail30_count)
    fail30_rate_full = float(fail30_count / n_total) if n_total else 0.0
    fail30_rate_cond = float(fail30_count / n_valid) if n_valid else None
    full_failure_rate = float(full_failure_count / n_total) if n_total else 0.0
    eq_star_deg = (float(np.rad2deg(np.nanmean(per_sample['heat_eR_HIL'])))
                   if n_valid else None)

    summary = {
        'n': int(n_total),
        'valid': int(n_valid),
        'reject': int(reject_count),
        'invalid_solve': int(reject_count),
        'coverage': coverage,
        'E_q_deg_raw_valid_mean': _nanmean_valid(raw_angle),
        'E_t_m_raw_valid_mean': _nanmean_valid(per_sample['heat_eT']),
        'E_t_norm_raw_valid_mean': _nanmean_valid(per_sample['eT_norm_raw']),
        'E_q_star_deg_valid_mean': eq_star_deg,
        'E_t_star_valid_mean': _nanmean_valid(per_sample['heat_eT_norm_HIL']),
        'E_pose_star_valid_mean': _nanmean_valid(final_pose),
        'E_pose_raw_valid_mean': _nanmean_valid(raw_pose),
        'fail30_count': int(fail30_count),
        'fail30_rate_full': fail30_rate_full,
        'fail30_rate_conditional_valid': fail30_rate_cond,
        'full_failure_count': int(full_failure_count),
        'full_failure_rate': full_failure_rate,
        'raw_angle_diagnostics': _diagnostic_summary(raw_angle),
        'final_pose_diagnostics': _diagnostic_summary(final_pose),
        'raw_pose_diagnostics': _diagnostic_summary(raw_pose),
        'failure_reasons': {},
        'refinement_accepted_count': int(sum(
            1 for r in rows if r['refinement_accepted'])),
        'refinement_reasons': {},
        'planar_count': int(sum(1 for r in rows if r['planar'])),
        'candidate_stats': _diagnostic_summary(
            [r['n_candidates'] for r in rows]),
        'inlier_stats': _diagnostic_summary(
            [r['n_inliers'] for r in rows]),
        'solver_timing_ms': {
            'decode_mean': _nanmean_valid([r['decode_ms'] for r in rows]),
            'pnp_mean': _nanmean_valid([r['pnp_ms'] for r in rows]),
            'refine_mean': _nanmean_valid([r['refine_ms'] for r in rows]),
            'solver_total_mean': _nanmean_valid([r['total_solver_ms'] for r in rows]),
        },
        'candidate_timing_note': 'per-sample decode/PnP/LM timings on CPU',
    }
    for key in ('failure_reason', 'refinement_reason'):
        counts = {}
        for r in rows:
            value = str(r[key])
            counts[value] = counts.get(value, 0) + 1
        summary['failure_reasons' if key == 'failure_reason'
                else 'refinement_reasons'] = counts

    if log_dir is not None and save_artifacts:
        if '/' in cfg.DATASET.DATANAME:
            partition = cfg.DATASET.DATANAME.split('/')[-1]
        else:
            partition = ''
        if cfg.DATASET.DATANAME == 'prisma25':
            domain = 'prisma25'
        else:
            domain = rows[0]['domain'] if rows else 'unknown'
        log_dir = os.path.join(log_dir, partition, domain)
        os.makedirs(log_dir, exist_ok=True)

        per_sample_mat = {
            'heat_eR': raw_angle,
            'heat_eT': np.asarray(per_sample['heat_eT'], dtype=np.float64),
            'heat_eR_HIL': np.asarray(per_sample['heat_eR_HIL'], dtype=np.float64),
            'heat_eT_norm_HIL': np.asarray(per_sample['heat_eT_norm_HIL'], dtype=np.float64),
            'heat_pose': np.asarray(per_sample['heat_pose'], dtype=np.float64),
            'final_pose': final_pose,
            'eT_norm_raw': np.asarray(per_sample['eT_norm_raw'], dtype=np.float64),
            'raw_pose': raw_pose,
            'reject': rejects.astype(np.uint8),
            'h_reject': rejects.tolist(),
            'failure_code': np.asarray([r['failure_code'] for r in rows], dtype=np.int32),
            'n_candidates': np.asarray([r['n_candidates'] for r in rows], dtype=np.int32),
            'n_inliers': np.asarray([r['n_inliers'] for r in rows], dtype=np.int32),
            'refinement_accepted': np.asarray(
                [r['refinement_accepted'] for r in rows], dtype=np.uint8),
            'decode_ms': np.asarray([r['decode_ms'] for r in rows], dtype=np.float64),
            'pnp_ms': np.asarray([r['pnp_ms'] for r in rows], dtype=np.float64),
            'refine_ms': np.asarray([r['refine_ms'] for r in rows], dtype=np.float64),
            'solver_ms': np.asarray([r['total_solver_ms'] for r in rows], dtype=np.float64),
            'filename': np.asarray([r['filename'] for r in rows], dtype=object),
            'count': int(n_valid),
            'fail30_count': int(fail30_count),
            'fail30_rate': fail30_rate_full,
            'full_failure_count': int(full_failure_count),
            'full_failure_rate': full_failure_rate,
            'coverage': coverage,
        }
        for name in ('heat_eR', 'heat_eT', 'heat_eR_HIL', 'heat_eT_norm_HIL', 'heat_pose'):
            vals = per_sample_mat[name]
            vals = vals[np.isfinite(vals)]
            if vals.size:
                per_sample_mat[f'{name}_std'] = float(vals.std())
                per_sample_mat[f'{name}_mean'] = float(vals.mean())
        per_sample_mat['final_pose_std'] = (
            float(final_pose[np.isfinite(final_pose)].std())
            if np.isfinite(final_pose).any() else float('nan'))
        if eq_star_deg is not None:
            per_sample_mat['heat_eR_HIL_deg'] = eq_star_deg
        savemat(os.path.join(log_dir, 'per_sample_performance.mat'),
                per_sample_mat, appendmat=False)
        mean_mat = {
            'final_pose': (float(np.nanmean(final_pose))
                           if np.isfinite(final_pose).any() else float('nan')),
            'count': int(n_valid),
            'coverage': coverage,
            'fail30_count': int(fail30_count),
            'fail30_rate': fail30_rate_full,
            'full_failure_rate': full_failure_rate,
        }
        if eq_star_deg is not None:
            mean_mat['heat_eR_HIL_deg'] = eq_star_deg
        savemat(os.path.join(log_dir, 'mean_performance.mat'),
                mean_mat, appendmat=False)
        savemat(os.path.join(log_dir, 'predictions_pose.mat'), {
            'heat_q': q_hmap,
            'heat_t': t_hmap,
            'reject': rejects.tolist(),
            'filename': np.asarray([r['filename'] for r in rows], dtype=object),
        }, appendmat=False)
        with open(os.path.join(log_dir, 'dense_solver.json'), 'w',
                  encoding='utf-8') as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)

        lines = [
            '# Units: eR [deg]; eT [m]; eR_HIL [rad]; eT_norm_HIL [-]; '
            'pose = final_pose = eR_HIL + eT_norm_HIL [rad]\n',
            'Head: dense\n',
            f"Samples: {n_total}\n",
            f"Valid: {n_valid}\n",
            f"Reject: {reject_count}\n",
            f"Coverage: {coverage:.6f}\n",
        ]
        if n_valid:
            lines += [
                f"E_q* [deg] (conditional valid): {eq_star_deg:.6f}\n",
                f"E_q raw [deg] (conditional valid): {_nanmean_valid(raw_angle):.6f}\n",
                f"E_t* (conditional valid): {_nanmean_valid(per_sample['heat_eT_norm_HIL']):.6f}\n",
                f"E_t raw [m] (conditional valid): {_nanmean_valid(per_sample['heat_eT']):.6f}\n",
                f"E_pose* (conditional valid): {_nanmean_valid(final_pose):.6f}\n",
            ]
        else:
            lines += [
                'E_q* [deg] (conditional valid): missing\n',
                'E_t* (conditional valid): missing\n',
                'E_pose* (conditional valid): missing\n',
            ]
        lines += [
            f"F30 [count]: {fail30_count}\n",
            f"F30 [share of N]: {fail30_rate_full:.6f}\n",
            f"F30 [share of valid]: "
            f"{fail30_rate_cond if fail30_rate_cond is not None else 'missing'}\n",
            f"Full failure [count] (invalid or raw angle >30): {full_failure_count}\n",
            f"Full failure [share of N]: {full_failure_rate:.6f}\n",
            f"Final Pose [rad] (conditional valid): "
            f"{_nanmean_valid(final_pose) if n_valid else 'missing'}\n",
        ]
        for title, stats in (
                ('Raw angular error [deg]', summary['raw_angle_diagnostics']),
                ('Final pose [rad]', summary['final_pose_diagnostics'])):
            if stats['n']:
                lines += [
                    f"{title}: mean {stats['mean']:.6f}, median {stats['median']:.6f}, "
                    f"P95 {stats['p95']:.6f}, P99 {stats['p99']:.6f}, "
                    f"worst5% mean {stats['worst5_mean']:.6f}\n"]
        lines += [
            f"Failure reasons: {json.dumps(summary['failure_reasons'], sort_keys=True)}\n",
            f"Refinement accepted: {summary['refinement_accepted_count']} / {n_total}\n",
            f"Solver timing mean [ms]: "
            f"decode {summary['solver_timing_ms']['decode_mean']}, "
            f"pnp {summary['solver_timing_ms']['pnp_mean']}, "
            f"refine {summary['solver_timing_ms']['refine_mean']}, "
            f"total {summary['solver_timing_ms']['solver_total_mean']}\n",
        ]
        with open(os.path.join(log_dir, 'mean_performance.txt'), 'w',
                  encoding='utf-8') as handle:
            handle.writelines(lines)

    out = {
        'final_pose': _nanmean_valid(final_pose) if n_valid else 0.0,
        'heat_eR': _nanmean_valid(raw_angle) if n_valid else 0.0,
        'heat_eT': _nanmean_valid(per_sample['heat_eT']) if n_valid else 0.0,
        'heat_eR_HIL': _nanmean_valid(per_sample['heat_eR_HIL']) if n_valid else 0.0,
        'heat_eT_norm_HIL': _nanmean_valid(per_sample['heat_eT_norm_HIL']) if n_valid else 0.0,
        'heat_pose': _nanmean_valid(per_sample['heat_pose']) if n_valid else 0.0,
        'reject': int(reject_count),
        'n': int(n_total),
        'n_valid': int(n_valid),
        'coverage': coverage,
        'invalid_solve': int(reject_count),
        'heat_fail30': fail30_rate_full,
        'fail30_conditional_valid': fail30_rate_cond if fail30_rate_cond is not None else 0.0,
        'full_failure_rate': full_failure_rate,
        'heat_median_eR': float(np.median(valid_angle)) if valid_angle.size else 0.0,
        'dense_solver_accept_rate': (
            float(summary['refinement_accepted_count'] / n_total) if n_total else 0.0),
    }
    if return_metrics:
        return out['final_pose'], out
    return out['final_pose']
