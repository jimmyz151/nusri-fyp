"""Mechanism metrics for the strict spnv3 evaluation path.

Everything here is additive.  The numbers are derived from the per-sample point
errors that `engine/inference.py` already records (`peak_error_px`,
`dark_error_px`, `gt_roi_side_px`), so computing them never changes `E_q*`,
`E_t*`, `E_pose*` or `F30`.  They answer a different question: how well the 11
keypoints are localised, independent of the pose solve.

Definitions follow `docs/zznet-knowledge/08_Protocol/research-protocol.md` §5:

- PCK@t px      : share of all 11N points with error <= t crop pixels.
- PCK@t         : share of points with ``d_ij / L_i <= t``, where ``L_i`` is the
                  GT RoI long side in the 448 crop.  Includes occluded and
                  out-of-crop points in the denominator.
- RMSE          : per-frame point-set RMSE, averaged over frames, in crop px.
- J6            : share of frames with at least 6 of 11 points beyond 10 px
                  (448 coordinates).
- J6 x F30      : the four-cell counts of the J6 (dark decode) and raw
                  angular-error (>30 deg) events.
- Group metrics : body keypoints 0-7 versus attachment keypoints 8-10
                  (mean / median / RMSE / PCK per group, DARK and peak).

Only the DARK-decoded errors are used for J6 x F30; peak and DARK are both
reported for PCK and RMSE. Group metrics are additive diagnostics and never
change the overall denominator, E_q*, E_t*, E_pose* or F30.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np

NUM_KEYPOINTS = 11
BODY_KEYPOINTS = (0, 1, 2, 3, 4, 5, 6, 7)
ATTACHMENT_KEYPOINTS = (8, 9, 10)
KEYPOINT_GROUPS = (('body', BODY_KEYPOINTS),
                   ('attachment', ATTACHMENT_KEYPOINTS))


def _as_points(values, width=NUM_KEYPOINTS):
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None
    if arr.ndim == 1:
        if arr.size % width:
            raise ValueError(
                f'point error array of size {arr.size} is not a multiple of {width}')
        arr = arr.reshape(-1, width)
    if arr.ndim != 2 or arr.shape[1] != width:
        raise ValueError(f'point error array must be [N, {width}], got {arr.shape}')
    return arr


def _norm_tag(value):
    # MATLAB struct field names cannot contain a dot.
    return ('%.3f' % float(value)).rstrip('0').rstrip('.').replace('.', '')


def mechanism_metrics(peak_error_px, dark_error_px, roi_side_px=None,
                      e_r_deg=None, pck_px=(5, 10, 20), pck_norm=(0.02, 0.05),
                      j6_px=10.0, fail30=30.0):
    """Return the mechanism block as a flat dict of floats / ints."""
    peak = _as_points(peak_error_px)
    dark = _as_points(dark_error_px)
    side = None if roi_side_px is None else np.asarray(
        roi_side_px, dtype=np.float64).reshape(-1)

    out = {}
    for tag, err in (('peak', peak), ('dark', dark)):
        if err is None:
            continue
        out[f'{tag}_rmse_px'] = float(np.sqrt(np.mean(np.square(err), axis=1)).mean())
        counts = (err > float(j6_px)).sum(axis=1)
        out[f'{tag}_j6_rate'] = float(np.mean(counts >= 6))
        for t in pck_px:
            out[f'{tag}_pck_{int(t)}px'] = float(np.mean(err <= float(t)))
        if side is not None and side.size == err.shape[0]:
            norm = err / np.maximum(side, 1e-6)[:, None]
            for t in pck_norm:
                out[f'{tag}_pck_norm_{_norm_tag(t)}'] = float(
                    np.mean(norm <= float(t)))
        for group_name, indices in KEYPOINT_GROUPS:
            group_err = err[:, indices]
            out[f'{tag}_{group_name}_mean_px'] = float(group_err.mean())
            out[f'{tag}_{group_name}_median_px'] = float(np.median(group_err))
            out[f'{tag}_{group_name}_rmse_px'] = float(
                np.sqrt(np.mean(np.square(group_err))))
            for t in pck_px:
                out[f'{tag}_{group_name}_pck_{int(t)}px'] = float(
                    np.mean(group_err <= float(t)))

    if dark is not None and e_r_deg is not None:
        er = np.asarray(e_r_deg, dtype=np.float64).reshape(-1)
        if er.size == dark.shape[0]:
            j6 = (dark > float(j6_px)).sum(axis=1) >= 6
            f30 = er > float(fail30)
            out['j6_f30_none'] = int(np.sum(~j6 & ~f30))
            out['j6_f30_j6_only'] = int(np.sum(j6 & ~f30))
            out['j6_f30_f30_only'] = int(np.sum(~j6 & f30))
            out['j6_f30_both'] = int(np.sum(j6 & f30))
    return out


def mechanism_lines(block):
    """Human-readable lines appended to `mean_performance.txt`."""
    if not block:
        return []

    def pair(key):
        return f"{block.get('peak_' + key, float('nan')):.5f} / " \
               f"{block.get('dark_' + key, float('nan')):.5f}"

    lines = ['# Mechanism metrics (448 crop px; peak / DARK; diagnostic only)']
    for t in (5, 10, 20):
        lines.append(f'PCK@{t}px [peak/dark]: {pair(f"pck_{t}px")}')
    for t in ('002', '005'):
        lines.append(f'PCK@0.{t[1:]} [peak/dark]: {pair(f"pck_norm_{t}")}')
    lines.append(f'RMSE [px, frame mean; peak/dark]: {pair("rmse_px")}')
    lines.append(f'J6 [share; peak/dark]: {pair("j6_rate")}')
    if 'dark_attachment_mean_px' in block:
        lines.append('Group DARK mean [px; body 0-7 / attachment 8-10]: '
                     f"{block['dark_body_mean_px']:.5f} / "
                     f"{block['dark_attachment_mean_px']:.5f}")
        lines.append('Group DARK median [px; body 0-7 / attachment 8-10]: '
                     f"{block['dark_body_median_px']:.5f} / "
                     f"{block['dark_attachment_median_px']:.5f}")
        lines.append('Group DARK PCK@10px [body 0-7 / attachment 8-10]: '
                     f"{block['dark_body_pck_10px']:.5f} / "
                     f"{block['dark_attachment_pck_10px']:.5f}")
    if 'j6_f30_both' in block:
        lines.append('J6xF30 [none/j6-only/f30-only/both]: '
                     f"{block['j6_f30_none']}/{block['j6_f30_j6_only']}/"
                     f"{block['j6_f30_f30_only']}/{block['j6_f30_both']}")
    return lines


__all__ = ['mechanism_metrics', 'mechanism_lines', 'NUM_KEYPOINTS',
           'BODY_KEYPOINTS', 'ATTACHMENT_KEYPOINTS', 'KEYPOINT_GROUPS']
