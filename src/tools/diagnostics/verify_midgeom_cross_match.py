"""No-training verification for MiDGeom-CrossMatch.

Uses artificial tensors and randomly initialised models only.  Never reads
SPEED+ images, masks, styles, labels or pretrained weights, and never starts
training, subset evaluation, probes or official tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import copy
import json
import math
import os
import tempfile
import warnings
from types import SimpleNamespace

import numpy as np
import torch

import _init_paths
from config import cfg, update_config
from nets import build_spnv2
from nets.heads import ViTPoseCrossMatchHead, ViTPoseHead
from nets.loss import LossCrossMatch, LossHeatmapMSE, cross_match
from nets.loss.middle_geometry_loss import normalized_to_heatmap_torch
from utils.cost import count_flops, parameter_counts

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
EXP_CFG = 'configs/active/zznet-S-midgeom-cross-match.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
ROT_CFG = 'configs/active/zznet-S-midgeom-rotation-projection.yaml'
EXP_NAME = 'zznet-S_baseline_v2_midgeom_cross_match_261227_seed2025'
H_INFER = 22725003
H_TRAIN = 23927991
H_TRAIN_ONLY = 1202988
H_FLOPS = 48070150144
HEATMAP_SIZE = 112
INPUT_SIZE = (448, 448)

warnings.filterwarnings('ignore', message='Converting a tensor with requires_grad=True')


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_cfg(path, opts=()):
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=_abs(path), opts=list(opts)))
    return c


def flatten_cfg(node, prefix=''):
    out = {}
    for key in node.keys():
        value = node[key]
        name = f'{prefix}.{key}' if prefix else key
        if hasattr(value, 'keys') or isinstance(value, dict):
            out.update(flatten_cfg(value, name))
        else:
            out[name] = value
    return out


def build_model(c, seed=2025, pretrained=False, device=torch.device('cpu')):
    c = c.clone()
    c.defrost()
    if not pretrained:
        c.MODEL.BACKBONE.PRETRAINED = None
    c.freeze()
    torch.manual_seed(seed)
    np.random.seed(seed)
    return build_spnv2(c).to(device)


class Checker(object):
    def __init__(self):
        self.results = []
        self.ok = True

    def record(self, name, passed, detail=None):
        self.results.append({'name': name, 'pass': bool(passed),
                             'detail': detail})
        self.ok = self.ok and bool(passed)


def _tensor_grad_ok(tensor):
    return (tensor is not None and torch.is_tensor(tensor)
            and bool(torch.isfinite(tensor).all()))


def _rotation(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]],
                  [axis[2], 0.0, -axis[0]],
                  [-axis[1], axis[0], 0.0]], dtype=np.float64)
    return (np.eye(3) + math.sin(angle) * k
            + (1.0 - math.cos(angle)) * (k @ k))


def _numpy_cross_match_reference(z, keypoints, rotationmatrix, translation,
                                 heatmap, tau=0.07, input_size=INPUT_SIZE):
    """Independent explicit bilinear + KL reference for the directed batch."""
    z = np.asarray(z.detach().to(torch.float64).cpu().numpy())
    p = np.asarray(keypoints.detach().to(torch.float64).cpu().numpy())
    M = np.asarray(rotationmatrix.detach().to(torch.float64).cpu().numpy())
    t = np.asarray(translation.detach().to(torch.float64).cpu().numpy())
    t = t.reshape(-1, 3, 1)
    hm = np.asarray(heatmap.detach().to(torch.float64).cpu().numpy())
    B, C, H, W = z.shape
    K = p.shape[1]

    r = -(M @ t).squeeze(-1)
    length = np.linalg.norm(r, axis=-1)
    ok = np.isfinite(length) & (length > 1e-6)
    v = np.where(ok[:, None], r, 0.0)
    v_norm = np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
    v = v / v_norm
    pair = ok[:, None] & ok[None, :]
    np.fill_diagonal(pair, False)
    sim = v @ v.T
    sim_masked = np.where(pair, sim, -np.inf)
    b = np.argmax(sim_masked, axis=1)
    val = sim_masked[np.arange(B), b]
    has = np.isfinite(val)

    inside = (np.isfinite(p) & (p >= 0.0) & (p <= 1.0)).all(-1)
    in_w, in_h = float(input_size[0]), float(input_size[1])
    xy = np.zeros((B, K, 2), dtype=np.float64)
    for i in range(B):
        for k in range(K):
            if not inside[i, k]:
                continue
            px, py = p[i, k]
            cx = px * in_w * (W - 1.0) / (in_w - 1.0)
            cy = py * in_h * (H - 1.0) / (in_h - 1.0)
            xy[i, k] = (min(max(cx, 0.0), W - 1.0),
                        min(max(cy, 0.0), H - 1.0))

    keys = z.reshape(B, C, H * W)
    keys = keys / np.maximum(np.linalg.norm(keys, axis=1, keepdims=True), 1e-6)
    hm_flat = hm.reshape(B, K, H * W)
    mass = hm_flat.sum(-1)
    point = inside & np.isfinite(mass) & (mass > 0.0)
    keep = has[:, None] & point & point[b]

    total = 0.0
    count = 0
    per_entry = {}
    for a in range(B):
        bb = int(b[a]) if has[a] else 0
        for k in range(K):
            if not keep[a, k]:
                continue
            x, y = xy[a, k]
            x0 = int(math.floor(x))
            y0 = int(math.floor(y))
            x1 = min(x0 + 1, W - 1)
            y1 = min(y0 + 1, H - 1)
            lx = x - x0
            ly = y - y0
            if x0 == W - 1:
                lx = 0.0
            if y0 == H - 1:
                ly = 0.0
            q = ((1.0 - lx) * (1.0 - ly) * z[a, :, y0, x0]
                 + lx * (1.0 - ly) * z[a, :, y0, x1]
                 + (1.0 - lx) * ly * z[a, :, y1, x0]
                 + lx * ly * z[a, :, y1, x1])
            q = q / max(float(np.linalg.norm(q)), 1e-6)
            logits = (q @ keys[bb]) / float(tau)
            logits = logits - logits.max()
            exp = np.exp(logits)
            probs = exp / exp.sum()
            target = hm_flat[bb, k] / mass[bb, k]
            nz = target > 0.0
            kl = float(np.sum(target[nz] *
                              (np.log(target[nz]) - np.log(probs[nz]))))
            total += kl
            count += 1
            per_entry[(a, k)] = {'kl': kl, 'x': float(x), 'y': float(y),
                                 'lx': float(lx), 'ly': float(ly)}
    loss = total / max(count, 1)
    valid_fraction = count / float(B * K)
    if has.sum() > 0:
        angles = np.degrees(np.arccos(np.clip(val[has], -1.0, 1.0)))
        pair_deg = float(angles.mean())
    else:
        pair_deg = 0.0
    return {'loss': float(loss), 'valid_fraction': float(valid_fraction),
            'pair_deg': pair_deg, 'pairs': b.tolist(),
            'has': has.tolist(), 'per_entry': per_entry}


def _make_pose_batch(vectors):
    """Non-identity M_i and t_i = -M_i^T v_i so -M_i t_i == v_i exactly."""
    vectors = np.asarray(vectors, dtype=np.float64)
    vectors = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    M = np.stack([
        _rotation((1.0, 0.2, 0.3), 0.7),
        _rotation((0.1, 1.0, -0.2), 1.1),
        _rotation((-0.3, 0.4, 1.0), 0.5),
    ], axis=0)
    t = np.stack([-M[i].T @ vectors[i] for i in range(len(vectors))], axis=0)
    return M, t, vectors


def _assert_contamination_case(name, base_loss, new_loss, factor):
    return (math.isfinite(new_loss) and
            abs(new_loss - base_loss * factor) <= max(
                1e-4, 1e-4 * abs(base_loss * factor)))


def build_checks():
    chk = Checker()
    results = {'checks': chk.results}

    # ------------------------------------------------------------------
    # 1. Config identity, switch-off parity and validation
    # ------------------------------------------------------------------
    c_h = load_cfg(H_CFG)
    c_exp = load_cfg(EXP_CFG)
    fh, fx = flatten_cfg(c_h), flatten_cfg(c_exp)
    diff_h = sorted(k for k in set(fh) | set(fx) if fh.get(k) != fx.get(k))
    chk.record('01_config_vs_H_differs_only_EXP_NAME_and_CROSS_MATCH_ENABLE',
               diff_h == ['CROSS_MATCH.ENABLE', 'EXP_NAME']
               and c_exp.CROSS_MATCH.ENABLE is True
               and float(c_exp.CROSS_MATCH.TEMPERATURE) == 0.07
               and float(c_exp.CROSS_MATCH.WEIGHT) == 0.03
               and c_exp.EXP_NAME == EXP_NAME,
               {'diff_fields': diff_h,
                'EXP_NAME': c_exp.EXP_NAME,
                'CROSS_MATCH': {'ENABLE': c_exp.CROSS_MATCH.ENABLE,
                                'TEMPERATURE': c_exp.CROSS_MATCH.TEMPERATURE,
                                'WEIGHT': c_exp.CROSS_MATCH.WEIGHT}})

    c_off = load_cfg(EXP_CFG, ['CROSS_MATCH.ENABLE', 'False'])
    foff = flatten_cfg(c_off)
    diff_off = sorted(k for k in set(fh) | set(foff)
                      if fh.get(k) != foff.get(k))
    chk.record('02_switch_off_effective_config_equals_H_except_EXP_NAME',
               diff_off == ['EXP_NAME'] and c_off.CROSS_MATCH.ENABLE is False,
               {'diff_fields': diff_off})

    rejected = {}
    for label, path, opts in (
            ('zero_temperature', EXP_CFG, ['CROSS_MATCH.TEMPERATURE', '0.0']),
            ('negative_temperature', EXP_CFG,
             ['CROSS_MATCH.TEMPERATURE', '-0.1']),
            ('zero_weight', EXP_CFG, ['CROSS_MATCH.WEIGHT', '0.0']),
            ('negative_weight', EXP_CFG, ['CROSS_MATCH.WEIGHT', '-0.03']),
            ('baseline_mode', BASE_CFG, ['CROSS_MATCH.ENABLE', 'True']),
            ('rotation_projection_stack', ROT_CFG,
             ['CROSS_MATCH.ENABLE', 'True']),
            ('bad_direction_loss', EXP_CFG,
             ['MIDDLE_SUPERVISION.DIRECTION_LOSS', 'spatially_weighted']),
            ('bad_loss_head', EXP_CFG,
             ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q']),
            ('wrong_head_names', EXP_CFG, ['MODEL.HEAD.NAMES', '["heatmap"]']),
    ):
        try:
            load_cfg(path, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    chk.record('03_config_validation_rejects_invalid_parameters_and_stacks',
               all(rejected.values()), rejected)
    chk.record('04_historical_configs_still_validate',
               c_h.CROSS_MATCH.ENABLE is False
               and load_cfg(BASE_CFG).MODE == 'baseline'
               and load_cfg(ROT_CFG).MODEL.HEAD.ROTATION_PROJECTION_ENABLE
               is True,
               {'H_CROSS_MATCH_ENABLE': c_h.CROSS_MATCH.ENABLE})

    # ------------------------------------------------------------------
    # 2. UDP coordinate audit (0 / 0.5 / 1 -> 0 / 55.62416 / 111)
    # ------------------------------------------------------------------
    p_udp = torch.tensor([[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0],
                           [0.25, 0.75]]], dtype=torch.float32)
    xy_udp = normalized_to_heatmap_torch(
        p_udp, [448, 448], [112, 112], udp=True, reflect=False)
    expected_05 = 0.5 * 448.0 * 111.0 / 447.0
    expected_025 = 0.25 * 448.0 * 111.0 / 447.0
    expected_075 = 0.75 * 448.0 * 111.0 / 447.0
    udp_ok = (
        abs(float(xy_udp[0, 0, 0])) <= 1e-6
        and abs(float(xy_udp[0, 1, 0]) - expected_05) <= 1e-4
        and abs(float(xy_udp[0, 2, 0]) - 111.0) <= 1e-6
        and abs(float(xy_udp[0, 1, 1]) - expected_05) <= 1e-4
        and abs(float(xy_udp[0, 2, 1]) - 111.0) <= 1e-6
        and abs(float(xy_udp[0, 3, 0]) - expected_025) <= 1e-4
        and abs(float(xy_udp[0, 3, 1]) - expected_075) <= 1e-4
        and abs(float(xy_udp[0, 3, 0]) - float(xy_udp[0, 3, 1])) > 1.0
    )
    chk.record('05_UDP_coordinate_mapping_and_xy_order', udp_ok,
               {'xy': xy_udp[0].tolist(),
                'expected_05': expected_05,
                'expected_025': expected_025,
                'expected_075': expected_075})

    # ------------------------------------------------------------------
    # 3. Direction, directed pairing (0->1, 1->0, 2->1), hand bilinear + KL
    # ------------------------------------------------------------------
    torch.manual_seed(20261227)
    B, C, K = 3, 8, 11
    z = torch.randn(B, C, HEATMAP_SIZE, HEATMAP_SIZE, dtype=torch.float32)
    keypoints = (torch.rand(B, K, 2) * 0.7 + 0.15)
    heatmap = torch.rand(B, K, HEATMAP_SIZE, HEATMAP_SIZE) + 0.1
    v_wanted = np.array([
        [1.0, 0.0, 0.0],
        [math.cos(0.2), math.sin(0.2), 0.0],
        [math.cos(0.5), math.sin(0.5), 0.0],
    ], dtype=np.float64)
    M_np, t_np, v_ref = _make_pose_batch(v_wanted)
    M_t = torch.from_numpy(M_np).float()
    t_t = torch.from_numpy(t_np).float()
    expected_pairs = [1, 0, 1]
    expected_deg = float(np.degrees(np.arccos(np.clip(
        [v_ref[0] @ v_ref[1], v_ref[1] @ v_ref[0], v_ref[2] @ v_ref[1]],
        -1.0, 1.0))).mean())

    loss_t, vf_t, deg_t = cross_match(
        z, keypoints, M_t, t_t, heatmap, tau=0.07, input_size=INPUT_SIZE)
    ref = _numpy_cross_match_reference(
        z, keypoints, M_t, t_t, heatmap, tau=0.07, input_size=INPUT_SIZE)
    chk.record('06_nonidentity_rotation_direction_and_directed_pairing',
               ref['pairs'] == expected_pairs
               and abs(float(deg_t) - expected_deg) <= 1e-3
               and abs(ref['pair_deg'] - expected_deg) <= 1e-6
               and all(ref['has']),
               {'expected_pairs': expected_pairs,
                'reference_pairs': ref['pairs'],
                'pair_deg_torch': float(deg_t),
                'pair_deg_expected': expected_deg,
                'hand_mapped_v': v_ref.tolist()})

    first_key = (0, 0)
    first_entry = ref['per_entry'][first_key]
    chk.record('07_hand_bilinear_and_KL_match_vectorized_implementation',
               math.isfinite(float(loss_t))
               and abs(float(loss_t) - ref['loss'])
               <= max(1e-5, 1e-5 * abs(ref['loss']))
               and abs(float(vf_t) - ref['valid_fraction']) <= 1e-6
               and abs(float(deg_t) - ref['pair_deg']) <= 1e-3
               and first_entry['x'] % 1.0 != 0.0
               and first_entry['y'] % 1.0 != 0.0,
               {'vector_loss': float(loss_t),
                'hand_loss': ref['loss'],
                'abs_diff': abs(float(loss_t) - ref['loss']),
                'valid_fraction': float(vf_t),
                'pair_deg': float(deg_t),
                'sample_noninteger_entry': {
                    'point': list(first_key),
                    'x': first_entry['x'], 'y': first_entry['y'],
                    'lx': first_entry['lx'], 'ly': first_entry['ly'],
                    'kl': first_entry['kl']},
                'n_valid_entries': len(ref['per_entry'])})

    # ------------------------------------------------------------------
    # 4. Invalid entries: differentiable zeros and no contamination
    # ------------------------------------------------------------------
    torch.manual_seed(101)
    Bc, Cc, Kc = 2, 6, 11
    zc = torch.randn(Bc, Cc, HEATMAP_SIZE, HEATMAP_SIZE, requires_grad=True)
    kpc = torch.rand(Bc, Kc, 2) * 0.7 + 0.15
    hc = torch.rand(Bc, Kc, HEATMAP_SIZE, HEATMAP_SIZE) + 0.1
    vectors_c = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    Mc = np.stack([_rotation((0.2, 0.7, 0.4), 0.6),
                   _rotation((1.0, -0.2, 0.3), 0.9)], axis=0)
    tc = np.stack([-Mc[i].T @ vectors_c[i] for i in range(Bc)], axis=0)
    Mc_t = torch.from_numpy(Mc).float()
    tc_t = torch.from_numpy(tc).float()
    base2, _, _ = cross_match(zc, kpc, Mc_t, tc_t, hc,
                              tau=0.07, input_size=INPUT_SIZE)
    base2_f = float(base2.detach())
    total_entries = Bc * Kc
    ref_c = _numpy_cross_match_reference(
        zc.detach(), kpc, Mc_t, tc_t, hc, tau=0.07, input_size=INPUT_SIZE)
    remaining = [val['kl'] for key, val in ref_c['per_entry'].items()
                 if key[1] != 0]
    expected_remaining = float(sum(remaining) / len(remaining))

    hm_empty_one = hc.clone()
    hm_empty_one[0, 0] = 0.0
    loss_empty_one, vf_empty, _ = cross_match(
        zc, kpc, Mc_t, tc_t, hm_empty_one, tau=0.07, input_size=INPUT_SIZE)
    kp_oob = kpc.clone()
    kp_oob[0, 0, 0] = 1.2
    loss_oob, vf_oob, _ = cross_match(
        zc, kp_oob, Mc_t, tc_t, hc, tau=0.07, input_size=INPUT_SIZE)
    kp_nan = kpc.clone()
    kp_nan[0, 0, 1] = float('nan')
    loss_nan, vf_nan, _ = cross_match(
        zc, kp_nan, Mc_t, tc_t, hc, tau=0.07, input_size=INPUT_SIZE)
    kp_inf = kpc.clone()
    kp_inf[0, 0, 0] = float('inf')
    loss_inf, vf_inf, _ = cross_match(
        zc, kp_inf, Mc_t, tc_t, hc, tau=0.07, input_size=INPUT_SIZE)
    expected_vf = float(len(remaining)) / float(total_entries)
    contamination = {
        'empty_one': abs(float(loss_empty_one.detach())
                         - expected_remaining),
        'oob': abs(float(loss_oob.detach()) - expected_remaining),
        'nan_coord': abs(float(loss_nan.detach()) - expected_remaining),
        'inf_coord': abs(float(loss_inf.detach()) - expected_remaining),
    }
    vf_diffs = {
        'empty_one': abs(float(vf_empty) - expected_vf),
        'oob': abs(float(vf_oob) - expected_vf),
        'nan_coord': abs(float(vf_nan) - expected_vf),
        'inf_coord': abs(float(vf_inf) - expected_vf),
    }
    tol = max(1e-4, 1e-4 * abs(expected_remaining))
    chk.record('08_invalid_point_out_of_bounds_nonfinite_do_not_contaminate',
               all(v <= tol for v in contamination.values())
               and all(v <= 1e-6 for v in vf_diffs.values()),
               {'base_loss': base2_f,
                'expected_remaining_loss': expected_remaining,
                'n_valid_remaining': len(remaining),
                'abs_diffs': contamination,
                'valid_fraction_diffs': vf_diffs})

    # Invalid pose in a third sample must not change the valid pair 0<->1.
    Bp, Cp, Kp = 3, 6, 11
    zp = torch.randn(Bp, Cp, HEATMAP_SIZE, HEATMAP_SIZE)
    kpp = torch.rand(Bp, Kp, 2) * 0.7 + 0.15
    hp = torch.rand(Bp, Kp, HEATMAP_SIZE, HEATMAP_SIZE) + 0.1
    vectors_p = v_wanted
    Mp_np, tp_np, _ = _make_pose_batch(vectors_p)
    Mp_t = torch.from_numpy(Mp_np).float()
    tp_t = torch.from_numpy(tp_np).float()
    loss3, _, _ = cross_match(zp, kpp, Mp_t, tp_t, hp,
                              tau=0.07, input_size=INPUT_SIZE)
    tp_nan = tp_t.clone()
    tp_nan[2] = float('nan')
    loss3_nan_pose, _, _ = cross_match(
        zp, kpp, Mp_t, tp_nan, hp, tau=0.07, input_size=INPUT_SIZE)
    tp_zero = tp_t.clone()
    tp_zero[2] = 0.0
    loss3_zero_pose, _, _ = cross_match(
        zp, kpp, Mp_t, tp_zero, hp, tau=0.07, input_size=INPUT_SIZE)
    # Remove sample 2 entirely; samples 0 and 1 pair with each other in both.
    loss2_sub, _, _ = cross_match(
        zp[:2], kpp[:2], Mp_t[:2], tp_t[:2], hp[:2],
        tau=0.07, input_size=INPUT_SIZE)
    chk.record('09_invalid_pose_is_excluded_without_contaminating_valid_pair',
               abs(float(loss3_nan_pose) - float(loss2_sub))
               <= max(1e-5, 1e-5 * abs(float(loss2_sub)))
               and abs(float(loss3_zero_pose) - float(loss2_sub))
               <= max(1e-5, 1e-5 * abs(float(loss2_sub))),
               {'valid_subset_loss': float(loss2_sub),
                'nan_pose_loss': float(loss3_nan_pose),
                'zero_pose_loss': float(loss3_zero_pose),
                'full_loss': float(loss3)})

    # Single image / all invalid / all empty / all invalid pose -> differentiable zero.
    zero_cases = {}
    zz = torch.randn(1, 4, HEATMAP_SIZE, HEATMAP_SIZE, requires_grad=True)
    kp1 = torch.rand(1, 3, 2) * 0.7 + 0.15
    h1 = torch.rand(1, 3, HEATMAP_SIZE, HEATMAP_SIZE) + 0.1
    M1 = torch.eye(3).unsqueeze(0)
    t1 = torch.tensor([[[1.0, 0.0, 0.0]]])
    l_single, vf_single, deg_single = cross_match(
        zz, kp1, M1, t1, h1, tau=0.07, input_size=INPUT_SIZE)
    l_single.backward()
    single_ok = (float(l_single.detach()) == 0.0 and float(vf_single) == 0.0
                 and float(deg_single) == 0.0
                 and l_single.requires_grad
                 and bool(torch.isfinite(zz.grad).all())
                 and float(zz.grad.abs().sum()) == 0.0)
    zero_cases['single_image'] = single_ok

    for label, kp_bad, t_bad, hm_bad in (
            ('all_keypoints_oob', kp1.expand(2, -1, -1).clone() + 2.0,
             t1.expand(2, -1, -1).clone(), h1.expand(2, -1, -1, -1).clone()),
            ('all_keypoints_nan', torch.full((2, 3, 2), float('nan')),
             t1.expand(2, -1, -1).clone(), h1.expand(2, -1, -1, -1).clone()),
            ('all_empty_gaussians', kp1.expand(2, -1, -1).clone(),
             t1.expand(2, -1, -1).clone(), torch.zeros(2, 3, HEATMAP_SIZE,
                                                       HEATMAP_SIZE)),
            ('all_invalid_pose_nan', kp1.expand(2, -1, -1).clone(),
             torch.full((2, 1, 3), float('nan')),
             h1.expand(2, -1, -1, -1).clone()),
            ('all_invalid_pose_zero', kp1.expand(2, -1, -1).clone(),
             torch.zeros(2, 1, 3), h1.expand(2, -1, -1, -1).clone()),
    ):
        z2 = torch.randn(2, 4, HEATMAP_SIZE, HEATMAP_SIZE, requires_grad=True)
        t_in = t_bad if t_bad.ndim == 3 and t_bad.shape[1] == 1 else t_bad
        if t_in.ndim == 4:
            t_in = t_in.squeeze(2)
        if t_in.ndim == 2:
            t_in = t_in.unsqueeze(1)
        M_eye = torch.eye(3).repeat(2, 1, 1)
        l0, vf0, deg0 = cross_match(
            z2, kp_bad, M_eye, t_in, hm_bad, tau=0.07, input_size=INPUT_SIZE)
        l0.backward()
        zero_cases[label] = (
            float(l0.detach()) == 0.0 and float(vf0) == 0.0
            and float(deg0) == 0.0 and l0.requires_grad
            and bool(torch.isfinite(z2.grad).all())
            and float(z2.grad.abs().sum()) == 0.0)
    chk.record('10_no_valid_entry_gives_differentiable_zero', all(zero_cases.values()),
               zero_cases)

    # ------------------------------------------------------------------
    # 5. Independent query-side and retrieved-key-side gradients
    # ------------------------------------------------------------------
    torch.manual_seed(202)
    z_g = torch.randn(3, 6, HEATMAP_SIZE, HEATMAP_SIZE, requires_grad=True)
    kp_g = torch.rand(3, 11, 2) * 0.7 + 0.15
    kp_g[0] = 2.0  # sample 0 has no valid point: 0->1 and 1->0 are masked
    hm_g = torch.rand(3, 11, HEATMAP_SIZE, HEATMAP_SIZE) + 0.1
    Mg_np, tg_np, _ = _make_pose_batch(v_wanted)
    loss_g, vf_g, deg_g = cross_match(
        z_g, kp_g, torch.from_numpy(Mg_np).float(),
        torch.from_numpy(tg_np).float(), hm_g, tau=0.07, input_size=INPUT_SIZE)
    loss_g.backward()
    g_abs = z_g.grad.abs()
    query_side = float(g_abs[2].sum())
    key_side = float(g_abs[1].sum())
    source_removed = float(g_abs[0].sum())
    # Query-side nonzero support should stay at the 2x2 bilinear neighborhoods
    # around sampled keypoints (sample 2 is never the target of a valid pair).
    nonzero_channels = (g_abs[2].sum(0) > 0)
    chk.record('11_query_and_retrieved_feature_gradients_both_nonzero',
               bool(torch.isfinite(loss_g.detach()))
               and bool(torch.isfinite(z_g.grad).all())
               and float(vf_g) > 0.0
               and query_side > 0.0 and key_side > 0.0
               and source_removed == 0.0
               and int(nonzero_channels.sum()) > 0,
               {'loss': float(loss_g.detach()),
                'valid_fraction': float(vf_g),
                'query_sample_grad_abs_sum': query_side,
                'retrieved_sample_grad_abs_sum': key_side,
                'invalid_sample_grad_abs_sum': source_removed,
                'query_nonzero_positions': int(nonzero_channels.sum())})

    # ------------------------------------------------------------------
    # 6. Model integration: init parity, forward, loss weight, inference
    # ------------------------------------------------------------------
    device = torch.device('cpu')
    model_h = build_model(c_h, seed=2025, device=device)
    model_x = build_model(c_exp, seed=2025, device=device)
    sd_h, sd_x = model_h.state_dict(), model_x.state_dict()
    init_same = (list(sd_h) == list(sd_x)
                 and all(torch.equal(sd_h[k], sd_x[k]) for k in sd_h))
    head_x = model_x.heads[0]
    head_h = model_h.heads[0]
    chk.record('12_identical_initialization_and_original_head_subclass',
               init_same
               and isinstance(head_x, ViTPoseCrossMatchHead)
               and isinstance(head_x, ViTPoseHead)
               and not isinstance(head_h, ViTPoseCrossMatchHead)
               and isinstance(head_x.match_loss, LossCrossMatch)
               and len(list(head_x.match_loss.parameters())) == 0
               and len(list(head_x.match_loss.buffers())) == 0
               and float(head_x.match_weight) == 0.03
               and float(head_x.match_loss.temperature) == 0.07
               and (head_x.loss.__class__ is LossHeatmapMSE),
               {'head_class': type(head_x).__name__,
                'head_params': int(sum(p.numel() for p in head_x.parameters())),
                'match_loss_params': int(sum(
                    p.numel() for p in head_x.match_loss.parameters())),
                'match_weight': head_x.match_weight,
                'temperature': head_x.match_loss.temperature})

    # Build switch-off model with the same weights as H.
    model_off = build_model(c_off, seed=999, device=device)
    model_off.load_state_dict(sd_h, strict=True)
    model_x.load_state_dict(sd_h, strict=True)
    model_h.load_state_dict(sd_h, strict=True)
    chk.record('13_head_target_keys_only_extended_when_enabled',
               set(('keypoints', 'rotationmatrix', 'translation')) <= set(
                   model_x.head_target_keys)
               and list(model_x.head_target_keys).count('keypoints') == 1
               and list(model_x.head_target_keys).count('rotationmatrix') == 1
               and list(model_x.head_target_keys).count('translation') == 1
               and 'keypoints' not in model_h.head_target_keys
               and 'rotationmatrix' not in model_h.head_target_keys
               and 'translation' not in model_h.head_target_keys
               and 'keypoints' not in model_off.head_target_keys
               and model_off.head_target_keys == model_h.head_target_keys,
               {'cross': list(model_x.head_target_keys),
                'H': list(model_h.head_target_keys)})

    torch.manual_seed(303)
    Bm = 3
    images = torch.randn(Bm, 3, 448, 448)
    keypoints_b = torch.rand(Bm, 11, 2) * 0.7 + 0.15
    heatmap_b = torch.rand(Bm, 11, 112, 112) + 0.1
    direction_b = torch.nn.functional.normalize(
        torch.randn(Bm, 11, 3), dim=-1)
    vectors_m = np.array([[1.0, 0.0, 0.0],
                          [math.cos(0.2), math.sin(0.2), 0.0],
                          [math.cos(0.5), math.sin(0.5), 0.0]])
    Mm_np, tm_np, _ = _make_pose_batch(vectors_m)
    rot_b = torch.from_numpy(Mm_np).float()
    trans_b = torch.from_numpy(tm_np).float()
    train_targets = dict(heatmap=heatmap_b, keypoints=keypoints_b,
                         rotationmatrix=rot_b, translation=trans_b,
                         direction=direction_b)

    # H vs switch-off: output, total loss and gradients match.
    model_h.train()
    model_off.train()
    model_h.zero_grad(set_to_none=True)
    model_off.zero_grad(set_to_none=True)
    loss_h, items_h = model_h(images, is_train=True, gpu=device,
                              **train_targets)
    loss_off, items_off = model_off(images, is_train=True, gpu=device,
                                    **train_targets)
    loss_h.backward()
    loss_off.backward()
    max_grad_diff = 0.0
    grad_same = True
    for (n_h, p_h), (n_off, p_off) in zip(model_h.named_parameters(),
                                          model_off.named_parameters()):
        gh = p_h.grad
        go = p_off.grad
        if (gh is None) != (go is None):
            grad_same = False
            break
        if gh is not None:
            d = float((gh - go).abs().max())
            max_grad_diff = max(max_grad_diff, d)
            if d > 1e-5:
                grad_same = False
                break
    chk.record('14_H_vs_switch_off_output_loss_gradient_parity',
               abs(float(loss_h.detach()) - float(loss_off.detach())) <= 1e-4
               and abs(float(items_h['hmap']) - float(items_off['hmap'])) <= 1e-4
               and abs(float(items_h['geom_dir'])
                       - float(items_off['geom_dir'])) <= 1e-4
               and grad_same,
               {'loss_H': float(loss_h.detach()),
                'loss_off': float(loss_off.detach()),
                'max_grad_diff': max_grad_diff})

    # Cross-match training forward: total formula and detached scalars.
    model_x.train()
    model_x.zero_grad(set_to_none=True)
    loss_x, items_x = model_x(images, is_train=True, gpu=device,
                              **train_targets)
    loss_x.backward()
    weight = float(c_exp.CROSS_MATCH.WEIGHT)
    total_ref = (float(items_x['hmap'])
                 + 0.1 * float(items_x['geom_dir'])
                 + weight * float(items_x['match_kl']))
    train_x_ok = (
        bool(torch.isfinite(loss_x.detach()))
        and abs(float(loss_x.detach()) - total_ref) <= max(
            1e-4, 1e-4 * abs(total_ref))
        and abs(float(items_x['hmap']) - float(items_h['hmap'])) <= 1e-4
        and abs(float(items_x['geom_dir']) - float(items_h['geom_dir'])) <= 1e-4
        and abs(float(items_x['match_weighted'])
                - weight * float(items_x['match_kl'])) <= 1e-6
        and float(items_x['match_kl']) > 0.0
        and 0.0 < float(items_x['match_valid_fraction']) <= 1.0
        and float(items_x['match_pair_deg']) > 0.0
        and all(not torch.is_tensor(v) or not v.requires_grad
                for v in items_x.values())
        and model_x.loss_factors == [1.0, 0.1]
        and all(_tensor_grad_ok(p.grad) for p in model_x.parameters()
                if p.grad is not None)
        and any(p.grad is not None and float(p.grad.abs().sum()) > 0
                for p in model_x.heads[0].parameters())
    )
    chk.record('15_training_total_loss_weight_applied_once_and_scalars_detached',
               train_x_ok,
               {'loss': float(loss_x.detach()),
                'total_ref': total_ref,
                'hmap': float(items_x['hmap']),
                'geom_dir': float(items_x['geom_dir']),
                'match_kl': float(items_x['match_kl']),
                'match_weighted': float(items_x['match_weighted']),
                'match_valid_fraction': float(items_x['match_valid_fraction']),
                'match_pair_deg': float(items_x['match_pair_deg']),
                'loss_factors': list(model_x.loss_factors)})

    # Single-image training: no partner, match loss is zero and total equals H.
    model_x.train()
    model_h.train()
    model_x.zero_grad(set_to_none=True)
    model_h.zero_grad(set_to_none=True)
    single_targets = {k: v[:1] for k, v in train_targets.items()}
    loss_x1, items_x1 = model_x(images[:1], is_train=True, gpu=device,
                                **single_targets)
    loss_h1, items_h1 = model_h(images[:1], is_train=True, gpu=device,
                                **single_targets)
    loss_x1.backward()
    loss_h1.backward()
    max_single_grad_diff = 0.0
    for p_x, p_h in zip(model_x.parameters(), model_h.parameters()):
        if p_x.grad is None and p_h.grad is None:
            continue
        if (p_x.grad is None) != (p_h.grad is None):
            max_single_grad_diff = float('inf')
            break
        max_single_grad_diff = max(
            max_single_grad_diff,
            float((p_x.grad - p_h.grad).abs().max()))
    chk.record('16_single_image_training_match_zero_equals_H',
               float(items_x1['match_kl']) == 0.0
               and float(items_x1['match_weighted']) == 0.0
               and float(items_x1['match_valid_fraction']) == 0.0
               and float(items_x1['match_pair_deg']) == 0.0
               and abs(float(loss_x1.detach()) - float(loss_h1.detach()))
               <= 1e-4
               and abs(float(items_x1['hmap']) - float(items_h1['hmap']))
               <= 1e-4
               and max_single_grad_diff <= 1e-5,
               {'loss_cross': float(loss_x1.detach()),
                'loss_H': float(loss_h1.detach()),
                'match_kl': float(items_x1['match_kl']),
                'max_grad_diff': max_single_grad_diff})

    # Inference: same weights as H; no match execution, one decode; single and
    # mixed batches agree; no labels passed.
    eval_targets = dict((k, v[:2]) for k, v in train_targets.items())
    model_h.eval()
    model_x.eval()
    model_off.eval()
    match_calls = [0]
    deconv_calls = [0]
    h_match = head_x.match_loss.register_forward_hook(
        lambda module, inputs, output: match_calls.__setitem__(
            0, match_calls[0] + 1))
    h_deconv = head_x.deconv1.register_forward_hook(
        lambda module, inputs, output: deconv_calls.__setitem__(
            0, deconv_calls[0] + 1))
    try:
        with torch.no_grad():
            out_h_single = model_h(images[:1], is_train=False)[0]
            out_x_single = model_x(images[:1], is_train=False)[0]
            out_off_single = model_off(images[:1], is_train=False)[0]
            out_h_mixed = model_h(images[:2], is_train=False)[0]
            out_x_mixed = model_x(images[:2], is_train=False)[0]
            out_x_member = model_x(images[1:2], is_train=False)[0]
    finally:
        h_match.remove()
        h_deconv.remove()
    single_eval_diff = float((out_x_single - out_h_single).abs().max())
    mixed_eval_diff = float((out_x_mixed - out_h_mixed).abs().max())
    mix_split_diff = max(
        float((out_x_mixed[:1] - out_x_single).abs().max()),
        float((out_x_mixed[1:2] - out_x_member).abs().max()))
    chk.record('17_inference_matches_H_single_and_mixed_batches_no_matching',
               single_eval_diff <= 1e-6
               and mixed_eval_diff <= 1e-6
               and mix_split_diff <= 1e-5
               and float((out_off_single - out_h_single).abs().max()) <= 1e-6
               and match_calls[0] == 0
               and deconv_calls[0] == 3  # one decode per cross-match forward
               and tuple(out_x_mixed.shape) == (2, 11, 112, 112),
               {'single_max_abs_vs_H': single_eval_diff,
                'mixed_max_abs_vs_H': mixed_eval_diff,
                'mixed_vs_single_max_abs': mix_split_diff,
                'match_loss_calls': match_calls[0],
                'deconv1_calls_three_forwards': deconv_calls[0]})

    # Eval passed extra labels still must not compute matching or read pose.
    match_calls2 = [0]
    h_match2 = head_x.match_loss.register_forward_hook(
        lambda module, inputs, output: match_calls2.__setitem__(
            0, match_calls2[0] + 1))
    try:
        with torch.no_grad():
            out_eval_labels = model_x(images[:2], is_train=False,
                                      **eval_targets)[0]
    finally:
        h_match2.remove()
    chk.record('18_eval_ignores_labels_and_never_runs_matching',
               match_calls2[0] == 0
               and float((out_eval_labels - out_h_mixed).abs().max()) <= 1e-6,
               {'match_loss_calls': match_calls2[0],
                'max_abs_vs_H': float((out_eval_labels - out_h_mixed).abs().max())})

    # Missing training fields give a clear error.
    missing_errors = {}
    head_x.eval()
    feat_small = [torch.randn(1, 384, 28, 28)]
    for missing_key in ('keypoints', 'rotationmatrix', 'translation'):
        t_bad = {k: (v[:1] if torch.is_tensor(v) else v)
                 for k, v in train_targets.items()}
        t_bad.pop(missing_key)
        try:
            head_x(feat_small, **t_bad)
            missing_errors[missing_key] = False
        except KeyError as exc:
            missing_errors[missing_key] = missing_key in str(exc)
    # Also through the model forward filtering path.
    model_x.train()
    t_bad = {k: (v[:1] if torch.is_tensor(v) else v)
             for k, v in train_targets.items()}
    t_bad.pop('translation')
    try:
        model_x(images[:1], is_train=True, gpu=device, **t_bad)
        missing_errors['model_forward_translation'] = False
    except KeyError as exc:
        missing_errors['model_forward_translation'] = 'translation' in str(exc)
    chk.record('19_training_missing_target_fields_raise_clear_error',
               all(missing_errors.values()), missing_errors)

    # No graph tensor cached on the head after a training forward.
    model_x.train()
    model_x.zero_grad(set_to_none=True)
    _ = model_x(images[:2], is_train=True, gpu=device, **eval_targets)
    cached = [key for key, val in head_x.__dict__.items()
              if torch.is_tensor(val) and val.requires_grad]
    chk.record('20_no_autograd_tensor_cached_on_head_instance',
               len(cached) == 0, {'cached_graph_attrs': cached})

    # ------------------------------------------------------------------
    # 7. Strict load, strip_training_only_heads, parameter/FLOP cost
    # ------------------------------------------------------------------
    model_x.eval()
    with torch.no_grad():
        out_ref = model_x(images[:2], is_train=False)[0]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'cross_match.pth.tar')
        torch.save({'state_dict': model_x.state_dict()}, path)
        loaded = torch.load(path, map_location='cpu')
    model_reload = build_model(c_exp, seed=999, device=device)
    load_res = model_reload.load_state_dict(loaded['state_dict'], strict=True)
    model_reload.eval()
    with torch.no_grad():
        out_reload = model_reload(images[:2], is_train=False)[0]
    model_h_reload = build_model(c_h, seed=777, device=device)
    h_load_res = model_h_reload.load_state_dict(sd_h, strict=True)
    strict_ok = (
        not load_res.missing_keys and not load_res.unexpected_keys
        and not h_load_res.missing_keys and not h_load_res.unexpected_keys
        and list(sd_h) == list(loaded['state_dict'])
        and float((out_reload - out_ref).abs().max()) == 0.0
    )
    chk.record('21_strict_save_reload_and_H_state_dict_compatibility',
               strict_ok,
               {'max_abs_diff': float((out_reload - out_ref).abs().max()),
                'H_strict_load_missing': list(h_load_res.missing_keys),
                'H_strict_load_unexpected': list(h_load_res.unexpected_keys)})

    strip_model = copy.deepcopy(model_x).eval()
    with torch.no_grad():
        out_before_strip = strip_model(images[:2], is_train=False)[0]
    strip_model.strip_training_only_heads()
    with torch.no_grad():
        out_after_strip = strip_model(images[:2], is_train=False)[0]
    strip_ok = (
        strip_model.head_names == ['heatmap']
        and len(strip_model.heads) == 1
        and isinstance(strip_model.heads[0], ViTPoseCrossMatchHead)
        and all(not getattr(h, 'training_only', False)
                for h in strip_model.heads)
        and float((out_after_strip - out_before_strip).abs().max()) == 0.0
        and tuple(out_after_strip.shape) == (2, 11, 112, 112)
    )
    chk.record('22_strip_training_only_heads_preserves_inference',
               strip_ok,
               {'max_abs_diff': float(
                   (out_after_strip - out_before_strip).abs().max()),
                'head_names': strip_model.head_names,
                'head_class': type(strip_model.heads[0]).__name__})

    counts_h = parameter_counts(model_h)
    counts_x = parameter_counts(model_x)
    counts_off = parameter_counts(model_off)
    counts_strip = parameter_counts(strip_model)
    params_ok = (
        counts_h['params_training_total'] == H_TRAIN
        and counts_h['params_inference_total'] == H_INFER
        and counts_h['params_training_only'] == H_TRAIN_ONLY
        and counts_x['params_training_total'] == H_TRAIN
        and counts_x['params_inference_total'] == H_INFER
        and counts_x['params_training_only'] == H_TRAIN_ONLY
        and counts_off['params_training_total'] == H_TRAIN
        and counts_off['params_inference_total'] == H_INFER
        and counts_strip['params_training_total'] == H_INFER
        and counts_strip['params_training_only'] == 0
    )
    chk.record('23_zero_added_learnable_parameters_training_and_deployment',
               params_ok,
               {'H': {k: counts_h[k] for k in (
                   'params_training_total', 'params_inference_total',
                   'params_training_only')},
                'cross_match': {k: counts_x[k] for k in (
                    'params_training_total', 'params_inference_total',
                    'params_training_only')},
                'cross_match_off': {k: counts_off[k] for k in (
                    'params_training_total', 'params_inference_total',
                    'params_training_only')},
                'stripped': {k: counts_strip[k] for k in (
                    'params_training_total', 'params_inference_total',
                    'params_training_only')}})

    flops_h = count_flops(model_h, c_h, torch.device('cpu'),
                          input_size=(448, 448))
    flops_x = count_flops(model_x, c_exp, torch.device('cpu'),
                          input_size=(448, 448))
    chk.record('24_inference_FLOPs_unchanged_vs_H',
               flops_h == H_FLOPS and flops_x == flops_h,
               {'H_flops': flops_h, 'cross_match_flops': flops_x,
                'expected_H_flops': H_FLOPS})

    # ------------------------------------------------------------------
    # 8. FP32 and BF16 autocast finiteness
    # ------------------------------------------------------------------
    torch.manual_seed(404)
    z_fp = torch.randn(2, 6, HEATMAP_SIZE, HEATMAP_SIZE, requires_grad=True)
    kp_fp = torch.rand(2, 5, 2) * 0.7 + 0.15
    hm_fp = torch.rand(2, 5, HEATMAP_SIZE, HEATMAP_SIZE) + 0.1
    M_fp = torch.eye(3).repeat(2, 1, 1)
    t_fp = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    loss_fp, _, _ = cross_match(z_fp, kp_fp, M_fp, t_fp, hm_fp,
                                tau=0.07, input_size=INPUT_SIZE)
    loss_fp.backward()
    fp32_ok = (bool(torch.isfinite(loss_fp.detach()))
               and _tensor_grad_ok(z_fp.grad)
               and float(z_fp.grad.abs().sum()) > 0.0)

    bf16_info = {'available': torch.cuda.is_available()
                 and torch.cuda.is_bf16_supported()}
    if bf16_info['available']:
        dev = torch.device('cuda:0')
        z_bf = torch.randn(2, 6, HEATMAP_SIZE, HEATMAP_SIZE, device=dev,
                           dtype=torch.bfloat16, requires_grad=True)
        kp_bf = kp_fp.to(dev)
        hm_bf = hm_fp.to(dev)
        M_bf = M_fp.to(dev)
        t_bf = t_fp.to(dev)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss_bf, _, _ = cross_match(
                z_bf, kp_bf, M_bf, t_bf, hm_bf,
                tau=0.07, input_size=INPUT_SIZE)
        loss_bf.backward()
        bf16_loss_ok = (bool(torch.isfinite(loss_bf.detach()))
                        and _tensor_grad_ok(z_bf.grad)
                        and float(z_bf.grad.abs().sum()) > 0.0
                        and loss_bf.dtype == torch.float32)

        model_bf = copy.deepcopy(model_x).to(dev)
        model_bf.train()
        model_bf.zero_grad(set_to_none=True)
        imgs_bf = images[:2].to(dev)
        t_bf_model = {k: v[:2].to(dev) for k, v in train_targets.items()}
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss_bf_m, items_bf_m = model_bf(
                imgs_bf, is_train=True, gpu=dev, **t_bf_model)
        loss_bf_m.backward()
        bf16_model_ok = (
            bool(torch.isfinite(loss_bf_m.detach()))
            and all(_tensor_grad_ok(p.grad)
                    for p in model_bf.parameters() if p.grad is not None)
            and all(torch.isfinite(v).all() if torch.is_tensor(v) else True
                    for v in items_bf_m.values())
            and float(items_bf_m['match_kl']) > 0.0
            and abs(float(items_bf_m['match_weighted'])
                    - 0.03 * float(items_bf_m['match_kl'])) <= 1e-5)
        bf16_ok = bf16_loss_ok and bf16_model_ok
        bf16_info.update({
            'loss': float(loss_bf.detach()),
            'loss_dtype': str(loss_bf.dtype),
            'grad_max_abs': float(z_bf.grad.abs().max()),
            'model_loss': float(loss_bf_m.detach()),
            'model_match_kl': float(items_bf_m['match_kl']),
            'model_match_weighted': float(items_bf_m['match_weighted']),
            'model_ok': bool(bf16_model_ok),
            'loss_ok': bool(bf16_loss_ok),
        })
    else:
        bf16_ok = True
        bf16_info['skipped'] = 'no CUDA BF16'
    chk.record('25_fp32_and_available_BF16_autocast_finite', fp32_ok and bf16_ok,
               {'fp32_loss': float(loss_fp.detach()),
                'fp32_grad_finite': bool(_tensor_grad_ok(z_fp.grad)),
                'bf16': bf16_info})

    # ------------------------------------------------------------------
    # 9. TensorBoard tags, trainer key set and exporter mapping
    # ------------------------------------------------------------------
    from train import TB_KEY_TAGS
    from tools import export_tensorboard
    match_keys = ('match_kl', 'match_weighted', 'match_valid_fraction',
                  'match_pair_deg')
    match_tags = {f'train/{k}' for k in match_keys}
    tags_equal = TB_KEY_TAGS == export_tensorboard.KEY_TAGS
    tags_present = (match_tags <= TB_KEY_TAGS
                    and match_tags <= export_tensorboard.KEY_TAGS)
    log_line = (
        'Epoch 01/30 train summary | hmap 2.0 | match_kl 0.5 | '
        'match_weighted 0.015 | match_valid_fraction 0.9 | '
        'match_pair_deg 12.3 | geom_dir 1.0\n'
        'Validation 01/30 summary | heat_eR 1.00 deg | final_pose 0.0100\n')
    with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False) as fh_tmp:
        fh_tmp.write(log_line)
        log_path = fh_tmp.name
    try:
        rows = export_tensorboard.parse_log(log_path)
    finally:
        os.unlink(log_path)
    parse_ok = (len(rows) == 1
                and abs(rows[0].get('train_match_kl', -1) - 0.5) <= 1e-9
                and abs(rows[0].get('train_match_weighted', -1) - 0.015)
                <= 1e-9
                and abs(rows[0].get('train_match_valid_fraction', -1) - 0.9)
                <= 1e-9
                and abs(rows[0].get('train_match_pair_deg', -1) - 12.3)
                <= 1e-9)
    export_src = open(_abs('src/tools/export_tensorboard.py'),
                      encoding='utf-8').read()
    mapping_ok = all(f"train_{k}" in export_src for k in match_keys)
    chk.record('26_tensorboard_tags_export_mapping_consistent',
               tags_equal and tags_present and parse_ok and mapping_ok,
               {'TB_KEY_TAGS_equals_KEY_TAGS': bool(tags_equal),
                'match_tags_present': sorted(match_tags),
                'parse_ok': bool(parse_ok),
                'mapping_ok': bool(mapping_ok)})

    results['passed'] = sum(1 for r in chk.results if r['pass'])
    results['total'] = len(chk.results)
    results['all_passed'] = bool(chk.ok)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', default=None,
                        help='optional path to write the JSON summary')
    args = parser.parse_args()
    out = build_checks()
    text = json.dumps(out, indent=2)
    print(f"{out['passed']}/{out['total']} passed")
    for row in out['checks']:
        print(f"  [{'PASS' if row['pass'] else 'FAIL'}] {row['name']}")
    if args.json:
        path = _abs(args.json)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as handle:
            handle.write(text + '\n')
    else:
        default = os.path.join(
            ROOT, 'results/diagnostics/midgeom_cross_match_verify/summary.json')
        os.makedirs(os.path.dirname(default), exist_ok=True)
        with open(default, 'w') as handle:
            handle.write(text + '\n')
        print(f'summary -> {default}')
    if not out['all_passed']:
        for row in out['checks']:
            if not row['pass']:
                print(json.dumps(row, indent=2))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
