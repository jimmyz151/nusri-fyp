"""No-training verification for Pair-Transport (zznet-S-pair-transport.yaml).

Uses artificial tensors, synthetic targets and local repository functions only.
It never reads SPEED+ images, masks, styles or labels and never starts training
or an official test.  Covers the required engineering checks:
config isolation/rejection, preserved Pair-R initialization/outputs, S0/D0/A/U/P
semantics, midpoint logits/C normalization, continuous UDP q = p_i + p_j
mapping, integer/half-pixel/boundary targets, FFT vs direct cross-correlation,
delta/coincident/boundary transport, fusion identities, negative S0, KL edge
cases, L_pair on S0, L_main on fused S, backward propagation including main
loss -> midpoint branch, 11-channel order, B=1/B=2, CUDA BF16 FP32 FFT,
checkpoint reload/inference consistency and measured Params/FLOPs.  A separate
DARK double-Gaussian drift check compares S0, early linear fusion and the
weak-response supplement formula (engineering check only).
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import copy
import json
import math
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import _init_paths
from config import cfg, update_config
from dataset.target_generators import HeatmapGenerator
from nets import build_spnv2
from nets.heads import ViTPosePairRHead, build_head
from nets.heads.vitpose_pair_r import (
    ATTACHMENT_INDICES,
    GROUPED_ORDER,
    PAIR_I,
    PAIR_J,
    reconstruct_heatmaps,
)
from nets.heads.pair_transport import (
    FFT_SIZE,
    MIDPOINT_GRID,
    PairMidpointBranch,
    build_midpoint_probability_target,
    evidence_transport,
    fuse_evidence_transport,
    midpoint_kl_loss,
    pair_midpoint_coordinates,
    pair_valid_mask,
)
from nets.loss import LossHeatmapMSE
from utils.cost import count_flops, parameter_counts
from utils.postprocess import (
    _dark_kernel_size,
    _refine_dark_udp,
    normalized_to_heatmap,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

R_CFG = 'configs/active/zznet-S-pair-r.yaml'
EXP_CFG = 'configs/active/zznet-S-pair-transport.yaml'
S_CFG = 'configs/active/zznet-S-pair-s.yaml'
T_CFG = 'configs/active/zznet-S-pair-t.yaml'
DIR_CFG = 'configs/active/zznet-S-pair-direction.yaml'
SPLIT_CFG = 'configs/active/zznet-S-pair-split.yaml'
AFFINE_CFG = 'configs/active/zznet-S-pair-affine.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
D2B_CFG = 'configs/active/zznet-S-d2b-surface-exposure.yaml'

R_INFER = 22845579
EXP_INFER = 22847643
R_FLOPS = 48185985024
MIDPOINT_EXTRA = 128 * 16 + 16       # 2064
EXPECTED_CONV_FLOPS = 2 * 128 * 16 * 112 * 112
EXP_NAME = 'zznet-S_baseline_v3_pair_transport_261225_seed2025'

TRANSPORT_OPS = (
    'r_midpoint', 'r_midpoint_weighted', 'r_transport_delta_rms',
    'r_transport_source_rms', 'r_transport_valid_pairs',
)


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_cfg(path, opts=()):
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=_abs(path), opts=list(opts)))
    return c


def flatten_cfg(node, prefix=''):
    out = {}
    if hasattr(node, 'keys'):
        for key in node.keys():
            value = node[key]
            name = f'{prefix}.{key}' if prefix else key
            if hasattr(value, 'keys') or isinstance(value, dict):
                out.update(flatten_cfg(value, name))
            else:
                out[name] = value
    return out


def build_model(c, seed=2025, pretrained=False):
    cc = c.clone()
    cc.defrost()
    if not pretrained:
        cc.MODEL.BACKBONE.PRETRAINED = None
    cc.MODEL.PRETRAIN_FILE = None
    cc.freeze()
    torch.manual_seed(seed)
    np.random.seed(seed)
    return build_spnv2(cc), cc


def make_hm_gen(c):
    out = [int(s / int(c.DATASET.OUTPUT_SIZE[0])) for s in c.DATASET.INPUT_SIZE]
    return HeatmapGenerator(
        out, int(c.DATASET.NUM_KEYPOINTS), float(c.DATASET.SIGMA),
        udp=bool(c.DATASET.UDP), input_size=list(c.DATASET.INPUT_SIZE),
        reflect_roi=bool(c.DATASET.ROI.REFLECT_KEYPOINTS))


def make_targets(hm_gen, keypoints, device):
    """keypoints: [B,11,2] normalized numpy/tensor -> G [B,11,112,112], p."""
    pts = np.asarray(keypoints, dtype=np.float32)
    hms = [hm_gen(pts[b]).astype(np.float32) for b in range(pts.shape[0])]
    g = torch.from_numpy(np.stack(hms, axis=0)).to(device)
    p = torch.from_numpy(pts).to(device)
    return g, p


def random_logits(B, K=4, device='cpu', seed=0):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return torch.randn(B, K, MIDPOINT_GRID, MIDPOINT_GRID,
                       device=device, generator=gen)


class Checker:
    def __init__(self):
        self.results = {}
        self.ok = True

    def record(self, name, passed, detail=None):
        passed = bool(passed)
        self.ok = self.ok and passed
        self.results[name] = {'pass': passed, 'detail': detail}
        print(('[PASS] ' if passed else '[FAIL] ') + name
              + (f'  {detail}' if detail is not None else ''))
        return passed


def _delta_target(q, sigma=1.0, grid=MIDPOINT_GRID):
    q_t = torch.tensor(q, dtype=torch.float32).view(1, 1, 2)
    return build_midpoint_probability_target(
        q_t, torch.ones(1, 1, dtype=torch.bool), sigma=sigma,
        grid_size=grid)


def _direct_transport_at(c, s0, points):
    """M[b,k,x] = sum_y C(x+y)*relu(S0)(y) at selected (row, col) points."""
    e = F.relu(s0.float())
    out = torch.zeros_like(c[..., :112, :112])
    for ry, rx in points:
        out[..., ry, rx] = (
            c[..., ry:ry + 112, rx:rx + 112] * e).sum(dim=(-2, -1))
    return out, e


def dark_drift_check():
    """Artificial double Gaussian + repository DARK drift comparison."""
    H = W = 112
    sigma_h = 2.0
    ys, xs = np.mgrid[0:H, 0:W]
    pi = np.array([44.3, 55.2], dtype=np.float64)
    pj = np.array([76.4, 63.1], dtype=np.float64)
    gi = np.exp(-((xs - pi[0]) ** 2 + (ys - pi[1]) ** 2) / (2 * sigma_h ** 2))
    gj = np.exp(-((xs - pj[0]) ** 2 + (ys - pj[1]) ** 2) / (2 * sigma_h ** 2))
    s0 = gi + gj
    p_assign = np.where(s0 > 1e-12, gi / np.maximum(s0, 1e-12), 0.5)
    kernel = _dark_kernel_size(sigma_h)

    def decode(S):
        hi = S * p_assign
        hj = S * (1.0 - p_assign)
        hm = np.stack([hi, hj], axis=0).astype(np.float64)
        flat = hm.reshape(2, -1).argmax(-1)
        coords = np.stack([flat % W, flat // W], axis=1).astype(np.float64)
        refined = _refine_dark_udp(coords, hm, kernel)
        err = np.linalg.norm(refined - np.stack([pi, pj], axis=0), axis=1)
        return refined, err

    rows = []
    dir_y, dir_x = 0.6, 1.0
    norm = math.hypot(dir_y, dir_x)
    dir_y, dir_x = dir_y / norm, dir_x / norm
    m_true = (pi + pj) / 2.0
    q_true = pi + pj
    for err_px in (0.0, 0.5, 1.0, 1.5, 2.0):
        m_pred = m_true + err_px * np.array([dir_x, dir_y])
        q_pred = 2.0 * m_pred
        c_gt = _delta_target(q_pred.tolist(), sigma=1.0)[0, 0]
        c4 = c_gt.view(1, 1, MIDPOINT_GRID, MIDPOINT_GRID).expand(
            1, 4, MIDPOINT_GRID, MIDPOINT_GRID).contiguous()
        s0_t = torch.from_numpy(s0.astype(np.float32)).view(
            1, 1, H, W).expand(1, 4, H, W).contiguous()
        m_field = evidence_transport(c4, s0_t)[0, 0].numpy()
        s_early = 0.75 * s0 + 0.25 * m_field
        delta = np.maximum(0.25 * m_field - np.maximum(s0, 0.0), 0.0)
        s_new = s0 + delta
        _, err_s0 = decode(s0)
        _, err_early = decode(s_early)
        _, err_new = decode(s_new)
        rows.append({
            'midpoint_error_px': float(err_px),
            'q_shift_grid_px': float(2.0 * err_px),
            's0_mean_err_px': float(err_s0.mean()),
            's0_max_err_px': float(err_s0.max()),
            'early_linear_mean_err_px': float(err_early.mean()),
            'early_linear_max_err_px': float(err_early.max()),
            'weak_supplement_mean_err_px': float(err_new.mean()),
            'weak_supplement_max_err_px': float(err_new.max()),
            'transport_M_max': float(m_field.max()),
            'weak_supplement_delta_max': float(delta.max()),
        })
    finite = all(all(isinstance(v, (int, float)) and math.isfinite(v)
                     for v in row.values()) for row in rows)
    baseline_small = all(row['s0_max_err_px'] < 1e-2 for row in rows)
    early_drift = max(row['early_linear_max_err_px'] for row in rows)
    new_drift = max(row['weak_supplement_max_err_px'] for row in rows)
    per_err_new_le_early = all(
        row['weak_supplement_max_err_px'] <= row['early_linear_max_err_px']
        for row in rows)
    ok = finite and baseline_small and early_drift > 0.05 \
        and new_drift < early_drift and per_err_new_le_early
    return {
        'sigma_heatmap': sigma_h,
        'sigma_q': 1.0,
        'endpoint_i_xy': pi.tolist(),
        'endpoint_j_xy': pj.tolist(),
        'note': ('midpoint error is m=(p_i+p_j)/2 shift in original heatmap '
                 'pixels; q=2m shift is twice that in the 223 grid; '
                 'engineering check only, not real-domain evidence'),
        'rows': rows,
        'pass': bool(ok),
    }


def build_checks(device):
    chk = Checker()
    c_transport = load_cfg(EXP_CFG)
    c_r = load_cfg(R_CFG)
    hm_gen = make_hm_gen(c_transport)

    # ------------------------------------------------------------------
    # 1. Config loading and Pair-R recipe inheritance
    # ------------------------------------------------------------------
    diff = {}
    fr, ft = flatten_cfg(c_r), flatten_cfg(c_transport)
    for key in sorted(set(fr) | set(ft)):
        if fr.get(key, '<missing>') != ft.get(key, '<missing>'):
            diff[key] = {'parent': fr.get(key), 'new': ft.get(key)}
    allowed_diff = {
        'EXP_NAME', 'MODEL.HEAD.R_TRANSPORT_ENABLE',
        'MODEL.HEAD.R_TRANSPORT_WEIGHT', 'MODEL.HEAD.R_MIDPOINT_WEIGHT',
        'MODEL.HEAD.R_MIDPOINT_SIGMA',
    }
    recipe_ok = (
        c_transport.MODE == 'research'
        and c_transport.SEED == 2025
        and c_transport.EXP_NAME == EXP_NAME
        and c_transport.AUTO_RESUME is False
        and c_transport.MODEL.HEAD.R_ENABLE is True
        and c_transport.MODEL.HEAD.R_TRANSPORT_ENABLE is True
        and float(c_transport.MODEL.HEAD.R_TRANSPORT_WEIGHT) == 0.25
        and float(c_transport.MODEL.HEAD.R_MIDPOINT_WEIGHT) == 0.10
        and float(c_transport.MODEL.HEAD.R_MIDPOINT_SIGMA) == 1.0
        and c_transport.MODEL.HEAD.HEATMAP_LOSS == 'mse'
        and c_transport.MODEL.HEAD.R_DYNAMIC_POSITION is False
        and c_transport.MODEL.HEAD.R_WITH_MIDGEOM_H is False
        and c_transport.MODEL.HEAD.R_DIRECTION_ENABLE is False
        and str(c_transport.MODEL.HEAD.PAIR_VARIANT) == 'none'
        and c_transport.MODEL.HEAD.NAMES == ['heatmap']
        and c_transport.MODEL.HEAD.LOSS_HEADS == ['heatmap']
        and c_transport.MODEL.HEAD.LOSS_FACTORS == [1.0]
        and c_transport.MODEL.HEAD.LOSS_NUMS == [1]
        and c_transport.MODEL.HEAD.HEATMAP_FUSE == 'none'
        and c_transport.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT == 1.0
        and c_transport.MODEL.NECK.NAME == 'none'
        and c_transport.DATASET.INPUT_SIZE == [448, 448]
        and c_transport.DATASET.OUTPUT_SIZE == [4]
        and c_transport.DATASET.NUM_KEYPOINTS == 11
        and c_transport.DATASET.UDP is True
        and c_transport.DATASET.ROI.VAL_K == 1.2
        and c_transport.DATASET.ROI.BOX_SOURCE == 'keypoints'
        and c_transport.DATASET.ROI.REFLECT_KEYPOINTS is False
        and c_transport.TRAIN.END_EPOCH == 30
        and c_transport.TRAIN.IMAGES_PER_GPU == 32
        and c_transport.TRAIN.OPTIMIZER == 'AdamW'
        and c_transport.TRAIN.SCHEDULER == 'cosine'
        and c_transport.TRAIN.WARMUP_EPOCHS == 1
        and c_transport.TRAIN.AMP_DTYPE == 'bf16'
        and c_transport.TRAIN.CLIP_GRAD_NORM == 1.0
        and c_transport.TRAIN.TRAIN_CSV == 'synthetic/labels/train.csv'
        and c_transport.TRAIN.VAL_CSV == 'synthetic/labels/validation.csv'
        and c_transport.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP is True
        and c_transport.AUGMENT.DEEPAUGMENT.SHIFT_ONLY is False
        and c_transport.LOCAL_EXPOSURE.ENABLE is True
        and c_transport.LOCAL_EXPOSURE.REGION == 'surface'
        and float(c_transport.LOCAL_EXPOSURE.PROB) == 0.3
        and c_transport.MIDDLE_SUPERVISION.ENABLE is False
        and c_transport.CONSISTENCY.ENABLE is False
        and c_transport.DISTILL.ENABLE is False
        and c_transport.TEST.HEAD == ['heatmap']
        and c_transport.TEST.POSE_PROTOCOL == 'spnv3'
        and c_transport.TEST.PNP_RANSAC is False
        and c_transport.TEST.PROBE_ENABLE is False
        and c_transport.TEST.ENSEMBLE_MODELS == []
        and not c_transport.MODEL.PRETRAIN_FILE
        and c_transport.MODEL.HEAD.R_PAIR_WEIGHT == 0.10
        and c_transport.MODEL.HEAD.R_ASSIGN_WEIGHT == 0.25
        and int(c_transport.MODEL.HEAD.R_CONTEXT_DIM) == 32
    )
    unexpected = {k: v for k, v in diff.items() if k not in allowed_diff}
    # The three transport hyperparameters equal the shipped defaults, so the
    # only effective config differences from Pair-R are EXP_NAME and the new
    # enable switch; all YAML values are still asserted above.
    expected_diff = {'EXP_NAME', 'MODEL.HEAD.R_TRANSPORT_ENABLE'}
    chk.record(
        '1_config_loads_and_exact_parent_diff',
        recipe_ok and not unexpected and set(diff) == expected_diff,
        {'diff_keys': sorted(diff), 'unexpected': unexpected})

    # ------------------------------------------------------------------
    # 2. Invalid / stacked combinations rejected
    # ------------------------------------------------------------------
    reject_cases = {
        'transport_without_R': ['MODEL.HEAD.R_ENABLE', 'False'],
        'stack_S': ['MODEL.HEAD.R_DYNAMIC_POSITION', 'True'],
        'stack_T': ['MODEL.HEAD.R_WITH_MIDGEOM_H', 'True'],
        'stack_direction': ['MODEL.HEAD.R_DIRECTION_ENABLE', 'True'],
        'stack_split': ['MODEL.HEAD.PAIR_VARIANT', 'split'],
        'stack_affine': ['MODEL.HEAD.PAIR_VARIANT', 'affine'],
        'stack_pair_residual': ['MODEL.HEAD.PAIR_RESIDUAL', 'True'],
        'stack_joint_q': ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q'],
        'stack_fuse': ['MODEL.HEAD.HEATMAP_FUSE', 'mdfuse'],
        'bad_attachment': ['MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT', '2.0'],
        'negative_transport_weight': ['MODEL.HEAD.R_TRANSPORT_WEIGHT', '-0.1'],
        'nan_transport_weight': ['MODEL.HEAD.R_TRANSPORT_WEIGHT', 'nan'],
        'negative_midpoint_weight': ['MODEL.HEAD.R_MIDPOINT_WEIGHT', '-1.0'],
        'zero_midpoint_sigma': ['MODEL.HEAD.R_MIDPOINT_SIGMA', '0.0'],
        'inf_midpoint_sigma': ['MODEL.HEAD.R_MIDPOINT_SIGMA', 'inf'],
        'baseline_mode': ['MODE', 'baseline'],
        'stack_middle': ['MIDDLE_SUPERVISION.ENABLE', 'True'],
        'stack_consistency': ['CONSISTENCY.ENABLE', 'True'],
        'stack_distill': ['DISTILL.ENABLE', 'True'],
        'probe_on': ['TEST.PROBE_ENABLE', 'True'],
        'ransac_on': ['TEST.PNP_RANSAC', 'True'],
        'non_spnv3': ['TEST.POSE_PROTOCOL', 'spnv2'],
        'pretrain_file': ['MODEL.PRETRAIN_FILE', 'checkpoints/x.pth.tar'],
        'freeze_backbone': ['TRAIN.FREEZE_BACKBONE', 'True'],
        'roi_reflect': ['DATASET.ROI.REFLECT_KEYPOINTS', 'True'],
    }
    rejected = {}
    for label, opts in reject_cases.items():
        try:
            load_cfg(EXP_CFG, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    try:
        load_cfg(EXP_CFG, ['MODEL.HEAD.R_TRANSPORT_ENABLE', '1'])
        rejected['non_bool_transport'] = False
    except Exception:
        rejected['non_bool_transport'] = True
    try:
        load_cfg(EXP_CFG, ['MODEL.HEAD.R_MIDPOINT_SIGMA', '-1'])
        rejected['negative_sigma'] = False
    except Exception:
        rejected['negative_sigma'] = True
    chk.record('2_invalid_and_stacked_combinations_rejected',
               all(rejected.values()), rejected)

    # Historical configs still validate.
    hist_ok = {}
    for path, name in ((R_CFG, 'Pair-R'), (S_CFG, 'Pair-S'), (T_CFG, 'Pair-T'),
                       (DIR_CFG, 'Pair-Direction'), (SPLIT_CFG, 'Pair-Split'),
                       (AFFINE_CFG, 'Pair-Affine'), (BASE_CFG, 'baseline'),
                       (D2B_CFG, 'D2-B')):
        try:
            load_cfg(path)
            hist_ok[name] = True
        except Exception as exc:  # noqa: BLE001
            hist_ok[name] = str(exc)
    chk.record('2b_historical_configs_still_load',
               all(v is True for v in hist_ok.values()), hist_ok)

    # ------------------------------------------------------------------
    # 3/4. Pair-R init/output unchanged; common parts identical
    # ------------------------------------------------------------------
    model_r, _ = build_model(c_r, seed=2025)
    rng_r = torch.random.get_rng_state().clone()
    model_t, cfg_t = build_model(c_transport, seed=2025)
    rng_t = torch.random.get_rng_state().clone()

    sd_r = model_r.state_dict()
    sd_t = model_t.state_dict()
    extra_keys = sorted(set(sd_t) - set(sd_r))
    missing_keys = sorted(set(sd_r) - set(sd_t))
    common_equal = all(torch.equal(sd_r[k], sd_t[k]) for k in sd_r)
    head_t = model_t.heads[0]
    head_r = model_r.heads[0]
    init_ok = (
        isinstance(head_t, ViTPosePairRHead)
        and isinstance(head_r, ViTPosePairRHead)
        and head_r.midpoint_branch is None
        and head_t.midpoint_branch is not None
        and isinstance(head_t.midpoint_branch, PairMidpointBranch)
        and not missing_keys
        and extra_keys == ['heads.0.midpoint_branch.conv.bias',
                           'heads.0.midpoint_branch.conv.weight']
        and common_equal
        and torch.equal(rng_r, rng_t)
        and int(sum(p.numel() for p in head_t.midpoint_branch.parameters()))
        == MIDPOINT_EXTRA
        and torch.allclose(
            head_t.midpoint_branch.conv.weight.detach(),
            torch.zeros_like(head_t.midpoint_branch.conv.weight)) is False
        and float(head_t.midpoint_branch.conv.weight.detach().std()) > 0
        and torch.equal(head_t.midpoint_branch.conv.bias,
                        torch.zeros_like(head_t.midpoint_branch.conv.bias))
    )
    # pair-r output formula unchanged with transport off.
    torch.manual_seed(33)
    feats_off = torch.randn(2, 384, 28, 28)
    with torch.no_grad():
        parts_off = head_r._forward_parts([feats_off])
    off_ok = (
        torch.equal(parts_off['S'], parts_off['S0'])
        and torch.equal(parts_off['P'], torch.sigmoid(parts_off['D']))
        and torch.equal(
            parts_off['H'],
            reconstruct_heatmaps(parts_off['S'], parts_off['P'], parts_off['A']))
        and 'mid_logits' not in parts_off
    )
    chk.record('3_pair_r_init_rng_and_output_behavior_preserved',
               init_ok and off_ok,
               {'extra_keys': extra_keys, 'rpgs_equal': bool(torch.equal(rng_r, rng_t)),
                'midpoint_params': int(sum(
                    p.numel() for p in head_t.midpoint_branch.parameters())),
                'pair_r_formula_ok': off_ok})

    model_r.to(device).eval()
    model_t.to(device).eval()
    torch.manual_seed(41)
    x_eval = torch.randn(2, 3, 448, 448, device=device)
    with torch.no_grad():
        parts_r = head_r._forward_parts(model_r.neck(model_r.backbone(x_eval)))
        parts_t = head_t._forward_parts(model_t.neck(model_t.backbone(x_eval)))
    common_keys = ('V', 'F', 'S0', 'D0', 'A', 'Z', 'pooled', 'nonempty',
                   'U', 'D', 'P', 'c')
    common_max_diff = max(
        float((parts_r[k].float() - parts_t[k].float()).abs().max())
        for k in common_keys)
    shapes_ok = (
        tuple(parts_t['S0'].shape) == (2, 4, 112, 112)
        and tuple(parts_t['D0'].shape) == (2, 4, 112, 112)
        and tuple(parts_t['A'].shape) == (2, 3, 112, 112)
        and tuple(parts_t['U'].shape) == (2, 4, 32)
        and tuple(parts_t['P'].shape) == (2, 4, 112, 112)
    )
    sem_ok = (
        torch.equal(parts_t['S0'], parts_r['S0'])
        and torch.equal(parts_t['D0'], parts_r['D0'])
        and torch.equal(parts_t['A'], parts_r['A'])
        and torch.equal(parts_t['U'], parts_r['U'])
        and torch.allclose(parts_t['P'], torch.sigmoid(parts_t['D']), atol=1e-7)
        and torch.equal(parts_t['S'],
                        parts_t['S0'] + parts_t['transport_delta'])
        and torch.equal(parts_t['H'],
                        reconstruct_heatmaps(parts_t['S'], parts_t['P'],
                                             parts_t['A']))
    )
    chk.record('4_S0_D0_A_U_P_shapes_semantics_match_pair_r',
               common_max_diff < 1e-5 and shapes_ok and sem_ok,
               {'common_max_diff': common_max_diff,
                'shapes': {k: list(parts_t[k].shape) for k in
                           ('S0', 'D0', 'A', 'U', 'P', 'S', 'H')}})

    # ------------------------------------------------------------------
    # 5/6. Midpoint logits shape and independent spatial normalization
    # ------------------------------------------------------------------
    mid_shape_ok = (
        tuple(parts_t['mid_logits'].shape) == (2, 4, 223, 223)
        and tuple(parts_t['logC'].shape) == (2, 4, 223, 223)
        and tuple(parts_t['C'].shape) == (2, 4, 223, 223)
        and parts_t['mid_logits'].dtype == torch.float32
    )
    with torch.no_grad():
        parts1 = head_t._forward_parts(
            model_t.neck(model_t.backbone(
                torch.randn(1, 3, 448, 448, device=device))))
    mid_shape_ok = mid_shape_ok and tuple(parts1['mid_logits'].shape) == (
        1, 4, 223, 223)
    chk.record('5_midpoint_logits_shape_B1_B2', mid_shape_ok,
               {'B2': list(parts_t['mid_logits'].shape),
                'B1': list(parts1['mid_logits'].shape)})

    sums = parts_t['C'].flatten(2).sum(dim=-1)
    max_sum_err = float((sums - 1.0).abs().max())
    # Pair independence: perturb only pair 1 logits.
    torch.manual_seed(55)
    raw_logits = random_logits(2, 4, device=device, seed=55)
    raw_logits2 = raw_logits.clone()
    raw_logits2[:, 1] += torch.randn_like(raw_logits2[:, 1]) * 3.0
    logc1 = F.log_softmax(raw_logits.flatten(2), dim=-1).reshape_as(raw_logits)
    logc2 = F.log_softmax(raw_logits2.flatten(2), dim=-1).reshape_as(raw_logits2)
    c1, c2 = torch.exp(logc1), torch.exp(logc2)
    pair_indep = all(
        torch.equal(c1[:, k], c2[:, k]) for k in (0, 2, 3)) \
        and float((c1[:, 1] - c2[:, 1]).abs().max()) > 1e-4
    norm_ok = (
        max_sum_err < 1e-5
        and float(c1.flatten(2).sum(-1).sub(1).abs().max()) < 1e-5
        and torch.all(c1 > 0)
        and pair_indep
    )
    chk.record('6_each_pair_C_independently_normalized',
               norm_ok, {'max_sum_err': max_sum_err,
                         'pair_independent': pair_indep})

    # ------------------------------------------------------------------
    # 7. Continuous UDP coordinate mapping and q = p_i + p_j
    # ------------------------------------------------------------------
    pts_norm = np.array([[0.213, 0.487], [0.753, 0.211],
                         [0.301, 0.772], [0.640, 0.333]], dtype=np.float64)
    p_norm = torch.tensor(pts_norm, dtype=torch.float64).view(1, 4, 2)
    q_torch, hm_torch = pair_midpoint_coordinates(
        p_norm, (0, 2), (1, 3), input_size=(448.0, 448.0),
        heatmap_size=(112.0, 112.0), udp=True, reflect=False)
    hm_np = normalized_to_heatmap(
        pts_norm, [448.0, 448.0], [112.0, 112.0], udp=True, reflect=False)
    q_expected = np.stack([
        hm_np[0] + hm_np[1],
        hm_np[2] + hm_np[3],
    ], axis=0)  # pair 0=(0,1) and pair 1=(2,3) for this artificial order
    # Pair layout for pair_midpoint_coordinates((0,2),(1,3)) is (0,1),(2,3).
    mapping_err = float(np.max(np.abs(q_torch.numpy()[0] - q_expected)))
    cont_ok = (
        mapping_err < 1e-6
        and torch.allclose(hm_torch, torch.tensor(hm_np, dtype=torch.float64),
                           atol=1e-6)
        and abs(float(q_torch[0, 0, 0]) - (0.213 + 0.753) * 112.0) > 0.05
        and float(q_torch[0, 0, 0]) != round(float(q_torch[0, 0, 0]))
    )
    p_bound = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    q_b, hm_b = pair_midpoint_coordinates(
        torch.tensor(p_bound, dtype=torch.float64).view(1, 2, 2),
        (0,), (1,), udp=True, reflect=False)
    p_oob = np.array([[1.05, -0.05], [0.5, 0.5]], dtype=np.float64)
    q_oob, hm_oob = pair_midpoint_coordinates(
        torch.tensor(p_oob, dtype=torch.float64).view(1, 2, 2),
        (0,), (1,), udp=True, reflect=False)
    boundary_ok = (
        float(hm_b[0, 0, 0]) == 0.0 and float(hm_b[0, 0, 1]) == 0.0
        and abs(float(hm_b[0, 1, 0]) - 111.0) < 1e-9
        and abs(float(hm_b[0, 1, 1]) - 111.0) < 1e-9
        and abs(float(q_b[0, 0, 0]) - 111.0) < 1e-9
        and float(hm_oob[0, 0, 0]) > 111.0
        and float(hm_oob[0, 0, 1]) < 0.0
        and abs(float(q_oob[0, 0, 0]) - (float(hm_oob[0, 0, 0])
                                         + float(hm_oob[0, 1, 0]))) < 1e-9
    )
    chk.record('7_continuous_udp_mapping_and_q_sum',
               cont_ok and boundary_ok,
               {'mapping_err': mapping_err,
                'q0_xy': q_torch.numpy()[0, 0].tolist(),
                'expected_xy': q_expected[0].tolist(),
                'boundary_h': hm_b.numpy()[0].tolist(),
                'oob_h': hm_oob.numpy()[0].tolist()})

    # ------------------------------------------------------------------
    # 8. Integer / half-pixel / boundary midpoint targets
    # ------------------------------------------------------------------
    q_int = _delta_target([50.0, 60.0], sigma=1.0)  # [x=50, y=60]
    flat = q_int[0, 0].flatten().argmax().item()
    int_idx = (flat // MIDPOINT_GRID, flat % MIDPOINT_GRID)
    ratio = float(q_int[0, 0, 60, 51] / q_int[0, 0, 60, 50])
    q_half = _delta_target([50.5, 60.25], sigma=1.0)
    half_peak = float(q_half[0, 0, 60, 50])
    half_equal = (
        abs(float(q_half[0, 0, 60, 50]) - float(q_half[0, 0, 60, 51])) < 1e-8
        and abs(float(q_half[0, 0, 60, 50]) - float(q_half[0, 0, 61, 50])) > 1e-3
    )
    q_b0 = _delta_target([0.0, 0.0], sigma=1.0)
    q_b1 = _delta_target([222.0, 222.0], sigma=1.0)
    boundary_bad = (
        abs(float(q_b0[0, 0].flatten().argmax()) - 0.0) > 0
        or abs(float(q_b1[0, 0].flatten().argmax()) - (222 * 223 + 222)) > 0
    )
    target_ok = (
        int_idx == (60, 50)
        and abs(ratio - math.exp(-0.5)) < 1e-5
        and abs(float(q_int.sum()) - 1.0) < 1e-6
        and half_equal
        and abs(float(q_half.sum()) - 1.0) < 1e-6
        and not boundary_bad
        and abs(float(q_b0.sum()) - 1.0) < 1e-6
        and abs(float(q_b1.sum()) - 1.0) < 1e-6
        and float(q_b0[0, 0, 0, 0]) > float(q_b0[0, 0, 0, 222]) * 1e6
    )
    chk.record('8_integer_half_pixel_boundary_targets',
               target_ok,
               {'integer_argmax': int_idx, 'neighbor_ratio': ratio,
                'exp_minus_half': math.exp(-0.5),
                'half_peak': half_peak,
                'sum_int': float(q_int.sum()), 'sum_half': float(q_half.sum()),
                'sum_b0': float(q_b0.sum()), 'sum_b1': float(q_b1.sum())})

    # ------------------------------------------------------------------
    # 9. FFT transport matches direct cross-correlation at sampled points
    # ------------------------------------------------------------------
    torch.manual_seed(66)
    c_test = torch.rand(2, 4, 223, 223, device=device)
    c_test = c_test / c_test.flatten(2).sum(-1).view(2, 4, 1, 1)
    s0_test = torch.randn(2, 4, 112, 112, device=device) * 0.7
    m_fft = evidence_transport(c_test, s0_test)
    points = [(0, 0), (0, 111), (111, 0), (111, 111), (17, 83),
              (55, 3), (99, 64), (23, 108)]
    m_direct, e_direct = _direct_transport_at(c_test, s0_test, points)
    sample_err = max(
        float((m_fft[..., ry, rx] - m_direct[..., ry, rx]).abs().max())
        for ry, rx in points)
    scale = max(float(m_direct.abs().max()), 1.0)
    fft_ok = (
        sample_err / scale < 1e-4
        and float(m_fft.min()) >= 0.0
        and e_direct.shape == s0_test.shape
        and torch.equal(e_direct, torch.relu(s0_test))
    )
    chk.record('9_fft_matches_direct_correlation_sampled_points',
               fft_ok,
               {'max_abs_err': sample_err, 'scale': scale,
                'points_checked': len(points)})

    # ------------------------------------------------------------------
    # 10. Artificial delta midpoint maps other endpoint (both directions)
    # ------------------------------------------------------------------
    pi = (20, 30)       # (x, y)
    pj = (70, 80)
    q_xy = (pi[0] + pj[0], pi[1] + pj[1])
    c_delta = torch.zeros(1, 1, 223, 223, device=device)
    c_delta[0, 0, q_xy[1], q_xy[0]] = 1.0
    s0_one = torch.zeros(1, 1, 112, 112, device=device)
    s0_one[0, 0, pj[1], pj[0]] = 5.0       # evidence at j -> should map to i
    m_j_to_i = evidence_transport(c_delta, s0_one)
    s0_two = torch.zeros(1, 1, 112, 112, device=device)
    s0_two[0, 0, pi[1], pi[0]] = 7.0       # evidence at i -> should map to j
    m_i_to_j = evidence_transport(c_delta, s0_two)
    delta_map_ok = (
        abs(float(m_j_to_i[0, 0, pi[1], pi[0]]) - 5.0) < 1e-5
        and abs(float(m_i_to_j[0, 0, pj[1], pj[0]]) - 7.0) < 1e-5
        and float(m_j_to_i[0, 0, pj[1], pj[0]]) < 1e-5
        and float(m_i_to_j[0, 0, pi[1], pi[0]]) < 1e-5
    )
    chk.record('10_delta_midpoint_maps_other_endpoint_bidirectionally',
               delta_map_ok,
               {'j_to_i_peak': float(m_j_to_i[0, 0, pi[1], pi[0]]),
                'i_to_j_peak': float(m_i_to_j[0, 0, pj[1], pj[0]])})

    # ------------------------------------------------------------------
    # 11. Coincident endpoints: q = 2p and self-transfer at p
    # ------------------------------------------------------------------
    p_same = (45.0, 60.0)
    q_same = (90.0, 120.0)
    p_same_t = torch.tensor([[p_same[0] / 448.0, p_same[1] / 448.0]],
                            dtype=torch.float64).view(1, 1, 2)
    # Use a raw normalized value whose UDP heatmap coordinate is exact enough
    # to test q=2p directly; check the identity on the heatmap grid too.
    hm_same = torch.tensor([[p_same[0], p_same[1]]],
                           dtype=torch.float32).view(1, 1, 2)
    q_same_t = hm_same + hm_same
    c_same = torch.zeros(1, 1, 223, 223, device=device)
    c_same[0, 0, int(q_same[1]), int(q_same[0])] = 1.0
    s0_same = torch.zeros(1, 1, 112, 112, device=device)
    s0_same[0, 0, int(p_same[1]), int(p_same[0])] = 3.0
    m_same = evidence_transport(c_same, s0_same)
    pnorm_same = torch.full((1, 11, 2), 0.3, dtype=torch.float32)
    q_pc, hm_pc = pair_midpoint_coordinates(
        pnorm_same, (0,), (0,), udp=True, reflect=False)
    coincident_ok = (
        torch.allclose(q_same_t[0, 0],
                       torch.tensor(q_same, dtype=torch.float32))
        and abs(float(m_same[0, 0, int(p_same[1]), int(p_same[0])]) - 3.0)
        < 1e-5
        and torch.allclose(q_pc[0, 0], 2.0 * hm_pc[0, 0], atol=1e-6)
        and float(q_pc[0, 0, 0]) == 2.0 * float(hm_pc[0, 0, 0])
    )
    chk.record('11_coincident_endpoints_self_transfer_and_q_2p',
               coincident_ok,
               {'q_same': q_same_t[0, 0].tolist(),
                'm_at_p': float(m_same[0, 0, int(p_same[1]), int(p_same[0])]),
                'q_from_mapping': q_pc[0, 0].tolist()})

    # ------------------------------------------------------------------
    # 12. No boundary circular wrap-around
    # ------------------------------------------------------------------
    c_high = torch.zeros(1, 1, 223, 223, device=device)
    c_high[0, 0, 222, 222] = 1.0
    s0_high = torch.zeros(1, 1, 112, 112, device=device)
    s0_high[0, 0, 111, 111] = 2.0
    m_high = evidence_transport(c_high, s0_high)
    s0_low = torch.zeros(1, 1, 112, 112, device=device)
    s0_low[0, 0, 0, 0] = 3.0
    m_low = evidence_transport(c_high, s0_low)
    wrap_ok = (
        abs(float(m_high[0, 0, 111, 111]) - 2.0) < 1e-5
        and float(m_high[0, 0, 0, 0]) < 1e-5
        and float(m_high[0, 0, 0, 111]) < 1e-5
        and float(m_high[0, 0, 111, 0]) < 1e-5
        and float(m_low.max()) < 1e-5
    )
    # Also compare a dense field at boundary points with direct formula.
    dense_fft = evidence_transport(c_test, s0_test)
    dense_direct, _ = _direct_transport_at(
        c_test, s0_test, [(0, 111), (111, 0), (111, 111)])
    wrap_ok = wrap_ok and all(
        float((dense_fft[..., ry, rx] - dense_direct[..., ry, rx]).abs().max())
        < 1e-4 * scale for ry, rx in ((0, 111), (111, 0), (111, 111)))
    chk.record('12_no_boundary_circular_wrap',
               wrap_ok,
               {'high_peak': float(m_high[0, 0, 111, 111]),
                'high_low_corner': float(m_high[0, 0, 0, 0]),
                'outside_crop_max': float(m_low.max())})

    # ------------------------------------------------------------------
    # 13/14. M=0 restores S0 exactly; strong peaks are not lowered
    # ------------------------------------------------------------------
    torch.manual_seed(77)
    s0_f = torch.randn(2, 4, 112, 112, device=device)
    m_zero = torch.zeros_like(s0_f)
    s_zero, d_zero = fuse_evidence_transport(s0_f, m_zero, 0.25)
    exact_zero_ok = (
        torch.equal(s_zero, s0_f)
        and torch.equal(d_zero, torch.zeros_like(s0_f))
    )
    # Head level with transport_weight=0 also restores S0 exactly.
    head_zero = copy.deepcopy(head_t)
    head_zero.transport_weight = 0.0
    with torch.no_grad():
        parts_zero = head_zero._forward_parts(
            model_t.neck(model_t.backbone(x_eval)))
    exact_zero_ok = exact_zero_ok and torch.equal(
        parts_zero['S'], parts_zero['S0']) and torch.equal(
            parts_zero['transport_delta'],
            torch.zeros_like(parts_zero['transport_delta']))
    chk.record('13_M_zero_restores_S0_exactly', exact_zero_ok,
               {'exact': bool(torch.equal(s_zero, s0_f))})

    s0_peak = torch.full((1, 1, 4, 4), 2.0, device=device)
    m_peak = torch.full((1, 1, 4, 4), 2.0, device=device)  # alpha*M = 0.5
    s_peak, d_peak = fuse_evidence_transport(s0_peak, m_peak, 0.25)
    strong_unchanged = torch.equal(s_peak, s0_peak) and torch.equal(
        d_peak, torch.zeros_like(d_peak))
    s0_mix = torch.tensor([[[[-2.0, 0.05, 1.0, 4.0]]]], device=device)
    m_mix = torch.tensor([[[[0.4, 2.0, 0.1, 0.2]]]], device=device)
    s_mix, d_mix = fuse_evidence_transport(s0_mix, m_mix, 0.25)
    no_decrease = bool((s_mix >= s0_mix).all())
    comp_ok = (
        strong_unchanged and no_decrease
        and float(d_mix[0, 0, 0, 1]) > 0.0
        and abs(float(s_mix[0, 0, 0, 1])
                - float(0.05 + (0.25 * 2.0 - 0.05))) < 1e-6
        and float(d_mix[0, 0, 0, 2]) == 0.0
    )
    chk.record('14_strong_peak_above_alphaM_not_lowered',
               comp_ok,
               {'strong_equal': strong_unchanged, 'no_decrease': no_decrease,
                'small_response_before': 0.05,
                'small_response_after': float(s_mix[0, 0, 0, 1]),
                'delta_small': float(d_mix[0, 0, 0, 1])})

    # ------------------------------------------------------------------
    # 15. Single-end missing endpoint gets compensation at correct position
    # ------------------------------------------------------------------
    c_15 = torch.zeros(1, 1, 223, 223, device=device)
    c_15[0, 0, q_xy[1], q_xy[0]] = 1.0
    s0_15 = torch.zeros(1, 1, 112, 112, device=device)
    s0_15[0, 0, pj[1], pj[0]] = 1.0       # only endpoint j present
    m_15 = evidence_transport(c_15, s0_15)
    s_15, d_15 = fuse_evidence_transport(s0_15, m_15, 0.25)
    d_flat = d_15.flatten(1).argmax(1).item()
    d_idx = (d_flat // 112, d_flat % 112)
    compensate_ok = (
        d_idx == (pi[1], pi[0])
        and abs(float(s_15[0, 0, pi[1], pi[0]]) - 0.25) < 1e-5
        and abs(float(s_15[0, 0, pj[1], pj[0]]) - 1.0) < 1e-5
        and abs(float(d_15[0, 0, pj[1], pj[0]])) < 1e-5
    )
    chk.record('15_missing_endpoint_compensated_at_other_endpoint',
               compensate_ok,
               {'delta_peak_row_col': d_idx,
                's_at_missing_endpoint': float(s_15[0, 0, pi[1], pi[0]]),
                's_at_source': float(s_15[0, 0, pj[1], pj[0]])})

    # ------------------------------------------------------------------
    # 16. Negative S0 values: finite numeric and gradient, no global ReLU
    # ------------------------------------------------------------------
    s0_neg = torch.tensor(
        [[[[-2.0, -0.5, 0.2, 1.0]]]], device=device, requires_grad=True)
    m_pos = torch.tensor(
        [[[[0.4, 0.4, 0.4, 0.4]]]], device=device, requires_grad=True)
    s_neg, d_neg = fuse_evidence_transport(s0_neg, m_pos, 0.25)
    loss_neg = s_neg.square().sum()
    loss_neg.backward()
    s_neg_det = s_neg.detach()
    neg_ok = (
        bool(torch.isfinite(s_neg).all())
        and abs(float(s_neg_det[0, 0, 0, 0]) - (-2.0 + 0.1)) < 1e-6
        and float(s_neg_det[0, 0, 0, 0]) < 0.0
        and bool(torch.isfinite(s0_neg.grad).all())
        and bool(torch.isfinite(m_pos.grad).all())
        and float(s0_neg.grad.abs().sum()) > 0
        and float(m_pos.grad.abs().sum()) > 0
    )
    # Also through the transport function with negative S0 (E = relu(S0)).
    s0_ng = torch.zeros(1, 1, 112, 112, device=device, requires_grad=True)
    with torch.no_grad():
        s0_ng[0, 0, 30, 20] = -0.5
        s0_ng[0, 0, 30, 25] = 0.4
    m_ng = evidence_transport(c_15, s0_ng)
    m_ng.sum().backward()
    neg_ok = neg_ok and bool(torch.isfinite(m_ng).all()) \
        and bool(torch.isfinite(s0_ng.grad).all())
    chk.record('16_negative_S0_finite_values_and_gradients_no_global_relu',
               neg_ok,
               {'s_at_neg2': float(s_neg[0, 0, 0, 0].detach()),
                'grad_S0_sum': float(s0_neg.grad.abs().sum()),
                'grad_M_sum': float(m_pos.grad.abs().sum())})

    # ------------------------------------------------------------------
    # 17. KL at boundary and with no valid pair is finite, graph kept
    # ------------------------------------------------------------------
    logits_b = random_logits(1, 4, device=device, seed=81).requires_grad_(True)
    logc_b = F.log_softmax(logits_b.flatten(2), dim=-1).reshape_as(logits_b)
    q_b = torch.tensor([[[0.0, 0.0], [222.0, 222.0],
                         [111.5, 0.25], [50.0, 60.0]]],
                       dtype=torch.float32, device=device)
    valid_b = torch.ones(1, 4, dtype=torch.bool, device=device)
    cgt_b = build_midpoint_probability_target(q_b, valid_b, sigma=1.0).to(device)
    loss_b, count_b = midpoint_kl_loss(logc_b, cgt_b, valid_b)
    loss_b.backward()
    grad_b = logits_b.grad
    # no valid pair (also extreme invalid q safe placeholder)
    logits_n = random_logits(1, 4, device=device, seed=82).requires_grad_(True)
    logc_n = F.log_softmax(logits_n.flatten(2), dim=-1).reshape_as(logits_n)
    q_nan = torch.tensor([[[1e30, -1e30], [float('nan'), 0.0],
                           [0.0, 0.0], [1.0, 1.0]]],
                         dtype=torch.float32, device=device)
    valid_n = torch.zeros(1, 4, dtype=torch.bool, device=device)
    cgt_n = build_midpoint_probability_target(q_nan, valid_n, sigma=1.0).to(device)
    loss_n, count_n = midpoint_kl_loss(logc_n, cgt_n, valid_n)
    loss_n.backward()
    # Head-level all-invalid pair target path.
    points_invalid = np.full((2, 11, 2), 1.02, dtype=np.float32)
    g_inv, p_inv = make_targets(
        hm_gen, points_invalid, device)
    g_inv.zero_()
    features_inv = model_t.neck(model_t.backbone(
        torch.randn(2, 3, 448, 448, device=device)))
    parts_inv = head_t._forward_parts(features_inv)
    loss_inv, items_inv = head_t._training_loss(parts_inv, g_inv, p_inv)
    kl_ok = (
        bool(torch.isfinite(loss_b.detach()))
        and bool(torch.isfinite(grad_b).all())
        and bool(torch.isfinite(cgt_b).all())
        and float(cgt_b.sum(dim=(-2, -1)).min()) > 1.0 - 1e-5
        and float(count_b.sum()) == 4.0
        and float(loss_n.detach()) == 0.0
        and bool(torch.isfinite(loss_n.detach()))
        and bool(torch.isfinite(logits_n.grad).all())
        and float(logits_n.grad.abs().sum()) == 0.0
        and float(count_n.sum()) == 0.0
        and bool(torch.isfinite(cgt_n).all())
        and float(cgt_n.sum(dim=(-2, -1)).min()) > 1.0 - 1e-5
        and bool(torch.isfinite(loss_inv))
        and float(items_inv['r_midpoint']) == 0.0
        and float(items_inv['r_transport_valid_pairs']) == 0.0
    )
    chk.record('17_KL_boundary_and_no_valid_pair_finite_no_NaN',
               kl_ok,
               {'loss_boundary': float(loss_b.detach()),
                'no_valid_loss': float(loss_n.detach()),
                'no_valid_grad_sum': float(logits_n.grad.abs().sum()),
                'target_sum_min': float(cgt_n.sum(dim=(-2, -1)).min()),
                'head_empty_midpoint': float(items_inv['r_midpoint'])})

    # ------------------------------------------------------------------
    # 18/19. L_pair explicitly on S0; L_main on fused S; full total identity
    # ------------------------------------------------------------------
    pts_valid = np.array([
        [0.20, 0.25], [0.50, 0.50], [0.30, 0.30], [0.503, 0.502],
        [0.70, 0.30], [0.80, 0.75], [0.70, 0.30], [0.65, 0.80],
        [0.15, 0.80], [0.40, 0.15], [0.90, 0.50],
    ], dtype=np.float32)[None]
    g_c, p_c = make_targets(hm_gen, pts_valid, device)
    B_c = g_c.shape[0]
    torch.manual_seed(91)
    s0_c = torch.randn(B_c, 4, 112, 112, device=device) * 0.3
    delta_c = torch.rand(B_c, 4, 112, 112, device=device) * 0.1
    s_c = s0_c + delta_c
    d_c = torch.randn(B_c, 4, 112, 112, device=device) * 0.4
    a_c = torch.randn(B_c, 3, 112, 112, device=device) * 0.3
    h_c = reconstruct_heatmaps(s_c, torch.sigmoid(d_c), a_c)
    logits_c = random_logits(B_c, 4, device=device, seed=92).requires_grad_(True)
    logc_c = F.log_softmax(logits_c.flatten(2), dim=-1).reshape_as(logits_c)
    parts_c = {
        'H': h_c, 'S': s_c, 'S0': s0_c, 'D0': d_c, 'D': d_c, 'A': a_c,
        'P': torch.sigmoid(d_c), 'nonempty': torch.ones(
            B_c, 3, dtype=torch.bool, device=device),
        'logC': logc_c, 'transport_delta': delta_c,
    }
    loss_c, items_c = head_t._training_loss(parts_c, g_c, p_c)
    gi = g_c.index_select(1, torch.tensor(list(PAIR_I), device=device))
    gj = g_c.index_select(1, torch.tensor(list(PAIR_J), device=device))
    T_c = gi + gj
    l_pair_s0 = (s0_c - T_c).square().sum(dim=(2, 3)).mean()
    l_pair_s = (s_c - T_c).square().sum(dim=(2, 3)).mean()
    l_main_fused = LossHeatmapMSE()(h_c, g_c)
    l_main_s0 = LossHeatmapMSE()(
        reconstruct_heatmaps(s0_c, torch.sigmoid(d_c), a_c), g_c)
    pair_ok = (
        abs(float(items_c['r_pair']) - float(l_pair_s0.detach())) < 1e-5
        and abs(float(items_c['r_pair']) - float(l_pair_s.detach())) > 1e-5
        and abs(float(items_c['r_main']) - float(l_main_fused.detach())) < 1e-5
        and abs(float(items_c['r_main']) - float(l_main_s0.detach())) > 1e-5
    )
    chk.record('18_L_pair_supervises_original_S0', pair_ok,
               {'r_pair': float(items_c['r_pair']),
                'ref_S0': float(l_pair_s0.detach()),
                'ref_S_fused': float(l_pair_s.detach())})
    chk.record('19_L_main_uses_fused_S', pair_ok,
               {'r_main': float(items_c['r_main']),
                'ref_fused': float(l_main_fused.detach()),
                'ref_S0': float(l_main_s0.detach())})
    total_ref = (
        float(items_c['r_main']) + 0.10 * float(items_c['r_pair'])
        + 0.25 * float(items_c['r_assign'])
        + 0.10 * float(items_c['r_midpoint']))
    total_ok = (
        abs(float(items_c['hmap']) - total_ref) < 2e-4
        and abs(float(items_c['r_midpoint_weighted'])
                - 0.10 * float(items_c['r_midpoint'])) < 1e-6
        and all(k in items_c for k in TRANSPORT_OPS)
        and all(not torch.is_tensor(v) or not v.requires_grad
                for v in items_c.values())
    )
    chk.record('19b_full_total_identity_and_detached_transport_logs',
               total_ok,
               {'hmap': float(items_c['hmap']),
                'total_ref': total_ref,
                'r_midpoint': float(items_c['r_midpoint']),
                'r_midpoint_weighted': float(items_c['r_midpoint_weighted'])},
               )

    # ------------------------------------------------------------------
    # 20. Full loss backward (head + backbone + midpoint branch)
    # ------------------------------------------------------------------
    model_t.train()
    x20 = torch.randn(2, 3, 448, 448, device=device)
    pts20 = np.random.RandomState(101).uniform(
        0.1, 0.9, size=(2, 11, 2)).astype(np.float32)
    g20, p20 = make_targets(hm_gen, pts20, device)
    model_t.zero_grad(set_to_none=True)
    loss20, items20 = model_t(x20, is_train=True, gpu=device,
                              heatmap=g20, keypoints=p20)
    loss20.backward()
    needed20 = {
        'backbone': next(model_t.backbone.parameters()).grad,
        'head_conv': head_t.head.weight.grad,
        'midpoint_conv': head_t.midpoint_branch.conv.weight.grad,
        'context_fc1': head_t.context_fc1.weight.grad,
        'local_proj': head_t.local_proj.weight.grad,
    }
    grad20_ok = all(
        g is not None and bool(torch.isfinite(g).all())
        and float(g.abs().sum()) > 0 for g in needed20.values())
    total20_ok = (
        abs(float(items20['hmap']) - (
            float(items20['r_main'])
            + 0.10 * float(items20['r_pair'])
            + 0.25 * float(items20['r_assign'])
            + 0.10 * float(items20['r_midpoint']))) < 1e-4
        and all(k in items20 for k in TRANSPORT_OPS)
        and all(not torch.is_tensor(v) or not v.requires_grad
                for v in items20.values())
    )
    chk.record('20_full_loss_backpropagates_all_paths',
               grad20_ok and total20_ok and bool(torch.isfinite(loss20.detach())),
               {'loss': float(loss20.detach()),
                'grads_finite_nonzero': grad20_ok,
                'midpoint_grad_sum': float(
                    head_t.midpoint_branch.conv.weight.grad.abs().sum())})

    # ------------------------------------------------------------------
    # 21. Main heatmap loss alone backpropagates into midpoint branch
    # ------------------------------------------------------------------
    model_t.zero_grad(set_to_none=True)
    features21 = model_t.neck(model_t.backbone(x20[:1]))
    parts21 = head_t._forward_parts(features21)
    delta_active = float(parts21['transport_delta'].detach().abs().max())
    g21 = g20[:1]
    l_main21 = LossHeatmapMSE()(parts21['H'], g21)
    l_main21.backward()
    mid21 = head_t.midpoint_branch.conv.weight.grad
    main_to_mid_ok = (
        delta_active > 0.0
        and mid21 is not None
        and bool(torch.isfinite(mid21).all())
        and float(mid21.abs().sum()) > 0.0
    )
    chk.record('21_main_loss_backpropagates_to_midpoint_branch',
               main_to_mid_ok,
               {'delta_active_max': delta_active,
                'midpoint_grad_sum': None if mid21 is None
                else float(mid21.abs().sum())})

    # ------------------------------------------------------------------
    # 22. Final 11-channel order reconstruction
    # ------------------------------------------------------------------
    with torch.no_grad():
        parts22 = head_t._forward_parts(
            model_t.neck(model_t.backbone(x_eval[:1])))
        H22 = parts22['H']
    order_ok = (
        tuple(H22.shape) == (1, 11, 112, 112)
        and torch.equal(H22[:, list(PAIR_I)],
                        parts22['S'] * parts22['P'])
        and torch.equal(H22[:, list(PAIR_J)],
                        parts22['S'] * (1.0 - parts22['P']))
        and torch.equal(H22[:, list(ATTACHMENT_INDICES)], parts22['A'])
        and torch.equal(H22, reconstruct_heatmaps(
            parts22['S'], parts22['P'], parts22['A']))
        and sorted(GROUPED_ORDER) == list(range(11))
    )
    chk.record('22_final_11_channel_order_correct', order_ok,
               {'shape': list(H22.shape)})

    # ------------------------------------------------------------------
    # 23. B=1 and B=2 forward/backward
    # ------------------------------------------------------------------
    bb_ok = {}
    for B in (1, 2):
        model_t.zero_grad(set_to_none=True)
        xb = torch.randn(B, 3, 448, 448, device=device)
        pts_b = np.random.RandomState(110 + B).uniform(
            0.15, 0.85, size=(B, 11, 2)).astype(np.float32)
        gb, pb = make_targets(hm_gen, pts_b, device)
        lb, ib = model_t(xb, is_train=True, gpu=device,
                         heatmap=gb, keypoints=pb)
        lb.backward()
        finite_grads = all(
            p.grad is not None and bool(torch.isfinite(p.grad).all())
            for p in head_t.midpoint_branch.parameters())
        model_t.eval()
        with torch.no_grad():
            outb = model_t(xb, is_train=False, gpu=device)[0]
        model_t.train()
        bb_ok[B] = (
            bool(torch.isfinite(lb.detach()))
            and finite_grads
            and tuple(outb.shape) == (B, 11, 112, 112)
            and all(k in ib for k in TRANSPORT_OPS)
            and tuple(ib['r_midpoint'].shape) == ())
    chk.record('23_B1_and_B2_forward_backward',
               all(bb_ok.values()),
               {str(k): bool(v) for k, v in bb_ok.items()})

    # ------------------------------------------------------------------
    # 24. CUDA BF16 autocast keeps FFT and new transport math in FP32
    # ------------------------------------------------------------------
    if device.type == 'cuda':
        head_t.zero_grad(set_to_none=True)
        model_t.train()
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            x24 = torch.randn(1, 3, 448, 448, device=device)
            feats24 = model_t.neck(model_t.backbone(x24))
            parts24 = head_t._forward_parts(feats24)
            g24, p24 = make_targets(hm_gen, pts_valid[:1], device)
            loss24, items24 = head_t(
                feats24, heatmap=g24, keypoints=p24)
            loss24.backward()
        dtypes_ok = all(
            parts24[k].dtype == torch.float32
            for k in ('mid_logits', 'logC', 'C', 'M', 'S', 'S0',
                      'transport_delta'))
        # Direct helper under BF16 autocast returns FP32 FFT result.
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            m24 = evidence_transport(
                c_test[:1].to(device=device),
                s0_test[:1].to(device=device))
        bf16_ok = (
            dtypes_ok
            and m24.dtype == torch.float32
            and bool(torch.isfinite(loss24.detach()))
            and bool(torch.isfinite(head_t.midpoint_branch.conv.weight.grad).all())
        )
        chk.record('24_cuda_bf16_fft_and_transport_fp32',
                   bf16_ok,
                   {'dtypes': {k: str(parts24[k].dtype)
                               for k in ('mid_logits', 'logC', 'C', 'M', 'S')},
                    'M_dtype': str(m24.dtype),
                    'loss_finite': bool(torch.isfinite(loss24.detach()))})
    else:
        chk.record('24_cuda_bf16_fft_and_transport_fp32', True,
                   {'skipped': 'no CUDA'})

    # ------------------------------------------------------------------
    # 25. Save, reload, and inference consistency
    # ------------------------------------------------------------------
    model_t.eval()
    with torch.no_grad():
        out_ref25 = model_t(x_eval, is_train=False, gpu=device)[0]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'pair_transport.pth.tar')
        torch.save({'state_dict': model_t.state_dict()}, path)
        loaded = torch.load(path, map_location='cpu')
    model_reload, _ = build_model(c_transport, seed=999)
    load_res = model_reload.load_state_dict(loaded['state_dict'], strict=True)
    model_reload.to(device).eval()
    with torch.no_grad():
        out_rel25 = model_reload(x_eval, is_train=False, gpu=device)[0]
    strict_ok = (
        not load_res.missing_keys and not load_res.unexpected_keys
        and tuple(out_rel25.shape) == (2, 11, 112, 112)
        and float((out_rel25 - out_ref25).abs().max()) == 0.0
        and model_reload.heads[0].midpoint_branch is not None
        and model_reload.training is False
    )
    # Pair-R state dict must not strict-load into transport (extra params).
    pair_extra_rejected = False
    try:
        model_reload.load_state_dict(model_r.state_dict(), strict=True)
    except Exception:
        pair_extra_rejected = True
    chk.record('25_save_reload_and_inference_consistency',
               strict_ok and pair_extra_rejected,
               {'max_diff': float((out_rel25 - out_ref25).abs().max()),
                'strict_reload': strict_ok,
                'pair_r_ckpt_strict_rejected': pair_extra_rejected})

    # ------------------------------------------------------------------
    # 26. Measured parameter increment and FLOPs caveat
    # ------------------------------------------------------------------
    counts_t = parameter_counts(model_t)
    counts_r = parameter_counts(model_r)
    flops_t = count_flops(model_t, cfg_t, device)
    flops_r = count_flops(model_r, c_r, device)
    midpoint_params = int(sum(
        p.numel() for p in head_t.midpoint_branch.parameters()))
    # Verify FlopCounterMode does not count the FFT itself.
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as ctr_fft:
            with torch.no_grad():
                evidence_transport(c_test[:1], s0_test[:1])
        fft_counted = int(ctr_fft.get_total_flops())
    except Exception:
        fft_counted = None
    cost_ok = (
        counts_t['params_inference_total'] == EXP_INFER
        and counts_t['params_total'] == EXP_INFER
        and counts_t['params_training_only'] == 0
        and counts_r['params_inference_total'] == R_INFER
        and counts_t['params_inference_total']
        - counts_r['params_inference_total'] == MIDPOINT_EXTRA
        and midpoint_params == MIDPOINT_EXTRA
        and flops_r == R_FLOPS
        and flops_t is not None
        and flops_t - flops_r == EXPECTED_CONV_FLOPS
    )
    chk.record('26_params_match_theory_and_flops_note',
               cost_ok,
               {'params_inference': counts_t['params_inference_total'],
                'params_pair_r': counts_r['params_inference_total'],
                'params_delta': counts_t['params_inference_total']
                - counts_r['params_inference_total'],
                'midpoint_params': midpoint_params,
                'flops_transport': flops_t,
                'flops_pair_r': flops_r,
                'flops_delta': None if flops_t is None else flops_t - flops_r,
                'expected_conv_2mac': EXPECTED_CONV_FLOPS,
                'fft_flops_counted_by_tool': fft_counted,
                'unaccounted_ops': [
                    'PixelShuffle', 'spatial LogSoftmax/exp',
                    'two 224x224 rfft2 + one irfft2', 'clamp/relu fusion',
                    'L_mid KL -> midpoint branch supervision']})

    # ------------------------------------------------------------------
    # Extra: logging tags / export parser / eval diagnostics preserved
    # ------------------------------------------------------------------
    from train import TB_KEY_TAGS
    from tools.export_tensorboard import KEY_TAGS, parse_log
    tags_ok = (
        TB_KEY_TAGS == KEY_TAGS
        and all(f'train/{k}' in TB_KEY_TAGS and f'train/{k}' in KEY_TAGS
                for k in TRANSPORT_OPS)
        and all(f'train/{k}' in TB_KEY_TAGS for k in
                ('r_main', 'r_pair', 'r_assign', 'r_valid_pairs'))
    )
    with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False) as f:
        f.write('Epoch    1/30 train summary | batches 1499 | 350.0 ms/batch | '
                'hmap 1.23e+00 | ' + ' | '.join(
                    f'{k} 1.0e+00' for k in (
                        'r_main', 'r_pair', 'r_assign', 'r_valid_pairs')
                    + TRANSPORT_OPS) + '\n')
        f.write('Validation    1/30 summary | heat_eR 2.50e+00 deg | '
                'final_pose 6.00e-02\n')
        logname = f.name
    rows = parse_log(logname)
    os.unlink(logname)
    parse_ok = (
        len(rows) == 1
        and all(f'train_{k}' in rows[0]
                for k in ('r_main', 'r_pair', 'r_assign') + TRANSPORT_OPS)
    )
    chk.record('27_tb_tags_exporter_include_transport_scalars',
               tags_ok and parse_ok,
               {'tags_equal': TB_KEY_TAGS == KEY_TAGS,
                'parsed': sorted(rows[0]) if rows else []})

    # DARK artificial double-Gaussian engineering check.
    dark = dark_drift_check()
    chk.record('28_dark_double_gaussian_drift_engineering_check',
               dark['pass'],
               {'rows': dark['rows'],
                'note': dark['note']})

    summary = {
        'all_passed': bool(chk.ok),
        'n_checks': len(chk.results),
        'passed': sum(1 for r in chk.results.values() if r['pass']),
        'device': str(device),
        'exp_name': EXP_NAME,
        'params_training_total': counts_t['params_training_total'],
        'params_inference_total': counts_t['params_inference_total'],
        'params_training_only': counts_t['params_training_only'],
        'params_midpoint_branch': midpoint_params,
        'flops': flops_t,
        'flops_pair_r': flops_r,
        'flops_delta': None if flops_t is None else flops_t - flops_r,
        'fft_flops_counted_by_tool': fft_counted,
        'dark_validation': dark,
        'checks': chk.results,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', default=None)
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable')
    if args.device == 'auto':
        device = torch.device('cuda:0') if torch.cuda.is_available() \
            else torch.device('cpu')
    else:
        device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
    summary = build_checks(device)
    text = json.dumps(summary, indent=2)
    print(text)
    if args.json:
        path = _abs(args.json)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as handle:
            handle.write(text + '\n')
    if not summary['all_passed']:
        sys.exit(1)


if __name__ == '__main__':
    main()
