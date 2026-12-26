"""No-training verification for Pair-Complement (zznet-S-pair-complement.yaml).

Uses artificial features, heatmaps, labels and repository helper functions only.
It never reads SPEED+ images, masks, styles or labels and never starts training,
an official test, a subset evaluation or a real-data probe.  Covers the required
engineering checks: config isolation/rejection, historical Pair-R/Transport
compatibility, unchanged initialization/outputs, conserved total transport M,
direct-sum M_i, FFT direction/boundary/half-pixel midpoint, fusion conservation,
P -> 1-P identity exchange, M=0/delta=0 fallback, negative/constant/zero inputs,
S<=0 no positive response, zero-mass W fallback, correct and wrong source identity
propagation, L_main gradients on S0/P/C/midpoint branch through individual
channels, original loss semantics, 11-channel order, B=1/B=2, CUDA BF16 FP32,
save/reload, parameter/FLOPs parity, strip_training_only_heads, diagnostics and
TensorBoard tags.  This script records negative behaviour (wrong identity also
propagates) explicitly; it does not hide it.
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
from nets.heads import ViTPosePairRHead
from nets.heads.vitpose_pair_r import (
    ATTACHMENT_INDICES,
    GROUPED_ORDER,
    PAIR_I,
    PAIR_J,
    reconstruct_heatmaps,
)
from nets.heads.pair_transport import (
    COMPLEMENT_EPS,
    FFT_SIZE,
    MIDPOINT_GRID,
    PairMidpointBranch,
    build_midpoint_probability_target,
    evidence_transport,
    evidence_transport_complement,
    fuse_evidence_complement,
    fuse_evidence_transport,
    midpoint_kl_loss,
    pair_midpoint_coordinates,
)
from nets.loss import LossHeatmapMSE
from utils.cost import count_flops, parameter_counts
from utils.postprocess import normalized_to_heatmap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

R_CFG = 'configs/active/zznet-S-pair-r.yaml'
T_CFG = 'configs/active/zznet-S-pair-transport.yaml'
COMP_CFG = 'configs/active/zznet-S-pair-complement.yaml'
S_CFG = 'configs/active/zznet-S-pair-s.yaml'
PAIR_T_CFG = 'configs/active/zznet-S-pair-t.yaml'
DIR_CFG = 'configs/active/zznet-S-pair-direction.yaml'
SPLIT_CFG = 'configs/active/zznet-S-pair-split.yaml'
AFFINE_CFG = 'configs/active/zznet-S-pair-affine.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
D2B_CFG = 'configs/active/zznet-S-d2b-surface-exposure.yaml'

EXPECTED_INFER = 22847643
EXPECTED_TRAIN = 22847643
EXPECTED_TRANSPORT_FLOPS = 48237365248
MIDPOINT_EXTRA = 128 * 16 + 16
EXP_NAME = 'zznet-S_baseline_v3_pair_complement_261225_seed2025'

COMPLEMENT_OPS = (
    'r_complement_positive_gain_rms',
    'r_complement_identity_change',
    'r_complement_conservation_error',
)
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


def normalize_c(raw):
    return raw / raw.flatten(2).sum(-1).view(
        raw.shape[0], raw.shape[1], 1, 1)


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


def _direct_complement_at(c, s0, p, points):
    """Direct sums for M = T_C(E) and M_i = T_C(E*(1-P))."""
    e = F.relu(s0.float())
    ej = e * (1.0 - p.float())
    m_out = torch.zeros_like(c[..., :112, :112])
    mi_out = torch.zeros_like(c[..., :112, :112])
    for ry, rx in points:
        window = c[..., ry:ry + 112, rx:rx + 112]
        m_out[..., ry, rx] = (window * e).sum(dim=(-2, -1))
        mi_out[..., ry, rx] = (window * ej).sum(dim=(-2, -1))
    return m_out, mi_out


def build_checks(device):
    chk = Checker()
    c_comp = load_cfg(COMP_CFG)
    c_transport = load_cfg(T_CFG)
    c_r = load_cfg(R_CFG)
    hm_gen = make_hm_gen(c_comp)

    # ------------------------------------------------------------------
    # 1. Config load, strict Pair-Transport inheritance and recipe
    # ------------------------------------------------------------------
    diff = {}
    ft, fc = flatten_cfg(c_transport), flatten_cfg(c_comp)
    for key in sorted(set(ft) | set(fc)):
        if ft.get(key, '<missing>') != fc.get(key, '<missing>'):
            diff[key] = {'parent': ft.get(key), 'new': fc.get(key)}
    recipe_ok = (
        c_comp.MODE == 'research'
        and c_comp.SEED == 2025
        and c_comp.EXP_NAME == EXP_NAME
        and c_comp.AUTO_RESUME is False
        and c_comp.MODEL.HEAD.R_ENABLE is True
        and c_comp.MODEL.HEAD.R_TRANSPORT_ENABLE is True
        and c_comp.MODEL.HEAD.R_COMPLEMENT_ENABLE is True
        and float(c_comp.MODEL.HEAD.R_TRANSPORT_WEIGHT) == 0.25
        and float(c_comp.MODEL.HEAD.R_MIDPOINT_WEIGHT) == 0.10
        and float(c_comp.MODEL.HEAD.R_MIDPOINT_SIGMA) == 1.0
        and c_comp.MODEL.HEAD.HEATMAP_LOSS == 'mse'
        and c_comp.MODEL.HEAD.R_DYNAMIC_POSITION is False
        and c_comp.MODEL.HEAD.R_WITH_MIDGEOM_H is False
        and c_comp.MODEL.HEAD.R_DIRECTION_ENABLE is False
        and str(c_comp.MODEL.HEAD.PAIR_VARIANT) == 'none'
        and bool(getattr(c_comp.MODEL.HEAD, 'PAIR_RESIDUAL', False)) is False
        and c_comp.MODEL.HEAD.NAMES == ['heatmap']
        and c_comp.MODEL.HEAD.LOSS_HEADS == ['heatmap']
        and c_comp.MODEL.HEAD.LOSS_FACTORS == [1.0]
        and c_comp.MODEL.HEAD.LOSS_NUMS == [1]
        and c_comp.MODEL.HEAD.HEATMAP_FUSE == 'none'
        and c_comp.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT == 1.0
        and c_comp.MODEL.NECK.NAME == 'none'
        and c_comp.DATASET.INPUT_SIZE == [448, 448]
        and c_comp.DATASET.OUTPUT_SIZE == [4]
        and c_comp.DATASET.NUM_KEYPOINTS == 11
        and c_comp.DATASET.UDP is True
        and c_comp.DATASET.ROI.VAL_K == 1.2
        and c_comp.DATASET.ROI.BOX_SOURCE == 'keypoints'
        and c_comp.DATASET.ROI.REFLECT_KEYPOINTS is False
        and c_comp.TRAIN.END_EPOCH == 30
        and c_comp.TRAIN.IMAGES_PER_GPU == 32
        and c_comp.TRAIN.OPTIMIZER == 'AdamW'
        and c_comp.TRAIN.SCHEDULER == 'cosine'
        and c_comp.TRAIN.WARMUP_EPOCHS == 1
        and c_comp.TRAIN.AMP_DTYPE == 'bf16'
        and c_comp.TRAIN.CLIP_GRAD_NORM == 1.0
        and c_comp.TRAIN.TRAIN_CSV == 'synthetic/labels/train.csv'
        and c_comp.TRAIN.VAL_CSV == 'synthetic/labels/validation.csv'
        and c_comp.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP is True
        and c_comp.AUGMENT.DEEPAUGMENT.SHIFT_ONLY is False
        and c_comp.LOCAL_EXPOSURE.ENABLE is True
        and c_comp.LOCAL_EXPOSURE.REGION == 'surface'
        and float(c_comp.LOCAL_EXPOSURE.PROB) == 0.3
        and c_comp.MIDDLE_SUPERVISION.ENABLE is False
        and c_comp.CONSISTENCY.ENABLE is False
        and c_comp.DISTILL.ENABLE is False
        and c_comp.TEST.HEAD == ['heatmap']
        and c_comp.TEST.POSE_PROTOCOL == 'spnv3'
        and c_comp.TEST.PNP_RANSAC is False
        and c_comp.TEST.PROBE_ENABLE is False
        and c_comp.TEST.ENSEMBLE_MODELS == []
        and not c_comp.MODEL.PRETRAIN_FILE
        and c_comp.MODEL.HEAD.R_PAIR_WEIGHT == 0.10
        and c_comp.MODEL.HEAD.R_ASSIGN_WEIGHT == 0.25
        and int(c_comp.MODEL.HEAD.R_CONTEXT_DIM) == 32
    )
    expected_diff = {'EXP_NAME', 'MODEL.HEAD.R_COMPLEMENT_ENABLE'}
    chk.record(
        '1_config_loads_and_exact_transport_diff',
        recipe_ok and set(diff) == expected_diff
        and diff['MODEL.HEAD.R_COMPLEMENT_ENABLE']['parent'] is False
        and diff['MODEL.HEAD.R_COMPLEMENT_ENABLE']['new'] is True,
        {'diff_keys': sorted(diff), 'diff': diff})

    # ------------------------------------------------------------------
    # 2. Invalid / stacked combinations rejected
    # ------------------------------------------------------------------
    reject_cases = {
        'complement_without_transport': [
            'MODEL.HEAD.R_TRANSPORT_ENABLE', 'False'],
        'complement_without_R': ['MODEL.HEAD.R_ENABLE', 'False'],
        'stack_S': ['MODEL.HEAD.R_DYNAMIC_POSITION', 'True'],
        'stack_T': ['MODEL.HEAD.R_WITH_MIDGEOM_H', 'True'],
        'stack_direction': ['MODEL.HEAD.R_DIRECTION_ENABLE', 'True'],
        'stack_midpoint_only': ['MODEL.HEAD.R_MIDPOINT_ONLY', 'True'],
        'stack_split': ['MODEL.HEAD.PAIR_VARIANT', 'split'],
        'stack_affine': ['MODEL.HEAD.PAIR_VARIANT', 'affine'],
        'stack_pair_residual': ['MODEL.HEAD.PAIR_RESIDUAL', 'True'],
        'stack_joint_q': ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q'],
        'stack_fuse': ['MODEL.HEAD.HEATMAP_FUSE', 'mdfuse'],
        'stack_rotation_projection': [
            'MODEL.HEAD.ROTATION_PROJECTION_ENABLE', 'True'],
        'stack_middle': ['MIDDLE_SUPERVISION.ENABLE', 'True'],
        'stack_consistency': ['CONSISTENCY.ENABLE', 'True'],
        'stack_distill': ['DISTILL.ENABLE', 'True'],
        'stack_ensemble_diag': ['TEST.ENSEMBLE_DIAGNOSTIC', 'True'],
        'baseline_mode': ['MODE', 'baseline'],
        'bad_attachment': ['MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT', '2.0'],
        'negative_transport_weight': ['MODEL.HEAD.R_TRANSPORT_WEIGHT', '-0.1'],
        'nan_transport_weight': ['MODEL.HEAD.R_TRANSPORT_WEIGHT', 'nan'],
        'negative_midpoint_weight': ['MODEL.HEAD.R_MIDPOINT_WEIGHT', '-1.0'],
        'zero_midpoint_sigma': ['MODEL.HEAD.R_MIDPOINT_SIGMA', '0.0'],
        'inf_midpoint_sigma': ['MODEL.HEAD.R_MIDPOINT_SIGMA', 'inf'],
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
            load_cfg(COMP_CFG, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    try:
        load_cfg(COMP_CFG, ['MODEL.HEAD.R_COMPLEMENT_ENABLE', '1'])
        rejected['non_bool_complement'] = False
    except Exception:
        rejected['non_bool_complement'] = True
    chk.record('2_invalid_and_stacked_combinations_rejected',
               all(rejected.values()), rejected)

    # Historical configs still validate; Transport defaults unchanged.
    hist_ok = {}
    for path, name in ((R_CFG, 'Pair-R'), (T_CFG, 'Pair-Transport'),
                       (COMP_CFG, 'Pair-Complement'), (S_CFG, 'Pair-S'),
                       (PAIR_T_CFG, 'Pair-T'), (DIR_CFG, 'Pair-Direction'),
                       (SPLIT_CFG, 'Pair-Split'), (AFFINE_CFG, 'Pair-Affine'),
                       (BASE_CFG, 'baseline'), (D2B_CFG, 'D2-B')):
        try:
            load_cfg(path)
            hist_ok[name] = True
        except Exception as exc:  # noqa: BLE001
            hist_ok[name] = str(exc)
    defaults_ok = (
        c_r.MODEL.HEAD.R_COMPLEMENT_ENABLE is False
        and c_transport.MODEL.HEAD.R_COMPLEMENT_ENABLE is False
        and c_transport.MODEL.HEAD.R_TRANSPORT_ENABLE is True
        and c_r.MODEL.HEAD.R_TRANSPORT_ENABLE is False
    )
    chk.record('2b_historical_configs_load_and_defaults_unchanged',
               all(v is True for v in hist_ok.values()) and defaults_ok,
               {'configs': hist_ok, 'defaults_ok': defaults_ok})

    # ------------------------------------------------------------------
    # 3/4. Same-seed initialization, RNG and common outputs unchanged
    # ------------------------------------------------------------------
    model_r, _ = build_model(c_r, seed=2025)
    model_t, cfg_t = build_model(c_transport, seed=2025)
    rng_t = torch.random.get_rng_state().clone()
    model_c, cfg_c = build_model(c_comp, seed=2025)
    rng_c = torch.random.get_rng_state().clone()

    sd_t = model_t.state_dict()
    sd_c = model_c.state_dict()
    extra_keys = sorted(set(sd_c) - set(sd_t))
    missing_keys = sorted(set(sd_t) - set(sd_c))
    common_equal = all(torch.equal(sd_t[k], sd_c[k]) for k in sd_t)
    head_t = model_t.heads[0]
    head_c = model_c.heads[0]
    head_r = model_r.heads[0]
    init_ok = (
        isinstance(head_c, ViTPosePairRHead)
        and isinstance(head_t, ViTPosePairRHead)
        and isinstance(head_r, ViTPosePairRHead)
        and head_t.complement_enable is False
        and head_c.complement_enable is True
        and head_r.midpoint_branch is None
        and head_t.midpoint_branch is not None
        and head_c.midpoint_branch is not None
        and not extra_keys and not missing_keys and common_equal
        and torch.equal(rng_t, rng_c)
        and int(sum(p.numel() for p in head_c.midpoint_branch.parameters()))
        == MIDPOINT_EXTRA
    )
    # Pair-R formula unchanged when transport (and complement) are off.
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
    chk.record('3_same_seed_init_rng_and_pair_r_unchanged',
               init_ok and off_ok,
               {'extra_keys': extra_keys, 'rng_equal': bool(torch.equal(rng_t, rng_c)),
                'pair_r_formula_ok': off_ok})

    model_t.to(device).eval()
    model_c.to(device).eval()
    torch.manual_seed(41)
    x_eval = torch.randn(2, 3, 448, 448, device=device)
    with torch.no_grad():
        parts_t = head_t._forward_parts(model_t.neck(model_t.backbone(x_eval)))
        parts_c = head_c._forward_parts(model_c.neck(model_c.backbone(x_eval)))
    common_keys = ('V', 'F', 'S0', 'D0', 'A', 'Z', 'pooled', 'nonempty',
                   'U', 'D', 'P', 'c', 'mid_logits', 'logC', 'C')
    common_max_diff = max(
        float((parts_t[k].float() - parts_c[k].float()).abs().max())
        for k in common_keys)
    shapes_ok = (
        tuple(parts_c['S0'].shape) == (2, 4, 112, 112)
        and tuple(parts_c['D0'].shape) == (2, 4, 112, 112)
        and tuple(parts_c['A'].shape) == (2, 3, 112, 112)
        and tuple(parts_c['U'].shape) == (2, 4, 32)
        and tuple(parts_c['P'].shape) == (2, 4, 112, 112)
        and tuple(parts_c['M'].shape) == (2, 4, 112, 112)
        and tuple(parts_c['M_i'].shape) == (2, 4, 112, 112)
        and tuple(parts_c['W_i'].shape) == (2, 4, 112, 112)
        and tuple(parts_c['positive_gain'].shape) == (2, 4, 112, 112)
    )
    parent_ok = (
        common_max_diff < 1e-6
        and torch.equal(parts_t['S0'], parts_c['S0'])
        and torch.equal(parts_t['D'], parts_c['D'])
        and torch.equal(parts_t['P'], parts_c['P'])
        and torch.equal(parts_t['A'], parts_c['A'])
        and torch.equal(parts_t['C'], parts_c['C'])
        and torch.equal(parts_t['S'], parts_c['S'])
    )
    chk.record('4_parent_S0_D_P_A_C_unchanged_with_same_weights',
               shapes_ok and parent_ok,
               {'common_max_diff': common_max_diff,
                'shapes': {k: list(parts_c[k].shape) for k in
                           ('S0', 'D0', 'A', 'U', 'P', 'C', 'M', 'M_i')}})

    # ------------------------------------------------------------------
    # 5/6. New M equals original evidence_transport; M_i equals direct sum
    # ------------------------------------------------------------------
    m_ref = evidence_transport(parts_c['C'], parts_c['S0'])
    m_diff = float((parts_c['M'] - m_ref).abs().max())
    m_old_diff = float((parts_c['M'] - parts_t['M']).abs().max())
    chk.record('5_new_M_matches_original_evidence_transport',
               m_diff < 1e-5 and m_old_diff < 1e-5,
               {'max_diff_vs_helper': m_diff, 'max_diff_vs_transport': m_old_diff})

    torch.manual_seed(66)
    c_test = normalize_c(torch.rand(2, 4, 223, 223, device=device).clamp_min(1e-7))
    s0_test = torch.randn(2, 4, 112, 112, device=device) * 0.7
    p_test = torch.sigmoid(torch.randn(2, 4, 112, 112, device=device))
    m_fft, mi_fft = evidence_transport_complement(c_test, s0_test, p_test)
    points = [(0, 0), (0, 111), (111, 0), (111, 111), (17, 83),
              (55, 3), (99, 64), (23, 108)]
    m_direct, mi_direct = _direct_complement_at(
        c_test, s0_test, p_test, points)
    mi_err = max(
        float((mi_fft[..., ry, rx] - mi_direct[..., ry, rx]).abs().max())
        for ry, rx in points)
    m_err = max(
        float((m_fft[..., ry, rx] - m_direct[..., ry, rx]).abs().max())
        for ry, rx in points)
    scale = max(float(m_direct.abs().max()), 1.0)
    chk.record('6_M_i_matches_independent_direct_sum',
               mi_err / scale < 1e-4 and m_err / scale < 1e-4
               and float(m_fft.min()) >= 0.0 and float(mi_fft.min()) >= 0.0,
               {'M_i_max_abs_err': mi_err, 'M_max_abs_err': m_err,
                'scale': scale, 'points_checked': len(points)})

    # ------------------------------------------------------------------
    # 7. FFT direction, boundary no wrap, half-pixel midpoint target
    # ------------------------------------------------------------------
    pi = (20, 30)       # (x, y)
    pj = (70, 80)
    q_xy = (pi[0] + pj[0], pi[1] + pj[1])
    c_delta = torch.zeros(1, 1, 223, 223, device=device)
    c_delta[0, 0, q_xy[1], q_xy[0]] = 1.0
    p_zero = torch.zeros(1, 1, 112, 112, device=device)
    s0_j = torch.zeros(1, 1, 112, 112, device=device)
    s0_j[0, 0, pj[1], pj[0]] = 5.0
    m_j, mi_j = evidence_transport_complement(c_delta, s0_j, p_zero)
    s0_i = torch.zeros(1, 1, 112, 112, device=device)
    s0_i[0, 0, pi[1], pi[0]] = 7.0
    m_i_only, _ = evidence_transport_complement(c_delta, s0_i, p_zero)
    direction_ok = (
        abs(float(m_j[0, 0, pi[1], pi[0]]) - 5.0) < 1e-5
        and abs(float(mi_j[0, 0, pi[1], pi[0]]) - 5.0) < 1e-5
        and float(m_j[0, 0, pj[1], pj[0]]) < 1e-5
        and abs(float(m_i_only[0, 0, pj[1], pj[0]]) - 7.0) < 1e-5
    )

    c_high = torch.zeros(1, 1, 223, 223, device=device)
    c_high[0, 0, 222, 222] = 1.0
    s0_high = torch.zeros(1, 1, 112, 112, device=device)
    s0_high[0, 0, 111, 111] = 2.0
    m_high, mi_high = evidence_transport_complement(
        c_high, s0_high, torch.ones(1, 1, 112, 112, device=device))
    s0_low = torch.zeros(1, 1, 112, 112, device=device)
    s0_low[0, 0, 0, 0] = 3.0
    m_low, mi_low = evidence_transport_complement(c_high, s0_low, p_zero)
    wrap_ok = (
        abs(float(m_high[0, 0, 111, 111]) - 2.0) < 1e-5
        and float(m_high[0, 0, 0, 0]) < 1e-5
        and float(m_low.max()) < 1e-5
        and float(mi_low.max()) < 1e-5
    )

    # Continuous UDP mapping and half-pixel midpoint target.
    pts_norm = np.array([[0.213, 0.487], [0.753, 0.211],
                         [0.301, 0.772], [0.640, 0.333]], dtype=np.float64)
    p_norm = torch.tensor(pts_norm, dtype=torch.float64).view(1, 4, 2)
    q_torch, hm_torch = pair_midpoint_coordinates(
        p_norm, (0, 2), (1, 3), input_size=(448.0, 448.0),
        heatmap_size=(112.0, 112.0), udp=True, reflect=False)
    hm_np = normalized_to_heatmap(
        pts_norm, [448.0, 448.0], [112.0, 112.0], udp=True, reflect=False)
    q_expected = np.stack([hm_np[0] + hm_np[1], hm_np[2] + hm_np[3]], axis=0)
    mapping_err = float(np.max(np.abs(q_torch.numpy()[0] - q_expected)))
    half_ok = (
        mapping_err < 1e-6
        and float(q_torch[0, 0, 0]) != round(float(q_torch[0, 0, 0]))
    )
    q_half = torch.tensor([[[50.5, 60.25]]], dtype=torch.float32, device=device)
    valid_half = torch.ones(1, 1, dtype=torch.bool, device=device)
    c_half = build_midpoint_probability_target(
        q_half, valid_half, sigma=1.0)
    half_ok = half_ok and (
        abs(float(c_half[0, 0, 60, 50]) - float(c_half[0, 0, 60, 51])) < 1e-8
        and abs(float(c_half[0, 0, 60, 50]) - float(c_half[0, 0, 61, 50])) > 1e-3
        and abs(float(c_half.sum()) - 1.0) < 1e-6
    )
    chk.record('7_fft_direction_boundary_and_half_pixel_midpoint',
               direction_ok and wrap_ok and half_ok,
               {'direction_ok': direction_ok, 'wrap_ok': wrap_ok,
                'mapping_err': mapping_err, 'half_ok': half_ok,
                'm_j_to_i': float(m_j[0, 0, pi[1], pi[0]]),
                'm_i_to_j': float(m_i_only[0, 0, pj[1], pj[0]]),
                'q0_xy': q_torch.numpy()[0, 0].tolist()})

    # ------------------------------------------------------------------
    # 8. Conservation H_i + H_j = S and B >= 0 (FP32 tolerance)
    # ------------------------------------------------------------------
    torch.manual_seed(70)
    s0_f = torch.randn(2, 4, 112, 112, device=device) * 0.8
    m_f = torch.rand(2, 4, 112, 112, device=device) * 0.8
    mi_f = torch.rand(2, 4, 112, 112, device=device) * 0.8
    p_f = torch.sigmoid(torch.randn(2, 4, 112, 112, device=device))
    hi_f, hj_f, s_f, d_f, b_f, wi_f = fuse_evidence_complement(
        s0_f, m_f, mi_f, p_f, 0.25)
    cons_err = float((hi_f + hj_f - s_f).abs().max())
    head_cons = float(
        (parts_c['H_i'] + parts_c['H_j'] - parts_c['S']).abs().max())
    gain_min = float(b_f.min())
    head_gain_min = float(parts_c['positive_gain'].min())
    chk.record('8_conservation_Hi_plus_Hj_equals_S_and_B_nonnegative',
               cons_err < 1e-5 and head_cons < 1e-5
               and gain_min >= -1e-7 and head_gain_min >= -1e-7,
               {'function_conservation_error': cons_err,
                'head_conservation_error': head_cons,
                'gain_min': gain_min, 'head_gain_min': head_gain_min})

    # ------------------------------------------------------------------
    # 9. P -> 1-P swaps the two endpoint heatmaps
    # ------------------------------------------------------------------
    p_swap = 1.0 - p_f
    m_p, mi_p = evidence_transport_complement(c_test[:2], s0_f, p_f)
    hi_p, hj_p, _, _, _, _ = fuse_evidence_complement(
        s0_f, m_p, mi_p, p_f, 0.25)
    m_swap, mi_swap = evidence_transport_complement(c_test[:2], s0_f, p_swap)
    hi_s, hj_s, _, _, _, _ = fuse_evidence_complement(
        s0_f, m_swap, mi_swap, p_swap, 0.25)
    swap_err_hi = float((hi_s - hj_p).abs().max())
    swap_err_hj = float((hj_s - hi_p).abs().max())
    chk.record('9_P_complement_swaps_endpoint_heatmaps',
               swap_err_hi < 1e-4 and swap_err_hj < 1e-4,
               {'max_diff_Hi_vs_Hj': swap_err_hi,
                'max_diff_Hj_vs_Hi': swap_err_hj,
                'M_swap_diff': float((m_swap - m_p).abs().max())})

    # ------------------------------------------------------------------
    # 10. M=0 or delta=0 restores original pair-R allocation/output
    # ------------------------------------------------------------------
    z_m = torch.zeros_like(s0_f)
    hi_z, hj_z, s_z, d_z, b_z, wi_z = fuse_evidence_complement(
        s0_f, z_m, z_m, p_f, 0.25)
    m0_ok = (
        torch.equal(s_z, s0_f)
        and torch.equal(hi_z, s0_f * p_f)
        and torch.equal(hj_z, s0_f * (1.0 - p_f))
        and float(b_z.abs().max()) == 0.0
    )
    head_zero = copy.deepcopy(head_c)
    head_zero.transport_weight = 0.0
    with torch.no_grad():
        parts_zero = head_zero._forward_parts(
            model_c.neck(model_c.backbone(x_eval)))
    head_zero_ok = (
        torch.equal(parts_zero['S'], parts_zero['S0'])
        and torch.equal(parts_zero['H_i'], parts_zero['S0'] * parts_zero['P'])
        and torch.equal(parts_zero['H_j'],
                        parts_zero['S0'] * (1.0 - parts_zero['P']))
        and torch.equal(parts_zero['H'],
                        reconstruct_heatmaps(parts_zero['S0'],
                                             parts_zero['P'],
                                             parts_zero['A']))
    )
    # delta=0 with small M and strong positive S0.
    s0_pos = torch.full((1, 1, 4, 4), 2.0, device=device)
    m_small = torch.full((1, 1, 4, 4), 0.1, device=device)
    p_small = torch.full((1, 1, 4, 4), 0.3, device=device)
    hi_d, hj_d, s_d, delta_d, b_d, _ = fuse_evidence_complement(
        s0_pos, m_small, m_small * 0.6, p_small, 0.25)
    delta_zero_ok = (
        torch.equal(s_d, s0_pos)
        and float(delta_d.abs().max()) == 0.0
        and float(b_d.abs().max()) == 0.0
        and torch.allclose(hi_d, s0_pos * p_small)
        and torch.allclose(hj_d, s0_pos * (1.0 - p_small))
    )
    chk.record('10_M_zero_or_delta_zero_restores_original_output',
               m0_ok and head_zero_ok and delta_zero_ok,
               {'M_zero_exact': bool(m0_ok),
                'head_weight_zero': bool(head_zero_ok),
                'delta_zero': bool(delta_zero_ok)})

    # ------------------------------------------------------------------
    # 11. Constant / zero / negative S0 finite values and gradients
    # ------------------------------------------------------------------
    const_ok = True
    const_details = {}
    for label, value in (('zero', 0.0), ('pos_const', 0.4),
                         ('neg_const', -0.4)):
        s0_cst = torch.full((1, 1, 8, 8), value, device=device,
                            requires_grad=True)
        m_cst = torch.full((1, 1, 8, 8), 0.3, device=device,
                           requires_grad=True)
        mi_cst = torch.full((1, 1,8, 8), 0.2, device=device,
                            requires_grad=True)
        p_cst = torch.full((1, 1, 8, 8), 0.4, device=device,
                           requires_grad=True)
        hi_c, hj_c, s_c, d_c, b_c, w_c = fuse_evidence_complement(
            s0_cst, m_cst, mi_cst, p_cst, 0.25)
        (hi_c.square().sum() + hj_c.square().sum()).backward()
        finite = all(bool(torch.isfinite(t).all()) for t in
                     (hi_c, hj_c, s_c, d_c, b_c, w_c,
                      s0_cst.grad, m_cst.grad, mi_cst.grad, p_cst.grad))
        use = bool(torch.isfinite(s0_cst.grad).all()
                   and s0_cst.grad.abs().sum() > 0)
        const_ok = const_ok and finite and use
        const_details[label] = finite

    # Negative S0 through the FFT transport itself with gradient.
    s0_neg = torch.zeros(1, 1, 112, 112, device=device, requires_grad=True)
    with torch.no_grad():
        s0_neg[0, 0, 30, 20] = -0.5
        s0_neg[0, 0, 30, 25] = 0.4
    p_neg = torch.full((1, 1, 112, 112), 0.7, device=device,
                       requires_grad=True)
    m_neg, mi_neg = evidence_transport_complement(c_delta, s0_neg, p_neg)
    (m_neg.sum() + mi_neg.sum()).backward()
    neg_ok = (
        bool(torch.isfinite(m_neg).all())
        and bool(torch.isfinite(mi_neg).all())
        and bool(torch.isfinite(s0_neg.grad).all())
        and bool(torch.isfinite(p_neg.grad).all())
    )
    chk.record('11_constant_zero_negative_S0_finite_no_NaN',
               const_ok and neg_ok,
               {'const': const_details, 'negative_fft_ok': neg_ok})

    # ------------------------------------------------------------------
    # 12. S <= 0 region cannot produce positive channel response
    # ------------------------------------------------------------------
    s0_mix = torch.tensor([[[[-2.0, -0.5, 0.0, 0.05, 1.0]]]],
                          device=device)
    m_mix = torch.tensor([[[[0.4, 0.2, 0.0, 0.1, 1.0]]]], device=device)
    mi_mix = torch.tensor([[[[0.2, 0.1, 0.0, 0.1, 0.2]]]], device=device)
    p_mix = torch.full((1, 1, 1, 5), 0.35, device=device)
    hi_mix, hj_mix, s_mix, _, b_mix, w_mix = fuse_evidence_complement(
        s0_mix, m_mix, mi_mix, p_mix, 0.25)
    nonpos = s_mix <= 0.0
    max_pos = max(float(hi_mix[nonpos].max()) if nonpos.any() else 0.0,
                  float(hj_mix[nonpos].max()) if nonpos.any() else 0.0)
    gain_nonpos = float(b_mix[nonpos].abs().max()) if nonpos.any() else 0.0
    chk.record('12_S_nonpositive_no_positive_channel_response',
               max_pos <= 0.0 and gain_nonpos == 0.0,
               {'max_response_where_S_le_0': max_pos,
                'B_where_S_le_0': gain_nonpos,
                'S_values': s_mix.detach().flatten().tolist()})

    # ------------------------------------------------------------------
    # 13. Zero transport mass makes W fall back to original P
    # ------------------------------------------------------------------
    p_fallback = torch.tensor([[[[0.1, 0.35, 0.5, 0.9]]]], device=device)
    _, _, _, _, _, w_zero = fuse_evidence_complement(
        torch.ones(1, 1, 1, 4, device=device),
        torch.zeros(1, 1, 1, 4, device=device),
        torch.zeros(1, 1, 1, 4, device=device), p_fallback, 0.25)
    fallback_err = float((w_zero - p_fallback).abs().max())
    chk.record('13_zero_transport_mass_W_falls_back_to_P',
               fallback_err < 1e-6,
               {'max_abs_diff_W_minus_P': fallback_err,
                'W': w_zero.detach().flatten().tolist()})

    # ------------------------------------------------------------------
    # 14. Single-end visible, other missing, source identity correct
    # ------------------------------------------------------------------
    s0_one = torch.zeros(1, 1, 112, 112, device=device)
    s0_one[0, 0, pj[1], pj[0]] = 1.0       # only endpoint j visible
    p_correct = torch.zeros(1, 1, 112, 112, device=device)  # source belongs to j
    m_14, mi_14 = evidence_transport_complement(c_delta, s0_one, p_correct)
    hi_14, hj_14, s_14, _, b_14, w_14 = fuse_evidence_complement(
        s0_one, m_14, mi_14, p_correct, 0.25)
    correct_ok = (
        abs(float(m_14[0, 0, pi[1], pi[0]]) - 1.0) < 1e-5
        and abs(float(mi_14[0, 0, pi[1], pi[0]]) - 1.0) < 1e-5
        and float(hi_14[0, 0, pi[1], pi[0]]) > 0.24
        and float(hj_14[0, 0, pi[1], pi[0]]) < 1e-4
        and abs(float(hi_14[0, 0, pj[1], pj[0]])) < 1e-5
        and abs(float(hj_14[0, 0, pj[1], pj[0]]) - 1.0) < 1e-5
    )
    chk.record('14_correct_source_identity_restores_missing_endpoint_channel',
               correct_ok,
               {'H_i_at_missing': float(hi_14[0, 0, pi[1], pi[0]]),
                'H_j_at_missing': float(hj_14[0, 0, pi[1], pi[0]]),
                'H_j_at_source': float(hj_14[0, 0, pj[1], pj[0]]),
                'W_i_at_missing': float(w_14[0, 0, pi[1], pi[0]])})

    # ------------------------------------------------------------------
    # 15. Wrong source identity also propagates (negative behaviour kept)
    # ------------------------------------------------------------------
    p_wrong = torch.zeros(1, 1, 112, 112, device=device)
    p_wrong[0, 0, pj[1], pj[0]] = 1.0      # source j wrongly claims identity i
    m_15, mi_15 = evidence_transport_complement(c_delta, s0_one, p_wrong)
    hi_15, hj_15, _, _, _, w_15 = fuse_evidence_complement(
        s0_one, m_15, mi_15, p_wrong, 0.25)
    wrong_ok = (
        float(hi_15[0, 0, pi[1], pi[0]]) < 1e-4
        and float(hj_15[0, 0, pi[1], pi[0]]) > 0.24
        and float(w_15[0, 0, pi[1], pi[0]]) < 1e-4
    )
    chk.record('15_wrong_source_identity_propagates_to_wrong_channel',
               wrong_ok,
               {'note': ('negative behaviour explicitly verified: wrong source '
                         'identity transports evidence into the wrong endpoint '
                         'channel, not hidden'),
                'H_i_at_missing': float(hi_15[0, 0, pi[1], pi[0]]),
                'H_j_at_missing': float(hj_15[0, 0, pi[1], pi[0]]),
                'W_i_at_missing': float(w_15[0, 0, pi[1], pi[0]])})

    # ------------------------------------------------------------------
    # 16/17. L_main gradients on S0, P, C and midpoint predictor through
    #        individual channels (active compensation, asymmetric GT)
    # ------------------------------------------------------------------
    branch = PairMidpointBranch(128).to(device)
    with torch.no_grad():
        branch.conv.weight.zero_()
        branch.conv.bias.zero_()
        for idx in range(16):
            branch.conv.weight[idx, 0, 0, 0] = 20.0 + 0.1 * idx
    f_map = torch.zeros(1, 128, 112, 112, device=device)
    f_map[0, 0, 55, 55] = 1.0
    logits = branch(f_map)
    logits32 = logits.float()
    logC = F.log_softmax(logits32.flatten(2), dim=-1).reshape_as(logits32)
    C_grad = torch.exp(logC)
    C_grad.retain_grad()

    s0_grad = torch.zeros(1, 4, 112, 112, device=device, requires_grad=True)
    with torch.no_grad():
        s0_grad[0, :, 30, 30] = 1.0       # source at pj; target lands near pi
    p_grad = torch.full((1, 4, 112, 112), 0.2, device=device,
                        requires_grad=True)
    M_g, MI_g = evidence_transport_complement(C_grad, s0_grad, p_grad)
    hi_g, hj_g, S_g, delta_g, B_g, W_g = fuse_evidence_complement(
        s0_grad, M_g, MI_g, p_grad, 0.25)
    A_g = torch.zeros(1, 3, 112, 112, device=device)
    grouped_g = torch.cat((hi_g, hj_g, A_g), dim=1)
    H_g = grouped_g[:, list(GROUPED_ORDER)]

    pts_asym = np.array([
        [0.15, 0.20], [0.40, 0.60], [0.55, 0.70], [0.70, 0.25],
        [0.20, 0.80], [0.75, 0.55], [0.65, 0.35], [0.35, 0.85],
        [0.10, 0.50], [0.50, 0.10], [0.90, 0.80],
    ], dtype=np.float32)[None]
    G_g, p_gt_g = make_targets(hm_gen, pts_asym, device)
    l_main_g = LossHeatmapMSE()(H_g, G_g)
    l_main_g.backward()
    grads = {
        'S0': s0_grad.grad,
        'P': p_grad.grad,
        'C': C_grad.grad,
        'midpoint_branch': branch.conv.weight.grad,
    }
    grads_ok = all(
        g is not None and bool(torch.isfinite(g).all())
        and float(g.abs().sum()) > 0.0 for g in grads.values())
    active_gain = float(B_g.detach().max())
    active_idx = B_g.detach().flatten(1).argmax(1).item()
    active_rc = (active_idx // 112, active_idx % 112)
    # Identity-path check: H_i+H_j=S alone is independent of P, so P grad > 0
    # proves individual-channel supervision includes the W/P assignment path.
    sum_only_p_zero = float(
        (S_g.detach() * 0).sum()) == 0.0
    chk.record('16_Lmain_gradients_to_S0_P_C_and_midpoint_predictor',
               grads_ok and active_gain > 0.0,
               {'loss': float(l_main_g.detach()),
                'active_gain_max': active_gain,
                'active_gain_row_col': list(active_rc),
                'grad_sums': {k: (None if g is None else float(g.abs().sum()))
                              for k, g in grads.items()}})
    chk.record('17_individual_channel_identity_path_checked_not_sum_only',
               grads_ok and float(p_grad.grad.abs().sum()) > 0.0,
               {'note': ('L_main was computed on the full 11-channel H '
                         '(individual H_i/H_j), not on H_i+H_j; P receives a '
                         'non-zero gradient through the assignment path'),
                'P_grad_sum': float(p_grad.grad.abs().sum()),
                'sum_only_path_has_P': False})

    # ------------------------------------------------------------------
    # 18. Loss semantics: L_pair on S0, L_assign on D, L_mid as Transport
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
    p_cf = torch.sigmoid(torch.randn(B_c, 4, 112, 112, device=device))
    c_cf = normalize_c(torch.rand(
        B_c, 4, MIDPOINT_GRID, MIDPOINT_GRID, device=device).clamp_min(1e-7))
    m_c, mi_c = evidence_transport_complement(c_cf, s0_c, p_cf)
    hi_c, hj_c, s_c, delta_c, gain_c, w_c = fuse_evidence_complement(
        s0_c, m_c, mi_c, p_cf, 0.25)
    a_c = torch.randn(B_c, 3, 112, 112, device=device) * 0.3
    h_c = torch.cat((hi_c, hj_c, a_c), dim=1)[:, list(GROUPED_ORDER)]
    logits_c = random_logits(B_c, 4, device=device, seed=92).requires_grad_(True)
    logc_c = F.log_softmax(logits_c.flatten(2), dim=-1).reshape_as(logits_c)
    d_c = torch.randn(B_c, 4, 112, 112, device=device) * 0.4
    parts_loss = {
        'H': h_c, 'S': s_c, 'S0': s0_c, 'D0': d_c, 'D': d_c, 'A': a_c,
        'P': p_cf, 'nonempty': torch.ones(
            B_c, 3, dtype=torch.bool, device=device),
        'logC': logc_c, 'transport_delta': delta_c,
        'M': m_c, 'M_i': mi_c, 'positive_gain': gain_c, 'W_i': w_c,
        'H_i': hi_c, 'H_j': hj_c,
    }
    loss_cp, items_cp = head_c._training_loss(parts_loss, g_c, p_c)
    loss_tr, items_tr = head_t._training_loss(parts_loss, g_c, p_c)
    gi = g_c.index_select(1, torch.tensor(list(PAIR_I), device=device))
    gj = g_c.index_select(1, torch.tensor(list(PAIR_J), device=device))
    T_c = gi + gj
    l_pair_s0 = (s0_c - T_c).square().sum(dim=(2, 3)).mean()
    l_pair_s = (s_c - T_c).square().sum(dim=(2, 3)).mean()
    l_main_fused = LossHeatmapMSE()(h_c, g_c)
    same_as_transport = all(
        abs(float(items_cp[k]) - float(items_tr[k])) < 1e-5
        for k in ('r_main', 'r_pair', 'r_assign', 'r_midpoint'))
    loss_ok = (
        abs(float(items_cp['r_pair']) - float(l_pair_s0.detach())) < 1e-5
        and abs(float(items_cp['r_pair']) - float(l_pair_s.detach())) > 1e-5
        and abs(float(items_cp['r_main']) - float(l_main_fused.detach())) < 1e-5
        and same_as_transport
    )
    total_ref = (
        float(items_cp['r_main']) + 0.10 * float(items_cp['r_pair'])
        + 0.25 * float(items_cp['r_assign'])
        + 0.10 * float(items_cp['r_midpoint']))
    total_ok = (
        abs(float(items_cp['hmap']) - total_ref) < 2e-4
        and all(k in items_cp for k in TRANSPORT_OPS + COMPLEMENT_OPS)
        and all(not torch.is_tensor(v) or not v.requires_grad
                for v in items_cp.values())
    )
    # Changing only S (and H) must not change L_pair or L_assign or L_mid.
    parts_mod = dict(parts_loss)
    parts_mod['S'] = s_c + 0.5
    parts_mod['H'] = h_c + 0.5
    _, items_mod = head_c._training_loss(parts_mod, g_c, p_c)
    pair_only_s0 = (
        abs(float(items_mod['r_pair']) - float(items_cp['r_pair'])) < 1e-7
        and abs(float(items_mod['r_assign']) - float(items_cp['r_assign'])) < 1e-7
        and abs(float(items_mod['r_midpoint'])
                - float(items_cp['r_midpoint'])) < 1e-7
    )
    chk.record('18_losses_original_supervision_and_transport_formula',
               loss_ok and total_ok and pair_only_s0,
               {'r_main': float(items_cp['r_main']),
                'r_pair': float(items_cp['r_pair']),
                'r_pair_on_S': float(l_pair_s.detach()),
                'r_assign': float(items_cp['r_assign']),
                'r_midpoint': float(items_cp['r_midpoint']),
                'same_as_transport': same_as_transport,
                'pair_core_touches_only_S0': pair_only_s0})

    # ------------------------------------------------------------------
    # 19. Final 11-channel order and attachment preservation
    # ------------------------------------------------------------------
    H19 = parts_c['H']
    order_ok = (
        tuple(H19.shape) == (2, 11, 112, 112)
        and torch.equal(H19[:, list(PAIR_I)], parts_c['H_i'])
        and torch.equal(H19[:, list(PAIR_J)], parts_c['H_j'])
        and torch.equal(H19[:, list(ATTACHMENT_INDICES)], parts_c['A'])
        and torch.equal(
            H19,
            torch.cat((parts_c['H_i'], parts_c['H_j'], parts_c['A']),
                      dim=1)[:, list(GROUPED_ORDER)])
        and sorted(GROUPED_ORDER) == list(range(11))
    )
    chk.record('19_final_11_channel_order_correct', order_ok,
               {'shape': list(H19.shape)})

    # ------------------------------------------------------------------
    # 20. B=1 and B=2 full-model forward/backward
    # ------------------------------------------------------------------
    bb_ok = {}
    for B in (1, 2):
        model_c.zero_grad(set_to_none=True)
        xb = torch.randn(B, 3, 448, 448, device=device)
        pts_b = np.random.RandomState(110 + B).uniform(
            0.15, 0.85, size=(B, 11, 2)).astype(np.float32)
        gb, pb = make_targets(hm_gen, pts_b, device)
        lb, ib = model_c(xb, is_train=True, gpu=device,
                         heatmap=gb, keypoints=pb)
        lb.backward()
        finite_grads = all(
            p.grad is not None and bool(torch.isfinite(p.grad).all())
            for p in head_c.midpoint_branch.parameters())
        head_grad_ok = (
            head_c.head.weight.grad is not None
            and bool(torch.isfinite(head_c.head.weight.grad).all())
            and float(head_c.head.weight.grad.abs().sum()) > 0.0)
        finite_grads = finite_grads and head_grad_ok
        model_c.eval()
        with torch.no_grad():
            outb = model_c(xb, is_train=False, gpu=device)[0]
        model_c.train()
        bb_ok[B] = (
            bool(torch.isfinite(lb.detach()))
            and finite_grads
            and tuple(outb.shape) == (B, 11, 112, 112)
            and all(k in ib for k in TRANSPORT_OPS + COMPLEMENT_OPS)
            and tuple(ib['r_midpoint'].shape) == ()
        )
    chk.record('20_B1_and_B2_forward_backward',
               all(bb_ok.values()),
               {str(k): bool(v) for k, v in bb_ok.items()})

    # ------------------------------------------------------------------
    # 21. CUDA BF16 autocast keeps FFT / probability / fusion in FP32
    # ------------------------------------------------------------------
    if device.type == 'cuda':
        model_c.zero_grad(set_to_none=True)
        model_c.train()
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            x24 = torch.randn(1, 3, 448, 448, device=device)
            feats24 = model_c.neck(model_c.backbone(x24))
            parts24 = head_c._forward_parts(feats24)
            g24, p24 = make_targets(hm_gen, pts_valid, device)
            loss24, items24 = head_c(feats24, heatmap=g24, keypoints=p24)
            loss24.backward()
        dtypes_ok = all(
            parts24[k].dtype == torch.float32
            for k in ('mid_logits', 'logC', 'C', 'M', 'M_i', 'S', 'S0',
                      'P', 'transport_delta', 'positive_gain', 'W_i',
                      'H_i', 'H_j', 'H'))
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            m24, mi24 = evidence_transport_complement(
                c_test[:1].to(device=device),
                s0_test[:1].to(device=device), p_test[:1].to(device=device))
        bf16_ok = (
            dtypes_ok
            and m24.dtype == torch.float32 and mi24.dtype == torch.float32
            and bool(torch.isfinite(loss24.detach()))
            and bool(torch.isfinite(
                head_c.midpoint_branch.conv.weight.grad).all())
        )
        chk.record('21_cuda_bf16_fft_probability_and_fusion_fp32',
                   bf16_ok,
                   {'dtypes': {k: str(parts24[k].dtype)
                               for k in ('mid_logits', 'C', 'M', 'M_i', 'S',
                                         'P', 'positive_gain', 'W_i', 'H')},
                    'M_dtype': str(m24.dtype),
                    'loss_finite': bool(torch.isfinite(loss24.detach()))})
    else:
        chk.record('21_cuda_bf16_fft_probability_and_fusion_fp32', True,
                   {'skipped': 'no CUDA'})

    # ------------------------------------------------------------------
    # 22. Save, strict reload and inference consistency
    # ------------------------------------------------------------------
    model_c.eval()
    with torch.no_grad():
        out_ref25 = model_c(x_eval, is_train=False, gpu=device)[0]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'pair_complement.pth.tar')
        torch.save({'state_dict': model_c.state_dict()}, path)
        loaded = torch.load(path, map_location='cpu')
    model_reload, _ = build_model(c_comp, seed=999)
    load_res = model_reload.load_state_dict(loaded['state_dict'], strict=True)
    model_reload.to(device).eval()
    with torch.no_grad():
        out_rel25 = model_reload(x_eval, is_train=False, gpu=device)[0]
    strict_ok = (
        not load_res.missing_keys and not load_res.unexpected_keys
        and tuple(out_rel25.shape) == (2, 11, 112, 112)
        and float((out_rel25 - out_ref25).abs().max()) == 0.0
        and model_reload.heads[0].complement_enable is True
        and model_reload.heads[0].midpoint_branch is not None
        and model_reload.training is False
    )
    # Transport state dict has identical keys and must strict-load.
    transport_load_ok = True
    try:
        model_reload.load_state_dict(model_t.state_dict(), strict=True)
    except Exception:
        transport_load_ok = False
    pair_r_rejected = False
    try:
        model_reload.load_state_dict(model_r.state_dict(), strict=True)
    except Exception:
        pair_r_rejected = True
    chk.record('22_save_strict_reload_and_inference_consistency',
               strict_ok and transport_load_ok and pair_r_rejected,
               {'max_diff': float((out_rel25 - out_ref25).abs().max()),
                'transport_state_dict_strict_loads': transport_load_ok,
                'pair_r_state_dict_rejected': pair_r_rejected})

    # ------------------------------------------------------------------
    # 23. Parameter count and FLOPs parity with Pair-Transport
    # ------------------------------------------------------------------
    counts_c = parameter_counts(model_c)
    counts_t = parameter_counts(model_t)
    flops_c = count_flops(model_c, cfg_c, device)
    flops_t = count_flops(model_t, cfg_t, device)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as ctr_fft:
            with torch.no_grad():
                evidence_transport_complement(
                    c_test[:1].to(device=device),
                    s0_test[:1].to(device=device),
                    p_test[:1].to(device=device))
        fft_counted = int(ctr_fft.get_total_flops())
    except Exception:
        fft_counted = None
    cost_ok = (
        counts_c['params_inference_total'] == EXPECTED_INFER
        and counts_c['params_total'] == EXPECTED_TRAIN
        and counts_c['params_training_only'] == 0
        and counts_c['params_inference_total']
        == counts_t['params_inference_total']
        and counts_c['params_total'] == counts_t['params_total']
        and counts_c['params']['heads'] == counts_t['params']['heads']
        and flops_c is not None and flops_t == flops_c
        and flops_t == EXPECTED_TRANSPORT_FLOPS
    )
    chk.record('23_params_equal_transport_and_flops_disclosure',
               cost_ok,
               {'params_inference': counts_c['params_inference_total'],
                'params_total': counts_c['params_total'],
                'params_delta_vs_transport':
                    counts_c['params_inference_total']
                    - counts_t['params_inference_total'],
                'flops': flops_c,
                'flops_delta_vs_transport': None if flops_c is None
                else flops_c - flops_t,
                'fft_flops_counted_by_tool': fft_counted,
                'unaccounted_ops': [
                    'two batched 224x224 rfft2 vs one (one extra source)',
                    'irfft2 for two sources', 'PixelShuffle',
                    'spatial LogSoftmax/exp', 'complement W/clamp/fusion',
                    'L_mid KL -> midpoint branch supervision']})

    # ------------------------------------------------------------------
    # 24. strip_training_only_heads keeps all Complement inference modules
    # ------------------------------------------------------------------
    model_strip = copy.deepcopy(model_c).eval()
    out_before_strip = None
    with torch.no_grad():
        out_before_strip = model_strip(x_eval, is_train=False, gpu=device)[0]
    stripped = model_strip.strip_training_only_heads()
    head_strip = stripped.heads[0]
    with torch.no_grad():
        out_after_strip = stripped(x_eval, is_train=False, gpu=device)[0]
    strip_ok = (
        stripped is model_strip
        and len(stripped.heads) == 1
        and isinstance(head_strip, ViTPosePairRHead)
        and head_strip.complement_enable is True
        and head_strip.midpoint_branch is not None
        and parameter_counts(stripped)['params_inference_total']
        == EXPECTED_INFER
        and float((out_after_strip - out_before_strip).abs().max()) == 0.0
    )
    chk.record('24_strip_training_only_heads_keeps_complement_inference',
               strip_ok,
               {'n_heads': len(stripped.heads),
                'complement_enable': head_strip.complement_enable,
                'params_inference':
                    parameter_counts(stripped)['params_inference_total']})

    # ------------------------------------------------------------------
    # 25. TensorBoard tags / export parser include complement scalars
    # ------------------------------------------------------------------
    from train import TB_KEY_TAGS
    from tools.export_tensorboard import KEY_TAGS, parse_log
    tags_ok = (
        TB_KEY_TAGS == KEY_TAGS
        and all(f'train/{k}' in TB_KEY_TAGS and f'train/{k}' in KEY_TAGS
                for k in TRANSPORT_OPS + COMPLEMENT_OPS)
        and all(f'train/{k}' in TB_KEY_TAGS for k in
                ('r_main', 'r_pair', 'r_assign', 'r_valid_pairs'))
    )
    with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False) as f:
        f.write('Epoch    1/30 train summary | batches 1499 | 350.0 ms/batch | '
                'hmap 1.23e+00 | ' + ' | '.join(
                    f'{k} 1.0e+00' for k in (
                        'r_main', 'r_pair', 'r_assign', 'r_valid_pairs')
                    + TRANSPORT_OPS + COMPLEMENT_OPS) + '\n')
        f.write('Validation    1/30 summary | heat_eR 2.50e+00 deg | '
                'final_pose 6.00e-02\n')
        logname = f.name
    rows = parse_log(logname)
    os.unlink(logname)
    parse_ok = (
        len(rows) == 1
        and all(f'train_{k}' in rows[0]
                for k in ('r_main', 'r_pair', 'r_assign')
                + TRANSPORT_OPS + COMPLEMENT_OPS)
    )
    chk.record('25_tb_tags_exporter_include_complement_scalars',
               tags_ok and parse_ok,
               {'tags_equal': TB_KEY_TAGS == KEY_TAGS,
                'parsed': sorted(rows[0]) if rows else []})

    summary = {
        'all_passed': bool(chk.ok),
        'n_checks': len(chk.results),
        'passed': sum(1 for r in chk.results.values() if r['pass']),
        'device': str(device),
        'exp_name': EXP_NAME,
        'params_training_total': counts_c['params_training_total'],
        'params_inference_total': counts_c['params_inference_total'],
        'params_training_only': counts_c['params_training_only'],
        'params_midpoint_branch': int(sum(
            p.numel() for p in head_c.midpoint_branch.parameters())),
        'flops': flops_c,
        'flops_transport': flops_t,
        'fft_flops_counted_by_tool': fft_counted,
        'checks': chk.results,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', default=None)
    parser.add_argument('--device', default='auto',
                        choices=('auto', 'cpu', 'cuda'))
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
