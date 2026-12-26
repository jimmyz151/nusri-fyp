"""No-training verification for Pair-Midpoint (zznet-S-pair-midpoint.yaml).

Uses artificial tensors, synthetic targets and local repository functions only.
It never reads SPEED+ images, masks, styles or labels and never starts training
or an official test.  Covers the required engineering checks: config loading
and isolation, shared Pair-R initialization/outputs, midpoint branch / KL
parity with Pair-Transport, continuous UDP geometry, probability normalization,
KL edge cases, isolated L_mid / L_main gradients, full loss identity, B=1/B=2,
CUDA BF16 FP32 head math, checkpoint reload, eval hook / FFT-free inference,
strip_training_only_heads deployment compatibility, measured Params/FLOPs and
TensorBoard scalar export.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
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
from nets.heads.pair_midpoint import PairMidpointHead
from nets.heads.pair_transport import (
    MIDPOINT_GRID,
    PairMidpointBranch,
    build_midpoint_probability_target,
    midpoint_kl_loss,
    pair_midpoint_coordinates,
    pair_valid_mask,
)
from nets.heads.vitpose_pair_r import (
    ATTACHMENT_INDICES,
    PAIR_I,
    PAIR_J,
    reconstruct_heatmaps,
)
from nets.loss import LossHeatmapMSE
from utils.cost import count_flops, parameter_counts
from utils.postprocess import normalized_to_heatmap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

R_CFG = 'configs/active/zznet-S-pair-r.yaml'
EXP_CFG = 'configs/active/zznet-S-pair-midpoint.yaml'
T_CFG = 'configs/active/zznet-S-pair-transport.yaml'
DIR_CFG = 'configs/active/zznet-S-pair-direction.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
D2B_CFG = 'configs/active/zznet-S-d2b-surface-exposure.yaml'
S_CFG = 'configs/active/zznet-S-pair-s.yaml'
PAIR_T_CFG = 'configs/active/zznet-S-pair-t.yaml'
SPLIT_CFG = 'configs/active/zznet-S-pair-split.yaml'
AFFINE_CFG = 'configs/active/zznet-S-pair-affine.yaml'
PPG_CFG = 'configs/active/zznet-S-pair-pair-geometry.yaml'

R_INFER = 22845579
R_FLOPS = 48185985024
MIDPOINT_EXTRA = 128 * 16 + 16       # 2064: Conv1x1(128->16, bias=True)
TRAIN_TOTAL = R_INFER + MIDPOINT_EXTRA  # 22,847,643
EXP_NAME = 'zznet-S_baseline_v3_pair_midpoint_261225_seed2025'

MIDPOINT_OPS = ('r_midpoint', 'r_midpoint_weighted',
                'r_midpoint_valid_pairs')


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


VALS = np.array([
    [0.20, 0.25], [0.50, 0.50], [0.30, 0.30], [0.503, 0.502],
    [0.70, 0.30], [0.80, 0.75], [0.70, 0.30], [0.65, 0.80],
    [0.15, 0.80], [0.40, 0.15], [0.90, 0.50],
], dtype=np.float32)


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


def _tensor_grad_ok(grad):
    return (grad is not None and bool(torch.isfinite(grad).all())
            and float(grad.abs().sum()) > 0.0)


def _grad_absent(grad):
    return grad is None or float(grad.abs().sum()) == 0.0


def build_checks(device):
    chk = Checker()
    c_mid = load_cfg(EXP_CFG)
    c_r = load_cfg(R_CFG)
    hm_gen = make_hm_gen(c_mid)

    # ------------------------------------------------------------------
    # 1. New config loads and only declared fields differ from Pair-R
    # ------------------------------------------------------------------
    fr, fm = flatten_cfg(c_r), flatten_cfg(c_mid)
    diff = {}
    for key in sorted(set(fr) | set(fm)):
        if fr.get(key, '<missing>') != fm.get(key, '<missing>'):
            diff[key] = {'parent': fr.get(key), 'new': fm.get(key)}
    allowed_diff = {
        'EXP_NAME', 'MODEL.HEAD.NAMES', 'MODEL.HEAD.LOSS_HEADS',
        'MODEL.HEAD.LOSS_FACTORS', 'MODEL.HEAD.LOSS_NUMS',
        'MODEL.HEAD.R_MIDPOINT_ONLY',
    }
    unexpected = {k: v for k, v in diff.items() if k not in allowed_diff}
    recipe_ok = (
        c_mid.MODE == 'research'
        and c_mid.SEED == 2025
        and c_mid.EXP_NAME == EXP_NAME
        and c_mid.AUTO_RESUME is False
        and c_mid.MODEL.HEAD.R_ENABLE is True
        and c_mid.MODEL.HEAD.R_MIDPOINT_ONLY is True
        and float(c_mid.MODEL.HEAD.R_PAIR_WEIGHT) == 0.10
        and float(c_mid.MODEL.HEAD.R_ASSIGN_WEIGHT) == 0.25
        and int(c_mid.MODEL.HEAD.R_CONTEXT_DIM) == 32
        and float(c_mid.MODEL.HEAD.R_MIDPOINT_WEIGHT) == 0.10
        and float(c_mid.MODEL.HEAD.R_MIDPOINT_SIGMA) == 1.0
        and c_mid.MODEL.HEAD.R_TRANSPORT_ENABLE is False
        and c_mid.MODEL.HEAD.R_COMPLEMENT_ENABLE is False
        and c_mid.MODEL.HEAD.R_DIRECTION_ENABLE is False
        and c_mid.MODEL.HEAD.R_DYNAMIC_POSITION is False
        and c_mid.MODEL.HEAD.R_WITH_MIDGEOM_H is False
        and str(c_mid.MODEL.HEAD.PAIR_VARIANT) == 'none'
        and c_mid.MIDDLE_SUPERVISION.ENABLE is False
        and c_mid.MODEL.HEAD.NAMES == ['heatmap', 'pair_midpoint']
        and c_mid.MODEL.HEAD.LOSS_HEADS == ['heatmap', 'pair_midpoint']
        and [float(v) for v in c_mid.MODEL.HEAD.LOSS_FACTORS] == [1.0, 0.1]
        and [int(v) for v in c_mid.MODEL.HEAD.LOSS_NUMS] == [1, 1]
        and c_mid.MODEL.HEAD.HEATMAP_LOSS == 'mse'
        and str(c_mid.MODEL.HEAD.HEATMAP_FUSE) == 'none'
        and float(c_mid.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT) == 1.0
        and str(c_mid.MODEL.NECK.NAME) == 'none'
        and c_mid.DATASET.INPUT_SIZE == [448, 448]
        and c_mid.DATASET.OUTPUT_SIZE == [4]
        and c_mid.DATASET.NUM_KEYPOINTS == 11
        and c_mid.DATASET.UDP is True
        and c_mid.DATASET.ROI.VAL_K == 1.2
        and c_mid.DATASET.ROI.BOX_SOURCE == 'keypoints'
        and c_mid.DATASET.ROI.REFLECT_KEYPOINTS is False
        and c_mid.TRAIN.END_EPOCH == 30
        and c_mid.TRAIN.IMAGES_PER_GPU == 32
        and c_mid.TRAIN.OPTIMIZER == 'AdamW'
        and c_mid.TRAIN.SCHEDULER == 'cosine'
        and c_mid.TRAIN.WARMUP_EPOCHS == 1
        and c_mid.TRAIN.AMP_DTYPE == 'bf16'
        and c_mid.TRAIN.CLIP_GRAD_NORM == 1.0
        and c_mid.TRAIN.TRAIN_CSV == 'synthetic/labels/train.csv'
        and c_mid.TRAIN.VAL_CSV == 'synthetic/labels/validation.csv'
        and c_mid.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP is True
        and c_mid.AUGMENT.DEEPAUGMENT.SHIFT_ONLY is False
        and c_mid.LOCAL_EXPOSURE.ENABLE is True
        and c_mid.LOCAL_EXPOSURE.REGION == 'surface'
        and float(c_mid.LOCAL_EXPOSURE.PROB) == 0.3
        and c_mid.CONSISTENCY.ENABLE is False
        and c_mid.DISTILL.ENABLE is False
        and c_mid.TEST.HEAD == ['heatmap']
        and c_mid.TEST.POSE_PROTOCOL == 'spnv3'
        and c_mid.TEST.PNP_RANSAC is False
        and c_mid.TEST.PROBE_ENABLE is False
        and c_mid.TEST.ENSEMBLE_MODELS == []
        and not c_mid.MODEL.PRETRAIN_FILE
    )
    chk.record('1_config_loads_and_exact_parent_diff',
               recipe_ok and not unexpected
               and set(diff) == allowed_diff,
               {'diff_keys': sorted(diff), 'unexpected': unexpected})

    # ------------------------------------------------------------------
    # 2. Invalid / stacked combinations rejected
    # ------------------------------------------------------------------
    reject_cases = {
        'midpoint_only_without_R': ['MODEL.HEAD.R_ENABLE', 'False'],
        'stack_transport': ['MODEL.HEAD.R_TRANSPORT_ENABLE', 'True'],
        'stack_complement': ['MODEL.HEAD.R_COMPLEMENT_ENABLE', 'True'],
        'stack_direction': ['MODEL.HEAD.R_DIRECTION_ENABLE', 'True'],
        'stack_dynamic_position': ['MODEL.HEAD.R_DYNAMIC_POSITION', 'True'],
        'stack_midgeom_h': ['MODEL.HEAD.R_WITH_MIDGEOM_H', 'True'],
        'stack_pair_variant_split': ['MODEL.HEAD.PAIR_VARIANT', 'split'],
        'stack_pair_variant_affine': ['MODEL.HEAD.PAIR_VARIANT', 'affine'],
        'stack_pair_residual': ['MODEL.HEAD.PAIR_RESIDUAL', 'True'],
        'stack_joint_q': ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q'],
        'stack_fuse': ['MODEL.HEAD.HEATMAP_FUSE', 'mdfuse'],
        'bad_attachment': ['MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT', '2.0'],
        'non_bool_midpoint_only': ['MODEL.HEAD.R_MIDPOINT_ONLY', '1'],
        'negative_midpoint_weight': ['MODEL.HEAD.R_MIDPOINT_WEIGHT', '-0.1'],
        'zero_midpoint_weight': ['MODEL.HEAD.R_MIDPOINT_WEIGHT', '0.0'],
        'nan_midpoint_weight': ['MODEL.HEAD.R_MIDPOINT_WEIGHT', 'nan'],
        'zero_midpoint_sigma': ['MODEL.HEAD.R_MIDPOINT_SIGMA', '0.0'],
        'inf_midpoint_sigma': ['MODEL.HEAD.R_MIDPOINT_SIGMA', 'inf'],
        'inconsistent_loss_factor': ['MODEL.HEAD.LOSS_FACTORS', '[1.0,0.05]'],
        'missing_pair_midpoint_name': ['MODEL.HEAD.NAMES', '[heatmap]'],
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
        'wrong_head_factor_full': ['MODEL.HEAD.LOSS_FACTORS', '[1.0,0.2]'],
    }
    rejected = {}
    for label, opts in reject_cases.items():
        try:
            load_cfg(EXP_CFG, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    # Pair-R with pair_midpoint head but switch off must be rejected.
    try:
        load_cfg(R_CFG, ['MODEL.HEAD.NAMES', "['heatmap','pair_midpoint']",
                         'MODEL.HEAD.LOSS_HEADS', "['heatmap','pair_midpoint']",
                         'MODEL.HEAD.LOSS_FACTORS', '[1.0,0.1]',
                         'MODEL.HEAD.LOSS_NUMS', '[1,1]'])
        rejected['head_without_switch'] = False
    except Exception:
        rejected['head_without_switch'] = True
    chk.record('2_invalid_and_stacked_combinations_rejected',
               all(rejected.values()), rejected)

    # ------------------------------------------------------------------
    # 3. Historical R / Transport / Direction behavior unchanged
    # ------------------------------------------------------------------
    hist_ok = {}
    for path, name in (
            (R_CFG, 'Pair-R'), (T_CFG, 'Pair-Transport'),
            (DIR_CFG, 'Pair-Direction'), (BASE_CFG, 'baseline'),
            (D2B_CFG, 'D2-B'), (S_CFG, 'Pair-S'), (PAIR_T_CFG, 'Pair-T'),
            (SPLIT_CFG, 'Pair-Split'), (AFFINE_CFG, 'Pair-Affine'),
            (PPG_CFG, 'Pair-PairGeometry')):
        try:
            cc = load_cfg(path)
            flag_ok = True
            if name == 'Pair-R':
                flag_ok = (cc.MODEL.HEAD.R_ENABLE is True
                           and cc.MODEL.HEAD.R_MIDPOINT_ONLY is False
                           and cc.MODEL.HEAD.R_TRANSPORT_ENABLE is False)
            elif name == 'Pair-Transport':
                flag_ok = (cc.MODEL.HEAD.R_TRANSPORT_ENABLE is True
                           and cc.MODEL.HEAD.R_MIDPOINT_ONLY is False
                           and cc.MODEL.HEAD.R_COMPLEMENT_ENABLE is False)
            elif name == 'Pair-Direction':
                flag_ok = (cc.MODEL.HEAD.R_DIRECTION_ENABLE is True
                           and cc.MODEL.HEAD.R_MIDPOINT_ONLY is False)
            hist_ok[name] = bool(flag_ok)
        except Exception as exc:  # noqa: BLE001
            hist_ok[name] = str(exc)
    chk.record('3_historical_R_transport_direction_configs_unchanged',
               all(v is True for v in hist_ok.values()), hist_ok)

    # ------------------------------------------------------------------
    # 4. Same-seed shared module init equals Pair-R
    # ------------------------------------------------------------------
    model_r, _ = build_model(c_r, seed=2025)
    rng_r = torch.random.get_rng_state().clone()
    model_mid, cfg_mid = build_model(c_mid, seed=2025)
    rng_mid = torch.random.get_rng_state().clone()

    sd_r = model_r.state_dict()
    sd_mid = model_mid.state_dict()
    extra_keys = sorted(set(sd_mid) - set(sd_r))
    missing_keys = sorted(set(sd_r) - set(sd_mid))
    common_equal = all(torch.equal(sd_r[k], sd_mid[k]) for k in sd_r)
    head_r = model_r.heads[0]
    head_mid = model_mid.heads[0]
    aux_head = model_mid.heads[1]
    aux_params = int(sum(p.numel() for p in aux_head.parameters()))
    init_ok = (
        isinstance(head_r, ViTPosePairRHead)
        and isinstance(head_mid, ViTPosePairRHead)
        and isinstance(aux_head, PairMidpointHead)
        and getattr(aux_head, 'training_only', False) is True
        and head_r.midpoint_only is False
        and head_mid.midpoint_only is True
        and head_r.midpoint_branch is None
        and head_mid.midpoint_branch is None
        and not missing_keys
        and extra_keys == [
            'heads.1.midpoint_branch.conv.bias',
            'heads.1.midpoint_branch.conv.weight']
        and common_equal
        and torch.equal(rng_r, rng_mid)
        and aux_params == MIDPOINT_EXTRA
        and bool(torch.isfinite(aux_head.midpoint_branch.conv.weight).all())
        and float(aux_head.midpoint_branch.conv.weight.detach().std()) > 0.0
        and torch.equal(
            aux_head.midpoint_branch.conv.bias,
            torch.zeros_like(aux_head.midpoint_branch.conv.bias))
    )
    chk.record('4_same_seed_shared_init_rng_equals_Pair_R',
               init_ok,
               {'extra_keys': extra_keys,
                'rng_equal': bool(torch.equal(rng_r, rng_mid)),
                'aux_params': aux_params})

    # ------------------------------------------------------------------
    # 5. Shared weights keep Pair-R S0/D0/A/U/P/H identical
    # ------------------------------------------------------------------
    model_mid.backbone.load_state_dict(model_r.backbone.state_dict(), strict=True)
    model_mid.neck.load_state_dict(model_r.neck.state_dict(), strict=True)
    model_mid.heads[0].load_state_dict(head_r.state_dict(), strict=True)
    model_r.to(device).eval()
    model_mid.to(device).eval()
    torch.manual_seed(41)
    x_eval = torch.randn(2, 3, 448, 448, device=device)
    with torch.no_grad():
        feat_r = model_r.neck(model_r.backbone(x_eval))
        feat_m = model_mid.neck(model_mid.backbone(x_eval))
        parts_r = head_r._forward_parts(feat_r)
        parts_m = head_mid._forward_parts(feat_m)
        out_r = model_r(x_eval, is_train=False, gpu=device)[0]
        out_m = model_mid(x_eval, is_train=False, gpu=device)[0]
    keys5 = ('S0', 'D0', 'A', 'U', 'P', 'H')
    max_diff5 = max(
        float((parts_r[k].float() - parts_m[k].float()).abs().max())
        for k in keys5)
    same5 = _all_equal(parts_r, parts_m, keys5) and torch.equal(out_r, out_m)
    chk.record('5_S0_D0_A_U_P_H_identical_with_shared_weights',
               max_diff5 == 0.0 and same5,
               {'max_diff': max_diff5,
                'shapes': {k: list(parts_m[k].shape) for k in keys5}})

    # ------------------------------------------------------------------
    # Transport model for branch/KL parity checks
    # ------------------------------------------------------------------
    c_t = load_cfg(T_CFG)
    model_t, _ = build_model(c_t, seed=2025)
    head_t = model_t.heads[0].to(device).eval()

    # ------------------------------------------------------------------
    # 6. New midpoint branch equals Transport PairMidpointBranch same weights
    # ------------------------------------------------------------------
    torch.manual_seed(52)
    f_branch = torch.randn(2, 128, 112, 112, device=device)
    branch_new = aux_head.to(device).eval().midpoint_branch
    branch_t = PairMidpointBranch(128).to(device).eval()
    branch_t.load_state_dict(branch_new.state_dict(), strict=True)
    with torch.no_grad():
        out_branch_new = branch_new(f_branch)
        out_branch_t = branch_t(f_branch)
    # Also load the same weights into the actual Transport head's branch.
    head_t.midpoint_branch.load_state_dict(branch_new.state_dict(), strict=True)
    with torch.no_grad():
        out_branch_t_head = head_t.midpoint_branch(f_branch)
    branch_max = max(
        float((out_branch_new - out_branch_t).abs().max()),
        float((out_branch_new - out_branch_t_head).abs().max()))
    branch_ok = (
        tuple(out_branch_new.shape) == (2, 4, MIDPOINT_GRID, MIDPOINT_GRID)
        and branch_ok_shape(branch_new, branch_t)
        and branch_max == 0.0
    )
    chk.record('6_midpoint_branch_matches_transport_branch_same_weights',
               branch_ok,
               {'max_diff': branch_max,
                'shape': list(out_branch_new.shape)})

    # ------------------------------------------------------------------
    # 7. Same artificial coords and logits give identical L_mid and KL
    # ------------------------------------------------------------------
    torch.manual_seed(53)
    pts7 = np.stack([VALS, VALS], axis=0)
    g7, p7 = make_targets(hm_gen, pts7, device)
    fmap7 = torch.randn(2, 128, 112, 112, device=device, requires_grad=True)
    loss_new7, items_new7 = aux_head(
        None, context={'pair_midpoint_features': fmap7},
        heatmap=g7, keypoints=p7)
    with torch.no_grad():
        logits7 = branch_new(fmap7.float()).float()
        logC7 = F.log_softmax(logits7.flatten(2), dim=-1).reshape_as(logits7)
    s0_7 = torch.randn(2, 4, 112, 112, device=device) * 0.2
    d0_7 = torch.randn(2, 4, 112, 112, device=device) * 0.2
    a_7 = torch.randn(2, 3, 112, 112, device=device) * 0.2
    p_7 = torch.sigmoid(d0_7)
    h_7 = reconstruct_heatmaps(s0_7, p_7, a_7)
    parts_t7 = {
        'H': h_7, 'S': s0_7, 'S0': s0_7, 'D0': d0_7, 'D': d0_7,
        'A': a_7, 'P': p_7,
        'nonempty': torch.ones(2, 3, dtype=torch.bool, device=device),
        'logC': logC7, 'transport_delta': torch.zeros_like(s0_7),
    }
    _loss_t7, items_t7 = head_t._training_loss_fp32(parts_t7, g7, p7)
    kl_diff = abs(float(items_new7['r_midpoint'])
                  - float(items_t7['r_midpoint']))
    valid_diff = abs(float(items_new7['r_midpoint_valid_pairs'])
                     - float(items_t7['r_transport_valid_pairs']))
    weighted_ok = abs(
        float(items_new7['r_midpoint_weighted'])
        - 0.10 * float(items_new7['r_midpoint'])) < 1e-7
    chk.record('7_new_L_mid_equals_transport_midpoint_KL_same_logits_coords',
               kl_diff < 1e-6 and valid_diff < 1e-7 and weighted_ok
               and bool(torch.isfinite(loss_new7.detach())),
               {'new_r_midpoint': float(items_new7['r_midpoint']),
                'transport_r_midpoint': float(items_t7['r_midpoint']),
                'kl_diff': kl_diff,
                'valid_pairs_diff': valid_diff})

    # ------------------------------------------------------------------
    # 8. Coordinate direction, UDP continuous, integer/half-pixel/boundary/OOB
    # ------------------------------------------------------------------
    points8 = np.array([
        [0.213, 0.487], [0.753, 0.211], [0.301, 0.772], [0.640, 0.333],
        [0.100, 0.900], [0.800, 0.100], [0.450, 0.650], [0.550, 0.350],
        [0.250, 0.750], [0.950, 0.950], [0.050, 0.050],
    ], dtype=np.float64)
    p8 = torch.tensor(points8, dtype=torch.float64).view(1, 11, 2)
    q8, hm8 = pair_midpoint_coordinates(
        p8, PAIR_I, PAIR_J, input_size=(448.0, 448.0),
        heatmap_size=(112.0, 112.0), udp=True, reflect=False)
    hm8_np = normalized_to_heatmap(
        points8, [448.0, 448.0], [112.0, 112.0], udp=True, reflect=False)
    q8_expected = np.stack([
        hm8_np[i] + hm8_np[j] for i, j in zip(PAIR_I, PAIR_J)
    ], axis=0)
    mapping_err = float(np.max(np.abs(q8.numpy()[0] - q8_expected)))
    continuous_ok = (
        mapping_err < 1e-6
        and torch.allclose(hm8, torch.tensor(hm8_np, dtype=torch.float64),
                           atol=1e-6)
        and float(q8[0, 0, 0]) != round(float(q8[0, 0, 0]))
        and abs(float(q8[0, 0, 0]) - (0.213 + 0.753) * 112.0) > 0.05
        and tuple(PAIR_I) == (0, 1, 4, 5)
        and tuple(PAIR_J) == (2, 3, 6, 7)
    )
    # Continuous q direction: q_gt [x,y] -> tensor peak at [row=y, col=x].
    q_int = build_midpoint_probability_target(
        torch.tensor([[[50.0, 60.0]]], dtype=torch.float32),
        torch.ones(1, 1, dtype=torch.bool), sigma=1.0)
    flat = q_int[0, 0].flatten().argmax().item()
    int_idx = (flat // MIDPOINT_GRID, flat % MIDPOINT_GRID)
    ratio = float(q_int[0, 0, 60, 51] / q_int[0, 0, 60, 50])
    q_half = build_midpoint_probability_target(
        torch.tensor([[[50.5, 60.25]]], dtype=torch.float32),
        torch.ones(1, 1, dtype=torch.bool), sigma=1.0)
    half_ok = (
        abs(float(q_half[0, 0, 60, 50]) - float(q_half[0, 0, 60, 51])) < 1e-8
        and float(q_half[0, 0, 60, 50]) > float(q_half[0, 0, 61, 50])
    )
    q_b0 = build_midpoint_probability_target(
        torch.tensor([[[0.0, 0.0]]], dtype=torch.float32),
        torch.ones(1, 1, dtype=torch.bool), sigma=1.0)
    q_b1 = build_midpoint_probability_target(
        torch.tensor([[[222.0, 222.0]]], dtype=torch.float32),
        torch.ones(1, 1, dtype=torch.bool), sigma=1.0)
    target_ok = (
        int_idx == (60, 50)
        and abs(ratio - math.exp(-0.5)) < 1e-5
        and abs(float(q_int.sum()) - 1.0) < 1e-6
        and half_ok
        and abs(float(q_half.sum()) - 1.0) < 1e-6
        and int(q_b0.argmax().item()) == 0
        and int(q_b1.argmax().item()) == 222 * MIDPOINT_GRID + 222
        and abs(float(q_b0.sum()) - 1.0) < 1e-6
        and abs(float(q_b1.sum()) - 1.0) < 1e-6
    )
    # Out-of-frame / zero-energy endpoint pair validity and unclamped q.
    kp_v = np.full((1, 11, 2), 0.5, dtype=np.float32)
    kp_v[0, 1] = [1.05, -0.05]          # pair 0 endpoint j=1 out of bounds
    kp_v[0, 3] = [0.4, 0.6]             # pair 1 endpoint j=3 in bounds
    kp_v[0, 0] = [0.2, 0.3]             # pair 0 endpoint i=0 in bounds
    hm_v = torch.zeros(1, 11, 112, 112)
    hm_v[0, 0] = 1.0                    # pair 0 invalid due to endpoint j
    hm_v[0, 1] = 1.0
    hm_v[0, 2] = 1.0                    # pair 1 i=2,j=3 both valid
    hm_v[0, 3] = 1.0
    hm_v[0, 4] = 1.0                    # pair 2 i=4 has energy, j=6 zero
    hm_v[0, 6] = 0.0
    hm_v[0, 5] = 1.0                    # pair 3 i=5,j=7 valid but i out? set 0/1
    hm_v[0, 7] = 1.0
    kp_v[0, 5] = [0.0, 1.0]
    kp_v[0, 7] = [1.0, 0.0]
    valid_v = pair_valid_mask(
        torch.from_numpy(kp_v), hm_v, PAIR_I, PAIR_J)
    valid_expected = [[True, False, False, True]]
    q_b, hm_b = pair_midpoint_coordinates(
        torch.tensor([[[0.0, 0.0], [1.0, 1.0]]], dtype=torch.float64),
        (0,), (1,), input_size=(448.0, 448.0), heatmap_size=(112.0, 112.0),
        udp=True, reflect=False)
    q_oob, hm_oob = pair_midpoint_coordinates(
        torch.tensor([[[1.05, -0.05], [0.5, 0.5]]], dtype=torch.float64),
        (0,), (1,), input_size=(448.0, 448.0), heatmap_size=(112.0, 112.0),
        udp=True, reflect=False)
    boundary_ok = (
        float(hm_b[0, 0, 0]) == 0.0 and float(hm_b[0, 0, 1]) == 0.0
        and abs(float(hm_b[0, 1, 0]) - 111.0) < 1e-9
        and abs(float(hm_b[0, 1, 1]) - 111.0) < 1e-9
        and abs(float(q_b[0, 0, 0]) - 111.0) < 1e-9
        and float(hm_oob[0, 0, 0]) > 111.0
        and float(hm_oob[0, 0, 1]) < 0.0
        and abs(float(q_oob[0, 0, 0])
                - (float(hm_oob[0, 0, 0]) + float(hm_oob[0, 1, 0]))) < 1e-9
    )
    valid_match = (
        valid_v.dtype == torch.bool
        and valid_v.tolist() == valid_expected
    )
    chk.record('8_coordinate_direction_udp_integer_half_boundary_oob',
               continuous_ok and target_ok and valid_match and boundary_ok,
               {'mapping_err': mapping_err,
                'q0': q8.numpy()[0, 0].tolist(),
                'expected_q0': q8_expected[0].tolist(),
                'integer_argmax': int_idx,
                'neighbor_ratio': ratio,
                'pair_valid_mask': valid_v.tolist(),
                'boundary_h': hm_b.numpy()[0].tolist(),
                'oob_h': hm_oob.numpy()[0].tolist()})

    # ------------------------------------------------------------------
    # 9. C_gt and C are spatially normalized
    # ------------------------------------------------------------------
    torch.manual_seed(59)
    logits9 = torch.randn(2, 4, MIDPOINT_GRID, MIDPOINT_GRID, device=device)
    logc9 = F.log_softmax(logits9.flatten(2), dim=-1).reshape_as(logits9)
    c9 = torch.exp(logc9)
    q9 = torch.stack([
        q8[0].float(),
        (q8[0].float() + 37.25) * 0.5,
    ], dim=0).to(device)
    valid9 = torch.ones(2, 4, dtype=torch.bool, device=device)
    cgt9 = build_midpoint_probability_target(q9, valid9, sigma=1.0)
    sum_c = c9.flatten(2).sum(-1)
    sum_gt = cgt9.flatten(2).sum(-1)
    norm_ok = (
        float((sum_c - 1.0).abs().max()) < 1e-5
        and float((sum_gt - 1.0).abs().max()) < 1e-5
        and bool(torch.isfinite(c9).all())
        and bool(torch.isfinite(cgt9).all())
        and bool((c9 >= 0).all())
        and bool((cgt9 >= 0).all())
        and tuple(c9.shape) == (2, 4, MIDPOINT_GRID, MIDPOINT_GRID)
        and tuple(cgt9.shape) == (2, 4, MIDPOINT_GRID, MIDPOINT_GRID)
    )
    chk.record('9_C_and_Cgt_spatially_normalized',
               norm_ok,
               {'max_sum_err_C': float((sum_c - 1.0).abs().max()),
                'max_sum_err_Cgt': float((sum_gt - 1.0).abs().max())})

    # ------------------------------------------------------------------
    # 10. No valid pairs image contributes differentiable zero
    # ------------------------------------------------------------------
    torch.manual_seed(60)
    f10 = torch.randn(2, 128, 112, 112, device=device, requires_grad=True)
    pts10 = np.stack([VALS, VALS], axis=0)
    g10, p10 = make_targets(hm_gen, pts10, device)
    # Second image: all keypoints out of bounds and zero heatmap.
    p10_invalid = p10.clone()
    p10_invalid[1] = 1.02
    g10_invalid = g10.clone()
    g10_invalid[1].zero_()
    aux_head.zero_grad(set_to_none=True)
    loss_both, items_both = aux_head(
        None, context={'pair_midpoint_features': f10},
        heatmap=g10_invalid, keypoints=p10_invalid)
    loss_both.backward()
    grad_mid10 = branch_new.conv.weight.grad
    # Single valid sample reference.
    f10_one = f10[:1].detach().requires_grad_(True)
    loss_one, items_one = aux_head(
        None, context={'pair_midpoint_features': f10_one},
        heatmap=g10_invalid[:1], keypoints=p10_invalid[:1])
    # Single invalid sample: exactly zero, differentiable.
    f10_inv = f10[1:].detach().requires_grad_(True)
    aux_head.zero_grad(set_to_none=True)
    loss_inv, items_inv = aux_head(
        None, context={'pair_midpoint_features': f10_inv},
        heatmap=g10_invalid[1:], keypoints=p10_invalid[1:])
    grad_graph = loss_inv.requires_grad
    loss_inv.backward()
    grad_mid_inv = branch_new.conv.weight.grad
    zero_ok = (
        float(loss_inv.detach()) == 0.0
        and bool(torch.isfinite(loss_inv.detach()))
        and grad_graph
        and float(items_inv['r_midpoint']) == 0.0
        and float(items_inv['r_midpoint_valid_pairs']) == 0.0
        and _grad_absent(grad_mid_inv)
        and (grad_mid_inv is None or bool(torch.isfinite(grad_mid_inv).all()))
        and abs(float(loss_both.detach())
                - 0.5 * float(loss_one.detach())) < 1e-6
        and _tensor_grad_ok(grad_mid10)
        and float(items_both['r_midpoint_valid_pairs'])
        == 0.5 * float(items_one['r_midpoint_valid_pairs'])
    )
    chk.record('10_no_valid_pair_image_contributes_differentiable_zero',
               zero_ok,
               {'invalid_loss': float(loss_inv.detach()),
                'invalid_requires_grad': bool(grad_graph),
                'invalid_grad_sum': float(grad_mid_inv.abs().sum())
                if grad_mid_inv is not None else None,
                'mixed_loss': float(loss_both.detach()),
                'half_single_loss': 0.5 * float(loss_one.detach())})

    # ------------------------------------------------------------------
    # 11. Extreme invalid coordinates never produce NaN
    # ------------------------------------------------------------------
    q_ext = torch.tensor([[[1e30, -1e30], [float('nan'), 0.0],
                           [float('inf'), float('-inf')], [1.0, 1.0]]],
                         dtype=torch.float32, device=device)
    valid_zero = torch.zeros(1, 4, dtype=torch.bool, device=device)
    cgt_ext = build_midpoint_probability_target(q_ext, valid_zero, sigma=1.0)
    torch.manual_seed(61)
    f11 = torch.randn(1, 128, 112, 112, device=device, requires_grad=True)
    p_ext = torch.full((1, 11, 2), 1e15, dtype=torch.float32, device=device)
    g_ext = torch.zeros(1, 11, 112, 112, device=device)
    loss_ext, items_ext = aux_head(
        None, context={'pair_midpoint_features': f11},
        heatmap=g_ext, keypoints=p_ext)
    loss_ext.backward()
    nonfinite_rejected = False
    try:
        p_nan = torch.zeros(1, 11, 2, device=device)
        p_nan[0, 0, 0] = float('nan')
        aux_head(None, context={'pair_midpoint_features': f11},
                 heatmap=g_ext, keypoints=p_nan)
    except ValueError:
        nonfinite_rejected = True
    extreme_ok = (
        bool(torch.isfinite(cgt_ext).all())
        and float(cgt_ext.sum(dim=(-2, -1)).min()) > 1.0 - 1e-5
        and bool(torch.isfinite(loss_ext.detach()))
        and float(loss_ext.detach()) == 0.0
        and bool(torch.isfinite(f11.grad).all())
        and float(items_ext['r_midpoint_valid_pairs']) == 0.0
        and nonfinite_rejected
    )
    chk.record('11_extreme_invalid_coordinates_finite_no_NaN',
               extreme_ok,
               {'extreme_loss': float(loss_ext.detach()),
                'target_sum_min': float(cgt_ext.sum(dim=(-2, -1)).min()),
                'nonfinite_keypoints_rejected': nonfinite_rejected})

    # ------------------------------------------------------------------
    # 12/13. Isolated L_mid backward and forbidden direct gradient paths
    # ------------------------------------------------------------------
    model_mid.train()
    torch.manual_seed(62)
    images12 = torch.randn(2, 3, 448, 448, device=device)
    pts12 = np.stack([VALS, VALS], axis=0)
    g12, p12 = make_targets(hm_gen, pts12, device)
    model_mid.zero_grad(set_to_none=True)
    feats12 = model_mid.neck(model_mid.backbone(images12))
    context12 = {}
    _loss_r_unused, _items_r_unused = head_mid(
        feats12, context=context12, heatmap=g12, keypoints=p12)
    fmap12 = context12['pair_midpoint_features']
    captured = {}

    def _hook(grad):
        captured['fmap'] = grad.detach().clone()

    handle_f = fmap12.register_hook(_hook)
    loss_mid12, _items_mid12 = aux_head(
        None, context=context12, heatmap=g12, keypoints=p12)
    loss_mid12.backward()
    handle_f.remove()
    grad12 = {
        'midpoint_conv': aux_head.midpoint_branch.conv.weight.grad,
        'fmap': captured.get('fmap'),
        'deconv2': head_mid.deconv2.weight.grad,
        'deconv1': head_mid.deconv1.weight.grad,
        'backbone': next(model_mid.backbone.parameters()).grad,
    }
    grad12_ok = all(_tensor_grad_ok(g) for g in grad12.values())
    chk.record('12_L_mid_backward_reaches_midpoint_fmap_decoder_backbone',
               grad12_ok,
               {k: (None if g is None else float(g.abs().sum()))
                for k, g in grad12.items()})

    forbidden = {
        'context_norm': head_mid.context_norm.weight.grad,
        'context_fc1': head_mid.context_fc1.weight.grad,
        'context_fc2': head_mid.context_fc2.weight.grad,
        'local_proj': head_mid.local_proj.weight.grad,
        'orig_output_conv': head_mid.head.weight.grad,
        'orig_output_conv_bias': head_mid.head.bias.grad,
    }
    forbidden_ok = all(_grad_absent(g) for g in forbidden.values())
    chk.record('13_L_mid_has_no_direct_grad_path_to_identity_MLP_proj_conv',
               forbidden_ok,
               {k: ('None' if g is None else float(g.abs().sum()))
                for k, g in forbidden.items()})

    # ------------------------------------------------------------------
    # 14. Isolated L_main backward does not reach midpoint Conv
    # ------------------------------------------------------------------
    model_mid.zero_grad(set_to_none=True)
    feats14 = model_mid.neck(model_mid.backbone(images12))
    parts14 = head_mid._forward_parts(feats14)
    l_main14 = LossHeatmapMSE()(parts14['H'], g12)
    l_main14.backward()
    mid14 = aux_head.midpoint_branch.conv.weight.grad
    main14 = head_mid.head.weight.grad
    chk.record('14_L_main_backward_no_gradient_to_midpoint_conv',
               _grad_absent(mid14) and _tensor_grad_ok(main14),
               {'midpoint_grad': 'None' if mid14 is None
                else float(mid14.abs().sum()),
                'orig_conv_grad_sum': None if main14 is None
                else float(main14.abs().sum())})

    # ------------------------------------------------------------------
    # 15. L_total identity and single midpoint weighting
    # ------------------------------------------------------------------
    model_mid.zero_grad(set_to_none=True)
    model_mid.train()
    loss15, items15 = model_mid(
        images12, is_train=True, gpu=device, heatmap=g12, keypoints=p12)
    total_ref = (
        float(items15['r_main'])
        + 0.10 * float(items15['r_pair'])
        + 0.25 * float(items15['r_assign'])
        + 0.10 * float(items15['r_midpoint']))
    weighted_ref = 0.10 * float(items15['r_midpoint'])
    total_ok = (
        abs(float(loss15.detach()) - total_ref) < 2e-4
        and abs(float(items15['hmap']) - (
            float(items15['r_main'])
            + 0.10 * float(items15['r_pair'])
            + 0.25 * float(items15['r_assign']))) < 1e-4
        and abs(float(items15['r_midpoint_weighted']) - weighted_ref) < 1e-6
        and abs(float(loss15.detach())
                - (float(items15['hmap'])
                   + weighted_ref)) < 2e-4
        and all(k in items15 for k in MIDPOINT_OPS)
        and all(not torch.is_tensor(v) or not v.requires_grad
                for v in items15.values())
        and model_mid.loss_factors == [1.0, 0.1]
        and model_mid.loss_head_names == ['heatmap', 'pair_midpoint']
        and bool(torch.isfinite(loss15.detach()))
    )
    chk.record('15_L_total_equals_main_plus_010_pair_025_assign_010_mid',
               total_ok,
               {'loss': float(loss15.detach()),
                'total_ref': total_ref,
                'hmap': float(items15['hmap']),
                'r_midpoint': float(items15['r_midpoint']),
                'r_midpoint_weighted': float(items15['r_midpoint_weighted'])})

    # ------------------------------------------------------------------
    # 16. B=1 and B=2 full forward/backward
    # ------------------------------------------------------------------
    bb_ok = {}
    for B in (1, 2):
        model_mid.zero_grad(set_to_none=True)
        torch.manual_seed(160 + B)
        xb = torch.randn(B, 3, 448, 448, device=device)
        pts_b = np.stack([VALS] * B, axis=0)
        gb, pb = make_targets(hm_gen, pts_b, device)
        lb, ib = model_mid(xb, is_train=True, gpu=device,
                           heatmap=gb, keypoints=pb)
        lb.backward()
        finite_grads = (
            _tensor_grad_ok(aux_head.midpoint_branch.conv.weight.grad)
            and _tensor_grad_ok(head_mid.head.weight.grad)
            and _tensor_grad_ok(next(model_mid.backbone.parameters()).grad)
        )
        model_mid.eval()
        with torch.no_grad():
            outb = model_mid(xb, is_train=False, gpu=device)[0]
        model_mid.train()
        bb_ok[B] = (
            bool(torch.isfinite(lb.detach()))
            and finite_grads
            and tuple(outb.shape) == (B, 11, 112, 112)
            and all(k in ib for k in MIDPOINT_OPS)
            and tuple(ib['r_midpoint'].shape) == ()
        )
    chk.record('16_B1_and_B2_full_forward_backward',
               all(bb_ok.values()),
               {str(k): bool(v) for k, v in bb_ok.items()})

    # ------------------------------------------------------------------
    # 17. CUDA BF16 check when available
    # ------------------------------------------------------------------
    if device.type == 'cuda' and torch.cuda.is_bf16_supported():
        model_mid.zero_grad(set_to_none=True)
        model_mid.train()
        dtype_seen = {}

        def _bf_hook(module, inputs, output):
            dtype_seen['midpoint_logits'] = str(output.dtype)

        h_bf = aux_head.midpoint_branch.register_forward_hook(_bf_hook)
        try:
            x17 = torch.randn(1, 3, 448, 448, device=device)
            g17, p17 = make_targets(hm_gen, VALS[None], device)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                loss17, items17 = model_mid(
                    x17, is_train=True, gpu=device, heatmap=g17, keypoints=p17)
            loss17.backward()
        finally:
            h_bf.remove()
        bf_ok = (
            bool(torch.isfinite(loss17.detach()))
            and dtype_seen.get('midpoint_logits') == str(torch.float32)
            and _tensor_grad_ok(aux_head.midpoint_branch.conv.weight.grad)
            and bool(all(
                p.grad is None or bool(torch.isfinite(p.grad).all())
                for p in model_mid.parameters()))
            and all(k in items17 for k in MIDPOINT_OPS)
        )
        chk.record('17_cuda_bf16_training_midpoint_math_fp32',
                   bf_ok,
                   {'loss': float(loss17.detach()),
                    'midpoint_logits_dtype': dtype_seen.get('midpoint_logits')})
    else:
        chk.record('17_cuda_bf16_training_midpoint_math_fp32', True,
                   {'skipped': 'no CUDA BF16'})

    # ------------------------------------------------------------------
    # 18. Strict checkpoint save/reload
    # ------------------------------------------------------------------
    model_mid.eval()
    with torch.no_grad():
        out_ref18 = model_mid(x_eval, is_train=False, gpu=device)[0]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'pair_midpoint.pth.tar')
        torch.save({'state_dict': model_mid.state_dict()}, path)
        loaded = torch.load(path, map_location='cpu')
    model_reload, _ = build_model(c_mid, seed=999)
    load_res = model_reload.load_state_dict(loaded['state_dict'], strict=True)
    model_reload.to(device).eval()
    with torch.no_grad():
        out_rel18 = model_reload(x_eval, is_train=False, gpu=device)[0]
    strict_ok = (
        not load_res.missing_keys and not load_res.unexpected_keys
        and tuple(out_rel18.shape) == (2, 11, 112, 112)
        and float((out_rel18 - out_ref18).abs().max()) == 0.0
        and isinstance(model_reload.heads[1], PairMidpointHead)
    )
    chk.record('18_checkpoint_strict_save_reload',
               strict_ok,
               {'max_diff': float((out_rel18 - out_ref18).abs().max())})

    # ------------------------------------------------------------------
    # 19. Eval forward never calls the midpoint Head
    # ------------------------------------------------------------------
    model_mid.eval()
    calls19 = [0]

    def _pre19(module, inputs):
        calls19[0] += 1

    handle19 = model_mid.heads[1].register_forward_pre_hook(_pre19)
    try:
        with torch.no_grad():
            out19 = model_mid(x_eval, is_train=False, gpu=device)
    finally:
        handle19.remove()
    eval_ok = (
        calls19[0] == 0
        and isinstance(out19, list) and len(out19) == 1
        and tuple(out19[0].shape) == (2, 11, 112, 112)
        and bool(torch.isfinite(out19[0]).all())
    )
    chk.record('19_eval_forward_midpoint_head_call_count_zero',
               eval_ok,
               {'head_calls': calls19[0],
                'output_shape': list(out19[0].shape)})

    # ------------------------------------------------------------------
    # 20. Eval forward calls no FFT
    # ------------------------------------------------------------------
    fft_calls = {'rfft2': 0, 'irfft2': 0}
    orig_rfft2 = torch.fft.rfft2
    orig_irfft2 = torch.fft.irfft2

    def _count_rfft2(*args, **kwargs):
        fft_calls['rfft2'] += 1
        return orig_rfft2(*args, **kwargs)

    def _count_irfft2(*args, **kwargs):
        fft_calls['irfft2'] += 1
        return orig_irfft2(*args, **kwargs)

    torch.fft.rfft2 = _count_rfft2
    torch.fft.irfft2 = _count_irfft2
    try:
        with torch.no_grad():
            out20 = model_mid(x_eval, is_train=False, gpu=device)[0]
    finally:
        torch.fft.rfft2 = orig_rfft2
        torch.fft.irfft2 = orig_irfft2
    no_fft_ok = (
        fft_calls['rfft2'] == 0 and fft_calls['irfft2'] == 0
        and tuple(out20.shape) == (2, 11, 112, 112)
    )
    chk.record('20_eval_forward_no_FFT_calls',
               no_fft_ok,
               {'fft_calls': fft_calls})

    # ------------------------------------------------------------------
    # 21/22/23. strip_training_only_heads deployment compatibility
    # ------------------------------------------------------------------
    strip_model, _ = build_model(c_mid, seed=777)
    strip_model.load_state_dict(model_mid.state_dict(), strict=True)
    strip_model.to(device).eval()
    with torch.no_grad():
        out_before21 = strip_model(x_eval, is_train=False, gpu=device)[0]
    strip_model.strip_training_only_heads()
    with torch.no_grad():
        out_after21 = strip_model(x_eval, is_train=False, gpu=device)[0]
    strip_ok = (
        strip_model.head_names == ['heatmap']
        and len(strip_model.heads) == 1
        and all(not getattr(h, 'training_only', False)
                for h in strip_model.heads)
        and tuple(out_after21.shape) == (2, 11, 112, 112)
        and float((out_after21 - out_before21).abs().max()) == 0.0
    )
    chk.record('21_strip_training_only_heads_keeps_eval_output',
               strip_ok,
               {'max_diff': float((out_after21 - out_before21).abs().max()),
                'head_names': strip_model.head_names})

    pair_fresh, _ = build_model(c_r, seed=888)
    load_res22 = pair_fresh.load_state_dict(
        strip_model.state_dict(), strict=True)
    pair_fresh.to(device).eval()
    with torch.no_grad():
        out_pair22 = pair_fresh(x_eval, is_train=False, gpu=device)[0]
    load22_ok = (
        not load_res22.missing_keys and not load_res22.unexpected_keys
        and tuple(out_pair22.shape) == (2, 11, 112, 112)
    )
    chk.record('22_stripped_state_dict_strict_loads_into_original_Pair_R',
               load22_ok,
               {'missing': list(load_res22.missing_keys),
                'unexpected': list(load_res22.unexpected_keys)})

    diff23 = float((out_pair22 - out_after21).abs().max())
    diff23_mid = float((out_pair22 - out_before21).abs().max())
    chk.record('23_stripped_output_equals_same_weight_Pair_R',
               diff23 == 0.0 and diff23_mid == 0.0,
               {'vs_stripped': diff23, 'vs_full_midpoint_model': diff23_mid})

    # ------------------------------------------------------------------
    # 24/25. Parameter increments and inference_total
    # ------------------------------------------------------------------
    counts_mid = parameter_counts(model_mid)
    counts_r = parameter_counts(model_r)
    aux_param_count = int(sum(p.numel() for p in aux_head.parameters()))
    delta_train = (counts_mid['params_training_total']
                   - counts_r['params_training_total'])
    params_ok = (
        counts_mid['params_training_total'] == TRAIN_TOTAL
        and counts_mid['params_inference_total'] == R_INFER
        and counts_mid['params_training_only'] == MIDPOINT_EXTRA
        and aux_param_count == MIDPOINT_EXTRA
        and delta_train == MIDPOINT_EXTRA
        and counts_r['params_training_total'] == R_INFER
        and counts_r['params_inference_total'] == R_INFER
        and counts_r['params_training_only'] == 0
    )
    chk.record('24_parameter_increment_exactly_2064',
               params_ok,
               {'train_total': counts_mid['params_training_total'],
                'train_only': counts_mid['params_training_only'],
                'aux_head_params': aux_param_count,
                'delta_train': delta_train})
    infer_ok = (
        counts_mid['params_inference_total']
        == counts_r['params_inference_total']
        == R_INFER
        and counts_mid['params_inference']['heads']
        == counts_r['params_inference']['heads']
        and counts_mid['params_inference']['backbone']
        == counts_r['params_inference']['backbone']
    )
    chk.record('25_parameter_counts_inference_total_equals_Pair_R',
               infer_ok,
               {'mid_inference': counts_mid['params_inference_total'],
                'pair_r_inference': counts_r['params_inference_total']})

    # ------------------------------------------------------------------
    # 26. Inference FLOPs equal Pair-R
    # ------------------------------------------------------------------
    model_mid.eval()
    model_r.eval()
    flops_mid = count_flops(model_mid, cfg_mid, device)
    flops_r = count_flops(model_r, c_r, device)
    flops_ok = (
        flops_mid is not None
        and flops_r == R_FLOPS
        and flops_mid == flops_r
        and flops_mid == R_FLOPS
    )
    chk.record('26_inference_FLOPs_equal_Pair_R',
               flops_ok,
               {'flops_midpoint': flops_mid,
                'flops_pair_r': flops_r,
                'expected': R_FLOPS})

    # ------------------------------------------------------------------
    # 27. Compatibility with verify_pair_r.py / verify_pair_transport.py
    # ------------------------------------------------------------------
    v_r_path = os.path.join(
        ROOT, 'src/tools/diagnostics/verify_pair_r.py')
    v_t_path = os.path.join(
        ROOT, 'src/tools/diagnostics/verify_pair_transport.py')
    counts_t = parameter_counts(model_t)
    compat_ok = (
        os.path.isfile(v_r_path) and os.path.isfile(v_t_path)
        and load_cfg(R_CFG).MODEL.HEAD.R_ENABLE is True
        and load_cfg(T_CFG).MODEL.HEAD.R_TRANSPORT_ENABLE is True
        and load_cfg(R_CFG).MODEL.HEAD.R_MIDPOINT_ONLY is False
        and load_cfg(T_CFG).MODEL.HEAD.R_MIDPOINT_ONLY is False
        and model_r.heads[0].midpoint_only is False
        and model_r.heads[0].midpoint_branch is None
        and head_t.transport_enable is True
        and isinstance(head_t.midpoint_branch, PairMidpointBranch)
        and hasattr(head_t, 'midpoint_branch')
        and parameter_counts(model_r)['params_inference_total'] == R_INFER
        and counts_t['params_inference_total'] == 22847643
        and counts_t['params_training_only'] == 0
    )
    chk.record('27_verify_pair_r_and_verify_pair_transport_compatible',
               compat_ok,
               {'verify_pair_r_exists': os.path.isfile(v_r_path),
                'verify_pair_transport_exists': os.path.isfile(v_t_path),
                'pair_r_inference': counts_r['params_inference_total'],
                'transport_inference': counts_t['params_inference_total']})

    # ------------------------------------------------------------------
    # Extra: TensorBoard tags and exporter parse midpoint scalars
    # ------------------------------------------------------------------
    from train import TB_KEY_TAGS
    from tools.export_tensorboard import KEY_TAGS, parse_log
    tags_ok = (
        TB_KEY_TAGS == KEY_TAGS
        and all(f'train/{k}' in TB_KEY_TAGS and f'train/{k}' in KEY_TAGS
                for k in MIDPOINT_OPS)
        and all(f'train/{k}' in TB_KEY_TAGS for k in
                ('r_main', 'r_pair', 'r_assign', 'r_valid_pairs'))
    )
    with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False) as f:
        f.write('Epoch    1/30 train summary | batches 1499 | 350.0 ms/batch | '
                'hmap 1.23e+00 | ' + ' | '.join(
                    f'{k} 1.0e+00' for k in (
                        'r_main', 'r_pair', 'r_assign', 'r_valid_pairs')
                    + MIDPOINT_OPS) + '\n')
        f.write('Validation    1/30 summary | heat_eR 2.50e+00 deg | '
                'final_pose 6.00e-02\n')
        logname = f.name
    rows = parse_log(logname)
    os.unlink(logname)
    parse_ok = (
        len(rows) == 1
        and all(f'train_{k}' in rows[0]
                for k in ('r_main', 'r_pair', 'r_assign') + MIDPOINT_OPS)
    )
    chk.record('28_tb_tags_exporter_include_pair_midpoint_scalars',
               tags_ok and parse_ok,
               {'tags_equal': TB_KEY_TAGS == KEY_TAGS,
                'parsed': sorted(rows[0]) if rows else []})

    summary = {
        'all_passed': bool(chk.ok),
        'n_checks': len(chk.results),
        'passed': sum(1 for r in chk.results.values() if r['pass']),
        'device': str(device),
        'exp_name': EXP_NAME,
        'params_training_total': counts_mid['params_training_total'],
        'params_inference_total': counts_mid['params_inference_total'],
        'params_training_only': counts_mid['params_training_only'],
        'params_midpoint_branch': aux_param_count,
        'flops': flops_mid,
        'flops_pair_r': flops_r,
        'checks': chk.results,
    }
    return summary


def _all_equal(parts_r, parts_m, keys):
    return all(torch.equal(parts_r[k], parts_m[k]) for k in keys)


def branch_ok_shape(branch_new, branch_t):
    return (branch_new.conv.in_channels == branch_t.conv.in_channels == 128
            and branch_new.conv.out_channels == branch_t.conv.out_channels == 16
            and branch_new.conv.kernel_size == branch_t.conv.kernel_size == (1, 1)
            and branch_new.conv.bias is not None
            and branch_t.conv.bias is not None)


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
