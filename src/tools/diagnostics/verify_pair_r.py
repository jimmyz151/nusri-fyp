"""No-training verification for the pair-R head (zznet-S-pair-r).

Covers config parsing/rejection, geometry, head/model construction, artificial
head-level and full-model inputs (B=1 and B>1), training and inference paths,
gradient routing and detach semantics, ideal reconstruction/swap/overlap
identities, edge cases (out-of-frame tails, empty pools, all-negative
attachments, extreme logits), BF16 autocast, weight save/reload, R-off D2-B
compatibility, FLOPs/operator counting, pose diagnostic fields and the offline
paired-result analyzer.  Uses only synthetic tensors and repository assets; it
never reads /opt/data/private/SPEED+ images, masks, styles or labels.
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
import time
from types import SimpleNamespace

import numpy as np
import torch

import _init_paths
from config import cfg, update_config
from dataset.target_generators import HeatmapGenerator
from engine.inference import _pose_diagnostics
from nets import build_spnv2
from nets.build import _BASELINE_TARGETS, _RESEARCH_TARGETS
from nets.heads import HEADS, ViTPoseHead, ViTPosePairRHead, build_head
from nets.heads.vitpose_pair_r import (
    ATTACHMENT_INDICES,
    GROUPED_ORDER,
    PAIR_I,
    PAIR_J,
    R_CONTEXT_DIM,
    pool_attachment_features,
    reconstruct_heatmaps,
)
from nets.loss import LossHeatmapMSE
from utils.cost import count_flops, parameter_counts
from utils.utils import load_tango_3d_keypoints
from tools.diagnostics import analyze_pair_r as APR

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
PAIR_CFG = 'configs/active/zznet-S-pair-r.yaml'
D2B_CFG = 'configs/active/zznet-S-d2b-surface-exposure.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
MIDGEOM_CFG = 'configs/active/zznet-S-midgeom-camera.yaml'
D2B_CKPT = ('checkpoints/zznet-S_baseline_v1.9_d2b_261217_seed2025/'
            'model_final.pth.tar')
R_OPS = ('r_main', 'r_pair', 'r_assign', 'r_pair_weighted',
         'r_assign_weighted', 'r_valid_pairs', 'r_empty_pool_ratio',
         'r_assign_entropy')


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
        if hasattr(value, 'keys') and not isinstance(value, dict):
            out.update(flatten_cfg(value, name))
        elif isinstance(value, dict):
            out.update(flatten_cfg(value, name))
        else:
            out[name] = value
    return out


def make_hm_gen(c):
    out = [int(s / int(c.DATASET.OUTPUT_SIZE[0])) for s in c.DATASET.INPUT_SIZE]
    return HeatmapGenerator(
        out, int(c.DATASET.NUM_KEYPOINTS), float(c.DATASET.SIGMA),
        udp=bool(c.DATASET.UDP), input_size=list(c.DATASET.INPUT_SIZE),
        reflect_roi=bool(c.DATASET.ROI.REFLECT_KEYPOINTS))


def make_targets(c, hm_gen, keypoints):
    """keypoints: [B,11,2] numpy/tensor -> (heatmap [B,11,H,W], p [B,11,2])."""
    pts = np.asarray(keypoints, dtype=np.float32)
    hms = []
    for b in range(pts.shape[0]):
        hms.append(hm_gen(pts[b]).astype(np.float32))
    return torch.from_numpy(np.stack(hms, axis=0)), torch.from_numpy(pts)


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


def _clone_with_r(head, **kw):
    h = copy.deepcopy(head)
    for k, v in kw.items():
        setattr(h, k, v)
    return h


def build_checks(device):
    results = {'checks': {}, 'device': str(device), 'coverage': {}}
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)

    # ------------------------------------------------------------------
    # 1. Config parsing, fairness and rejection
    # ------------------------------------------------------------------
    c_r = load_cfg(PAIR_CFG)
    c_d2b = load_cfg(D2B_CFG)
    c_base = load_cfg(BASE_CFG)
    c_mg = load_cfg(MIDGEOM_CFG)
    fr, fd, fb = flatten_cfg(c_r), flatten_cfg(c_d2b), flatten_cfg(c_base)

    core_ok = (
        c_r.MODE == 'research' and c_r.SEED == 2025
        and c_r.EXP_NAME == 'zznet-S_baseline_v3_pair_r_261222_seed2025'
        and c_r.MODEL.HEAD.R_ENABLE is True
        and float(c_r.MODEL.HEAD.R_PAIR_WEIGHT) == 0.10
        and float(c_r.MODEL.HEAD.R_ASSIGN_WEIGHT) == 0.25
        and int(c_r.MODEL.HEAD.R_CONTEXT_DIM) == 32
        and c_r.MODEL.HEAD.NAMES == ['heatmap']
        and c_r.MODEL.HEAD.LOSS_HEADS == ['heatmap']
        and c_r.MODEL.HEAD.LOSS_FACTORS == [1.0]
        and c_r.MODEL.HEAD.LOSS_NUMS == [1]
        and c_r.MODEL.HEAD.HEATMAP_ARCH == 'vitpose'
        and c_r.MODEL.HEAD.HEATMAP_FUSE == 'none'
        and c_r.MODEL.HEAD.HEATMAP_LOSS == 'mse'
        and float(c_r.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT) == 1.0
        and c_r.MODEL.NECK.NAME == 'none'
        and c_r.TEST.HEAD == ['heatmap']
        and c_r.TEST.POSE_PROTOCOL == 'spnv3'
        and c_r.DATASET.INPUT_SIZE == [448, 448]
        and c_r.DATASET.NUM_KEYPOINTS == 11
        and c_r.DATASET.SIGMA == 2 and c_r.DATASET.UDP is True
        and c_r.DATASET.ROI.REFLECT_KEYPOINTS is False
        and c_r.TRAIN.END_EPOCH == 30 and c_r.TRAIN.IMAGES_PER_GPU == 32
        and c_r.TRAIN.OPTIMIZER == 'AdamW'
        and c_r.TRAIN.SCHEDULER == 'cosine'
        and c_r.TRAIN.WARMUP_EPOCHS == 1
        and c_r.TRAIN.AMP_DTYPE == 'bf16'
        and c_r.TRAIN.CLIP_GRAD_NORM == 1.0
        and c_r.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP is True
        and c_r.AUGMENT.DEEPAUGMENT.SHIFT_ONLY is False
        and c_r.LOCAL_EXPOSURE.ENABLE is True
        and c_r.LOCAL_EXPOSURE.REGION == 'surface'
        and float(c_r.LOCAL_EXPOSURE.PROB) == 0.3
        and c_r.MIDDLE_SUPERVISION.ENABLE is False
        and c_r.MIDDLE_SUPERVISION.GRAD_PROJECTION is False
        and c_r.CONSISTENCY.ENABLE is False
        and c_r.DISTILL.ENABLE is False
        and c_r.ODR.MIN_ENTROPY is False
        and c_r.TEST.ENSEMBLE_MODELS == []
        and c_r.TEST.PROBE_ENABLE is False
    )
    record('config_pair_r_recipe_fields', core_ok,
           {'exp_name': c_r.EXP_NAME})

    # Fair to D2-B except declared changes.
    changed = sorted(k for k in set(fr) | set(fd) if fr.get(k) != fd.get(k))
    allowed = {
        'MODE', 'EXP_NAME', 'MODEL.HEAD.HEATMAP_LOSS',
        'MODEL.HEAD.HEATMAP_FUSE', 'MODEL.HEAD.R_ENABLE',
        'MODEL.HEAD.R_PAIR_WEIGHT', 'MODEL.HEAD.R_ASSIGN_WEIGHT',
        'MODEL.HEAD.R_CONTEXT_DIM', 'MIDDLE_SUPERVISION.ENABLE',
        'MIDDLE_SUPERVISION.GRAD_PROJECTION', 'TEST.PAIR_DIAGNOSTIC',
        # MIDDLE_SUPERVISION entries are inherited defaults in effective config
    }
    # Only keys whose effective values differ are listed; ignore added
    # MIDDLE_SUPERVISION defaults equal to the old defaults? flatten includes
    # defaults on both sides, so compare only keys present in both OR changed.
    changed = sorted(k for k in set(fr) | set(fd)
                     if k in fr and k in fd and fr.get(k) != fd.get(k))
    record('config_pair_r_vs_d2b_only_declared_diffs',
           set(changed) <= allowed, {'changed': changed})

    rejected = {}
    cases = {
        'baseline_mode': ['MODE', 'baseline'],
        'pair_negative': ['MODEL.HEAD.R_PAIR_WEIGHT', '-0.1'],
        'assign_negative': ['MODEL.HEAD.R_ASSIGN_WEIGHT', '-0.01'],
        'context_dim16': ['MODEL.HEAD.R_CONTEXT_DIM', '16'],
        'stack_middle': ['MIDDLE_SUPERVISION.ENABLE', 'True'],
        'stack_consistency': ['CONSISTENCY.ENABLE', 'True'],
        'stack_distill': ['DISTILL.ENABLE', 'True'],
        'stack_fuse': ['MODEL.HEAD.HEATMAP_FUSE', 'mdfuse'],
        'stack_neck': ['MODEL.NECK.NAME', 'conv'],
        'bad_loss': ['MODEL.HEAD.HEATMAP_LOSS', 'mse_kd'],
        'stack_q_loss': ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q'],
        'bad_attachment': ['MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT', '2.0'],
        'pretrain_file': ['MODEL.PRETRAIN_FILE', 'checkpoints/x.pth.tar'],
        'freeze_backbone': ['TRAIN.FREEZE_BACKBONE', 'True'],
        'bad_roi_reflect': ['DATASET.ROI.REFLECT_KEYPOINTS', 'True'],
        'non_spnv3': ['TEST.POSE_PROTOCOL', 'spnv2'],
        'ransac_on': ['TEST.PNP_RANSAC', 'True'],
        'probe_on': ['TEST.PROBE_ENABLE', 'True'],
    }
    for label, opts in cases.items():
        try:
            load_cfg(PAIR_CFG, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    try:
        load_cfg(PAIR_CFG, ['MODEL.HEAD.R_PAIR_WEIGHT', 'nan'])
        rejected['pair_nan'] = False
    except Exception:
        rejected['pair_nan'] = True
    record('config_pair_r_rejects_invalid_and_stacked', all(rejected.values()),
           rejected)

    old_ok = (c_base.MODE == 'baseline' and c_d2b.MODE == 'baseline'
              and c_base.MODEL.HEAD.R_ENABLE is False
              and c_d2b.MODEL.HEAD.R_ENABLE is False
              and c_mg.MODE == 'research'
              and c_mg.MODEL.HEAD.R_ENABLE is False
              and c_mg.MIDDLE_SUPERVISION.ENABLE is True)
    record('config_historical_configs_still_validate', old_ok,
           {'baseline': c_base.MODE, 'd2b': c_d2b.MODE,
            'midgeom': c_mg.MODE})

    # ------------------------------------------------------------------
    # 2. Geometry and channel ordering
    # ------------------------------------------------------------------
    xyz = load_tango_3d_keypoints(_abs(c_base.DATASET.KEYPOINTS)).astype(np.float64)
    indices = PAIR_I + PAIR_J + ATTACHMENT_INDICES
    center = xyz[:8].mean(axis=0)
    R_pi = np.diag([-1.0, -1.0, 1.0])
    rot = (xyz - center) @ R_pi.T + center
    residuals = []
    for i, j in zip(PAIR_I, PAIR_J):
        residuals.append(float(np.linalg.norm(rot[i] - xyz[j])))
        residuals.append(float(np.linalg.norm(rot[j] - xyz[i])))
    geom_ok = (xyz.shape == (11, 3) and len(set(indices)) == 11
               and sorted(indices) == list(range(11))
               and sorted(GROUPED_ORDER) == list(range(11))
               and max(abs(x - 0.020) for x in residuals) < 1e-5)
    record('geometry_pairs_pi_z_residual_0p020m', geom_ok,
           {'residuals_m': residuals, 'max_err': max(abs(x - 0.020)
                                                    for x in residuals)})

    torch.manual_seed(3)
    S = torch.randn(2, 4, 8, 8)
    P = torch.rand(2, 4, 8, 8)
    A = torch.randn(2, 3, 8, 8)
    H = reconstruct_heatmaps(S, P, A)
    order_ok = (
        torch.allclose(H[:, list(PAIR_I)], S * P, atol=1e-7)
        and torch.allclose(H[:, list(PAIR_J)], S * (1 - P), atol=1e-7)
        and torch.equal(H[:, list(ATTACHMENT_INDICES)], A)
        and torch.allclose(H[:, list(PAIR_I)] + H[:, list(PAIR_J)], S, atol=1e-7)
    )
    record('channel_reconstruction_and_order', order_ok)

    # ------------------------------------------------------------------
    # 3. Ideal reconstruction, overlap, swap identities
    # ------------------------------------------------------------------
    hm_gen = make_hm_gen(c_r)
    pts_ideal = np.array([
        [0.20, 0.25], [0.50, 0.50], [0.30, 0.30], [0.503, 0.502],
        [0.70, 0.30], [0.80, 0.75], [0.70, 0.30], [0.65, 0.80],
        [0.15, 0.80], [0.40, 0.15], [0.90, 0.50],
    ], dtype=np.float32)
    G1, _ = make_targets(c_r, hm_gen, pts_ideal[None])
    G = torch.cat([G1, G1], dim=0)  # B=2 ideal check
    Gi = G.index_select(1, torch.tensor(PAIR_I))
    Gj = G.index_select(1, torch.tensor(PAIR_J))
    T = Gi + Gj
    P_ideal = torch.where(T > 0, Gi / torch.clamp(T, min=1e-30),
                          torch.full_like(T, 0.5))
    A_ideal = G.index_select(1, torch.tensor(ATTACHMENT_INDICES))
    H_ideal = reconstruct_heatmaps(T, P_ideal, A_ideal)
    ideal_err = float((H_ideal - G).abs().max())
    sum_body_err = float((H_ideal[:, list(PAIR_I)] + H_ideal[:, list(PAIR_J)]
                          - T).abs().max())
    att_err = float((H_ideal[:, list(ATTACHMENT_INDICES)] - A_ideal).abs().max())
    # Finite-logit path: p=G_i/T at T>0, P=0.5 at T=0 (D=0); p=0/1 -> D=+-100.
    D_ideal = torch.zeros_like(T)
    pos = T > 0
    ratio = torch.where(pos, Gi / torch.clamp(T, min=1e-30),
                        torch.full_like(T, 0.5))
    logit = torch.zeros_like(T)
    interior = pos & (ratio > 0) & (ratio < 1)
    logit = torch.where(interior,
                        torch.log(torch.clamp(ratio, min=1e-30)
                                  / torch.clamp(1 - ratio, min=1e-30)),
                        logit)
    logit = torch.where(pos & (ratio <= 0), torch.full_like(T, -100.0), logit)
    logit = torch.where(pos & (ratio >= 1), torch.full_like(T, 100.0), logit)
    D_ideal = torch.where(pos, logit, torch.zeros_like(T))
    H_sig = reconstruct_heatmaps(T, torch.sigmoid(D_ideal), A_ideal)
    sig_err = float((H_sig - G).abs().max())
    record('ideal_reconstruction_all_channels_lt_1e-6',
           ideal_err < 1e-6 and sig_err < 1e-6 and sum_body_err < 1e-6
           and att_err == 0.0 and float(T.max()) > 1.5 and float(T.max()) <= 2.0 + 1e-6,
           {'max_err_direct': ideal_err, 'max_err_sigmoid': sig_err,
            'hi+hj_s_err': sum_body_err, 'attachment_err': att_err,
            'near_overlap_G_sum': float(T[0, 1].sum()),
            'exact_overlap_T_equals_2Gi':
                bool(torch.allclose(T[0, 2], 2 * Gi[0, 2], atol=1e-6)),
            'T_max': float(T.max())})

    # Overlap optimum P=0.5 and CE = ln2.
    head0 = build_head('heatmap', 384, c_r, 0)
    G_overlap = G1.clone()
    # Set all pairs to identical Gi=Gj=some positive map to check ln2 for all.
    base_map = torch.clamp(G1[0, 0], min=1e-12)
    G_overlap.zero_()
    for i, j in zip(PAIR_I, PAIR_J):
        G_overlap[0, i] = base_map
        G_overlap[0, j] = base_map
    p_inside = torch.full((1, 11, 2), 0.5)
    H_ov = torch.zeros(1, 11, 112, 112)
    parts_ov = {
        'H': H_ov, 'S': torch.zeros(1, 4, 112, 112),
        'D': torch.zeros(1, 4, 112, 112), 'A': torch.zeros(1, 3, 112, 112),
        'nonempty': torch.ones(1, 3, dtype=torch.bool),
    }
    _, items_ov = head0._training_loss(parts_ov, G_overlap, p_inside)
    ln2 = math.log(2.0)
    # D=+-1 must raise the assignment loss above ln2.
    parts_ov_pos = dict(parts_ov, D=torch.ones_like(parts_ov['D']))
    _, items_pos = head0._training_loss(parts_ov_pos, G_overlap, p_inside)
    gradD = torch.zeros(1, 4, 112, 112, requires_grad=True)
    parts_grad = dict(parts_ov, D=gradD)
    # D directly in part is leaf; l_assign is computed from it.
    loss_g, _ = head0._training_loss(parts_grad, G_overlap, p_inside)
    ga = torch.autograd.grad(loss_g, gradD, retain_graph=True,
                             allow_unused=True)[0]
    record('exact_overlap_optimum_p_half_ce_ln2',
           abs(float(items_ov['r_assign']) - ln2) < 1e-5
           and float(items_pos['r_assign']) > ln2 + 1e-3
           and (ga is None or float(ga.abs().max()) < 1e-4),
           {'assign_at_D0': float(items_ov['r_assign']),
            'ln2': ln2, 'assign_at_D1': float(items_pos['r_assign']),
            'grad_D_at_0_max': None if ga is None else float(ga.abs().max())})

    # Swap one pair labels and negate D: only that pair output swaps; loss same.
    torch.manual_seed(11)
    Ss = torch.randn(2, 4, 16, 16)
    Ds = torch.randn(2, 4, 16, 16) * 0.7
    As = torch.randn(2, 3, 16, 16)
    Hs = reconstruct_heatmaps(Ss, torch.sigmoid(Ds), As)
    k = 1
    Ds_swap = Ds.clone()
    Ds_swap[:, k] = -Ds_swap[:, k]
    Hs_swap = reconstruct_heatmaps(Ss, torch.sigmoid(Ds_swap), As)
    i_k, j_k = PAIR_I[k], PAIR_J[k]
    swap_out_ok = (
        torch.allclose(Hs_swap[:, i_k], Hs[:, j_k], atol=1e-6)
        and torch.allclose(Hs_swap[:, j_k], Hs[:, i_k], atol=1e-6)
        and all(torch.equal(Hs_swap[:, c], Hs[:, c])
                for c in range(11) if c not in (i_k, j_k))
    )
    # Assignment loss invariance under label swap + D negation.
    p_swap = torch.full((2, 11, 2), 0.5)
    Gs = torch.randn(2, 11, 16, 16).abs() + 0.01
    Gs_swap = Gs.clone()
    Gs_swap[:, i_k], Gs_swap[:, j_k] = Gs[:, j_k].clone(), Gs[:, i_k].clone()
    parts_s = {
        'H': Hs, 'S': Ss, 'D': Ds, 'A': As,
        'nonempty': torch.ones(2, 3, dtype=torch.bool),
    }
    parts_ss = {
        'H': Hs_swap, 'S': Ss, 'D': Ds_swap, 'A': As,
        'nonempty': torch.ones(2, 3, dtype=torch.bool),
    }
    _, it_s = head0._training_loss(parts_s, Gs, p_swap)
    _, it_ss = head0._training_loss(parts_ss, Gs_swap, p_swap)
    assign_same = abs(float(it_s['r_assign']) - float(it_ss['r_assign'])) < 1e-5
    record('swap_one_pair_and_negate_D_swaps_only_that_pair_loss_invariant',
           swap_out_ok and assign_same,
           {'swap_outputs_ok': swap_out_ok,
            'assign_before': float(it_s['r_assign']),
            'assign_after_swap': float(it_ss['r_assign'])})

    # ------------------------------------------------------------------
    # 4. Head construction / params / initialization / RNG
    # ------------------------------------------------------------------
    c_r_off = load_cfg(PAIR_CFG, ['MODEL.HEAD.R_ENABLE', 'False'])
    head_r = build_head('heatmap', 384, c_r, 0)
    head_base = build_head('heatmap', 384, c_r_off, 0)
    new_param_names = ('context_norm', 'context_fc1', 'context_fc2', 'local_proj')
    new_params = int(sum(p.numel() for n, p in head_r.named_parameters()
                         if n.split('.')[0] in new_param_names))
    head_ok = (
        isinstance(head_r, ViTPosePairRHead)
        and isinstance(head_base, ViTPoseHead)
        and not isinstance(head_base, ViTPosePairRHead)
        and HEADS['heatmap'] is build_head.__globals__['make_heatmap_head']
        and new_params == 120576
        and int(sum(p.numel() for p in head_r.parameters()))
        - int(sum(p.numel() for p in head_base.parameters())) == 120576
        and head_r.head.weight.shape == head_base.head.weight.shape
        and head_r.head.weight.shape == (11, 128, 1, 1)
        and head_r.local_proj.bias is None
        and head_r.context_fc1.bias is not None
        and head_r.context_fc2.bias is not None
    )
    # Same seed: common modules match baseline head and RNG state preserved.
    torch.manual_seed(77)
    hb = ViTPoseHead(384, 11, mid_channels=128, act='gelu',
                     deconv_kernel=4, deconv_bias=False, init='vitpose')
    rng_after_base = torch.random.get_rng_state()
    torch.manual_seed(77)
    hr = ViTPosePairRHead(384, 11, mid_channels=128, act='gelu',
                          deconv_kernel=4, deconv_bias=False, init='vitpose',
                          pair_weight=0.10, assign_weight=0.25, context_dim=32)
    rng_after_r = torch.random.get_rng_state()
    same_common = all(torch.equal(getattr(hb, n).weight,
                                  getattr(hr, n).weight)
                      for n in ('deconv1', 'deconv2', 'head'))
    init_ok = (
        same_common and torch.equal(rng_after_base, rng_after_r)
        and torch.equal(hr.context_norm.weight,
                        torch.ones(768)) and torch.equal(hr.context_norm.bias,
                                                        torch.zeros(768))
        and torch.equal(hr.context_fc1.bias, torch.zeros(128))
        and torch.equal(hr.context_fc2.bias, torch.zeros(128))
        and float(hr.local_proj.weight.detach().std()) > 0
        and abs(float(hr.local_proj.weight.detach().mean())) < 0.05
    )
    record('head_factory_params_120576_init_and_rng_preserved',
           head_ok and init_ok,
           {'new_params': new_params,
            'head_total': int(sum(p.numel() for p in head_r.parameters())),
            'common_init_same': same_common,
            'rng_preserved': bool(torch.equal(rng_after_base, rng_after_r))})

    # ------------------------------------------------------------------
    # 5. Head-level forward, reconstruction, FC32 paths, B=1/B>1
    # ------------------------------------------------------------------
    torch.manual_seed(21)
    feats1 = torch.randn(1, 384, 28, 28, device=device)
    feats2 = torch.randn(2, 384, 28, 28, device=device)
    head_dev = copy.deepcopy(head0).to(device).eval()
    # Non-degenerate predicted attachments for pooling checks.
    with torch.no_grad():
        head_dev.head.bias[8:11] = 0.5
    with torch.no_grad():
        out1 = head_dev([feats1])
        out2 = head_dev([feats2])
        parts2 = head_dev._forward_parts([feats2])
    head_shapes = (tuple(out1.shape) == (1, 11, 112, 112)
                   and tuple(out2.shape) == (2, 11, 112, 112)
                   and out2.dtype == torch.float32)
    # Manual check of context input order, U, D formula, P, H.
    with torch.no_grad():
        F32 = parts2['F']
        A32 = parts2['A']
        pooled_ref, nonempty_ref = pool_attachment_features(F32, A32)
        V32 = parts2['V']
        ctx_in = torch.cat([
            V32.mean(dim=(2, 3)),
            pooled_ref.reshape(2, 3 * 128),
        ], dim=1)
        expected_U = head_dev.context_fc2(
            head_dev.context_act(head_dev.context_fc1(
                head_dev.context_norm(ctx_in)))).reshape(2, 4, 32)
        expected_dyn = torch.einsum('bkc,bchw->bkhw',
                                    expected_U, parts2['Z']) / math.sqrt(32.0)
        expected_D = parts2['D0'] + expected_dyn
        expected_H = reconstruct_heatmaps(
            parts2['S'], torch.sigmoid(expected_D), parts2['A'])
        formula_err = max(
            float((parts2['U'] - expected_U).abs().max()),
            float((parts2['D'] - expected_D).abs().max()),
            float((parts2['H'] - expected_H).abs().max()),
        )
        # U[0] must depend on mean(V) + pooled in order 8,9,10.
        ctx_ok = (tuple(parts2['U'].shape) == (2, 4, 32)
                  and tuple(parts2['Z'].shape) == (2, 32, 112, 112)
                  and torch.allclose(parts2['P'], torch.sigmoid(parts2['D']),
                                     atol=1e-6)
                  and torch.equal(nonempty_ref, parts2['nonempty'])
                  and formula_err < 1e-5)
    # FP32 critical paths even under BF16 autocast later; here verify dtype.
    dtype_ok = all(parts2[k].dtype == torch.float32
                   for k in ('V', 'F', 'S', 'D0', 'A', 'Z', 'pooled', 'U',
                             'D', 'P', 'H'))
    record('head_forward_B1_B2_shapes_formula_fp32',
           head_shapes and ctx_ok and dtype_ok,
           {'shapes': [list(out1.shape), list(out2.shape)],
            'formula_max_err': formula_err})

    # Pooling order and detach test.
    torch.manual_seed(5)
    Fp = torch.randn(2, 128, 8, 8, requires_grad=True)
    Ap_raw = torch.randn(2, 3, 8, 8)
    Ap = Ap_raw.clone().requires_grad_(True)
    pooled, nonempty = pool_attachment_features(Fp, Ap)
    manual = []
    for a in range(3):
        w = torch.relu(Ap_raw[:, a]) ** 2
        w = w / torch.clamp(w.sum(dim=(1, 2), keepdim=True), min=1e-6)
        manual.append((Fp * w.unsqueeze(1)).sum(dim=(2, 3)))
    manual = torch.stack(manual, dim=1)
    pool_order_err = float((pooled - manual).detach().abs().max())
    grad_F, grad_A = torch.autograd.grad(
        pooled.sum(), [Fp, Ap], allow_unused=True, retain_graph=False)
    pool_detach_ok = (grad_F is not None and torch.isfinite(grad_F).all()
                      and float(grad_F.abs().max()) > 0
                      and (grad_A is None or float(grad_A.abs().max()) == 0.0))
    # All-negative attachments -> zero pooled vector and empty mask.
    Fn = torch.randn(2, 128, 8, 8, requires_grad=True)
    An = (-torch.rand(2, 3, 8, 8) - 0.1).requires_grad_(True)
    pooled_n, nonempty_n = pool_attachment_features(Fn, An)
    allneg_ok = (float(pooled_n.detach().abs().max()) == 0.0
                 and bool((~nonempty_n).all())
                 and bool(torch.equal(pooled_n,
                                      torch.zeros_like(pooled_n))))
    record('pooling_order_detach_and_all_negative_zero',
           pool_order_err < 1e-6 and pool_detach_ok and allneg_ok,
           {'order_err': pool_order_err,
            'F_grad_nonzero': float(grad_F.abs().max()) if grad_F is not None else None,
            'A_grad_from_pool': None if grad_A is None else float(grad_A.abs().max())})

    # ------------------------------------------------------------------
    # 6. Loss identities, v definition, edge cases, gradients
    # ------------------------------------------------------------------
    # Use custom parts with valid head loss for formula checks.
    torch.manual_seed(31)
    B = 2
    S_c = torch.randn(B, 4, 112, 112)
    D_c = torch.randn(B, 4, 112, 112) * 0.5
    A_c = torch.randn(B, 3, 112, 112)
    H_c = reconstruct_heatmaps(S_c, torch.sigmoid(D_c), A_c)
    parts_c = {
        'H': H_c, 'S': S_c, 'D': D_c, 'A': A_c,
        'nonempty': torch.ones(B, 3, dtype=torch.bool),
    }
    pts_c = pts_ideal[None].repeat(B, 0)
    G_c, p_c = make_targets(c_r, hm_gen, pts_c)
    loss_c, items_c = head0._training_loss(parts_c, G_c, p_c)
    Gi = G_c.index_select(1, torch.tensor(PAIR_I))
    Gj = G_c.index_select(1, torch.tensor(PAIR_J))
    T_c = Gi + Gj
    l_main_ref = LossHeatmapMSE()(H_c, G_c)
    l_pair_ref = (S_c - T_c).square().sum(dim=(2, 3)).mean()
    ell_num = (Gi * torch.nn.functional.softplus(-D_c)
               + Gj * torch.nn.functional.softplus(D_c)).sum(dim=(2, 3))
    ell = ell_num / torch.clamp(T_c.sum(dim=(2, 3)), min=1e-6)
    in_b = ((p_c[..., 0] >= 0) & (p_c[..., 0] <= 1)
            & (p_c[..., 1] >= 0) & (p_c[..., 1] <= 1))
    v_ref = in_b & (G_c.sum(dim=(2, 3)) > 0)
    valid_ref = v_ref[:, list(PAIR_I)] & v_ref[:, list(PAIR_J)]
    valid_f = valid_ref.float()
    l_assign_ref = ((ell * valid_f).sum(dim=1)
                    / torch.clamp(valid_f.sum(dim=1), min=1.0)).mean()
    total_ref = (l_main_ref + head0.pair_weight * l_pair_ref
                 + head0.assign_weight * l_assign_ref)
    def _close(a, b):
        return abs(a - b) <= 1e-4 * max(1.0, abs(b))
    formula_ok = (
        _close(float(items_c['hmap']), float(total_ref.detach()))
        and _close(float(items_c['r_main']), float(l_main_ref.detach()))
        and _close(float(items_c['r_pair']), float(l_pair_ref.detach()))
        and _close(float(items_c['r_assign']), float(l_assign_ref.detach()))
        and _close(float(items_c['r_pair_weighted']),
                   head0.pair_weight * float(l_pair_ref))
        and _close(float(items_c['r_assign_weighted']),
                   head0.assign_weight * float(l_assign_ref))
        and abs(float(items_c['r_valid_pairs'])
                - float(valid_f.sum(dim=1).mean())) < 1e-6
        and all(k in items_c for k in R_OPS)
        and all(not torch.is_tensor(v) or not v.requires_grad
                for v in items_c.values())
        and head0.last_loss_terms is None
    )
    record('loss_formulas_total_scalars_detached', formula_ok,
           {'total': float(items_c['hmap']),
            'r_main': float(items_c['r_main']),
            'r_pair': float(items_c['r_pair']),
            'r_assign': float(items_c['r_assign']),
            'r_valid_pairs': float(items_c['r_valid_pairs'])})

    # v definition: coordinate bounds + positive G energy; main/pair unchanged.
    pts_oob = p_c.clone()
    # Make pair 0 j-point outside [0,1] while keeping a nonzero Gaussian tail.
    pts_oob[:, PAIR_J[0], 0] = 1.05
    G_oob, _ = make_targets(c_r, hm_gen, pts_oob.numpy())
    # Keep body channels identical to G_c except the moved point: pair 0 j tail
    # is nonzero; verify v false by coords though energy > 0.
    tail_energy = float(G_oob[:, PAIR_J[0]].sum(dim=(1, 2)).min())
    _, it_oob = head0._training_loss(parts_c, G_oob, pts_oob)
    # A point with coordinates inside but zero GT energy is invalid.
    pts_zero = p_c.clone()
    G_oob2 = G_oob.clone()
    G_oob2[:, PAIR_I[1]] = 0.0  # keep p inside but G energy 0 -> invalid
    _, it_zero = head0._training_loss(parts_c, G_oob2, pts_zero)
    # Main loss must not depend on p/v: same G and H with different p.
    _, it_p1 = head0._training_loss(parts_c, G_c, torch.full_like(p_c, 0.5))
    _, it_p2 = head0._training_loss(parts_c, G_c, torch.full_like(p_c, 2.0))
    v_ok = (
        tail_energy > 0
        and abs(float(it_oob['r_valid_pairs']) - 3.0) < 1e-6
        and abs(float(it_zero['r_valid_pairs']) - 3.0) < 1e-6
        and abs(float(it_p1['r_main']) - float(it_p2['r_main'])) < 1e-7
        and abs(float(it_p1['r_pair']) - float(it_p2['r_pair'])) < 1e-7
    )
    record('validity_v_bounds_energy_and_main_unmodified', v_ok,
           {'oob_tail_energy': tail_energy,
            'valid_pairs_oob': float(it_oob['r_valid_pairs']),
            'valid_pairs_zero_energy': float(it_zero['r_valid_pairs']),
            'main_diff_p': abs(float(it_p1['r_main']) - float(it_p2['r_main']))})

    # Both ends out of frame, whole image no valid pair, all-negative pool,
    # extreme logits +/-100; forward/backward finite.
    pts_empty = np.full((2, 11, 2), 1.02, dtype=np.float32)
    G_empty, p_empty = make_targets(c_r, hm_gen, pts_empty)
    S_e = S_c.detach().clone().requires_grad_(True)
    D_e = D_c.detach().clone().requires_grad_(True)
    A_e = (-A_c.detach().abs() - 0.1).requires_grad_(True)
    H_e = reconstruct_heatmaps(S_e, torch.sigmoid(D_e), A_e)
    parts_empty = {
        'H': H_e, 'S': S_e, 'D': D_e, 'A': A_e,
        'nonempty': torch.zeros(B, 3, dtype=torch.bool),
    }
    loss_empty, it_empty = head0._training_loss(parts_empty, G_empty, p_empty)
    loss_empty.backward()
    # Both-out tail pair loss must still equal the spatial-sum formula.
    T_empty = (G_empty.index_select(1, torch.tensor(PAIR_I))
               + G_empty.index_select(1, torch.tensor(PAIR_J)))
    l_pair_empty_ref = (S_e - T_empty).square().sum(dim=(2, 3)).mean()
    # Far-outside targets have zero GT heatmaps but must stay finite too.
    pts_far = np.full((2, 11, 2), 2.0, dtype=np.float32)
    G_far, p_far = make_targets(c_r, hm_gen, pts_far)
    loss_far, it_far = head0._training_loss(parts_empty, G_far, p_far)
    finite_empty = (
        bool(torch.isfinite(loss_empty)) and float(it_empty['r_assign']) == 0.0
        and float(it_empty['r_valid_pairs']) == 0.0
        and abs(float(it_empty['r_empty_pool_ratio']) - 1.0) < 1e-6
        and float(it_empty['r_pair']) > 0.0
        and abs(float(it_empty['r_pair']) - float(l_pair_empty_ref.detach())) < 1e-3
        and bool(torch.isfinite(loss_far))
        and float(it_far['r_valid_pairs']) == 0.0
        and float(it_far['r_assign']) == 0.0
        and all(parts_empty[k].grad is not None
                and torch.isfinite(parts_empty[k].grad).all()
                for k in ('S', 'D', 'A'))
    )
    # Extreme logits with nonempty attachments and valid targets.
    Dext = torch.zeros(B, 4, 112, 112)
    Dext[:, :2] = 100.0
    Dext[:, 2:] = -100.0
    parts_ext = {
        'H': reconstruct_heatmaps(S_c, torch.sigmoid(Dext), A_c),
        'S': S_c.clone(), 'D': Dext.clone(), 'A': A_c.clone(),
        'nonempty': torch.ones(B, 3, dtype=torch.bool),
    }
    loss_ext, it_ext = head0._training_loss(parts_ext, G_c, p_c)
    finite_ext = bool(torch.isfinite(loss_ext)) and all(
        math.isfinite(float(it_ext[k])) for k in R_OPS)
    record('edge_cases_tails_empty_valid_extreme_logits_finite',
           finite_empty and finite_ext and bool((G_empty.sum(dim=(1, 2))
                                                > 0).any()),
           {'empty_assign': float(it_empty['r_assign']),
            'empty_empty_pool_ratio': float(it_empty['r_empty_pool_ratio']),
            'extreme_total': float(loss_ext),
            'both_out_nonzero_tail_frames': int((G_empty.sum(dim=(1, 2)) > 0)
                                                .sum())})

    # Non-degenerate gradients: V, F, S, D0, A, context MLP, local projection.
    torch.manual_seed(41)
    grad_head = copy.deepcopy(head0).to(device).train()
    with torch.no_grad():
        grad_head.head.bias[8:11] = 0.5  # keep attachment pooling non-degenerate
    feats_g = torch.randn(2, 384, 28, 28, device=device, requires_grad=True)
    G_g, p_g = make_targets(c_r, hm_gen, pts_c)
    G_g, p_g = G_g.to(device), p_g.to(device)
    grad_head.zero_grad(set_to_none=True)
    loss_g, items_g = grad_head([feats_g],
                                heatmap=G_g, keypoints=p_g)
    loss_g.backward()
    # Need separate parts with retained grad for V/F/S/D0/A path checks.
    grad_head.zero_grad(set_to_none=True)
    feats_g2 = feats_g.detach().clone().requires_grad_(True)
    parts_gn = grad_head._forward_parts([feats_g2])
    for name in ('F', 'S', 'D0', 'A'):
        parts_gn[name].retain_grad()
    loss_gn, _ = grad_head._training_loss(parts_gn, G_g, p_g)
    loss_gn.backward()
    head_w = grad_head.head.weight.grad
    deconv_w = grad_head.deconv2.weight.grad
    ctx_grads = [grad_head.context_norm.weight.grad,
                 grad_head.context_fc1.weight.grad,
                 grad_head.context_fc2.weight.grad,
                 grad_head.local_proj.weight.grad]
    grad_ok = (
        feats_g2.grad is not None and torch.isfinite(feats_g2.grad).all()
        and float(feats_g2.grad.abs().max()) > 0
        and deconv_w is not None and torch.isfinite(deconv_w).all()
        and float(deconv_w.abs().max()) > 0
        and all(parts_gn[k].grad is not None
                and torch.isfinite(parts_gn[k].grad).all()
                for k in ('F', 'S', 'D0'))
        and parts_gn['A'].grad is not None
        and torch.isfinite(parts_gn['A'].grad).all()
        and float(parts_gn['A'].grad.abs().max()) > 0
        and all(g is not None and torch.isfinite(g).all()
                and float(g.abs().max()) > 0 for g in ctx_grads)
        and all(head_w[i].abs().max() > 0 for i in (0, 4, 8))
        and bool(torch.isfinite(head_w).all())
    )
    # Pool detach vs main MSE gradient into A.
    parts_pool = grad_head._forward_parts([feats_g.detach()])
    parts_pool['A'].retain_grad()
    parts_pool['F'].retain_grad()
    loss_pool = parts_pool['pooled'].sum()
    loss_pool.backward(retain_graph=True)
    pool_A_grad = (None if parts_pool['A'].grad is None
                   else float(parts_pool['A'].grad.abs().max()))
    pool_F_grad = (None if parts_pool['F'].grad is None
                   else float(parts_pool['F'].grad.abs().max()))
    grad_head.zero_grad(set_to_none=True)
    parts_main = grad_head._forward_parts([feats_g.detach()])
    parts_main['A'].retain_grad()
    l_main_a = grad_head.loss(parts_main['H'], G_g)
    l_main_a.backward()
    main_A_grad = (None if parts_main['A'].grad is None
                   else float(parts_main['A'].grad.abs().max()))
    record('gradient_routes_non_degenerate_and_pool_detaches_A',
           grad_ok and (pool_A_grad is None or pool_A_grad == 0.0)
           and pool_F_grad is not None and pool_F_grad > 0
           and main_A_grad is not None and main_A_grad > 0,
           {'context_grad_max': [float(g.abs().max()) for g in ctx_grads]
            if all(g is not None for g in ctx_grads) else None,
            'deconv2_grad_max': None if deconv_w is None else float(deconv_w.abs().max()),
            'head_rows_grad_max': [float(head_w[i].abs().max())
                                   for i in (0, 4, 8)] if head_w is not None else None,
            'pool_A_grad': pool_A_grad, 'pool_F_grad': pool_F_grad,
            'main_A_grad': main_A_grad})

    # Empty mask assignment must not require identity gradients (just finite).
    zero_ok = True
    try:
        parts_empty_grad = {
            'H': H_c.detach(),
            'S': S_c.detach().clone().requires_grad_(True),
            'D': D_c.detach().clone().requires_grad_(True),
            'A': A_c.detach(),
            'nonempty': torch.zeros(B, 3, dtype=torch.bool),
        }
        le, _ = head0._training_loss(parts_empty_grad, G_empty, p_empty)
        le.backward()
        zero_ok = all(torch.isfinite(parts_empty_grad[k].grad).all()
                      for k in ('S', 'D'))
    except Exception:
        zero_ok = False
    record('all_empty_mask_differentiable_zero_no_identity_grad_required',
           zero_ok)

    # Non-finite target raises explicit errors.
    bad_raised = 0
    bad_cases = [
        (G_c.clone(), torch.full_like(p_c, float('nan'))),
        (G_c.clone(), p_c.clone()),
    ]
    bad_cases[1][0][0, 0, 0, 0] = float('inf')
    for G_bad, p_bad in bad_cases:
        try:
            head0._training_loss(parts_c, G_bad, p_bad)
        except ValueError:
            bad_raised += 1
    try:
        head0._training_loss(parts_c, G_c, p_c[:, :, :1])
        raise AssertionError('shape not rejected')
    except ValueError:
        bad_raised += 1
    record('nonfinite_and_bad_target_shapes_raise', bad_raised == 3,
           {'raised': bad_raised})

    # ------------------------------------------------------------------
    # 7. Full model: factory, training/inference, hooks, B=1/B>1
    # ------------------------------------------------------------------
    model_r, _ = build_model(c_r, seed=2025, pretrained=False)
    params_r = parameter_counts(model_r)
    record('full_model_factory_params_and_target_keys',
           params_r['params_inference_total'] == 22845579
           and params_r['params_training_total'] == 22845579
           and params_r['params_training_only'] == 0
           and model_r.head_target_keys.count('keypoints') == 1
           and 'keypoints' not in _RESEARCH_TARGETS
           and 'keypoints' not in _BASELINE_TARGETS
           and model_r.heads[0].training_only is False
           if hasattr(model_r.heads[0], 'training_only') else
           (params_r['params_inference_total'] == 22845579
            and model_r.head_target_keys.count('keypoints') == 1
            and 'keypoints' not in _RESEARCH_TARGETS
            and 'keypoints' not in _BASELINE_TARGETS
            and not getattr(model_r.heads[0], 'training_only', False)),
           {'params': params_r['params_inference_total'],
            'target_keys': model_r.head_target_keys})

    model_r = model_r.to(device)
    torch.manual_seed(51)
    imgs1 = torch.randn(1, 3, 448, 448)
    imgs2 = torch.randn(2, 3, 448, 448)
    G_b1, p_b1 = make_targets(c_r, hm_gen, pts_c[:1])
    G_b2, p_b2 = make_targets(c_r, hm_gen, pts_c[:2])
    G_b1, p_b1 = G_b1.to(device), p_b1.to(device)
    G_b2, p_b2 = G_b2.to(device), p_b2.to(device)

    model_r.eval()
    with torch.no_grad():
        out_b1 = model_r(imgs1.to(device), is_train=False, gpu=device)
        out_b2 = model_r(imgs2.to(device), is_train=False, gpu=device)
    eval_ok = (isinstance(out_b1, list) and len(out_b1) == 1
               and isinstance(out_b2, list) and len(out_b2) == 1
               and tuple(out_b1[0].shape) == (1, 11, 112, 112)
               and tuple(out_b2[0].shape) == (2, 11, 112, 112)
               and torch.isfinite(out_b2[0]).all())
    record('full_model_inference_B1_B2_returns_single_heatmap', eval_ok,
           {'B1': list(out_b1[0].shape), 'B2': list(out_b2[0].shape)})

    # Training forward/backward on full model B=1 and B=2; hook single shared
    # decoder call; capture H from same internal function.
    model_r.train()
    calls = {'backbone': 0, 'deconv1': 0, 'head': 0, 'local': 0, 'fc1': 0}
    handles = [
        model_r.backbone.register_forward_hook(
            lambda m, i, o: calls.__setitem__('backbone', calls['backbone'] + 1)),
        model_r.heads[0].deconv1.register_forward_hook(
            lambda m, i, o: calls.__setitem__('deconv1', calls['deconv1'] + 1)),
        model_r.heads[0].head.register_forward_hook(
            lambda m, i, o: calls.__setitem__('head', calls['head'] + 1)),
        model_r.heads[0].local_proj.register_forward_hook(
            lambda m, i, o: calls.__setitem__('local', calls['local'] + 1)),
        model_r.heads[0].context_fc1.register_forward_hook(
            lambda m, i, o: calls.__setitem__('fc1', calls['fc1'] + 1)),
    ]
    model_r.zero_grad(set_to_none=True)
    loss_b1, items_b1 = model_r(imgs1.to(device), is_train=True,
                                gpu=device, heatmap=G_b1, keypoints=p_b1)
    loss_b1.backward()
    calls_b1 = dict(calls)
    grads_b1_ok = (torch.isfinite(loss_b1)
                   and all(torch.isfinite(p.grad).all() for p in
                           model_r.parameters() if p.grad is not None)
                   and any(p.grad is not None for p in model_r.parameters()))
    model_r.zero_grad(set_to_none=True)
    calls = {k: 0 for k in calls}
    loss_b2, items_b2 = model_r(imgs2.to(device), is_train=True,
                                gpu=device, heatmap=G_b2, keypoints=p_b2)
    loss_b2.backward()
    calls_b2 = dict(calls)
    grads_b2_ok = (torch.isfinite(loss_b2)
                   and all(torch.isfinite(p.grad).all() for p in
                           model_r.parameters() if p.grad is not None)
                   and any(p.grad is not None for p in model_r.parameters()))
    # Evaluate eval H consistency with training-branch H.
    model_r.eval()
    with torch.no_grad():
        H_eval = model_r(imgs2.to(device), is_train=False, gpu=device)[0]
        feats = model_r.neck(model_r.backbone(imgs2.to(device)))
        parts_full = model_r.heads[0]._forward_parts(feats)
        H_internal = parts_full['H']
        # Same input/weights, replace GT -> H must not change.
        loss_gt1, _ = model_r(imgs2.to(device), is_train=True, gpu=device,
                              heatmap=G_b2, keypoints=p_b2)
        G_alt = G_b2.flip(1)  # replace GT channels
        loss_gt2, _ = model_r(imgs2.to(device), is_train=True, gpu=device,
                              heatmap=G_alt, keypoints=p_b2)
        H_after = model_r(imgs2.to(device), is_train=False, gpu=device)[0]
    for h in handles:
        h.remove()
    h_equal = torch.equal(H_eval, H_internal) and torch.equal(H_eval, H_after)
    single_decode = all(calls_b1[k] == 1 and calls_b2[k] == 1 for k in calls)
    branch_ok = (
        grads_b1_ok and grads_b2_ok and single_decode and h_equal
        and all(k in items_b1 for k in ('hmap',) + R_OPS)
        and all(k in items_b2 for k in ('hmap',) + R_OPS)
        and torch.isfinite(loss_gt1) and torch.isfinite(loss_gt2)
    )
    record('full_model_train_inference_H_consistent_single_decode_B1_B2',
           branch_ok,
           {'calls_B1': calls_b1, 'calls_B2': calls_b2,
            'H_max_diff': float((H_eval - H_internal).abs().max()),
            'grad_B1_finite': grads_b1_ok, 'grad_B2_finite': grads_b2_ok})

    # ------------------------------------------------------------------
    # 8. BF16 autocast (if CUDA available)
    # ------------------------------------------------------------------
    if device.type == 'cuda' and torch.cuda.is_bf16_supported():
        model_r.train()
        model_r.zero_grad(set_to_none=True)
        with torch.autocast('cuda', enabled=True, dtype=torch.bfloat16):
            parts_bf = model_r.heads[0]._forward_parts(
                [torch.randn(1, 384, 28, 28, device=device)])
            loss_bf, items_bf = model_r(imgs1.to(device), is_train=True,
                                        gpu=device, heatmap=G_b1, keypoints=p_b1)
        loss_bf.backward()
        bf_ok = (
            bool(torch.isfinite(loss_bf))
            and all(parts_bf[k].dtype == torch.float32
                    for k in ('V', 'F', 'S', 'D0', 'A', 'Z', 'pooled', 'U',
                              'D', 'P', 'H'))
            and all(torch.isfinite(p.grad).all() for p in
                    model_r.parameters() if p.grad is not None)
            and any(p.grad is not None for p in model_r.parameters())
            and all(math.isfinite(float(items_bf[k])) for k in R_OPS)
            and loss_bf.dtype == torch.float32
            and items_bf['hmap'].dtype == torch.float32
        )
        results['coverage']['bf16'] = 'cuda_bfloat16_checked'
        record('bf16_autocast_fp32_critical_paths_and_grads', bf_ok,
               {'H_dtype': str(parts_bf['H'].dtype),
                'context_dtype': str(parts_bf['U'].dtype),
                'loss': float(loss_bf.detach())})
    else:
        results['coverage']['bf16'] = 'skipped_no_cuda_bf16'
        record('bf16_autocast_fp32_critical_paths_and_grads', False,
               {'reason': 'no CUDA BF16 device; coverage not claimed'})
    results['coverage']['device'] = str(device)
    results['coverage']['cuda_available'] = bool(torch.cuda.is_available())

    # ------------------------------------------------------------------
    # 9. Save/reload, R-off compatibility, FLOPs/deployment
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'r_state.pth.tar')
        torch.save(model_r.state_dict(), path)
        fresh, _ = build_model(c_r, seed=999, pretrained=False)
        fresh.load_state_dict(torch.load(path, map_location='cpu',
                                         weights_only=False), strict=True)
        fresh = fresh.to(device).eval()
        with torch.no_grad():
            out_fresh = fresh(imgs2.to(device), is_train=False, gpu=device)[0]
        reload_ok = torch.equal(out_b2[0], out_fresh) if out_b2[0].device == \
            out_fresh.device else bool(torch.allclose(out_b2[0], out_fresh))
        record('weight_save_reload_inference_identical', reload_ok,
               {'max_diff': float((out_b2[0].cpu()
                                   - out_fresh.cpu()).abs().max())})

        # D2-B R-off path and old weight strict compatibility.
        model_base, c_base_built = build_model(c_d2b, seed=2025,
                                               pretrained=False)
        keys_base = list(model_base.state_dict().keys())
        keys_r = list(model_r.state_dict().keys())
        ckpt_path = _abs(D2B_CKPT)
        old_weight_ok = os.path.isfile(ckpt_path)
        old_msg = 'checkpoint_not_found'
        if old_weight_ok:
            raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            if isinstance(raw, dict) and 'state_dict' in raw:
                raw = raw['state_dict']
            try:
                model_base.load_state_dict(raw, strict=True)
                old_msg = 'strict_load_ok'
            except Exception as exc:
                old_weight_ok = False
                old_msg = f'{type(exc).__name__}: {str(exc)[:80]}'
        r_strict_fails = False
        try:
            model_r.load_state_dict(torch.load(ckpt_path, map_location='cpu',
                                               weights_only=False), strict=True)
        except Exception:
            r_strict_fails = os.path.isfile(ckpt_path)
        head_off = build_head('heatmap', 384, c_r_off, 0)
        model_off, _ = build_model(c_r_off, seed=777, pretrained=False)
        off_load_ok = False
        off_msg = 'checkpoint_not_found'
        if old_weight_ok:
            try:
                model_off.load_state_dict(raw, strict=True)
                off_load_ok = True
                off_msg = 'strict_load_ok'
            except Exception as exc:
                off_msg = f'{type(exc).__name__}: {str(exc)[:80]}'
        off_same = (
            list(model_off.state_dict().keys()) == keys_base
            and all(torch.equal(model_off.state_dict()[k],
                                model_base.state_dict()[k])
                    for k in keys_base)
        ) if off_load_ok else False
        compat_ok = (
            isinstance(model_base.heads[0], ViTPoseHead)
            and not isinstance(model_base.heads[0], ViTPosePairRHead)
            and parameter_counts(model_base)['params_inference_total'] == 22725003
            and model_base.head_target_keys == _BASELINE_TARGETS
            and len(keys_r) > len(keys_base)
            and isinstance(head_off, ViTPoseHead)
            and isinstance(model_off.heads[0], ViTPoseHead)
            and not isinstance(model_off.heads[0], ViTPosePairRHead)
            and parameter_counts(model_off)['params_inference_total'] == 22725003
            and 'keypoints' not in model_off.head_target_keys
            and set(keys_base).issubset(set(keys_r))
            and old_weight_ok and off_load_ok and off_same and r_strict_fails
        )
        record('r_off_d2b_old_weights_strict_compatible', compat_ok,
               {'old_checkpoint': old_msg,
                'r_off_config_checkpoint': off_msg,
                'r_off_weights_equal_baseline': off_same,
                'base_params': parameter_counts(model_base)['params_inference_total'],
                'r_off_params': parameter_counts(model_off)['params_inference_total'],
                'r_keys_extra': len(keys_r) - len(keys_base),
                'r_strict_load_d2b_fails': r_strict_fails})

        # FLOPs and deployment: R assignment branch remains at inference.
        flops_base = count_flops(model_base, c_base_built, torch.device('cpu'),
                                 input_size=(448, 448))
        flops_r = count_flops(model_r.cpu(), c_r, torch.device('cpu'),
                              input_size=(448, 448))
        model_r.to(device)
        strip_model = copy.deepcopy(model_r).eval()
        strip_model.strip_training_only_heads()
        strip_params = parameter_counts(strip_model)['params_inference_total']
        # Empirically verify FlopCounterMode sees einsum/bmm but not elementwise.
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as ctr_e:
            torch.einsum('bkc,bchw->bkhw',
                         torch.randn(1, 4, 32),
                         torch.randn(1, 32, 112, 112))
        einsum_flops = int(ctr_e.get_total_flops())
        with FlopCounterMode(display=False) as ctr_p:
            pool_attachment_features(torch.randn(1, 128, 112, 112),
                                     torch.randn(1, 3, 112, 112))
        pool_flops = int(ctr_p.get_total_flops())
        with FlopCounterMode(display=False) as ctr_w:
            (torch.randn(1, 3, 112, 112) ** 2).sum()
        elementwise_flops = int(ctr_w.get_total_flops())
        expected_delta = (
            2 * (768 * 128 + 128 * 128)                   # two Linears (no bias flops)
            + 2 * (128 * 32 * 112 * 112)                  # local 1x1 Conv
            + 2 * (4 * 32 * 112 * 112)                    # dynamic einsum
            + 2 * (3 * 112 * 112 * 128)                   # pooling bmm
        )
        cost_ok = (
            flops_base == 48070150144
            and flops_r is not None
            and flops_r - flops_base == expected_delta
            and strip_params == 22845579
            and isinstance(strip_model.heads[0], ViTPosePairRHead)
            and not getattr(strip_model.heads[0], 'training_only', False)
            and einsum_flops > 0 and pool_flops > 0
            and elementwise_flops == 0
        )
        record('flops_params_deployment_assignment_branch_retained',
               cost_ok,
               {'flops_base': flops_base, 'flops_r': flops_r,
                'flops_delta': None if flops_r is None else flops_r - flops_base,
                'expected_delta': expected_delta,
                'strip_params': strip_params,
                'flops_einsum_1frame': einsum_flops,
                'flops_pool_bmm_1frame': pool_flops,
                'flops_elementwise_not_counted': elementwise_flops})

    # ------------------------------------------------------------------
    # 10. Diagnostics helper + offline analyzer + TB tags
    # ------------------------------------------------------------------
    size = np.array([448.0, 448.0])
    scale = np.array([2.0, 3.0])
    origin = np.array([10.0, 20.0])
    refined_expected = np.random.RandomState(7).uniform(40, 400, size=(11, 2))
    points_orig = refined_expected / scale + origin
    gt_crop = np.random.RandomState(8).uniform(40, 400, size=(11, 2))
    target_norm = gt_crop / size
    affine = (float(scale[0]), float(scale[1]),
              float(origin[0]), float(origin[1]))
    hm_diag = torch.rand(11, 112, 112)
    q_diag = np.array([1.0, 0.0, 0.0, 0.0])
    t_diag = np.array([0.0, 0.0, 5.0])
    camera = {'cameraMatrix': np.eye(3, dtype=np.float64),
              'distCoeffs': np.zeros(5, dtype=np.float64)}
    xyz_np = np.asarray(load_tango_3d_keypoints(
        _abs(c_base.DATASET.KEYPOINTS)), dtype=np.float64)
    row_off = _pose_diagnostics(
        hm_diag, torch.from_numpy(points_orig.astype(np.float64)),
        q_diag, t_diag, camera, xyz_np, (448, 448), affine,
        torch.from_numpy(target_norm.astype(np.float32)), pair_diag=False)
    row_on = _pose_diagnostics(
        hm_diag, torch.from_numpy(points_orig.astype(np.float64)),
        q_diag, t_diag, camera, xyz_np, (448, 448), affine,
        torch.from_numpy(target_norm.astype(np.float32)), pair_diag=True)
    c_id_ref = []
    c_swap_ref = []
    spacing_ref = []
    for i, j in zip(PAIR_I, PAIR_J):
        c_id_ref.append(np.sum((refined_expected[i] - gt_crop[i]) ** 2)
                        + np.sum((refined_expected[j] - gt_crop[j]) ** 2))
        c_swap_ref.append(np.sum((refined_expected[i] - gt_crop[j]) ** 2)
                          + np.sum((refined_expected[j] - gt_crop[i]) ** 2))
        spacing_ref.append(np.linalg.norm(gt_crop[i] - gt_crop[j]))
    diag_ok = (
        'pair_c_id_px2' not in row_off
        and 'pair_c_id_px2' in row_on
        and np.allclose(row_on['pair_c_id_px2'], c_id_ref, atol=1e-5)
        and np.allclose(row_on['pair_c_swap_px2'], c_swap_ref, atol=1e-5)
        and np.allclose(row_on['pair_gt_spacing_px'], spacing_ref, atol=1e-5)
        and abs(row_on['pair_fixed_body_rmse_px']
                - math.sqrt(sum(c_id_ref) / 8.0)) < 1e-5
        and np.array_equal(row_on['dark_error_px'], row_off['dark_error_px'])
        and np.array_equal(row_on['peak_error_px'], row_off['peak_error_px'])
    )
    record('pose_diagnostics_pair_costs_gated_no_prediction_change', diag_ok,
           {'fixed_rmse': float(row_on['pair_fixed_body_rmse_px']),
            'min_rmse': float(row_on['pair_min_body_rmse_px']),
            'swap_better_count': int(row_on['pair_swap_better_count'])})

    # Offline analyzer synthetic fixtures.  heat_eR is stored in degrees;
    # heat_eR_HIL applies the SPEED+ 0.169 deg zeroing and stays in radians.
    def _hil_rad(err_deg):
        err_deg = np.asarray(err_deg, dtype=np.float64)
        return np.where(err_deg < 0.169, 0.0, np.deg2rad(err_deg))

    def _write_pair_mat(path, names, err, dark=None, pair=True, reject=None,
                        hil=None, et=None, pose=None):
        from scipy.io import savemat
        n = len(names)
        err = np.asarray(err, dtype=np.float64).reshape(-1)
        if dark is None:
            dark = np.zeros((n, 11), dtype=np.float64)
        if reject is None:
            reject = np.zeros((n, 1), dtype=np.float64)
        if hil is None:
            hil = _hil_rad(err)
        if et is None:
            et = np.full(n, 0.02)
        if pose is None:
            pose = np.full(n, 0.05)
        payload = {
            'filename': np.array(list(names), dtype=object).reshape(n, 1),
            'heat_eR': err.reshape(-1, 1),
            'heat_eR_HIL': np.asarray(hil, dtype=np.float64).reshape(-1, 1),
            'heat_eT_norm_HIL': np.asarray(et, dtype=np.float64).reshape(-1, 1),
            'final_pose': np.asarray(pose, dtype=np.float64).reshape(-1, 1),
            'h_reject': np.asarray(reject, dtype=np.float64).reshape(-1, 1),
            'dark_error_px': np.asarray(dark, dtype=np.float64),
        }
        if pair:
            payload['pair_c_id_px2'] = np.tile(
                np.array([2.0, 8.0, 18.0, 32.0]), (n, 1))
            payload['pair_c_swap_px2'] = np.tile(
                np.array([1.0, 9.0, 10.0, 40.0]), (n, 1))
            payload['pair_gt_spacing_px'] = np.tile(
                np.array([0.5, 1.5, 4.0, 20.0]), (n, 1))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        savemat(path, payload)

    with tempfile.TemporaryDirectory() as tmp:
        names6 = [f'f{i}.png' for i in range(6)]
        # Degrees: 30.0 is not fail30; 0.10 is HIL-zeroed for E_q*.
        ref_err = np.array([35.0, 10.0, 0.10, 40.0, 20.0, 31.0])
        new_err = np.array([12.0, 40.0, 0.10, 45.0, 30.0, 50.0])
        dark = np.zeros((6, 11), dtype=np.float64)
        dark[0, :3] = 20.0
        dark[1, :11] = 20.0
        dark[3, :8] = 20.0
        for dom in ('lightbox', 'sunlamp', 'synthetic'):
            _write_pair_mat(os.path.join(tmp, 'new', dom,
                                         'per_sample_performance.mat'),
                            names6, new_err, dark=dark, pair=True)
            _write_pair_mat(os.path.join(tmp, 'ref', dom,
                                         'per_sample_performance.mat'),
                            names6, ref_err, dark=dark, pair=False)
        out = APR.analyze_runs(os.path.join(tmp, 'new'),
                               os.path.join(tmp, 'ref'),
                               ['lightbox', 'sunlamp', 'synthetic'])
        lb = out['lightbox']
        pc = lb['pair_costs']
        pc_ref = lb['pair_costs_reference']
        pr = lb['paired_vs_reference']
        rm = lb['report_metrics']
        eq_star = float(np.rad2deg(np.mean(_hil_rad(new_err))))
        raw_mean = float(np.mean(new_err))
        analyzer_ok = (
            rm['n'] == 6
            and rm['fail30_count'] == 3 and rm['fail30_rate'] == 3 / 6
            and rm['fail90_count'] == 0
            and abs(rm['worst5pct_mean_deg'] - 50.0) < 1e-6
            and rm['reject'] == 0
            and abs(rm['E_q_star_deg'] - eq_star) < 1e-9
            and abs(rm['E_q_star_deg'] - raw_mean) > 1e-6
            and rm['heat_eR_unit'] == 'deg'
            and rm['heat_eR_unit_check']['status'] == 'ok'
            and abs(rm['raw_deg'] - raw_mean) < 1e-9
            and pc['status'] == 'ok'
            and pc['swap_better_count'] == 12  # pair0 and pair2 over 6 frames
            and pc['frames_with_multi_swap_better'] == 6
            and pc['frames_with_multi_swap_better_rate'] == 1.0
            and abs(pc['fixed_body_rmse_px_frame_mean']
                    - float(np.sqrt(60.0 / 8.0))) < 1e-6
            and pc['by_gt_spacing'][0]['n_pairs'] == 6
            and pc_ref['status'] == 'missing'
            and 'pair_c_id_px2' in pc_ref['missing_fields']
            and pr['status'] == 'ok'
            and pr['fully_paired_all_valid'] is True
            and pr['ref_fail30_count'] == 3
            and pr['candidate_fail30_count'] == 3
            and pr['rescued_fail30_count'] == 1
            and pr['new_fail30_count'] == 1
            and pr['persistent_fail30_count'] == 2
            and pr['both_ok_count'] == 2
            and pr['ref_fail30_count'] == (
                pr['rescued_fail30_count'] + pr['persistent_fail30_count'])
            and pr['candidate_fail30_count'] == (
                pr['new_fail30_count'] + pr['persistent_fail30_count'])
            and (pr['candidate_fail30_count'] - pr['ref_fail30_count']
                 == pr['new_fail30_count'] - pr['rescued_fail30_count'])
            and pr['fail30_identities_hold'] is True
            and pr['dark_error_px_gt10_new_by_fail30']['all']['11'] == 1
            and pr['dark_error_px_gt10_new_by_fail30']['all']['3'] == 1
            and pr['paired_mean_diff_deg'] == float(np.mean(new_err - ref_err))
            and pr['heat_eR_unit'] == 'deg'
        )
        # Missing-field behavior stays missing; no retest is launched.
        only_ref = os.path.join(tmp, 'ref', 'lightbox',
                                'per_sample_performance.mat')
        from scipy.io import loadmat, savemat
        payload = loadmat(only_ref)
        payload.pop('pair_c_id_px2', None)
        payload.pop('pair_c_swap_px2', None)
        payload.pop('pair_gt_spacing_px', None)
        payload.pop('dark_error_px', None)
        payload.pop('filename', None)
        miss_path = os.path.join(tmp, 'missing.mat')
        savemat(miss_path, {k: v for k, v in payload.items()
                            if not k.startswith('__')})
        miss = APR.analyze_domain(miss_path, None)
        miss_ok = (
            miss['pair_costs']['status'] == 'missing'
            and 'pair_c_id_px2' in miss['pair_costs']['missing_fields']
            and miss['report_metrics']['fail30_count'] == 3
            and miss['pair_costs_reference']['status'] == 'missing'
        )

        # Duplicate filename, missing name, reject, and non-finite stay listed.
        dup_dir = os.path.join(tmp, 'dup')
        dup_names_ref = ['a.png', 'b.png', 'b.png', 'c.png']
        dup_names_new = ['a.png', 'b.png', 'c.png', 'd.png']
        _write_pair_mat(os.path.join(dup_dir, 'ref.mat'), dup_names_ref,
                        [35.0, 10.0, 12.0, 40.0], pair=False)
        _write_pair_mat(os.path.join(dup_dir, 'new.mat'), dup_names_new,
                        [12.0, 40.0, 5.0, 50.0], pair=True)
        dup = APR.paired_comparison(APR._read_mat(os.path.join(dup_dir, 'ref.mat')),
                                    APR._read_mat(os.path.join(dup_dir, 'new.mat')))
        reject_err = np.array([35.0, 10.0, 5.0, 40.0, 20.0, 31.0])
        reject_flags = np.array([0, 0, 1, 0, 0, 0], dtype=np.float64)
        nan_err = np.array([35.0, 10.0, np.nan, 40.0, 20.0, 31.0])
        _write_pair_mat(os.path.join(tmp, 'reject_ref.mat'), names6, reject_err,
                        pair=False, reject=reject_flags)
        _write_pair_mat(os.path.join(tmp, 'reject_new.mat'), names6, new_err,
                        pair=True)
        _write_pair_mat(os.path.join(tmp, 'nan_ref.mat'), names6, nan_err,
                        pair=False)
        rej = APR.paired_comparison(
            APR._read_mat(os.path.join(tmp, 'reject_ref.mat')),
            APR._read_mat(os.path.join(tmp, 'reject_new.mat')))
        nan_pair = APR.paired_comparison(
            APR._read_mat(os.path.join(tmp, 'nan_ref.mat')),
            APR._read_mat(os.path.join(tmp, 'new', 'lightbox',
                                       'per_sample_performance.mat')))
        rej_rm = APR.report_convention_metrics(
            APR._read_mat(os.path.join(tmp, 'reject_ref.mat')))
        nan_rm = APR.report_convention_metrics(
            APR._read_mat(os.path.join(tmp, 'nan_ref.mat')))
        edge_ok = (
            dup['duplicates_ref'] == 1
            and dup['only_new_missing_in_ref'] == 2  # b.png unpaired; d.png absent in ref
            and 'b.png' in dup['unpaired_duplicate_names']
            and dup['fully_paired_all_valid'] is False
            and dup['n_common'] == 2  # a.png and c.png; b.png duplicated in ref
            and rej['reject_ref'] == 1
            and rej['n_invalid_pair'] == 1
            and rej['both_ok_count'] + rej['rescued_fail30_count']
            + rej['new_fail30_count'] + rej['persistent_fail30_count']
            == rej['n_paired_valid']
            and rej['fully_paired_all_valid'] is False
            and rej_rm['n'] == 6 and rej_rm['reject'] == 1
            and rej_rm['fail30_count'] == 3
            and rej_rm['fail30_rate'] == 3 / 6
            and nan_pair['n_nonfinite_ref'] == 1
            and nan_pair['n_invalid_pair'] == 1
            and nan_pair['fully_paired_all_valid'] is False
            and nan_rm['n'] == 6
            and nan_rm['n_nonfinite_raw'] == 1
            and nan_rm['fail30_rate'] == nan_rm['fail30_count'] / 6
            and nan_rm['E_q_star_deg'] == 'missing'
        )
        record('offline_analyzer_pair_costs_paired_failures_dark_hist',
               analyzer_ok and miss_ok and edge_ok,
               {'LB_fail30': rm['fail30_count'],
                'E_q_star_deg': rm['E_q_star_deg'],
                'raw_mean_deg': raw_mean,
                'swap_better_count': pc['swap_better_count'],
                'ref_fail30': pr['ref_fail30_count'],
                'candidate_fail30': pr['candidate_fail30_count'],
                'rescued': pr['rescued_fail30_count'],
                'new_fail': pr['new_fail30_count'],
                'persistent': pr['persistent_fail30_count'],
                'both_ok': pr['both_ok_count'],
                'identities_hold': pr['fail30_identities_hold'],
                'ref_pair_status': pc_ref['status'],
                'missing_status': miss['pair_costs']['status'],
                'dup_common': dup['n_common'],
                'reject_invalid_pair': rej['n_invalid_pair'],
                'nan_eq_star': nan_rm['E_q_star_deg']})

    # TB keys and exporter parser.
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from train import TB_KEY_TAGS
    from tools.export_tensorboard import KEY_TAGS, parse_log
    r_tags_ok = all(f'train/{k}' in TB_KEY_TAGS
                    and f'train/{k}' in KEY_TAGS for k in R_OPS)
    with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False) as f:
        f.write('Epoch    1/30 train summary | batches 1499 | 350.0 ms/batch | '
                'hmap 1.23e+00 | ' + ' | '.join(
                    f'{k} 1.0e+00' for k in R_OPS) + '\n')
        f.write('Validation    1/30 summary | heat_eR 2.50e+00 deg | '
                'final_pose 6.00e-02\n')
        logname = f.name
    rows = parse_log(logname)
    os.unlink(logname)
    parse_ok = (len(rows) == 1
                and all(f'train_{k}' in rows[0] for k in R_OPS)
                and all(tag in KEY_TAGS for tag in
                        (f'train/{k}' for k in R_OPS)))
    record('tb_key_tags_and_exporter_include_r_scalars',
           TB_KEY_TAGS == KEY_TAGS and r_tags_ok and parse_ok,
           {'tags_equal': TB_KEY_TAGS == KEY_TAGS,
            'r_tags_ok': r_tags_ok, 'parsed_keys': sorted(rows[0])
            if rows else []})

    results['all_passed'] = bool(ok)
    results['n_checks'] = len(results['checks'])
    return results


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
    out = build_checks(device)
    text = json.dumps(out, indent=2)
    print(text)
    if args.json:
        path = _abs(args.json)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as handle:
            handle.write(text + '\n')
    if not out['all_passed']:
        sys.exit(1)


if __name__ == '__main__':
    main()
