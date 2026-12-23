"""No-training verification for Pair-Split and Pair-Affine.

Uses only random tensors, artificial Gaussians and mock targets.  It never
reads /opt/data/private/SPEED+ images, masks, styles or labels, and it never
starts training or a test.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import math
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import _init_paths
from config import cfg, update_config
from dataset.target_generators import HeatmapGenerator
from nets import build_spnv2
from nets.heads import (
    PairAffineHead,
    PairSplitHead,
    ViTPoseHead,
    ViTPosePairHead,
    ViTPosePairRHead,
    build_head,
)
from nets.heads.vitpose_pair_r import PAIR_I, PAIR_J, reconstruct_heatmaps
from nets.heads.vitpose_pair_structured import (
    HEATMAP_SIZE,
    compute_pair_core_losses,
    make_affine_coordinate_grid,
)
from nets.loss import LossHeatmapMSE
from solver import get_optimizer
from utils.cost import count_flops, parameter_counts
from utils.postprocess import normalized_to_heatmap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
SPLIT_CFG = 'configs/active/zznet-S-pair-split.yaml'
AFFINE_CFG = 'configs/active/zznet-S-pair-affine.yaml'
PAIR_R_CFG = 'configs/active/zznet-S-pair-r.yaml'
PAIR_S_CFG = 'configs/active/zznet-S-pair-s.yaml'
PAIR_T_CFG = 'configs/active/zznet-S-pair-t.yaml'
D2B_CFG = 'configs/active/zznet-S-d2b-surface-exposure.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
MIDGEOM_H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
JOINT_Q_CFG = 'configs/active/zznet-S-joint-q.yaml'

BACKBONE_PARAMS = 21674496
POSITION_PARAMS = 1049991
SPLIT_ID_PARAMS = 393604
AFFINE_ID_PARAMS = 433932
SPLIT_PARAMS = 23118091
AFFINE_PARAMS = 23158419
R_PARAMS = 22845579

CKPTS = {
    'baseline': 'checkpoints/zznet-S_baseline_v1_261213_seed2025/model_final.pth.tar',
    'd2b': 'checkpoints/zznet-S_baseline_v1.9_d2b_261217_seed2025/model_final.pth.tar',
    'h': 'checkpoints/zznet-S_baseline_v2_midgeom_h_261220_seed2025/model_final.pth.tar',
    'r': 'checkpoints/zznet-S_baseline_v3_pair_r_261222_seed2025/model_final.pth.tar',
    's': 'checkpoints/zznet-S_baseline_v3_pair_s_261222_seed2025/model_final.pth.tar',
    't': 'checkpoints/zznet-S_baseline_v3_pair_t_261222_seed2025/model_final.pth.tar',
}
CFG_OF = {
    'baseline': BASE_CFG,
    'd2b': D2B_CFG,
    'h': MIDGEOM_H_CFG,
    'r': PAIR_R_CFG,
    's': PAIR_S_CFG,
    't': PAIR_T_CFG,
}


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
    pts = np.asarray(keypoints, dtype=np.float32)
    if pts.ndim == 2:
        pts = pts[None]
    hms = [hm_gen(pts[b]).astype(np.float32) for b in range(pts.shape[0])]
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


def _nparams(module):
    return int(sum(p.numel() for p in module.parameters()))


def _finite_nonzero(t):
    return t is not None and bool(torch.isfinite(t).all()) and float(t.abs().max()) > 0.0


def _load_ckpt(path):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(raw, dict) and 'state_dict' in raw:
        raw = raw['state_dict']
    return raw


def default_points():
    pts = np.array([
        [0.30, 0.32], [0.34, 0.55], [0.62, 0.31], [0.66, 0.56],
        [0.28, 0.70], [0.40, 0.74], [0.60, 0.71], [0.72, 0.75],
        [0.50, 0.22], [0.22, 0.48], [0.78, 0.48],
    ], dtype=np.float32)
    return pts


def build_checks(device):
    results = {'checks': {}, 'device': str(device), 'params': {}, 'flops': {}}
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)

    c_split = load_cfg(SPLIT_CFG)
    c_affine = load_cfg(AFFINE_CFG)
    c_r = load_cfg(PAIR_R_CFG)
    c_s = load_cfg(PAIR_S_CFG)
    c_t = load_cfg(PAIR_T_CFG)
    c_d2b = load_cfg(D2B_CFG)
    c_base = load_cfg(BASE_CFG)
    c_h = load_cfg(MIDGEOM_H_CFG)
    c_q = load_cfg(JOINT_Q_CFG)
    hm_gen = make_hm_gen(c_split)
    pts = default_points()
    G1, p1 = make_targets(c_split, hm_gen, pts)
    G2, p2 = make_targets(c_split, hm_gen, np.stack([pts, pts + 0.01], axis=0))

    # ------------------------------------------------------------------
    # 1. Config parse, isolation, historical compatibility
    # ------------------------------------------------------------------
    recipe_ok = (
        c_split.MODE == 'research' and c_affine.MODE == 'research'
        and c_split.SEED == 2025 and c_affine.SEED == 2025
        and c_split.EXP_NAME == 'zznet-S_baseline_v3_pair_split_261223_seed2025'
        and c_affine.EXP_NAME == 'zznet-S_baseline_v3_pair_affine_261223_seed2025'
        and c_split.MODEL.HEAD.PAIR_VARIANT == 'split'
        and c_affine.MODEL.HEAD.PAIR_VARIANT == 'affine'
        and c_split.MODEL.HEAD.R_ENABLE is False
        and c_affine.MODEL.HEAD.R_ENABLE is False
        and c_split.MODEL.HEAD.R_DYNAMIC_POSITION is False
        and c_affine.MODEL.HEAD.R_WITH_MIDGEOM_H is False
        and float(c_split.MODEL.HEAD.R_PAIR_WEIGHT) == 0.10
        and float(c_affine.MODEL.HEAD.R_ASSIGN_WEIGHT) == 0.25
        and c_split.MODEL.HEAD.LOSS_FACTORS == [1.0]
        and c_split.MODEL.HEAD.LOSS_NUMS == [1]
        and c_split.TEST.PAIR_DIAGNOSTIC is True
        and c_affine.TEST.PAIR_DIAGNOSTIC is True
        and c_split.TEST.POSE_PROTOCOL == 'spnv3'
        and c_split.MIDDLE_SUPERVISION.ENABLE is False
        and c_split.TRAIN.END_EPOCH == 30
        and c_split.TRAIN.IMAGES_PER_GPU == 32
        and c_split.AUTO_RESUME is False
    )
    record('01_configs_parse', recipe_ok, {
        'split_exp': c_split.EXP_NAME, 'affine_exp': c_affine.EXP_NAME})

    fs, fa, fr = flatten_cfg(c_split), flatten_cfg(c_affine), flatten_cfg(c_r)
    changed_sr = sorted(k for k in set(fs) | set(fr)
                        if k in fs and k in fr and fs.get(k) != fr.get(k))
    allowed_vs_r = {
        'EXP_NAME', 'MODEL.HEAD.R_ENABLE', 'MODEL.HEAD.PAIR_VARIANT',
        'MODEL.HEAD.R_CONTEXT_DIM', 'TEST.PAIR_DIAGNOSTIC',
        'MODEL.HEAD.R_DYNAMIC_POSITION', 'MODEL.HEAD.R_WITH_MIDGEOM_H',
        'MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT',
    }
    # R yaml may omit PAIR_VARIANT / R_DYNAMIC_POSITION / ATTACHMENT defaults.
    record('01b_split_vs_r_declared_diffs',
           set(changed_sr) <= allowed_vs_r, {'changed': changed_sr})

    rejected = {}
    cases = {
        'baseline_mode': (SPLIT_CFG, ['MODE', 'baseline']),
        'stack_r': (SPLIT_CFG, ['MODEL.HEAD.R_ENABLE', 'True']),
        'stack_s': (SPLIT_CFG, ['MODEL.HEAD.R_DYNAMIC_POSITION', 'True']),
        'stack_t': (SPLIT_CFG, ['MODEL.HEAD.R_WITH_MIDGEOM_H', 'True']),
        'stack_middle': (SPLIT_CFG, ['MIDDLE_SUPERVISION.ENABLE', 'True']),
        'stack_q': (SPLIT_CFG, ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q']),
        'stack_consistency': (SPLIT_CFG, ['CONSISTENCY.ENABLE', 'True']),
        'stack_distill': (SPLIT_CFG, ['DISTILL.ENABLE', 'True']),
        'stack_fuse': (SPLIT_CFG, ['MODEL.HEAD.HEATMAP_FUSE', 'mdfuse']),
        'pretrain_file': (SPLIT_CFG, ['MODEL.PRETRAIN_FILE', 'checkpoints/x.pth.tar']),
        'probe_on': (SPLIT_CFG, ['TEST.PROBE_ENABLE', 'True']),
        'ransac_on': (SPLIT_CFG, ['TEST.PNP_RANSAC', 'True']),
        'bad_variant': (SPLIT_CFG, ['MODEL.HEAD.PAIR_VARIANT', 'static']),
        'affine_stack_r': (AFFINE_CFG, ['MODEL.HEAD.R_ENABLE', 'True']),
    }
    for label, (path, opts) in cases.items():
        try:
            load_cfg(path, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    record('01c_invalid_and_stacked_rejected', all(rejected.values()), rejected)

    hist_ok = (
        c_base.MODE == 'baseline' and c_d2b.MODE == 'baseline'
        and c_base.MODEL.HEAD.PAIR_VARIANT == 'none'
        and c_d2b.MODEL.HEAD.PAIR_VARIANT == 'none'
        and c_r.MODEL.HEAD.R_ENABLE is True
        and c_r.MODEL.HEAD.PAIR_VARIANT == 'none'
        and c_s.MODEL.HEAD.R_DYNAMIC_POSITION is True
        and c_t.MODEL.HEAD.R_WITH_MIDGEOM_H is True
        and c_h.MODEL.HEAD.R_ENABLE is False
        and c_q.MODEL.HEAD.HEATMAP_LOSS == 'mse_joint_q'
        and c_q.MODEL.HEAD.PAIR_VARIANT == 'none'
    )
    record('01d_historical_configs_still_validate', hist_ok)

    # ------------------------------------------------------------------
    # 2-6. Build, shapes, reconstruction, init, params
    # ------------------------------------------------------------------
    model_split, c_split_built = build_model(c_split, seed=2025, pretrained=False)
    rng_after_split = torch.random.get_rng_state()
    probe_split = torch.rand(4)
    model_affine, c_affine_built = build_model(c_affine, seed=2025, pretrained=False)
    rng_after_affine = torch.random.get_rng_state()
    probe_affine = torch.rand(4)
    head_split = model_split.heads[0]
    head_affine = model_affine.heads[0]
    factory_ok = (
        isinstance(head_split, ViTPosePairHead)
        and isinstance(head_split, PairSplitHead) is False
        and head_split.variant == 'split'
        and head_affine.variant == 'affine'
        and isinstance(build_head('heatmap', 384, c_split, 0), ViTPosePairHead)
        and isinstance(build_head('heatmap', 384, c_r, 0), ViTPosePairRHead)
        and isinstance(build_head('heatmap', 384, c_d2b, 0), ViTPoseHead)
        and 'keypoints' in model_split.head_target_keys
        and 'keypoints' in model_affine.head_target_keys
        and 'keypoints' not in model_split.head_target_keys[:0]
    )
    # PairSplitHead is a thin subclass; factory currently returns ViTPosePairHead.
    factory_ok = (
        isinstance(head_split, ViTPosePairHead) and head_split.variant == 'split'
        and isinstance(head_affine, ViTPosePairHead) and head_affine.variant == 'affine'
        and isinstance(build_head('heatmap', 384, c_r, 0), ViTPosePairRHead)
        and isinstance(build_head('heatmap', 384, c_d2b, 0), ViTPoseHead)
        and not isinstance(build_head('heatmap', 384, c_d2b, 0), ViTPosePairHead)
        and 'keypoints' in model_split.head_target_keys
        and 'keypoints' in model_affine.head_target_keys
    )
    record('02_factory_and_target_whitelist', factory_ok, {
        'split_keys': list(model_split.head_target_keys),
        'affine_variant': head_affine.variant})

    feats1 = torch.randn(1, 384, 28, 28)
    feats2 = torch.randn(2, 384, 28, 28)
    parts_s = head_split._forward_parts([feats1])
    parts_a = head_affine._forward_parts([feats1])
    shape_ok = (
        tuple(parts_s['S'].shape) == (1, 4, 112, 112)
        and tuple(parts_s['A'].shape) == (1, 3, 112, 112)
        and tuple(parts_s['D_low'].shape) == (1, 4, 56, 56)
        and tuple(parts_s['D'].shape) == (1, 4, 112, 112)
        and tuple(parts_s['H'].shape) == (1, 11, 112, 112)
        and tuple(parts_a['theta'].shape) == (1, 4, 3)
        and tuple(parts_a['D'].shape) == (1, 4, 112, 112)
        and tuple(parts_a['H'].shape) == (1, 11, 112, 112)
        and tuple(head_affine.identity.coordinate_grid.shape) == (3, 112, 112)
        and head_affine.identity.coordinate_grid.requires_grad is False
        and 'coordinate_grid' not in dict(head_affine.named_parameters())
    )
    record('03_branch_shapes', shape_ok, {
        'split_H': list(parts_s['H'].shape),
        'affine_theta': list(parts_a['theta'].shape)})

    H_s, S_s, P_s, A_s = parts_s['H'], parts_s['S'], parts_s['P'], parts_s['A']
    recon_ok = True
    recon_detail = {}
    for parts in (parts_s, parts_a):
        H, S, A = parts['H'], parts['S'], parts['A']
        sum_err = float((H[:, list(PAIR_I)] + H[:, list(PAIR_J)] - S).detach().abs().max())
        att_err = float((H[:, 8:11] - A).detach().abs().max())
        order = reconstruct_heatmaps(S, parts['P'], A)
        order_err = float((H - order).detach().abs().max())
        recon_ok = recon_ok and sum_err < 1e-6 and att_err < 1e-6 and order_err < 1e-6
        recon_detail[parts is parts_s and 'split' or 'affine'] = {
            'sum_err': sum_err, 'att_err': att_err, 'order_err': order_err}
    # Channel restore: H_I occupies original I indices.
    hi = H_s[:, list(PAIR_I)]
    recon_ok = recon_ok and torch.allclose(hi, S_s * P_s, atol=1e-6)
    record('04_reconstruction_order_and_sum', recon_ok, recon_detail)

    pos_equal = all(
        torch.equal(a, b) for a, b in zip(
            head_split.position.state_dict().values(),
            head_affine.position.state_dict().values()))
    bb_equal = all(
        torch.equal(a, b) for a, b in zip(
            model_split.backbone.state_dict().values(),
            model_affine.backbone.state_dict().values()))
    rng_ok = torch.equal(rng_after_split, rng_after_affine) and torch.equal(
        probe_split, probe_affine)
    shared_params = set(id(p) for p in head_split.position.parameters()) & set(
        id(p) for p in head_split.identity.parameters())
    record('05_shared_init_and_rng', pos_equal and bb_equal and rng_ok
           and len(shared_params) == 0, {
               'pos_equal': pos_equal, 'backbone_equal': bb_equal,
               'rng_equal': rng_ok})

    n_bb_s = _nparams(model_split.backbone)
    n_pos = _nparams(head_split.position)
    n_id_s = _nparams(head_split.identity)
    n_id_a = _nparams(head_affine.identity)
    n_split = _nparams(model_split)
    n_affine = _nparams(model_affine)
    params_ok = (
        n_bb_s == BACKBONE_PARAMS
        and n_pos == POSITION_PARAMS
        and n_id_s == SPLIT_ID_PARAMS
        and n_id_a == AFFINE_ID_PARAMS
        and n_split == SPLIT_PARAMS
        and n_affine == AFFINE_PARAMS
        and n_split <= 25_000_000 and n_affine <= 25_000_000
        and _nparams(head_affine.position) == POSITION_PARAMS
    )
    results['params'] = {
        'backbone': n_bb_s, 'position': n_pos,
        'split_identity': n_id_s, 'affine_identity': n_id_a,
        'split_total': n_split, 'affine_total': n_affine,
    }
    record('06_parameter_counts', params_ok, results['params'])

    grid = head_affine.identity.coordinate_grid
    grid_ok = (
        torch.equal(grid, make_affine_coordinate_grid(112))
        and abs(float(grid[0, 0, 0]) + 1.0) < 1e-6
        and abs(float(grid[1, 0, 0]) + 1.0) < 1e-6
        and abs(float(grid[0, 0, -1]) - 1.0) < 1e-6
        and abs(float(grid[1, -1, 0]) - 1.0) < 1e-6
        and abs(float(grid[0, -1, -1]) - 1.0) < 1e-6
        and abs(float(grid[1, -1, -1]) - 1.0) < 1e-6
        and torch.allclose(grid[2], torch.ones(112, 112))
        and abs(float(grid[0, 0, 1]) - (2.0 / 111.0 - 1.0)) < 1e-6
    )
    split_interp_ok = True
    with torch.no_grad():
        d_low = parts_s['D_low']
        d_ref = F.interpolate(d_low.float(), size=(112, 112),
                              mode='bilinear', align_corners=True)
        p_ref = torch.sigmoid(d_ref)
        split_interp_ok = (
            torch.allclose(parts_s['D'], d_ref, atol=1e-6)
            and torch.allclose(parts_s['P'], p_ref, atol=1e-6)
            and not torch.allclose(
                parts_s['P'],
                F.interpolate(torch.sigmoid(d_low.float()), size=(112, 112),
                              mode='bilinear', align_corners=True),
                atol=1e-5)
        )
    record('06b_split_interp_then_sigmoid_and_affine_grid',
           grid_ok and split_interp_ok,
           {'grid_ok': grid_ok, 'split_interp_ok': split_interp_ok})

    # ------------------------------------------------------------------
    # 7. Loss matches original R math
    # ------------------------------------------------------------------
    head_r = build_head('heatmap', 384, c_r, 0)
    head_r.eval()
    r_parts = head_r._forward_parts([feats1])
    loss_mse = LossHeatmapMSE()
    core = compute_pair_core_losses(
        r_parts['H'], r_parts['S'], r_parts['D'], G1, p1, loss_mse)
    r_total, r_items = head_r._training_loss(r_parts, G1, p1)
    loss_match = (
        abs(float(core['l_main'].detach()) - float(r_items['r_main'])) < 1e-6
        and abs(float(core['l_pair'].detach()) - float(r_items['r_pair'])) < 1e-6
        and abs(float(core['l_assign'].detach()) - float(r_items['r_assign'])) < 1e-6
        and abs(float(r_total.detach()) - float(
            core['l_main'].detach() + 0.10 * core['l_pair'].detach()
            + 0.25 * core['l_assign'].detach())) < 1e-6
    )
    # New heads use the same core on their own S/D/H.
    split_loss, split_items = head_split( [feats1], heatmap=G1, keypoints=p1)
    core_s = compute_pair_core_losses(
        parts_s['H'], parts_s['S'], parts_s['D'], G1, p1, loss_mse)
    loss_match = loss_match and (
        abs(float(split_items['pair_main']) - float(core_s['l_main'].detach())) < 1e-6
        and abs(float(split_items['pair_position']) - float(core_s['l_pair'].detach())) < 1e-6
        and abs(float(split_items['pair_assignment']) - float(core_s['l_assign'].detach())) < 1e-6
        and abs(float(split_loss.detach()) - float(
            core_s['l_main'].detach() + 0.10 * core_s['l_pair'].detach()
            + 0.25 * core_s['l_assign'].detach())) < 1e-6
        and 'r_empty_pool_ratio' not in split_items
        and 'nonempty' not in parts_s
    )
    record('07_loss_matches_original_r_math', loss_match, {
        'r_main': float(r_items['r_main']),
        'core_main': float(core['l_main'].detach()),
        'split_total': float(split_loss.detach())})

    # ------------------------------------------------------------------
    # 8. Forward/backward gradients
    # ------------------------------------------------------------------
    def _grad_check(model, images, G, p):
        model = model.to(device).train()
        images = images.to(device)
        G = G.to(device)
        p = p.to(device)
        model.zero_grad(set_to_none=True)
        loss, items = model(images, is_train=True, gpu=device,
                            heatmap=G, keypoints=p)
        loss.backward()
        head = model.heads[0]
        bb_g = next(model.backbone.parameters()).grad
        pos_g = head.position.position_head.weight.grad
        if head.variant == 'split':
            id_g = head.identity.identity_output.weight.grad
        else:
            id_g = head.identity.geometry_fc2.weight.grad
        return {
            'loss_finite': bool(torch.isfinite(loss)),
            'bb': _finite_nonzero(bb_g),
            'pos': _finite_nonzero(pos_g),
            'id': _finite_nonzero(id_g),
            'items_finite': all(math.isfinite(float(v)) for v in items.values()),
        }

    imgs1 = torch.randn(1, 3, 448, 448)
    imgs2 = torch.randn(2, 3, 448, 448)
    g_split_b1 = _grad_check(model_split, imgs1, G1, p1)
    g_affine_b1 = _grad_check(model_affine, imgs1, G1, p1)
    model_split_b2, _ = build_model(c_split, seed=2025, pretrained=False)
    model_affine_b2, _ = build_model(c_affine, seed=2025, pretrained=False)
    g_split_b2 = _grad_check(model_split_b2, imgs2, G2, p2)
    g_affine_b2 = _grad_check(model_affine_b2, imgs2, G2, p2)
    grad_ok = all(all(v.values()) for v in
                  (g_split_b1, g_affine_b1, g_split_b2, g_affine_b2))
    record('08_forward_backward_gradients', grad_ok, {
        'split_b1': g_split_b1, 'affine_b1': g_affine_b1,
        'split_b2': g_split_b2, 'affine_b2': g_affine_b2})

    # Identity branch reads only V: scramble would-be extra features unused.
    extra = torch.randn(1, 384, 28, 28)
    head_split_cpu = build_head('heatmap', 384, c_split, 0).eval()
    with torch.no_grad():
        h_a = head_split_cpu.decode([feats1])
        h_b = head_split_cpu.decode([feats1, extra])
    record('08b_identity_reads_only_final_feature',
           torch.equal(h_a, h_b) or torch.allclose(h_a, h_b),
           {'max_diff': float((h_a - h_b).detach().abs().max())})

    # ------------------------------------------------------------------
    # 9. Edge cases
    # ------------------------------------------------------------------
    def _edge(head, pts_e):
        G_e, p_e = make_targets(c_split, hm_gen, pts_e)
        head = head.to(device).train()
        head.zero_grad(set_to_none=True)
        loss_e, items_e = head([feats1.to(device)], heatmap=G_e.to(device),
                               keypoints=p_e.to(device))
        loss_e.backward()
        parts_e = head._forward_parts([feats1.to(device)])
        sum_e = float((parts_e['H'][:, list(PAIR_I)]
                       + parts_e['H'][:, list(PAIR_J)]
                       - parts_e['S']).detach().abs().max())
        finite = bool(torch.isfinite(loss_e)) and sum_e < 1e-5 and all(
            math.isfinite(float(v)) for v in items_e.values())
        grads_finite = all(p.grad is None or torch.isfinite(p.grad).all()
                           for p in head.parameters())
        return finite and grads_finite, {
            'loss': float(loss_e.detach()), 'sum_err': sum_e,
            'valid': float(items_e['pair_valid_count']),
            'assign': float(items_e['pair_assignment']),
        }

    edge_ok = True
    edge_detail = {}
    for variant, cfg_v in (('split', c_split), ('affine', c_affine)):
        head_e = build_head('heatmap', 384, cfg_v, 0)
        pts_near = pts.copy()
        pts_near[PAIR_J[0]] = pts_near[PAIR_I[0]] + np.array([0.002, 0.002],
                                                             dtype=np.float32)
        pts_overlap = pts.copy()
        pts_overlap[PAIR_J[1]] = pts_overlap[PAIR_I[1]]
        pts_one = pts.copy()
        pts_one[PAIR_J[2], 0] = 1.05
        pts_both = pts.copy()
        pts_both[PAIR_I[3]] = np.array([1.05, 1.05], dtype=np.float32)
        pts_both[PAIR_J[3]] = np.array([-0.05, -0.05], dtype=np.float32)
        pts_empty = np.full((11, 2), 1.02, dtype=np.float32)
        for name, pts_case in (('near', pts_near), ('overlap', pts_overlap),
                               ('one_out', pts_one), ('both_out', pts_both),
                               ('empty', pts_empty)):
            this_ok, detail = _edge(head_e, pts_case)
            if name == 'empty':
                this_ok = this_ok and detail['valid'] == 0.0 and detail['assign'] == 0.0
            edge_ok = edge_ok and this_ok
            edge_detail[f'{variant}_{name}'] = detail
        # Extreme identity logits.
        head_ext = build_head('heatmap', 384, cfg_v, 0).to(device).train()
        with torch.no_grad():
            if variant == 'split':
                head_ext.identity.identity_output.bias.fill_(100.0)
                head_ext.identity.identity_output.weight.zero_()
            else:
                head_ext.identity.geometry_fc2.bias.fill_(100.0)
                head_ext.identity.geometry_fc2.weight.zero_()
        head_ext.zero_grad(set_to_none=True)
        loss_ext, items_ext = head_ext(
            [feats1.to(device)], heatmap=G1.to(device), keypoints=p1.to(device))
        loss_ext.backward()
        ext_ok = bool(torch.isfinite(loss_ext)) and all(
            math.isfinite(float(v)) for v in items_ext.values())
        edge_ok = edge_ok and ext_ok
        edge_detail[f'{variant}_extreme'] = {'loss': float(loss_ext.detach())}
    record('09_edge_overlap_oob_empty_extreme_finite', edge_ok, edge_detail)

    # ------------------------------------------------------------------
    # 10. Affine theoretical Gaussian reconstruction
    # ------------------------------------------------------------------
    mu_i = np.array([0.40, 0.45], dtype=np.float32)
    mu_j = np.array([0.58, 0.52], dtype=np.float32)
    pts_th = pts.copy()
    pts_th[PAIR_I[0]] = mu_i
    pts_th[PAIR_J[0]] = mu_j
    G_th, _ = make_targets(c_split, hm_gen, pts_th)
    G_i = G_th[0, PAIR_I[0]]
    G_j = G_th[0, PAIR_J[0]]
    xy_i = normalized_to_heatmap(
        mu_i, c_split.DATASET.INPUT_SIZE, (112, 112), True, reflect=False)
    xy_j = normalized_to_heatmap(
        mu_j, c_split.DATASET.INPUT_SIZE, (112, 112), True, reflect=False)
    sigma = float(c_split.DATASET.SIGMA)
    dmu = np.asarray(xy_i, dtype=np.float64) - np.asarray(xy_j, dtype=np.float64)
    mid = 0.5 * (np.asarray(xy_i, dtype=np.float64) + np.asarray(xy_j, dtype=np.float64))
    scale = 111.0 / 2.0
    a = float(dmu[0] * scale / (sigma ** 2))
    b = float(dmu[1] * scale / (sigma ** 2))
    mid_n = 2.0 * mid / 111.0 - 1.0
    c0 = float(-(a * mid_n[0] + b * mid_n[1]))
    grid_np = make_affine_coordinate_grid(112)
    D_th = a * grid_np[0] + b * grid_np[1] + c0
    P_th = torch.sigmoid(D_th)
    T_th = G_i + G_j
    support = T_th > 1e-3
    P_ideal = torch.where(T_th > 0, G_i / torch.clamp(T_th, min=1e-12),
                          torch.full_like(T_th, 0.5))
    p_err = float((P_th[support] - P_ideal[support]).abs().max()) if bool(support.any()) else 1.0
    H_i = T_th * P_th
    H_j = T_th * (1.0 - P_th)
    h_err = float(torch.max((H_i - G_i).abs().max(), (H_j - G_j).abs().max()))
    # Truncated windows: allow a modest approximation error on the support.
    theory_ok = p_err < 0.08 and h_err < 0.08 and bool(support.any())
    record('10_affine_theoretical_gaussian_identity', theory_ok, {
        'p_err_support': p_err, 'h_err': h_err,
        'theta': [a, b, c0],
        'mu_i_hm': [float(xy_i[0]), float(xy_i[1])],
        'mu_j_hm': [float(xy_j[0]), float(xy_j[1])]})

    # ------------------------------------------------------------------
    # 11. FP32 / BF16
    # ------------------------------------------------------------------
    fp32_ok = True
    for cfg_v in (c_split, c_affine):
        model_fp, _ = build_model(cfg_v, seed=2025, pretrained=False)
        model_fp = model_fp.to(device).train()
        loss_fp, items_fp = model_fp(
            imgs1.to(device), is_train=True, gpu=device,
            heatmap=G1.to(device), keypoints=p1.to(device))
        loss_fp.backward()
        fp32_ok = fp32_ok and bool(torch.isfinite(loss_fp)) and all(
            math.isfinite(float(v)) for v in items_fp.values())
    bf16_ok = False
    bf_detail = {'reason': 'no CUDA BF16'}
    if device.type == 'cuda' and torch.cuda.is_bf16_supported():
        bf16_ok = True
        bf_detail = {}
        for name, cfg_v in (('split', c_split), ('affine', c_affine)):
            model_bf, _ = build_model(cfg_v, seed=2025, pretrained=False)
            model_bf = model_bf.to(device).train()
            model_bf.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                loss_bf, items_bf = model_bf(
                    imgs1.to(device), is_train=True, gpu=device,
                    heatmap=G1.to(device), keypoints=p1.to(device))
            loss_bf.backward()
            parts_bf = model_bf.heads[0]._forward_parts(
                [model_bf.backbone(imgs1.to(device))[0]])
            this_ok = (
                bool(torch.isfinite(loss_bf))
                and parts_bf['H'].dtype == torch.float32
                and parts_bf['D'].dtype == torch.float32
                and parts_bf['P'].dtype == torch.float32
                and all(math.isfinite(float(v)) for v in items_bf.values())
                and all(p.grad is None or torch.isfinite(p.grad).all()
                        for p in model_bf.parameters())
            )
            if name == 'affine':
                this_ok = this_ok and parts_bf['theta'].dtype == torch.float32
            bf16_ok = bf16_ok and this_ok
            bf_detail[name] = {
                'H_dtype': str(parts_bf['H'].dtype),
                'loss': float(loss_bf.detach()),
            }
    record('11_fp32_and_bf16_finite', fp32_ok and bf16_ok, {
        'fp32_ok': fp32_ok, 'bf16': bf_detail})

    # ------------------------------------------------------------------
    # 12-13. Eval independent of GT; single backbone forward
    # ------------------------------------------------------------------
    model_eval, _ = build_model(c_split, seed=2025, pretrained=False)
    model_eval = model_eval.to(device).eval()
    n_fwd = {'n': 0}

    def _hook(_m, _i, _o):
        n_fwd['n'] += 1

    handle = model_eval.backbone.register_forward_hook(_hook)
    with torch.no_grad():
        out_eval = model_eval(imgs1.to(device), is_train=False, gpu=device)[0]
        out_eval_gt = model_eval(
            imgs1.to(device), is_train=False, gpu=device,
            heatmap=G1.to(device) * 0 + 7.0,
            keypoints=p1.to(device) * 0)
        # is_train=False ignores targets; still confirm output unchanged.
        if isinstance(out_eval_gt, (list, tuple)):
            out_eval_gt = out_eval_gt[0]
    handle.remove()
    eval_ok = (
        tuple(out_eval.shape) == (1, 11, 112, 112)
        and torch.allclose(out_eval, out_eval_gt)
        and n_fwd['n'] == 2
    )
    record('12_eval_independent_of_gt', eval_ok, {
        'shape': list(out_eval.shape),
        'max_diff': float((out_eval - out_eval_gt).abs().max())})
    record('13_single_backbone_forward_per_call', n_fwd['n'] == 2, {
        'forwards_for_two_calls': n_fwd['n']})

    # ------------------------------------------------------------------
    # 14-15. Checkpoint reload and historical weights
    # ------------------------------------------------------------------
    reload_ok = True
    reload_detail = {}
    for name, cfg_v in (('split', c_split), ('affine', c_affine)):
        model_src, _ = build_model(cfg_v, seed=2025, pretrained=False)
        model_src = model_src.to(device).eval()
        with torch.no_grad():
            out_src = model_src(imgs1.to(device), is_train=False, gpu=device)[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, f'{name}.pth.tar')
            torch.save(model_src.state_dict(), path)
            fresh, _ = build_model(cfg_v, seed=999, pretrained=False)
            fresh.load_state_dict(torch.load(path, map_location='cpu',
                                             weights_only=False), strict=True)
            fresh = fresh.to(device).eval()
            with torch.no_grad():
                out_fresh = fresh(imgs1.to(device), is_train=False, gpu=device)[0]
        diff = float((out_src.cpu() - out_fresh.cpu()).abs().max())
        reload_ok = reload_ok and diff < 1e-6
        reload_detail[name] = {'max_diff': diff}
        stripped = model_src.strip_training_only_heads()
        reload_ok = reload_ok and stripped.heads[0] is model_src.heads[0]
    record('14_checkpoint_strict_reload', reload_ok, reload_detail)

    hist_load = {}
    hist_ok_load = True
    for name, ckpt in CKPTS.items():
        path = _abs(ckpt)
        cfg_h = load_cfg(CFG_OF[name])
        model_h, _ = build_model(cfg_h, seed=2025, pretrained=False)
        if not os.path.isfile(path):
            hist_load[name] = 'missing'
            hist_ok_load = False
            continue
        try:
            model_h.load_state_dict(_load_ckpt(path), strict=True)
            hist_load[name] = 'strict_load_ok'
        except Exception as exc:
            hist_load[name] = f'{type(exc).__name__}: {str(exc)[:80]}'
            hist_ok_load = False
    # New models must not silently accept an R checkpoint.
    model_new, _ = build_model(c_split, seed=2025, pretrained=False)
    r_into_split_fails = False
    if os.path.isfile(_abs(CKPTS['r'])):
        try:
            model_new.load_state_dict(_load_ckpt(_abs(CKPTS['r'])), strict=True)
        except Exception:
            r_into_split_fails = True
    record('15_historical_weight_compat', hist_ok_load and r_into_split_fails,
           {'loads': hist_load, 'r_into_split_fails': r_into_split_fails})

    # ------------------------------------------------------------------
    # 16. Optimizer includes identity branch
    # ------------------------------------------------------------------
    opt_ok = True
    opt_detail = {}
    for name, cfg_v in (('split', c_split), ('affine', c_affine)):
        model_o, cc = build_model(cfg_v, seed=2025, pretrained=False)
        opt = get_optimizer(cc, model_o)
        opt_ids = {id(p) for group in opt.param_groups for p in group['params']}
        id_params = list(model_o.heads[0].identity.parameters())
        pos_params = list(model_o.heads[0].position.parameters())
        this_ok = all(id(p) in opt_ids for p in id_params + pos_params)
        opt_ok = opt_ok and this_ok
        opt_detail[name] = {
            'identity_in_opt': this_ok,
            'n_identity': len(id_params),
        }
    record('16_optimizer_includes_identity_and_position', opt_ok, opt_detail)

    # ------------------------------------------------------------------
    # 17. Cost includes identity branch
    # ------------------------------------------------------------------
    model_s_cpu, _ = build_model(c_split, seed=2025, pretrained=False)
    model_a_cpu, _ = build_model(c_affine, seed=2025, pretrained=False)
    counts_s = parameter_counts(model_s_cpu)
    counts_a = parameter_counts(model_a_cpu)
    flops_s = count_flops(model_s_cpu, c_split_built, torch.device('cpu'),
                          input_size=(448, 448))
    flops_a = count_flops(model_a_cpu, c_affine_built, torch.device('cpu'),
                          input_size=(448, 448))
    cost_ok = (
        counts_s['params_inference_total'] == SPLIT_PARAMS
        and counts_a['params_inference_total'] == AFFINE_PARAMS
        and counts_s['params_training_only'] == 0
        and counts_a['params_training_only'] == 0
        and counts_s['params']['heads'] == POSITION_PARAMS + SPLIT_ID_PARAMS
        and counts_a['params']['heads'] == POSITION_PARAMS + AFFINE_ID_PARAMS
        and flops_s is not None and flops_a is not None
        and int(flops_s) > 0 and int(flops_a) > 0
    )
    results['flops'] = {'split': flops_s, 'affine': flops_a,
                        'baseline_ref': 48070150144}
    record('17_cost_includes_identity_branch', cost_ok, {
        'params_s': counts_s, 'params_a': counts_a,
        'flops_s': flops_s, 'flops_a': flops_a})

    results['all_passed'] = bool(ok)
    results['n_checks'] = len(results['checks'])
    results['n_passed'] = sum(1 for v in results['checks'].values() if v['pass'])
    return results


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
    out = build_checks(device)
    text = json.dumps(out, indent=2)
    print(text)
    if args.json:
        path = _abs(args.json)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as handle:
            handle.write(text + '\n')
    if not out['all_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
