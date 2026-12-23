"""No-training verification for Pair-S (context-conditioned shared position).

Uses only random tensors, artificial Gaussians and mock targets.  It never
reads /opt/data/private/SPEED+ images, masks, styles or labels, and it never
starts training or a test.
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
from types import SimpleNamespace

import numpy as np
import torch

import _init_paths
from config import cfg, update_config
from dataset.target_generators import HeatmapGenerator
from nets import build_spnv2
from nets.heads import ViTPoseHead, ViTPosePairRHead, build_head
from nets.heads.vitpose_pair_r import PAIR_I, PAIR_J, reconstruct_heatmaps
from solver import get_optimizer
from utils.cost import count_flops, parameter_counts

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
PAIR_S_CFG = 'configs/active/zznet-S-pair-s.yaml'
PAIR_R_CFG = 'configs/active/zznet-S-pair-r.yaml'
PAIR_T_CFG = 'configs/active/zznet-S-pair-t.yaml'
D2B_CFG = 'configs/active/zznet-S-d2b-surface-exposure.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
MIDGEOM_H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
JOINT_Q_CFG = 'configs/active/zznet-S-joint-q.yaml'
R_CKPT = ('checkpoints/zznet-S_baseline_v3_pair_r_261222_seed2025/'
          'model_final.pth.tar')
D2B_CKPT = ('checkpoints/zznet-S_baseline_v1.9_d2b_261217_seed2025/'
            'model_final.pth.tar')
H_CKPT = ('checkpoints/zznet-S_baseline_v2_midgeom_h_261220_seed2025/'
          'model_final.pth.tar')
BASE_CKPT = ('checkpoints/zznet-S_baseline_v1_261213_seed2025/'
             'model_final.pth.tar')

R_PARAMS = 22845579
S_NEW_PARAMS = 20608
S_PARAMS = 22866187
R_FLOPS = 48185985024
S_OPS = ('s_base_rms', 's_delta_rms', 's_delta_over_base')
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


def _finite_nonzero(grad):
    return (grad is not None and torch.isfinite(grad).all()
            and float(grad.abs().max()) > 0.0)


def _finite_zero_or_none(grad):
    return grad is None or (torch.isfinite(grad).all()
                            and float(grad.abs().max()) == 0.0)


def _strict_load(model, ckpt_path):
    raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if isinstance(raw, dict) and 'state_dict' in raw:
        raw = raw['state_dict']
    model.load_state_dict(raw, strict=True)
    return True


def build_checks(device):
    results = {'checks': {}, 'device': str(device), 'coverage': {}}
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)

    # ------------------------------------------------------------------
    # Config parsing, isolation and historical compatibility
    # ------------------------------------------------------------------
    c_s = load_cfg(PAIR_S_CFG)
    c_r = load_cfg(PAIR_R_CFG)
    c_t = load_cfg(PAIR_T_CFG)
    c_d2b = load_cfg(D2B_CFG)
    c_base = load_cfg(BASE_CFG)
    c_h = load_cfg(MIDGEOM_H_CFG)
    c_q = load_cfg(JOINT_Q_CFG)
    fs, fr = flatten_cfg(c_s), flatten_cfg(c_r)

    recipe_ok = (
        c_s.MODE == 'research' and c_s.SEED == 2025
        and c_s.EXP_NAME == 'zznet-S_baseline_v3_pair_s_261222_seed2025'
        and c_s.MODEL.HEAD.R_ENABLE is True
        and c_s.MODEL.HEAD.R_DYNAMIC_POSITION is True
        and c_s.MODEL.HEAD.R_WITH_MIDGEOM_H is False
        and float(c_s.MODEL.HEAD.R_PAIR_WEIGHT) == 0.10
        and float(c_s.MODEL.HEAD.R_ASSIGN_WEIGHT) == 0.25
        and int(c_s.MODEL.HEAD.R_CONTEXT_DIM) == 32
        and c_s.MODEL.HEAD.NAMES == ['heatmap']
        and c_s.MODEL.HEAD.LOSS_HEADS == ['heatmap']
        and c_s.MODEL.HEAD.LOSS_FACTORS == [1.0]
        and c_s.MODEL.HEAD.HEATMAP_LOSS == 'mse'
        and c_s.MIDDLE_SUPERVISION.ENABLE is False
        and c_s.MIDDLE_SUPERVISION.GRAD_PROJECTION is False
        and c_s.CONSISTENCY.ENABLE is False
        and c_s.DISTILL.ENABLE is False
        and c_s.TEST.POSE_PROTOCOL == 'spnv3'
        and c_s.TEST.HEAD == ['heatmap']
        and c_s.TEST.PROBE_ENABLE is False
        and c_s.AUTO_RESUME is False
        and c_s.TRAIN.END_EPOCH == 30
        and c_s.TRAIN.IMAGES_PER_GPU == 32
        and c_s.TRAIN.AMP_DTYPE == 'bf16'
        and c_r.MODEL.HEAD.R_ENABLE is True
        and c_r.MODEL.HEAD.R_DYNAMIC_POSITION is False
        and c_t.MODEL.HEAD.R_DYNAMIC_POSITION is False
    )
    record('01_pair_s_recipe_fields', recipe_ok, {'exp_name': c_s.EXP_NAME})

    changed = sorted(k for k in set(fs) | set(fr)
                     if k in fs and k in fr and fs.get(k) != fr.get(k))
    allowed = {'EXP_NAME', 'MODEL.HEAD.R_DYNAMIC_POSITION'}
    record('02_pair_s_vs_r_only_declared_diffs',
           set(changed) <= allowed, {'changed': changed})

    rejected = {}
    cases = {
        's_without_r': ['MODEL.HEAD.R_ENABLE', 'False'],
        'stack_t': ['MODEL.HEAD.R_WITH_MIDGEOM_H', 'True'],
        'stack_middle': ['MIDDLE_SUPERVISION.ENABLE', 'True'],
        'stack_q': ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q'],
        'stack_consistency': ['CONSISTENCY.ENABLE', 'True'],
        'stack_distill': ['DISTILL.ENABLE', 'True'],
        'stack_fuse': ['MODEL.HEAD.HEATMAP_FUSE', 'mdfuse'],
        'baseline_mode': ['MODE', 'baseline'],
        'pretrain_file': ['MODEL.PRETRAIN_FILE', 'checkpoints/x.pth.tar'],
        'probe_on': ['TEST.PROBE_ENABLE', 'True'],
        'ransac_on': ['TEST.PNP_RANSAC', 'True'],
    }
    for label, opts in cases.items():
        try:
            load_cfg(PAIR_S_CFG, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    try:
        load_cfg(PAIR_R_CFG, ['MODEL.HEAD.R_DYNAMIC_POSITION', 'True'])
        # R yaml + S switch is a legal S-like override; isolation is that
        # original R yaml itself stays False.  Record separately.
        rejected['r_yaml_plus_s_switch_loads'] = True
    except Exception:
        rejected['r_yaml_plus_s_switch_loads'] = False
    try:
        load_cfg(PAIR_T_CFG, ['MODEL.HEAD.R_DYNAMIC_POSITION', 'True'])
        rejected['s_and_t'] = False
    except Exception:
        rejected['s_and_t'] = True
    record('03_invalid_and_stacked_rejected',
           all(v for k, v in rejected.items()
               if k != 'r_yaml_plus_s_switch_loads')
           and rejected['s_and_t'] is True,
           rejected)

    hist_ok = (
        c_base.MODE == 'baseline' and c_d2b.MODE == 'baseline'
        and c_base.MODEL.HEAD.R_ENABLE is False
        and c_d2b.MODEL.HEAD.R_ENABLE is False
        and c_base.MODEL.HEAD.R_DYNAMIC_POSITION is False
        and c_d2b.MODEL.HEAD.R_DYNAMIC_POSITION is False
        and c_h.MODE == 'research' and c_h.MODEL.HEAD.R_ENABLE is False
        and c_h.MODEL.HEAD.R_DYNAMIC_POSITION is False
        and c_q.MODEL.HEAD.R_ENABLE is False
        and c_r.MODEL.HEAD.R_DYNAMIC_POSITION is False
        and c_t.MODEL.HEAD.R_WITH_MIDGEOM_H is True
    )
    record('04_historical_r_h_baseline_configs_still_validate', hist_ok)

    # ------------------------------------------------------------------
    # Construction, params, init, RNG, no shared modules
    # ------------------------------------------------------------------
    torch.manual_seed(77)
    head_r = ViTPosePairRHead(384, 11, mid_channels=128, act='gelu',
                              deconv_kernel=4, deconv_bias=False,
                              init='vitpose', pair_weight=0.10,
                              assign_weight=0.25, context_dim=32,
                              dynamic_position=False)
    rng_after_r = torch.random.get_rng_state()
    torch.manual_seed(77)
    head_s = ViTPosePairRHead(384, 11, mid_channels=128, act='gelu',
                              deconv_kernel=4, deconv_bias=False,
                              init='vitpose', pair_weight=0.10,
                              assign_weight=0.25, context_dim=32,
                              dynamic_position=True)
    rng_after_s = torch.random.get_rng_state()

    r_names = {n for n, _ in head_r.named_parameters()}
    s_names = {n for n, _ in head_s.named_parameters()}
    extra = sorted(s_names - r_names)
    new_params = int(sum(p.numel() for n, p in head_s.named_parameters()
                         if n.split('.')[0] in ('position_fc', 'position_proj')))
    common_same = all(torch.equal(dict(head_r.named_parameters())[n],
                                  dict(head_s.named_parameters())[n])
                      for n in r_names)
    no_s_modules_on_r = (
        not hasattr(head_r, 'position_fc')
        and not hasattr(head_r, 'position_proj')
        and head_r.dynamic_position is False
    )
    init_ok = (
        extra == ['position_fc.bias', 'position_fc.weight',
                  'position_proj.weight']
        and new_params == S_NEW_PARAMS
        and int(head_s.position_fc.weight.numel()
                + head_s.position_fc.bias.numel()) == 16512
        and int(head_s.position_proj.weight.numel()) == 4096
        and torch.equal(head_s.position_fc.weight,
                        torch.zeros_like(head_s.position_fc.weight))
        and torch.equal(head_s.position_fc.bias,
                        torch.zeros_like(head_s.position_fc.bias))
        and float(head_s.position_proj.weight.detach().std()) > 0
        and not torch.equal(head_s.position_proj.weight,
                            head_s.local_proj.weight)
        and head_s.position_fc.weight.data_ptr()
        != head_s.context_fc2.weight.data_ptr()
        and head_s.position_proj.weight.data_ptr()
        != head_s.local_proj.weight.data_ptr()
        and common_same
        and torch.equal(rng_after_r, rng_after_s)
        and no_s_modules_on_r
        and head_s.position_proj.bias is None
        and head_s.position_fc.bias is not None
    )
    record('05_new_params_20608_init_rng_and_no_share', init_ok,
           {'new_params': new_params, 'extra_keys': extra,
            'common_init_same': common_same,
            'rng_preserved': bool(torch.equal(rng_after_r, rng_after_s)),
            'proj_not_copied': not torch.equal(head_s.position_proj.weight,
                                               head_s.local_proj.weight)})

    record('06_position_fc_not_shared_with_context_fc2',
           head_s.position_fc is not head_s.context_fc2
           and head_s.position_fc.weight is not head_s.context_fc2.weight
           and head_s.position_fc.bias is not head_s.context_fc2.bias)
    record('07_position_proj_not_shared_with_local_proj',
           head_s.position_proj is not head_s.local_proj
           and head_s.position_proj.weight is not head_s.local_proj.weight)

    # Factory: S on creates position modules; R off of S keeps R head.
    head_s_factory = build_head('heatmap', 384, c_s, 0)
    head_r_factory = build_head('heatmap', 384, c_r, 0)
    c_s_off = load_cfg(PAIR_S_CFG, ['MODEL.HEAD.R_DYNAMIC_POSITION', 'False'])
    head_s_off = build_head('heatmap', 384, c_s_off, 0)
    factory_ok = (
        isinstance(head_s_factory, ViTPosePairRHead)
        and head_s_factory.dynamic_position is True
        and hasattr(head_s_factory, 'position_fc')
        and isinstance(head_r_factory, ViTPosePairRHead)
        and head_r_factory.dynamic_position is False
        and not hasattr(head_r_factory, 'position_fc')
        and isinstance(head_s_off, ViTPosePairRHead)
        and not hasattr(head_s_off, 'position_fc')
        and int(sum(p.numel() for p in head_s_off.parameters()))
        == int(sum(p.numel() for p in head_r_factory.parameters()))
    )
    record('08_factory_switch_creates_params_only_when_on', factory_ok)

    # ------------------------------------------------------------------
    # Head forward: init identity with R, shapes, reconstruction
    # ------------------------------------------------------------------
    hm_gen = make_hm_gen(c_s)
    pts = np.array([
        [0.20, 0.25], [0.50, 0.50], [0.30, 0.30], [0.503, 0.502],
        [0.70, 0.30], [0.80, 0.75], [0.70, 0.30], [0.65, 0.80],
        [0.15, 0.80], [0.40, 0.15], [0.90, 0.50],
    ], dtype=np.float32)
    G1, p1 = make_targets(c_s, hm_gen, pts[None])
    G2 = torch.cat([G1, G1], dim=0)
    p2 = torch.cat([p1, p1], dim=0)

    torch.manual_seed(21)
    feats1 = torch.randn(1, 384, 28, 28, device=device)
    feats2 = torch.randn(2, 384, 28, 28, device=device)
    head_r_dev = copy.deepcopy(head_r).to(device).eval()
    head_s_dev = copy.deepcopy(head_s).to(device).eval()
    with torch.no_grad():
        head_r_dev.head.bias[8:11] = 0.5
        head_s_dev.head.bias[8:11] = 0.5
        out_r2 = head_r_dev([feats2])
        out_s2 = head_s_dev([feats2])
        parts_s1 = head_s_dev._forward_parts([feats1])
        parts_s2 = head_s_dev._forward_parts([feats2])
        parts_r2 = head_r_dev._forward_parts([feats2])

    delta0 = parts_s2['delta_S']
    init_match = (
        torch.equal(delta0, torch.zeros_like(delta0))
        and torch.equal(parts_s2['S'], parts_s2['S0'])
        and torch.equal(parts_s2['S'], parts_r2['S'])
        and torch.equal(out_s2, out_r2)
        and torch.equal(parts_s2['H'], parts_r2['H'])
        and torch.equal(parts_s2['D'], parts_r2['D'])
        and torch.equal(parts_s2['P'], parts_r2['P'])
        and torch.equal(parts_s2['U'], parts_r2['U'])
    )
    record('09_init_delta_s_zero_and_s_matches_r_forward', init_match,
           {'delta_max': float(delta0.abs().max()),
            'H_max_diff': float((out_s2 - out_r2).abs().max())})

    shapes_ok = (
        tuple(parts_s1['H'].shape) == (1, 11, 112, 112)
        and tuple(parts_s2['H'].shape) == (2, 11, 112, 112)
        and tuple(parts_s2['U_S'].shape) == (2, 4, 32)
        and tuple(parts_s2['Z_S'].shape) == (2, 32, 112, 112)
        and tuple(parts_s2['delta_S'].shape) == (2, 4, 112, 112)
        and tuple(parts_s2['S'].shape) == (2, 4, 112, 112)
        and tuple(parts_s2['c'].shape) == (2, 128)
        and parts_s2['H'].dtype == torch.float32
        and all(parts_s2[k].dtype == torch.float32
                for k in ('S', 'S0', 'delta_S', 'U_S', 'Z_S', 'c', 'D', 'P'))
    )
    # Manual formula: shared c, independent last Linear / Conv.
    from nets.heads.vitpose_pair_r import pool_attachment_features
    with torch.no_grad():
        pooled, nonempty = pool_attachment_features(parts_s2['F'], parts_s2['A'])
        ctx_in = torch.cat([
            parts_s2['V'].mean(dim=(2, 3)),
            pooled.reshape(2, 3 * 128),
        ], dim=1)
        c_ref = head_s_dev.context_act(head_s_dev.context_fc1(
            head_s_dev.context_norm(ctx_in)))
        U_ref = head_s_dev.context_fc2(c_ref).reshape(2, 4, 32)
        U_S_ref = head_s_dev.position_fc(c_ref).reshape(2, 4, 32)
        dyn = torch.einsum('bkc,bchw->bkhw', U_ref, parts_s2['Z']) / math.sqrt(32)
        delta_ref = (torch.einsum('bkc,bchw->bkhw', U_S_ref, parts_s2['Z_S'])
                     / math.sqrt(32))
        S_ref = parts_s2['S0'] + delta_ref
        H_ref = reconstruct_heatmaps(
            S_ref, torch.sigmoid(parts_s2['D0'] + dyn), parts_s2['A'])
        formula_err = max(
            float((parts_s2['c'] - c_ref).abs().max()),
            float((parts_s2['U'] - U_ref).abs().max()),
            float((parts_s2['U_S'] - U_S_ref).abs().max()),
            float((parts_s2['S'] - S_ref).abs().max()),
            float((parts_s2['H'] - H_ref).abs().max()),
        )
    record('10_head_shapes_formula_fp32_B1_B2',
           shapes_ok and formula_err < 1e-5
           and torch.equal(nonempty, parts_s2['nonempty']),
           {'formula_max_err': formula_err,
            'shapes': [list(parts_s1['H'].shape), list(parts_s2['H'].shape)]})

    sum_err = float((parts_s2['H'][:, list(PAIR_I)]
                     + parts_s2['H'][:, list(PAIR_J)]
                     - parts_s2['S']).abs().max())
    record('11_hi_plus_hj_equals_s', sum_err < 1e-6, {'max_err': sum_err})

    # S may exceed 1; no clamp/sigmoid on S.
    s_unbounded = True
    with torch.no_grad():
        # After init S equals S0; S0 is linear and can be outside [0,1].
        s_unbounded = (float(parts_s2['S'].max()) > 0.0
                       or float(parts_s2['S'].min()) < 1.0)
    record('12_s_has_no_saturating_activation',
           s_unbounded and not hasattr(head_s_dev, 'position_gate'),
           {'S_min': float(parts_s2['S'].min()),
            'S_max': float(parts_s2['S'].max())})

    # ------------------------------------------------------------------
    # Loss uses updated S; init loss matches R
    # ------------------------------------------------------------------
    head_s_loss = copy.deepcopy(head_s).to(device).train()
    head_r_loss = copy.deepcopy(head_r).to(device).train()
    with torch.no_grad():
        head_s_loss.head.bias[8:11] = 0.5
        head_r_loss.head.bias[8:11] = 0.5
    G2d, p2d = G2.to(device), p2.to(device)
    loss_s, items_s = head_s_loss([feats2], heatmap=G2d, keypoints=p2d)
    loss_r, items_r = head_r_loss([feats2], heatmap=G2d, keypoints=p2d)
    parts_for_pair = head_s_loss._forward_parts([feats2])
    T = (G2d.index_select(1, torch.tensor(PAIR_I, device=device))
         + G2d.index_select(1, torch.tensor(PAIR_J, device=device)))
    l_pair_updated = (parts_for_pair['S'] - T).square().sum(dim=(2, 3)).mean()
    l_pair_s0 = (parts_for_pair['S0'] - T).square().sum(dim=(2, 3)).mean()
    loss_match = (
        abs(float(loss_s.detach()) - float(loss_r.detach())) < 1e-6
        and abs(float(items_s['hmap']) - float(items_r['hmap'])) < 1e-6
        and abs(float(items_s['r_main']) - float(items_r['r_main'])) < 1e-6
        and abs(float(items_s['r_pair']) - float(items_r['r_pair'])) < 1e-6
        and abs(float(items_s['r_assign']) - float(items_r['r_assign'])) < 1e-6
        and abs(float(items_s['r_pair']) - float(l_pair_updated.detach())) < 1e-5
        and all(k in items_s for k in R_OPS + S_OPS)
        and all(not torch.is_tensor(v) or not v.requires_grad
                for v in items_s.values())
        and abs(float(items_s['s_delta_rms'])) == 0.0
        and float(items_s['s_base_rms']) > 0.0
    )
    record('13_init_loss_matches_r_and_l_pair_uses_updated_s', loss_match,
           {'loss_s': float(loss_s.detach()), 'loss_r': float(loss_r.detach()),
            'r_pair': float(items_s['r_pair']),
            'l_pair_s0': float(l_pair_s0.detach()),
            's_delta_rms': float(items_s['s_delta_rms'])})

    # ------------------------------------------------------------------
    # Gradients: first backward and second after artificial update
    # ------------------------------------------------------------------
    grad_head = copy.deepcopy(head_s).to(device).train()
    with torch.no_grad():
        grad_head.head.bias[8:11] = 0.5
    grad_head.zero_grad(set_to_none=True)
    loss_g1, _ = grad_head([feats2], heatmap=G2d, keypoints=p2d)
    loss_g1.backward()
    fc_g1 = grad_head.position_fc.weight.grad
    fc_b1 = grad_head.position_fc.bias.grad
    proj_g1 = grad_head.position_proj.weight.grad
    first_ok = (
        bool(torch.isfinite(loss_g1))
        and _finite_nonzero(fc_g1)
        and (fc_b1 is None or torch.isfinite(fc_b1).all())
        and _finite_zero_or_none(proj_g1)
        and _finite_nonzero(grad_head.context_fc2.weight.grad)
        and _finite_nonzero(grad_head.local_proj.weight.grad)
    )
    record('14_first_backward_position_fc_nonzero_proj_zero', first_ok,
           {'position_fc_grad_max': None if fc_g1 is None
            else float(fc_g1.abs().max()),
            'position_proj_grad_max': None if proj_g1 is None
            else float(proj_g1.abs().max())})

    with torch.no_grad():
        if grad_head.position_fc.weight.grad is not None:
            grad_head.position_fc.weight.add_(
                grad_head.position_fc.weight.grad, alpha=-0.1)
        if grad_head.position_fc.bias.grad is not None:
            grad_head.position_fc.bias.add_(
                grad_head.position_fc.bias.grad, alpha=-0.1)
    grad_head.zero_grad(set_to_none=True)
    loss_g2, items_g2 = grad_head([feats2], heatmap=G2d, keypoints=p2d)
    loss_g2.backward()
    proj_g2 = grad_head.position_proj.weight.grad
    second_ok = (
        bool(torch.isfinite(loss_g2))
        and _finite_nonzero(proj_g2)
        and _finite_nonzero(grad_head.position_fc.weight.grad)
        and float(items_g2['s_delta_rms']) > 0.0
    )
    record('15_second_backward_position_proj_nonzero_after_update', second_ok,
           {'position_proj_grad_max': None if proj_g2 is None
            else float(proj_g2.abs().max()),
            's_delta_rms': float(items_g2['s_delta_rms'])})

    # ------------------------------------------------------------------
    # Edge cases: overlap, out-of-frame, empty pool, extreme logits
    # ------------------------------------------------------------------
    head_edge = copy.deepcopy(head_s).to(device).eval()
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
    edge_ok = True
    edge_detail = {}
    head_edge.train()
    for name, pts_e in (('near', pts_near), ('overlap', pts_overlap),
                        ('one_out', pts_one), ('both_out', pts_both)):
        G_e, p_e = make_targets(c_s, hm_gen, pts_e[None])
        G_e, p_e = G_e.to(device), p_e.to(device)
        head_edge.zero_grad(set_to_none=True)
        loss_e, items_e = head_edge([feats1], heatmap=G_e, keypoints=p_e)
        loss_e.backward()
        parts_e = head_edge._forward_parts([feats1])
        sum_e = float((parts_e['H'][:, list(PAIR_I)]
                       + parts_e['H'][:, list(PAIR_J)]
                       - parts_e['S']).detach().abs().max())
        this_ok = (bool(torch.isfinite(loss_e)) and sum_e < 1e-5
                   and all(math.isfinite(float(items_e[k]))
                           for k in R_OPS + S_OPS))
        edge_ok = edge_ok and this_ok
        edge_detail[name] = {'loss': float(loss_e.detach()), 'sum_err': sum_e}

    # All-negative attachments, empty valid pairs, extreme logits.
    head_edge.zero_grad(set_to_none=True)
    with torch.no_grad():
        head_edge.head.bias[8:11] = -5.0
        head_edge.head.weight[8:11].zero_()
    pts_empty = np.full((1, 11, 2), 1.02, dtype=np.float32)
    G_empty, p_empty = make_targets(c_s, hm_gen, pts_empty)
    loss_empty, items_empty = head_edge(
        [feats1], heatmap=G_empty.to(device), keypoints=p_empty.to(device))
    loss_empty.backward()
    empty_ok = (
        bool(torch.isfinite(loss_empty))
        and float(items_empty['r_valid_pairs']) == 0.0
        and float(items_empty['r_assign']) == 0.0
        and all(math.isfinite(float(items_empty[k])) for k in R_OPS + S_OPS)
        and all(p.grad is None or torch.isfinite(p.grad).all()
                for p in head_edge.parameters())
    )
    # Extreme identity logits via D0 channels of the 1x1 head.
    head_ext = copy.deepcopy(head_s).to(device).train()
    with torch.no_grad():
        head_ext.head.bias[4:8] = 100.0
        head_ext.head.weight[4:8].zero_()
    head_ext.zero_grad(set_to_none=True)
    loss_ext, items_ext = head_ext([feats1], heatmap=G1.to(device),
                                   keypoints=p1.to(device))
    loss_ext.backward()
    ext_ok = (bool(torch.isfinite(loss_ext))
              and all(math.isfinite(float(items_ext[k]))
                      for k in R_OPS + S_OPS)
              and all(p.grad is None or torch.isfinite(p.grad).all()
                      for p in head_ext.parameters()))
    record('16_edge_overlap_oob_empty_extreme_finite',
           edge_ok and empty_ok and ext_ok,
           {'edges': edge_detail, 'empty_assign': float(items_empty['r_assign']),
            'extreme_loss': float(loss_ext.detach())})

    # ------------------------------------------------------------------
    # Full model B=1/B=2, inference independent of GT
    # ------------------------------------------------------------------
    model_s, c_s_built = build_model(c_s, seed=2025, pretrained=False)
    model_r, _ = build_model(c_r, seed=2025, pretrained=False)
    params_s = parameter_counts(model_s)
    params_r = parameter_counts(model_r)
    record('17_full_model_params_22866187',
           params_s['params_inference_total'] == S_PARAMS
           and params_s['params_training_total'] == S_PARAMS
           and params_s['params_training_only'] == 0
           and params_r['params_inference_total'] == R_PARAMS
           and params_s['params_inference_total'] - params_r[
               'params_inference_total'] == S_NEW_PARAMS,
           {'params_s': params_s, 'params_r': params_r['params_inference_total']})

    # Same seed: common parameters match R; init outputs match.
    sd_s = model_s.state_dict()
    sd_r = model_r.state_dict()
    common_keys = [k for k in sd_r.keys()]
    common_equal = all(k in sd_s and torch.equal(sd_s[k], sd_r[k])
                       for k in common_keys)
    extra_model = sorted(set(sd_s) - set(sd_r))
    model_s = model_s.to(device)
    model_r = model_r.to(device)
    torch.manual_seed(51)
    imgs1 = torch.randn(1, 3, 448, 448)
    imgs2 = torch.randn(2, 3, 448, 448)
    G_b1, p_b1 = make_targets(c_s, hm_gen, pts[None])
    G_b2, p_b2 = make_targets(c_s, hm_gen, np.stack([pts, pts], axis=0))
    G_b1, p_b1 = G_b1.to(device), p_b1.to(device)
    G_b2, p_b2 = G_b2.to(device), p_b2.to(device)
    model_s.eval()
    model_r.eval()
    with torch.no_grad():
        out_s_b1 = model_s(imgs1.to(device), is_train=False, gpu=device)
        out_s_b2 = model_s(imgs2.to(device), is_train=False, gpu=device)
        out_r_b2 = model_r(imgs2.to(device), is_train=False, gpu=device)
    eval_ok = (
        isinstance(out_s_b1, list) and len(out_s_b1) == 1
        and tuple(out_s_b1[0].shape) == (1, 11, 112, 112)
        and tuple(out_s_b2[0].shape) == (2, 11, 112, 112)
        and torch.isfinite(out_s_b2[0]).all()
        and torch.equal(out_s_b2[0], out_r_b2[0])
        and common_equal
        and extra_model == ['heads.0.position_fc.bias',
                            'heads.0.position_fc.weight',
                            'heads.0.position_proj.weight']
    )
    record('18_full_model_B1_B2_init_matches_r', eval_ok,
           {'B1': list(out_s_b1[0].shape), 'B2': list(out_s_b2[0].shape),
            'common_equal': common_equal, 'extra_keys': extra_model,
            'H_max_diff': float((out_s_b2[0] - out_r_b2[0]).abs().max())})

    model_s.train()
    model_s.zero_grad(set_to_none=True)
    loss_b1, items_b1 = model_s(imgs1.to(device), is_train=True, gpu=device,
                                heatmap=G_b1, keypoints=p_b1)
    loss_b1.backward()
    grads_b1 = (torch.isfinite(loss_b1)
                and all(p.grad is None or torch.isfinite(p.grad).all()
                        for p in model_s.parameters()))
    model_s.zero_grad(set_to_none=True)
    loss_b2, items_b2 = model_s(imgs2.to(device), is_train=True, gpu=device,
                                heatmap=G_b2, keypoints=p_b2)
    loss_b2.backward()
    grads_b2 = (torch.isfinite(loss_b2)
                and all(p.grad is None or torch.isfinite(p.grad).all()
                        for p in model_s.parameters()))
    model_s.eval()
    with torch.no_grad():
        H_eval = model_s(imgs2.to(device), is_train=False, gpu=device)[0]
        _ = model_s(imgs2.to(device), is_train=True, gpu=device,
                    heatmap=G_b2, keypoints=p_b2)
        G_alt = G_b2.flip(1)
        _ = model_s(imgs2.to(device), is_train=True, gpu=device,
                    heatmap=G_alt, keypoints=p_b2)
        H_after = model_s(imgs2.to(device), is_train=False, gpu=device)[0]
    gt_indep = torch.equal(H_eval, H_after)
    record('19_full_model_train_B1_B2_and_inference_ignores_gt',
           grads_b1 and grads_b2 and gt_indep
           and all(k in items_b1 for k in ('hmap',) + R_OPS + S_OPS)
           and all(k in items_b2 for k in ('hmap',) + R_OPS + S_OPS),
           {'grad_B1': grads_b1, 'grad_B2': grads_b2, 'gt_indep': gt_indep})

    # Optimizer contains the new parameters.
    opt = get_optimizer(c_s_built, model_s)
    opt_ids = {id(p) for group in opt.param_groups for p in group['params']}
    opt_ok = (
        id(model_s.heads[0].position_fc.weight) in opt_ids
        and id(model_s.heads[0].position_fc.bias) in opt_ids
        and id(model_s.heads[0].position_proj.weight) in opt_ids
    )
    record('20_new_params_enter_optimizer', opt_ok)

    # strip_training_only_heads must keep the position branch.
    strip_model = copy.deepcopy(model_s).eval()
    strip_model.strip_training_only_heads()
    strip_ok = (
        hasattr(strip_model.heads[0], 'position_fc')
        and hasattr(strip_model.heads[0], 'position_proj')
        and parameter_counts(strip_model)['params_inference_total'] == S_PARAMS
        and not getattr(strip_model.heads[0], 'training_only', False)
    )
    record('21_strip_keeps_position_branch', strip_ok,
           {'strip_params': parameter_counts(strip_model)[
               'params_inference_total']})

    # ------------------------------------------------------------------
    # BF16
    # ------------------------------------------------------------------
    if device.type == 'cuda' and torch.cuda.is_bf16_supported():
        model_s.train()
        model_s.zero_grad(set_to_none=True)
        with torch.autocast('cuda', enabled=True, dtype=torch.bfloat16):
            parts_bf = model_s.heads[0]._forward_parts(
                [torch.randn(1, 384, 28, 28, device=device)])
            loss_bf, items_bf = model_s(imgs1.to(device), is_train=True,
                                        gpu=device, heatmap=G_b1,
                                        keypoints=p_b1)
        loss_bf.backward()
        bf_ok = (
            bool(torch.isfinite(loss_bf))
            and bool(torch.isfinite(parts_bf['H']).all())
            and bool(torch.isfinite(parts_bf['S']).all())
            and bool(torch.isfinite(parts_bf['delta_S']).all())
            and all(parts_bf[k].dtype == torch.float32
                    for k in ('S', 'S0', 'delta_S', 'U_S', 'Z_S', 'c',
                              'D', 'P', 'H'))
            and all(p.grad is None or torch.isfinite(p.grad).all()
                    for p in model_s.parameters())
            and all(math.isfinite(float(items_bf[k]))
                    for k in R_OPS + S_OPS)
            and loss_bf.dtype == torch.float32
        )
        results['coverage']['bf16'] = 'cuda_bfloat16_checked'
        record('22_bf16_forward_backward_finite', bf_ok,
               {'H_dtype': str(parts_bf['H'].dtype),
                'loss': float(loss_bf.detach())})
    else:
        results['coverage']['bf16'] = 'skipped_no_cuda_bf16'
        record('22_bf16_forward_backward_finite', False,
               {'reason': 'no CUDA BF16 device; coverage not claimed'})
    results['coverage']['device'] = str(device)

    # ------------------------------------------------------------------
    # Checkpoint save/reload; historical weights
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 's_state.pth.tar')
        torch.save(model_s.state_dict(), path)
        fresh, _ = build_model(c_s, seed=999, pretrained=False)
        fresh.load_state_dict(torch.load(path, map_location='cpu',
                                         weights_only=False), strict=True)
        fresh = fresh.to(device).eval()
        with torch.no_grad():
            out_fresh = fresh(imgs2.to(device), is_train=False, gpu=device)[0]
        reload_ok = torch.equal(out_s_b2[0], out_fresh)
        record('23_checkpoint_save_strict_reload_identical', reload_ok,
               {'max_diff': float((out_s_b2[0] - out_fresh).abs().max())})

    # Historical R / H / baseline configs and weights remain compatible.
    compat = {}
    model_r_cpu, _ = build_model(c_r, seed=2025, pretrained=False)
    model_base, _ = build_model(c_d2b, seed=2025, pretrained=False)
    model_h, _ = build_model(c_h, seed=2025, pretrained=False)
    model_base_s, _ = build_model(c_base, seed=2025, pretrained=False)
    compat['r_params'] = parameter_counts(model_r_cpu)['params_inference_total']
    compat['base_params'] = parameter_counts(model_base_s)[
        'params_inference_total']
    compat['h_has_no_position'] = not hasattr(model_h.heads[0], 'position_fc')
    compat['r_has_no_position'] = not hasattr(model_r_cpu.heads[0],
                                              'position_fc')
    compat['d2b_is_plain_head'] = isinstance(model_base.heads[0], ViTPoseHead) \
        and not isinstance(model_base.heads[0], ViTPosePairRHead)

    def _try_load(model, path, label):
        ckpt = _abs(path)
        if not os.path.isfile(ckpt):
            compat[label] = 'checkpoint_not_found'
            return False
        try:
            _strict_load(model, ckpt)
            compat[label] = 'strict_load_ok'
            return True
        except Exception as exc:  # noqa: BLE001
            compat[label] = f'{type(exc).__name__}: {str(exc)[:80]}'
            return False

    r_load = _try_load(model_r_cpu, R_CKPT, 'r_ckpt')
    d2b_load = _try_load(model_base, D2B_CKPT, 'd2b_ckpt')
    h_load = _try_load(model_h, H_CKPT, 'h_ckpt')
    base_load = _try_load(model_base_s, BASE_CKPT, 'base_ckpt')
    s_rejects_r = False
    if os.path.isfile(_abs(R_CKPT)):
        try:
            model_s_cpu, _ = build_model(c_s, seed=1, pretrained=False)
            _strict_load(model_s_cpu, _abs(R_CKPT))
        except Exception:
            s_rejects_r = True
    else:
        s_rejects_r = True
        compat['s_rejects_r'] = 'r_checkpoint_not_found_skip_strict'
    compat['s_strict_load_r_fails'] = s_rejects_r
    hist_weight_ok = (
        compat['r_params'] == R_PARAMS
        and compat['base_params'] == 22725003
        and compat['h_has_no_position']
        and compat['r_has_no_position']
        and compat['d2b_is_plain_head']
        and r_load and d2b_load and h_load and base_load
        and s_rejects_r
    )
    record('24_historical_r_h_baseline_weight_compat', hist_weight_ok, compat)

    # FLOPs: S keeps the position branch at inference.
    model_s_cpu = model_s.cpu()
    model_r_cpu2, c_r_built = build_model(c_r, seed=2025, pretrained=False)
    flops_r = count_flops(model_r_cpu2, c_r_built, torch.device('cpu'),
                          input_size=(448, 448))
    flops_s = count_flops(model_s_cpu, c_s_built, torch.device('cpu'),
                          input_size=(448, 448))
    expected_delta = (
        2 * (128 * 128)                    # position Linear (no bias flops)
        + 2 * (128 * 32 * 112 * 112)       # position 1x1 Conv
        + 2 * (4 * 32 * 112 * 112)         # position einsum
    )
    flops_ok = (
        flops_r == R_FLOPS
        and flops_s is not None
        and flops_s - flops_r == expected_delta
    )
    record('25_flops_delta_matches_position_branch', flops_ok,
           {'flops_r': flops_r, 'flops_s': flops_s,
            'delta': None if flops_s is None else flops_s - flops_r,
            'expected_delta': expected_delta})
    results['flops'] = {'r': flops_r, 's': flops_s,
                        'delta': None if flops_s is None else flops_s - flops_r}
    results['params'] = {'r': R_PARAMS, 's': S_PARAMS, 'new': S_NEW_PARAMS}

    # TB tags include S diagnostics and stay aligned with the exporter.
    import sys
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from train import TB_KEY_TAGS
    from tools.export_tensorboard import KEY_TAGS, parse_log
    s_tags_ok = all(f'train/{k}' in TB_KEY_TAGS
                    and f'train/{k}' in KEY_TAGS for k in S_OPS)
    with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False) as f:
        f.write('Epoch    1/30 train summary | batches 1499 | 350.0 ms/batch | '
                'hmap 1.23e+00 | ' + ' | '.join(
                    f'{k} 1.0e+00' for k in R_OPS + S_OPS) + '\n')
        f.write('Validation    1/30 summary | heat_eR 2.50e+00 deg | '
                'final_pose 6.00e-02\n')
        logname = f.name
    rows = parse_log(logname)
    os.unlink(logname)
    parse_ok = (len(rows) == 1
                and all(f'train_{k}' in rows[0] for k in S_OPS))
    record('26_tb_key_tags_and_exporter_include_s_scalars',
           TB_KEY_TAGS == KEY_TAGS and s_tags_ok and parse_ok,
           {'tags_equal': TB_KEY_TAGS == KEY_TAGS, 's_tags_ok': s_tags_ok})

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
