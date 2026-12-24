"""No-training verification for MiDGeom-PairResidual.

Keeps the original MiDGeom-H independent 11-channel heatmaps and adds a
context-conditioned pairwise residual.  Uses only random tensors, artificial
targets and authorized static assets.  Never reads SPEED+ images, masks,
styles or labels, and never starts training or a test.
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
import torch.nn as nn

import _init_paths
from config import cfg, update_config
from dataset.target_generators import DirectionGenerator, HeatmapGenerator
from nets import build_spnv2
from nets.build import _RESEARCH_TARGETS
from nets.heads import (
    ViTPoseHead,
    ViTPosePairRHead,
    ViTPosePairResidualHead,
    build_head,
)
from nets.heads.vitpose_pair_r import PAIR_I, PAIR_J, pool_attachment_features
from nets.heads.vitpose_pair_residual import apply_pair_residual
from nets.loss.heatmap_loss import LossHeatmapMSE
from solver import get_optimizer
from utils.cost import count_flops, parameter_counts
from utils.utils import load_tango_3d_keypoints

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
NEW_CFG = 'configs/active/zznet-S-midgeom-pair-residual.yaml'
H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
R_CFG = 'configs/active/zznet-S-pair-r.yaml'
S_CFG = 'configs/active/zznet-S-pair-s.yaml'
T_CFG = 'configs/active/zznet-S-pair-t.yaml'
SPLIT_CFG = 'configs/active/zznet-S-pair-split.yaml'
AFFINE_CFG = 'configs/active/zznet-S-pair-affine.yaml'
NEW_PARAMS = 120576
H_INFER_PARAMS = 22725003
H_TRAIN_PARAMS = 23927991
NEW_INFER_PARAMS = 22845579
NEW_TRAIN_PARAMS = 24048567
H_FLOPS = 48070150144
H_BLOCKS = list(range(12))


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


def make_targets(c, batch=2, seed=7):
    rng = np.random.RandomState(seed)
    pts = rng.uniform(0.15, 0.85, size=(batch, 11, 2)).astype(np.float32)
    hm_gen = make_hm_gen(c)
    heatmaps = np.stack([hm_gen(pts[b]).astype(np.float32) for b in range(batch)])
    direction_gen = DirectionGenerator(
        load_tango_3d_keypoints(_abs(c.DATASET.KEYPOINTS)), frame='camera')
    directions = []
    for _ in range(batch):
        rot = np.eye(3, dtype=np.float32)
        trans = np.array([0.0, 0.0, 5.0], dtype=np.float32)
        directions.append(direction_gen(rot, trans).astype(np.float32))
    return {
        'heatmap': torch.from_numpy(heatmaps),
        'direction': torch.from_numpy(np.stack(directions, axis=0)),
    }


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


def _finite(t):
    return torch.is_tensor(t) and bool(torch.isfinite(t).all())


def _max_abs(t):
    return float(t.detach().abs().max()) if torch.is_tensor(t) else None


def _finite_nonzero(grad):
    return (grad is not None and torch.isfinite(grad).all()
            and float(grad.detach().abs().max()) > 0.0)


def _finite_zero_or_none(grad):
    return grad is None or (torch.isfinite(grad).all()
                            and float(grad.detach().abs().max()) == 0.0)


def _state_equal(a, b, prefixes):
    sa, sb = a.state_dict(), b.state_dict()
    keys_a = [k for k in sa if any(k.startswith(p) for p in prefixes)]
    keys_b = [k for k in sb if any(k.startswith(p) for p in prefixes)]
    if keys_a != keys_b:
        return False, {'missing_a': sorted(set(keys_b) - set(keys_a)),
                       'missing_b': sorted(set(keys_a) - set(keys_b))}
    worst = 0.0
    for key in keys_a:
        diff = float((sa[key].float() - sb[key].float()).abs().max())
        worst = max(worst, diff)
        if diff != 0.0:
            return False, {'key': key, 'max_abs': diff}
    return True, {'max_abs': worst, 'n_keys': len(keys_a)}


def _rejected(path, opts):
    try:
        load_cfg(path, opts)
        return False, 'accepted'
    except Exception as exc:  # noqa: BLE001 - any rejection is enough
        return True, f'{type(exc).__name__}: {exc}'


def _copy_shared_heatmap_weights(src_head, dst_head):
    names = ('deconv1', 'norm1', 'deconv2', 'norm2', 'head')
    for name in names:
        dst_head._modules[name].load_state_dict(src_head._modules[name].state_dict())


def build_checks(device):
    results = {
        'script': 'verify_midgeom_pair_residual.py',
        'device': str(device),
        'checks': {},
        'params': {},
        'flops': {},
        'notes': [],
    }
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        if not passed:
            ok = False

    c_new = load_cfg(NEW_CFG)
    c_h = load_cfg(H_CFG)

    # 1. New model builds under the intended config.
    try:
        model_new, c_built = build_model(c_new, seed=2025, pretrained=False)
        head_new = model_new.heads[model_new.head_names.index('heatmap')]
        built_ok = (
            isinstance(head_new, ViTPosePairResidualHead)
            and model_new.head_names == ['heatmap', 'geom_dir']
            and bool(c_built.MODEL.HEAD.PAIR_RESIDUAL)
            and not bool(c_built.MODEL.HEAD.R_ENABLE)
            and str(c_built.MODEL.HEAD.PAIR_VARIANT) == 'none'
        )
        built_detail = {
            'head': type(head_new).__name__,
            'heads': list(model_new.head_names),
        }
    except Exception as exc:  # noqa: BLE001
        model_new = None
        head_new = None
        built_ok = False
        built_detail = {'error': f'{type(exc).__name__}: {exc}'}
    record('01_new_model_builds', built_ok, built_detail)

    # 2. Only necessary config differences versus H.
    flat_new = flatten_cfg(c_new)
    flat_h = flatten_cfg(c_h)
    keys = sorted(set(flat_new) | set(flat_h))
    diffs = {k: {'h': flat_h.get(k), 'new': flat_new.get(k)}
             for k in keys if flat_h.get(k) != flat_new.get(k)}
    allowed = {'EXP_NAME', 'MODEL.HEAD.PAIR_RESIDUAL'}
    extra = sorted(set(diffs) - allowed)
    missing = sorted(allowed - set(diffs))
    record('02_config_diff_vs_h_only_necessary',
           not extra and not missing
           and diffs.get('MODEL.HEAD.PAIR_RESIDUAL', {}).get('new') is True,
           {'diffs': diffs, 'extra': extra, 'missing': missing})

    # 3. Illegal combinations are rejected.
    illegal = {
        'r_enable': ['MODEL.HEAD.R_ENABLE', 'True'],
        'pair_s': ['MODEL.HEAD.R_ENABLE', 'True',
                   'MODEL.HEAD.R_DYNAMIC_POSITION', 'True'],
        'pair_t': ['MODEL.HEAD.R_ENABLE', 'True',
                   'MODEL.HEAD.R_WITH_MIDGEOM_H', 'True'],
        'split': ['MODEL.HEAD.PAIR_VARIANT', 'split'],
        'affine': ['MODEL.HEAD.PAIR_VARIANT', 'affine'],
        'no_middle': ['MIDDLE_SUPERVISION.ENABLE', 'False',
                      'MODEL.HEAD.NAMES', "['heatmap']",
                      'MODEL.HEAD.LOSS_HEADS', "['heatmap']",
                      'MODEL.HEAD.LOSS_FACTORS', '[1.0]',
                      'MODEL.HEAD.LOSS_NUMS', '[1]'],
        'grad_projection': ['MIDDLE_SUPERVISION.GRAD_PROJECTION', 'True'],
        'joint_q': ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q'],
        'consistency': ['CONSISTENCY.ENABLE', 'True'],
        'distill': ['DISTILL.ENABLE', 'True'],
        'fusion': ['MODEL.HEAD.HEATMAP_FUSE', 'mdfuse'],
        'baseline': ['MODE', 'baseline'],
        'ransac': ['TEST.PNP_RANSAC', 'True'],
        'ensemble': ['TEST.ENSEMBLE_MODELS', "['a']"],
        'wrong_mode': ['MIDDLE_SUPERVISION.MODE', 'deepest_projection'],
        'pretrain_file': ['MODEL.PRETRAIN_FILE', 'checkpoints/dummy.pth.tar'],
    }
    illegal_detail = {}
    illegal_ok = True
    for name, opts in illegal.items():
        rejected, reason = _rejected(NEW_CFG, opts)
        illegal_detail[name] = {'rejected': rejected, 'reason': reason}
        illegal_ok = illegal_ok and rejected
    record('03_illegal_combinations_rejected', illegal_ok, illegal_detail)

    if model_new is None:
        results['all_passed'] = False
        results['n_checks'] = len(results['checks'])
        results['n_passed'] = sum(1 for v in results['checks'].values() if v['pass'])
        return results

    head_new = head_new.cpu()
    torch.manual_seed(11)
    V = torch.randn(2, 384, 28, 28)
    parts = head_new._forward_parts([V])
    shapes_ok = (
        tuple(parts['V'].shape) == (2, 384, 28, 28)
        and tuple(parts['F'].shape) == (2, 128, 112, 112)
        and tuple(parts['H0'].shape) == (2, 11, 112, 112)
        and tuple(parts['A'].shape) == (2, 3, 112, 112)
        and tuple(parts['pooled'].shape) == (2, 3, 128)
        and tuple(parts['U'].shape) == (2, 4, 32)
        and tuple(parts['Z'].shape) == (2, 32, 112, 112)
        and tuple(parts['Delta'].shape) == (2, 4, 112, 112)
        and tuple(parts['H'].shape) == (2, 11, 112, 112)
        and tuple(parts['c'].shape) == (2, 128)
    )
    record('04_intermediate_shapes', shapes_ok, {
        key: list(parts[key].shape) for key in
        ('V', 'F', 'H0', 'A', 'pooled', 'U', 'Z', 'Delta', 'H', 'c')
    })

    # 5. Original 11-channel order is preserved.
    H0 = parts['H0']
    H = parts['H']
    Delta = parts['Delta']
    order_ok = True
    order_detail = {}
    for k, (i, j) in enumerate(zip(PAIR_I, PAIR_J)):
        hi_ok = torch.allclose(H[:, i], H0[:, i] + Delta[:, k], atol=1e-6)
        hj_ok = torch.allclose(H[:, j], H0[:, j] - Delta[:, k], atol=1e-6)
        order_ok = order_ok and hi_ok and hj_ok
        order_detail[f'pair_{i}_{j}'] = {'i': bool(hi_ok), 'j': bool(hj_ok)}
    attach_ok = torch.equal(H[:, 8:11], H0[:, 8:11])
    record('05_original_channel_order', order_ok and attach_ok, {
        'pairs': order_detail, 'attachments_unchanged': bool(attach_ok),
        'pair_i': list(PAIR_I), 'pair_j': list(PAIR_J),
    })

    # 6. New-module initialization matches the spec.
    init_ok = (
        torch.equal(head_new.context_norm.weight, torch.ones_like(head_new.context_norm.weight))
        and torch.equal(head_new.context_norm.bias, torch.zeros_like(head_new.context_norm.bias))
        and torch.equal(head_new.context_fc1.bias, torch.zeros_like(head_new.context_fc1.bias))
        and torch.equal(head_new.context_fc2.weight, torch.zeros_like(head_new.context_fc2.weight))
        and torch.equal(head_new.context_fc2.bias, torch.zeros_like(head_new.context_fc2.bias))
        and float(head_new.context_fc1.weight.detach().abs().max()) > 0.0
        and float(head_new.local_proj.weight.detach().abs().max()) > 0.0
        and head_new.local_proj.bias is None
    )
    record('06_new_module_initialization', init_ok, {
        'fc2_weight_max': _max_abs(head_new.context_fc2.weight),
        'fc2_bias_max': _max_abs(head_new.context_fc2.bias),
        'fc1_weight_max': _max_abs(head_new.context_fc1.weight),
        'local_proj_max': _max_abs(head_new.local_proj.weight),
        'fc2_still_zero_after_full_build': bool(
            torch.equal(model_new.heads[0].context_fc2.weight,
                        torch.zeros_like(model_new.heads[0].context_fc2.weight))),
    })

    # 7. U and Delta are strictly zero at init.
    record('07_init_u_and_delta_zero',
           torch.equal(parts['U'], torch.zeros_like(parts['U']))
           and torch.equal(parts['Delta'], torch.zeros_like(parts['Delta'])),
           {'u_max': _max_abs(parts['U']), 'delta_max': _max_abs(parts['Delta'])})

    # 8-9. Shared weights and init outputs match H after RNG isolation.
    model_h, _ = build_model(c_h, seed=2025, pretrained=False)
    head_h = model_h.heads[model_h.head_names.index('heatmap')]
    shared_bb, bb_detail = _state_equal(model_h, model_new, ('backbone.',))
    decoder_names = (
        'heads.0.deconv1.', 'heads.0.norm1.', 'heads.0.deconv2.',
        'heads.0.norm2.', 'heads.0.head.')
    shared_dec, dec_detail = _state_equal(model_h, model_new, decoder_names)
    shared_geo, geo_detail = _state_equal(model_h, model_new, ('heads.1.',))
    h_is_plain = isinstance(head_h, ViTPoseHead) and not isinstance(
        head_h, (ViTPosePairRHead, ViTPosePairResidualHead))
    record('09_shared_init_matches_h_after_rng_isolation',
           shared_bb and shared_dec and shared_geo and h_is_plain,
           {'backbone': bb_detail, 'decoder': dec_detail, 'geom': geo_detail,
            'h_head': type(head_h).__name__})

    _copy_shared_heatmap_weights(head_h, head_new)
    with torch.no_grad():
        h_out = head_h.decode([V])
        new_parts = head_new._forward_parts([V])
        new_out = new_parts['H']
        h0_out = new_parts['H0']
    init_match = (
        torch.allclose(h_out.float(), new_out, atol=1e-6, rtol=1e-5)
        and torch.allclose(h0_out, new_out, atol=0.0, rtol=0.0)
        and torch.allclose(h_out.float(), h0_out, atol=1e-6, rtol=1e-5)
    )
    record('08_init_output_matches_h', init_match, {
        'h_vs_new_max': float((h_out.float() - new_out).abs().max()),
        'h0_vs_new_max': float((h0_out - new_out).abs().max()),
        'h_vs_h0_max': float((h_out.float() - h0_out).abs().max()),
    })

    # 10-13. Manual nonzero Delta: signs, conservation, attachments, swap.
    torch.manual_seed(13)
    H0_m = torch.randn(2, 11, 8, 8)
    Delta_m = torch.randn(2, 4, 8, 8)
    H_m = apply_pair_residual(H0_m, Delta_m)
    sign_ok = True
    sign_detail = {}
    for k, (i, j) in enumerate(zip(PAIR_I, PAIR_J)):
        i_ok = torch.equal(H_m[:, i], H0_m[:, i] + Delta_m[:, k])
        j_ok = torch.equal(H_m[:, j], H0_m[:, j] - Delta_m[:, k])
        sign_ok = sign_ok and i_ok and j_ok
        sign_detail[f'{i}_{j}'] = {'plus': bool(i_ok), 'minus': bool(j_ok)}
    record('10_manual_delta_signs_and_order', sign_ok, sign_detail)

    cons_ok = True
    cons_max = 0.0
    for i, j in zip(PAIR_I, PAIR_J):
        diff = (H_m[:, i] + H_m[:, j] - H0_m[:, i] - H0_m[:, j]).abs().max()
        cons_max = max(cons_max, float(diff))
        cons_ok = cons_ok and float(diff) <= 1e-6
    record('11_pairwise_sum_conserved', cons_ok, {'max_abs': cons_max})

    record('12_attachments_unchanged',
           torch.equal(H_m[:, 8:11], H0_m[:, 8:11]),
           {'max_abs': float((H_m[:, 8:11] - H0_m[:, 8:11]).abs().max())})

    H0_swap = H0_m.clone()
    H0_swap[:, 0], H0_swap[:, 2] = H0_m[:, 2].clone(), H0_m[:, 0].clone()
    Delta_swap = Delta_m.clone()
    Delta_swap[:, 0] = -Delta_m[:, 0]
    H_swap = apply_pair_residual(H0_swap, Delta_swap)
    swap_ok = (
        torch.equal(H_swap[:, 0], H_m[:, 2])
        and torch.equal(H_swap[:, 2], H_m[:, 0])
        and torch.equal(H_swap[:, 1], H_m[:, 1])
        and torch.equal(H_swap[:, 8:11], H_m[:, 8:11])
    )
    record('13_swap_pair_and_flip_delta', swap_ok, {
        'i_equals_old_j': bool(torch.equal(H_swap[:, 0], H_m[:, 2])),
        'j_equals_old_i': bool(torch.equal(H_swap[:, 2], H_m[:, 0])),
    })

    # 14. All-nonpositive / all-zero attachment maps pool to a finite zero.
    F_pool = torch.randn(2, 128, 8, 8)
    A_zero = torch.zeros(2, 3, 8, 8)
    A_neg = -torch.rand(2, 3, 8, 8)
    pooled_zero, nonempty_zero = pool_attachment_features(F_pool, A_zero)
    pooled_neg, nonempty_neg = pool_attachment_features(F_pool, A_neg)
    empty_ok = (
        _finite(pooled_zero) and _finite(pooled_neg)
        and torch.equal(pooled_zero, torch.zeros_like(pooled_zero))
        and torch.equal(pooled_neg, torch.zeros_like(pooled_neg))
        and (not bool(nonempty_zero.any()))
        and (not bool(nonempty_neg.any()))
    )
    record('14_empty_attachment_pool_is_finite_zero', empty_ok, {
        'zero_max': _max_abs(pooled_zero), 'neg_max': _max_abs(pooled_neg),
    })

    # 15. Pooling does not send gradient to A, but does to F.
    F_g = torch.randn(1, 128, 8, 8, requires_grad=True)
    A_g = torch.randn(1, 3, 8, 8, requires_grad=True)
    pooled_g, _ = pool_attachment_features(F_g, A_g)
    pooled_g.sum().backward()
    record('15_pool_detaches_a_keeps_f',
           (A_g.grad is None or float(A_g.grad.detach().abs().max()) == 0.0)
           and _finite_nonzero(F_g.grad),
           {'a_grad': None if A_g.grad is None else _max_abs(A_g.grad),
            'f_grad': None if F_g.grad is None else _max_abs(F_g.grad)})

    # 16. Original H0 attachment outputs still receive main-loss gradient.
    head_g = ViTPosePairResidualHead(
        384, 11, mid_channels=128, act='gelu', deconv_kernel=4,
        deconv_bias=False, init='vitpose', loss_name='mse')
    V_g = torch.randn(1, 384, 28, 28)
    G_g = torch.randn(1, 11, 112, 112)
    parts_g = head_g._forward_parts([V_g])
    loss_g = head_g.loss(parts_g['H'], G_g)
    head_g.zero_grad(set_to_none=True)
    # Attachment path: H[:,8:11] = H0[:,8:11], so the 1x1 head must see grad.
    loss_g.backward()
    attach_grad = head_g.head.weight.grad[8:11]
    record('16_h0_attachments_receive_main_loss_grad',
           _finite_nonzero(attach_grad) and _finite_nonzero(head_g.head.weight.grad),
           {'attach_grad_max': _max_abs(attach_grad),
            'head_grad_max': _max_abs(head_g.head.weight.grad)})

    # 17. Pairwise MSE decomposition matches the direct loss.
    torch.manual_seed(17)
    H0_l = torch.randn(2, 11, 6, 6)
    Delta_l = torch.randn(2, 4, 6, 6, requires_grad=True)
    G_l = torch.randn(2, 11, 6, 6)
    H_l = apply_pair_residual(H0_l, Delta_l)
    mse = LossHeatmapMSE()
    direct = mse(H_l, G_l)
    e = H0_l - G_l
    recon = []
    for k, (i, j) in enumerate(zip(PAIR_I, PAIR_J)):
        ei, ej = e[:, i], e[:, j]
        common = 0.5 * (ei + ej).square().sum(dim=(1, 2))
        diff = 0.5 * (ei - ej + 2.0 * Delta_l[:, k]).square().sum(dim=(1, 2))
        recon.append(common + diff)
    pair_term = torch.stack(recon, dim=1).sum(dim=1)
    attach_term = e[:, 8:11].square().sum(dim=(2, 3)).sum(dim=1)
    decomposed = ((pair_term + attach_term) / 11.0).mean()
    record('17_pairwise_mse_decomposition_matches_direct',
           torch.allclose(direct, decomposed, atol=1e-5, rtol=1e-5),
           {'direct': float(direct.detach()), 'decomposed': float(decomposed.detach()),
            'abs': float((direct - decomposed).detach().abs())})

    # 18. Analytic Delta gradient matches autograd.
    direct.backward()
    analytic = torch.zeros_like(Delta_l)
    batch = H0_l.shape[0]
    scale = 2.0 / (batch * 11.0)
    for k, (i, j) in enumerate(zip(PAIR_I, PAIR_J)):
        ei = H0_l[:, i] - G_l[:, i]
        ej = H0_l[:, j] - G_l[:, j]
        analytic[:, k] = scale * (ei - ej + 2.0 * Delta_l.detach()[:, k])
    record('18_delta_analytic_grad_matches_autograd',
           torch.allclose(Delta_l.grad, analytic, atol=1e-5, rtol=1e-5),
           {'max_abs': float((Delta_l.grad - analytic).detach().abs().max())})

    # 19. First-step context_fc2 gradient is finite; earlier branch may be zero.
    head_step = ViTPosePairResidualHead(
        384, 11, mid_channels=128, act='gelu', deconv_kernel=4,
        deconv_bias=False, init='vitpose', loss_name='mse')
    V_s = torch.randn(2, 384, 28, 28)
    G_s = torch.randn(2, 11, 112, 112)
    H_s = head_step.decode([V_s])
    loss_s = head_step.loss(H_s, G_s)
    head_step.zero_grad(set_to_none=True)
    loss_s.backward()
    first_ok = (
        _finite_nonzero(head_step.context_fc2.weight.grad)
        and _finite(head_step.context_fc2.bias.grad)
        and _finite_zero_or_none(head_step.context_fc1.weight.grad)
        and _finite_zero_or_none(head_step.context_norm.weight.grad)
        and _finite_zero_or_none(head_step.local_proj.weight.grad)
        and _finite_nonzero(head_step.head.weight.grad)
    )
    record('19_first_step_fc2_grad_ok_front_may_be_zero', first_ok, {
        'fc2': None if head_step.context_fc2.weight.grad is None
        else _max_abs(head_step.context_fc2.weight.grad),
        'fc1': None if head_step.context_fc1.weight.grad is None
        else _max_abs(head_step.context_fc1.weight.grad),
        'norm': None if head_step.context_norm.weight.grad is None
        else _max_abs(head_step.context_norm.weight.grad),
        'local_proj': None if head_step.local_proj.weight.grad is None
        else _max_abs(head_step.local_proj.weight.grad),
    })

    # 20. After one artificial optimizer step, front residual params get grads.
    opt = torch.optim.SGD(head_step.parameters(), lr=0.1)
    opt.step()
    head_step.zero_grad(set_to_none=True)
    H_s2 = head_step.decode([V_s])
    loss_s2 = head_step.loss(H_s2, G_s)
    loss_s2.backward()
    second_ok = (
        _finite_nonzero(head_step.context_fc2.weight.grad)
        and _finite_nonzero(head_step.context_fc1.weight.grad)
        and _finite_nonzero(head_step.context_norm.weight.grad)
        and _finite_nonzero(head_step.local_proj.weight.grad)
        and _finite(H_s2)
    )
    record('20_second_step_front_branch_grads_nonzero', second_ok, {
        'fc2': _max_abs(head_step.context_fc2.weight.grad),
        'fc1': _max_abs(head_step.context_fc1.weight.grad),
        'norm': _max_abs(head_step.context_norm.weight.grad),
        'local_proj': _max_abs(head_step.local_proj.weight.grad),
        'delta_max_after_step': _max_abs(head_step._forward_parts([V_s])['Delta']),
    })

    # 21. All 12 MiDGeom projections still have a backward path.
    model_train, c_train = build_model(c_new, seed=2025, pretrained=False)
    model_train.to(device)
    model_train.train()
    targets = make_targets(c_train, batch=2, seed=7)
    images = torch.randn(2, 3, 448, 448)
    loss_full, items_full = model_train(
        images, is_train=True, gpu=device,
        heatmap=targets['heatmap'], direction=targets['direction'])
    model_train.zero_grad(set_to_none=True)
    loss_full.backward()
    geom_head = model_train.heads[model_train.head_names.index('geom_dir')]
    proj_grads = [module.proj.weight.grad for module in geom_head.depth_projections]
    proj_ok = (
        len(proj_grads) == 12
        and all(_finite_nonzero(g) for g in proj_grads)
        and 'keypoints' not in model_train.head_target_keys
        and set(model_train.head_target_keys) <= set(_RESEARCH_TARGETS)
        and _finite(loss_full)
        and 'hmap' in items_full and 'geom_dir' in items_full
    )
    record('21_twelve_midgeom_projections_have_backward', proj_ok, {
        'n_proj': len(proj_grads),
        'proj_nonzero': [bool(_finite_nonzero(g)) for g in proj_grads],
        'target_keys': list(model_train.head_target_keys),
        'loss': float(loss_full.detach()),
    })

    # 22. FP32 and BF16 paths stay finite.
    model_eval, _ = build_model(c_new, seed=2025, pretrained=False)
    model_eval.to(device)
    model_eval.eval()
    x_eval = torch.randn(1, 3, 448, 448, device=device)
    with torch.no_grad():
        out_fp32 = model_eval(x_eval, is_train=False, gpu=device)[0]
    fp_ok = _finite(out_fp32) and tuple(out_fp32.shape) == (1, 11, 112, 112)
    bf_ok = True
    bf_detail = {'fp32_max': _max_abs(out_fp32), 'fp32_shape': list(out_fp32.shape)}
    if device.type == 'cuda' and torch.cuda.is_bf16_supported():
        model_eval.train()
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss_bf, items_bf = model_eval(
                images.to(device), is_train=True, gpu=device,
                heatmap=targets['heatmap'].to(device),
                direction=targets['direction'].to(device))
            out_bf = model_eval(x_eval, is_train=False, gpu=device)[0]
        bf_ok = _finite(loss_bf) and _finite(out_bf)
        bf_detail.update({
            'bf16_loss': float(loss_bf.detach()),
            'bf16_out_max': _max_abs(out_bf),
            'hmap': float(items_bf['hmap']),
        })
        model_eval.eval()
    else:
        bf_detail['reason'] = 'no CUDA BF16 device; coverage not claimed'
        bf_ok = False
    record('22_fp32_and_bf16_finite', fp_ok and bf_ok, bf_detail)

    # 23. Inference does not need GT.
    with torch.no_grad():
        infer_out = model_eval(x_eval, is_train=False, gpu=device)
    record('23_inference_without_gt',
           isinstance(infer_out, list) and len(infer_out) == 1
           and tuple(infer_out[0].shape) == (1, 11, 112, 112)
           and _finite(infer_out[0]),
           {'n_outputs': len(infer_out), 'shape': list(infer_out[0].shape)})

    # 24. strip_training_only_heads keeps PairResidual and the same output.
    model_strip, _ = build_model(c_new, seed=2025, pretrained=False)
    model_strip.load_state_dict(model_eval.state_dict())
    model_strip.to(device).eval()
    with torch.no_grad():
        before = model_strip(x_eval, is_train=False, gpu=device)[0]
    model_strip.strip_training_only_heads()
    head_kept = model_strip.heads[model_strip.head_names.index('heatmap')]
    with torch.no_grad():
        after = model_strip(x_eval, is_train=False, gpu=device)[0]
    record('24_strip_keeps_pair_residual_and_output',
           isinstance(head_kept, ViTPosePairResidualHead)
           and hasattr(head_kept, 'context_fc2')
           and model_strip.head_names == ['heatmap']
           and torch.allclose(before, after, atol=0.0, rtol=0.0),
           {'heads_after': list(model_strip.head_names),
            'max_abs': float((before - after).abs().max())})

    # 25. Re-zeroing context_fc2 restores H0.
    head_zero = model_eval.heads[0]
    saved_w = head_zero.context_fc2.weight.detach().clone()
    saved_b = head_zero.context_fc2.bias.detach().clone()
    with torch.no_grad():
        head_zero.context_fc2.weight.zero_()
        head_zero.context_fc2.bias.zero_()
        parts_z = head_zero._forward_parts(
            [model_eval.backbone(x_eval)[0]])
        restored = torch.equal(parts_z['H'], parts_z['H0']) and torch.equal(
            parts_z['Delta'], torch.zeros_like(parts_z['Delta']))
        head_zero.context_fc2.weight.copy_(saved_w)
        head_zero.context_fc2.bias.copy_(saved_b)
    record('25_rezero_fc2_restores_h0', restored, {
        'delta_max': _max_abs(parts_z['Delta']),
        'h_vs_h0': float((parts_z['H'] - parts_z['H0']).abs().max()),
    })

    # 26. Save / reload state_dict keeps the output.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'pair_residual.pth')
        torch.save(model_eval.state_dict(), path)
        model_reload, _ = build_model(c_new, seed=1, pretrained=False)
        model_reload.load_state_dict(torch.load(path, map_location='cpu'))
        model_reload.to(device).eval()
        with torch.no_grad():
            out_reload = model_reload(x_eval, is_train=False, gpu=device)[0]
            out_ref = model_eval(x_eval, is_train=False, gpu=device)[0]
    record('26_state_dict_reload_matches',
           torch.allclose(out_reload, out_ref, atol=0.0, rtol=0.0),
           {'max_abs': float((out_reload - out_ref).abs().max())})

    # 27. New parameters enter the optimizer once, unfrozen.
    model_opt, c_opt = build_model(c_new, seed=2025, pretrained=False)
    optimizer = get_optimizer(c_opt, model_opt)
    opt_ids = [id(p) for group in optimizer.param_groups for p in group['params']]
    named = dict(model_opt.named_parameters())
    new_names = [
        'heads.0.context_norm.weight', 'heads.0.context_norm.bias',
        'heads.0.context_fc1.weight', 'heads.0.context_fc1.bias',
        'heads.0.context_fc2.weight', 'heads.0.context_fc2.bias',
        'heads.0.local_proj.weight',
    ]
    missing_opt = [n for n in new_names if id(named[n]) not in opt_ids]
    dup = len(opt_ids) != len(set(opt_ids))
    frozen = [n for n in new_names if not named[n].requires_grad]
    counted = sum(named[n].numel() for n in new_names)
    record('27_new_params_in_optimizer_once_unfrozen',
           not missing_opt and not dup and not frozen and counted == NEW_PARAMS,
           {'missing': missing_opt, 'duplicate_ids': dup, 'frozen': frozen,
            'new_param_count': counted})

    # 28. Historical H/R/S/T/Split/Affine still build.
    hist = {
        'H': H_CFG, 'R': R_CFG, 'S': S_CFG, 'T': T_CFG,
        'Split': SPLIT_CFG, 'Affine': AFFINE_CFG,
    }
    hist_detail = {}
    hist_ok = True
    for name, path in hist.items():
        try:
            model_hist, _ = build_model(load_cfg(path), seed=2025, pretrained=False)
            hist_detail[name] = {
                'ok': True,
                'heads': list(model_hist.head_names),
                'heatmap': type(model_hist.heads[0]).__name__,
            }
            del model_hist
        except Exception as exc:  # noqa: BLE001
            hist_ok = False
            hist_detail[name] = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
    record('28_historical_h_r_s_t_split_affine_build', hist_ok, hist_detail)

    # 29-30. Measured params and FLOPs.
    model_cost, c_cost = build_model(c_new, seed=2025, pretrained=False)
    counts = parameter_counts(model_cost)
    model_h_cost, c_h_cost = build_model(c_h, seed=2025, pretrained=False)
    counts_h = parameter_counts(model_h_cost)
    flops_device = torch.device('cpu')
    flops_new = count_flops(model_cost.cpu().eval(), c_cost, flops_device)
    flops_h = count_flops(model_h_cost.cpu().eval(), c_h_cost, flops_device)
    expected_delta = (
        2 * (128 * 32 * 112 * 112)       # local 1x1 Conv
        + 2 * (768 * 128)                # context_fc1
        + 2 * (128 * 128)                # context_fc2
        + 2 * (4 * 32 * 112 * 112)       # residual einsum
        + 2 * (3 * 112 * 112 * 128)      # attachment pooling bmm
    )
    params_ok = (
        counts['params_training_total'] == NEW_TRAIN_PARAMS
        and counts['params_inference_total'] == NEW_INFER_PARAMS
        and counts_h['params_training_total'] == H_TRAIN_PARAMS
        and counts_h['params_inference_total'] == H_INFER_PARAMS
        and counts['params_training_total'] - counts_h['params_training_total']
        == NEW_PARAMS
        and counts['params_inference_total'] - counts_h['params_inference_total']
        == NEW_PARAMS
    )
    record('29_measured_train_and_infer_params', params_ok, {
        'new_train': counts['params_training_total'],
        'new_infer': counts['params_inference_total'],
        'h_train': counts_h['params_training_total'],
        'h_infer': counts_h['params_inference_total'],
        'theory_new': NEW_PARAMS,
    })
    flops_ok = (
        flops_h == H_FLOPS
        and flops_new is not None
        and flops_new > flops_h
    )
    uncovered = [
        'attachment ReLU / square / normalize',
        'global mean pool of V',
        'LayerNorm / GELU',
        'pairwise add/sub of Delta',
        'FP32 casts around the residual branch',
    ]
    record('30_measured_infer_flops_and_uncovered_ops', flops_ok, {
        'flops_h': flops_h,
        'flops_new': flops_new,
        'delta': None if flops_new is None else flops_new - flops_h,
        'counted_branch_estimate': expected_delta,
        'uncovered_elementwise': uncovered,
    })
    results['params'] = {
        'h_train': counts_h['params_training_total'],
        'h_infer': counts_h['params_inference_total'],
        'new_train': counts['params_training_total'],
        'new_infer': counts['params_inference_total'],
        'added': NEW_PARAMS,
    }
    results['flops'] = {
        'h': flops_h,
        'new': flops_new,
        'delta': None if flops_new is None else flops_new - flops_h,
        'uncovered_elementwise': uncovered,
    }
    results['notes'].append(
        'H_i + H_j = H0_i + H0_j is a heatmap-sum constraint only; '
        'it does not keep decoded coordinates, peaks or PnP pose unchanged.')
    results['notes'].append(
        'Latency, training time and peak memory are missing until a confirmed run.')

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
    text = json.dumps(out, indent=2, default=str)
    print(text)
    path = args.json or 'results/diagnostics/midgeom_pair_residual_verify/summary.json'
    path = _abs(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as handle:
        handle.write(text + '\n')
    print(f"{out['n_passed']}/{out['n_checks']} passed")
    if not out['all_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
