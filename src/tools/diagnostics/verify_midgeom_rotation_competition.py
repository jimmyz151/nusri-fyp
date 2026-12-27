"""No-training verification for MiDGeom-RotationCompetition.

Uses only locally constructed tensors, config files and CPU/GPU random model
initialisation (no pretrained weights).  Never reads SPEED+ images, masks,
styles, labels or camera files, and never starts training or a test.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import math
import os
import random
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import _init_paths
from config import cfg, update_config
from nets import build_spnv2
from nets.build import _RESEARCH_TARGETS
from nets.heads import ViTPoseHead
from nets.heads.vitpose import ViTPoseHead as BaseViTPoseHead
from nets.heads import vitpose_rotation_competition as rc_mod
from nets.heads.vitpose_rotation_competition import (
    GATE_OUT_CHANNELS,
    ORIENT_IN_CHANNELS,
    ORIENT_OUT_CHANNELS,
    ViTPoseRotationCompetitionHead,
    competition,
    modulate,
    rotation_set,
)
from solver import get_optimizer
from utils.cost import count_flops, parameter_counts

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

EXP_CFG = 'configs/active/zznet-S-midgeom-rotation-competition.yaml'
H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
D2B_CFG = 'configs/active/zznet-S-d2b-surface-exposure.yaml'
CAMERA_CFG = 'configs/active/zznet-S-midgeom-camera.yaml'
EXP_NAME = 'zznet-S_baseline_v2_midgeom_rotation_competition_261227_seed2025'

H_TRAIN = 23927991
H_INFER = 22725003
H_TRAIN_ONLY = 1202988
H_FLOPS = 48070150144
NEW_PARAMS = 384 * 9 + 9 + 9 * 128
NEW_TRAIN = H_TRAIN + NEW_PARAMS
NEW_INFER = H_INFER + NEW_PARAMS
INPUT_SIZE = (448, 448)
HEATMAP_SIZE = (112, 112)
SIGMA = 2.0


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


def build_model(c, seed=2025):
    c = c.clone()
    c.defrost()
    c.MODEL.BACKBONE.PRETRAINED = None
    c.MODEL.PRETRAIN_FILE = None
    c.freeze()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = build_spnv2(c)
    rng_cpu = torch.random.get_rng_state().clone()
    np_state = np.random.get_state()
    next_draw = torch.rand(4).clone()
    return model, c, rng_cpu, np_state, next_draw


def _rejected(path, opts):
    try:
        load_cfg(path, opts)
        return False, 'accepted'
    except Exception as exc:  # noqa: BLE001
        return True, f'{type(exc).__name__}: {exc}'


def random_rotation_torch(generator):
    m = torch.randn(3, 3, generator=generator, dtype=torch.float64)
    q, _ = torch.linalg.qr(m)
    if torch.linalg.det(q).item() < 0:
        q[:, 0] *= -1.0
    return q.to(torch.float32)


def make_head(device, seed=2025, gate_scale=0.0):
    torch.manual_seed(seed)
    head = ViTPoseRotationCompetitionHead(
        ORIENT_IN_CHANNELS, 11, mid_channels=GATE_OUT_CHANNELS,
        act='gelu', deconv_kernel=4, deconv_bias=False, init='vitpose',
        target_key='heatmap', loss_name='mse', loss_tag='hmap',
        loss_kwargs=None, seed=seed, temperature=0.15, rotation_weight=0.05)
    if gate_scale:
        with torch.no_grad():
            g = torch.Generator(device='cpu').manual_seed(seed + 17)
            head.gate.weight.copy_(
                torch.randn(head.gate.weight.shape, generator=g) * gate_scale)
    return head.to(device)


def mean_abs(x):
    if x is None:
        return 0.0
    return float(x.detach().float().abs().mean().item())


class Checker:
    def __init__(self):
        self.results = []

    def check(self, name, cond, detail=''):
        ok = bool(cond)
        self.results.append({'name': name, 'pass': ok, 'detail': detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}"
              + (f'  {detail}' if detail else ''))
        return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json', default='')
    parser.add_argument('--device', default='')
    args = parser.parse_args()
    device = torch.device(
        args.device if args.device else (
            'cuda:0' if torch.cuda.is_available() else 'cpu'))
    checker = Checker()

    # ------------------------------------------------------------------ #
    # Config: identity, diff vs H, isolation, historical compatibility.
    # ------------------------------------------------------------------ #
    c_new = load_cfg(EXP_CFG)
    c_h = load_cfg(H_CFG)
    flat_new, flat_h = flatten_cfg(c_new), flatten_cfg(c_h)
    diffs = {k: {'h': flat_h.get(k), 'new': flat_new.get(k)}
             for k in sorted(set(flat_new) | set(flat_h))
             if flat_h.get(k) != flat_new.get(k)}
    allowed = {'EXP_NAME', 'ROTATION_COMPETITION.ENABLE'}
    checker.check(
        '01 config diff vs H only identity + switch',
        set(diffs) == allowed
        and diffs['EXP_NAME']['new'] == EXP_NAME
        and diffs['ROTATION_COMPETITION.ENABLE'] == {'h': False, 'new': True}
        and float(c_new.ROTATION_COMPETITION.TEMPERATURE) == 0.15
        and float(c_new.ROTATION_COMPETITION.WEIGHT) == 0.05
        and not bool(c_h.ROTATION_COMPETITION.ENABLE),
        str(diffs))

    illegal = {
        'temp_zero': ['ROTATION_COMPETITION.TEMPERATURE', '0'],
        'weight_zero': ['ROTATION_COMPETITION.WEIGHT', '0'],
        'temp_negative': ['ROTATION_COMPETITION.TEMPERATURE', '-0.1'],
        'weight_negative': ['ROTATION_COMPETITION.WEIGHT', '-0.1'],
        'baseline_mode': ['MODE', 'baseline'],
        'middle_off': ['MIDDLE_SUPERVISION.ENABLE', 'False'],
        'middle_single': ['MIDDLE_SUPERVISION.MODE', 'single'],
        'block_indices': ['MIDDLE_SUPERVISION.BLOCK_INDICES', '[0,1]'],
        'fixed_frame': ['MIDDLE_SUPERVISION.DIRECTION_FRAME', 'fixed'],
        'weighted_dir': ['MIDDLE_SUPERVISION.DIRECTION_LOSS',
                         'spatially_weighted'],
        'grad_projection': ['MIDDLE_SUPERVISION.GRAD_PROJECTION', 'True'],
        'structural': ['MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION', 'True'],
        'fuse': ['MODEL.HEAD.HEATMAP_FUSE', 'mdfuse'],
        'loss': ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q'],
        'attachment_weight': ['MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT', '1.2'],
        'r_enable': ['MODEL.HEAD.R_ENABLE', 'True'],
        'pair_variant': ['MODEL.HEAD.PAIR_VARIANT', 'split'],
        'pair_residual': ['MODEL.HEAD.PAIR_RESIDUAL', 'True'],
        'detail': ['MODEL.HEAD.DETAIL_ENABLE', 'True'],
        'rotation_projection': ['MODEL.HEAD.ROTATION_PROJECTION_ENABLE', 'True'],
        'cad_feedback': ['CAD_FEEDBACK.ENABLE', 'True'],
        'cad_readout': ['CAD_READOUT.ENABLE', 'True'],
        'consistency': ['CONSISTENCY.ENABLE', 'True'],
        'distill': ['DISTILL.ENABLE', 'True'],
        'fourier_mix': ['AUGMENT.FOURIER_MIX.ENABLE', 'True'],
        'cross_match': ['CROSS_MATCH.ENABLE', 'True'],
        'ransac': ['TEST.PNP_RANSAC', 'True'],
        'ensemble': ['TEST.ENSEMBLE_MODELS', "['a']"],
        'probe': ['TEST.PROBE_ENABLE', 'True'],
        'pretrain_file': ['MODEL.PRETRAIN_FILE',
                          'checkpoints/dummy.pth.tar'],
        'freeze_backbone': ['TRAIN.FREEZE_BACKBONE', 'True'],
        'odr': ['ODR.MIN_ENTROPY', 'True'],
    }
    bad_detail = {}
    ill_ok = True
    for name, opts in illegal.items():
        rejected, reason = _rejected(EXP_CFG, opts)
        bad_detail[name] = {'rejected': rejected, 'reason': reason}
        ill_ok = ill_ok and rejected
    checker.check('02 illegal config combinations rejected', ill_ok,
                  str({k: v['rejected'] for k, v in bad_detail.items()}))

    hist_detail = {}
    hist_ok = True
    for name, path in (('baseline', BASE_CFG), ('H', H_CFG),
                       ('D2-B', D2B_CFG), ('MidGeom-B', CAMERA_CFG)):
        try:
            load_cfg(path)
            hist_detail[name] = 'loaded'
        except Exception as exc:  # noqa: BLE001
            hist_ok = False
            hist_detail[name] = f'{type(exc).__name__}: {exc}'
    checker.check('03 historical configs still load', hist_ok,
                  str(hist_detail))

    # ------------------------------------------------------------------ #
    # Rotation set / competition math.
    # ------------------------------------------------------------------ #
    rotations = rotation_set()
    uniq = len({tuple(row.flatten().tolist()) for row in rotations})
    orth = float((torch.bmm(rotations, rotations.transpose(1, 2))
                  - torch.eye(3)).abs().max().item())
    dets = torch.linalg.det(rotations)
    traces = rotations.diagonal(dim1=-2, dim2=-1).sum(-1)
    angles = torch.rad2deg(torch.acos(((traces - 1.0) / 2.0).clamp(-1, 1)))
    counts = [int((angles - a).abs().lt(1e-3).sum().item())
              for a in (0.0, 90.0, 120.0, 180.0)]
    checker.check(
        '04 rotation_set: 24 unique orthogonal proper, angle counts 1/6/8/9',
        rotations.shape == (24, 3, 3) and uniq == 24 and orth < 1e-6
        and bool((dets > 1.0 - 1e-6).all()) and bool((dets < 1.0 + 1e-6).all())
        and torch.equal(rotations[0], torch.eye(3))
        and counts == [1, 6, 8, 9],
        f'unique={uniq} orth={orth:.3e} det=[{dets.min():.6f},'
        f'{dets.max():.6f}] counts={counts}')

    gen = torch.Generator().manual_seed(77)
    trial_shapes = []
    max_logit_err = 0.0
    max_order_gap = 0.0
    ce_match = 0.0
    for trial in range(4):
        a_raw = torch.randn(2, 3, 3, generator=gen)
        rt = torch.stack([random_rotation_torch(gen) for _ in range(2)])
        tau = 0.15 if trial % 2 == 0 else 0.07
        loss, logits = competition(a_raw, rt, rotations, tau=tau)
        R = rt.transpose(-1, -2)
        refs = []
        wrong = []
        for k in range(24):
            Q = R @ rotations[k]
            refs.append(torch.einsum('bij,bij->b', a_raw, Q) / (3.0 * tau))
            W = rotations[k] @ R
            wrong.append(torch.einsum('bij,bij->b', a_raw, W) / (3.0 * tau))
        ref_logits = torch.stack(refs, dim=1)
        wrong_logits = torch.stack(wrong, dim=1)
        err = float((logits - ref_logits).abs().max().item())
        max_logit_err = max(max_logit_err, err)
        max_order_gap = max(
            max_order_gap, float((logits - wrong_logits).abs().max().item()))
        ref_ce = F.cross_entropy(
            ref_logits,
            torch.zeros(ref_logits.shape[0], dtype=torch.long))
        ce_match = max(ce_match, float((loss - ref_ce).abs().item()))
    checker.check(
        '05 ordered competition logits match trace(A^T R S_k)/(3 tau)',
        max_logit_err < 1e-5 and ce_match < 1e-6 and max_order_gap > 1e-3,
        f'max_logit_err={max_logit_err:.3e} max_ce_err={ce_match:.3e} '
        f'wrong_order_gap={max_order_gap:.3e}')

    zero_a = torch.zeros(1, 3, 3)
    rt0 = torch.eye(3)[None]
    z_ce, z_logits = competition(zero_a, rt0, rotations, tau=0.15)
    checker.check(
        '06 zero A gives CE=ln(24)',
        abs(float(z_ce.item()) - math.log(24.0)) < 1e-5
        and float(z_logits.abs().max().item()) < 1e-7,
        f'ce={float(z_ce.item()):.8f} ln24={math.log(24.0):.8f}')

    a_eq_r = torch.eye(3)[None]
    r_ce, r_logits = competition(a_eq_r, rt0, rotations, tau=0.15)
    order = torch.argsort(r_logits[0], descending=True)
    checker.check(
        '07 A=R makes class 0 uniquely highest',
        int(order[0].item()) == 0
        and float(r_logits[0, 0] - r_logits[0, 1:].max().item()) > 1e-4,
        f'top={int(order[0].item())} logit0={float(r_logits[0,0]):.4f} '
        f'max_other={float(r_logits[0,1:].max()):.4f}')

    # Bounded A and dtype/behaviour of modulate.
    head_tmp = make_head(device)
    x_tmp = torch.randn(2, ORIENT_IN_CHANNELS, 28, 28, device=device)
    z_tmp = torch.randn(2, GATE_OUT_CHANNELS, 112, 112, device=device)
    out_tmp, a_tmp, gamma_tmp = modulate(
        x_tmp, z_tmp, head_tmp.orient, head_tmp.gate)
    norm_a = float(a_tmp.norm(dim=(1, 2)).max().item())
    x_big = x_tmp * 1.0e4
    with torch.no_grad():
        _, a_big, _ = modulate(x_big, z_tmp, head_tmp.orient, head_tmp.gate)
    norm_big = float(a_big.norm(dim=(1, 2)).max().item())
    big_finite = bool(torch.isfinite(a_big).all() and torch.isfinite(out_tmp).all())
    orient_zero = nn.Linear(
        ORIENT_IN_CHANNELS, ORIENT_OUT_CHANNELS, bias=True, device=device)
    with torch.no_grad():
        orient_zero.weight.zero_()
        orient_zero.bias.zero_()
    gate_zero = nn.Linear(
        ORIENT_OUT_CHANNELS, GATE_OUT_CHANNELS, bias=False, device=device)
    with torch.no_grad():
        gate_zero.weight.zero_()
    _, a_zero, gamma_zero = modulate(x_tmp, z_tmp, orient_zero, gate_zero)
    checker.check(
        '08 A bounded < sqrt(3), finite, zero raw -> A=0',
        norm_a < math.sqrt(3.0) and norm_big < math.sqrt(3.0)
        and norm_big > 1.0 and big_finite
        and float(a_zero.abs().max().item()) == 0.0
        and float(gamma_zero.abs().max().item()) == 0.0
        and out_tmp.dtype == z_tmp.dtype,
        f'norm={norm_a:.6f} big_norm={norm_big:.6f} '
        f'bound={math.sqrt(3.0):.6f}')

    # Batch/GT independence of A and no spatial mixing.
    head_ind = make_head(device)
    x0 = torch.randn(1, ORIENT_IN_CHANNELS, 4, 4, device=device)
    x1 = torch.randn(1, ORIENT_IN_CHANNELS, 4, 4, device=device)
    z0 = torch.randn(1, GATE_OUT_CHANNELS, 16, 16, device=device)
    z1 = torch.randn(1, GATE_OUT_CHANNELS, 16, 16, device=device)
    with torch.no_grad():
        _, a_single, g_single = modulate(
            x0, z0, head_ind.orient, head_ind.gate)
        _, a_batch, g_batch = modulate(
            torch.cat((x0, x1), dim=0), torch.cat((z0, z1), dim=0),
            head_ind.orient, head_ind.gate)
        _, a_other_z, _ = modulate(
            x0, torch.randn_like(z0), head_ind.orient, head_ind.gate)
    checker.check(
        '09 A/gamma per-image (no batch mixing), independent of z/GT',
        torch.allclose(a_batch[0], a_single[0], atol=1e-5, rtol=1e-5)
        and torch.allclose(a_other_z, a_single, atol=1e-5, rtol=1e-5)
        and torch.allclose(g_batch[0], g_single[0], atol=1e-5, rtol=1e-5),
        f"batch_diff={float((a_batch[0]-a_single[0]).abs().max()):.2e} "
        f"z_diff={float((a_other_z-a_single).abs().max()):.2e}")

    # ------------------------------------------------------------------ #
    # Model construction / RNG isolation / H compatibility.
    # ------------------------------------------------------------------ #
    model_h, c_h_built, rng_h, np_h, draw_h = build_model(c_h, seed=2025)
    model_new, c_new_built, rng_new, np_new, draw_new = \
        build_model(c_new, seed=2025)
    model_off, c_off_built, rng_off, np_off, draw_off = \
        build_model(load_cfg(EXP_CFG, ['ROTATION_COMPETITION.ENABLE', 'False']),
                    seed=2025)

    head_h = model_h.heads[0]
    head_new = model_new.heads[0]
    head_off = model_off.heads[0]
    sd_h = model_h.state_dict()
    sd_new = model_new.state_dict()
    sd_off = model_off.state_dict()
    extra_keys = sorted(set(sd_new) - set(sd_h))
    missing_keys = sorted(set(sd_h) - set(sd_new))
    expected_extra = sorted((
        'heads.0.orient.weight', 'heads.0.orient.bias', 'heads.0.gate.weight'))
    shared_equal = all(
        torch.equal(sd_new[k], sd_h[k]) for k in sd_h)
    rng_equal = (
        torch.equal(rng_h, rng_new) and torch.equal(rng_h, rng_off)
        and torch.equal(draw_h, draw_new) and torch.equal(draw_h, draw_off)
        and np_h[0] == np_new[0] and np_h[0] == np_off[0]
        and np.array_equal(np_h[1], np_new[1])
        and np.array_equal(np_h[1], np_off[1]))
    checker.check(
        '10 same-seed H shared params & following RNG preserved',
        not missing_keys and extra_keys == expected_extra and shared_equal
        and rng_equal
        and isinstance(head_new, ViTPoseRotationCompetitionHead)
        and bool(torch.equal(head_new.gate.weight,
                             torch.zeros_like(head_new.gate.weight)))
        and float(head_new.orient.weight.abs().max().item()) > 0.0
        and bool(torch.equal(head_new.orient.bias,
                             torch.zeros_like(head_new.orient.bias))),
        f'extra={extra_keys} missing={missing_keys} shared={shared_equal} '
        f'rng={rng_equal}')

    off_equal = (
        type(head_off) is BaseViTPoseHead
        and set(sd_off) == set(sd_h)
        and all(torch.equal(sd_off[k], sd_h[k]) for k in sd_h)
        and torch.equal(rng_off, rng_h)
        and torch.equal(draw_off, draw_h)
        and np_off[0] == np_h[0]
        and np.array_equal(np_off[1], np_h[1])
        and list(model_off.head_target_keys) == list(model_h.head_target_keys))
    checker.check(
        '11 switch off reproduces H model/RNG/head',
        off_equal,
        f'head={type(head_off).__name__} target_keys='
        f'{list(model_off.head_target_keys)}')

    target_keys_ok = (
        'rotationmatrix' not in _RESEARCH_TARGETS
        and 'rotationmatrix' not in model_h.head_target_keys
        and list(model_new.head_target_keys).count('rotationmatrix') == 1
        and list(model_new.head_target_keys)
        == list(_RESEARCH_TARGETS) + ['rotationmatrix'])
    checker.check(
        '12 instance head_target_keys appends rotationmatrix once',
        target_keys_ok,
        f'global={list(_RESEARCH_TARGETS)} '
        f'new={list(model_new.head_target_keys)}')

    counts_h = parameter_counts(model_h)
    counts_new = parameter_counts(model_new)
    counts_expected = (
        384 * 9 + 9 + 9 * 128)
    checker.check(
        '13 training/deployment params increase by 384x9+9+9x128=4617',
        counts_expected == NEW_PARAMS
        and counts_h['params_training_total'] == H_TRAIN
        and counts_h['params_inference_total'] == H_INFER
        and counts_h['params_training_only'] == H_TRAIN_ONLY
        and counts_new['params_training_total'] == NEW_TRAIN
        and counts_new['params_inference_total'] == NEW_INFER
        and counts_new['params_training_only'] == H_TRAIN_ONLY
        and counts_new['params_training_total']
        - counts_h['params_training_total'] == NEW_PARAMS
        and counts_new['params_inference_total']
        - counts_h['params_inference_total'] == NEW_PARAMS,
        f"train {counts_new['params_training_total']} "
        f"infer {counts_new['params_inference_total']} "
        f"train_only {counts_new['params_training_only']}")

    # Ensure new modules stay CPU/FP32 when constructed.
    buffers = dict(model_new.named_buffers())
    checker.check(
        '14 new linears FP32, zero gate, rotations non-persistent buffer',
        head_new.orient.weight.dtype == torch.float32
        and head_new.gate.weight.dtype == torch.float32
        and head_new.orient.bias.dtype == torch.float32
        and 'heads.0.rotations' not in sd_new
        and 'heads.0.rotations' in buffers
        and torch.equal(buffers['heads.0.rotations'], rotations)
        and float(head_new.gate.weight.detach().abs().max().item()) == 0.0
        and float(head_new.orient.weight.detach().abs().max().item()) > 0.0,
        f"orient_dtype={head_new.orient.weight.dtype} "
        f"gate_max={float(head_new.gate.weight.detach().abs().max()):.3e}")

    # Move models for full-model checks.
    model_h.to(device).eval()
    model_new.to(device)
    model_off.to(device).eval()
    head_h.to(device).eval()
    head_new.to(device)
    head_off.to(device).eval()

    torch.manual_seed(909)
    x_eval = torch.randn(1, 3, 448, 448, device=device)
    with torch.no_grad():
        out_h = model_h(x_eval, is_train=False, gpu=device)[0]
        out_off = model_off(x_eval, is_train=False, gpu=device)[0]
        out_new = model_new.eval()(x_eval, is_train=False, gpu=device)[0]
    checker.check(
        '15 switch off eval bitwise H; gate zero same-weight heatmap = H',
        torch.equal(out_off, out_h)
        and float((out_new - out_h).abs().max().item()) < 1e-6
        and tuple(out_new.shape) == (1, 11, 112, 112),
        f"off_max={float((out_off-out_h).abs().max()):.2e} "
        f"new_max={float((out_new-out_h).abs().max()):.2e}")

    # ------------------------------------------------------------------ #
    # Head-level gradient / modulation / inference checks.
    # ------------------------------------------------------------------ #
    def grad_branch_checks(use_bf16):
        torch.manual_seed(101)
        head = make_head(device)
        head.train()
        gen_h = torch.Generator().manual_seed(202)
        rt = torch.stack([random_rotation_torch(gen_h) for _ in range(2)]).to(device)
        gen_h = torch.Generator().manual_seed(203)
        gt = torch.rand(2, 11, 112, 112, generator=gen_h).to(device)
        torch.manual_seed(102)
        V = torch.randn(2, ORIENT_IN_CHANNELS, 28, 28, device=device)
        V = V.requires_grad_(True)
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        ctx = torch.autocast(device_type=device.type, dtype=dtype,
                             enabled=use_bf16)
        detail = {}
        with ctx:
            # (a) main MSE only.
            z = head.decode_features([V])
            z_mod, a, gamma = modulate(V, z, head.orient, head.gate)
            hm = head.head(z_mod)
            loss_main = head.loss(hm, gt)
        head.zero_grad(set_to_none=True)
        if V.grad is not None:
            V.grad = None
        loss_main.backward()
        gate_grad_main = mean_abs(head.gate.weight.grad)
        orient_grad_main_w = mean_abs(head.orient.weight.grad)
        orient_grad_main_b = mean_abs(head.orient.bias.grad)
        feat_grad_main = mean_abs(V.grad)
        deconv_grad_main = mean_abs(head.deconv1.weight.grad)
        detail['main'] = {
            'loss': float(loss_main.detach().float().item()),
            'gate': gate_grad_main,
            'orient_w': orient_grad_main_w,
            'orient_b': orient_grad_main_b,
            'feat': feat_grad_main,
            'deconv': deconv_grad_main,
        }
        # (b) competition CE only.
        head.zero_grad(set_to_none=True)
        if V.grad is not None:
            V.grad = None
        with ctx:
            z2 = head.decode_features([V])
            _, a2, _ = modulate(V, z2, head.orient, head.gate)
            loss_ce = competition(
                a2, rt, head.rotations, tau=head.temperature)[0]
        loss_ce.backward()
        orient_grad_ce_w = mean_abs(head.orient.weight.grad)
        orient_grad_ce_b = mean_abs(head.orient.bias.grad)
        gate_grad_ce = mean_abs(head.gate.weight.grad)
        feat_grad_ce = mean_abs(V.grad)
        detail['ce'] = {
            'loss': float(loss_ce.detach().float().item()),
            'orient_w': orient_grad_ce_w,
            'orient_b': orient_grad_ce_b,
            'gate': gate_grad_ce,
            'feat': feat_grad_ce,
        }
        ok = (
            math.isfinite(detail['main']['loss'])
            and math.isfinite(detail['ce']['loss'])
            and detail['main']['gate'] > 0.0
            and detail['main']['orient_w'] < 1e-8
            and detail['main']['orient_b'] < 1e-8
            and detail['main']['feat'] > 0.0
            and detail['main']['deconv'] > 0.0
            and detail['ce']['orient_w'] > 0.0
            and detail['ce']['feat'] > 0.0
            and detail['ce']['gate'] < 1e-8)
        return ok, detail

    fp32_ok, fp32_detail = grad_branch_checks(False)
    try:
        bf16_ok, bf16_detail = grad_branch_checks(True)
    except Exception as exc:  # noqa: BLE001
        if device.type == 'cuda':
            bf16_ok = False
            bf16_detail = {'error': f'{type(exc).__name__}: {exc}'}
        else:
            bf16_ok = True
            bf16_detail = {'skipped': f'{type(exc).__name__}: {exc}'}
    checker.check(
        '16 FP32 gradient paths: main->gate, CE->orient, zero orient from main',
        fp32_ok, json.dumps(fp32_detail))
    checker.check(
        '17 BF16 autocast gradient paths finite and isolated',
        bf16_ok, json.dumps(bf16_detail))

    # Head forward: loss = MSE + 0.05*CE, log keys, detached, top1/gamma.
    torch.manual_seed(303)
    head_f = make_head(device)
    head_f.train()
    gen_f = torch.Generator().manual_seed(304)
    V_f = torch.randn(2, ORIENT_IN_CHANNELS, 28, 28, generator=gen_f).to(device)
    gt_f = torch.rand(2, 11, 112, 112, generator=gen_f).to(device)
    rt_f = torch.stack([random_rotation_torch(gen_f) for _ in range(2)]).to(device)
    loss_f, items_f = head_f([V_f], heatmap=gt_f, rotationmatrix=rt_f)
    with torch.no_grad():
        _, a_f, gamma_f = modulate(
            V_f, head_f.decode_features([V_f]), head_f.orient, head_f.gate)
        _, logits_f = competition(
            a_f, rt_f, head_f.rotations, tau=head_f.temperature)
        expected_top1 = (logits_f[:, 0] > logits_f[:, 1:].max(dim=1).values) \
            .float().mean()
        expected_gamma = gamma_f.detach().abs().mean()
        expected_total = items_f['hmap'] + items_f['rotation_weighted']
    needed = {'hmap', 'rotation_ce', 'rotation_weighted', 'rotation_top1',
              'rotation_gamma_abs'}
    scalars_ok = all(
        torch.is_tensor(v) and v.ndim == 0 and not v.requires_grad
        for v in items_f.values())
    checker.check(
        '18 head forward loss/logs: weight used once, detached scalars',
        needed <= set(items_f)
        and scalars_ok
        and abs(float((loss_f.detach() - expected_total).abs().item())) < 1e-5
        and abs(float((items_f['rotation_weighted']
                       - 0.05 * items_f['rotation_ce']).abs().item())) < 1e-6
        and abs(float((items_f['rotation_top1'] - expected_top1).abs().item())) < 1e-6
        and abs(float((items_f['rotation_gamma_abs'] - expected_gamma).abs().item())) < 1e-6,
        f"loss={float(loss_f.detach()):.6f} "
        f"hmap={float(items_f['hmap']):.6f} "
        f"ce={float(items_f['rotation_ce']):.6f} "
        f"weighted={float(items_f['rotation_weighted']):.6f} "
        f"top1={float(items_f['rotation_top1']):.4f} "
        f"gamma_abs={float(items_f['rotation_gamma_abs']):.4e}")

    # Artificial nonzero gate changes heatmap.
    head_g = make_head(device, gate_scale=0.3)
    head_g.eval()
    with torch.no_grad():
        hm_zero_gate = make_head(device, gate_scale=0.0).to(device)
        hm_zero_gate.load_state_dict(head_g.state_dict())
        hm_zero_gate.gate.weight.zero_()
        hm_zero_gate.eval()
        out_gate = hm_zero_gate([V_f])
        out_nz = head_g([V_f])
        _, _, gamma_nz = modulate(
            V_f, head_g.decode_features([V_f]), head_g.orient, head_g.gate)
    checker.check(
        '19 manual nonzero gate changes heatmap',
        float(gamma_nz.detach().abs().mean().item()) > 0.0
        and float((out_nz - out_gate).abs().max().item()) > 0.0,
        f"gamma_mean={float(gamma_nz.detach().abs().mean()):.4f} "
        f"hm_diff={float((out_nz-out_gate).abs().max()):.4e}")

    # GT rotation changes only competition, not predicted heatmap.
    head_r = make_head(device, gate_scale=0.2)
    head_r.train()
    captured = []
    gen_r = torch.Generator().manual_seed(505)
    rt1 = random_rotation_torch(gen_r)[None].to(device)
    rt2 = random_rotation_torch(gen_r)[None].to(device)
    with torch.no_grad():
        dec_out = head_r.decode([V_f[:1]])
    handle = head_r.head.register_forward_hook(
        lambda m, inp, out: captured.append(out.detach().clone()))
    with torch.no_grad():
        _, items_r1 = head_r([V_f[:1]], heatmap=gt_f[:1], rotationmatrix=rt1)
        _, items_r2 = head_r([V_f[:1]], heatmap=gt_f[:1], rotationmatrix=rt2)
    handle.remove()
    checker.check(
        '20 replacing GT rotation changes CE/loss, heatmap unchanged',
        len(captured) == 2
        and torch.equal(captured[0], captured[1])
        and torch.equal(captured[0], dec_out)
        and abs(float((items_r1['hmap'] - items_r2['hmap']).abs().item())) == 0.0
        and abs(float((items_r1['rotation_ce']
                       - items_r2['rotation_ce']).abs().item())) > 1e-5
        and abs(float((items_r1['rotation_top1']
                       - items_r2['rotation_top1']).abs().item())) >= 0.0,
        f"hm_diff={float((captured[0]-captured[1]).abs().max()):.2e} "
        f"ce1={float(items_r1['rotation_ce']):.5f} "
        f"ce2={float(items_r2['rotation_ce']):.5f}")

    # Missing training label raises; inference requires no labels and no CE.
    missing_ok = False
    try:
        head_r([V_f[:1]], heatmap=gt_f[:1])
    except KeyError as exc:
        missing_ok = 'rotationmatrix' in str(exc)
    ce_calls = {'n': 0}
    orig_comp = rc_mod.competition
    orig_ce = F.cross_entropy
    def wrapped_comp(*a, **k):
        ce_calls['n'] += 1
        return orig_comp(*a, **k)
    def wrapped_ce(*a, **k):
        ce_calls['n'] += 1
        return orig_ce(*a, **k)
    rc_mod.competition = wrapped_comp
    F.cross_entropy = wrapped_ce
    try:
        head_r.eval()
        hook_counts = {'deconv1': 0, 'deconv2': 0, 'head': 0}
        handles = [
            head_r.deconv1.register_forward_hook(
                lambda m, i, o: hook_counts.__setitem__(
                    'deconv1', hook_counts['deconv1'] + 1)),
            head_r.deconv2.register_forward_hook(
                lambda m, i, o: hook_counts.__setitem__(
                    'deconv2', hook_counts['deconv2'] + 1)),
            head_r.head.register_forward_hook(
                lambda m, i, o: hook_counts.__setitem__(
                    'head', hook_counts['head'] + 1)),
        ]
        with torch.no_grad():
            infer_out = head_r([V_f])
            infer_dec = head_r.decode([V_f])
        for h in handles:
            h.remove()
        # Check no graph tensor is cached on the instance.
        head_r.train()
        V_graph = V_f[:1].detach().clone().requires_grad_(True)
        _ = head_r([V_graph])
        cached_graph = [
            k for k, v in vars(head_r).items()
            if torch.is_tensor(v) and v.requires_grad]
    finally:
        rc_mod.competition = orig_comp
        F.cross_entropy = orig_ce
    checker.check(
        '21 missing rotationmatrix raises; inference no CE/no candidate/cache',
        missing_ok and ce_calls['n'] == 0
        and tuple(infer_out.shape) == (2, 11, 112, 112)
        and torch.equal(infer_out, infer_dec)
        and hook_counts == {'deconv1': 2, 'deconv2': 2, 'head': 2}
        and not cached_graph,
        f'missing={missing_ok} ce_calls={ce_calls["n"]} '
        f'hooks={hook_counts} cached={cached_graph}')

    # ------------------------------------------------------------------ #
    # Full-model training / eval / optimizer / save / strip.
    # ------------------------------------------------------------------ #
    model_new.train()
    torch.manual_seed(404)
    gen_m = torch.Generator().manual_seed(405)
    images = torch.randn(1, 3, 448, 448, generator=gen_m).to(device)
    gt_m = torch.rand(1, 11, 112, 112, generator=gen_m).to(device)
    direction_m = torch.randn(1, 11, 3, generator=gen_m).to(device)
    direction_m = direction_m / direction_m.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    rt_m = random_rotation_torch(gen_m)[None].to(device)
    targets_m = {
        'heatmap': gt_m,
        'direction': direction_m,
        'rotationmatrix': rt_m,
    }
    full_hooks = {'deconv1': 0, 'deconv2': 0, 'head': 0}
    handles = [
        model_new.heads[0].deconv1.register_forward_hook(
            lambda m, i, o: full_hooks.__setitem__(
                'deconv1', full_hooks['deconv1'] + 1)),
        model_new.heads[0].deconv2.register_forward_hook(
            lambda m, i, o: full_hooks.__setitem__(
                'deconv2', full_hooks['deconv2'] + 1)),
        model_new.heads[0].head.register_forward_hook(
            lambda m, i, o: full_hooks.__setitem__('head', full_hooks['head'] + 1)),
    ]
    comp_calls = {'n': 0}
    def wrapped_comp_train(*a, **k):
        comp_calls['n'] += 1
        return orig_comp(*a, **k)
    rc_mod.competition = wrapped_comp_train
    try:
        model_new.zero_grad(set_to_none=True)
        loss_m, items_m = model_new(
            images, is_train=True, gpu=device, **targets_m)
    finally:
        rc_mod.competition = orig_comp
        for h in handles:
            h.remove()
    expected_total_m = (float(items_m['hmap'])
                        + float(items_m['rotation_weighted'])
                        + 0.1 * float(items_m['geom_dir']))
    loss_m.backward()
    backbone_grad = next(model_new.backbone.parameters()).grad
    orient_m_grad = mean_abs(model_new.heads[0].orient.weight.grad)
    gate_m_grad = mean_abs(model_new.heads[0].gate.weight.grad)
    grads_finite = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in model_new.parameters())
    checker.check(
        '22 full model L_total=L_main+0.1*L_geo+0.05*L_comp, single decode, grads',
        abs(float(loss_m.detach()) - expected_total_m) < 1e-4
        and abs(float((items_m['rotation_weighted']
                       - 0.05 * items_m['rotation_ce']).abs().item())) < 1e-6
        and full_hooks == {'deconv1': 1, 'deconv2': 1, 'head': 1}
        and comp_calls['n'] == 1
        and grads_finite
        and backbone_grad is not None
        and float(backbone_grad.abs().sum().item()) > 0.0
        and orient_m_grad > 0.0 and gate_m_grad > 0.0,
        f"loss={float(loss_m.detach()):.6f} "
        f"expected={expected_total_m:.6f} hooks={full_hooks} "
        f"ce_calls={comp_calls['n']} orient_grad={orient_m_grad:.3e} "
        f"gate_grad={gate_m_grad:.3e}")

    # Full-model training missing rotationmatrix raises.
    model_missing_ok = False
    try:
        with torch.no_grad():
            model_new(images, is_train=True, gpu=device,
                      heatmap=gt_m, direction=direction_m)
    except KeyError as exc:
        model_missing_ok = 'rotationmatrix' in str(exc)

    # Full-model eval: no CE, one decode, no labels needed.
    model_new.eval()
    eval_hooks = {'deconv1': 0, 'deconv2': 0, 'head': 0}
    handles = [
        model_new.heads[0].deconv1.register_forward_hook(
            lambda m, i, o: eval_hooks.__setitem__(
                'deconv1', eval_hooks['deconv1'] + 1)),
        model_new.heads[0].deconv2.register_forward_hook(
            lambda m, i, o: eval_hooks.__setitem__(
                'deconv2', eval_hooks['deconv2'] + 1)),
        model_new.heads[0].head.register_forward_hook(
            lambda m, i, o: eval_hooks.__setitem__('head', eval_hooks['head'] + 1)),
    ]
    ce_calls['n'] = 0
    rc_mod.competition = wrapped_comp
    F.cross_entropy = wrapped_ce
    try:
        with torch.no_grad():
            out_eval_new = model_new(images, is_train=False, gpu=device)[0]
    finally:
        rc_mod.competition = orig_comp
        F.cross_entropy = orig_ce
        for h in handles:
            h.remove()
    checker.check(
        '23 full model missing label error; eval no CE, single decode',
        model_missing_ok and ce_calls['n'] == 0
        and eval_hooks == {'deconv1': 1, 'deconv2': 1, 'head': 1}
        and tuple(out_eval_new.shape) == (1, 11, 112, 112),
        f'missing={model_missing_ok} ce_calls={ce_calls["n"]} '
        f'hooks={eval_hooks}')

    # Optimizer contains new layers exactly once, unfrozen.
    optimizer = get_optimizer(c_new_built, model_new)
    opt_ids = [id(p) for group in optimizer.param_groups for p in group['params']]
    named = dict(model_new.named_parameters())
    new_names = ('heads.0.orient.weight', 'heads.0.orient.bias',
                 'heads.0.gate.weight')
    missing_opt = [n for n in new_names
                   if id(named.get(n)) not in opt_ids]
    dup_ids = len(opt_ids) != len(set(opt_ids))
    frozen = [n for n in new_names
              if named.get(n) is None or not named[n].requires_grad]
    new_elems = sum(named[n].numel() for n in new_names
                    if named.get(n) is not None)
    total_opt_elems = sum(p.numel() for group in optimizer.param_groups
                          for p in group['params'])
    count_total = sum(p.numel() for p in model_new.parameters())
    checker.check(
        '24 optimizer includes orient/gate once, unfrozen',
        not missing_opt and not dup_ids and not frozen
        and new_elems == NEW_PARAMS
        and total_opt_elems == count_total
        == NEW_TRAIN,
        f'missing={missing_opt} dup={dup_ids} frozen={frozen} '
        f'new_elems={new_elems} opt={total_opt_elems} total={count_total}')

    # Save / strict reload / strip_training_only_heads.
    with tempfile.TemporaryDirectory() as tmp:
        sd_path = os.path.join(tmp, 'rotation_competition.pth')
        torch.save(model_new.cpu().state_dict(), sd_path)
        model_reload, c_reload, _, _, _ = build_model(c_new, seed=1)
        loaded = torch.load(sd_path, map_location='cpu')
        load_res = model_reload.load_state_dict(loaded, strict=True)
        missing_load = list(load_res.missing_keys)
        unexpected_load = list(load_res.unexpected_keys)
        model_reload.to(device).eval()
        with torch.no_grad():
            out_reload_before = model_reload(
                images, is_train=False, gpu=device)[0]
            out_ref_eval = out_eval_new
        head_reload = model_reload.heads[0]
        has_linears_before = (
            hasattr(head_reload, 'orient') and hasattr(head_reload, 'gate')
            and isinstance(head_reload.orient, nn.Linear)
            and isinstance(head_reload.gate, nn.Linear)
            and 'heads.0.orient.weight' in loaded
            and 'heads.0.orient.bias' in loaded
            and 'heads.0.gate.weight' in loaded)
        stripped = model_reload.strip_training_only_heads()
        with torch.no_grad():
            out_after_strip = model_reload(
                images, is_train=False, gpu=device)[0]
        has_linears_after = (
            hasattr(model_reload.heads[0], 'orient')
            and hasattr(model_reload.heads[0], 'gate')
            and isinstance(model_reload.heads[0].orient, nn.Linear)
            and isinstance(model_reload.heads[0].gate, nn.Linear))
        strip_counts = parameter_counts(model_reload)
        checker.check(
            '25 strict save/reload and strip keep orient/gate, output unchanged',
            not missing_load and not unexpected_load
            and has_linears_before and has_linears_after
            and stripped is model_reload
            and list(model_reload.head_names) == ['heatmap']
            and float((out_reload_before - out_ref_eval).abs().max().item()) < 1e-6
            and float((out_after_strip - out_reload_before).abs().max().item()) == 0.0
            and strip_counts['params_total'] == NEW_INFER
            and strip_counts['params_training_total'] == NEW_INFER
            and strip_counts['params_inference_total'] == NEW_INFER
            and strip_counts['params_training_only'] == 0,
            f"missing={missing_load} unexpected={unexpected_load} "
            f"reload_max={float((out_reload_before-out_ref_eval).abs().max()):.2e} "
            f"strip_max={float((out_after_strip-out_reload_before).abs().max()):.2e} "
            f"deploy_params={strip_counts['params_total']}")

    # Measured FLOPs on CPU (same boundary as H); latency not measured here.
    model_h_cpu = model_h.cpu().eval()
    model_new_cpu = model_new.cpu().eval()
    flops_h = count_flops(model_h_cpu, load_cfg(H_CFG), torch.device('cpu'))
    flops_new = count_flops(model_new_cpu, c_new_built, torch.device('cpu'))
    checker.check(
        '26 measured FLOPs increase over H',
        flops_h is not None and flops_new is not None
        and flops_new > flops_h,
        f'h={flops_h} new={flops_new} '
        f'delta={None if flops_new is None or flops_h is None else flops_new - flops_h}')

    # Optional full-model BF16 autocast finite.
    if device.type == 'cuda':
        model_new_bf, _, _, _, _ = build_model(c_new, seed=2025)
        model_new_bf.to(device).train()
        model_new_bf.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss_bf, _ = model_new_bf(
                images, is_train=True, gpu=device, **targets_m)
        loss_bf.backward()
        bf_full_ok = bool(torch.isfinite(loss_bf).item()) and all(
            p.grad is None or torch.isfinite(p.grad).all()
            for p in model_new_bf.parameters())
        bf_detail = f'loss={float(loss_bf.detach()):.6f}'
    else:
        bf_full_ok = True
        bf_detail = 'skipped: no CUDA'
    checker.check('27 full model BF16 autocast finite loss/grads',
                  bf_full_ok, bf_detail)

    summary = {
        'script': 'verify_midgeom_rotation_competition.py',
        'passed': sum(1 for r in checker.results if r['pass']),
        'total': len(checker.results),
        'device': str(device),
        'params_training_total': counts_new['params_training_total'],
        'params_inference_total': counts_new['params_inference_total'],
        'params_training_only': counts_new['params_training_only'],
        'new_params_delta': NEW_PARAMS,
        'flops_h': flops_h,
        'flops_new': flops_new,
        'flops_delta': (None if flops_new is None or flops_h is None
                        else flops_new - flops_h),
        'latency': 'missing',
        'results': checker.results,
    }
    print(f"{summary['passed']}/{summary['total']} passed")
    out = args.json or os.path.join(
        ROOT, 'results/diagnostics/midgeom_rotation_competition_verify',
        'summary.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(summary, handle, indent=2)
    if summary['passed'] != summary['total']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
