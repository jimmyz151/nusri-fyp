"""No-training verification for MiDGeom-Detail.

Uses only artificial tensors, config files and the fixed DARK/environment
helpers.  Never reads SPEED+ images, masks, styles or labels, and never starts
training, subset evaluation or official tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import _init_paths
from config import cfg, update_config
from nets import build_spnv2
from nets.heads.vitpose_detail import (
    DetailEncoder, OverlappingDetailHighPass, ViTPoseDetailHead,
)
from utils.cost import count_flops, parameter_counts
from utils.postprocess import _dark_kernel_size, _refine_dark_udp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
EXP_CFG = 'configs/active/zznet-S-midgeom-detail.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
B_CFG = 'configs/active/zznet-S-midgeom-camera.yaml'
PAIR_R_CFG = 'configs/active/zznet-S-pair-r.yaml'
N2_CFG = 'configs/active/zznet-S-n2a-mdfuse.yaml'
N3_CFG = 'configs/active/zznet-S-n3a-msfuse.yaml'

H_TRAIN = 23927991
H_INFER = 22725003
H_TRAIN_ONLY = 1202988
H_FLOPS = 48070150144
NEW_PARAMS = 11104
DETAIL_TRAIN = H_TRAIN + NEW_PARAMS
DETAIL_INFER = H_INFER + NEW_PARAMS
DETAIL_FLOPS = 48358361088
DETAIL_FLOPS_DELTA = DETAIL_FLOPS - H_FLOPS
HEATMAP_SHAPE = (112, 112)
DETAIL_STAT_KEYS = (
    'detail_feature_rms', 'detail_gate_mean', 'detail_gate_std',
    'detail_highpass_rms', 'detail_injection_rms', 'detail_decoder_rms',
    'detail_injection_ratio', 'detail_projection_weight_norm',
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


def cfg_diff(a, b):
    fa, fb = flatten_cfg(a), flatten_cfg(b)
    diff = {}
    for key in sorted(set(fa) | set(fb)):
        va, vb = fa.get(key, '<missing>'), fb.get(key, '<missing>')
        if va != vb:
            diff[key] = {'parent': va, 'new': vb}
    return diff


def build_model(path, seed=2025, pretrained=False):
    c = load_cfg(path)
    c.defrost()
    if not pretrained:
        c.MODEL.BACKBONE.PRETRAINED = None
    c.MODEL.PRETRAIN_FILE = None
    c.freeze()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_spnv2(c)
    rng_state = torch.random.get_rng_state()
    np_state = np.random.get_state()
    return model, c, rng_state, np_state


def _raises(fn, exc=(ValueError, AssertionError)):
    try:
        fn()
    except exc:
        return True
    return False


class Checker:
    def __init__(self):
        self.results = []

    def check(self, name, cond, detail=''):
        ok = bool(cond)
        self.results.append({'name': name, 'pass': ok, 'detail': detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}"
              + (f'  {detail}' if detail else ''))
        return ok


def _rms(t):
    return float(t.detach().float().pow(2).mean().sqrt().item())


def _direct_7x7_lowpass(x, kernel_2d):
    c = int(x.shape[1])
    k = kernel_2d.to(device=x.device, dtype=torch.float32)
    weight = k.view(1, 1, 7, 7).expand(c, 1, 7, 7).contiguous()
    pad = F.pad(x.float(), (3, 3, 3, 3), mode='reflect')
    return F.conv2d(pad, weight, bias=None, stride=1, padding=0, groups=c)


def dark_math_check():
    """Reproduce the pre-registered DARK shift-response sanity check.

    Only verifies how the operator reacts to an ideal half-pixel Gaussian
    displacement, not real training benefit.
    """
    height = width = 112
    sigma = 2.0
    values = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75,
              2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75]
    yy, xx = np.meshgrid(np.arange(height, dtype=np.float64),
                         np.arange(width, dtype=np.float64), indexing='ij')
    g0_list, gt_list, centers = [], [], []
    for a in values:
        for b in values:
            cx, cy = 48.0 + a, 48.0 + b
            g0 = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2))
            gt = np.exp(-((xx - (cx + 0.5)) ** 2 + (yy - cy) ** 2)
                        / (2.0 * sigma ** 2))
            g0_list.append(g0)
            gt_list.append(gt)
            centers.append((cx, cy))
    g0 = torch.tensor(np.stack(g0_list), dtype=torch.float32)
    gt = torch.tensor(np.stack(gt_list), dtype=torch.float32)
    residual = gt - g0  # [N,112,112]

    # Fixed non-overlapping 4x4 block mean subtraction (aligned at 0 mod 4).
    blocks = residual.reshape(residual.shape[0], 28, 4, 28, 4)
    fixed = blocks - blocks.mean(dim=(2, 4), keepdim=True)
    fixed = fixed.reshape_as(residual)

    # Current overlapping separable high-pass operator on the residual.
    hp = OverlappingDetailHighPass(channels=1)
    overlap = hp(residual.unsqueeze(1)).squeeze(1).float()

    kernel_size = _dark_kernel_size(sigma)
    centers_arr = np.asarray(centers, dtype=np.float64)
    out = {}
    for name, res in (('full_residual', residual),
                      ('fixed_4x4_block_mean', fixed),
                      ('overlapping_highpass', overlap)):
        heat = (g0 + res).detach().numpy().astype(np.float64)
        flat = heat.reshape(len(heat), -1)
        idx = flat.argmax(axis=1)
        coords = np.stack((idx % width, idx // width), axis=1).astype(np.float64)
        refined = _refine_dark_udp(coords, heat, kernel_size)
        dx = refined[:, 0] - centers_arr[:, 0]
        dy = refined[:, 1] - centers_arr[:, 1]
        out[name] = {
            'horizontal_displacement_mean': float(dx.mean()),
            'horizontal_displacement_std': float(dx.std(ddof=0)),
            'horizontal_displacement_min': float(dx.min()),
            'horizontal_displacement_max': float(dx.max()),
            'vertical_error_mean': float(dy.mean()),
            'vertical_error_std': float(dy.std(ddof=0)),
            'vertical_error_max_abs': float(np.abs(dy).max()),
        }
    references = {
        'full_residual_mean': 0.5000,
        'fixed_4x4_block_mean': 0.2152,
        'overlapping_highpass_mean': 0.2154,
        'fixed_4x4_block_std': 0.07304,
        'overlapping_highpass_std': 0.00157,
    }
    return {
        'n_initial_centers': len(centers),
        'sigma': sigma,
        'dark_kernel_size': int(kernel_size),
        'grid_step': 0.25,
        'initial_center_range': {'a': [0.0, 3.75], 'b': [0.0, 3.75]},
        'target_shift': [0.5, 0.0],
        'cases': out,
        'reference_values': references,
        'note': ('Operator response to an ideal Gaussian half-pixel '
                 'displacement only; not evidence of real training benefit.'),
    }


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
    # Config isolation / known recipe.
    # ------------------------------------------------------------------ #
    cfg_d = load_cfg(EXP_CFG)
    cfg_h = load_cfg(H_CFG)
    diff = cfg_diff(cfg_h, cfg_d)
    allowed = {'EXP_NAME', 'MODEL.HEAD.DETAIL_ENABLE'}
    checker.check(
        '00a config diff vs H only EXP_NAME and DETAIL_ENABLE',
        set(diff) == allowed
        and diff['EXP_NAME']['new']
        == 'zznet-S_baseline_v2_midgeom_detail_261226_seed2025'
        and bool(diff['MODEL.HEAD.DETAIL_ENABLE']['new']) is True
        and not bool(cfg_h.MODEL.HEAD.DETAIL_ENABLE),
        str(diff))

    illegal = [
        ('MODE baseline', ['MODE', 'baseline']),
        ('DETAIL on baseline', None),
        ('HEATMAP_FUSE msfuse2', ['MODEL.HEAD.HEATMAP_FUSE', 'msfuse2']),
        ('HEATMAP_LOSS mse_joint_q', ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q']),
        ('R_ENABLE True', ['MODEL.HEAD.R_ENABLE', 'True']),
        ('PAIR_RESIDUAL True', ['MODEL.HEAD.PAIR_RESIDUAL', 'True']),
        ('PAIR_VARIANT affine', ['MODEL.HEAD.PAIR_VARIANT', 'affine']),
        ('GRAD_PROJECTION True', ['MIDDLE_SUPERVISION.GRAD_PROJECTION', 'True']),
        ('STRUCTURAL_DIRECTION True',
         ['MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION', 'True']),
        ('CONSISTENCY True', ['CONSISTENCY.ENABLE', 'True']),
        ('DISTILL True', ['DISTILL.ENABLE', 'True']),
        ('PRETRAIN_FILE set', ['MODEL.PRETRAIN_FILE', '/tmp/x.pth']),
        ('FREEZE_BACKBONE True', ['TRAIN.FREEZE_BACKBONE', 'True']),
        ('spnv2 protocol', ['TEST.POSE_PROTOCOL', 'spnv2']),
        ('probe enabled', ['TEST.PROBE_ENABLE', 'True']),
        ('ensemble enabled', ['TEST.ENSEMBLE_MODELS', "['x']"]),
    ]
    bad = {}
    for label, opts in illegal:
        if opts is None:
            bad[label] = _raises(lambda: load_cfg(
                BASE_CFG, ['MODEL.HEAD.DETAIL_ENABLE', 'True']))
        else:
            bad[label] = _raises(lambda o=opts: load_cfg(EXP_CFG, o))
    checker.check(
        '00b illegal detail combinations rejected',
        all(bad.values()),
        'accepted: ' + str([k for k, v in bad.items() if not v])
        if not all(bad.values()) else f'{len(bad)}/{len(bad)} rejected')

    # ------------------------------------------------------------------ #
    # Build H and Detail models from the same seed.
    # ------------------------------------------------------------------ #
    model_h, cfg_built_h, rng_h, np_h = build_model(H_CFG, seed=2025)
    model_d, cfg_built_d, rng_d, np_d = build_model(EXP_CFG, seed=2025)
    model_h.to(device)
    model_d.to(device)
    head_d = model_d.heads[0]
    head_h = model_h.heads[0]
    ck_keys = set(model_d.state_dict())
    extra_keys = ck_keys - set(model_h.state_dict())

    # 1. Detail Encoder shape and structure.
    enc = head_d.detail_encoder
    img = torch.randn(2, 3, 448, 448, device=device)
    with torch.no_grad():
        detail = enc(img)
    enc_ok = (
        isinstance(head_d, ViTPoseDetailHead)
        and isinstance(enc, DetailEncoder)
        and isinstance(enc.stem, nn.Conv2d)
        and enc.stem.in_channels == 3 and enc.stem.out_channels == 32
        and enc.stem.kernel_size == (4, 4) and enc.stem.stride == (4, 4)
        and enc.stem.padding == (0, 0) and enc.stem.bias is None
        and isinstance(enc.depthwise, nn.Conv2d)
        and enc.depthwise.kernel_size == (3, 3)
        and enc.depthwise.stride == (1, 1)
        and enc.depthwise.padding == (1, 1)
        and enc.depthwise.groups == 32 and enc.depthwise.bias is None
        and isinstance(enc.pointwise, nn.Conv2d)
        and enc.pointwise.kernel_size == (1, 1)
        and enc.pointwise.bias is None
        and tuple(detail.shape) == (2, 32, 112, 112)
        and torch.isfinite(detail).all().item()
        and torch.ones_like(enc.norm.norm.weight).eq(
            enc.norm.norm.weight).all().item()
        and torch.zeros_like(enc.norm.norm.bias).eq(
            enc.norm.norm.bias).all().item()
    )
    checker.check(
        '01 DetailEncoder shape and structure',
        enc_ok,
        f'in={tuple(img.shape)} out={tuple(detail.shape)} '
        f'LN_affine_w1_b0={enc.norm.norm.weight.numel()}')

    # 2. Fixed 1D/2D kernel sums and buffers.
    hp = head_d.highpass
    h1 = hp.kernel_1d.detach().cpu().float()
    k2 = hp.kernel_2d.detach().cpu().float()
    expected_h = torch.tensor([1., 2., 3., 4., 3., 2., 1.]) / 16.0
    buffer_names = dict(hp.named_buffers())
    param_names = dict(hp.named_parameters())
    checker.check(
        '02 fixed kernel sums and non-trainable buffers',
        abs(float(h1.sum()) - 1.0) < 1e-7
        and abs(float(k2.sum()) - 1.0) < 1e-7
        and tuple(h1.shape) == (7,) and tuple(k2.shape) == (7, 7)
        and float((h1 - expected_h).abs().max()) < 1e-7
        and float((k2 - torch.outer(expected_h, expected_h)).abs().max()) < 1e-7
        and 'kernel_1d' in buffer_names and 'kernel_2d' in buffer_names
        and not param_names,
        f'sum1d={float(h1.sum()):.8f} sum2d={float(k2.sum()):.8f}')

    # 3. Constant input -> zero high-pass response.
    const = torch.full((2, 32, 112, 112), 3.7, device=device)
    res_const = hp(const)
    checker.check(
        '03 constant input high-pass response near zero',
        float(res_const.detach().abs().max()) < 1e-5,
        f'max_abs={float(res_const.detach().abs().max()):.3e}')

    # 4. Interior linear ramp -> zero high-pass response.
    ys = torch.arange(112, device=device, dtype=torch.float32).view(1, 1, 112, 1)
    xs = torch.arange(112, device=device, dtype=torch.float32).view(1, 1, 1, 112)
    slopes_y = torch.linspace(-0.8, 0.9, 32, device=device).view(1, 32, 1, 1)
    slopes_x = torch.linspace(0.3, 1.1, 32, device=device).view(1, 32, 1, 1)
    ramp = 1.3 + slopes_y * ys + slopes_x * xs
    res_ramp = hp(ramp)
    interior_ramp = res_ramp[..., 3:-3, 3:-3]
    checker.check(
        '04 interior linear ramp high-pass response near zero',
        float(interior_ramp.detach().abs().max()) < 1e-4,
        f'interior_max_abs={float(interior_ramp.detach().abs().max()):.3e}')

    # 5. Separable implementation equals direct 7x7 depthwise convolution.
    torch.manual_seed(123)
    x_sep = torch.randn(1, 32, 112, 112, device=device)
    low_sep = hp.lowpass(x_sep)
    low_direct = _direct_7x7_lowpass(x_sep, k2)
    sep_err_low = float((low_sep.float() - low_direct.float()).abs().max())
    res_sep = x_sep - low_sep.float()
    res_direct = x_sep - low_direct.float()
    sep_err_res = float((res_sep - res_direct).abs().max())
    checker.check(
        '05 separable filter matches direct 7x7 convolution',
        sep_err_low < 1e-5 and sep_err_res < 1e-5
        and hp(x_sep).dtype == x_sep.dtype,
        f'lowpass_max_abs={sep_err_low:.3e} residual={sep_err_res:.3e}')

    # 6. Interior single-pixel translation equivariance.
    x_t = torch.randn(1, 16, 112, 112, device=device)
    hp16 = OverlappingDetailHighPass(channels=16).to(device)
    r_t = hp16(x_t)
    x_shift = torch.roll(x_t, shifts=1, dims=-1)
    r_shift = hp16(x_shift)
    eq_err_x = float(
        (r_shift[..., :, 4:-5] - torch.roll(r_t, shifts=1, dims=-1)[..., :, 4:-5])
        .abs().max())
    x_shift_y = torch.roll(x_t, shifts=1, dims=-2)
    r_shift_y = hp16(x_shift_y)
    eq_err_y = float(
        (r_shift_y[..., 4:-5, :] - torch.roll(r_t, shifts=1, dims=-2)[..., 4:-5, :])
        .abs().max())
    checker.check(
        '06 interior single-pixel translation equivariance',
        eq_err_x < 1e-5 and eq_err_y < 1e-5,
        f'err_x={eq_err_x:.3e} err_y={eq_err_y:.3e}')

    # 7. Artificial impulse response exact.
    imp = torch.zeros(1, 32, 112, 112, device=device)
    cy0 = cx0 = 56
    imp[0, 0, cy0, cx0] = 1.0
    r_imp = hp(imp)[0, 0].detach().float()
    expected_patch = -k2.to(device).clone()
    expected_patch[3, 3] += 1.0
    got_patch = r_imp[cy0 - 3:cy0 + 4, cx0 - 3:cx0 + 4]
    imp_err = float((got_patch - expected_patch).abs().max())
    other_zero = float(r_imp.sum())  # whole impulse residual sums to zero
    checker.check(
        '07 artificial impulse high-pass response correct',
        imp_err < 1e-6 and abs(other_zero) < 1e-5,
        f'patch_max_abs={imp_err:.3e} sum={other_zero:.3e}')

    # 8. No fixed 4x4 block periodic boundaries.
    # An impulse moved through four consecutive x positions has the same local
    # response after centering, and a ramp has zero interior response at every
    # block phase (a fixed block-mean operator would not).
    hp1 = OverlappingDetailHighPass(channels=1).to(device)
    patches = []
    for p in range(4):
        imp_p = torch.zeros(1, 1, 112, 112, device=device)
        imp_p[0, 0, 56, 56 + p] = 1.0
        rp = hp1(imp_p)[0, 0]
        patches.append(rp[56 - 3:56 + 4, 56 + p - 3:56 + p + 4])
    patch_phase_gap = float(
        torch.stack([(p - patches[0]).abs().max() for p in patches[1:]]).max())
    ramp_phase_max = 0.0
    for p in range(4):
        shifted_ramp = 0.7 + 0.5 * ys + 0.4 * xs + 0.03 * p
        rr = hp1(shifted_ramp.to(device))[..., 3:-3, 3:-3]
        ramp_phase_max = max(ramp_phase_max,
                             float(rr.detach().abs().max()))
    checker.check(
        '08 no fixed 4x4 block periodic boundary',
        patch_phase_gap < 1e-6 and ramp_phase_max < 1e-4,
        f'impulse_phase_gap={patch_phase_gap:.3e} '
        f'ramp_phase_max={ramp_phase_max:.3e}')

    # 9. Semantic gate range and gradient.
    torch.manual_seed(321)
    f_test = torch.randn(2, 128, 112, 112, device=device, requires_grad=True)
    d_test = torch.randn(2, 32, 112, 112, device=device, requires_grad=True)
    head_d.zero_grad(set_to_none=True)
    gate = torch.sigmoid(head_d.gate_conv(f_test))
    gated = gate * d_test
    gated.sum().backward()
    gate_ok = (
        tuple(gate.shape) == (2, 32, 112, 112)
        and float(gate.detach().min()) >= 0.0
        and float(gate.detach().max()) <= 1.0
        and f_test.grad is not None and torch.isfinite(f_test.grad).all().item()
        and float(f_test.grad.abs().sum()) > 0.0
        and d_test.grad is not None and torch.isfinite(d_test.grad).all().item()
        and head_d.gate_conv.weight.grad is not None
        and torch.isfinite(head_d.gate_conv.weight.grad).all().item()
        and float(head_d.gate_conv.weight.grad.abs().sum()) > 0.0
    )
    checker.check(
        '09 gate output range and complete gradient',
        gate_ok,
        f'min={float(gate.detach().min()):.4f} '
        f'max={float(gate.detach().max()):.4f} '
        f'gate_grad_norm={float(head_d.gate_conv.weight.grad.norm()):.3e}')
    head_d.zero_grad(set_to_none=True)

    # 10. Zero initialization -> exact same main heatmap as H.
    model_h.eval()
    model_d.eval()
    torch.manual_seed(77)
    x_eval = torch.randn(1, 3, 448, 448, device=device)
    with torch.no_grad():
        out_h = model_h(x_eval, is_train=False, gpu=device)[0]
        out_d = model_d(x_eval, is_train=False, gpu=device)[0]
    zero_err = float((out_h - out_d).abs().max())
    zero_pj = bool((head_d.detail_proj.weight == 0).all().item())
    checker.check(
        '10 zero-init detail matches original H main heatmap',
        zero_err == 0.0 and zero_pj and out_d.shape == out_h.shape,
        f'max_abs={zero_err:.3e} detail_proj_zero={zero_pj} '
        f'shape={tuple(out_d.shape)}')

    # 11. Shared H modules and auxiliary feature initialization identical.
    sd_h = model_h.state_dict()
    sd_d = model_d.state_dict()
    shared_keys = list(sd_h.keys())
    shared_missing = [k for k in shared_keys if k not in sd_d]
    shared_diff = [k for k in shared_keys
                   if k in sd_d and sd_h[k].shape == sd_d[k].shape
                   and not torch.equal(sd_h[k], sd_d[k])]
    weight_diff = [k for k in shared_keys
                   if k in sd_d and sd_h[k].shape != sd_d[k].shape]
    rng_eq = bool(torch.equal(rng_h, rng_d))
    np_eq = (np_h[0] == np_d[0]
             and np.array_equal(np_h[1], np_d[1])
             and np_h[2:] == np_d[2:])
    geom_keys = [k for k in shared_keys if k.startswith('heads.1.')]
    detail_prefixes = (
        'heads.0.detail_encoder.', 'heads.0.gate_conv.',
        'heads.0.highpass.', 'heads.0.detail_proj.')
    extra_bad = [k for k in extra_keys
                 if not k.startswith(detail_prefixes)]
    checker.check(
        '11 H shared modules / auxiliary init / RNG identical',
        not shared_missing and not shared_diff and not weight_diff
        and rng_eq and np_eq and not extra_bad
        and isinstance(model_d.heads[1], type(model_h.heads[1]))
        and len(geom_keys) > 0,
        f'shared={len(shared_keys)} geom_keys={len(geom_keys)} '
        f'rng_equal={rng_eq} np_equal={np_eq} '
        f'extra_bad={len(extra_bad)}')

    # 12/13. First-step gradients at zero-init detail_proj.
    model_d.train()
    torch.manual_seed(501)
    images = torch.randn(2, 3, 448, 448, device=device)
    hm_target = torch.rand(2, 11, 112, 112, device=device)
    direction = torch.randn(2, 11, 3, device=device)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    model_d.zero_grad(set_to_none=True)
    loss, items = model_d(images, is_train=True, gpu=device,
                          heatmap=hm_target, direction=direction)
    stats_ok = all(k in items for k in DETAIL_STAT_KEYS)
    stats_detached = stats_ok and all(
        torch.is_tensor(items[k]) and not items[k].requires_grad
        and torch.isfinite(items[k]).item() for k in DETAIL_STAT_KEYS)
    loss.backward()
    pj_grad = head_d.detail_proj.weight.grad
    pj_ok = (pj_grad is not None and torch.isfinite(pj_grad).all().item()
             and float(pj_grad.abs().sum()) > 0.0)
    enc_gate_params = list(head_d.detail_encoder.parameters()) \
        + list(head_d.gate_conv.parameters())
    enc_gate_zero = all(
        p.grad is None or (torch.isfinite(p.grad).all().item()
                           and float(p.grad.abs().sum()) == 0.0)
        for p in enc_gate_params)
    checker.check(
        '12 first-step detail_proj gradient nonzero + stats logged',
        pj_ok and stats_detached
        and torch.isfinite(loss).item() and torch.isfinite(
            pj_grad).all().item(),
        f'loss={float(loss.item()):.4f} '
        f'pj_grad_sum={float(pj_grad.abs().sum()):.3e} '
        f'stats={sorted(k for k in items if k.startswith("detail_"))}')
    checker.check(
        '13 zero-init first step encoder/gate gradients zero',
        enc_gate_zero,
        f'params_checked={len(enc_gate_params)}')

    # 14. Artificial nonzero detail_proj -> encoder, gate, backbone gradients.
    torch.manual_seed(502)
    with torch.no_grad():
        head_d.detail_proj.weight.copy_(
            torch.randn_like(head_d.detail_proj.weight) * 0.05)
    images2 = torch.randn(2, 3, 448, 448, device=device)
    hm2 = torch.rand(2, 11, 112, 112, device=device)
    dir2 = torch.randn(2, 11, 3, device=device)
    dir2 = dir2 / dir2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    model_d.zero_grad(set_to_none=True)
    loss2, _ = model_d(images2, is_train=True, gpu=device,
                       heatmap=hm2, direction=dir2)
    loss2.backward()
    enc_grads = [p.grad for p in head_d.detail_encoder.parameters()]
    gate_grad = head_d.gate_conv.weight.grad
    backbone_grad = next(model_d.backbone.parameters()).grad
    nz = lambda g: (g is not None and torch.isfinite(g).all().item()
                    and float(g.abs().sum()) > 0.0)
    checker.check(
        '14 nonzero detail_proj gives encoder/gate/backbone gradients',
        all(nz(g) for g in enc_grads) and nz(gate_grad) and nz(backbone_grad),
        f'encoder_all={sum(nz(g) for g in enc_grads)}/'
        f'{len(enc_grads)} gate={nz(gate_grad)} '
        f'backbone={nz(backbone_grad)} pj_grad={nz(head_d.detail_proj.weight.grad)}')

    # 15. B=1/B=2, FP32 and BF16 forward/backward stable.
    b_ok = True
    b_detail = []
    for bsz in (1, 2):
        torch.manual_seed(600 + bsz)
        im_b = torch.randn(bsz, 3, 448, 448, device=device)
        hm_b = torch.rand(bsz, 11, 112, 112, device=device)
        dir_b = torch.randn(bsz, 11, 3, device=device)
        dir_b = dir_b / dir_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        model_d.train()
        model_d.zero_grad(set_to_none=True)
        loss_fp, items_fp = model_d(im_b, is_train=True, gpu=device,
                                    heatmap=hm_b, direction=dir_b)
        loss_fp.backward()
        fp_finite = torch.isfinite(loss_fp).item() and all(
            p.grad is None or torch.isfinite(p.grad).all().item()
            for p in model_d.parameters())
        fp_stats = all(
            k in items_fp and torch.isfinite(items_fp[k]).item()
            for k in DETAIL_STAT_KEYS)
        bf_finite = True
        bf_stats = True
        if device.type == 'cuda':
            model_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                loss_bf, items_bf = model_d(
                    im_b, is_train=True, gpu=device,
                    heatmap=hm_b, direction=dir_b)
            loss_bf.backward()
            bf_finite = torch.isfinite(loss_bf).item() and all(
                p.grad is None or torch.isfinite(p.grad).all().item()
                for p in model_d.parameters())
            bf_stats = all(
                k in items_bf and torch.isfinite(items_bf[k]).item()
                for k in DETAIL_STAT_KEYS)
        else:
            # CPU fallback: bfloat16 autocast on CPU as well.
            model_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type='cpu', dtype=torch.bfloat16):
                loss_bf, items_bf = model_d(
                    im_b, is_train=True, gpu=device,
                    heatmap=hm_b, direction=dir_b)
            loss_bf.backward()
            bf_finite = torch.isfinite(loss_bf).item() and all(
                p.grad is None or torch.isfinite(p.grad).all().item()
                for p in model_d.parameters())
            bf_stats = all(
                k in items_bf and torch.isfinite(items_bf[k]).item()
                for k in DETAIL_STAT_KEYS)
        b_ok = b_ok and fp_finite and fp_stats and bf_finite and bf_stats
        b_detail.append(
            f'B={bsz}: fp32={fp_finite and fp_stats} '
            f'bf16={bf_finite and bf_stats}')
    checker.check(
        '15 B=1/B=2 FP32 and BF16 forward/backward finite',
        b_ok, '; '.join(b_detail))

    # 16. Strict checkpoint save/reload.
    model_d.eval()
    torch.manual_seed(701)
    ck_x = torch.randn(1, 3, 448, 448, device=device)
    with torch.no_grad():
        before_ck = model_d(ck_x, is_train=False, gpu=device)[0].detach().clone()
    with tempfile.TemporaryDirectory() as tmpdir:
        ck_path = os.path.join(tmpdir, 'detail_state.pth')
        torch.save(model_d.state_dict(), ck_path)
        reload_model, _, _, _ = build_model(EXP_CFG, seed=999)
        state = torch.load(ck_path, map_location='cpu', weights_only=True)
        reload_model.load_state_dict(state, strict=True)
        reload_model.to(device).eval()
        has_detail_buffers = ('heads.0.highpass.kernel_1d' in state
                              and 'heads.0.highpass.kernel_2d' in state)
        with torch.no_grad():
            after_ck = reload_model(
                ck_x, is_train=False, gpu=device)[0]
        reload_err = float((before_ck - after_ck).abs().max())
    checker.check(
        '16 checkpoint strict save/reload preserves Detail',
        reload_err <= 1e-7 and has_detail_buffers and
        isinstance(reload_model.heads[0], ViTPoseDetailHead),
        f'max_abs={reload_err:.3e} buffers={has_detail_buffers}')

    # 17. Eval mode needs no GT targets and keeps the Detail branch active.
    counts = {'encoder': 0, 'gate': 0, 'highpass': 0, 'proj': 0}
    handles = [
        head_d.detail_encoder.register_forward_hook(
            lambda m, i, o: counts.__setitem__('encoder', counts['encoder'] + 1)),
        head_d.gate_conv.register_forward_hook(
            lambda m, i, o: counts.__setitem__('gate', counts['gate'] + 1)),
        head_d.highpass.register_forward_hook(
            lambda m, i, o: counts.__setitem__('highpass', counts['highpass'] + 1)),
        head_d.detail_proj.register_forward_hook(
            lambda m, i, o: counts.__setitem__('proj', counts['proj'] + 1)),
    ]
    try:
        model_d.eval()
        with torch.no_grad():
            eval_out = model_d(ck_x, is_train=False, gpu=device)[0]
    finally:
        for handle in handles:
            handle.remove()
    # Nonzero detail output vs zero detail_proj output vs H.
    with torch.no_grad():
        saved_pj = head_d.detail_proj.weight.detach().clone()
        out_nonzero = model_d(ck_x, is_train=False, gpu=device)[0].detach().clone()
        head_d.detail_proj.weight.zero_()
        out_zero = model_d(ck_x, is_train=False, gpu=device)[0].detach().clone()
        head_d.detail_proj.weight.copy_(saved_pj)
    with torch.no_grad():
        out_h_eval = model_h(ck_x, is_train=False, gpu=device)[0]
    eval_ok = (
        eval_out.shape == (1, 11, 112, 112)
        and torch.isfinite(eval_out).all().item()
        and all(v == 1 for v in counts.values())
        and float((out_zero - out_h_eval).abs().max()) <= 1e-7
        and float((out_nonzero - out_zero).abs().max()) > 0.0
    )
    checker.check(
        '17 eval no GT input and Detail branch preserved',
        eval_ok,
        f'calls={counts} zero_vs_H='
        f'{float((out_zero - out_h_eval).abs().max()):.3e} '
        f'nonzero_delta={float((out_nonzero - out_zero).abs().max()):.3e}')

    # 20. Params and FLOPs (measured before stripping).
    counts_d = parameter_counts(model_d)
    counts_h = parameter_counts(model_h)
    flops_d = count_flops(model_d, cfg_built_d, device)
    flops_h = count_flops(model_h, cfg_built_h, device)
    detail_added = counts_d['params_inference_total'] - counts_h['params_inference_total']
    checker.check(
        '20 Params and FLOPs accounting correct',
        counts_d['params_training_total'] == DETAIL_TRAIN
        and counts_d['params_inference_total'] == DETAIL_INFER
        and counts_d['params_training_only'] == H_TRAIN_ONLY
        and counts_h['params_training_total'] == H_TRAIN
        and counts_h['params_inference_total'] == H_INFER
        and counts_h['params_training_only'] == H_TRAIN_ONLY
        and detail_added == NEW_PARAMS
        and flops_h == H_FLOPS and flops_d == DETAIL_FLOPS
        and (flops_d - flops_h) == DETAIL_FLOPS_DELTA,
        f"detail train={counts_d['params_training_total']} "
        f"infer={counts_d['params_inference_total']} "
        f"train_only={counts_d['params_training_only']} "
        f"added={detail_added} flops={flops_d} "
        f"delta_flops={flops_d - flops_h}")

    # 18. strip_training_only_heads keeps Detail and inference output.
    model_d.eval()
    with torch.no_grad():
        before_strip = model_d(ck_x, is_train=False, gpu=device)[0].detach().clone()
    stripped = model_d.strip_training_only_heads()
    with torch.no_grad():
        after_strip = stripped(ck_x, is_train=False, gpu=device)[0]
    strip_err = float((before_strip - after_strip).abs().max())
    stripped_keys = set(stripped.state_dict())
    strip_ok = (
        strip_err == 0.0
        and len(stripped.heads) == 1
        and isinstance(stripped.heads[0], ViTPoseDetailHead)
        and hasattr(stripped.heads[0], 'detail_encoder')
        and hasattr(stripped.heads[0], 'gate_conv')
        and hasattr(stripped.heads[0], 'detail_proj')
        and all('heads.1.' not in k for k in stripped_keys)
        and any(k.startswith('heads.0.detail_encoder.')
                for k in stripped_keys)
    )
    checker.check(
        '18 strip_training_only_heads keeps Detail module',
        strip_ok,
        f'strip_err={strip_err:.3e} heads={len(stripped.heads)} '
        f'detail_keys={sum(k.startswith("heads.0.detail_") for k in stripped_keys)}')

    # 19. Historical config compatibility.
    historical = [
        ('H', H_CFG, None),
        ('B', B_CFG, None),
        ('baseline', BASE_CFG, None),
        ('Pair-R', PAIR_R_CFG, None),
        ('N2', N2_CFG, None),
        ('N3', N3_CFG, None),
    ]
    hist_detail = []
    hist_ok = True
    del model_h, model_d, reload_model, stripped
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    for name, path, expected_cls in historical:
        try:
            m_hist, c_hist, _, _ = build_model(path, seed=2025)
            m_hist.to(device).eval()
            x_hist = torch.randn(1, 3, 448, 448, device=device)
            with torch.no_grad():
                outs = m_hist(x_hist, is_train=False, gpu=device)
            shape_ok = (len(outs) == 1
                        and tuple(outs[0].shape) == (1, 11, 112, 112)
                        and torch.isfinite(outs[0]).all().item())
            cls_ok = (not isinstance(m_hist.heads[0], ViTPoseDetailHead))
            hist_ok = hist_ok and shape_ok and cls_ok
            hist_detail.append(
                f'{name}:{type(m_hist.heads[0]).__name__}:{"ok" if shape_ok else "bad"}')
            del m_hist, outs
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            hist_ok = False
            hist_detail.append(f'{name}:ERR:{exc}')
    checker.check(
        '19 historical H/B/baseline/Pair-R/N2/N3 configs compatible',
        hist_ok and bool(cfg_h.MODEL.HEAD.DETAIL_ENABLE) is False
        and bool(load_cfg(BASE_CFG).MODEL.HEAD.DETAIL_ENABLE) is False,
        '; '.join(hist_detail))

    # 21. DARK mathematical sanity check (ideal Gaussian half-pixel shift).
    dark = dark_math_check()
    cases = dark['cases']
    full = cases['full_residual']
    fixed = cases['fixed_4x4_block_mean']
    overlap = cases['overlapping_highpass']
    dark_ok = (
        abs(full['horizontal_displacement_mean'] - 0.5000) < 0.01
        and full['horizontal_displacement_std'] < 0.002
        and abs(fixed['horizontal_displacement_mean'] - 0.2152) < 0.005
        and abs(fixed['horizontal_displacement_std'] - 0.07304) < 0.005
        and abs(overlap['horizontal_displacement_mean'] - 0.2154) < 0.005
        and abs(overlap['horizontal_displacement_std'] - 0.00157) < 0.003
        and overlap['horizontal_displacement_std'] < fixed['horizontal_displacement_std']
    )
    checker.check(
        '21 DARK mathematical check reproduces reference responses',
        dark_ok,
        f"full={full['horizontal_displacement_mean']:.5f}"
        f"±{full['horizontal_displacement_std']:.5f} "
        f"fixed={fixed['horizontal_displacement_mean']:.5f}"
        f"±{fixed['horizontal_displacement_std']:.5f} "
        f"overlap={overlap['horizontal_displacement_mean']:.5f}"
        f"±{overlap['horizontal_displacement_std']:.5f}")

    checker.results.sort(key=lambda r: r['name'])
    summary = {
        'passed': sum(1 for r in checker.results if r['pass']),
        'total': len(checker.results),
        'device': str(device),
        'params': {
            'hfrozen_inference': H_INFER,
            'hfrozen_training': H_TRAIN,
            'hfrozen_training_only': H_TRAIN_ONLY,
            'detail_inference': counts_d['params_inference_total'],
            'detail_training': counts_d['params_training_total'],
            'detail_training_only': counts_d['params_training_only'],
            'detail_new_params': detail_added,
        },
        'flops': {
            'h': flops_h,
            'detail': flops_d,
            'delta': flops_d - flops_h,
            'note': 'FlopCounterMode counts convolution/addmm/SDPA only; '
                    'LayerNorm2d, GELU, sigmoid, elementwise mul/add and '
                    'reflect padding are not counted.',
        },
        'dark_math_check': dark,
        'results': checker.results,
    }
    print(f"{summary['passed']}/{summary['total']} passed")
    out = args.json or os.path.join(
        ROOT, 'results/diagnostics/midgeom_detail_verify/summary.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(summary, handle, indent=2)
    if summary['passed'] != summary['total']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
