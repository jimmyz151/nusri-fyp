"""No-training verification for MiDGeom-ZeroMoment.

Uses only generated tensors, repository configs and model construction without
pretrained weights. Never reads /opt/data/private/SPEED+ images, masks, styles
or labels, and never starts training, subset evaluation, real-data probes or
official tests.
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
import yaml

import _init_paths
from config import cfg, update_config
from dataset.transforms import randconv
from dataset.transforms.randconv import apply_rc_mix_batch
from nets import build_spnv2
from utils.style_pipeline import StyleBeforeAugment

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

CFG = 'configs/active/zznet-S-midgeom-zero-moment.yaml'
PARENT_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
RC25_CFG = 'configs/active/zznet-S-midgeom-randconv25.yaml'
RC75_CFG = 'configs/active/zznet-S-midgeom-randconv75.yaml'
EXP_NAME = 'zznet-S_baseline_v2_midgeom_zero_moment_261229_seed2025'
K_CHOICES = (1, 3, 5, 7)
MOMENT_ATOL = 2e-6
MOMENT_RTOL = 2e-6
PLANE_ATOL = 2e-4
PLANE_RTOL = 2e-5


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


def _raises(fn, exc=(ValueError, AssertionError, TypeError)):
    try:
        fn()
    except exc:
        return True
    return False


def _original_plan(seed, prob, choices=K_CHOICES):
    """Independent copy of the pre-change per-image sampling logic."""
    rng = np.random.RandomState(int(seed) % (2 ** 31))
    if float(rng.rand()) >= float(prob):
        return False, None, None, None
    k = int(rng.choice(tuple(int(v) for v in choices)))
    std = 1.0 / math.sqrt(3.0 * k * k)
    weight_np = rng.normal(0.0, std, size=(3, 3, k, k)).astype(np.float32)
    alpha = float(rng.uniform(0.0, 1.0))
    return True, k, weight_np, alpha


def _original_apply(images, seeds, prob, choices=K_CHOICES):
    """Independent pre-change RC_mix implementation."""
    out = images.clone()
    with torch.no_grad():
        for index, seed in enumerate(seeds):
            active, k, weight_np, alpha = _original_plan(seed, prob, choices)
            if not active:
                continue
            weight = torch.from_numpy(weight_np).to(
                device=images.device, dtype=images.dtype)
            filtered = F.conv2d(out[index:index + 1], weight, padding=k // 2)
            out[index:index + 1] = (
                alpha * filtered + (1.0 - alpha) * out[index:index + 1])
    return out


def _projection_reference(weight_np, k):
    """Independent per-[out,in] float64 reference for the projection."""
    if k <= 1:
        return np.ascontiguousarray(weight_np, dtype=np.float32).copy()
    out = np.empty(weight_np.shape, dtype=np.float32)
    y, x = np.mgrid[:k, :k] - k // 2
    for o in range(weight_np.shape[0]):
        for i in range(weight_np.shape[1]):
            a = weight_np[o, i].astype(np.float64)
            mu = a.sum() / (k * k)
            z = a - mu
            v = (z
                 - x * float((z * x).sum() / (x * x).sum())
                 - y * float((z * y).sum() / (y * y).sum()))
            nz = math.sqrt(float((z * z).sum()))
            nv = math.sqrt(float((v * v).sum()))
            if nv <= 1e-12 * nz:
                b = ((x == 0) & (y == 0)).astype(np.float64) - 1.0 / (k * k)
                v = b
                nv = math.sqrt(float((v * v).sum()))
            out[o, i] = np.asarray(mu + v * (nz / nv), dtype=np.float32)
    return out


def _discover_seeds():
    found = {}
    for prob, keys in ((0.0, ('inactive',)),
                       (0.5, ('inactive', 1, 3, 5, 7)),
                       (1.0, (1, 3, 5, 7))):
        limits = 1 if prob == 0.0 else 20000
        got = {}
        for seed in range(limits):
            active, k, _, _ = _original_plan(seed, prob, K_CHOICES)
            key = k if active else 'inactive'
            if key in keys and key not in got:
                got[key] = seed
            if all(key in got for key in keys):
                break
        found[prob] = got
    return found


def _dummy_pipeline(device, zero_moment, seed=2025, prob=0.5,
                    zero_moment_attr=True):
    pipe = StyleBeforeAugment.__new__(StyleBeforeAugment)
    pipe.seed = int(seed)
    pipe.randconv_first = True
    pipe.randconv_mix = True
    pipe.randconv_prob = float(prob)
    if zero_moment_attr:
        pipe.randconv_zero_moment = bool(zero_moment)
    pipe.device = torch.device(device)
    pipe.stream = (torch.cuda.Stream(device=pipe.device)
                   if pipe.device.type == 'cuda' else None)
    return pipe


def _expected_pipeline_u8(images, seeds, prob, zero_moment, device):
    x = images.to(device).float()
    out = x.clone()
    with torch.no_grad():
        for index, seed in enumerate(seeds):
            active, k, weight_np, alpha = _original_plan(seed, prob, K_CHOICES)
            if not active:
                continue
            if zero_moment and k > 1:
                weight_np = randconv._remove_first_moments(weight_np, k)
            weight = torch.from_numpy(weight_np).to(
                device=out.device, dtype=out.dtype)
            filtered = F.conv2d(out[index:index + 1], weight, padding=k // 2)
            out[index:index + 1] = (
                alpha * filtered + (1.0 - alpha) * out[index:index + 1])
    return out.clamp(0.0, 255.0).round().to(torch.uint8).cpu()


def _plane_expected(images, weight_np, alpha):
    """Interior output of a+b*x+c*y planes: sum_j S(w_oj) * plane_j, then blend."""
    x = images.detach().cpu().numpy().astype(np.float64)
    w = weight_np.astype(np.float64)
    sums = w.sum(axis=(-2, -1))  # [out, in]
    filtered = np.einsum('oi,bihw->bohw', sums, x)
    return alpha * filtered + (1.0 - alpha) * x


def _run_device_checks(device, seeds_by_prob):
    device = torch.device(device)
    dev_name = str(device)
    detail = {}
    out_checks = {}

    # --------------------------------------------------------------
    # Off switch: bit-exact match with independent original logic.
    # --------------------------------------------------------------
    off_ok = True
    off_detail = {}
    batches = {}
    for prob in (0.0, 0.5, 1.0):
        keys = list(seeds_by_prob[prob].keys())
        chosen = [seeds_by_prob[prob][k] for k in keys]
        if prob == 0.0:
            chosen = [0, 1, 7, 2025]
        elif prob == 0.5:
            chosen = chosen + [31, 4242, 9001]
        else:
            chosen = chosen + [17, 2026]
        gen = torch.Generator().manual_seed(700 + int(prob * 100))
        images = (torch.rand(len(chosen), 3, 17, 19, generator=gen,
                             dtype=torch.float32) * 255.0).to(device)
        batches[prob] = (images, chosen)
        ref = _original_apply(images, chosen, prob)
        got = apply_rc_mix_batch(images, chosen, prob=prob, zero_moment=False)
        legacy = apply_rc_mix_batch(images, chosen, prob=prob)
        exact = bool(torch.equal(got, ref) and torch.equal(legacy, ref))
        off_detail[f'p={prob}'] = {
            'n': len(chosen), 'exact_original': exact,
            'exact_legacy_call': bool(torch.equal(legacy, ref)),
        }
        off_ok = off_ok and exact
    detail['off_exact_vs_original'] = off_detail

    # --------------------------------------------------------------
    # On switch: gate, k, original weights, alpha, and RNG stream same;
    # untriggered / k=1 bit-identical; triggered k>1 output changed.
    # --------------------------------------------------------------
    on_ok = True
    on_detail = {}
    for prob in (0.5, 1.0):
        images, chosen = batches[prob]
        old = _original_apply(images, chosen, prob)
        new = apply_rc_mix_batch(images, chosen, prob=prob, zero_moment=True)
        items = []
        for index, seed in enumerate(chosen):
            active, k, weight_np, alpha = _original_plan(seed, prob)
            if (not active) or k == 1:
                same = bool(torch.equal(new[index], old[index]))
                items.append({'seed': seed, 'active': active, 'k': k,
                              'bit_identical': same})
                on_ok = on_ok and same
            else:
                diff = float((new[index] - old[index]).abs().max())
                proj = _projection_reference(weight_np, k)
                wt = torch.from_numpy(proj).to(
                    device=images.device, dtype=images.dtype)
                filtered = F.conv2d(images[index:index + 1], wt, padding=k // 2)
                expected = (alpha * filtered
                            + (1.0 - alpha) * images[index:index + 1])
                ref_err = float((new[index:index + 1] - expected).abs().max())
                changed = diff > 0.0
                close = ref_err <= 1e-5
                items.append({'seed': seed, 'active': active, 'k': k,
                              'max_abs_change': diff,
                              'ref_max_abs_err': ref_err,
                              'changed': changed, 'matches_projected_ref': close})
                on_ok = on_ok and changed and close
        on_detail[f'p={prob}'] = items
    detail['on_invariants'] = on_detail

    # Sampling calls and original weight capture on one triggered k=7 seed.
    seed7 = seeds_by_prob[1.0][7]
    gen = torch.Generator().manual_seed(4242)
    image7 = (torch.rand(1, 3, 13, 15, generator=gen, dtype=torch.float32)
              * 255.0).to(device)
    real_rs = np.random.RandomState
    calls = []
    instances = []

    class _TrackedRandomState(object):
        def __init__(self, seed):
            self._rng = real_rs(int(seed))
            instances.append(self)

        def rand(self, *a, **kw):
            calls.append('rand')
            return self._rng.rand(*a, **kw)

        def choice(self, *a, **kw):
            calls.append('choice')
            return self._rng.choice(*a, **kw)

        def normal(self, *a, **kw):
            calls.append('normal')
            return self._rng.normal(*a, **kw)

        def uniform(self, *a, **kw):
            calls.append('uniform')
            return self._rng.uniform(*a, **kw)

    captured = []
    orig_remove = randconv._remove_first_moments

    def _capture_remove(weight_np, k):
        captured.append((weight_np.copy(), int(k)))
        return orig_remove(weight_np, k)

    randconv.np.random.RandomState = _TrackedRandomState
    randconv._remove_first_moments = _capture_remove
    try:
        out_proj = apply_rc_mix_batch(
            image7, [seed7], prob=1.0, zero_moment=True)
    finally:
        randconv.np.random.RandomState = real_rs
        randconv._remove_first_moments = orig_remove

    ref_rng = real_rs(int(seed7) % (2 ** 31))
    ref_rng.rand()
    ref_k = int(ref_rng.choice(K_CHOICES))
    std = 1.0 / math.sqrt(3.0 * ref_k * ref_k)
    ref_w = ref_rng.normal(0.0, std, size=(3, 3, ref_k, ref_k)).astype(np.float32)
    ref_alpha = float(ref_rng.uniform(0.0, 1.0))
    state_ok = bool(instances
                    and instances[0]._rng.get_state()[1].tolist()
                    == ref_rng.get_state()[1].tolist()
                    and instances[0]._rng.get_state()[2:] == ref_rng.get_state()[2:])
    calls_ok = calls == ['rand', 'choice', 'normal', 'uniform']
    weight_ok = bool(len(captured) == 1
                     and captured[0][1] == ref_k == 7
                     and np.array_equal(captured[0][0], ref_w))
    proj_expected = _projection_reference(ref_w, ref_k)
    wt = torch.from_numpy(proj_expected).to(device=device, dtype=image7.dtype)
    filt = F.conv2d(image7, wt, padding=ref_k // 2)
    expected7 = ref_alpha * filt + (1.0 - ref_alpha) * image7
    proj_err = float((out_proj - expected7).abs().max())

    # Identity projection must equal zero_moment=False exactly.
    randconv._remove_first_moments = lambda w, k: w
    try:
        out_identity = apply_rc_mix_batch(
            image7, [seed7], prob=1.0, zero_moment=True)
    finally:
        randconv._remove_first_moments = orig_remove
    out_off = apply_rc_mix_batch(image7, [seed7], prob=1.0, zero_moment=False)
    identity_ok = bool(torch.equal(out_identity, out_off))
    stream_ok = (state_ok and calls_ok and weight_ok
                 and identity_ok and proj_err <= 1e-5)
    on_ok = on_ok and stream_ok
    detail['rng_and_original_weight'] = {
        'seed': seed7, 'k': ref_k, 'sampling_calls': calls,
        'rng_state_after_alpha_equal': state_ok,
        'captured_weight_bit_equal': weight_ok,
        'identity_projection_exact': identity_ok,
        'projected_ref_max_abs_err': proj_err,
    }

    out_checks['off'] = {
        'pass': bool(off_ok), 'detail': off_detail,
    }
    out_checks['on'] = {
        'pass': bool(on_ok),
        'detail': {'by_prob': on_detail,
                   'rng_and_original_weight':
                       detail['rng_and_original_weight']},
    }

    # --------------------------------------------------------------
    # Plane interior output and boundary sizes on this device.
    # --------------------------------------------------------------
    plane_ok = True
    plane_detail = {}
    height, width = 33, 37
    yy, xx = np.mgrid[:height, :width].astype(np.float64)
    plane_a = np.array([40.0, 80.0, 120.0], dtype=np.float64)
    plane_b = np.array([0.30, -0.20, 0.40], dtype=np.float64)
    plane_c = np.array([0.50, -0.40, 0.20], dtype=np.float64)
    planes = np.stack([
        plane_a[i] + plane_b[i] * xx + plane_c[i] * yy
        for i in range(3)
    ], axis=0).astype(np.float32)
    plane_img = torch.from_numpy(planes).unsqueeze(0).to(device)
    for k in (3, 5, 7):
        seed = seeds_by_prob[1.0][k]
        active, got_k, w, alpha = _original_plan(seed, 1.0)
        assert active and got_k == k
        w_proj = randconv._remove_first_moments(w, k)
        out = apply_rc_mix_batch(
            plane_img, [seed], prob=1.0, zero_moment=True)
        expected = _plane_expected(plane_img, w_proj, alpha)
        actual = out.detach().cpu().numpy().astype(np.float64)
        pad = k // 2
        interior_actual = actual[:, :, pad:height - pad, pad:width - pad]
        interior_expected = expected[:, :, pad:height - pad, pad:width - pad]
        diff_abs = np.abs(interior_actual - interior_expected)
        max_abs = float(diff_abs.max())
        max_rel = float((diff_abs / np.maximum(
            np.abs(interior_expected), 1e-12)).max())
        close = bool(np.allclose(interior_actual, interior_expected,
                                 atol=PLANE_ATOL, rtol=PLANE_RTOL))
        # Also check kernel-sum weighting is what removed the intercept term.
        sums = w_proj.astype(np.float64).sum(axis=(-2, -1))
        plane_detail[f'k={k}'] = {
            'seed': seed, 'max_abs_err': max_abs, 'max_rel_err': max_rel,
            'allclose': close,
            'atol': PLANE_ATOL, 'rtol': PLANE_RTOL,
            'kernel_shape': list(w_proj.shape),
            'kernel_sum_finite': bool(np.isfinite(sums).all()),
        }
        plane_ok = plane_ok and close and bool(np.isfinite(actual).all())
    detail['plane_interior'] = plane_detail

    # Boundary sizes (including smaller than the kernel) still match both paths.
    boundary_ok = True
    boundary_detail = {}
    for size in ((1, 1), (2, 3), (4, 5), (8, 8)):
        gen = torch.Generator().manual_seed(900 + size[0] * 10 + size[1])
        imgs = (torch.rand(5, 3, size[0], size[1], generator=gen,
                           dtype=torch.float32) * 255.0).to(device)
        seeds = [seeds_by_prob[1.0][1], seeds_by_prob[1.0][3],
                 seeds_by_prob[1.0][5], seeds_by_prob[1.0][7], 123]
        off = apply_rc_mix_batch(imgs, seeds, prob=1.0, zero_moment=False)
        on = apply_rc_mix_batch(imgs, seeds, prob=1.0, zero_moment=True)
        ref = _original_apply(imgs, seeds, 1.0)
        finite = bool(torch.isfinite(off).all() and torch.isfinite(on).all())
        shape_ok = tuple(off.shape) == tuple(imgs.shape) == tuple(on.shape)
        ok = (finite and shape_ok and torch.equal(off, ref)
              and float((on - off).abs().max()) > 0.0)
        boundary_detail[f'{size[0]}x{size[1]}'] = {
            'off_exact_original': bool(torch.equal(off, ref)),
            'on_changed_max_abs': float((on - off).abs().max()),
            'finite': finite, 'shape_ok': shape_ok,
        }
        boundary_ok = boundary_ok and ok
    detail['boundary_sizes'] = boundary_detail
    out_checks['plane_boundary'] = {
        'pass': bool(plane_ok and boundary_ok),
        'detail': detail['plane_interior'] | detail['boundary_sizes'],
    }

    # --------------------------------------------------------------
    # Actual StyleBeforeAugment._apply_randconv pass-through and quantization.
    # --------------------------------------------------------------
    batch_idx = 3
    gen = torch.Generator().manual_seed(131)
    batch_u8 = torch.randint(0, 256, (32, 3, 9, 11), generator=gen,
                             dtype=torch.uint8)
    pipe_true = _dummy_pipeline(device, True, seed=2025, prob=0.5)
    pipe_false = _dummy_pipeline(device, False, seed=2025, prob=0.5)
    pipe_missing = _dummy_pipeline(
        device, False, seed=2025, prob=0.5, zero_moment_attr=False)
    seeds = [pipe_true._image_seed(batch_idx, i) for i in range(32)]
    expected_off = _expected_pipeline_u8(
        batch_u8, seeds, 0.5, False, device)
    expected_on = _expected_pipeline_u8(
        batch_u8, seeds, 0.5, True, device)
    out_false = pipe_false._apply_randconv(batch_u8, batch_idx).cpu()
    out_missing = pipe_missing._apply_randconv(batch_u8, batch_idx).cpu()
    out_true = pipe_true._apply_randconv(batch_u8, batch_idx).cpu()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

    # Explicit pass-through capture from StyleBeforeAugment._rc_mix.
    seen = []
    orig_apply = randconv.apply_rc_mix_batch

    def _wrapped(images, seeds_in, prob=0.5, k_choices=K_CHOICES,
                 zero_moment=False):
        seen.append({'prob': float(prob), 'zero_moment': bool(zero_moment)})
        return orig_apply(images, seeds_in, prob=prob, k_choices=k_choices,
                          zero_moment=zero_moment)

    randconv.apply_rc_mix_batch = _wrapped
    try:
        _ = pipe_true._apply_randconv(batch_u8, batch_idx)
        _ = pipe_missing._apply_randconv(batch_u8, batch_idx)
    finally:
        randconv.apply_rc_mix_batch = orig_apply
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

    any_triggered_k_gt1 = any(
        _original_plan(s, 0.5)[0] and _original_plan(s, 0.5)[1] > 1
        for s in seeds)
    quant_ok = (
        out_true.dtype == torch.uint8
        and out_false.dtype == torch.uint8
        and tuple(out_true.shape) == tuple(batch_u8.shape)
        and torch.equal(out_false, expected_off)
        and torch.equal(out_missing, expected_off)
        and torch.equal(out_true, expected_on)
        and any_triggered_k_gt1
        and not torch.equal(out_true, out_false)
        and seen == [{'prob': 0.5, 'zero_moment': True},
                     {'prob': 0.5, 'zero_moment': False}]
    )
    out_checks['style_quant'] = {
        'pass': bool(quant_ok),
        'detail': {
            'batch_idx': batch_idx, 'n': 32,
            'triggered_k_gt1_present': any_triggered_k_gt1,
            'false_equals_expected_off': bool(torch.equal(out_false, expected_off)),
            'missing_attr_defaults_off': bool(torch.equal(out_missing, expected_off)),
            'true_equals_expected_on': bool(torch.equal(out_true, expected_on)),
            'true_differs_from_false': bool(not torch.equal(out_true, out_false)),
            'seen_passthrough': seen,
        },
    }
    return out_checks


def build_checks(device):
    results = {'checks': {}, 'tolerances': {}}
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)

    c = load_cfg(CFG)
    parent = load_cfg(PARENT_CFG)
    base = load_cfg(BASE_CFG)
    rc25 = load_cfg(RC25_CFG)
    rc75 = load_cfg(RC75_CFG)

    # ------------------------------------------------------------------
    # 1. Config isolation and fixed recipe.
    # ------------------------------------------------------------------
    diff = {}
    fp, fc = flatten_cfg(parent), flatten_cfg(c)
    for key in sorted(set(fp) | set(fc)):
        vp, vc = fp.get(key, '<missing>'), fc.get(key, '<missing>')
        if vp != vc:
            diff[key] = {'parent': vp, 'new': vc}
    expected_diff = {
        'EXP_NAME': {'parent': parent.EXP_NAME, 'new': EXP_NAME},
        'AUGMENT.RANDCONV_ZERO_MOMENT': {'parent': False, 'new': True},
    }
    with open(_abs(CFG)) as handle:
        raw_new = yaml.safe_load(handle)
    with open(_abs(PARENT_CFG)) as handle:
        raw_parent = yaml.safe_load(handle)
    aug_new = (raw_new or {}).get('AUGMENT') or {}
    aug_parent = (raw_parent or {}).get('AUGMENT') or {}
    recipe_ok = (
        c.EXP_NAME == EXP_NAME
        and c.SEED == 2025
        and c.AUTO_RESUME is False
        and c.MODE == 'research'
        and c.TRAIN.END_EPOCH == 30
        and c.TRAIN.IMAGES_PER_GPU == 32
        and list(c.DATASET.INPUT_SIZE) == [448, 448]
        and c.TRAIN.OPTIMIZER == 'AdamW'
        and c.TRAIN.LR == 1.0e-3
        and c.TRAIN.WD == 1.0e-4
        and c.TRAIN.ADAM_EPS == 1.0e-4
        and c.TRAIN.SCHEDULER == 'cosine'
        and c.TRAIN.WARMUP_EPOCHS == 1
        and c.TRAIN.CLIP_GRAD_NORM == 1.0
        and c.TRAIN.AMP_DTYPE == 'bf16'
        and c.TRAIN.VALID_FREQ == 5
        and c.TRAIN.VALID_FRACTION == 0.1
        and c.MODEL.BACKBONE.NAME == 'vitpose_vits16'
        and c.MODEL.BACKBONE.PRETRAINED.endswith(
            'deit3_small_patch16_224_in22k_ft_in1k.pth')
        and c.MODEL.HEAD.NAMES == ['heatmap', 'geom_dir']
        and c.MODEL.HEAD.LOSS_HEADS == ['heatmap', 'geom_dir']
        and list(c.MODEL.HEAD.LOSS_FACTORS) == [1.0, 0.1]
        and c.AUGMENT.APPLY_RANDOM_CONV is True
        and float(c.AUGMENT.RANDOM_CONV_PROB) == 0.5
        and c.AUGMENT.RANDCONV_FIRST is True
        and c.AUGMENT.RANDCONV_MIX is True
        and c.AUGMENT.RANDCONV_ZERO_MOMENT is True
        and c.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP is True
        and c.AUGMENT.DEEPAUGMENT.SHIFT_ONLY is False
        and c.LOCAL_EXPOSURE.ENABLE is True
        and c.LOCAL_EXPOSURE.REGION == 'surface'
        and c.MIDDLE_SUPERVISION.ENABLE is True
        and c.MIDDLE_SUPERVISION.MODE == 'multi_layer_projection'
        and list(c.MIDDLE_SUPERVISION.BLOCK_INDICES) == list(range(12))
        and c.MIDDLE_SUPERVISION.DIRECTION_FRAME == 'camera'
        and c.MIDDLE_SUPERVISION.DIRECTION_LOSS == 'gaussian_target'
        and c.CONSISTENCY.ENABLE is False
        and c.DISTILL.ENABLE is False
        and c.TEST.POSE_PROTOCOL == 'spnv3'
        and c.TEST.HEAD == ['heatmap']
        and c.TEST.PNP_RANSAC is False
        and c.TEST.PROBE_ENABLE is False
        and c.DATASET.ROI.VAL_K == 1.2
        and c.DATASET.ROI.BOX_SOURCE == 'keypoints'
        and c.DATASET.UDP is True
        and c.DATASET.NUM_KEYPOINTS == 11
    )
    raw_diff_ok = (
        raw_new.get('EXP_NAME') == EXP_NAME
        and raw_parent.get('EXP_NAME') == parent.EXP_NAME
        and bool(aug_new.get('RANDCONV_ZERO_MOMENT')) is True
        and 'RANDCONV_ZERO_MOMENT' not in aug_parent
        and float(aug_new.get('RANDOM_CONV_PROB', -1)) == 0.5
        and float(aug_parent.get('RANDOM_CONV_PROB', -1)) == 0.5
        and {k: v for k, v in raw_new.items()
             if k not in ('AUGMENT', 'EXP_NAME')}
        == {k: v for k, v in raw_parent.items()
            if k not in ('AUGMENT', 'EXP_NAME')}
        and {k: v for k, v in aug_new.items()
             if k != 'RANDCONV_ZERO_MOMENT'}
        == aug_parent
    )
    record('1 config effective diff only EXP_NAME + RANDCONV_ZERO_MOMENT; fixed recipe',
           diff == expected_diff and recipe_ok and raw_diff_ok,
           {'effective_diff': diff, 'recipe_ok': bool(recipe_ok),
            'raw_yaml_isolation': bool(raw_diff_ok)})

    # ------------------------------------------------------------------
    # 2. Config validation, historical configs.
    # ------------------------------------------------------------------
    rejected = {}
    bad_opts = (
        ('apply_off', ['AUGMENT.APPLY_RANDOM_CONV', 'False']),
        ('first_off', ['AUGMENT.RANDCONV_FIRST', 'False']),
        ('mix_off', ['AUGMENT.RANDCONV_MIX', 'False']),
    )
    for label, opts in bad_opts:
        rejected[label] = _raises(lambda opts=opts: load_cfg(CFG, opts))
    with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as fh:
        bad_raw = yaml.safe_load(yaml.safe_dump(raw_new))
        bad_raw['AUGMENT']['RANDCONV_ZERO_MOMENT'] = 'not_a_bool'
        yaml.safe_dump(bad_raw, fh)
        bad_type_path = fh.name
    try:
        rejected['non_bool'] = _raises(lambda: load_cfg(bad_type_path))
    finally:
        os.unlink(bad_type_path)
    defaults_ok = (
        parent.AUGMENT.RANDCONV_ZERO_MOMENT is False
        and base.AUGMENT.RANDCONV_ZERO_MOMENT is False
        and rc25.AUGMENT.RANDCONV_ZERO_MOMENT is False
        and rc75.AUGMENT.RANDCONV_ZERO_MOMENT is False
        and float(rc25.AUGMENT.RANDOM_CONV_PROB) == 0.25
        and float(rc75.AUGMENT.RANDOM_CONV_PROB) == 0.75
        and parent.LOCAL_EXPOSURE.ENABLE is True
        and rc25.MIDDLE_SUPERVISION.MODE == 'multi_layer_projection'
        and rc75.MIDDLE_SUPERVISION.MODE == 'multi_layer_projection'
    )
    # Historical configs keep the old exact behavior.
    gen = torch.Generator().manual_seed(77)
    hist_imgs = (torch.rand(8, 3, 13, 15, generator=gen,
                            dtype=torch.float32) * 255.0)
    hist_ok = True
    for prob in (0.25, 0.5, 0.75):
        seeds = list(range(100, 108))
        got = apply_rc_mix_batch(hist_imgs, seeds, prob=prob)
        ref = _original_apply(hist_imgs, seeds, prob)
        hist_ok = hist_ok and torch.equal(got, ref)
    record('2 invalid combos rejected; H/RandConv25/75 default off and compatible',
           all(rejected.values()) and defaults_ok and hist_ok,
           {'rejected': rejected,
            'defaults_off': bool(defaults_ok),
            'historical_exact_original': bool(hist_ok)})

    # ------------------------------------------------------------------
    # 3. Projection properties on random, degenerate and degenerate-limit kernels.
    # ------------------------------------------------------------------
    max_sum_abs = 0.0
    max_sum_rel = 0.0
    max_sq_abs = 0.0
    max_sq_rel = 0.0
    max_mx = 0.0
    max_my = 0.0
    max_impl_ref = 0.0
    max_impl_ref_rel = 0.0
    moment_ok = True
    proj_fmt_ok = True
    random_results = {}
    for k in K_CHOICES:
        y, x = np.mgrid[:k, :k] - k // 2
        y64 = y.astype(np.float64)[None, None]
        x64 = x.astype(np.float64)[None, None]
        for seed in range(300, 340):
            active, got_k, w, _ = _original_plan(seed, 1.0)
            assert active and got_k in K_CHOICES
            if got_k != k:
                continue
            proj = randconv._remove_first_moments(w, k)
            ref = _projection_reference(w, k)
            if (proj.shape != w.shape or proj.dtype != np.float32
                    or not proj.flags['C_CONTIGUOUS']
                    or not np.isfinite(proj).all()):
                proj_fmt_ok = False
            impl_err = float(np.abs(proj.astype(np.float64)
                                    - ref.astype(np.float64)).max())
            max_impl_ref = max(max_impl_ref, impl_err)
            max_impl_ref_rel = max(
                max_impl_ref_rel,
                impl_err / max(float(np.abs(ref).max()), 1e-12))
            a64 = w.astype(np.float64)
            p64 = proj.astype(np.float64)
            s0 = a64.sum(axis=(-2, -1), keepdims=True)
            s1 = p64.sum(axis=(-2, -1), keepdims=True)
            q0 = (a64 * a64).sum(axis=(-2, -1), keepdims=True)
            q1 = (p64 * p64).sum(axis=(-2, -1), keepdims=True)
            sum_abs = float(np.abs(s1 - s0).max())
            sum_rel = float((np.abs(s1 - s0)
                             / np.maximum(np.abs(s0), 1e-12)).max())
            sq_abs = float(np.abs(q1 - q0).max())
            sq_rel = float((np.abs(q1 - q0)
                            / np.maximum(np.abs(q0), 1e-12)).max())
            mx = float(np.abs((p64 * x64).sum(axis=(-2, -1))).max())
            my = float(np.abs((p64 * y64).sum(axis=(-2, -1))).max())
            max_sum_abs = max(max_sum_abs, sum_abs)
            max_sum_rel = max(max_sum_rel, sum_rel)
            max_sq_abs = max(max_sq_abs, sq_abs)
            max_sq_rel = max(max_sq_rel, sq_rel)
            max_mx = max(max_mx, mx)
            max_my = max(max_my, my)
            moment_ok = moment_ok and all([
                np.all(np.abs(s1 - s0) <= MOMENT_ATOL
                      + MOMENT_RTOL * np.abs(s0)),
                np.all(np.abs(q1 - q0) <= MOMENT_ATOL
                      + MOMENT_RTOL * np.abs(q0)),
                mx <= MOMENT_ATOL,
                my <= MOMENT_ATOL,
            ])
        random_results[f'k={k}'] = {
            'seed_count': sum(1 for s in range(300, 340)
                              if _original_plan(s, 1.0)[1] == k),
        }
    results['tolerances']['moments_random'] = {
        'atol': MOMENT_ATOL, 'rtol': MOMENT_RTOL,
        'max_sum_abs': max_sum_abs, 'max_sum_rel': max_sum_rel,
        'max_sumsq_abs': max_sq_abs, 'max_sumsq_rel': max_sq_rel,
        'max_first_moment_x_abs': max_mx,
        'max_first_moment_y_abs': max_my,
        'impl_vs_independent_ref_max_abs': max_impl_ref,
        'impl_vs_independent_ref_max_rel': max_impl_ref_rel,
        'per_k': random_results,
    }

    degenerate_ok = True
    degenerate_detail = {}
    for k in (1, 3, 5, 7):
        y, x = np.mgrid[:k, :k] - k // 2
        y64 = y.astype(np.float64)[None, None]
        x64 = x.astype(np.float64)[None, None]
        cases = {}
        zeros = np.zeros((3, 3, k, k), dtype=np.float32)
        const = np.empty((3, 3, k, k), dtype=np.float32)
        for o in range(3):
            for i in range(3):
                const[o, i] = np.float32(0.25 * (o + 1) - 0.1 * i)
        linear = np.empty((3, 3, k, k), dtype=np.float32)
        for o in range(3):
            for i in range(3):
                # Exact binary/dyadic coefficients make the float32 kernel a
                # mathematically pure affine plane, so the residual vanishes.
                base = np.float64(0.25) * (o + 1) - np.float64(0.125) * i
                bx = np.float64(0.5) * (i - 1)
                by = np.float64(0.25) * (o - 1)
                linear[o, i] = base + bx * x + by * y
        cases['zero'] = zeros
        cases['constant'] = const
        cases['pure_linear'] = linear
        # Pick a random kernel with the target k.
        seed_k = next(s for s in range(1000, 20000)
                      if _original_plan(s, 1.0)[0]
                      and _original_plan(s, 1.0)[1] == k)
        _, _, random_w, _ = _original_plan(seed_k, 1.0)
        cases['random'] = random_w
        for name, w in cases.items():
            proj = randconv._remove_first_moments(w, k)
            a64 = w.astype(np.float64)
            p64 = proj.astype(np.float64)
            finite = bool(np.isfinite(proj).all())
            shape_dtype = (proj.shape == w.shape
                           and proj.dtype == np.float32)
            sums_ok = bool(np.allclose(
                p64.sum(axis=(-2, -1)), a64.sum(axis=(-2, -1)),
                atol=MOMENT_ATOL, rtol=MOMENT_RTOL))
            sq_ok = bool(np.allclose(
                (p64 * p64).sum(axis=(-2, -1)),
                (a64 * a64).sum(axis=(-2, -1)),
                atol=MOMENT_ATOL, rtol=MOMENT_RTOL))
            mx = float(np.abs((p64 * x64).sum(axis=(-2, -1))).max())
            my = float(np.abs((p64 * y64).sum(axis=(-2, -1))).max())
            moments_ok = mx <= MOMENT_ATOL and my <= MOMENT_ATOL
            extra_ok = True
            if name == 'constant':
                extra_ok = bool(np.allclose(proj, w, atol=MOMENT_ATOL,
                                            rtol=MOMENT_RTOL))
            elif name == 'zero':
                extra_ok = bool(np.all(proj == 0.0))
            elif name == 'pure_linear' and k > 1:
                # Degenerate residual: de-meaned centered impulse direction,
                # original energy preserved; not the original linear kernel.
                mu = a64.sum(axis=(-2, -1), keepdims=True) / (k * k)
                z = a64 - mu
                direction = (((x == 0) & (y == 0)).astype(np.float64)
                             - 1.0 / (k * k))
                nz = np.sqrt((z * z).sum(axis=(-2, -1), keepdims=True))
                nd = np.sqrt((direction * direction).sum(
                    axis=(-2, -1), keepdims=True))
                expected = mu + direction * (nz / nd)
                extra_ok = bool(np.allclose(proj, expected, atol=MOMENT_ATOL,
                                            rtol=MOMENT_RTOL))
            elif name == 'random':
                extra_ok = bool(np.allclose(
                    proj, _projection_reference(w, k),
                    atol=MOMENT_ATOL, rtol=MOMENT_RTOL))
            case_ok = finite and shape_dtype and sums_ok and sq_ok \
                and moments_ok and extra_ok
            degenerate_ok = degenerate_ok and case_ok
            cases_detail = {
                'finite': finite, 'shape_dtype': shape_dtype,
                'sum_ok': sums_ok, 'sumsq_ok': sq_ok,
                'first_moment_ok': moments_ok, 'special_ok': bool(extra_ok),
                'max_mx': mx, 'max_my': my,
            }
            degenerate_detail[f'k={k}.{name}'] = cases_detail
    record('3 projection moments/energy and degenerate kernels (constant/linear/zero/random)',
           moment_ok and proj_fmt_ok and degenerate_ok
           and max_impl_ref <= 1e-6,
           {'tolerance': results['tolerances']['moments_random'],
            'degenerate_cases': degenerate_detail,
            'impl_vs_ref_max_abs': max_impl_ref})

    # ------------------------------------------------------------------
    # 4. Device coverage: off/on, plane, boundary, StyleBeforeAugment/quant.
    # ------------------------------------------------------------------
    seeds_by_prob = _discover_seeds()
    devices = [torch.device(device)]
    cpu_dev = torch.device('cpu')
    if all(str(devices[0]) != str(cpu_dev) for _ in [0]):
        devices.append(cpu_dev)
    device_detail = {}
    for dev in devices:
        checks = _run_device_checks(dev, seeds_by_prob)
        device_detail[str(dev)] = checks
        record(f'4a[{dev}] off switch bit-exact vs independent original logic',
               checks['off']['pass'], checks['off']['detail'])
        record(f'4b[{dev}] on switch keeps gate/k/weights/alpha/RNG; untriggered/k=1 exact; k>1 changed',
               checks['on']['pass'], checks['on']['detail'])
        record(f'4c[{dev}] affine planes interior match kernel-sum blend; boundary sizes match',
               checks['plane_boundary']['pass'], checks['plane_boundary']['detail'])
        record(f'4d[{dev}] StyleBeforeAugment switch pass-through and clamp/round/uint8 order',
               checks['style_quant']['pass'], checks['style_quant']['detail'])
    results['device_coverage'] = {
        'requested': str(device),
        'cuda_available': bool(torch.cuda.is_available()),
        'devices_tested': [str(d) for d in devices],
        'cuda_device_name': (torch.cuda.get_device_name(device)
                             if torch.device(device).type == 'cuda'
                             else None),
        'seeds_discovered': {
            str(prob): {str(k): int(v) for k, v in vals.items()}
            for prob, vals in seeds_by_prob.items()
        },
    }

    # ------------------------------------------------------------------
    # 5. tb_figures illustrative branch passes the same switch, prob=1.0.
    # ------------------------------------------------------------------
    tb_path = _abs('src/utils/tb_figures.py')
    tb_src = open(tb_path, encoding='utf-8').read()
    branch_start = tb_src.find('def _augment_stage_images(')
    branch_end = tb_src.find('def write_augment_stages(')
    branch = tb_src[branch_start:branch_end] if branch_start >= 0 else ''
    call_idx = branch.find('apply_rc_mix_batch(cur')
    call_block = branch[call_idx:call_idx + 320] if call_idx >= 0 else ''
    tb_ok = bool(branch
                 and call_idx >= 0
                 and 'prob=1.0' in call_block
                 and 'zero_moment=zero_moment' in call_block
                 and 'RANDCONV_ZERO_MOMENT' in branch
                 and '示意' in branch)
    record('4 tb_figures illustrative RC_mix branch passes switch and keeps prob=1.0',
           tb_ok, {'call_block': call_block.strip(),
                   'illustrative_comment_marked': '示意' in branch})

    # ------------------------------------------------------------------
    # 6. Training/inference structure identical to H; separate latency risk.
    # ------------------------------------------------------------------
    def _build_model(path):
        mc = load_cfg(path)
        mc.defrost()
        mc.MODEL.BACKBONE.PRETRAINED = None
        mc.freeze()
        torch.manual_seed(2025)
        np.random.seed(2025)
        return build_spnv2(mc), mc

    model_new, cfg_new = _build_model(CFG)
    model_h, cfg_h = _build_model(PARENT_CFG)
    sd_new = model_new.state_dict()
    sd_h = model_h.state_dict()
    keys_shapes_ok = (
        list(sd_new.keys()) == list(sd_h.keys())
        and all(tuple(sd_new[k].shape) == tuple(sd_h[k].shape)
                for k in sd_new)
    )
    params_new = sum(p.numel() for p in model_new.parameters())
    params_h = sum(p.numel() for p in model_h.parameters())
    trainable_new = sum(p.numel() for p in model_new.parameters()
                        if p.requires_grad)
    trainable_h = sum(p.numel() for p in model_h.parameters()
                      if p.requires_grad)
    config_model_fields = {
        k: (fc.get(k), fp.get(k)) for k in fp
        if (k.startswith('MODEL.') or k.startswith('DATASET.')
            or k.startswith('TRAIN.') or k.startswith('TEST.')
            or k.startswith('MIDDLE_SUPERVISION.')
            or k.startswith('LOCAL_EXPOSURE.'))
        and fc.get(k) != fp.get(k)
    }
    struct_ok = (
        keys_shapes_ok
        and params_new == params_h == 23927991
        and trainable_new == trainable_h
        and not config_model_fields
        and cfg_new.TEST.HEAD == ['heatmap']
    )
    record('5 model train/inference structure and params identical to H',
           struct_ok,
           {'state_dict_keys_shapes_equal': bool(keys_shapes_ok),
            'training_params_new': int(params_new),
            'training_params_H': int(params_h),
            'trainable_new': int(trainable_new),
            'trainable_H': int(trainable_h),
            'model_config_diff': config_model_fields,
            'training_time_risk': (
                'not measured in this no-data check; NumPy float64 '
                'projection runs per triggered image with k>1 inside RC_mix '
                'on the augmentation pipeline thread')})

    results['all_passed'] = bool(ok)
    results['n_checks'] = len(results['checks'])
    results['n_passed'] = sum(1 for v in results['checks'].values()
                              if v['pass'])
    results['uncovered'] = [
        'training latency / epoch time impact of the NumPy float64 projection',
        'real-data augmentation images, keypoint perturbation or network outputs',
        'fail30 newly-failed sample count change after training',
    ]
    results['devices_covered'] = results['device_coverage']['devices_tested']
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default=None,
                        help='cuda:0 or cpu; default cuda:0 if available else cpu')
    parser.add_argument('--json', default=None,
                        help='optional path to write the JSON summary')
    args = parser.parse_args()
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    out = build_checks(device)
    text = json.dumps(out, indent=2, ensure_ascii=False)
    print(text)
    print(f"summary: {out['n_passed']}/{out['n_checks']} passed; "
          f"devices={out['devices_covered']}")
    if args.json:
        path = _abs(args.json)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as handle:
            handle.write(text + '\n')
    if not out['all_passed']:
        sys.exit(1)


if __name__ == '__main__':
    main()
