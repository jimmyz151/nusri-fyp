"""No-training verification for MiDGeom-CADReadout.

Uses only artificial tensors, random rigid poses and the repository Tango CAD
file.  Never reads SPEED+ images, masks, styles or labels and never starts
training, subset evaluation, real-data probes or tests.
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
from nets import build_spnv2
from nets.layers.cad_feedback import (
    CAD_DEPTH_BOUND,
    CAD_GRID_SIZE,
    cad_normalization_stats,
)
from nets.loss.cad_feedback_loss import LossCadReadout, compute_cad_targets
from utils.cost import count_flops, parameter_counts
from utils.utils import load_tango_3d_keypoints

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
EXP_CFG = 'configs/active/zznet-S-midgeom-cad-readout.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
B_CFG = 'configs/active/zznet-S-midgeom-camera.yaml'
FEEDBACK_CFG = 'configs/active/zznet-S-midgeom-cad-feedback.yaml'
PAIR_R_CFG = 'configs/active/zznet-S-pair-r.yaml'
EXP_NAME = 'zznet-S_baseline_v2_midgeom_cad_readout_261226_seed2025'

H_TRAIN = 23927991
H_INFER = 22725003
H_TRAIN_ONLY = 1202988
H_FLOPS = 48070150144
CAD_FEEDBACK_PARAMS = 55737
READOUT_PARAMS = 384 * 32 + 1568 * 25 + 25
EXP_TRAIN = H_TRAIN + READOUT_PARAMS
EXP_INFER = H_INFER
EXP_TRAIN_ONLY = H_TRAIN_ONLY + READOUT_PARAMS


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


def build_model(path, seed=2025):
    c = load_cfg(path)
    c.defrost()
    c.MODEL.BACKBONE.PRETRAINED = None
    c.MODEL.PRETRAIN_FILE = None
    c.freeze()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_spnv2(c)
    return model, c


def copy_shared_weights(src, dst):
    src_sd = src.state_dict()
    dst_sd = dst.state_dict()
    copied = 0
    for key, value in src_sd.items():
        if key in dst_sd and dst_sd[key].shape == value.shape:
            dst_sd[key] = value.clone()
            copied += 1
    dst.load_state_dict(dst_sd, strict=True)
    return copied


def random_rotation(rng):
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def pose_from_center(rng, distance, rotation=None):
    rot = random_rotation(rng) if rotation is None else rotation
    center = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3),
                       distance], dtype=np.float64)
    return rot, rot.T.copy(), center


def make_training_targets(n, device, seed=77):
    rng = np.random.default_rng(seed)
    kp = torch.from_numpy(rng.uniform(0.05, 0.95, size=(n, 11, 2))
                          ).float().to(device)
    hm = torch.rand(n, 11, 112, 112, device=device)
    direction = torch.randn(n, 11, 3, device=device)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    rot_mats, trans = [], []
    for _ in range(n):
        rot = random_rotation(rng)
        rot_mats.append(rot.T.copy())
        trans.append(rng.uniform(-0.3, 0.3, size=3)
                     + np.array([0.0, 0.0, rng.uniform(2.5, 6.0)]))
    rot_t = torch.from_numpy(np.stack(rot_mats)).float().to(device)
    trans = torch.from_numpy(np.stack(trans)).float().to(device)
    return kp, hm, direction, rot_t, trans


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

    cfg_new = load_cfg(EXP_CFG)
    cfg_h = load_cfg(H_CFG)
    diff = cfg_diff(cfg_h, cfg_new)
    allowed = {
        'EXP_NAME',
        'CAD_READOUT.ENABLE',
        'MODEL.HEAD.NAMES',
        'MODEL.HEAD.LOSS_HEADS',
        'MODEL.HEAD.LOSS_FACTORS',
        'MODEL.HEAD.LOSS_NUMS',
    }
    checker.check(
        '0 config differs from H only in EXP_NAME, CAD_READOUT.ENABLE and cad_readout head lists',
        bool(cfg_new.CAD_READOUT.ENABLE)
        and not bool(cfg_new.CAD_FEEDBACK.ENABLE)
        and str(cfg_new.EXP_NAME) == EXP_NAME
        and set(diff) == allowed
        and cfg_new.MODEL.HEAD.NAMES
        == ['heatmap', 'geom_dir', 'cad_readout']
        and [float(v) for v in cfg_new.MODEL.HEAD.LOSS_FACTORS]
        == [1.0, 0.1, 0.1],
        str(diff))

    # Readout-only CAD normalization buffers and loss/target identity.
    keypoints_np = load_tango_3d_keypoints(_abs(cfg_new.DATASET.KEYPOINTS))
    mu_ref, rho_ref = cad_normalization_stats(keypoints_np)
    X = np.asarray(keypoints_np, dtype=np.float64)
    if X.shape == (3, 11):
        X = X.T
    mu_np = X.mean(axis=0)
    rho_np = float(np.max(np.linalg.norm(X - mu_np, axis=1)))
    checker.check(
        '1 CAD normalization stats match CADFeedback convention in FP64',
        torch.allclose(mu_ref, torch.from_numpy(mu_np))
        and abs(float(rho_ref) - rho_np) < 1e-12
        and mu_ref.dtype == torch.float64 and rho_ref.dtype == torch.float64,
        f'mu={mu_ref.tolist()} rho={float(rho_ref):.8f}')

    # Build H, CADFeedback and CADReadout with the same seed.
    torch.manual_seed(2025)
    np.random.seed(2025)
    model_h, cfg_h_built = build_model(H_CFG, seed=2025)
    model_fb, cfg_fb_built = build_model(FEEDBACK_CFG, seed=2025)
    model_new, cfg_new_built = build_model(EXP_CFG, seed=2025)
    # Construction must not shift the global CPU RNG stream.
    torch.manual_seed(2025)
    np.random.seed(2025)
    build_model(H_CFG, seed=2025)
    rng_h = torch.random.get_rng_state()
    torch.manual_seed(2025)
    np.random.seed(2025)
    build_model(EXP_CFG, seed=2025)
    rng_new = torch.random.get_rng_state()
    torch.manual_seed(2025)
    np.random.seed(2025)
    build_model(FEEDBACK_CFG, seed=2025)
    rng_fb = torch.random.get_rng_state()

    head = model_new.heads[2]
    fb = model_fb.backbone.cad_feedback
    shared_equal = True
    sdh, sdn = model_h.state_dict(), model_new.state_dict()
    for key in sdh:
        if key in sdn and sdh[key].shape == sdn[key].shape:
            shared_equal = shared_equal and torch.equal(sdh[key], sdn[key])
    # New readout head weights must equal CADFeedback readout under same seed.
    readout_match = (
        torch.equal(head.conv.weight, fb.conv.weight)
        and torch.equal(head.fc.weight, fb.fc.weight)
        and torch.equal(head.fc.bias, fb.fc.bias))
    buffer_ok = (
        torch.equal(head.mu, fb.mu) and torch.equal(head.rho, fb.rho)
        and head.mu.dtype == torch.float64 and head.rho.dtype == torch.float64)
    new_sd = model_new.state_dict()
    forbidden = [k for k in new_sd if any(
        token in k for token in ('cad_readout.W', 'cad_readout.Xn',
                                 'cad_readout.inject', 'cad_feedback'))
        and k.startswith('heads.2.')]
    head_ok = (
        list(model_new.head_names)
        == ['heatmap', 'geom_dir', 'cad_readout']
        and getattr(head, 'training_only', False)
        and not hasattr(head, 'inject')
        and not hasattr(head, 'W') and not hasattr(head, 'Xn')
        and 'heads.2.W' not in new_sd and 'heads.2.Xn' not in new_sd
        and 'heads.2.inject.weight' not in new_sd
        and tuple(head.conv.weight.shape) == (32, 384, 1, 1)
        and tuple(head.fc.weight.shape) == (25, 1568)
        and model_new.backbone.cad_feedback is None)
    checker.check(
        '2 same-seed init matches H (shared) and CADFeedback (readout), no W/Xn/inject',
        shared_equal and readout_match and buffer_ok and head_ok
        and not forbidden
        and torch.equal(rng_h, rng_new) and torch.equal(rng_h, rng_fb),
        f'shared_equal={shared_equal} readout_match={readout_match} '
        f'buffer_ok={buffer_ok} head_ok={head_ok} rng_equal='
        f'{torch.equal(rng_h, rng_new)}/{torch.equal(rng_h, rng_fb)}')

    # Geometry/target/loss identity.
    rng = np.random.default_rng(20261226)
    mu_t = head.mu.float()
    rho_t = head.rho.float()
    kp = torch.from_numpy(rng.uniform(0.0, 1.0, size=(3, 11, 2))
                          ).float()
    rots, trs = [], []
    for _ in range(3):
        _, rot_t, center = pose_from_center(rng, rng.uniform(2.0, 6.0))
        t = center - rot_t @ mu_np
        rots.append(rot_t)
        trs.append(t)
    rot = torch.from_numpy(np.stack(rots)).float()
    tr = torch.from_numpy(np.stack(trs)).float()
    q_gt, g_gt, z_c = compute_cad_targets(kp, rot, tr, mu_t, rho_t)
    ref_q, ref_g, _ = compute_cad_targets(kp, rot, tr, mu_ref.float(),
                                          rho_ref.float())
    g_norm = g_gt.norm(dim=-1)
    checker.check(
        '3 CADFeedback coordinate/depth targets reused unchanged',
        torch.allclose(q_gt, ref_q, atol=1e-6)
        and torch.allclose(g_gt, ref_g, atol=1e-6)
        and bool(torch.isfinite(q_gt).all().item())
        and bool(torch.isfinite(g_gt).all().item())
        and float(g_norm.max()) < CAD_DEPTH_BOUND
        and bool((z_c > 0).all().item()),
        f'q_shape={tuple(q_gt.shape)} g_shape={tuple(g_gt.shape)} '
        f'max||g_gt||={float(g_norm.max()):.4f} '
        f'min_z={float(z_c.min()):.3f}')

    F8 = torch.randn(2, 384, 28, 28)
    q_new, g_new = head.decode(F8)
    # Use the CADFeedback readout path with zero feedback tokens (CPU).
    tokens = torch.cat(
        (torch.zeros(2, 1, 384),
         F8.flatten(2).transpose(1, 2)), dim=1)
    with torch.no_grad():
        _, aux_fb = fb(tokens)
    checker.check(
        '4 readout path matches CADFeedback readout outputs under same weights/F8',
        tuple(q_new.shape) == (2, 11, 2) and tuple(g_new.shape) == (2, 3)
        and q_new.dtype == torch.float32 and g_new.dtype == torch.float32
        and torch.isfinite(q_new).all().item()
        and torch.isfinite(g_new).all().item()
        and float((g_new.norm(dim=-1)).max()) < CAD_DEPTH_BOUND
        and torch.allclose(q_new, aux_fb['q'], atol=1e-5, rtol=1e-4)
        and torch.allclose(g_new, aux_fb['g'], atol=1e-5, rtol=1e-4),
        f'max_q_diff={float((q_new - aux_fb["q"]).abs().max()):.3e} '
        f'max_g_diff={float((g_new - aux_fb["g"]).abs().max()):.3e}')

    loss_fn = LossCadReadout()
    l_new = loss_fn(q_new, g_new, kp[:2], rot[:2], tr[:2], head.mu, head.rho)
    comp_new = dict(loss_fn.last_components)
    loss_fn2 = LossCadReadout()
    l_ref = loss_fn2(aux_fb['q'], aux_fb['g'], kp[:2], rot[:2], tr[:2],
                     fb.mu, fb.rho)
    checker.check(
        '5 SmoothL1 readout loss reused and equals coord+depth',
        torch.allclose(l_new, l_ref, atol=1e-6)
        and torch.allclose(l_new, comp_new['cad_coord_loss']
                           + comp_new['cad_depth_loss'], atol=1e-6)
        and float(l_new) > 0,
        f'new={float(l_new):.6f} ref={float(l_ref):.6f} '
        f'coord={float(comp_new["cad_coord_loss"]):.6f} '
        f'depth={float(comp_new["cad_depth_loss"]):.6f}')

    # Move models to device. Copy shared weights from H into new and feedback.
    copy_shared_weights(model_h, model_new)
    copy_shared_weights(model_h, model_fb)
    model_h.to(device)
    model_new.to(device)
    model_fb.to(device)

    # Training-mode features: Block 8 index and untouched Blocks 9-12 path.
    torch.manual_seed(103)
    x_probe = torch.randn(1, 3, 448, 448, device=device)
    model_h.train()
    model_new.train()
    with torch.no_grad():
        feats_h = model_h.backbone(x_probe)
        feats_new = model_new.backbone(x_probe)
    layer_diffs = [
        float((feats_h[i] - feats_new[i]).abs().max())
        for i in range(min(len(feats_h), len(feats_new)))
    ]
    block8 = feats_new[1 + 7]
    captured = {}
    handle = model_new.backbone.model.blocks[7].register_forward_hook(
        lambda m, inp, out: captured.__setitem__('out', out.detach()))
    with torch.no_grad():
        _ = model_new.backbone(x_probe)
    handle.remove()
    cap = captured['out'][:, model_new.backbone.model.num_prefix_tokens:]
    cap_map = cap.transpose(1, 2).reshape(1, 384, 28, 28)
    selected = head._select_block8(feats_new)
    checker.check(
        '6 head reads raw CLS-free Block 8; all 12 block features / Blocks 9-12 inputs match H',
        len(feats_new) == 13
        and all(v < 1e-6 for v in layer_diffs)
        and float((block8 - cap_map).abs().max()) < 1e-6
        and float((selected - block8).abs().max()) == 0.0
        and getattr(model_new.backbone, '_aux_layers', [])
        == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        f'num_features={len(feats_new)} max_layer_diff={max(layer_diffs):.3e} '
        f'block8_vs_hook={float((block8 - cap_map).abs().max()):.3e}')

    # Full training forward: L_total = L_main + 0.1*L_geo + 0.1*L_read.
    kp_t, hm_t, dir_t, rot_t, tr_t = make_training_targets(2, device, seed=301)
    model_new.train()
    model_new.zero_grad(set_to_none=True)
    loss_total, items = model_new(
        x_probe.expand(2, -1, -1, -1), is_train=True, gpu=device,
        heatmap=hm_t, direction=dir_t, keypoints=kp_t,
        rotationmatrix=rot_t, translation=tr_t)
    expected = (items['hmap'] + 0.1 * items['geom_dir']
                + 0.1 * items['cad_readout'])
    keys_ok = all(k in items for k in (
        'hmap', 'geom_dir', 'cad_readout', 'cad_coord_loss',
        'cad_depth_loss', 'cad_read_weighted'))
    weighted_ok = torch.allclose(
        items['cad_read_weighted'], 0.1 * items['cad_readout'], atol=1e-6)
    checker.check(
        '7 training loss composition L_main + 0.1*L_geo + 0.1*L_read',
        keys_ok and weighted_ok
        and torch.allclose(loss_total, expected, atol=1e-5, rtol=1e-5),
        f'total={float(loss_total):.6f} expected={float(expected):.6f} '
        f'components={{{", ".join(f"{k}:{float(v):.4f}" for k, v in items.items())}}}')

    # Gradient path through readout head and Block 8 (and earlier layers).
    loss_total.backward()
    head_grads_ok = all(
        p.grad is not None and torch.isfinite(p.grad).all()
        and p.grad.abs().sum().item() > 0
        for p in (head.conv.weight, head.fc.weight, head.fc.bias))
    block_grads = {}
    for idx in (0, 6, 7, 8, 11):
        g = model_new.backbone.model.blocks[idx].mlp.fc1.weight.grad
        block_grads[idx] = None if g is None else float(g.abs().sum())
    finite_all = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in model_new.parameters())
    checker.check(
        '8 L_read reaches readout head and Block 8 backbone; gradients finite',
        head_grads_ok and finite_all and block_grads[7] is not None
        and block_grads[7] > 0,
        f'head_grads={head_grads_ok} block_abs_sum={block_grads}')

    # Isolated L_read gradient into Block 8 features (no other losses).
    model_new.zero_grad(set_to_none=True)
    feats = model_new.backbone(x_probe)
    head.zero_grad(set_to_none=True)
    l_read_only, _ = head(feats, keypoints=kp_t[:1],
                          rotationmatrix=rot_t[:1], translation=tr_t[:1])
    l_read_only.backward()
    readout_grad_ok = all(
        p.grad is not None and torch.isfinite(p.grad).all()
        and p.grad.abs().sum().item() > 0
        for p in (head.conv.weight, head.fc.weight, head.fc.bias))
    b7_grad = model_new.backbone.model.blocks[7].mlp.fc1.weight.grad
    b8_grad = model_new.backbone.model.blocks[8].mlp.fc1.weight.grad
    checker.check(
        '9 isolated L_read backpropagates to readout head and Block 8 only path',
        torch.isfinite(l_read_only).item() and readout_grad_ok
        and b7_grad is not None and b7_grad.abs().sum().item() > 0
        and b8_grad is None,
        f'L_read={float(l_read_only):.6f} readout_grads={readout_grad_ok} '
        f'block7_grad_nonzero={b7_grad is not None and b7_grad.abs().sum().item() > 0} '
        f'block8_grad_none={b8_grad is None}')

    # BF16 autocast B=1/B=2 finite forward/backward.
    amp_type = 'cuda' if device.type == 'cuda' else 'cpu'
    bf_ok = True
    bf_detail = []
    for bsz in (1, 2):
        kp_b, hm_b, dir_b, rot_b, tr_b = make_training_targets(
            bsz, device, seed=400 + bsz)
        images_b = torch.randn(bsz, 3, 448, 448, device=device)
        model_new.train()
        model_new.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=amp_type, dtype=torch.bfloat16):
            loss_b, items_b = model_new(
                images_b, is_train=True, gpu=device,
                heatmap=hm_b, direction=dir_b, keypoints=kp_b,
                rotationmatrix=rot_b, translation=tr_b)
        loss_b.backward()
        finite_loss = bool(torch.isfinite(loss_b).item())
        finite_items = all(
            torch.isfinite(torch.as_tensor(v)).item()
            for v in items_b.values())
        finite_grads = all(
            p.grad is None or torch.isfinite(p.grad).all()
            for p in model_new.parameters())
        read_grads = all(
            p.grad is not None and torch.isfinite(p.grad).all()
            and p.grad.abs().sum().item() > 0
            for p in (head.conv.weight, head.fc.weight, head.fc.bias))
        # Readout outputs remain FP32 (geometry/SmoothL1 path).
        f8_b = torch.randn(bsz, 384, 28, 28, device=device)
        with torch.amp.autocast(device_type=amp_type, dtype=torch.bfloat16):
            q_b, g_b = head.decode(f8_b)
        fp32_ok = q_b.dtype == torch.float32 and g_b.dtype == torch.float32
        row_ok = (finite_loss and finite_items and finite_grads
                  and read_grads and fp32_ok)
        bf_ok = bf_ok and row_ok
        bf_detail.append(
            f'B={bsz}:loss={float(loss_b.detach().item()):.4f} finite={row_ok}')
    checker.check(
        '10 BF16 autocast B=1/B=2 finite, readout outputs FP32',
        bf_ok, '; '.join(bf_detail) + f' device={amp_type}')

    # Eval path: no aux heads execute, output equals H.
    model_h.eval()
    model_new.eval()
    head_calls = {'n': 0}
    h_handle = head.register_forward_hook(
        lambda m, inp, out: head_calls.__setitem__(
            'n', head_calls['n'] + 1))
    with torch.no_grad():
        eval_h = model_h(x_probe, is_train=False, gpu=device)[0]
        eval_new = model_new(x_probe, is_train=False, gpu=device)
    h_handle.remove()
    eval_diff = float((eval_h - eval_new[0]).abs().max())
    checker.check(
        '11 inference skips all auxiliary heads and matches H heatmap',
        len(eval_new) == 1
        and tuple(eval_new[0].shape) == (1, 11, 112, 112)
        and head_calls['n'] == 0 and eval_diff < 1e-5,
        f'head_calls={head_calls["n"]} max_abs_diff_vs_H={eval_diff:.3e}')

    # Strip training-only heads -> H inference structure (on a copy so the
    # source model keeps all heads for checkpoint and parameter checks).
    before_strip = eval_new[0].detach().clone()
    stripped = copy.deepcopy(model_new).strip_training_only_heads()
    with torch.no_grad():
        after_strip = stripped(x_probe, is_train=False, gpu=device)[0]
    strip_diff = float((before_strip - after_strip).abs().max())
    stripped_counts = parameter_counts(stripped)
    stripped_keys = set(stripped.state_dict())
    strip_ok = (
        list(stripped.head_names) == ['heatmap']
        and not any(k.startswith('heads.1.') for k in stripped_keys)
        and not any(k.startswith('heads.2.') for k in stripped_keys)
        and stripped_counts['params_inference_total'] == EXP_INFER
        and stripped_counts['params_training_only'] == 0)
    checker.check(
        '12 strip_training_only_heads removes geom_dir + cad_readout, keeps H inference params',
        strip_ok and strip_diff < 1e-6,
        f'strip_diff={strip_diff:.3e} heads={list(stripped.head_names)} '
        f'infer_params={stripped_counts["params_inference_total"]} '
        f'training_only={stripped_counts["params_training_only"]}')

    # Checkpoint strict save/reload with FP64 buffers and readout weights.
    model_new.eval()
    with torch.no_grad():
        before_save = model_new(x_probe, is_train=False, gpu=device)[0].detach().clone()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'weights.pth')
        torch.save(model_new.state_dict(), path)
        reloaded, _ = build_model(EXP_CFG, seed=999)
        state = torch.load(path, map_location='cpu', weights_only=True)
        reloaded.load_state_dict(state, strict=True)
        reloaded.to(device).eval()
        with torch.no_grad():
            after_reload = reloaded(x_probe, is_train=False, gpu=device)[0]
        buf_ok = all(
            k in state and state[k].dtype == torch.float64
            for k in ('heads.2.mu', 'heads.2.rho'))
        reload_err = float((before_save - after_reload).abs().max())
    checker.check(
        '13 strict checkpoint save/reload includes readout head and FP64 CAD buffers',
        reload_err == 0.0 and buf_ok and 'heads.2.conv.weight' in state
        and 'heads.2.fc.weight' in state,
        f'max_abs={reload_err:.3e} buffers_fp64={buf_ok}')

    # Params and inference FLOPs.
    counts_new = parameter_counts(model_new)
    counts_h = parameter_counts(model_h)
    counts_fb = parameter_counts(model_fb)
    head_params = int(sum(p.numel() for p in head.parameters()))
    flops_new = count_flops(model_new, cfg_new_built, device)
    flops_h = count_flops(model_h, cfg_h_built, device)
    checker.check(
        '14 params: train + readout head, inference == H, FLOPs == H',
        counts_new['params_training_total'] == EXP_TRAIN
        and counts_new['params_inference_total'] == EXP_INFER
        and counts_new['params_training_only'] == EXP_TRAIN_ONLY
        and counts_new['params_inference_total']
        - counts_h['params_inference_total'] == 0
        and counts_fb['params_inference_total'] == H_INFER + CAD_FEEDBACK_PARAMS
        and head_params == READOUT_PARAMS
        and flops_new == H_FLOPS and flops_h == H_FLOPS,
        f'train={counts_new["params_training_total"]} '
        f'infer={counts_new["params_inference_total"]} '
        f'train_only={counts_new["params_training_only"]} '
        f'head={head_params} flops={flops_new} (H={flops_h})')

    # Historical configs remain compatible and do not build cad_readout head.
    hist_ok = True
    hist_detail = []
    for path, label in ((BASE_CFG, 'baseline'), (B_CFG, 'B'),
                        (H_CFG, 'H'), (FEEDBACK_CFG, 'CADFeedback'),
                        (PAIR_R_CFG, 'Pair-R')):
        try:
            c_old = load_cfg(path)
            old_model, _ = build_model(path, seed=2025)
            has_head = ('cad_readout' in old_model.head_names)
            has_fb = getattr(old_model.backbone, 'cad_feedback', None) is not None
            expect_fb = (label == 'CADFeedback')
            ok = (not bool(c_old.CAD_READOUT.ENABLE)) and not has_head \
                and has_fb == expect_fb
            hist_detail.append(
                f'{label}:head={has_head},fb={has_fb},ok={ok}')
            hist_ok = hist_ok and ok
            del old_model
        except Exception as exc:  # noqa: BLE001
            hist_ok = False
            hist_detail.append(f'{label}:err={exc}')
    checker.check(
        '15 historical baseline/B/H/CADFeedback/Pair-R configs compatible',
        hist_ok, '; '.join(hist_detail))

    passed = sum(1 for r in checker.results if r['pass'])
    total = len(checker.results)
    summary = {
        'passed': passed,
        'total': total,
        'device': str(device),
        'config_diff_vs_H': diff,
        'params_training_total': counts_new['params_training_total'],
        'params_inference_total': counts_new['params_inference_total'],
        'params_training_only': counts_new['params_training_only'],
        'readout_head_params': head_params,
        'flops': {'new': flops_new, 'h': flops_h},
        'results': checker.results,
    }
    print(f'{passed}/{total} passed')
    out = args.json or os.path.join(
        ROOT, 'results/diagnostics/midgeom_cad_readout_verify/summary.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(summary, handle, indent=2)
    if passed != total:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
