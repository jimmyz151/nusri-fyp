"""No-training verification for MiDGeom-Structural.

Uses only artificial tensors and labels.  Never reads SPEED+ images, masks,
styles or labels, and never starts training, subset evaluation or official
tests.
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

import _init_paths
from config import cfg, update_config
import nets.heads.geom_direction as gd_module
from nets import build_spnv2
from nets.heads.geom_direction import (
    GeomDirectionHead,
    MULTI_PROJECTION_DEPTH,
    _build_structural_features,
    _structural_offsets,
)
from nets.loss.middle_geometry_loss import LossGeomDirectionMSE
from utils.cost import count_flops, parameter_counts

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
EXP_CFG = 'configs/active/zznet-S-midgeom-structural.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
ROT_CFG = 'configs/active/zznet-S-midgeom-rotation-projection.yaml'

H_TRAIN = 23927991
H_INFER = 22725003
H_TRAIN_ONLY = 1202988
H_FLOPS = 48070150144
HEATMAP_SHAPE = (112, 112)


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


def _reflect_index(idx, size):
    idx = idx.clone()
    for _ in range(4):
        idx = torch.where(idx < 0, -idx, idx)
        idx = torch.where(idx >= size, 2 * size - 2 - idx, idx)
    return idx


def _reference_structural(z):
    """Independent reference for the structural transform (explicit loops)."""
    b, c, h, w = z.shape
    x = z.detach().float().reshape(b, 12, 2, 16, h, w)
    centered = x - x.mean(dim=(-2, -1), keepdim=True)
    q = centered / centered.pow(2).sum(dim=3, keepdim=True).sqrt().clamp_min(1e-6)
    out = torch.zeros(b, 12, 2, 2, 8, h, w, dtype=torch.float32,
                      device=z.device)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=z.device), torch.arange(w, device=z.device),
        indexing='ij')
    for layer in range(12):
        for group in range(2):
            q_lg = q[:, layer, group]  # [B, 16, H, W]
            for r_idx, radius in enumerate((1, 2)):
                for d_idx, (dy, dx) in enumerate(_structural_offsets(radius)):
                    ys = _reflect_index(yy + dy, h)
                    xs = _reflect_index(xx + dx, w)
                    shifted = q_lg[:, :, ys, xs]
                    out[:, layer, group, r_idx, d_idx] = (
                        q_lg * shifted).sum(dim=1)
    return out.reshape(b, 12 * 2 * 2 * 8, h, w)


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

    # 1. New YAML loads; relative to H only EXP_NAME + declared switch.
    cfg_new = load_cfg(EXP_CFG)
    checker.check(
        '1a new MiDGeom-Structural config loads',
        bool(cfg_new.MIDDLE_SUPERVISION.ENABLE)
        and str(cfg_new.MIDDLE_SUPERVISION.MODE) == 'multi_layer_projection'
        and list(cfg_new.MIDDLE_SUPERVISION.BLOCK_INDICES) == list(range(12))
        and str(cfg_new.MIDDLE_SUPERVISION.DIRECTION_FRAME) == 'camera'
        and str(cfg_new.MIDDLE_SUPERVISION.DIRECTION_LOSS) == 'gaussian_target'
        and bool(cfg_new.MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION)
        and cfg_new.MODE == 'research'
        and int(cfg_new.SEED) == 2025
        and str(cfg_new.EXP_NAME)
        == 'zznet-S_baseline_v2_midgeom_structural_261225_seed2025',
        str(cfg_new.EXP_NAME))
    cfg_h = load_cfg(H_CFG)
    diff = cfg_diff(cfg_h, cfg_new)
    allowed = {'EXP_NAME', 'MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION'}
    unexpected = {k: v for k, v in diff.items() if k not in allowed}
    checker.check(
        '1b config diff vs H only declared fields',
        not unexpected and set(diff) == allowed,
        str(diff))

    # 2. Illegal configurations rejected.
    illegal = [
        ('MODE baseline', ['MODE', 'baseline']),
        ('ENABLE False', ['MIDDLE_SUPERVISION.ENABLE', 'False']),
        ('MODE mean_delta_projection',
         ['MIDDLE_SUPERVISION.MODE', 'mean_delta_projection']),
        ('BLOCK_INDICES not 0..11',
         ['MIDDLE_SUPERVISION.BLOCK_INDICES',
          '[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]']),
        ('BLOCK_INDICES length 11',
         ['MIDDLE_SUPERVISION.BLOCK_INDICES',
          '[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]']),
        ('DIRECTION_FRAME fixed',
         ['MIDDLE_SUPERVISION.DIRECTION_FRAME', 'fixed']),
        ('DIRECTION_LOSS spatially_weighted',
         ['MIDDLE_SUPERVISION.DIRECTION_LOSS', 'spatially_weighted']),
        ('GRAD_PROJECTION True',
         ['MIDDLE_SUPERVISION.GRAD_PROJECTION', 'True']),
        ('R_ENABLE True', ['MODEL.HEAD.R_ENABLE', 'True']),
        ('PAIR_RESIDUAL True', ['MODEL.HEAD.PAIR_RESIDUAL', 'True']),
        ('ROTATION_PROJECTION_ENABLE True',
         ['MODEL.HEAD.ROTATION_PROJECTION_ENABLE', 'True']),
        ('CONSISTENCY True', ['CONSISTENCY.ENABLE', 'True']),
        ('DISTILL True', ['DISTILL.ENABLE', 'True']),
    ]
    not_rejected = []
    for label, opts in illegal:
        try:
            load_cfg(EXP_CFG, opts=opts)
            not_rejected.append(label)
        except Exception:  # noqa: BLE001
            pass
    checker.check(
        '2 illegal config combinations rejected',
        not not_rejected,
        'accepted: ' + str(not_rejected) if not_rejected else
        f'{len(illegal)}/{len(illegal)} rejected')

    # 3. Historical H config and behavior unchanged.
    hist_ok = True
    hist_detail = []
    for path, name in ((BASE_CFG, 'baseline'), (H_CFG, 'H'), (ROT_CFG, 'RotationProjection')):
        try:
            load_cfg(path)
            hist_detail.append(f'{name}:ok')
        except Exception as exc:  # noqa: BLE001
            hist_ok = False
            hist_detail.append(f'{name}:{exc}')
    checker.check(
        '3a historical configs still load',
        hist_ok and not bool(
            load_cfg(H_CFG).MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION),
        '; '.join(hist_detail))

    # Build H and structural models with the same seed and shared weights.
    model_h, cfg_built_h = build_model(H_CFG, seed=2025)
    model_structural, cfg_built_e = build_model(EXP_CFG, seed=2025)
    model_h.to(device)
    model_structural.to(device)
    keys_h = set(model_h.state_dict())
    keys_e = set(model_structural.state_dict())
    copied = copy_shared_weights(model_h, model_structural)
    head_h = model_h.heads[1]
    head_e = model_structural.heads[1]
    checker.check(
        '3b historical H head keeps structural_direction False',
        isinstance(head_h, GeomDirectionHead)
        and not getattr(head_h, 'structural_direction', True)
        and keys_h == keys_e,
        f'keys_equal={keys_h == keys_e} copied={copied}')

    # Prepare shared artificial features [base] + 12 direct block features.
    torch.manual_seed(1234)
    batch = 2
    layer_features = [
        torch.randn(batch, 384, 28, 28, device=device, requires_grad=True)
        for _ in range(MULTI_PROJECTION_DEPTH)
    ]
    features = [torch.zeros(batch, 384, 28, 28, device=device)] + layer_features

    # 4. Z and R shapes.
    z = head_e._project_concat(head_e._layer_features(features))
    r = _build_structural_features(z)
    checker.check(
        '4 Z and R are [B,384,28,28]',
        tuple(z.shape) == (batch, 384, 28, 28)
        and tuple(r.shape) == (batch, 384, 28, 28)
        and torch.isfinite(z).all() and torch.isfinite(r).all(),
        f'Z={tuple(z.shape)} R={tuple(r.shape)}')

    # 5. Final auxiliary output shape and negative direction retention.
    pred_e = head_e.decode(features)
    head_h.requires_grad_(False)
    with torch.no_grad():
        pred_h = head_h.decode(features)
    checker.check(
        '5 final output [B,44,112,112]',
        tuple(pred_e.shape) == (batch, 44, 112, 112)
        and tuple(pred_h.shape) == (batch, 44, 112, 112),
        f'out={tuple(pred_e.shape)}')

    # 6. Same weights: position output matches H.
    pos_diff = float((pred_e[:, :11] - pred_h[:, :11]).abs().max().item())
    checker.check(
        '6 same weights position output matches H',
        pos_diff == 0.0,
        f'max abs {pos_diff:.3e}')

    # 7. Direction input only comes from R (spy + zero-R substitution).
    captured = []
    orig_decode_map = head_e._decode_map

    def _spy_decode_map(x):
        captured.append(x.detach().clone())
        return orig_decode_map(x)

    head_e._decode_map = _spy_decode_map
    head_e.decode(features)
    head_e._decode_map = orig_decode_map
    spy_ok = (len(captured) == 2
              and torch.equal(captured[0], z.detach())
              and torch.equal(captured[1], r.detach()))

    orig_struct = gd_module._build_structural_features
    try:
        gd_module._build_structural_features = lambda t: torch.zeros_like(t)
        pred_zero = head_e.decode(features)
    finally:
        gd_module._build_structural_features = orig_struct
    with torch.no_grad():
        zero_dir = orig_decode_map(torch.zeros_like(z))[:, 11:44]
    zero_ok = (torch.equal(pred_zero[:, :11], pred_e[:, :11])
               and torch.equal(pred_zero[:, 11:44], zero_dir))
    checker.check(
        '7 direction path uses R only, no Z residual',
        spy_ok and zero_ok,
        f'spy_calls={len(captured)} zero_ok={zero_ok}')

    # 8. Direction-only loss backprop reaches all 12 depth projections.
    feats_g = [
        torch.randn(batch, 384, 28, 28, device=device, requires_grad=True)
        for _ in range(MULTI_PROJECTION_DEPTH)
    ]
    features_g = [torch.zeros(batch, 384, 28, 28, device=device)] + feats_g
    pred_g = head_e.decode(features_g)
    dir_pred = torch.stack(
        (pred_g[:, 11:22], pred_g[:, 22:33], pred_g[:, 33:44]), dim=1)
    g_t = torch.rand(batch, 11, 112, 112, device=device)
    d_t = torch.randn(batch, 11, 3, device=device)
    d_t = d_t / d_t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    target_dir = g_t.unsqueeze(1) * d_t.transpose(1, 2).unsqueeze(-1).unsqueeze(-1)
    l_dir = torch.square(dir_pred - target_dir).sum(dim=(1, 3, 4)).mean(dim=1).mean()
    model_structural.zero_grad(set_to_none=True)
    l_dir.backward()
    proj_ok = 0
    proj_detail = []
    for idx, module in enumerate(head_e.depth_projections):
        grad = module.proj.weight.grad
        ok = (grad is not None and torch.isfinite(grad).all()
              and float(grad.abs().sum().item()) > 0.0)
        if ok:
            proj_ok += 1
        else:
            proj_detail.append(idx)
    layer_grads = []
    for idx, feat in enumerate(feats_g):
        grad = feat.grad
        ok = (grad is not None and torch.isfinite(grad).all()
              and float(grad.abs().sum().item()) > 0.0)
        layer_grads.append(ok)
    checker.check(
        '8 L_dir backward gives finite nonzero grads to all 12 projections',
        proj_ok == 12 and all(layer_grads),
        f'projections {proj_ok}/12 layers {sum(layer_grads)}/12'
        + (f' missing {proj_detail}' if proj_detail else ''))

    # 9. Constant feature input is finite forward/backward.
    z_const = torch.full((batch, 384, 28, 28), 3.7, device=device,
                         requires_grad=True)
    r_const = _build_structural_features(z_const)
    const_finite = bool(torch.isfinite(r_const).all().item())
    r_const.square().sum().backward()
    const_grad_ok = (z_const.grad is not None
                     and bool(torch.isfinite(z_const.grad).all().item()))
    head_e.zero_grad(set_to_none=True)
    const_feats = [torch.zeros(batch, 384, 28, 28, device=device)] + [
        torch.full((batch, 384, 28, 28), 2.5, device=device,
                   requires_grad=True)
        for _ in range(MULTI_PROJECTION_DEPTH)]
    const_out = head_e.decode(const_feats)
    checker.check(
        '9 constant features finite forward/backward (no NaN/Inf)',
        const_finite and const_grad_ok
        and bool(torch.isfinite(const_out).all().item()),
        f'finite={const_finite} grad_ok={const_grad_ok}')

    # 10. Positive scaling and spatially shared channel bias invariance.
    torch.manual_seed(77)
    z_base = torch.randn(1, 384, 28, 28, device=device)
    bias = torch.randn(1, 384, 1, 1, device=device) * 10.0
    z_scaled = 3.5 * z_base + bias
    r_base = _build_structural_features(z_base)
    r_scaled = _build_structural_features(z_scaled)
    inv_err = float((r_base - r_scaled).abs().max().item())
    checker.check(
        '10 scale + spatial-shared channel bias approx invariant',
        inv_err < 1e-4,
        f'max abs {inv_err:.3e}')

    # 11. Artificial neighbourhood checks all radii/directions and order.
    z_art = torch.zeros(1, 384, 28, 28, device=device)
    yy = torch.arange(28, device=device).float().view(28, 1)
    xx = torch.arange(28, device=device).float().view(1, 28)
    for channel in range(16):
        z_art[0, channel] = torch.sin((yy + 1.0) * (channel + 1.0) * 0.11) \
            + torch.cos((xx + 2.0) * (channel + 3.0) * 0.07)
    r_art = _build_structural_features(z_art)
    group = z_art[0, :16].float()
    centered_g = group - group.mean(dim=(-2, -1), keepdim=True)
    q_art = centered_g / centered_g.pow(2).sum(
        dim=0, keepdim=True).sqrt().clamp_min(1e-6)
    cy, cx = 5, 5
    hand_err = 0.0
    for r_idx, radius in enumerate((1, 2)):
        for d_idx, (dy, dx) in enumerate(_structural_offsets(radius)):
            ys = _reflect_index(torch.tensor(cy + dy), 28).item()
            xs = _reflect_index(torch.tensor(cx + dx), 28).item()
            expected = (q_art[:, cy, cx] * q_art[:, ys, xs]).sum()
            channel = r_idx * 8 + d_idx  # depth0, group0
            got = r_art[0, channel, cy, cx]
            hand_err = max(hand_err, float((expected - got).abs().item()))
    # Depth0 group1 and depth1 group0 stay zero on this input.
    other_zero = bool(
        r_art[0, 16:32].abs().max().item() == 0.0
        and r_art[0, 32:64].abs().max().item() == 0.0)
    # Compare all channels against explicit-loop reference.
    torch.manual_seed(123)
    z_ref_in = torch.randn(1, 384, 28, 28, device=device)
    r_func = _build_structural_features(z_ref_in)
    r_ref = _reference_structural(z_ref_in)
    ref_err = float((r_func - r_ref).abs().max().item())
    checker.check(
        '11 artificial neighbourhood + full reference order',
        hand_err < 1e-5 and other_zero and ref_err < 1e-5,
        f'hand {hand_err:.3e} ref {ref_err:.3e} other_zero={other_zero}')

    # 12. No circular border contamination.
    x_ref = z_ref_in.detach().float().reshape(1, 12, 2, 16, 28, 28)
    centered_ref = x_ref - x_ref.mean(dim=(-2, -1), keepdim=True)
    q_ref = centered_ref / centered_ref.pow(2).sum(
        dim=3, keepdim=True).sqrt().clamp_min(1e-6)
    q_flat = q_ref.reshape(1, 384, 28, 28)
    # Direction (-1, 0) at radius 1: boundary y=0 must use reflected y=1.
    reflected_y = _reflect_index(
        torch.arange(28, device=device) - 1, 28)
    shifted_reflect = q_flat[:, :, reflected_y, :]
    sim_reflect = (q_flat * shifted_reflect).reshape(
        1, 12, 2, 16, 28, 28).sum(dim=3)  # [1,12,2,28,28]
    rolled = torch.roll(q_flat, shifts=1, dims=2)
    sim_roll = (q_flat * rolled).reshape(
        1, 12, 2, 16, 28, 28).sum(dim=3)
    # Channel layout: depth -> group(2) -> radius(2) -> direction(8).
    channels = [layer * 32 + group_id * 16 + 0 * 8 + 1
                for layer in range(12) for group_id in range(2)]
    func_border = r_func[:, channels, 0, :]  # [1,24,28]
    reflect_border = sim_reflect[:, :, :, 0, :].reshape(1, 24, 28)
    roll_border = sim_roll[:, :, :, 0, :].reshape(1, 24, 28)
    border_reflect_err = float(
        (func_border - reflect_border).abs().max().item())
    border_roll_gap = float(
        (reflect_border - roll_border).abs().max().item())
    checker.check(
        '12 reflection boundary, no circular wrap',
        border_reflect_err < 1e-6 and border_roll_gap > 1e-3,
        f'reflect_err {border_reflect_err:.3e} roll_gap {border_roll_gap:.3e}')

    # 13. B=1 and B=2 head forward/backward with real auxiliary loss.
    loss_fn = LossGeomDirectionMSE(num_keypoints=11)
    b_ok = True
    b_detail = []
    for bsz in (1, 2):
        head_e.zero_grad(set_to_none=True)
        feats_b = [
            torch.randn(bsz, 384, 28, 28, device=device, requires_grad=True)
            for _ in range(MULTI_PROJECTION_DEPTH)
        ]
        features_b = [torch.zeros(bsz, 384, 28, 28, device=device)] + feats_b
        pred_b = head_e.decode(features_b)
        hm_b = torch.rand(bsz, 11, 112, 112, device=device)
        dir_b = torch.randn(bsz, 11, 3, device=device)
        dir_b = dir_b / dir_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        loss_b = loss_fn(pred_b, hm_b, dir_b)
        loss_b.backward()
        grads_ok = all(
            m.proj.weight.grad is not None
            and torch.isfinite(m.proj.weight.grad).all()
            and float(m.proj.weight.grad.abs().sum().item()) > 0.0
            for m in head_e.depth_projections)
        finite = bool(torch.isfinite(loss_b).item())
        b_ok = b_ok and finite and grads_ok
        b_detail.append(f'B={bsz}:loss={float(loss_b.item()):.4f}')
    checker.check(
        '13 B=1 and B=2 head forward/backward',
        b_ok, '; '.join(b_detail))

    # Full model B=1/B=2 training forward/backward with synthetic targets.
    full_b_ok = True
    full_detail = []
    for bsz in (1, 2):
        torch.manual_seed(300 + bsz)
        images = torch.randn(bsz, 3, 448, 448, device=device)
        hm = torch.rand(bsz, 11, 112, 112, device=device)
        direction = torch.randn(bsz, 11, 3, device=device)
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        model_structural.train()
        model_structural.zero_grad(set_to_none=True)
        loss, items = model_structural(
            images, is_train=True, gpu=device, heatmap=hm, direction=direction)
        loss.backward()
        finite = bool(torch.isfinite(loss).item())
        all_grads = all(
            p.grad is None or torch.isfinite(p.grad).all()
            for p in model_structural.parameters())
        proj_grads = all(
            m.proj.weight.grad is not None
            and torch.isfinite(m.proj.weight.grad).all()
            and float(m.proj.weight.grad.abs().sum().item()) > 0.0
            for m in head_e.depth_projections)
        backbone_grad = next(model_structural.backbone.parameters()).grad
        backbone_ok = (backbone_grad is not None
                       and torch.isfinite(backbone_grad).all()
                       and float(backbone_grad.abs().sum().item()) > 0.0)
        keys_ok = all(k in items for k in
                      ('hmap', 'geom_dir', 'geom_pos', 'geom_ori'))
        full_b_ok = full_b_ok and finite and all_grads and proj_grads \
            and backbone_ok and keys_ok
        full_detail.append(f'B={bsz}:loss={float(loss.item()):.3f}')
    checker.check(
        '13b full model B=1/B=2 training forward/backward',
        full_b_ok, '; '.join(full_detail))

    # 14. CUDA BF16 checks (structural transform stays FP32 under autocast).
    if device.type == 'cuda':
        z_bf = torch.randn(1, 384, 28, 28, device=device,
                           dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            r_bf = _build_structural_features(z_bf)
        fp32_ok = (r_bf.dtype == torch.float32
                   and bool(torch.isfinite(r_bf).all().item()))
        r_bf.square().mean().backward()
        bf_helper_ok = (fp32_ok and z_bf.grad is not None
                        and bool(torch.isfinite(z_bf.grad).all().item()))

        images = torch.randn(2, 3, 448, 448, device=device)
        hm = torch.rand(2, 11, 112, 112, device=device)
        direction = torch.randn(2, 11, 3, device=device)
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        model_structural.train()
        model_structural.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss_bf, _ = model_structural(
                images, is_train=True, gpu=device,
                heatmap=hm, direction=direction)
        loss_bf.backward()
        bf_loss_ok = bool(torch.isfinite(loss_bf).item())
        bf_grad_ok = all(
            p.grad is None or torch.isfinite(p.grad).all()
            for p in model_structural.parameters())
        bf_proj_ok = all(
            m.proj.weight.grad is not None
            and torch.isfinite(m.proj.weight.grad).all()
            for m in head_e.depth_projections)
        checker.check(
            '14 CUDA BF16 forward/backward finite; transform FP32',
            bf_helper_ok and bf_loss_ok and bf_grad_ok and bf_proj_ok,
            f'R_dtype={r_bf.dtype} loss={float(loss_bf.item()):.3f}')
    else:
        checker.check('14 CUDA BF16 forward/backward finite; transform FP32',
                      True, 'skipped: no CUDA')

    # 15. Weight save and reload consistency.
    model_structural.eval()
    test_x = torch.randn(1, 3, 448, 448, device=device)
    with torch.no_grad():
        before_save = model_structural(
            test_x, is_train=False, gpu=device)[0].detach().clone()
    with tempfile.TemporaryDirectory() as tmpdir:
        weight_path = os.path.join(tmpdir, 'weights.pth')
        torch.save(model_structural.state_dict(), weight_path)
        model_reload, _ = build_model(EXP_CFG, seed=999)
        state = torch.load(weight_path, map_location='cpu', weights_only=True)
        model_reload.load_state_dict(state, strict=True)
        model_reload.to(device).eval()
        with torch.no_grad():
            after_reload = model_reload(
                test_x, is_train=False, gpu=device)[0]
    reload_err = float((before_save - after_reload).abs().max().item())
    checker.check(
        '15 weight save/reload consistency',
        reload_err == 0.0,
        f'max abs {reload_err:.3e}')

    # 16. Strip training-only heads: inference output unchanged and matches H.
    model_h.eval()
    with torch.no_grad():
        out_h = model_h(test_x, is_train=False, gpu=device)[0]
    model_reload.eval()
    with torch.no_grad():
        before_strip = model_reload(
            test_x, is_train=False, gpu=device)[0].detach().clone()
    stripped = model_reload.strip_training_only_heads()
    with torch.no_grad():
        after_strip = stripped(test_x, is_train=False, gpu=device)[0]
    strip_err = float((before_strip - after_strip).abs().max().item())
    h_eval_err = float((after_strip - out_h).abs().max().item())
    expected_stripped_keys = {
        k for k in model_h.state_dict() if not k.startswith('heads.1.')}
    keys_match = set(stripped.state_dict()) == expected_stripped_keys
    checker.check(
        '16 remove training-only heads keeps inference output',
        strip_err == 0.0 and h_eval_err == 0.0 and keys_match,
        f'strip {strip_err:.3e} vs_H {h_eval_err:.3e} keys={keys_match}')

    # 17. Params and FLOPs.
    counts_e = parameter_counts(model_structural)
    counts_h = parameter_counts(model_h)
    flops_e = count_flops(model_structural, cfg_built_e, device)
    flops_h = count_flops(model_h, cfg_built_h, device)
    checker.check(
        '17 training/inference params and FLOPs match expectation',
        counts_e['params_training_total'] == H_TRAIN
        and counts_e['params_inference_total'] == H_INFER
        and counts_e['params_training_only'] == H_TRAIN_ONLY
        and counts_h['params_training_total'] == H_TRAIN
        and flops_e == H_FLOPS and flops_h == H_FLOPS,
        f"train {counts_e['params_training_total']} "
        f"infer {counts_e['params_inference_total']} "
        f"train_only {counts_e['params_training_only']} "
        f"flops {flops_e}")

    summary = {
        'passed': sum(1 for r in checker.results if r['pass']),
        'total': len(checker.results),
        'device': str(device),
        'params_training_total': counts_e['params_training_total'],
        'params_inference_total': counts_e['params_inference_total'],
        'params_training_only': counts_e['params_training_only'],
        'flops': flops_e,
        'results': checker.results,
    }
    print(f"{summary['passed']}/{summary['total']} passed")
    out = args.json or os.path.join(
        ROOT, 'results/diagnostics/midgeom_structural_verify/summary.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(summary, handle, indent=2)
    if summary['passed'] != summary['total']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
