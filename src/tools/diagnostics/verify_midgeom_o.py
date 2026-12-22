"""No-training verification for MiDGeom-O (global outer-product direction loss).

Uses only synthetic tensors and repository config/asset files; never reads
/opt/data/private/SPEED+ images, masks, style or label files, and never runs
training or official tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

import _init_paths
from config import cfg, update_config
from nets import build_spnv2
from nets.heads.geom_direction import GeomDirectionHead
from nets.loss import LOSSES, build_loss
from nets.loss.middle_geometry_loss import (
    LossGeomDirectionGlobalMSE,
    LossGeomDirectionMSE,
    LossGeomDirectionWeightedMSE,
)
from utils.cost import parameter_counts
from tools import export_tensorboard

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_cfg(path, opts=()):
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=_abs(path), opts=list(opts)))
    return c


def flatten_cfg(node, prefix=''):
    out = {}
    is_cfg = hasattr(node, 'keys')
    if is_cfg:
        for key in node.keys():
            value = node[key]
            name = f'{prefix}.{key}' if prefix else key
            if hasattr(value, 'keys') or isinstance(value, dict):
                out.update(flatten_cfg(value, name))
            else:
                out[name] = value
    return out


def build_model(path, seed=2025, pretrained=False):
    c = load_cfg(path)
    c.defrost()
    if not pretrained:
        c.MODEL.BACKBONE.PRETRAINED = None
    c.freeze()
    torch.manual_seed(seed)
    np.random.seed(seed)
    return build_spnv2(c), c


def _pack_pred(pos, direction_vectors):
    """Pack [B,K,H,W] pos and [B,K,3] vectors into the 4K channel layout."""
    # V_i(p) = G_i(p) * v_i so that p_i = sum_xy(G_i V_i) / E_i == v_i.
    g = pos
    v = direction_vectors  # [B, K, 3]
    x = g * v[:, :, 0, None, None]
    y = g * v[:, :, 1, None, None]
    z = g * v[:, :, 2, None, None]
    return torch.cat([g, x, y, z], dim=1)


def _manual_sample_loop(dir_pred, g, d, eps=1e-6):
    """Independent per-sample, per-keypoint loop reference for L_global."""
    v = dir_pred.transpose(1, 2).double()  # [B,K,3,H,W]
    g64 = g.double()
    d64 = d.double()
    vals = []
    for b in range(g.shape[0]):
        c_sum = torch.zeros(3, 3, dtype=torch.float64)
        s_sum = 0.0
        k = 0
        for i in range(g.shape[1]):
            e = (g64[b, i] ** 2).sum()
            if e > eps:
                m = 1.0
                k += 1
            else:
                m = 0.0
            p = (g64[b, i].unsqueeze(0) * v[b, i]).sum(dim=(1, 2)) \
                / torch.clamp(e, min=eps)
            c_sum = c_sum + m * torch.outer(p - d64[b, i], d64[b, i])
            s_sum = s_sum + m * e.item()
        n = max(k, 1)
        c = c_sum / n
        s = s_sum / n
        vals.append(s * (c ** 2).sum())
    return torch.stack(vals).mean(), vals


def build_checks():
    results = {'checks': {}, 'tolerances': {}}
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)

    paths = {
        'O': 'configs/active/zznet-S-midgeom-o.yaml',
        'H': 'configs/active/zznet-S-midgeom-h.yaml',
        'base': 'configs/active/zznet-S-baseline.yaml',
        'C': 'configs/active/zznet-S-midgeom-c.yaml',
    }
    conf = {k: load_cfg(p) for k, p in paths.items()}
    flat = {k: flatten_cfg(v) for k, v in conf.items()}

    # ------------------------------------------------------------------
    # 1. Config fairness and gaussian_target_global restrictions
    # ------------------------------------------------------------------
    diff_oh = sorted(k for k in set(flat['O']) | set(flat['H'])
                     if flat['O'].get(k) != flat['H'].get(k))
    expected_diff = ['EXP_NAME', 'MIDDLE_SUPERVISION.DIRECTION_LOSS']
    o = conf['O']
    recipe_ok = (
        o.EXP_NAME == 'zznet-S_baseline_v2_midgeom_o_261222_seed2025'
        and o.SEED == 2025 and o.AUTO_RESUME is False
        and o.MODE == 'research'
        and o.TRAIN.END_EPOCH == 30 and o.TRAIN.IMAGES_PER_GPU == 32
        and list(o.DATASET.INPUT_SIZE) == [448, 448]
        and o.TRAIN.OPTIMIZER == 'AdamW' and o.TRAIN.LR == 1.0e-3
        and o.TRAIN.WD == 1.0e-4 and o.TRAIN.ADAM_EPS == 1.0e-4
        and o.TRAIN.SCHEDULER == 'cosine' and o.TRAIN.WARMUP_EPOCHS == 1
        and o.TRAIN.CLIP_GRAD_NORM == 1.0
        and o.TRAIN.AMP_DTYPE == 'bf16'
        and o.TRAIN.VALID_FREQ == 5 and o.TRAIN.VALID_FRACTION == 0.1
        and o.MODEL.BACKBONE.NAME == 'vitpose_vits16'
        and o.MODEL.BACKBONE.PRETRAINED.endswith(
            'deit3_small_patch16_224_in22k_ft_in1k.pth')
        and o.MODEL.HEAD.NAMES == ['heatmap', 'geom_dir']
        and o.MODEL.HEAD.LOSS_HEADS == ['heatmap', 'geom_dir']
        and list(o.MODEL.HEAD.LOSS_FACTORS) == [1.0, 0.1]
        and o.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP is True
        and o.AUGMENT.DEEPAUGMENT.SHIFT_ONLY is False
        and o.LOCAL_EXPOSURE.ENABLE is True
        and o.LOCAL_EXPOSURE.REGION == 'surface'
        and o.CONSISTENCY.ENABLE is False and o.DISTILL.ENABLE is False
        and o.MIDDLE_SUPERVISION.ENABLE is True
        and o.MIDDLE_SUPERVISION.MODE == 'multi_layer_projection'
        and list(o.MIDDLE_SUPERVISION.BLOCK_INDICES) == list(range(12))
        and o.MIDDLE_SUPERVISION.DIRECTION_FRAME == 'camera'
        and o.MIDDLE_SUPERVISION.DIRECTION_LOSS == 'gaussian_target_global'
        and o.MIDDLE_SUPERVISION.GRAD_PROJECTION is False
        and o.TEST.POSE_PROTOCOL == 'spnv3'
        and o.TEST.HEAD == ['heatmap']
        and o.TEST.PNP_RANSAC is False
        and o.DATASET.ROI.VAL_K == 1.2
        and o.DATASET.ROI.BOX_SOURCE == 'keypoints'
        and o.DATASET.UDP is True
        and o.DATASET.NUM_KEYPOINTS == 11
    )
    rejected = {}
    bad_cases = (
        ('wrong_frame', paths['O'],
         ['MIDDLE_SUPERVISION.DIRECTION_FRAME', 'viewpoint']),
        ('wrong_mode', paths['O'],
         ['MIDDLE_SUPERVISION.MODE', 'deepest_projection',
          'MIDDLE_SUPERVISION.BLOCK_INDICES', '[11]']),
        ('disabled', paths['O'], ['MIDDLE_SUPERVISION.ENABLE', 'False']),
        ('baseline', paths['base'],
         ['MIDDLE_SUPERVISION.DIRECTION_LOSS', 'gaussian_target_global']),
    )
    for label, base_path, opts in bad_cases:
        try:
            load_cfg(base_path, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    defaults_ok = (conf['H'].MIDDLE_SUPERVISION.DIRECTION_LOSS
                   == 'gaussian_target'
                   and conf['C'].MIDDLE_SUPERVISION.DIRECTION_LOSS
                   == 'spatially_weighted'
                   and conf['base'].MIDDLE_SUPERVISION.DIRECTION_LOSS
                   == 'gaussian_target')
    record('config_O_minimal_diff_and_global_loss_restricted',
           diff_oh == expected_diff and recipe_ok and defaults_ok
           and all(rejected.values()),
           {'O_vs_H_diff': diff_oh, 'recipe_ok': bool(recipe_ok),
            'historical_defaults_ok': bool(defaults_ok),
            'rejected': rejected})

    # ------------------------------------------------------------------
    # 2. Registry mapping, last_components forwarding, locked coefficients
    # ------------------------------------------------------------------
    registry_ok = (
        LOSSES.get('geom_dir_global_mse') is LossGeomDirectionGlobalMSE
        and LOSSES.get('geom_dir_mse') is LossGeomDirectionMSE
        and LOSSES.get('geom_dir_weighted_mse') is LossGeomDirectionWeightedMSE
        and isinstance(build_loss('geom_dir_global_mse', num_keypoints=11),
                       LossGeomDirectionGlobalMSE)
    )
    loss_default = LossGeomDirectionGlobalMSE(num_keypoints=11)
    coeff_ok = (loss_default.global_mix == 0.2
                and loss_default.eps == 1e-6
                and abs(0.8 + 0.2 - 1.0) < 1e-12)

    # Tiny real head with 12 projections; check forwarding of all new keys.
    torch.manual_seed(11)
    tiny = GeomDirectionHead(
        384, 2, mid_channels=8, feature_index=1,
        loss_name='geom_dir_global_mse',
        supervision_mode='multi_layer_projection',
        block_indices=list(range(12)), seed=7)
    feats = [torch.zeros(2, 384, 2, 2)] + [
        torch.randn(2, 384, 2, 2, generator=torch.Generator().manual_seed(i))
        for i in range(12)]
    g_tiny = torch.rand(2, 2, 8, 8)
    d_tiny = torch.randn(2, 2, 3)
    d_tiny = d_tiny / d_tiny.norm(dim=-1, keepdim=True)
    h_loss, h_items = tiny(feats, heatmap=g_tiny, direction=d_tiny)
    required = {'geom_dir', 'geom_pos', 'geom_ori', 'geom_global',
                'geom_global_weighted', 'geom_ori_mixed', 'geom_net_delta'}
    items_ok = required <= set(h_items)
    forward_ok = (
        items_ok
        and torch.isfinite(h_loss).all()
        and abs(float(h_items['geom_global_weighted'])
                - 0.01 * float(h_items['geom_global']))
        <= 1e-6 * max(1.0, abs(0.01 * float(h_items['geom_global'])))
        and abs(float(h_items['geom_net_delta'])
                - 0.01 * (float(h_items['geom_global'])
                          - float(h_items['geom_ori'])))
        <= 1e-6 * max(1.0, abs(0.01 * float(h_items['geom_global'])))
        and abs(float(h_items['geom_dir'])
                - 0.5 * (float(h_items['geom_pos'])
                         + 0.8 * float(h_items['geom_ori'])
                         + 0.2 * float(h_items['geom_global'])))
        <= 1e-4 * max(1.0, abs(float(h_items['geom_dir'])))
        and abs(float(h_items['geom_dir'])
                - 0.5 * (float(h_items['geom_pos'])
                         + float(h_items['geom_ori_mixed'])))
        <= 1e-5 * max(1.0, abs(float(h_items['geom_dir'])))
    )
    record('registry_head_mapping_last_components_and_locked_mix',
           registry_ok and coeff_ok and forward_ok,
           {'registry_ok': bool(registry_ok),
            'global_mix': loss_default.global_mix,
            'eps': loss_default.eps,
            'forward_keys': sorted(h_items.keys()),
            'items_ok': bool(items_ok)})

    # ------------------------------------------------------------------
    # 3. Exact target, degenerate/zero/partial support, finite grads
    # ------------------------------------------------------------------
    B, K, H, W = 3, 11, 8, 8
    g = torch.zeros(B, K, H, W)
    d = torch.randn(B, K, 3, generator=torch.Generator().manual_seed(21))
    d = d / d.norm(dim=-1, keepdim=True)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    # Sample 0: 3 valid keypoints, kp1 truncated at the border.
    g[0, 0] = torch.exp(-((xx - 1.0) ** 2 + (yy - 1.0) ** 2) / 2.0)
    g[0, 1] = torch.exp(-((xx - 0.0) ** 2 + (yy - 2.0) ** 2) / 2.0) * 0.7
    g[0, 1][xx > 2] = 0.0
    g[0, 2] = torch.exp(-((xx - 5.0) ** 2 + (yy - 4.0) ** 2) / 2.0)
    # Sample 1: all zero support (k = 0).
    # Sample 2: all 11 keypoints valid.
    for i in range(K):
        cx, cy = float(i % W), float((2 * i) % H)
        g[2, i] = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 2.0)
    # Slightly non-Gaussian random support to keep it general.
    g[2, 4] += 0.05 * torch.rand(H, W, generator=torch.Generator().manual_seed(22))

    loss_fn = LossGeomDirectionGlobalMSE(num_keypoints=K)
    v_exact = g.unsqueeze(1) * d.transpose(1, 2).unsqueeze(-1).unsqueeze(-1)
    # Build pred in channel layout [pos K, x K, y K, z K].
    pos = g.clone()
    dir_channels = torch.cat(
        [v_exact[:, c] for c in range(3)], dim=1)
    pred = torch.cat([pos, dir_channels], dim=1)
    pred.requires_grad_(True)
    loss_exact = loss_fn(pred, g, d)
    comps_exact = {k: float(v) for k, v in loss_fn.last_components.items()}
    loss_exact.backward()
    exact_ok = (
        abs(comps_exact['geom_ori']) < 1e-10
        and abs(comps_exact['geom_global']) < 1e-10
        and abs(float(loss_exact.detach())) < 1e-10
        and bool(torch.isfinite(pred.grad).all())
    )

    # Nonzero errors with partial / zero / mixed supports -> finite loss/grad.
    torch.manual_seed(31)
    noise = 0.1 * torch.randn(B, 3 * K, H, W)
    pred2 = torch.cat([pos, dir_channels + noise], dim=1)
    pred2.requires_grad_(True)
    loss2 = loss_fn(pred2, g, d)
    loss2.backward()
    comps2 = {k: float(v) for k, v in loss_fn.last_components.items()}
    # Manual loop reference on the same tensors.
    pos_pred, dir_pred = (
        pred2.detach()[:, :K],
        torch.stack((pred2.detach()[:, K:2 * K], pred2.detach()[:, 2 * K:3 * K],
                     pred2.detach()[:, 3 * K:4 * K]), dim=1))
    loop_val, loop_samples = _manual_sample_loop(dir_pred, g, d)
    vec_val = loss_fn._global_term(dir_pred, g, d)
    e = (g.double() ** 2).sum(dim=(2, 3))
    counts = (e > 1e-6).sum(dim=1).tolist()
    vec_loop_err = abs(float(vec_val.double()) - float(loop_val))
    degenerate_ok = (
        bool(torch.isfinite(loss2.detach()))
        and bool(torch.isfinite(pred2.grad).all())
        and all(np.isfinite(list(comps2.values())))
        and counts == [3, 0, 11]
        and abs(loop_samples[1].item()) == 0.0
        and vec_loop_err <= 1e-5 * max(1.0, abs(float(loop_val)))
    )
    results['tolerances']['degenerate_support'] = {
        'valid_counts_per_sample': counts,
        'vec_vs_loop_abs_err': vec_loop_err,
        'zero_support_sample_global': float(loop_samples[1]),
    }
    record('exact_target_zero_and_partial_zero_support_finite_grads',
           exact_ok and degenerate_ok,
           {'exact_components': comps_exact,
            'nonzero_components': comps2,
            'valid_counts': counts,
            'vec_vs_loop_abs_err': vec_loop_err})

    # ------------------------------------------------------------------
    # 4. Hand outer product, vectorized vs per-sample loop, channel layout
    # ------------------------------------------------------------------
    # B=2, K=11, single keypoint (index 3) single-axis (z) error in sample 0.
    B2, K2, H2, W2 = 2, 11, 4, 4
    torch.manual_seed(41)
    g2 = torch.rand(B2, K2, H2, W2)
    # Make energy differ per keypoint to exercise s and m.
    scales = torch.linspace(0.5, 1.5, K2)
    g2 = g2 * scales.view(1, K2, 1, 1)
    d2 = torch.randn(B2, K2, 3, generator=torch.Generator().manual_seed(42))
    d2 = d2 / d2.norm(dim=-1, keepdim=True)
    p_vec = d2.clone()
    delta = 0.25
    p_vec[0, 3, 2] += delta  # single keypoint, z axis only
    p_vec[1, 7, 1] -= 0.4 * delta
    pred4 = _pack_pred(g2, p_vec)
    pos_pred4, dir_pred4 = (
        pred4[:, :K2],
        torch.stack((pred4[:, K2:2 * K2], pred4[:, 2 * K2:3 * K2],
                     pred4[:, 3 * K2:4 * K2]), dim=1))
    lf4 = LossGeomDirectionGlobalMSE(num_keypoints=K2)
    vec4 = lf4._global_term(dir_pred4, g2, d2)
    loop4, samples4 = _manual_sample_loop(dir_pred4, g2, d2)
    # Hand calculation for sample 0: C = (E3>eps)*(delta e_z) d_3^T / n,
    # but m is per keypoint; all K points valid here so n = K.
    e2 = (g2.double() ** 2).sum(dim=(2, 3))
    n0 = float((e2[0] > 1e-6).sum())
    c_hand = torch.outer(torch.tensor([0.0, 0.0, delta], dtype=torch.float64),
                         d2[0, 3].double()) / n0
    s_hand = e2[0].sum() / n0
    val_hand0 = s_hand * (c_hand ** 2).sum()
    val_hand = 0.5 * (val_hand0 + samples4[1])
    hand_err = abs(float(vec4) - float(val_hand))
    # Channel interleave check: verify the [x K, y K, z K] layout maps each
    # component to the expected channel (no 44 -> 11x4 reshape mixing).
    channel_ok = (
        abs(hand_err) <= 1e-5 * max(1.0, abs(float(val_hand)))
        and abs(float(vec4.double()) - float(loop4)) <= 1e-5
        and torch.allclose(dir_pred4[:, 0, 3],
                           g2[:, 3] * p_vec[:, 3, 0, None, None], atol=1e-6)
        and torch.allclose(dir_pred4[:, 1, 3],
                           g2[:, 3] * p_vec[:, 3, 1, None, None], atol=1e-6)
        and torch.allclose(dir_pred4[:, 2, 3],
                           g2[:, 3] * p_vec[:, 3, 2, None, None], atol=1e-6)
        and torch.allclose(dir_pred4[:, 1, 7],
                           g2[:, 7] * p_vec[:, 7, 1, None, None], atol=1e-6)
    )
    # Hand outer product with a single valid keypoint (others zero support).
    g_one = torch.zeros(1, K2, H2, W2)
    g_one[0, 5] = torch.rand(H2, W2, generator=torch.Generator().manual_seed(43)) + 0.2
    d_one = torch.zeros(1, K2, 3)
    d_one[0, 5] = torch.tensor([1.0, 0.0, 0.0])
    p_one = d_one.clone()
    p_one[0, 5, 1] = 0.3  # single point, single y error
    pred_one = _pack_pred(g_one, p_one)
    _, dir_one = (
        pred_one[:, :K2],
        torch.stack((pred_one[:, K2:2 * K2], pred_one[:, 2 * K2:3 * K2],
                     pred_one[:, 3 * K2:4 * K2]), dim=1))
    l_one = lf4._global_term(dir_one, g_one, d_one)
    e_one = (g_one.double() ** 2).sum().item()
    # C = outer([0, 0.3, 0], [1, 0, 0]) (n=1) -> ||C||_F^2 = 0.09
    expected_one = e_one * 0.09
    single_err = abs(float(l_one) - expected_one)
    results['tolerances']['hand_outer_product'] = {
        'sample0_hand': float(val_hand),
        'vectorized': float(vec4),
        'per_sample_loop': float(loop4),
        'max_abs_err': hand_err,
        'single_valid_expected': expected_one,
        'single_valid_actual': float(l_one),
        'single_abs_err': single_err,
    }
    record('hand_outer_product_vectorized_vs_loop_and_channel_layout',
           channel_ok and single_err <= 1e-6 * max(1.0, expected_one),
           results['tolerances']['hand_outer_product'])

    # ------------------------------------------------------------------
    # 5. Cancellation: L_global = 0 while L_dir > 0
    # ------------------------------------------------------------------
    g_can = torch.ones(1, K2, H2, W2)
    d_can = torch.zeros(1, K2, 3)
    d_can[0, 0] = torch.tensor([1.0, 0.0, 0.0])
    d_can[0, 1] = torch.tensor([1.0, 0.0, 0.0])
    p_can = d_can.clone()
    p_can[0, 0, 1] = 0.5
    p_can[0, 1, 1] = -0.5
    # All other keypoints have zero support, so only two valid terms cancel.
    g_can[:, 2:] = 0.0
    pred_can = _pack_pred(g_can, p_can)
    pos_can, dir_can = (
        pred_can[:, :K2],
        torch.stack((pred_can[:, K2:2 * K2], pred_can[:, 2 * K2:3 * K2],
                     pred_can[:, 3 * K2:4 * K2]), dim=1))
    lf_can = LossGeomDirectionGlobalMSE(num_keypoints=K2)
    loss_can = lf_can(pred_can, g_can, d_can)
    comp_can = {k: float(v) for k, v in lf_can.last_components.items()}
    can_ok = (
        abs(comp_can['geom_global']) < 1e-10
        and comp_can['geom_ori'] > 1e-4
        and abs(float(loss_can.detach())
                - 0.5 * (comp_can['geom_pos']
                         + 0.8 * comp_can['geom_ori'])) < 1e-6
    )
    record('cancellation_global_zero_while_dir_positive',
           can_ok,
           {'components': comp_can,
            'interpretation': 'L_global is not a full SO(3)/rigid rotation '
                              'constraint or rotation geodesic residual'})

    # ------------------------------------------------------------------
    # 6. Mix=0 fallback to H loss/gradient; FP32/autocast/no-detach
    # ------------------------------------------------------------------
    torch.manual_seed(51)
    pred_r = torch.randn(2, 4 * K, H, W, requires_grad=True)
    g_r = torch.rand(2, K, H, W)
    d_r = torch.randn(2, K, 3)
    d_r = d_r / d_r.norm(dim=-1, keepdim=True)
    pred_ref = pred_r.detach().clone().requires_grad_(True)
    l_h = LossGeomDirectionMSE(num_keypoints=K)(pred_ref, g_r, d_r)
    l_h.backward()
    l_o0 = LossGeomDirectionGlobalMSE(num_keypoints=K, global_mix=0.0)(
        pred_r, g_r, d_r)
    l_o0.backward()
    grad_diff = float((pred_r.grad - pred_ref.grad).abs().max())
    fallback_ok = (
        abs(float(l_o0.detach()) - float(l_h.detach()))
        <= 1e-6 * max(1.0, abs(float(l_h.detach())))
        and grad_diff <= 1e-6
    )

    # BF16 autocast: new term computes in FP32, grad remains finite/nonzero.
    torch.manual_seed(52)
    pred_bf = torch.randn(2, 4 * K, H, W, requires_grad=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        lf_bf = LossGeomDirectionGlobalMSE(num_keypoints=K)
        loss_bf = lf_bf(pred_bf, g_r, d_r)
    # After autocast exits, last_components were detached inside autocast;
    # compute _global_term directly to check dtype/flow.
    dir_bf = torch.stack((pred_bf[:, K:2 * K], pred_bf[:, 2 * K:3 * K],
                          pred_bf[:, 3 * K:4 * K]), dim=1).detach().requires_grad_(True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        val_bf = lf_bf._global_term(dir_bf, g_r, d_r)
    val_bf.backward()
    fp32_ok = (
        val_bf.dtype == torch.float32
        and bool(torch.isfinite(val_bf.detach()))
        and dir_bf.grad is not None
        and bool(torch.isfinite(dir_bf.grad).all())
        and float(dir_bf.grad.abs().max()) > 0
    )
    loss_bf.backward()
    bf32_ok = (
        bool(torch.isfinite(loss_bf.detach()))
        and bool(torch.isfinite(pred_bf.grad).all())
        and all(np.isfinite(float(v)) for v in lf_bf.last_components.values())
    )
    record('mix_zero_fallback_and_fp32_autocast_no_detach',
           fallback_ok and fp32_ok and bf32_ok,
           {'loss_diff': abs(float(l_o0.detach()) - float(l_h.detach())),
            'grad_max_abs_diff': grad_diff,
            'global_term_dtype': str(val_bf.dtype),
            'global_term_grad_nonzero': bool(float(dir_bf.grad.abs().max()) > 0)})

    # ------------------------------------------------------------------
    # 7. No new parameters, same model structure, static eval path
    # ------------------------------------------------------------------
    model_o, cfg_o = build_model(paths['O'], seed=2025)
    model_h, _ = build_model(paths['H'], seed=2025)
    counts_o = parameter_counts(model_o)
    counts_h = parameter_counts(model_h)
    head_loss_o = model_o.heads[1].loss
    head_loss_h = model_h.heads[1].loss
    sd_o = {k: tuple(v.shape) for k, v in model_o.state_dict().items()}
    sd_h = {k: tuple(v.shape) for k, v in model_h.state_dict().items()}
    model_o.eval()
    backbone_o = model_o.backbone
    eval_static_ok = (
        isinstance(head_loss_o, LossGeomDirectionGlobalMSE)
        and isinstance(head_loss_h, LossGeomDirectionMSE)
        and head_loss_o.global_mix == 0.2
        and getattr(model_o.heads[1], 'training_only', False) is True
        and backbone_o._aux_handle is None
        and backbone_o._aux_handles == []
        and len(model_o.heads) == 2
        and cfg_o.TEST.HEAD == ['heatmap']
    )
    # Static source check: eval branch skips training_only heads; hooks are
    # removed on eval (no aux hook/projection/head execution source path).
    build_src = open(_abs('src/nets/build.py'), encoding='utf-8').read()
    vit_src = open(_abs('src/nets/backbones/vitpose.py'), encoding='utf-8').read()
    source_ok = (
        "if getattr(head, 'training_only', False):" in build_src
        and 'self._sync_aux_hook(mode)' in vit_src
        and 'use_aux = ((self._aux_layer is not None or bool(self._aux_layers))' in vit_src
        and 'and self.training)' in vit_src
    )
    params_ok = (
        counts_o['params_training_total'] == 23927991
        and counts_o['params_inference_total'] == 22725003
        and counts_o['params_training_total']
        == counts_h['params_training_total']
        and counts_o['params_inference_total']
        == counts_h['params_inference_total']
        and sd_o == sd_h
    )
    record('no_new_params_model_structure_and_static_eval_path',
           eval_static_ok and source_ok and params_ok,
           {'O_training_params': counts_o['params_training_total'],
            'O_inference_params': counts_o['params_inference_total'],
            'H_training_params': counts_h['params_training_total'],
            'H_inference_params': counts_h['params_inference_total'],
            'state_dict_shapes_equal': sd_o == sd_h,
            'eval_static_ok': bool(eval_static_ok),
            'source_ok': bool(source_ok),
            'eval_heatmap_equivalence_tested': False})

    # ------------------------------------------------------------------
    # 8. TensorBoard key synchronization and log summary parsing
    # ------------------------------------------------------------------
    from train import TB_KEY_TAGS
    new_tags = {'train/geom_global', 'train/geom_global_weighted',
                'train/geom_ori_mixed', 'train/geom_net_delta'}
    tags_ok = (
        new_tags <= TB_KEY_TAGS
        and new_tags <= export_tensorboard.KEY_TAGS
        and {'train/geom_dir', 'train/geom_pos', 'train/geom_ori'}
        <= TB_KEY_TAGS & export_tensorboard.KEY_TAGS
    )
    # Synthetic log line -> parser captures epoch-level geom_* summaries.
    summary_line = (
        '2026/12/22 00:00:00 Epoch 01/30 train summary | batches 1498 | '
        '545.8 ms/batch | hmap 1.07e+01 | geom_dir 1.17e+01 | '
        'geom_pos 1.20e+01 | geom_ori 1.14e+01 | geom_global 2.30e+00 | '
        'geom_global_weighted 2.30e-02 | geom_ori_mixed 9.58e+00 | '
        'geom_net_delta -9.10e-02\n')
    val_line = (
        '2026/12/22 00:00:01 Validation 1/30 summary | heat_eR 3.00 deg | '
        'final_pose 0.1100\n')
    with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False) as fh:
        fh.write(summary_line)
        fh.write(val_line)
        tmp_log = fh.name
    try:
        rows = export_tensorboard.parse_log(tmp_log)
    finally:
        os.unlink(tmp_log)
    parse_ok = (
        len(rows) == 1
        and abs(rows[0].get('train_geom_global', -1.0) - 2.30) < 1e-6
        and abs(rows[0].get('train_geom_global_weighted', -1.0) - 2.30e-2) < 1e-7
        and abs(rows[0].get('train_geom_ori_mixed', -1.0) - 9.58) < 1e-6
        and abs(rows[0].get('train_geom_net_delta', 1.0) + 9.10e-2) < 1e-6
    )
    record('tensorboard_key_tags_and_epoch_log_summary_sync',
           tags_ok and parse_ok,
           {'new_tags_in_train_and_export': bool(tags_ok),
            'parsed_geom_fields': {k: v for k, v in rows[0].items()
                                   if k.startswith('train_geom')}
            if rows else {}})

    # ------------------------------------------------------------------
    # 9. Trainer aggregates new loss terms across batches and epoch log
    # ------------------------------------------------------------------
    import logging
    import torch.nn as nn
    from engine import trainer as trainer_module

    class _TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.tensor(1.0))
            self.step = 0

        def forward(self, images, is_train=True, gpu=None, **targets):
            self.step += 1
            loss = self.p.square()
            # Deliberately different values per batch: average must be used,
            # not the last batch.
            items = {'hmap': self.p.detach(),
                     'geom_dir': torch.tensor(float(self.step) + 10.0),
                     'geom_pos': torch.tensor(1.0),
                     'geom_ori': torch.tensor(2.0),
                     'geom_global': torch.tensor(float(self.step)),
                     'geom_global_weighted': torch.tensor(0.01 * self.step),
                     'geom_ori_mixed': torch.tensor(0.8 * 2.0 + 0.2 * self.step),
                     'geom_net_delta': torch.tensor(0.01 * (self.step - 2.0))}
            return loss, items

    class _Loader:
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

        def __iter__(self):
            for _ in range(self.n):
                yield torch.randn(2, 3, 4, 4), {}

    tcfg = load_cfg(paths['O'], [
        'FP16', 'False', 'CUDA', 'False', 'TRAIN.WARMUP_EPOCHS', '0',
        'TRAIN.SCHEDULER', 'step', 'TRAIN.END_EPOCH', '1', 'VERBOSE', 'False',
    ])
    tmodel = _TinyModel()
    opt = torch.optim.AdamW(tmodel.parameters(), lr=1e-3)
    logs = []

    class _H(logging.Handler):
        def emit(self, record):
            logs.append(record.getMessage())

    captured = []
    orig_summary = trainer_module.ProgressMeter.display_summary

    def _summary(self):
        captured.append([m.name for m in self.meters if m.name])
        return orig_summary(self)

    trainer_module.ProgressMeter.display_summary = _summary
    try:
        stats, _ = trainer_module.do_train(
            0, tcfg, tmodel, _Loader(2), opt, device=torch.device('cpu'),
            scaler=None, rank=0)
    finally:
        trainer_module.ProgressMeter.display_summary = orig_summary
    names = captured[0] if captured else []
    trainer_ok = (
        abs(stats.get('geom_global', -1.0) - 1.5) < 1e-6
        and abs(stats.get('geom_global_weighted', -1.0) - 0.015) < 1e-6
        and abs(stats.get('geom_ori_mixed', -1.0) - (1.6 + 0.3)) < 1e-5
        and abs(stats.get('geom_net_delta', 9.0) - (-0.005)) < 1e-6
        and len(captured) == 1
        and {'geom_global', 'geom_global_weighted',
             'geom_ori_mixed', 'geom_net_delta'} <= set(names)
    )
    record('trainer_epoch_average_and_log_summary_cover_new_terms',
           trainer_ok,
           {'stats': {k: float(v) for k, v in stats.items()
                      if k.startswith('geom_')},
            'summary_meter_names': names})

    results['all_passed'] = bool(ok)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', default=None,
                        help='optional path to write the JSON summary')
    args = parser.parse_args()
    out = build_checks()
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
