"""No-training verification for Joint-Q (LossHeatmapJointQ / mse_joint_q).

Uses only artificial tensors, repository config files and repository helpers
(HeatmapGenerator, normalized_to_heatmap).  It never reads SPEED+ images,
labels, masks or style files and never runs training or official tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import logging
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import _init_paths
from config import cfg, update_config
from dataset.target_generators import HeatmapGenerator
from engine import trainer as trainer_module
from nets import build_spnv2
from nets.build import _RESEARCH_TARGETS
from nets.heads import make_heatmap_head
from nets.heads.vitpose import ViTPoseHead
from nets.loss import (
    LOSSES,
    LossHeatmapJointQ,
    LossHeatmapMSE,
    build_loss,
)
from utils.cost import parameter_counts
from utils.postprocess import normalized_to_heatmap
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


def _make_generator():
    return HeatmapGenerator(
        (112, 112), 11, sigma=2, udp=True, input_size=[448, 448],
        reflect_roi=False)


def _sample_points():
    """In-box, subpixel, 0/1 boundaries, out-of-box tails and full outside."""
    return np.array([
        [0.50, 0.50],       # in-box
        [0.4713, 0.5931],   # subpixel
        [0.00, 0.00],       # boundary 0
        [1.00, 1.00],       # boundary 1
        [-0.01, 0.50],      # slightly out, Gaussian tail remains
        [1.01, 0.50],       # slightly out, Gaussian tail remains
        [-0.50, 0.50],      # fully outside, zero heatmap
        [0.50, 1.50],       # fully outside, zero heatmap
        [0.30, 0.70],
        [0.80, 0.20],
        [0.60, 0.60],
    ], dtype=np.float32)


def _manual_joint_reference(x, y, p, sigma, input_size, q_margin,
                            q_radius_sigma, eps=1e-6):
    """Independent per-sample, per-keypoint double-loop reference."""
    h = x.detach().double().cpu().numpy()
    g = y.detach().double().cpu().numpy()
    pnp = p.detach().double().cpu().numpy()
    batch, channels, height, width = h.shape
    xs = np.arange(width, dtype=np.float64)
    ys = np.arange(height, dtype=np.float64)
    radius = float(q_radius_sigma) * float(sigma)
    d_out = np.zeros((batch, channels), dtype=np.float64)
    per_image = []
    for b in range(batch):
        dvals = []
        n_valid = 0
        for i in range(channels):
            px, py = pnp[b, i, 0], pnp[b, i, 1]
            in_box = (0.0 <= px <= 1.0) and (0.0 <= py <= 1.0)
            energy = float(np.sum(g[b, i] * g[b, i]))
            valid = bool(in_box and energy > 0.0)
            if valid:
                n_valid += 1
            d = 0.0
            if valid:
                cx, cy = normalized_to_heatmap(
                    pnp[b, i], input_size, (width, height), True, reflect=False)
                dx = xs[None, :] - float(cx)
                dy = ys[:, None] - float(cy)
                far = (dx * dx + dy * dy) > (radius * radius)
                if bool(far.any()):
                    a = float(np.sum(h[b, i] * g[b, i])
                              / max(energy, eps))
                    bval = float(np.max(h[b, i][far]))
                    d = max(0.0, float(q_margin) + bval - a)
            dvals.append(d)
            d_out[b, i] = d
        if n_valid >= 2:
            pair_sum = 0.0
            for i in range(channels):
                for j in range(i + 1, channels):
                    pair_sum += dvals[i] * dvals[j]
            per_image.append(pair_sum / (n_valid * (n_valid - 1) / 2.0))
        else:
            per_image.append(0.0)
    return float(np.mean(per_image)), d_out


def build_checks():
    results = {
        'checks': {},
        'tolerances': {},
        'environment': {
            'torch': torch.__version__,
            'cuda_available': bool(torch.cuda.is_available()),
            'cuda_device_count': int(torch.cuda.device_count()),
            'cuda_device': (torch.cuda.get_device_name(0)
                            if torch.cuda.is_available() else None),
        },
    }
    ok = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)

    paths = {
        'Q': 'configs/active/zznet-S-joint-q.yaml',
        'D2B': 'configs/active/zznet-S-d2b-surface-exposure.yaml',
        'base': 'configs/active/zznet-S-baseline.yaml',
        'dense': 'configs/active/zznet-S-dense-p.yaml',
    }
    conf = {k: load_cfg(p) for k, p in paths.items()}
    flat = {k: flatten_cfg(v) for k, v in conf.items()}

    # ------------------------------------------------------------------
    # 1. Config parsing, recipe fairness, isolation and invalid combinations
    # ------------------------------------------------------------------
    diff_q_d2b = sorted(k for k in set(flat['Q']) | set(flat['D2B'])
                        if flat['Q'].get(k) != flat['D2B'].get(k))
    # Explicit YAML keys equal their defaults in D2-B, so only these change.
    expected_diff = ['EXP_NAME', 'MODE', 'MODEL.HEAD.HEATMAP_LOSS']
    q = conf['Q']
    recipe_ok = (
        q.EXP_NAME == 'zznet-S_baseline_v3_joint_q_261222_seed2025'
        and q.SEED == 2025 and q.AUTO_RESUME is False
        and q.MODE == 'research'
        and q.TRAIN.END_EPOCH == 30 and q.TRAIN.IMAGES_PER_GPU == 32
        and list(q.DATASET.INPUT_SIZE) == [448, 448]
        and list(q.DATASET.OUTPUT_SIZE) == [4]
        and q.DATASET.NUM_KEYPOINTS == 11 and q.DATASET.SIGMA == 2
        and q.DATASET.UDP is True
        and q.DATASET.ROI.ENABLE is True
        and q.DATASET.ROI.BOX_SOURCE == 'keypoints'
        and q.DATASET.ROI.VAL_K == 1.2
        and q.DATASET.ROI.REFLECT_KEYPOINTS is False
        and q.TRAIN.OPTIMIZER == 'AdamW' and q.TRAIN.LR == 1.0e-3
        and q.TRAIN.WD == 1.0e-4 and q.TRAIN.ADAM_EPS == 1.0e-4
        and q.TRAIN.SCHEDULER == 'cosine' and q.TRAIN.WARMUP_EPOCHS == 1
        and q.TRAIN.CLIP_GRAD_NORM == 1.0 and q.TRAIN.AMP_DTYPE == 'bf16'
        and q.TRAIN.VALID_FREQ == 5 and q.TRAIN.VALID_FRACTION == 0.1
        and q.MODEL.BACKBONE.NAME == 'vitpose_vits16'
        and q.MODEL.BACKBONE.PRETRAINED.endswith(
            'deit3_small_patch16_224_in22k_ft_in1k.pth')
        and q.MODEL.NECK.NAME == 'none'
        and q.MODEL.HEAD.NAMES == ['heatmap']
        and q.MODEL.HEAD.LOSS_HEADS == ['heatmap']
        and list(q.MODEL.HEAD.LOSS_FACTORS) == [1.0]
        and list(q.MODEL.HEAD.LOSS_NUMS) == [1]
        and q.MODEL.HEAD.HEATMAP_ARCH == 'vitpose'
        and q.MODEL.HEAD.HEATMAP_FUSE == 'none'
        and q.MODEL.HEAD.HEATMAP_LOSS == 'mse_joint_q'
        and q.MODEL.HEAD.Q_MARGIN == 0.20
        and q.MODEL.HEAD.Q_RADIUS_SIGMA == 3.0
        and q.MODEL.HEAD.Q_WEIGHT == 1.0
        and q.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT == 1.0
        and q.MODEL.HEAD.R_ENABLE is False
        and q.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP is True
        and q.AUGMENT.DEEPAUGMENT.SHIFT_ONLY is False
        and q.LOCAL_EXPOSURE.ENABLE is True
        and q.LOCAL_EXPOSURE.REGION == 'surface'
        and q.LOCAL_EXPOSURE.PROB == 0.3
        and q.CONSISTENCY.ENABLE is False and q.DISTILL.ENABLE is False
        and q.MIDDLE_SUPERVISION.ENABLE is False
        and q.MIDDLE_SUPERVISION.GRAD_PROJECTION is False
        and q.TEST.POSE_PROTOCOL == 'spnv3'
        and q.TEST.HEAD == ['heatmap']
        and q.TEST.PNP_RANSAC is False
        and q.TEST.PROBE_ENABLE is False
        and list(q.TEST.ENSEMBLE_MODELS) == []
        and q.ODR.MIN_ENTROPY is False
    )
    bad_cases = (
        ('baseline_mode', paths['base'],
         ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q']),
        ('dense_mode', paths['dense'],
         ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q']),
        ('negative_margin', paths['Q'], ['MODEL.HEAD.Q_MARGIN', '-0.1']),
        ('zero_radius', paths['Q'], ['MODEL.HEAD.Q_RADIUS_SIGMA', '0.0']),
        ('negative_weight', paths['Q'], ['MODEL.HEAD.Q_WEIGHT', '-1.0']),
        ('nonfinite_margin', paths['Q'],
         ['MODEL.HEAD.Q_MARGIN', 'float("nan")']),
        ('wrong_points', paths['Q'], ['DATASET.NUM_KEYPOINTS', '7']),
        ('wrong_input', paths['Q'], ['DATASET.INPUT_SIZE', '[448, 384]']),
        ('wrong_factors', paths['Q'],
         ['MODEL.HEAD.LOSS_FACTORS', '[2.0]']),
        ('wrong_nums', paths['Q'], ['MODEL.HEAD.LOSS_NUMS', '[2]']),
        ('wrong_fuse', paths['Q'],
         ['MODEL.HEAD.HEATMAP_FUSE', 'mdfuse']),
        ('wrong_neck', paths['Q'], ['MODEL.NECK.NAME', 'conv']),
        ('wrong_attach', paths['Q'],
         ['MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT', '2.0']),
        ('consistency_on', paths['Q'], ['CONSISTENCY.ENABLE', 'True']),
        ('midgeom_on', paths['Q'],
         ['MIDDLE_SUPERVISION.ENABLE', 'True']),
        ('ensemble_on', paths['Q'],
         ['TEST.ENSEMBLE_MODELS', '["a"]']),
        ('R_enabled', paths['Q'], ['MODEL.HEAD.R_ENABLE', 'True']),
    )
    rejected = {}
    for label, base_path, opts in bad_cases:
        try:
            load_cfg(base_path, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    qw0_ok = load_cfg(paths['Q'], ['MODEL.HEAD.Q_WEIGHT', '0.0']).MODEL.HEAD.Q_WEIGHT == 0.0
    all_active_ok = True
    active_errors = {}
    for p in sorted((Path(ROOT) / 'configs' / 'active').glob('*.yaml')):
        try:
            load_cfg(str(p))
        except Exception as exc:  # noqa: BLE001
            all_active_ok = False
            active_errors[p.name] = f'{type(exc).__name__}: {exc}'
    historical_defaults_ok = (
        conf['base'].MODEL.HEAD.HEATMAP_LOSS == 'mse'
        and conf['D2B'].MODEL.HEAD.HEATMAP_LOSS == 'mse'
        and conf['base'].MODEL.HEAD.Q_MARGIN == 0.20
        and conf['base'].MODEL.HEAD.Q_RADIUS_SIGMA == 3.0
        and conf['base'].MODEL.HEAD.Q_WEIGHT == 1.0
    )
    record('config_Q_minimal_diff_recipe_isolation_and_validation',
           diff_q_d2b == expected_diff and recipe_ok and qw0_ok
           and all(rejected.values()) and all_active_ok
           and historical_defaults_ok,
           {'Q_vs_D2B_effective_diff': diff_q_d2b,
            'recipe_ok': bool(recipe_ok),
            'q_weight_zero_allowed': bool(qw0_ok),
            'historical_defaults_ok': bool(historical_defaults_ok),
            'rejected': rejected,
            'all_active_configs_parse': bool(all_active_ok),
            'active_config_errors': active_errors})

    # ------------------------------------------------------------------
    # 2. Registry, constructor kwargs, target whitelist
    # ------------------------------------------------------------------
    registry_ok = (
        LOSSES.get('mse_joint_q') is LossHeatmapJointQ
        and getattr(LossHeatmapJointQ, 'uses_keypoints', False) is True
        and not getattr(LossHeatmapMSE, 'uses_keypoints', False)
        and 'keypoints' not in _RESEARCH_TARGETS
    )
    head_q = make_heatmap_head(384, q, 0)
    head_d2b = make_heatmap_head(384, conf['D2B'], 0)
    kwargs_ok = (
        isinstance(head_q.loss, LossHeatmapJointQ)
        and isinstance(head_d2b.loss, LossHeatmapMSE)
        and head_q.loss.sigma == 2.0
        and tuple(head_q.loss.input_size) == (448.0, 448.0)
        and head_q.loss.q_margin == 0.20
        and head_q.loss.q_radius_sigma == 3.0
        and abs(head_q.loss.radius_px - 6.0) < 1e-12
        and head_q.loss.q_weight == 1.0
        and head_q.loss.eps == 1e-6
    )
    bad_ctor = {}
    for label, kwargs in (
        ('missing_input_size', dict(sigma=2.0)),
        ('zero_sigma', dict(sigma=0.0, input_size=[448, 448])),
        ('negative_margin', dict(sigma=2.0, input_size=[448, 448], q_margin=-0.1)),
        ('zero_radius', dict(sigma=2.0, input_size=[448, 448], q_radius_sigma=0.0)),
        ('negative_weight', dict(sigma=2.0, input_size=[448, 448], q_weight=-0.1)),
    ):
        try:
            LossHeatmapJointQ(**kwargs)
            bad_ctor[label] = False
        except Exception:
            bad_ctor[label] = True
    record('registry_head_kwargs_and_target_whitelist',
           registry_ok and kwargs_ok and all(bad_ctor.values()),
           {'registry_ok': bool(registry_ok), 'head_kwargs_ok': bool(kwargs_ok),
            'bad_constructor_rejected': bad_ctor})

    # ------------------------------------------------------------------
    # 3. Mapping, HeatmapGenerator cases, H=G, far boundary, negative max
    # ------------------------------------------------------------------
    loss_fn = LossHeatmapJointQ(
        sigma=2.0, input_size=[448, 448], q_margin=0.20,
        q_radius_sigma=3.0, q_weight=1.0)
    pts = _sample_points()
    p_t = torch.from_numpy(pts)[None]
    cx, cy, in_box = loss_fn._map_keypoints(p_t, (112, 112))
    ref_map = normalized_to_heatmap(
        pts.astype(np.float64), [448, 448], [112, 112], True, reflect=False)
    got_map = np.stack([cx[0].numpy(), cy[0].numpy()], axis=-1)
    map_err = float(np.max(np.abs(got_map - ref_map)))
    map_ok = (
        map_err <= 1e-4
        and abs(float(got_map[3, 0]) - 111.0) == 0.0
        and abs(float(got_map[3, 1]) - 111.0) == 0.0
        and abs(float(got_map[2, 0]) - 0.0) <= 1e-7
        and bool(in_box[0, 2] and in_box[0, 3])
        and not bool(in_box[0, 4] or in_box[0, 5]
                     or in_box[0, 6] or in_box[0, 7])
    )

    gen = _make_generator()
    g_np = gen(pts)
    g_t = torch.from_numpy(g_np)[None]
    energies = (g_t ** 2).sum(dim=(2, 3))[0]
    gen_ok = (
        g_np.shape == (11, 112, 112)
        and bool(np.isfinite(g_np).all()) and bool((g_np >= 0).all())
        and bool(float(energies[0]) > 0 and float(energies[1]) > 0
                 and float(energies[2]) > 0 and float(energies[3]) > 0)
        and bool(float(energies[4]) > 0 and float(energies[5]) > 0)
        and float(energies[6]) == 0.0 and float(energies[7]) == 0.0
    )
    terms_gen = loss_fn._point_terms(g_t, g_t, p_t)
    expected_valid = [True, True, True, True, False, False, False, False,
                      True, True, True]
    valid_ok = terms_gen['valid'][0].tolist() == expected_valid
    joint_hg, info_hg = loss_fn._joint_loss(g_t, g_t, p_t)
    hg_zero_ok = (
        float(torch.abs(terms_gen['d']).max()) == 0.0
        and float(joint_hg) == 0.0
        and float(info_hg['q_active_points']) == 0.0
    )

    # Far mask: exactly 6 heatmap pixels is NOT far; > 6 is far.
    centers_x = torch.tensor([[50.0]], dtype=torch.float32)
    centers_y = torch.tensor([[50.0]], dtype=torch.float32)
    far_map = loss_fn._far_mask(centers_x, centers_y, 112, 112)[0, 0]
    far_ok = (
        not bool(far_map[50, 56]) and bool(far_map[50, 57])
        and not bool(far_map[50, 44]) and bool(far_map[50, 43])
        and not bool(far_map[56, 50]) and bool(far_map[57, 50])
        and not bool(far_map[50, 50])
    )

    # Far region all negative: b must retain the negative maximum (not zero).
    g2 = torch.zeros((1, 1, 112, 112), dtype=torch.float32)
    yy = torch.arange(112, dtype=torch.float32)[:, None]
    xx = torch.arange(112, dtype=torch.float32)[None, :]
    g2[0, 0] = torch.exp(-((xx - 50.0) ** 2 + (yy - 50.0) ** 2) / 8.0)
    p2 = torch.tensor([[[
        50.0 * 447.0 / (448.0 * 111.0),
        50.0 * 447.0 / (448.0 * 111.0)]]], dtype=torch.float32)
    h_neg = -torch.ones((1, 1, 112, 112), dtype=torch.float32)
    terms_neg = loss_fn._point_terms(h_neg, g2, p2)
    far_sel = terms_neg['far']
    expected_b = float(h_neg[far_sel].max())
    neg_ok = (
        bool(terms_neg['has_far'].all())
        and float(terms_neg['b']) == expected_b == -1.0
        and bool(torch.isfinite(terms_neg['d']).all())
        and abs(float(terms_neg['a'])
                - float((h_neg * g2).sum() / (g2 * g2).sum().clamp_min(1e-6)))
        < 1e-6
    )
    # Empty far region (3x3 heatmap with radius 6) -> safe b and zero d/grad.
    h_small = torch.ones((1, 1, 3, 3), requires_grad=True)
    g_small = torch.ones((1, 1, 3, 3))
    p_small = torch.tensor([[[0.5, 0.5]]])
    terms_small = loss_fn._point_terms(h_small, g_small, p_small)
    empty_far_ok = (
        bool(terms_small['has_far'].all()) is False
        and float(terms_small['b'].detach()) == 0.0
        and float(terms_small['d'].detach()) == 0.0
        and bool(torch.isfinite(terms_small['d']).all())
        and bool(torch.isfinite(terms_small['b']).all())
    )
    record('mapping_matches_numpy_and_far_definition_negative_max_empty_far',
           map_ok and gen_ok and valid_ok and hg_zero_ok and far_ok
           and neg_ok and empty_far_ok,
           {'mapping_max_abs_err': map_err,
            'p1_maps_to': got_map[3].tolist(),
            'generator_energies': [float(x) for x in energies.tolist()],
            'valid_points': terms_gen['valid'][0].tolist(),
            'h_equals_g_joint': float(joint_hg),
            'far_boundary': {'d6': bool(far_map[50, 56]),
                             'd7': bool(far_map[50, 57])},
            'negative_far_b': float(terms_neg['b']),
            'empty_far_b': float(terms_small['b'].detach())})

    # ------------------------------------------------------------------
    # 4. Pair-term numerical benchmarks, permutation, multi-image, n<2
    # ------------------------------------------------------------------
    bench = {}
    bench_ok = True
    for k, expected in ((1, 0.0), (2, 0.25 / 28.0), (4, 1.5 / 28.0)):
        d = torch.zeros((1, 8))
        d[0, :k] = 0.5
        valid_b = torch.ones((1, 8), dtype=torch.bool)
        d.requires_grad_(True)
        val = loss_fn._pair_term(d, valid_b)
        val.backward()
        expected_grad = (k - 1) * 0.5 / 28.0
        bench[f'k{k}'] = {
            'loss': float(val.detach()), 'expected': expected,
            'active_grad': [float(d.grad[0, i]) for i in range(k)],
            'expected_active_grad': expected_grad,
        }
        if abs(float(val.detach()) - expected) > 1e-7:
            bench_ok = False
        if k >= 2:
            if any(abs(float(d.grad[0, i]) - expected_grad) > 1e-7
                   for i in range(k)):
                bench_ok = False
    # Same benchmark with K=11 and only the first 8 valid.
    d11 = torch.zeros((1, 11))
    d11[0, :4] = 0.5
    v11 = torch.zeros((1, 11), dtype=torch.bool)
    v11[0, :8] = True
    n11 = float(loss_fn._pair_term(d11, v11))
    bench_ok = bench_ok and abs(n11 - 1.5 / 28.0) <= 1e-7

    # Permutation invariance.
    d_perm = torch.tensor([[0.5, 0.2, 0.0, 0.7, 0.1, 0.0, 0.3, 0.0]])
    v_perm = torch.ones((1, 8), dtype=torch.bool)
    base_val = float(loss_fn._pair_term(d_perm, v_perm))
    perm_ok = True
    for perm in ([7, 6, 5, 4, 3, 2, 1, 0], [2, 0, 7, 1, 5, 3, 6, 4]):
        idx = torch.tensor(perm, dtype=torch.long)
        val = float(loss_fn._pair_term(d_perm[:, idx], v_perm[:, idx]).detach())
        if abs(val - base_val) > 1e-7:
            perm_ok = False

    # Two images each with only one active point -> joint is zero.
    d_two = torch.zeros((2, 8))
    d_two[0, 2] = 0.5
    d_two[1, 6] = 0.5
    d_two.requires_grad_(True)
    val_two = loss_fn._pair_term(d_two, torch.ones((2, 8), dtype=torch.bool))
    val_two.backward()
    two_ok = (
        float(val_two.detach()) == 0.0
        and bool(torch.isfinite(d_two.grad).all())
        and float(d_two.grad[0, 2]) == 0.0
        and float(d_two.grad[1, 6]) == 0.0
    )

    # n=0 and n=1 valid points yield differentiable finite zero.
    d_n0 = torch.tensor([[0.5, 0.0, 0.0]], requires_grad=True)
    v_n0 = torch.zeros((1, 3), dtype=torch.bool)
    l_n0 = loss_fn._pair_term(d_n0, v_n0)
    l_n0.backward()
    d_n1 = torch.tensor([[0.5, 0.0, 0.0]], requires_grad=True)
    v_n1 = torch.tensor([[True, False, False]])
    l_n1 = loss_fn._pair_term(d_n1, v_n1)
    l_n1.backward()
    n_ok = (
        float(l_n0.detach()) == 0.0 and float(l_n1.detach()) == 0.0
        and l_n0.requires_grad and l_n1.requires_grad
        and bool(torch.isfinite(d_n0.grad).all())
        and bool(torch.isfinite(d_n1.grad).all())
        and float(d_n0.grad.abs().max()) == 0.0
        and float(d_n1.grad.abs().max()) == 0.0
    )
    # Real loss path with n=0 / n=1 valid points, finite zero gradients.
    x_n = torch.randn((2, 11, 16, 16), requires_grad=True)
    y_n = torch.zeros((2, 11, 16, 16))
    y_n[1, 0, 4, 4] = 1.0
    p_n = torch.zeros((2, 11, 2), dtype=torch.float32)
    p_n[0, :, 0] = -0.5  # all out of box -> n=0
    p_n[1, :, 0] = -0.5
    p_n[1, :, 1] = 0.5
    p_n[1, 0, 0] = 4.0 * 447.0 / (448.0 * 15.0)  # one in-box valid point
    l_nreal, info_nreal = loss_fn._joint_loss(x_n, y_n, p_n)
    l_nreal.backward()
    nreal_ok = (
        float(l_nreal.detach()) == 0.0
        and bool(torch.isfinite(x_n.grad).all())
        and float(x_n.grad.abs().max()) == 0.0
        and abs(float(info_nreal['q_valid_points']) - 0.5) <= 1e-7
    )
    record('pair_term_numeric_benchmarks_permutation_and_n_lt_2',
           bench_ok and perm_ok and two_ok and n_ok and nreal_ok,
           {'bench': bench, 'K11_first8_valid_k4': n11,
            'permutation_base': base_val,
            'two_images_one_active': float(val_two.detach()),
            'n0_n1_pair': [float(l_n0.detach()), float(l_n1.detach())],
            'nreal_valid_mean': float(info_nreal['q_valid_points'])})

    # ------------------------------------------------------------------
    # 5. q_weight=0 fallback and validity does not reweight main MSE
    # ------------------------------------------------------------------
    torch.manual_seed(101)
    x_fb = torch.randn((2, 11, 16, 16), dtype=torch.float32)
    y_fb = torch.rand((2, 11, 16, 16), dtype=torch.float32)
    p_fb = torch.rand((2, 11, 2), dtype=torch.float32)
    x_orig = x_fb.clone().requires_grad_(True)
    l_orig = LossHeatmapMSE()(x_orig, y_fb)
    l_orig.backward()
    x_q0 = x_fb.clone().requires_grad_(True)
    lf_q0 = LossHeatmapJointQ(
        sigma=2.0, input_size=[448, 448], q_margin=0.20,
        q_radius_sigma=3.0, q_weight=0.0)
    l_q0 = lf_q0(x_q0, y_fb, p_fb)
    l_q0.backward()
    q0_ok = (
        abs(float(l_q0.detach()) - float(l_orig.detach())) <= 1e-7
        and float((x_q0.grad - x_orig.grad).abs().max()) == 0.0
        and float(lf_q0.last_components['q_joint']) == 0.0
    )
    # q_mse equals original MSE; all-out-of-box p leaves total == MSE/grad.
    lf_q1 = LossHeatmapJointQ(
        sigma=2.0, input_size=[448, 448], q_margin=0.20,
        q_radius_sigma=3.0, q_weight=1.0)
    x_inv = x_fb.clone().requires_grad_(True)
    p_invalid = p_fb.clone()
    p_invalid[..., 0] = 2.0
    p_invalid[..., 1] = 2.0
    l_inv = lf_q1(x_inv, y_fb, p_invalid)
    l_inv.backward()
    q_mse_ok = (
        abs(float(lf_q1.last_components['q_mse']) - float(l_orig.detach())) <= 1e-7
        and abs(float(lf_q1.last_components['q_joint'])) <= 1e-12
        and abs(float(l_inv.detach()) - float(l_orig.detach())) <= 1e-6
        and float((x_inv.grad - x_orig.grad).abs().max()) <= 1e-6
    )
    record('q_weight_zero_fallback_and_validity_does_not_reweight_mse',
           q0_ok and q_mse_ok,
           {'weight0_loss_diff': abs(float(l_q0.detach()) - float(l_orig.detach())),
            'weight0_grad_max_diff': float((x_q0.grad - x_orig.grad).abs().max()),
            'invalid_p_joint': float(lf_q1.last_components['q_joint']),
            'invalid_p_total_diff': abs(float(l_inv.detach()) - float(l_orig.detach()))})

    # ------------------------------------------------------------------
    # 6. Artificial heatmap vs independent double-loop reference + errors
    # ------------------------------------------------------------------
    pts_b = np.stack([
        _sample_points(),
        np.array([
            [0.10, 0.20], [0.90, 0.25], [0.25, 0.85], [0.75, 0.80],
            [0.50, 0.50], [0.15, 0.55], [0.85, 0.55], [0.40, 0.30],
            [0.60, 0.35], [0.35, 0.65], [0.65, 0.70],
        ], dtype=np.float32),
    ])
    g_b = torch.from_numpy(np.stack([gen(pts_b[0]), gen(pts_b[1])]))
    p_b = torch.from_numpy(pts_b)
    torch.manual_seed(202)
    h_b = g_b.clone() + 0.05 * torch.rand_like(g_b)
    # Add clear remote peaks on two channels to activate d.
    for b_idx, k_idx, dx, dy in ((0, 0, 30, 25), (0, 1, -25, 30),
                                  (1, 9, 32, 20), (1, 10, -30, 25)):
        cx_b, cy_b, _ = loss_fn._map_keypoints(
            p_b[b_idx:b_idx + 1, k_idx:k_idx + 1], (112, 112))
        px = int(np.clip(round(float(cx_b)), 0, 111) + dx)
        py = int(np.clip(round(float(cy_b)), 0, 111) + dy)
        px = int(np.clip(px, 0, 111))
        py = int(np.clip(py, 0, 111))
        h_b[b_idx, k_idx, py, px] = 2.0
    joint_vec, info_ref = loss_fn._joint_loss(h_b, g_b, p_b)
    ref_val, ref_d = _manual_joint_reference(
        h_b, g_b, p_b, sigma=2.0, input_size=[448, 448],
        q_margin=0.20, q_radius_sigma=3.0)
    terms_ref = loss_fn._point_terms(h_b, g_b, p_b)
    d_err = float(np.max(np.abs(terms_ref['d'].detach().numpy() - ref_d)))
    ref_err = abs(float(joint_vec) - ref_val)
    ref_ok = (
        ref_err <= 1e-5 * max(1.0, abs(ref_val))
        and d_err <= 1e-6
        and abs(float(info_ref['q_active_points'])
                - float(np.sum(ref_d > 0) / ref_d.shape[0])) <= 1e-6
    )
    # Explicit error handling for non-finite / malformed data.
    error_cases = {}
    x_e = h_b[:1].clone()
    y_e = g_b[:1].clone()
    p_e = p_b[:1].clone()
    bad_inputs = (
        ('nonfinite_keypoints', x_e, y_e, torch.full_like(p_e, float('nan'))),
        ('nonfinite_target', x_e, torch.full_like(y_e, float('inf')), p_e),
        ('wrong_keypoint_shape', x_e, y_e, p_e[..., 0]),
        ('wrong_target_shape', x_e, y_e[:, :5], p_e),
    )
    for label, xx, yy_, pp in bad_inputs:
        try:
            loss_fn(xx, yy_, pp)
            error_cases[label] = False
        except ValueError:
            error_cases[label] = True
    record('artificial_heatmap_double_loop_reference_and_input_errors',
           ref_ok and all(error_cases.values()),
           {'vectorized_joint': float(joint_vec),
            'reference_joint': ref_val,
            'joint_abs_err': ref_err,
            'd_max_abs_err': d_err,
            'error_cases': error_cases})

    # ------------------------------------------------------------------
    # 7. Two unique remote peaks: gradient signs; out-of-box zero gradient
    # ------------------------------------------------------------------
    torch.manual_seed(303)
    pts_g = np.array([
        [0.15, 0.15], [0.85, 0.15], [0.50, 0.40], [0.20, 0.80],
        [0.80, 0.80], [0.50, 0.60], [0.30, 0.30], [0.70, 0.30],
        [0.40, 0.70], [0.60, 0.70], [0.50, 0.50],
    ], dtype=np.float32)
    g_g = torch.from_numpy(gen(pts_g))[None]
    p_g = torch.from_numpy(pts_g)[None]
    h_g = g_g.clone()
    cx_g, cy_g, _ = loss_fn._map_keypoints(p_g, (112, 112))
    peaks = {}
    for i in (0, 1):
        px = int(np.clip(round(float(cx_g[0, i]) + 30.0), 0, 111))
        py = int(np.clip(round(float(cy_g[0, i]) + 25.0), 0, 111))
        peaks[i] = (py, px)
        h_g[0, i, py, px] = 2.0
    h_grad = h_g.clone().requires_grad_(True)
    joint_g, info_g = loss_fn._joint_loss(h_grad, g_g, p_g)
    joint_g.backward()
    far_grads = [float(h_grad.grad[0, i, peaks[i][0], peaks[i][1]])
                 for i in (0, 1)]
    center_grads = []
    for i in (0, 1):
        gy = int(round(float(cy_g[0, i])))
        gx = int(round(float(cx_g[0, i])))
        center_grads.append(float(h_grad.grad[0, i, gy, gx]))
    # Isolate via total(q_weight=1) - total(q_weight=0) as well.
    h_tot = h_g.clone().requires_grad_(True)
    lf_q1_total = LossHeatmapJointQ(
        sigma=2.0, input_size=[448, 448], q_margin=0.20,
        q_radius_sigma=3.0, q_weight=1.0)
    tot1 = lf_q1_total(h_tot, g_g, p_g)
    g_tot1 = torch.autograd.grad(tot1, h_tot, retain_graph=False)[0]
    h_tot2 = h_g.clone().requires_grad_(True)
    lf_q0_total = LossHeatmapJointQ(
        sigma=2.0, input_size=[448, 448], q_margin=0.20,
        q_radius_sigma=3.0, q_weight=0.0)
    tot0 = lf_q0_total(h_tot2, g_g, p_g)
    g_tot0 = torch.autograd.grad(tot0, h_tot2, retain_graph=False)[0]
    isolated_diff = float((g_tot1 - g_tot0 - h_grad.grad).abs().max())
    sign_ok = (
        all(g > 0.0 for g in far_grads)
        and all(g < 0.0 for g in center_grads)
        and isolated_diff <= 1e-4
        and bool(torch.isfinite(g_tot1).all())
        and abs(float(info_g['q_multi_rate']) - 1.0) <= 1e-6
    )

    # Out-of-box point (with a nonzero Gaussian tail) receives no joint grad.
    pts_o = pts_g.copy()
    pts_o[0] = [1.05, 0.50]  # just outside the right edge, tail energy > 0
    g_o = torch.from_numpy(gen(pts_o))[None]
    p_o = torch.from_numpy(pts_o)[None]
    torch.manual_seed(404)
    h_o = g_o.clone()
    cx_o, cy_o, _ = loss_fn._map_keypoints(p_o, (112, 112))
    # Put a strong remote peak on the out-of-box channel 0 and on two valid
    # channels so the joint term is nonzero overall.
    for i, dx, dy in ((0, 30, 25), (1, 28, 24), (2, -26, 27)):
        px = int(np.clip(round(float(cx_o[0, i]) + dx), 0, 111))
        py = int(np.clip(round(float(cy_o[0, i]) + dy), 0, 111))
        h_o[0, i, py, px] = 2.0
    terms_o = loss_fn._point_terms(h_o, g_o, p_o)
    h_o.requires_grad_(True)
    joint_o, _ = loss_fn._joint_loss(h_o, g_o, p_o)
    joint_o.backward()
    out_box_grad = float(h_o.grad[0, 0].abs().max())
    out_box_ok = (
        terms_o['valid'][0, 0].item() is False
        and float((g_o[0, 0] ** 2).sum()) > 0.0
        and out_box_grad == 0.0
        and float(joint_o) > 0.0
        and bool(torch.isfinite(h_o.grad).all())
    )
    record('two_remote_peaks_gradient_signs_and_out_of_box_no_joint_grad',
           sign_ok and out_box_ok,
           {'far_peak_grads': far_grads,
            'gt_center_grads': center_grads,
            'total_minus_mse_grad_max_diff': isolated_diff,
            'joint_two_peaks': float(joint_g),
            'out_of_box_tail_energy': float((g_o[0, 0] ** 2).sum()),
            'out_of_box_joint_grad_max': out_box_grad,
            'joint_with_valid_peaks': float(joint_o)})

    # ------------------------------------------------------------------
    # 8. FP32 / BF16 and head-level train/inference/backward (B=1 and B>1)
    # ------------------------------------------------------------------
    # BF16 loss path (CUDA autocast if available, CPU bfloat16 otherwise).
    bf_device = device
    x_bf = h_b[:2].to(bf_device).float().requires_grad_(True)
    y_bf = g_b[:2].to(bf_device).float()
    p_bf = p_b[:2].to(bf_device).float()
    bf_loss_ok = False
    bf_detail = {}
    try:
        with torch.autocast(device_type=bf_device.type, dtype=torch.bfloat16):
            lf_bf = LossHeatmapJointQ(
                sigma=2.0, input_size=[448, 448], q_margin=0.20,
                q_radius_sigma=3.0, q_weight=1.0)
            loss_bf = lf_bf(x_bf, y_bf, p_bf)
        loss_bf.backward()
        bf_loss_ok = (
            bool(torch.isfinite(loss_bf).all())
            and bool(torch.isfinite(x_bf.grad).all())
            and float(x_bf.grad.abs().max()) > 0.0
            and lf_bf.last_components['q_joint'].dtype == torch.float32
            and all(math.isfinite(float(v))
                    for v in lf_bf.last_components.values())
        )
        bf_detail = {
            'dtype': str(bf_loss_ok),
            'q_joint_dtype': str(lf_bf.last_components['q_joint'].dtype),
            'loss': float(loss_bf),
            'grad_finite': bool(torch.isfinite(x_bf.grad).all()),
        }
    except Exception as exc:  # noqa: BLE001
        bf_detail['error'] = f'{type(exc).__name__}: {exc}'

    # Head-level: B=1 and B>1 train forward/backward, eval tensor + decode.
    head_ok = True
    head_detail = {}
    q_kwargs = {
        'sigma': 2.0, 'input_size': [448, 448], 'q_margin': 0.20,
        'q_radius_sigma': 3.0, 'q_weight': 1.0,
    }
    for batch_size in (1, 2):
        torch.manual_seed(505 + batch_size)
        head = ViTPoseHead(
            8, 11, mid_channels=8, act='gelu', deconv_kernel=4,
            deconv_bias=False, init='vitpose', target_key='heatmap',
            loss_name='mse_joint_q', loss_tag='hmap', loss_kwargs=q_kwargs)
        feats = torch.randn((batch_size, 8, 28, 28), requires_grad=True)
        pts_h = np.stack([pts_g] * batch_size)
        g_h = torch.from_numpy(np.stack([gen(pts_h[i]) for i in range(batch_size)]))
        p_h = torch.from_numpy(pts_h)
        loss_h, items_h = head([feats], heatmap=g_h, keypoints=p_h)
        loss_h.backward()
        required_items = {
            'hmap', 'q_mse', 'q_joint', 'q_joint_weighted',
            'q_active_points', 'q_valid_points', 'q_multi_rate',
            'q_joint_over_mse',
        }
        head.eval()
        with torch.no_grad():
            out_eval = head([feats.detach()])
            out_decode = head.decode([feats.detach()])
        items_finite = all(
            math.isfinite(float(v)) for v in items_h.values()
            if not torch.is_tensor(v) or v.numel() == 1)
        sizes_ok = (
            required_items <= set(items_h.keys())
            and loss_h.ndim == 0 and bool(torch.isfinite(loss_h))
            and all((not torch.is_tensor(v)) or (not v.requires_grad)
                    for v in items_h.values())
            and items_finite
            and abs(float(items_h['hmap'])
                    - (float(items_h['q_mse'])
                       + float(items_h['q_joint_weighted']))) <= 1e-5
            and abs(float(items_h['q_joint_weighted'])
                    - float(items_h['q_joint'])) <= 1e-6
            and out_eval.shape == (batch_size, 11, 112, 112)
            and torch.equal(out_eval, out_decode)
            and bool(torch.isfinite(out_eval).all())
            and feats.grad is not None
            and bool(torch.isfinite(feats.grad).all())
            and float(feats.grad.abs().max()) > 0.0
            and head.head.weight.grad is not None
            and bool(torch.isfinite(head.head.weight.grad).all())
        )
        head_detail[f'B{batch_size}'] = {
            'items': {k: float(v) for k, v in items_h.items()},
            'eval_shape': list(out_eval.shape),
            'decode_equal': bool(torch.equal(out_eval, out_decode)),
            'feat_grad_max': float(feats.grad.abs().max()),
        }
        head_ok = head_ok and sizes_ok
    # Missing keypoints in training loss path raises explicitly.
    torch.manual_seed(606)
    head_miss = ViTPoseHead(
        8, 11, mid_channels=8, act='gelu', deconv_kernel=4,
        deconv_bias=False, init='vitpose', target_key='heatmap',
        loss_name='mse_joint_q', loss_tag='hmap', loss_kwargs=q_kwargs)
    miss_ok = False
    try:
        feats_m = torch.randn((1, 8, 28, 28))
        g_m = torch.from_numpy(gen(pts_g))[None]
        head_miss([feats_m], heatmap=g_m)
    except KeyError:
        miss_ok = True

    # Head-level BF16 forward/backward on CUDA (or CPU bfloat16 autocast).
    head_bf_ok = False
    head_bf_detail = {}
    try:
        torch.manual_seed(707)
        head_bf = ViTPoseHead(
            8, 11, mid_channels=8, act='gelu', deconv_kernel=4,
            deconv_bias=False, init='vitpose', target_key='heatmap',
            loss_name='mse_joint_q', loss_tag='hmap',
            loss_kwargs=q_kwargs).to(bf_device)
        feats_bf = torch.randn(
            (2, 8, 28, 28), device=bf_device, requires_grad=True)
        g_bf_h = torch.from_numpy(
            np.stack([gen(pts_g), gen(pts_g)])).to(bf_device)
        p_bf_h = torch.from_numpy(np.stack([pts_g, pts_g])).to(bf_device)
        with torch.autocast(device_type=bf_device.type, dtype=torch.bfloat16):
            loss_hbf, items_hbf = head_bf(
                [feats_bf], heatmap=g_bf_h, keypoints=p_bf_h)
        loss_hbf.backward()
        head_bf_ok = (
            bool(torch.isfinite(loss_hbf))
            and bool(torch.isfinite(feats_bf.grad).all())
            and float(feats_bf.grad.abs().max()) > 0.0
            and all(math.isfinite(float(v)) for v in items_hbf.values())
            and items_hbf['q_joint'].dtype == torch.float32
        )
        head_bf_detail = {
            'device': str(bf_device),
            'loss': float(loss_hbf),
            'q_joint_dtype': str(items_hbf['q_joint'].dtype),
            'grad_finite': bool(torch.isfinite(feats_bf.grad).all()),
        }
    except Exception as exc:  # noqa: BLE001
        head_bf_detail['error'] = f'{type(exc).__name__}: {exc}'

    record('fp32_bf16_and_head_level_train_eval_backward_B1_B2',
           bf_loss_ok and head_ok and miss_ok and head_bf_ok,
           {'loss_bf16': bf_detail, 'head': head_detail,
            'missing_keypoints_rejected': bool(miss_ok),
            'head_bf16': head_bf_detail})

    # ------------------------------------------------------------------
    # 9. Full model factory, shared-weight eval equivalence, save/reload,
    #    artificial train forward/backward, B=1/B>1 and BF16
    # ------------------------------------------------------------------
    def build_full(path, seed=2025):
        c = load_cfg(path)
        c.defrost()
        c.MODEL.BACKBONE.PRETRAINED = None
        c.freeze()
        torch.manual_seed(seed)
        np.random.seed(seed)
        return build_spnv2(c)

    model_q = build_full(paths['Q'], seed=2025).to(device)
    model_d2b = build_full(paths['D2B'], seed=2025).to(device)
    counts_q = parameter_counts(model_q)
    counts_d2b = parameter_counts(model_d2b)
    sd_q = model_q.state_dict()
    sd_d2b = model_d2b.state_dict()
    state_ok = (
        list(sd_q.keys()) == list(sd_d2b.keys())
        and all(sd_q[k].shape == sd_d2b[k].shape for k in sd_q)
        and not any('q_' in k or 'joint' in k for k in sd_q)
        and counts_q['params_training_total'] == counts_d2b['params_training_total']
        and counts_q['params_inference_total'] == counts_d2b['params_inference_total']
        == 22725003
        and model_q.head_target_keys.count('keypoints') == 1
        and 'keypoints' not in model_d2b.head_target_keys
        and model_q.head_target_keys == tuple(_RESEARCH_TARGETS) + ('keypoints',)
        and model_d2b.head_target_keys == ('heatmap',)
        and isinstance(model_q.heads[0].loss, LossHeatmapJointQ)
        and isinstance(model_d2b.heads[0].loss, LossHeatmapMSE)
    )
    # Copy shared weights and verify eval output is elementwise identical.
    model_d2b.load_state_dict(model_q.state_dict(), strict=True)
    model_q.eval()
    model_d2b.eval()
    torch.manual_seed(808)
    img1 = torch.randn((1, 3, 448, 448), device=device)
    img2 = torch.randn((2, 3, 448, 448), device=device)
    with torch.no_grad():
        out_q1 = model_q(img1, is_train=False, gpu=device)
        out_b1 = model_d2b(img1, is_train=False, gpu=device)
        out_q2 = model_q(img2, is_train=False, gpu=device)
    eval_ok = (
        isinstance(out_q1, list) and len(out_q1) == 1
        and isinstance(out_b1, list) and len(out_b1) == 1
        and isinstance(out_q2, list) and len(out_q2) == 1
        and out_q1[0].shape == (1, 11, 112, 112)
        and out_q2[0].shape == (2, 11, 112, 112)
        and torch.equal(out_q1[0], out_b1[0])
        and bool(torch.isfinite(out_q2[0]).all())
    )
    eval_max_diff = float((out_q1[0] - out_b1[0]).abs().max())

    # Weight save / reload and identical eval output.
    reload_ok = False
    reload_detail = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, 'joint_q_state.pth.tar')
        torch.save({'state_dict': {k: v.detach().cpu()
                                   for k, v in model_q.state_dict().items()}},
                   ckpt_path)
        model_reload = build_full(paths['Q'], seed=999).to(device)
        loaded = torch.load(ckpt_path, map_location='cpu')
        model_reload.load_state_dict(loaded['state_dict'], strict=True)
        model_reload.eval()
        with torch.no_grad():
            out_reload = model_reload(img1, is_train=False, gpu=device)
        reload_ok = torch.equal(out_reload[0], out_q1[0])
        reload_detail = {
            'state_keys': len(loaded['state_dict']),
            'reload_eval_equal': bool(reload_ok),
            'reload_eval_max_diff': float((out_reload[0] - out_q1[0]).abs().max()),
        }

    # Full-model artificial train forward/backward (B=2).
    pts_full = np.stack([pts_g, pts_o])
    g_full = torch.from_numpy(np.stack([gen(pts_full[0]), gen(pts_full[1])])).to(device)
    p_full = torch.from_numpy(pts_full).to(device)
    model_q.train()
    model_q.zero_grad(set_to_none=True)
    torch.manual_seed(909)
    loss_full, items_full = model_q(
        img2, is_train=True, gpu=device, heatmap=g_full, keypoints=p_full)
    loss_full.backward()
    required_full = {
        'hmap', 'q_mse', 'q_joint', 'q_joint_weighted',
        'q_active_points', 'q_valid_points', 'q_multi_rate',
        'q_joint_over_mse',
    }
    grads = [p.grad for p in model_q.parameters() if p.grad is not None]
    train_ok = (
        required_full <= set(items_full.keys())
        and bool(torch.isfinite(loss_full))
        and all(bool(torch.isfinite(v)) if torch.is_tensor(v)
                else math.isfinite(float(v)) for v in items_full.values())
        and all((not torch.is_tensor(v)) or (not v.requires_grad)
                for v in items_full.values())
        and abs(float(items_full['hmap'])
                - (float(items_full['q_mse'])
                   + float(items_full['q_joint_weighted']))) <= 1e-4
        and abs(float(items_full['q_joint_weighted'])
                - float(items_full['q_joint'])) <= 1e-5
        and len(grads) > 0
        and all(bool(torch.isfinite(g).all()) for g in grads)
        and any(float(g.abs().max()) > 0.0 for g in grads)
    )
    # Full-model BF16 train forward/backward B=1 (CUDA if available).
    full_bf_ok = False
    full_bf_detail = {}
    try:
        model_q.zero_grad(set_to_none=True)
        g_one = g_full[:1]
        p_one = p_full[:1]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            loss_fbf, items_fbf = model_q(
                img1, is_train=True, gpu=device,
                heatmap=g_one, keypoints=p_one)
        loss_fbf.backward()
        fg = [p.grad for p in model_q.parameters() if p.grad is not None]
        full_bf_ok = (
            bool(torch.isfinite(loss_fbf))
            and all(math.isfinite(float(v)) for v in items_fbf.values())
            and len(fg) > 0
            and all(bool(torch.isfinite(g).all()) for g in fg)
            and any(float(g.abs().max()) > 0.0 for g in fg)
        )
        full_bf_detail = {
            'device': str(device), 'loss': float(loss_fbf),
            'items_finite': all(math.isfinite(float(v))
                                for v in items_fbf.values()),
            'grads_finite': all(bool(torch.isfinite(g).all()) for g in fg),
        }
    except Exception as exc:  # noqa: BLE001
        full_bf_detail['error'] = f'{type(exc).__name__}: {exc}'
    record('full_model_factory_eval_equivalence_save_reload_and_train',
           state_ok and eval_ok and reload_ok and train_ok and full_bf_ok,
           {'params_q': counts_q, 'params_d2b': counts_d2b,
            'state_dict_equal_keys': list(sd_q.keys()) == list(sd_d2b.keys()),
            'head_target_keys_q': list(model_q.head_target_keys),
            'head_target_keys_d2b': list(model_d2b.head_target_keys),
            'eval_b1_max_abs_diff_vs_d2b': eval_max_diff,
            'eval_b2_shape': list(out_q2[0].shape),
            'reload': reload_detail,
            'train_items': {k: float(v) for k, v in items_full.items()},
            'train_grad_tensors': len(grads),
            'full_bf16': full_bf_detail})

    # ------------------------------------------------------------------
    # 10. TensorBoard tags, log export parsing and trainer epoch stats
    # ------------------------------------------------------------------
    from train import TB_KEY_TAGS
    q_tags = {
        'train/q_mse', 'train/q_joint', 'train/q_joint_weighted',
        'train/q_active_points', 'train/q_valid_points',
        'train/q_multi_rate', 'train/q_joint_over_mse',
    }
    tags_ok = (
        TB_KEY_TAGS == export_tensorboard.KEY_TAGS
        and q_tags <= TB_KEY_TAGS
        and q_tags <= export_tensorboard.KEY_TAGS
    )
    summary_line = (
        '2026/12/22 00:00:00 Epoch 01/30 train summary | batches 1498 | '
        '545.8 ms/batch | hmap 1.07e+01 | q_mse 1.02e+01 | q_joint 5.00e-02 | '
        'q_joint_weighted 5.00e-02 | q_active_points 1.25e+00 | '
        'q_valid_points 9.50e+00 | q_multi_rate 2.50e-01 | '
        'q_joint_over_mse 4.90e-03\n')
    with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False) as fh:
        fh.write(summary_line)
        fh.write('2026/12/22 00:00:01 Validation 1/30 summary | heat_eR 3.00 deg | '
                 'final_pose 0.1100\n')
        tmp_log = fh.name
    try:
        rows = export_tensorboard.parse_log(tmp_log)
    finally:
        os.unlink(tmp_log)
    export_src = open(_abs('src/tools/export_tensorboard.py'),
                      encoding='utf-8').read()
    parse_ok = (
        len(rows) == 1
        and abs(rows[0].get('train_q_mse', -1.0) - 1.02e+01) < 1e-6
        and abs(rows[0].get('train_q_joint', -1.0) - 5.00e-02) < 1e-7
        and abs(rows[0].get('train_q_joint_weighted', -1.0) - 5.00e-02) < 1e-7
        and abs(rows[0].get('train_q_active_points', -1.0) - 1.25) < 1e-6
        and abs(rows[0].get('train_q_valid_points', -1.0) - 9.50) < 1e-6
        and abs(rows[0].get('train_q_multi_rate', -1.0) - 2.50e-01) < 1e-7
        and abs(rows[0].get('train_q_joint_over_mse', -1.0) - 4.90e-03) < 1e-8
        and 'train_q_joint_over_mse' in export_src
    )

    # Trainer aggregates q_* loss_items over batches into epoch stats.
    class _TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(1.0))
            self.step = 0

        def forward(self, images, is_train=True, gpu=None, **targets):
            self.step += 1
            loss = self.p.square()
            items = {
                'hmap': self.p.detach(),
                'q_mse': torch.tensor(1.0 + self.step),
                'q_joint': torch.tensor(0.5 * self.step),
                'q_joint_weighted': torch.tensor(0.5 * self.step),
                'q_active_points': torch.tensor(2.0 + self.step),
                'q_valid_points': torch.tensor(11.0),
                'q_multi_rate': torch.tensor(0.25 * self.step),
                'q_joint_over_mse': torch.tensor(0.1 * self.step),
            }
            return loss, items

    class _Loader:
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

        def __iter__(self):
            for _ in range(self.n):
                yield torch.randn(2, 3, 4, 4), {}

    tcfg = load_cfg(paths['Q'], [
        'FP16', 'False', 'CUDA', 'False', 'TRAIN.WARMUP_EPOCHS', '0',
        'TRAIN.SCHEDULER', 'step', 'TRAIN.END_EPOCH', '1', 'VERBOSE', 'False',
    ])
    tmodel = _TinyModel()
    opt = torch.optim.AdamW(tmodel.parameters(), lr=1e-3)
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
        abs(stats.get('q_mse', -1.0) - 2.5) < 1e-6
        and abs(stats.get('q_joint', -1.0) - 0.75) < 1e-6
        and abs(stats.get('q_joint_weighted', -1.0) - 0.75) < 1e-6
        and abs(stats.get('q_active_points', -1.0) - 3.5) < 1e-6
        and abs(stats.get('q_valid_points', -1.0) - 11.0) < 1e-6
        and abs(stats.get('q_multi_rate', -1.0) - 0.375) < 1e-6
        and abs(stats.get('q_joint_over_mse', -1.0) - 0.15) < 1e-6
        and len(captured) == 1
        and {'q_mse', 'q_joint', 'q_joint_weighted', 'q_active_points',
             'q_valid_points', 'q_multi_rate', 'q_joint_over_mse'} <= set(names)
    )
    record('tensorboard_tags_export_parse_and_trainer_epoch_stats',
           tags_ok and parse_ok and trainer_ok,
           {'tags_synced': bool(tags_ok),
            'q_tags': sorted(q_tags),
            'parsed_q_fields': {k: v for k, v in rows[0].items()
                                if k.startswith('train_q')} if rows else {},
            'trainer_q_stats': {k: float(v) for k, v in stats.items()
                                if k.startswith('q_')},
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
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write(text + '\n')
    if not out['all_passed']:
        sys.exit(1)


if __name__ == '__main__':
    main()
