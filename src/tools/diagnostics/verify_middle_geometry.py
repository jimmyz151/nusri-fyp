"""No-training verification for geometry-aware middle-layer supervision.

Covers label geometry/rotation convention, unit-direction and target-energy
identities, A/B label equality under identity rotation and known 90/180 degree
rotations, head/loss shape and channel layout, negative-value preservation,
gradient routing (Block 1-10 only for the aux loss), inference skipping,
parameter/FLOP accounting and unchanged inference output when the auxiliary
path is disabled.  Uses synthetic tensors and repository assets only; never
reads /opt/data/private/SPEED+ images, masks, style or label files.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import copy
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

import _init_paths
from config import cfg, update_config
from dataset.target_generators import DirectionGenerator, HeatmapGenerator
from nets import build_spnv2
from nets.loss import build_loss
from utils.cost import count_flops, parameter_counts
from utils.postprocess import project_keypoints, quat2dcm
from utils.utils import load_tango_3d_keypoints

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


def _rotation_matrix_from_quat(q):
    """Dataset convention: rotationmatrix = quat2dcm(q), q=[qw,qx,qy,qz]."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    return quat2dcm(q).astype(np.float64)


def _target_maps(heatmap, directions):
    """Y = [G_i, G_i*dx, G_i*dy, G_i*dz], channel layout [pos, dx, dy, dz]."""
    g = torch.as_tensor(heatmap, dtype=torch.float32)
    d = torch.as_tensor(directions, dtype=torch.float32)  # [K, 3]
    k, h, w = g.shape
    channels = [g]
    for c in range(3):
        channels.append(g * d[:, c].view(k, 1, 1))
    return torch.cat(channels, dim=0)  # [4K, H, W]


def build_checks():
    results = {'checks': {}, 'tolerances': {}}
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed),
                                   'detail': detail}
        ok = ok and bool(passed)

    # ------------------------------------------------------------------
    # 1. Config validation and A/B fairness
    # ------------------------------------------------------------------
    path_a = 'configs/active/zznet-S-midgeom-fixed.yaml'
    path_b = 'configs/active/zznet-S-midgeom-camera.yaml'
    path_v19 = 'configs/active/zznet-S-d2b-surface-exposure.yaml'
    path_base = 'configs/active/zznet-S-baseline.yaml'
    c_a = load_cfg(path_a)
    c_b = load_cfg(path_b)
    c_v19 = load_cfg(path_v19)
    c_base = load_cfg(path_base)
    fa, fb, fv19 = flatten_cfg(c_a), flatten_cfg(c_b), flatten_cfg(c_v19)
    diff_ab = sorted(k for k in set(fa) | set(fb)
                     if fa.get(k) != fb.get(k))
    diff_bv = sorted(k for k in set(fb) | set(fv19)
                     if fb.get(k) != fv19.get(k))
    record('configs_existing_still_validate',
           c_base.MODE == 'baseline' and c_v19.MIDDLE_SUPERVISION.ENABLE is False,
           {'baseline_mode': c_base.MODE, 'v19_mode': c_v19.MODE})
    record('config_A_B_differ_only_in_expected_fields',
           diff_ab == ['EXP_NAME', 'MIDDLE_SUPERVISION.DIRECTION_FRAME'],
           {'diff_fields': diff_ab})
    allowed_b_vs_v19 = {
        'MODE', 'EXP_NAME', 'MODEL.HEAD.NAMES', 'MODEL.HEAD.LOSS_HEADS',
        'MODEL.HEAD.LOSS_FACTORS', 'MODEL.HEAD.LOSS_NUMS',
        'MIDDLE_SUPERVISION.ENABLE',
    }
    record('config_B_recipe_equals_v19_except_declared_changes',
           set(diff_bv) <= allowed_b_vs_v19,
           {'diff_fields': diff_bv})
    # Negative validation checks.
    rejected = {}
    for label, path, opts in (
            ('enable_without_geom_head', path_a,
             ['MIDDLE_SUPERVISION.ENABLE', 'False']),
            ('baseline_with_middle', path_base,
             ['MIDDLE_SUPERVISION.ENABLE', 'True']),
            ('research_mode_off', path_a, ['MODE', 'baseline'])):
        try:
            load_cfg(path, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    record('config_rejects_invalid_middle_supervision_combos',
           all(rejected.values()), rejected)

    # ------------------------------------------------------------------
    # 2. Direction labels and rotation convention
    # ------------------------------------------------------------------
    keypoints_3d = load_tango_3d_keypoints(_abs(c_a.DATASET.KEYPOINTS))
    fixed = DirectionGenerator(keypoints_3d, frame='fixed')
    camera = DirectionGenerator(keypoints_3d, frame='camera')
    u = fixed()
    center = keypoints_3d.mean(axis=0)
    expected_u = (keypoints_3d - center)
    expected_u = expected_u / np.linalg.norm(expected_u, axis=1, keepdims=True)
    norms = np.linalg.norm(u, axis=1)
    record('unit_direction_norms',
           np.allclose(norms, 1.0, atol=1e-6)
           and np.allclose(u, expected_u, atol=1e-6),
           {'norm_min': float(norms.min()), 'norm_max': float(norms.max()),
            'shape': list(u.shape)})

    rng = np.random.default_rng(20261219)
    # Random rotations constructed as dataset quaternions.
    q_rand = rng.normal(size=4)
    q_rand = q_rand / np.linalg.norm(q_rand)
    R_dcm = _rotation_matrix_from_quat(q_rand)  # dataset rotationmatrix
    R_o2c = R_dcm.T
    d_cam = camera(R_dcm)
    expected_d = (R_o2c @ u.T).T
    record('camera_direction_equals_transposed_rotationmatrix_times_u',
           d_cam.shape == (11, 3)
           and np.allclose(d_cam, expected_d, atol=1e-6)
           and np.allclose(np.linalg.norm(d_cam, axis=1), 1.0, atol=1e-6),
           {'max_abs_err': float(np.max(np.abs(d_cam - expected_d)))})

    # Independent check against project_keypoints: camera-frame point offsets
    # from the keypoint center must align with d_i.
    t = np.array([0.25, -0.4, 5.0], dtype=np.float64)
    K = np.array([[800.0, 0.0, 960.0], [0.0, 800.0, 600.0], [0.0, 0.0, 1.0]])
    dist = np.zeros((5, 1), dtype=np.float64)
    q_xyzw = np.array([q_rand[1], q_rand[2], q_rand[3], q_rand[0]])
    # Use reference project_keypoints with the scalar-first quaternion.
    proj = project_keypoints(q_rand, t, K, dist, keypoints_3d).T
    X_cam = (R_o2c @ keypoints_3d.T).T + t
    proj_manual = (K @ (X_cam.T / X_cam[:, 2])).T[:, :2]
    center_cam = R_o2c @ center + t
    offsets = X_cam - center_cam
    offsets_norm = offsets / np.linalg.norm(offsets, axis=1, keepdims=True)
    record('rotation_direction_matches_project_keypoints',
           float(np.max(np.abs(proj - proj_manual))) < 1e-5
           and float(np.max(np.abs(offsets_norm - d_cam))) < 1e-5,
           {'projection_max_err': float(np.max(np.abs(proj - proj_manual))),
            'direction_max_err': float(np.max(np.abs(offsets_norm - d_cam)))})

    # Identity rotation: A and B labels identical.
    d_fixed = fixed()
    d_identity = camera(np.eye(3, dtype=np.float32))
    record('identity_rotation_A_B_directions_identical',
           d_fixed.shape == d_identity.shape
           and np.array_equal(d_fixed, d_identity),
           {'max_abs_err': float(np.max(np.abs(d_fixed - d_identity)))})

    # Known 90 and 180 degree rotations about z.
    # q=[cos(a/2),0,0,sin(a/2)] -> quat2dcm is the transpose of the active
    # rotation; rotationmatrix.T is active Rz(a), matching project_keypoints.
    checks_rot = {}
    for deg, active in (
            (90.0, np.array([[0.0, -1.0, 0.0],
                             [1.0, 0.0, 0.0],
                             [0.0, 0.0, 1.0]])),
            (180.0, np.array([[-1.0, 0.0, 0.0],
                              [0.0, -1.0, 0.0],
                              [0.0, 0.0, 1.0]]))):
        half = np.deg2rad(deg) / 2.0
        q = np.array([np.cos(half), 0.0, 0.0, np.sin(half)])
        rmat = _rotation_matrix_from_quat(q)
        d = camera(rmat)
        exp = (active @ u.astype(np.float64).T).T
        # Check projection convention too.
        proj = project_keypoints(q, t, K, dist, keypoints_3d).T
        X_cam = (rmat.T @ keypoints_3d.T).T + t
        proj_manual = (K @ (X_cam.T / X_cam[:, 2])).T[:, :2]
        checks_rot[str(int(deg))] = {
            'max_abs_err': float(np.max(np.abs(d - exp))),
            'projection_max_err': float(np.max(np.abs(proj - proj_manual))),
            'pass': bool(np.allclose(d, exp, atol=1e-5)
                         and np.max(np.abs(proj - proj_manual)) < 1e-5),
        }
    record('known_90_180_rotation_directions',
           all(v['pass'] for v in checks_rot.values()), checks_rot)

    # Target energy equality and A/B total target energy equality.
    hm_gen = HeatmapGenerator(
        [int(s / int(c_a.DATASET.OUTPUT_SIZE[0]))
         for s in c_a.DATASET.INPUT_SIZE],
        int(c_a.DATASET.NUM_KEYPOINTS), float(c_a.DATASET.SIGMA),
        udp=bool(c_a.DATASET.UDP), input_size=list(c_a.DATASET.INPUT_SIZE),
        reflect_roi=bool(c_a.DATASET.ROI.REFLECT_KEYPOINTS))
    kp_norm = np.clip(rng.uniform(0.15, 0.85, size=(11, 2)), 0, 1).astype(np.float32)
    G = hm_gen(kp_norm)  # [K, 112, 112]
    Y_a = _target_maps(G, fixed(R_dcm))
    Y_b = _target_maps(G, camera(R_dcm))
    pos_energy = float(torch.square(torch.as_tensor(G)).sum())
    dir_energy_a = float(torch.square(Y_a[11:]).sum())
    dir_energy_b = float(torch.square(Y_b[11:]).sum())
    record('target_energy_A_equals_B_and_direction_equals_position',
           np.isclose(dir_energy_a, pos_energy, rtol=1e-5, atol=1e-6)
           and np.isclose(dir_energy_b, pos_energy, rtol=1e-5, atol=1e-6)
           and np.isclose(float(torch.square(Y_a).sum()),
                          float(torch.square(Y_b).sum()), rtol=1e-5, atol=1e-6),
           {'position_energy': pos_energy,
            'direction_energy_A': dir_energy_a,
            'direction_energy_B': dir_energy_b,
            'total_energy_A': float(torch.square(Y_a).sum()),
            'total_energy_B': float(torch.square(Y_b).sum())})

    # ------------------------------------------------------------------
    # 3. Model init equality and head/loss behavior
    # ------------------------------------------------------------------
    def build_model(path, pretrained=False, seed=2025):
        c = load_cfg(path)
        c.defrost()
        if not pretrained:
            c.MODEL.BACKBONE.PRETRAINED = None
        c.freeze()
        torch.manual_seed(seed)
        np.random.seed(seed)
        return build_spnv2(c), c

    model_a, cfg_a = build_model(path_a, pretrained=False, seed=2025)
    model_b, cfg_b = build_model(path_b, pretrained=False, seed=2025)
    sd_a, sd_b = model_a.state_dict(), model_b.state_dict()
    same_init = (list(sd_a) == list(sd_b)
                 and all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a))
    record('A_B_identical_model_and_aux_head_initialization', same_init,
           {'keys': len(sd_a),
            'aux_params': int(sum(p.numel() for p in model_a.heads[1].parameters()))})

    # Auxiliary head initialization: only the final 1x1 Conv matches the
    # ViTPose main head (normal std=0.001, zero bias); deconvs keep PyTorch init.
    aux_head = model_a.heads[1]
    head_w = aux_head.head.weight.detach().float()
    deconv_w = aux_head.deconv1.weight.detach().float()
    record('aux_head_only_final_conv_uses_vitpose_init',
           abs(float(head_w.mean())) < 2e-4
           and abs(float(head_w.std()) - 0.001) < 1e-4
           and float(aux_head.head.bias.detach().abs().max()) == 0.0
           and float(deconv_w.std()) > 0.005,
           {'head_weight_mean': float(head_w.mean()),
            'head_weight_std': float(head_w.std()),
            'head_bias_abs_max': float(aux_head.head.bias.detach().abs().max()),
            'deconv1_weight_std': float(deconv_w.std())})

    # Construction of the extra head must not advance PyTorch RNG, so data
    # shuffle / augmentation streams before the first batch match v1.9.
    def _build_and_rng(path, seed=2025):
        c = load_cfg(path)
        c.defrost()
        c.MODEL.BACKBONE.PRETRAINED = None
        c.freeze()
        torch.manual_seed(seed)
        np.random.seed(seed)
        m = build_spnv2(c)
        return m, torch.random.get_rng_state()

    v19_rng_model, v19_rng_after = _build_and_rng(path_v19, seed=2025)
    a_rng_model, a_rng_after = _build_and_rng(path_a, seed=2025)
    b_rng_model, b_rng_after = _build_and_rng(path_b, seed=2025)
    shared_keys_v19 = set(v19_rng_model.state_dict())
    shared_keys_a = set(a_rng_model.state_dict())
    shared_same = (
        all(torch.equal(v19_rng_model.state_dict()[k],
                        a_rng_model.state_dict()[k])
            for k in shared_keys_v19 if k in shared_keys_a)
        and set(a_rng_model.state_dict()) - set(v19_rng_model.state_dict())
        == {'heads.1.deconv1.weight', 'heads.1.deconv2.weight',
            'heads.1.head.weight', 'heads.1.head.bias',
            'heads.1.input_norm.weight', 'heads.1.input_norm.bias',
            'heads.1.norm1.norm.weight', 'heads.1.norm1.norm.bias',
            'heads.1.norm2.norm.weight', 'heads.1.norm2.norm.bias'}
    )
    record('extra_head_does_not_change_v19_shared_init_or_rng_state',
           shared_same
           and torch.equal(v19_rng_after, a_rng_after)
           and torch.equal(a_rng_after, b_rng_after),
           {'shared_weights_equal': shared_same,
            'rng_state_v19_equals_A': bool(torch.equal(v19_rng_after, a_rng_after)),
            'rng_state_A_equals_B': bool(torch.equal(a_rng_after, b_rng_after))})
    del v19_rng_model, a_rng_model, b_rng_model

    # Head output shape/negative preservation (direct 28x28 -> 112x112 check).
    aux = model_a.heads[1]
    features_28 = [torch.zeros(1, 384, 28, 28), torch.randn(1, 384, 28, 28)]
    with torch.no_grad():
        aux_pred = aux.decode(features_28)
    out_shape = tuple(aux_pred.shape)
    # Force negative output to confirm the final layer is linear, not clipped.
    saved_w = aux.head.weight.detach().clone()
    saved_b = aux.head.bias.detach().clone()
    with torch.no_grad():
        aux.head.weight.zero_()
        aux.head.bias.fill_(-1.0)
        neg_pred = aux.decode(features_28)
    with torch.no_grad():
        aux.head.weight.copy_(saved_w)
        aux.head.bias.copy_(saved_b)
    record('aux_head_output_shape_and_negative_values',
           out_shape == (1, 44, 112, 112)
           and bool(torch.isfinite(aux_pred).all())
           and float(neg_pred.max()) == -1.0
           and float(neg_pred.min()) == -1.0,
           {'shape': list(out_shape),
            'forced_negative_min': float(neg_pred.min()),
            'forced_negative_max': float(neg_pred.max())})

    # Loss numeric identity and channel-layout check.
    loss_fn = build_loss('geom_dir_mse', num_keypoints=11)
    pred_shape = (2, 44, 8, 8)
    gt_h = torch.rand(2, 11, 8, 8)
    gt_d = torch.randn(2, 11, 3)
    gt_d = gt_d / gt_d.norm(dim=-1, keepdim=True)
    # Exact target in the declared channel order yields zero loss.
    head_pred = torch.zeros(pred_shape)
    head_pred[:, :11] = gt_h
    head_pred[:, 11:22] = gt_h * gt_d[:, :, 0].unsqueeze(-1).unsqueeze(-1)
    head_pred[:, 22:33] = gt_h * gt_d[:, :, 1].unsqueeze(-1).unsqueeze(-1)
    head_pred[:, 33:44] = gt_h * gt_d[:, :, 2].unsqueeze(-1).unsqueeze(-1)
    exact_loss = float(loss_fn(head_pred, gt_h, gt_d))
    # Perturb only x-direction channels by a constant delta; expected L_dir
    # change = 0.5 * mean_{b,i} sum_{x,y} delta^2.
    delta = 0.03
    perturbed = head_pred.clone()
    perturbed[:, 11:22] += delta
    pert_loss = float(loss_fn(perturbed, gt_h, gt_d))
    expected_delta = 0.5 * delta * delta * 8 * 8
    manual_pos = torch.square(head_pred[:, :11] - gt_h).sum((2, 3)).mean(1).mean()
    manual_dir = sum(
        torch.square(head_pred[:, s:s + 11]
                     - gt_h * gt_d[:, :, c].unsqueeze(-1).unsqueeze(-1)
                     ).sum((2, 3)) for c, s in enumerate((11, 22, 33))
    ).mean(1).mean()
    manual_loss = float(0.5 * (manual_pos + manual_dir))
    record('loss_matches_spatial_sum_keypoint_mean_batch_mean_formula',
           np.isfinite(exact_loss) and np.isfinite(pert_loss)
           and abs(exact_loss) < 1e-7
           and abs(manual_loss - exact_loss) < 1e-7
           and abs((pert_loss - exact_loss) - expected_delta) < 1e-6,
           {'exact_target_loss': exact_loss,
            'manual_loss': manual_loss,
            'delta_loss': pert_loss - exact_loss,
            'expected_delta': expected_delta})

    # ------------------------------------------------------------------
    # 4. Gradient routing and main-vs-aux gradient magnitude
    # ------------------------------------------------------------------
    model_a.train()
    torch.manual_seed(7)
    # Use the real 448x448 input geometry and 112x112 heatmap grid so the
    # gradient check sees the actual token/heatmap sizes.
    images = torch.randn(1, 3, int(cfg_a.DATASET.INPUT_SIZE[1]),
                         int(cfg_a.DATASET.INPUT_SIZE[0]))
    keypts = torch.rand(1, 11, 2)
    hm_full = HeatmapGenerator(
        [112, 112], 11, float(cfg_a.DATASET.SIGMA), udp=True,
        input_size=[448, 448], reflect_roi=False)
    g_full = torch.stack([
        torch.from_numpy(hm_full(keypts[b].numpy()).astype(np.float32))
        for b in range(1)], dim=0)
    # Camera-frame direction from a synthetic proper rotation (quaternion).
    rmat_full = _rotation_matrix_from_quat(rng.normal(size=4)).astype(np.float32)
    d_full = torch.stack([
        torch.from_numpy(camera(rmat_full)) for _ in range(1)], dim=0)

    model_a.zero_grad(set_to_none=True)
    feats = model_a.neck(model_a.backbone(images))
    aux_pred_train = model_a.heads[1].decode(feats)
    aux_loss = model_a.heads[1].loss(aux_pred_train, g_full, d_full)
    aux_loss.backward()
    blocks = model_a.backbone.model.blocks
    grads = {}
    for i in range(len(blocks)):
        g = blocks[i].mlp.fc1.weight.grad
        grads[i] = None if g is None else {
            'finite': bool(torch.isfinite(g).all()),
            'max_abs': float(g.abs().max()),
        }
    head_grad = model_a.heads[0].head.weight.grad
    aux_grad = model_a.heads[1].head.weight.grad
    routing_ok = (
        all(grads[i] is not None and grads[i]['finite']
            and grads[i]['max_abs'] > 0 for i in range(10))
        and grads[10] is None and grads[11] is None
        and head_grad is None
        and aux_grad is not None
        and bool(torch.isfinite(aux_grad).all())
        and float(aux_grad.abs().max()) > 0
    )
    record('aux_loss_gradient_reaches_blocks_1_to_10_only', routing_ok, {
        'blocks': {str(k): v for k, v in grads.items()},
        'main_head_grad_is_none': head_grad is None,
        'aux_head_grad_max_abs': float(aux_grad.abs().max())
        if aux_grad is not None else None,
    })

    def _norms(gs):
        sq = sum(float((g.detach().float() ** 2).sum())
                 for g in gs if g is not None)
        return sq ** 0.5

    def _backbone_grad_stats(model, main_loss, aux_loss, retain=True):
        backbone_params = [p for p in model.backbone.parameters()
                           if p.requires_grad]
        g_main = torch.autograd.grad(main_loss, backbone_params,
                                     retain_graph=True, allow_unused=True)
        weighted = 0.1 * aux_loss
        g_aux = torch.autograd.grad(weighted, backbone_params,
                                    retain_graph=retain, allow_unused=True)
        norm_main = _norms(g_main)
        norm_aux = _norms(g_aux)
        dot = 0.0
        for a, b in zip(g_main, g_aux):
            if a is None or b is None:
                continue
            dot += float((a.detach().float() * b.detach().float()).sum())
        cos = dot / max(norm_main * norm_aux, 1e-12)
        ratio = norm_aux / max(norm_main, 1e-12)
        return {
            'backbone_params': int(sum(p.numel() for p in backbone_params)),
            'backbone_grad_norm_main': float(norm_main),
            'backbone_grad_norm_weighted_aux': float(norm_aux),
            'backbone_weighted_aux_over_main': float(ratio),
            'backbone_grad_cosine': float(max(-1.0, min(1.0, cos))),
            'grad_norm_main': float(norm_main),
            'grad_norm_weighted_aux': float(norm_aux),
            'weighted_aux_over_main': float(ratio),
            'grad_cosine': float(max(-1.0, min(1.0, cos))),
        }

    # Gradient magnitude comparison: L_main vs 0.1 * L_aux on the same
    # realistic 448 batch, measured on the shared Backbone only.
    model_a.zero_grad(set_to_none=True)
    feats = model_a.neck(model_a.backbone(images))
    main_loss, _ = model_a.heads[0](feats, heatmap=g_full)
    aux_loss, _ = model_a.heads[1](feats, heatmap=g_full, direction=d_full)
    stats_a = _backbone_grad_stats(model_a, main_loss, aux_loss, retain=False)
    finite = (np.isfinite(stats_a['backbone_grad_norm_main'])
              and np.isfinite(stats_a['backbone_grad_norm_weighted_aux'])
              and np.isfinite(stats_a['backbone_weighted_aux_over_main'])
              and np.isfinite(stats_a['backbone_grad_cosine']))
    record('main_vs_weighted_aux_gradient_magnitude',
           finite and np.isfinite(float(main_loss.detach()))
           and np.isfinite(float(aux_loss.detach())),
           {'L_main': float(main_loss.detach()),
            'L_aux_unweighted': float(aux_loss.detach()),
            'L_aux_weighted_0p1': float(0.1 * aux_loss.detach()),
            **stats_a,
            'note': '448x448 synthetic tensor, shared Backbone parameters only; '
                    'random-init main head + untrained aux head (architecture check)'})

    # Same magnitude check with the actual DeiT III pretrained backbone
    # initialization (the training start state), 448 synthetic batch only.
    pretrained_path = _abs(c_b.MODEL.BACKBONE.PRETRAINED)
    if os.path.isfile(pretrained_path):
        model_pretrained, cfg_pretrained = build_model(
            path_b, pretrained=True, seed=2025)
        model_pretrained.train()
        feats_p = model_pretrained.neck(model_pretrained.backbone(images))
        main_loss_p, _ = model_pretrained.heads[0](feats_p, heatmap=g_full)
        aux_loss_p, _ = model_pretrained.heads[1](
            feats_p, heatmap=g_full, direction=d_full)
        stats_p = _backbone_grad_stats(
            model_pretrained, main_loss_p, aux_loss_p, retain=False)
        finite_p = (np.isfinite(stats_p['backbone_grad_norm_main'])
                    and np.isfinite(stats_p['backbone_grad_norm_weighted_aux'])
                    and np.isfinite(stats_p['backbone_weighted_aux_over_main'])
                    and np.isfinite(stats_p['backbone_grad_cosine']))
        record('pretrained_init_main_vs_weighted_aux_gradient_magnitude',
               finite_p
               and np.isfinite(float(main_loss_p.detach()))
               and np.isfinite(float(aux_loss_p.detach())),
               {'L_main': float(main_loss_p.detach()),
                'L_aux_unweighted': float(aux_loss_p.detach()),
                'L_aux_weighted_0p1': float(0.1 * aux_loss_p.detach()),
                **stats_p,
                'note': '448x448 synthetic tensor, actual DeiT III pretrained '
                        'backbone + untrained aux head (head 1x1 std=0.001) + '
                        'ViTPose-initialized main head; shared Backbone only'})
        del model_pretrained
    else:
        record('pretrained_init_main_vs_weighted_aux_gradient_magnitude',
               False, {'missing_pretrained': pretrained_path})

    # End-to-end training forward: target whitelist, both heads, 0.1 factor.
    model_a.train()
    model_a.zero_grad(set_to_none=True)
    total_loss, loss_items = model_a(
        images, is_train=True, gpu=torch.device('cpu'),
        heatmap=g_full, direction=d_full)
    expected_total = loss_items['hmap'] + 0.1 * loss_items['geom_dir']
    total_loss.backward()
    aux_head_grad_ok = (
        model_a.heads[1].head.weight.grad is not None
        and bool(torch.isfinite(model_a.heads[1].head.weight.grad).all())
    )
    record('training_forward_emits_aux_terms_with_0p1_factor',
           bool(torch.isfinite(total_loss.detach()))
           and {'hmap', 'geom_dir', 'geom_pos', 'geom_ori'} <= set(loss_items)
           and abs(float(total_loss.detach()) - float(expected_total)) <=
           max(1e-4, 1e-4 * abs(float(expected_total)))
           and aux_head_grad_ok,
           {'total_loss': float(total_loss.detach()),
            'hmap': float(loss_items['hmap']),
            'geom_dir': float(loss_items['geom_dir']),
            'geom_pos': float(loss_items['geom_pos']),
            'geom_ori': float(loss_items['geom_ori']),
            'expected_total': float(expected_total),
            'aux_head_grad_finite': aux_head_grad_ok})

    # ------------------------------------------------------------------
    # 5. Inference path, unchanged output, deployment params/FLOPs
    # ------------------------------------------------------------------
    model_base, cfg_base = build_model(path_v19, pretrained=False, seed=999)
    base_sd = model_base.state_dict()
    # Load the shared backbone/heatmap weights from A into the baseline model.
    missing, unexpected = model_base.load_state_dict(
        {k: v for k, v in model_a.state_dict().items() if k in base_sd},
        strict=False)
    # model_a is still in train mode; put both models in eval.
    model_a.eval()
    model_b.eval()
    model_base.eval()
    torch.manual_seed(123)
    x_eval = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out_base = model_base(x_eval, is_train=False)[0]
        out_a = model_a(x_eval, is_train=False)[0]
        out_b = model_b(x_eval, is_train=False)[0]
    # B was initialized with pred=None; gives only a path check.
    record('disabled_or_inference_aux_path_output_matches_original',
           bool(torch.equal(out_base, out_a)),
           {'baseline_vs_A_max_abs': float((out_base - out_a).abs().max()),
            'output_shape': list(out_base.shape),
            'baseline_loaded_missing': len(missing),
            'baseline_loaded_unexpected': len(unexpected)})

    calls = [0]

    def _count_hook(module, inputs, output):
        calls[0] += 1

    handle = model_a.heads[1].register_forward_hook(_count_hook)
    with torch.no_grad():
        out_eval = model_a(x_eval, is_train=False)
        backbone_eval_maps = model_a.backbone(x_eval)
    handle.remove()
    record('inference_skips_training_only_aux_head_and_capture',
           calls[0] == 0
           and len(out_eval) == 1
           and tuple(out_eval[0].shape) == (2, 11, 16, 16)
           and len(backbone_eval_maps) == 1
           and model_a.backbone._aux_handle is None,
           {'aux_head_calls': calls[0],
            'model_outputs': len(out_eval),
            'backbone_outputs_in_eval': len(backbone_eval_maps),
            'aux_hook_handle': str(model_a.backbone._aux_handle)})
    # Hook returns in training mode and is removed again in eval.
    model_a.train()
    in_train = model_a.backbone._aux_handle is not None
    model_a.eval()
    in_eval = model_a.backbone._aux_handle is None
    record('backbone_aux_hook_toggles_only_with_train_mode',
           in_train and in_eval,
           {'hook_in_train': in_train, 'hook_in_eval': in_eval})

    # Deployment strip: only backbone + heatmap head remain.
    model_strip = copy.deepcopy(model_a)
    model_strip.eval()
    model_strip.strip_training_only_heads()
    strip_counts = parameter_counts(model_strip)
    counts_base = parameter_counts(model_base)
    counts_a = parameter_counts(model_a)
    # Compare state-dict keys and inference outputs against baseline.
    keys_strip = list(model_strip.state_dict().keys())
    keys_base = list(model_base.state_dict().keys())
    model_strip.load_state_dict({k: v for k, v in base_sd.items()})
    with torch.no_grad():
        out_strip = model_strip(x_eval, is_train=False)[0]
    strip_ok = (keys_strip == keys_base
                and strip_counts['params_inference_total']
                == counts_base['params_total']
                and strip_counts['params_training_only'] == 0
                and bool(torch.equal(out_strip, out_base)))
    record('deployment_strip_keeps_backbone_and_heatmap_only',
           strip_ok,
           {'strip_params': strip_counts,
            'baseline_params': counts_base,
            'A_params': counts_a,
            'keys_equal_baseline': keys_strip == keys_base,
            'output_max_abs_vs_baseline': float((out_strip - out_base).abs().max())})

    record('training_vs_inference_params_accounting',
           counts_a['params_training_total'] == 23780535
           and counts_a['params_inference_total'] == 22725003
           and counts_a['params_training_only'] == 1055532
           and counts_base['params_total'] == 22725003,
           {'A_training_total': counts_a['params_training_total'],
            'A_inference_total': counts_a['params_inference_total'],
            'A_training_only': counts_a['params_training_only'],
            'baseline_total': counts_base['params_total']})

    # FLOPs on the real inference forward (448x448, batch 1, eval mode).
    flops = {}
    for name, model, c in (('baseline_v19', model_base, cfg_base),
                           ('A_fixed', model_a, cfg_a)):
        model.eval()
        flops[name] = count_flops(model, c, torch.device('cpu'),
                                  input_size=(448, 448))
    record('inference_flops_unchanged',
           flops['baseline_v19'] is not None
           and flops['baseline_v19'] == flops['A_fixed'],
           {'flops': flops,
            'expected_baseline_448': 48070150144})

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
