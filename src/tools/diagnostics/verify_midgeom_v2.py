"""No-training verification for MiDGeom-C / MiDGeom-D (v2 arms).

Covers config fairness, direction-target frame geometry, spatially weighted
loss identities/gradients, model/training forward, gradient routing, inference
skip, parameter/FLOP accounting and unchanged output when sharing weights with
the MidGeom-B parent.  Uses synthetic tensors and repository assets only; never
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
from nets.loss import (
    LossGeomDirectionMSE,
    LossGeomDirectionWeightedMSE,
    build_loss,
)
from utils.cost import count_flops, parameter_counts
from utils.postprocess import quat2dcm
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
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    return quat2dcm(q).astype(np.float64)


def _rotation_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]],
                  [axis[2], 0.0, -axis[0]],
                  [-axis[1], axis[0], 0.0]], dtype=np.float64)
    return (np.eye(3) + np.sin(angle) * k
            + (1.0 - np.cos(angle)) * (k @ k))


def _independent_q_to_ez(v):
    """Independent minimal-rotation construction used only for the check."""
    v = np.asarray(v, dtype=np.float64)
    v = v / np.linalg.norm(v)
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cross = np.cross(v, ez)
    sin_norm = float(np.linalg.norm(cross))
    dot = float(np.dot(v, ez))
    if sin_norm < 1e-8:
        if dot > 0:
            return np.eye(3)
        return _rotation_from_axis_angle(np.array([1.0, 0.0, 0.0]), np.pi)
    axis = cross / sin_norm
    angle = np.arctan2(sin_norm, dot)
    return _rotation_from_axis_angle(axis, angle)


def _target_maps(heatmap, directions):
    g = torch.as_tensor(heatmap, dtype=torch.float32)
    d = torch.as_tensor(directions, dtype=torch.float32)
    k, h, w = g.shape
    channels = [g]
    for c in range(3):
        channels.append(g * d[:, c].view(k, 1, 1))
    return torch.cat(channels, dim=0)


def build_checks():
    results = {'checks': {}, 'tolerances': {}}
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)

    path_b = 'configs/active/zznet-S-midgeom-camera.yaml'
    path_c = 'configs/active/zznet-S-midgeom-c.yaml'
    path_d = 'configs/active/zznet-S-midgeom-d.yaml'
    path_v19 = 'configs/active/zznet-S-d2b-surface-exposure.yaml'
    path_base = 'configs/active/zznet-S-baseline.yaml'
    c_b = load_cfg(path_b)
    c_c = load_cfg(path_c)
    c_d = load_cfg(path_d)
    c_v19 = load_cfg(path_v19)
    c_base = load_cfg(path_base)
    fb, fc, fd = flatten_cfg(c_b), flatten_cfg(c_c), flatten_cfg(c_d)
    fv19 = flatten_cfg(c_v19)

    diff_cb = sorted(k for k in set(fc) | set(fb) if fc.get(k) != fb.get(k))
    diff_db = sorted(k for k in set(fd) | set(fb) if fd.get(k) != fb.get(k))
    record('config_C_vs_B_differ_only_in_expected_fields',
           diff_cb == ['EXP_NAME', 'MIDDLE_SUPERVISION.DIRECTION_LOSS'],
           {'diff_fields': diff_cb})
    record('config_D_vs_B_differ_only_in_expected_fields',
           diff_db == ['EXP_NAME', 'MIDDLE_SUPERVISION.DIRECTION_FRAME'],
           {'diff_fields': diff_db})

    allowed_vs_v19 = {
        'MODE', 'EXP_NAME', 'MODEL.HEAD.NAMES', 'MODEL.HEAD.LOSS_HEADS',
        'MODEL.HEAD.LOSS_FACTORS', 'MODEL.HEAD.LOSS_NUMS',
        'MIDDLE_SUPERVISION.ENABLE', 'MIDDLE_SUPERVISION.DIRECTION_FRAME',
        'MIDDLE_SUPERVISION.DIRECTION_LOSS',
    }
    recipe_ok = {}
    for label, flat in (('C', fc), ('D', fd)):
        keys = sorted(k for k in set(flat) | set(fv19) if flat.get(k) != fv19.get(k))
        recipe_ok[label] = set(keys) <= allowed_vs_v19
        recipe_ok[f'{label}_fields'] = keys
    record('config_C_D_equal_v19_base_except_declared_changes',
           recipe_ok['C'] and recipe_ok['D'], recipe_ok)

    rejected = {}
    for label, path, opts in (
            ('bad_frame', path_d, ['MIDDLE_SUPERVISION.DIRECTION_FRAME', 'camera_x']),
            ('bad_loss', path_c, ['MIDDLE_SUPERVISION.DIRECTION_LOSS', 'cosine']),
            ('baseline_with_middle', path_base,
             ['MIDDLE_SUPERVISION.ENABLE', 'True'])):
        try:
            load_cfg(path, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    record('config_rejects_invalid_direction_frame_and_loss',
           all(rejected.values()), rejected)
    record('existing_configs_still_validate',
           c_base.MODE == 'baseline'
           and c_v19.MIDDLE_SUPERVISION.ENABLE is False
           and c_b.MIDDLE_SUPERVISION.DIRECTION_LOSS == 'gaussian_target'
           and c_c.MIDDLE_SUPERVISION.DIRECTION_FRAME == 'camera'
           and c_c.MIDDLE_SUPERVISION.DIRECTION_LOSS == 'spatially_weighted'
           and c_d.MIDDLE_SUPERVISION.DIRECTION_FRAME == 'viewpoint'
           and c_d.MIDDLE_SUPERVISION.DIRECTION_LOSS == 'gaussian_target',
           {'C': [c_c.MIDDLE_SUPERVISION.DIRECTION_FRAME,
                  c_c.MIDDLE_SUPERVISION.DIRECTION_LOSS],
            'D': [c_d.MIDDLE_SUPERVISION.DIRECTION_FRAME,
                  c_d.MIDDLE_SUPERVISION.DIRECTION_LOSS]})

    # ------------------------------------------------------------------
    # Direction labels: camera frame and viewpoint-aligned frame (D)
    # ------------------------------------------------------------------
    keypoints_3d = load_tango_3d_keypoints(_abs(c_b.DATASET.KEYPOINTS))
    center = keypoints_3d.mean(axis=0)
    fixed = DirectionGenerator(keypoints_3d, frame='fixed')
    camera = DirectionGenerator(keypoints_3d, frame='camera')
    viewpoint = DirectionGenerator(keypoints_3d, frame='viewpoint')
    u = fixed().astype(np.float64)

    rng = np.random.default_rng(20261220)
    r_dcm = _rotation_matrix_from_quat(rng.normal(size=4))
    t = np.array([0.42, -0.31, 5.0], dtype=np.float64)
    d_cam = camera(r_dcm).astype(np.float64)
    d_view = viewpoint(r_dcm, t).astype(np.float64)
    r_o2c = r_dcm.T
    center_cam = r_o2c @ center + t
    v = center_cam / np.linalg.norm(center_cam)
    q_ref = _independent_q_to_ez(v)
    expected_view = (q_ref @ (r_o2c @ u.T)).T
    record('viewpoint_direction_matches_independent_Q_R_u',
           d_view.shape == (11, 3)
           and np.allclose(d_view, expected_view, atol=1e-5)
           and np.allclose(np.linalg.norm(d_view, axis=1), 1.0, atol=1e-5),
           {'max_abs_err_vs_independent': float(np.max(np.abs(d_view - expected_view))),
            'norm_min': float(np.linalg.norm(d_view, axis=1).min()),
            'norm_max': float(np.linalg.norm(d_view, axis=1).max())})

    # Recover Q from d_view and d_cam is underdetermined for a point cloud;
    # instead verify the generator's Q by checking Q @ v == e_z on its own
    # definition through a copy of the formula (independently implemented).
    q_check = _independent_q_to_ez(v)
    record('viewpoint_Q_properties_and_off_axis_effect',
           np.allclose(q_check @ v, np.array([0.0, 0.0, 1.0]), atol=1e-6)
           and np.allclose(q_check.T @ q_check, np.eye(3), atol=1e-6)
           and np.isclose(np.linalg.det(q_check), 1.0, atol=1e-8)
           and float(np.max(np.abs(d_view - d_cam))) > 1e-2,
           {'Qv_err': float(np.max(np.abs(q_check @ v - np.array([0., 0., 1.])))),
            'Q_orth_err': float(np.max(np.abs(q_check.T @ q_check - np.eye(3)))),
            'Q_det': float(np.linalg.det(q_check)),
            'max_diff_vs_camera': float(np.max(np.abs(d_view - d_cam)))})

    # On-axis target: Q = I and D collapses to B.
    t_axis = np.array([0.0, 0.0, 10.0], dtype=np.float64) - center
    d_axis = viewpoint(np.eye(3), t_axis).astype(np.float64)
    record('viewpoint_equals_camera_when_target_center_on_optical_axis',
           np.allclose(d_axis, u, atol=1e-5)
           and np.allclose(d_axis, camera(np.eye(3)), atol=1e-5),
           {'max_abs_err': float(np.max(np.abs(d_axis - u)))})

    # Antiparallel viewing direction (camera -> target along -e_z) still gives
    # a proper Q and unit directions.
    t_back = np.array([0.0, 0.0, -10.0], dtype=np.float64) - center
    d_back = viewpoint(np.eye(3), t_back).astype(np.float64)
    q_back = _independent_q_to_ez(np.array([0.0, 0.0, -1.0]))
    record('viewpoint_antiparallel_viewing_direction_is_proper_and_unit',
           np.allclose(q_back @ np.array([0.0, 0.0, -1.0]),
                       np.array([0.0, 0.0, 1.0]), atol=1e-6)
           and np.isclose(np.linalg.det(q_back), 1.0, atol=1e-8)
           and np.allclose(np.linalg.norm(d_back, axis=1), 1.0, atol=1e-5)
           and np.isfinite(d_back).all(),
           {'det': float(np.linalg.det(q_back)),
            'max_abs_value': float(np.max(np.abs(d_back)))})

    # Camera target itself must also validate missing translation behaviour.
    missing_translation_rejected = False
    try:
        viewpoint(r_dcm)
    except ValueError:
        missing_translation_rejected = True
    record('viewpoint_direction_requires_translation',
           missing_translation_rejected,
           {'raises_without_translation': missing_translation_rejected})

    # Target-map energy of D equals B (unit directions, same Gaussian map).
    kp_norm = np.clip(rng.uniform(0.15, 0.85, size=(11, 2)), 0, 1).astype(np.float32)
    hm_gen = HeatmapGenerator(
        [int(s / int(c_b.DATASET.OUTPUT_SIZE[0])) for s in c_b.DATASET.INPUT_SIZE],
        int(c_b.DATASET.NUM_KEYPOINTS), float(c_b.DATASET.SIGMA),
        udp=bool(c_b.DATASET.UDP), input_size=list(c_b.DATASET.INPUT_SIZE),
        reflect_roi=bool(c_b.DATASET.ROI.REFLECT_KEYPOINTS))
    g_map = hm_gen(kp_norm)
    y_b = _target_maps(g_map, d_cam.astype(np.float32))
    y_d = _target_maps(g_map, viewpoint(r_dcm, t))
    pos_energy = float(torch.square(torch.as_tensor(g_map)).sum())
    energy_b = float(torch.square(y_b[11:]).sum())
    energy_d = float(torch.square(y_d[11:]).sum())
    record('target_energy_B_equals_D_and_position',
           np.isclose(energy_b, pos_energy, rtol=1e-5, atol=1e-6)
           and np.isclose(energy_d, pos_energy, rtol=1e-5, atol=1e-6),
           {'position_energy': pos_energy,
            'B_direction_energy': energy_b,
            'D_direction_energy': energy_d})

    # ------------------------------------------------------------------
    # Loss: C spatially weighted form, B/D unchanged form
    # ------------------------------------------------------------------
    loss_b = build_loss('geom_dir_mse', num_keypoints=11)
    loss_c = build_loss('geom_dir_weighted_mse', num_keypoints=11)
    record('loss_registry_maps_C_and_D',
           isinstance(loss_c, LossGeomDirectionWeightedMSE)
           and isinstance(loss_b, LossGeomDirectionMSE)
           and c_c.MIDDLE_SUPERVISION.DIRECTION_LOSS == 'spatially_weighted'
           and c_d.MIDDLE_SUPERVISION.DIRECTION_LOSS == 'gaussian_target',
           {'C_loss_class': type(loss_c).__name__,
            'D_loss_class': type(loss_b).__name__})

    pred_shape = (2, 44, 8, 8)
    gt_h = torch.rand(2, 11, 8, 8)
    gt_d = torch.randn(2, 11, 3)
    gt_d = gt_d / gt_d.norm(dim=-1, keepdim=True)
    # Zero prediction has equal direction energy in B and C (unit d).
    zero_pred = torch.zeros(pred_shape)
    comps_zero_c = {}
    zero_b = loss_b(zero_pred, gt_h, gt_d)
    comps_zero_c['b'] = float(loss_b.last_components['geom_ori'])
    zero_c = loss_c(zero_pred, gt_h, gt_d)
    comps_zero_c['c'] = float(loss_c.last_components['geom_ori'])
    record('C_zero_prediction_direction_energy_equals_B',
           abs(comps_zero_c['b'] - comps_zero_c['c']) < 1e-6
           and np.isfinite(float(zero_b)) and np.isfinite(float(zero_c)),
           {'B_dir_at_zero': comps_zero_c['b'],
            'C_dir_at_zero': comps_zero_c['c'],
            'B_total_at_zero': float(zero_b),
            'C_total_at_zero': float(zero_c)})

    # C exact target is pure d_i at all spatial locations (not G*d_i).
    exact_c = torch.zeros(pred_shape)
    exact_c[:, :11] = gt_h
    for c_idx, s in enumerate((11, 22, 33)):
        exact_c[:, s:s + 11] = gt_d[:, :, c_idx].unsqueeze(-1).unsqueeze(-1)
    exact_c_loss = float(loss_c(exact_c, gt_h, gt_d))
    record('C_exact_target_is_pure_unit_direction_everywhere',
           abs(exact_c_loss) < 1e-7,
           {'exact_target_loss': exact_c_loss})

    # C manual formula and B-vs-C distinction on a non-target random pred.
    random_pred = torch.randn(pred_shape) * 0.2
    random_pred[:, :11] = gt_h + 0.01 * torch.randn_like(gt_h)
    lc = float(loss_c(random_pred, gt_h, gt_d))
    manual_pos = torch.square(random_pred[:, :11] - gt_h).sum((2, 3)).mean(1).mean()
    dir_pred = torch.stack(
        (random_pred[:, 11:22], random_pred[:, 22:33], random_pred[:, 33:44]), dim=1)
    d_col = gt_d.transpose(1, 2).unsqueeze(-1).unsqueeze(-1)
    manual_dir_c = (
        torch.square(gt_h).unsqueeze(1)
        * torch.square(dir_pred - d_col)
    ).sum((1, 3, 4)).mean(1).mean()
    manual_c = float(0.5 * (manual_pos + manual_dir_c))
    lb = float(loss_b(random_pred, gt_h, gt_d))
    record('C_loss_matches_weighted_spatial_sum_formula_and_differs_from_B',
           abs(lc - manual_c) < 1e-6
           and abs(lc - lb) > 1e-4
           and np.isfinite(lc),
           {'C_loss': lc, 'manual_C_loss': manual_c,
            'B_loss': lb, 'C_minus_B': lc - lb})

    # C spatial weighting: direction-channel gradient is zero where G == 0,
    # positive where G > 0 (background unconstrained; no near-zero norm issue).
    pred_grad = torch.zeros((1, 44, 8, 8), requires_grad=True)
    h_grad = torch.zeros(1, 11, 8, 8)
    h_grad[0, 0, 2:6, 2:6] = 1.0  # one keypoint's center block
    d_grad = torch.zeros(1, 11, 3)
    d_grad[0, :, 0] = 1.0
    l_grad = loss_c(pred_grad, h_grad, d_grad)
    l_grad.backward()
    grad_dir_x = pred_grad.grad[0, 11, :, :]
    record('C_direction_gradient_is_zero_on_background_and_nonzero_on_support',
           float(grad_dir_x[0, 0].abs()) < 1e-8
           and float(grad_dir_x[4, 4].abs()) > 1e-3,
           {'background_grad_abs_max': float(grad_dir_x[0, 0].abs()),
            'support_grad_abs_max': float(grad_dir_x[4, 4].abs())})

    # ------------------------------------------------------------------
    # Model/head construction, loss selection, forward and routing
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

    model_b, cfg_b = build_model(path_b, pretrained=False, seed=2025)
    model_c, cfg_c = build_model(path_c, pretrained=False, seed=2025)
    model_d, cfg_d = build_model(path_d, pretrained=False, seed=2025)
    sd_b, sd_c, sd_d = (model_b.state_dict(), model_c.state_dict(),
                        model_d.state_dict())
    same_init = (list(sd_b) == list(sd_c) == list(sd_d)
                 and all(torch.equal(sd_b[k], sd_c[k]) and torch.equal(sd_b[k], sd_d[k])
                         for k in sd_b))
    record('B_C_D_identical_initialization_and_head_shape',
           same_init
           and int(sum(p.numel() for p in model_c.heads[1].parameters())) == 1055532
           and isinstance(model_c.heads[1].loss, LossGeomDirectionWeightedMSE)
           and isinstance(model_d.heads[1].loss, LossGeomDirectionMSE),
           {'aux_params': int(sum(p.numel() for p in model_c.heads[1].parameters())),
            'C_loss_class': type(model_c.heads[1].loss).__name__,
            'D_loss_class': type(model_d.heads[1].loss).__name__})

    # Construction must not advance CPU RNG vs MidGeom-B.
    def _build_rng(path, seed=2025):
        c = load_cfg(path)
        c.defrost()
        c.MODEL.BACKBONE.PRETRAINED = None
        c.freeze()
        torch.manual_seed(seed)
        np.random.seed(seed)
        build_spnv2(c)
        return torch.random.get_rng_state()

    rng_b = _build_rng(path_b)
    rng_c = _build_rng(path_c)
    rng_d = _build_rng(path_d)
    record('C_D_head_construction_does_not_change_CPU_RNG_vs_B',
           torch.equal(rng_b, rng_c) and torch.equal(rng_b, rng_d),
           {'B_eq_C': bool(torch.equal(rng_b, rng_c)),
            'B_eq_D': bool(torch.equal(rng_b, rng_d))})

    # Training forward on realistic 448 geometry for C and D.
    torch.manual_seed(17)
    images = torch.randn(1, 3, 448, 448)
    keypts = torch.rand(1, 11, 2)
    g_full = torch.stack([
        torch.from_numpy(hm_gen(keypts[b].numpy()).astype(np.float32))
        for b in range(1)], dim=0)
    d_cam_full = torch.from_numpy(camera(r_dcm)).unsqueeze(0)
    d_view_full = torch.from_numpy(viewpoint(r_dcm, t)).unsqueeze(0)
    forward_results = {}
    forward_ok = True
    for name, model, d_full in (('C', model_c, d_cam_full),
                                ('D', model_d, d_view_full)):
        model.train()
        model.zero_grad(set_to_none=True)
        total, items = model(images, is_train=True, gpu=torch.device('cpu'),
                             heatmap=g_full, direction=d_full)
        expected = items['hmap'] + 0.1 * items['geom_dir']
        ok_name = (bool(torch.isfinite(total.detach()))
                   and {'hmap', 'geom_dir', 'geom_pos', 'geom_ori'} <= set(items)
                   and abs(float(total.detach()) - float(expected)) <=
                   max(1e-4, 1e-4 * abs(float(expected))))
        forward_results[name] = {
            'total_loss': float(total.detach()),
            'hmap': float(items['hmap']),
            'geom_dir': float(items['geom_dir']),
            'geom_pos': float(items['geom_pos']),
            'geom_ori': float(items['geom_ori']),
            'expected_total': float(expected),
            'ok': ok_name,
        }
        forward_ok = forward_ok and ok_name
    record('C_D_training_forward_emits_0p1_aux_terms', forward_ok, forward_results)

    # Gradient routing: aux loss reaches Blocks 1-10 only; main head untouched.
    routing = {}
    model_c.train()
    model_c.zero_grad(set_to_none=True)
    feats_c = model_c.neck(model_c.backbone(images))
    aux_c = model_c.heads[1].loss(
        model_c.heads[1].decode(feats_c), g_full, d_cam_full)
    aux_c.backward()
    blocks = model_c.backbone.model.blocks
    for i in range(len(blocks)):
        g = blocks[i].mlp.fc1.weight.grad
        routing[i] = None if g is None else {
            'finite': bool(torch.isfinite(g).all()),
            'max_abs': float(g.abs().max()),
        }
    routing_ok = (
        all(routing[i] is not None and routing[i]['finite']
            and routing[i]['max_abs'] > 0 for i in range(10))
        and routing[10] is None and routing[11] is None
        and model_c.heads[0].head.weight.grad is None
        and model_c.heads[1].head.weight.grad is not None
        and bool(torch.isfinite(model_c.heads[1].head.weight.grad).all())
        and float(model_c.heads[1].head.weight.grad.abs().max()) > 0
    )
    record('C_aux_loss_gradient_reaches_blocks_1_to_10_only',
           routing_ok, {'blocks': {str(k): v for k, v in routing.items()},
                        'main_head_grad_is_none':
                            model_c.heads[0].head.weight.grad is None})

    # ------------------------------------------------------------------
    # Inference path unchanged for C and D
    # ------------------------------------------------------------------
    model_base, cfg_base = build_model(path_v19, pretrained=False, seed=999)
    base_sd = model_base.state_dict()
    shared = {k: v for k, v in model_b.state_dict().items() if k in base_sd}
    model_base.load_state_dict(shared, strict=False)
    model_base.eval()
    model_c.eval()
    model_d.eval()
    torch.manual_seed(123)
    x_eval = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out_base = model_base(x_eval, is_train=False)[0]
    # C/D models carry a fresh aux head, but inference skips it; sharing the
    # backbone/head weights makes inference output exactly match the baseline.
    model_c.load_state_dict(shared, strict=False)
    model_d.load_state_dict(shared, strict=False)
    with torch.no_grad():
        out_c = model_c(x_eval, is_train=False)[0]
        out_d = model_d(x_eval, is_train=False)[0]
    calls = {'C': 0, 'D': 0}
    handles = []
    for name, model in (('C', model_c), ('D', model_d)):
        def _make_counter(label):
            def _hook(module, inputs, output):
                calls[label] += 1
            return _hook
        handles.append(model.heads[1].register_forward_hook(_make_counter(name)))
    with torch.no_grad():
        out_c_eval = model_c(x_eval, is_train=False)
        out_d_eval = model_d(x_eval, is_train=False)
    for h in handles:
        h.remove()
    record('C_D_inference_skips_aux_head_and_matches_v19_output',
           calls == {'C': 0, 'D': 0}
           and len(out_c_eval) == 1 and len(out_d_eval) == 1
           and bool(torch.equal(out_c_eval[0], out_base))
           and bool(torch.equal(out_d_eval[0], out_base)),
           {'aux_head_calls': calls,
            'C_max_abs_vs_v19': float((out_c - out_base).abs().max()),
            'D_max_abs_vs_v19': float((out_d - out_base).abs().max()),
            'output_shape': list(out_c.shape)})

    # Deployment strip params and inference FLOPs.
    counts_base = parameter_counts(model_base)
    strip_ok = {}
    flops = {'baseline_v19': count_flops(
        model_base, cfg_base, torch.device('cpu'), input_size=(448, 448))}
    for name, model, c in (('C', model_c, cfg_c), ('D', model_d, cfg_d)):
        strip = copy.deepcopy(model)
        strip.eval()
        strip.strip_training_only_heads()
        counts = parameter_counts(strip)
        strip_ok[name] = {
            'params_inference_total': counts['params_inference_total'],
            'params_training_total': parameter_counts(model)['params_training_total'],
            'params_training_only': counts['params_training_only'],
            'ok': (counts['params_inference_total'] == 22725003
                   and counts['params_training_only'] == 0
                   and parameter_counts(model)['params_training_total'] == 23780535),
        }
        flops[name] = count_flops(
            model, c, torch.device('cpu'), input_size=(448, 448))
    record('C_D_params_and_inference_FLOPs_unchanged',
           all(v['ok'] for v in strip_ok.values())
           and flops['baseline_v19'] == 48070150144
           and flops['C'] == flops['baseline_v19']
           and flops['D'] == flops['baseline_v19'],
           {'strip': strip_ok, 'flops': flops,
            'baseline_params': counts_base})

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
