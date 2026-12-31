"""No-training verification for MiDGeom-BodyRotation on the MiDGeom-H recipe.

Uses repository Tango CAD, constructed rotations and artificial tensors.
Never reads /opt/data/private/SPEED+ images, masks, styles or labels and
never starts training, subset evaluation, resume, HIL inference or official
tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import copy
import inspect
import json
import os
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.amp import autocast

import _init_paths
from config import cfg, update_config
from dataset.build import build_dataset
from dataset.target_generators import DirectionGenerator, HeatmapGenerator
from nets import build_spnv2
from nets.loss import build_loss
from utils.utils import load_tango_3d_keypoints

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
ARM_CFG = 'configs/active/zznet-S-midgeom-body-rotation.yaml'
B_CFG = 'configs/active/zznet-S-midgeom-camera.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
C_Z90 = np.array([[0.0, -1.0, 0.0],
                  [1.0, 0.0, 0.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
R_X90 = np.array([[1.0, 0.0, 0.0],
                  [0.0, 0.0, -1.0],
                  [0.0, 1.0, 0.0]], dtype=np.float64)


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


def _raises(fn):
    try:
        fn()
    except (ValueError, AssertionError):
        return True
    return False


def _rand_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q.astype(np.float64)


def _target_maps(heatmap, directions):
    g = torch.as_tensor(heatmap, dtype=torch.float32)
    d = torch.as_tensor(directions, dtype=torch.float32)
    k = g.shape[0]
    channels = [g]
    for c in range(3):
        channels.append(g * d[:, c].view(k, 1, 1))
    return torch.cat(channels, dim=0)


def _rng_snapshot():
    state = {
        'py': random.getstate(),
        'np': np.random.get_state(),
        'torch': torch.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        state['cuda'] = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return state


def _rng_equal(a, b):
    if a['py'] != b['py']:
        return False
    if not np.array_equal(a['np'][1], b['np'][1]) or a['np'][2:] != b['np'][2:]:
        return False
    if not torch.equal(a['torch'], b['torch']):
        return False
    if 'cuda' in a:
        if len(a['cuda']) != len(b.get('cuda', [])):
            return False
        if any(not torch.equal(x, y) for x, y in zip(a['cuda'], b['cuda'])):
            return False
    return True


def _max_abs(a, b):
    return float((a.detach().float() - b.detach().float()).abs().max())


def _clone_grads(params):
    out = []
    for p in params:
        if p.grad is None:
            out.append(None)
        else:
            out.append(p.grad.detach().float().cpu().clone())
    return out


def _grad_max_abs(ga, gb):
    diffs = []
    for a, b in zip(ga, gb):
        if a is None and b is None:
            diffs.append(0.0)
        elif a is None or b is None:
            diffs.append(float('inf'))
        else:
            diffs.append(float((a - b).abs().max()))
    return max(diffs) if diffs else 0.0


def _build_model(path, pretrained=True, seed=2025):
    c = load_cfg(path)
    c.defrost()
    if not pretrained:
        c.MODEL.BACKBONE.PRETRAINED = None
    c.freeze()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    return build_spnv2(c), c


def _heatmap_targets(cfg_like, batch, rng):
    gen = HeatmapGenerator(
        [int(s / int(cfg_like.DATASET.OUTPUT_SIZE[0]))
         for s in cfg_like.DATASET.INPUT_SIZE],
        int(cfg_like.DATASET.NUM_KEYPOINTS), float(cfg_like.DATASET.SIGMA),
        udp=bool(cfg_like.DATASET.UDP),
        input_size=list(cfg_like.DATASET.INPUT_SIZE),
        reflect_roi=bool(cfg_like.DATASET.ROI.REFLECT_KEYPOINTS))
    maps = []
    for _ in range(batch):
        kp = np.clip(rng.uniform(0.15, 0.85, size=(11, 2)), 0, 1).astype(
            np.float32)
        maps.append(torch.from_numpy(gen(kp).astype(np.float32)))
    return torch.stack(maps, dim=0)


def _main_heatmaps(model, images, device, amp_bf16):
    model.eval()
    images = images.to(device)
    enabled = bool(amp_bf16 and device.type == 'cuda')
    with torch.no_grad(), autocast(device_type=device.type,
                                   dtype=torch.bfloat16, enabled=enabled):
        out = model(images, is_train=False, gpu=device)
    maps = out[0]
    return maps.detach().float().cpu()


def _train_step(model, images, heatmap, direction, device, amp_bf16):
    model.train()
    model.zero_grad(set_to_none=True)
    images = images.to(device)
    heatmap = heatmap.to(device)
    direction = direction.to(device)
    enabled = bool(amp_bf16 and device.type == 'cuda')
    with autocast(device_type=device.type, dtype=torch.bfloat16,
                  enabled=enabled):
        total, items = model(
            images, is_train=True, gpu=device,
            heatmap=heatmap, direction=direction)
    total.backward()
    main_params = [p for p in model.heads[0].parameters() if p.requires_grad]
    proj_stats = []
    for i, module in enumerate(model.heads[1].depth_projections):
        grad = module.proj.weight.grad
        proj_stats.append({
            'index': i,
            'finite': bool(grad is not None and torch.isfinite(grad).all()),
            'max_abs': None if grad is None else float(grad.detach().abs().max()),
            'nonzero': bool(grad is not None and float(grad.detach().abs().max()) > 0.0),
        })
    backbone_sq = 0.0
    for p in model.backbone.parameters():
        if p.grad is not None:
            backbone_sq += float((p.grad.detach().float() ** 2).sum())
    return {
        'total': float(total.detach().float()),
        'hmap': float(items['hmap'].detach().float()
                      if torch.is_tensor(items['hmap']) else items['hmap']),
        'geom_dir': float(items['geom_dir'].detach().float()
                          if torch.is_tensor(items['geom_dir'])
                          else items['geom_dir']),
        'geom_pos': float(items['geom_pos'].detach().float()
                          if torch.is_tensor(items['geom_pos'])
                          else items['geom_pos']),
        'geom_ori': float(items['geom_ori'].detach().float()
                          if torch.is_tensor(items['geom_ori'])
                          else items['geom_ori']),
        'main_grads': _clone_grads(main_params),
        'proj': proj_stats,
        'backbone_grad_norm': backbone_sq ** 0.5,
    }


def build_checks():
    results = {'checks': {}, 'tolerances': {
        'fp32_atol': 1e-6,
        'fp32_rtol': 1e-5,
        'cpu_main_atol': 1e-6,
        'cuda_report_h_vs_h': True,
    }}
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)

    # ------------------------------------------------------------------
    # 1. Import, config merge and default-path regression
    # ------------------------------------------------------------------
    c_h = load_cfg(H_CFG)
    c_arm = load_cfg(ARM_CFG)
    c_b = load_cfg(B_CFG)
    c_base = load_cfg(BASE_CFG)
    fh, fa = flatten_cfg(c_h), flatten_cfg(c_arm)
    diff = sorted(k for k in set(fh) | set(fa) if fh.get(k) != fa.get(k))
    record('merged_config_diff_only_exp_name_and_body_rotation',
           diff == ['EXP_NAME', 'MIDDLE_SUPERVISION.BODY_ROTATION'],
           {'diff_fields': diff,
            'h_exp': c_h.EXP_NAME, 'arm_exp': c_arm.EXP_NAME,
            'h_body': bool(c_h.MIDDLE_SUPERVISION.BODY_ROTATION),
            'arm_body': bool(c_arm.MIDDLE_SUPERVISION.BODY_ROTATION),
            'arm_coarse_aux': bool(c_arm.MIDDLE_SUPERVISION.COARSE_AUX)})
    recipe_ok = (
        c_arm.MODE == 'research'
        and c_arm.MIDDLE_SUPERVISION.ENABLE
        and str(c_arm.MIDDLE_SUPERVISION.MODE) == 'multi_layer_projection'
        and list(c_arm.MIDDLE_SUPERVISION.BLOCK_INDICES) == list(range(12))
        and str(c_arm.MIDDLE_SUPERVISION.DIRECTION_FRAME) == 'camera'
        and str(c_arm.MIDDLE_SUPERVISION.DIRECTION_LOSS) == 'gaussian_target'
        and list(c_arm.MODEL.HEAD.NAMES) == ['heatmap', 'geom_dir']
        and list(c_arm.MODEL.HEAD.LOSS_HEADS) == ['heatmap', 'geom_dir']
        and [float(v) for v in c_arm.MODEL.HEAD.LOSS_FACTORS] == [1.0, 0.1]
        and float(c_arm.DATASET.SIGMA) == 2.0
        and bool(c_arm.DATASET.UDP)
        and (not c_arm.DATASET.ROI.REFLECT_KEYPOINTS)
        and c_arm.SEED == 2025
        and c_arm.AUTO_RESUME is False
        and int(c_arm.TRAIN.END_EPOCH) == 30
        and int(c_arm.TRAIN.IMAGES_PER_GPU) == 32
        and str(c_arm.TRAIN.OPTIMIZER) == 'AdamW'
        and int(c_arm.TRAIN.WARMUP_EPOCHS) == 1
        and str(c_arm.TRAIN.SCHEDULER) == 'cosine'
        and str(c_arm.TRAIN.AMP_DTYPE) == 'bf16'
        and float(c_arm.TRAIN.CLIP_GRAD_NORM) == 1.0
        and (not c_arm.TRAIN.EFFICIENCY.TIMING)
        and (not c_arm.TRAIN.EFFICIENCY.LIMIT_WORKER_THREADS)
        and (not c_arm.TRAIN.EFFICIENCY.RC_KEEP_GPU)
        and (not c_arm.TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS)
        and int(c_arm.TRAIN.WORKERS) == int(c_h.TRAIN.WORKERS)
        and int(c_arm.TRAIN.AUGMENT_WORKERS) == int(c_h.TRAIN.AUGMENT_WORKERS)
        and (not bool(c_arm.MIDDLE_SUPERVISION.COARSE_AUX))
        and (not c_arm.MODEL.PRETRAIN_FILE)
        and c_arm.TEST.POSE_PROTOCOL == 'spnv3'
        and list(c_arm.TEST.HEAD) == ['heatmap']
        and (not c_arm.TEST.PNP_RANSAC)
        and (not c_arm.TEST.PROBE_ENABLE)
    )
    record('arm_keeps_h_recipe_constraints', recipe_ok, {
        'mode': c_arm.MODE,
        'efficiency': {
            'TIMING': bool(c_arm.TRAIN.EFFICIENCY.TIMING),
            'LIMIT_WORKER_THREADS': bool(
                c_arm.TRAIN.EFFICIENCY.LIMIT_WORKER_THREADS),
            'RC_KEEP_GPU': bool(c_arm.TRAIN.EFFICIENCY.RC_KEEP_GPU),
            'REUSE_HEAD_TARGETS': bool(
                c_arm.TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS),
        },
        'workers': [int(c_arm.TRAIN.WORKERS), int(c_arm.TRAIN.AUGMENT_WORKERS)],
    })
    record('default_paths_still_validate',
           c_base.MODE == 'baseline'
           and (not c_base.MIDDLE_SUPERVISION.ENABLE)
           and (not bool(getattr(c_base.MIDDLE_SUPERVISION, 'BODY_ROTATION',
                                 False)))
           and c_b.MIDDLE_SUPERVISION.ENABLE
           and (not bool(c_b.MIDDLE_SUPERVISION.BODY_ROTATION))
           and c_h.MIDDLE_SUPERVISION.ENABLE
           and (not bool(c_h.MIDDLE_SUPERVISION.BODY_ROTATION)),
           {'baseline_mode': c_base.MODE,
            'b_mode': str(c_b.MIDDLE_SUPERVISION.MODE),
            'h_mode': str(c_h.MIDDLE_SUPERVISION.MODE)})
    rejected = {
        'body_without_enable': _raises(lambda: load_cfg(
            ARM_CFG, ['MIDDLE_SUPERVISION.ENABLE', 'False'])),
        'body_on_baseline': _raises(lambda: load_cfg(
            BASE_CFG, ['MIDDLE_SUPERVISION.BODY_ROTATION', 'True'])),
        'body_fixed_frame': _raises(lambda: load_cfg(
            ARM_CFG, ['MIDDLE_SUPERVISION.DIRECTION_FRAME', 'fixed'])),
        'body_single_mode': _raises(lambda: load_cfg(
            B_CFG, ['MIDDLE_SUPERVISION.BODY_ROTATION', 'True'])),
        'non_boolean': _raises(lambda: load_cfg(
            ARM_CFG, ['MIDDLE_SUPERVISION.BODY_ROTATION', '1'])),
        'dual_open_coarse_aux': _raises(lambda: load_cfg(
            ARM_CFG, ['MIDDLE_SUPERVISION.COARSE_AUX', 'True'])),
    }
    record('config_rejects_invalid_body_rotation_combos',
           all(rejected.values()), rejected)

    src = inspect.getsource(build_dataset)
    record('build_dataset_passes_body_rotation_only_on_train_split',
           "split == 'train'" in src
           and 'BODY_ROTATION' in src
           and 'body_rotation=body_rotation' in src,
           {'has_train_gate': "split == 'train'" in src})

    # ------------------------------------------------------------------
    # 2. Direction labels on Tango CAD and constructed rotations
    # ------------------------------------------------------------------
    keypoints = load_tango_3d_keypoints(_abs(c_arm.DATASET.KEYPOINTS))
    cad_snapshot = np.array(keypoints, copy=True)
    h_gen = DirectionGenerator(keypoints, frame='camera')
    body_gen = DirectionGenerator(
        keypoints, frame='camera', body_rotation=True)
    val_gen = DirectionGenerator(
        keypoints, frame='camera', body_rotation=False)
    record('generator_rejects_body_rotation_with_non_camera_frame',
           _raises(lambda: DirectionGenerator(
               keypoints, frame='fixed', body_rotation=True))
           and _raises(lambda: DirectionGenerator(
               keypoints, frame='viewpoint', body_rotation=True)),
           None)
    u = h_gen.unit_directions.astype(np.float64)
    record('unit_directions_kept_and_body_array_is_independent',
           np.allclose(body_gen.unit_directions, h_gen.unit_directions,
                       atol=0.0, rtol=0.0)
           and body_gen.body_directions is not None
           and body_gen.body_directions.shape == (11, 3)
           and h_gen.body_directions is None,
           {'unit_shape': list(h_gen.unit_directions.shape)})

    identity = np.eye(3, dtype=np.float64)
    d_id = body_gen(identity)
    expected_id = np.stack((-u[:, 1], u[:, 0], u[:, 2]), axis=1)
    h_id = h_gen(identity)
    record('identity_rotation_matches_minus_uy_ux_uz',
           d_id.dtype == np.float32
           and d_id.shape == (11, 3)
           and np.allclose(d_id, expected_id, atol=1e-6)
           and np.allclose(h_id, u, atol=1e-6)
           and float(np.max(np.abs(d_id - h_id))) > 1e-3,
           {'max_abs_vs_formula': float(np.max(np.abs(d_id - expected_id))),
            'max_abs_vs_h': float(np.max(np.abs(d_id - h_id)))})

    # Object-to-camera Rx(+90); dataset stores rotationmatrix = R.T.
    rmat_x = R_X90.T
    d_x = body_gen(rmat_x)
    expected_x = (R_X90 @ (C_Z90 @ u.T)).T
    wrong_x = ((u @ rmat_x) @ C_Z90.T)
    per_point_wrong = np.max(np.abs(d_x - wrong_x), axis=1)
    record('rx90_matches_column_formula_and_wrong_order_differs',
           np.allclose(d_x, expected_x, atol=1e-6)
           and bool(np.any(per_point_wrong > 1e-3)),
           {'max_abs_vs_correct': float(np.max(np.abs(d_x - expected_x))),
            'wrong_order_max_abs': float(np.max(per_point_wrong)),
            'wrong_order_points_over_1e-3': int(np.sum(per_point_wrong > 1e-3))})

    rng = np.random.default_rng(20261230)
    gram_ok = True
    energy_ok = True
    unit_ok = True
    differ_ok = True
    gram_details = []
    hm_gen = HeatmapGenerator(
        [112, 112], 11, 2.0, udp=True, input_size=[448, 448],
        reflect_roi=False)
    kp_norm = np.clip(rng.uniform(0.2, 0.8, size=(11, 2)), 0, 1).astype(
        np.float32)
    g_map = hm_gen(kp_norm)
    pos_energy = float(np.square(g_map).sum())
    for i in range(8):
        r_o2c = _rand_rotation(rng)
        rmat = r_o2c.T
        d_h = h_gen(rmat)
        d_b = body_gen(rmat)
        expected = (r_o2c @ (C_Z90 @ u.T)).T
        norms = np.linalg.norm(d_b, axis=1)
        gram_h = d_h.astype(np.float64) @ d_h.astype(np.float64).T
        gram_b = d_b.astype(np.float64) @ d_b.astype(np.float64).T
        y_h = _target_maps(g_map, d_h)
        y_b = _target_maps(g_map, d_b)
        e_h = float(torch.square(y_h[11:]).sum())
        e_b = float(torch.square(y_b[11:]).sum())
        this_unit = bool(np.allclose(norms, 1.0, atol=1e-6)
                         and np.allclose(d_b, expected, atol=1e-6))
        this_gram = bool(np.allclose(gram_h, gram_b, atol=1e-5, rtol=1e-5))
        this_energy = bool(np.isclose(e_h, pos_energy, rtol=1e-5, atol=1e-5)
                           and np.isclose(e_b, pos_energy, rtol=1e-5, atol=1e-5)
                           and np.isclose(e_h, e_b, rtol=1e-5, atol=1e-5))
        this_diff = float(np.max(np.abs(d_h - d_b))) > 1e-4
        unit_ok = unit_ok and this_unit
        gram_ok = gram_ok and this_gram
        energy_ok = energy_ok and this_energy
        differ_ok = differ_ok and this_diff
        gram_details.append({
            'i': i,
            'norm_min': float(norms.min()),
            'norm_max': float(norms.max()),
            'gram_max_abs': float(np.max(np.abs(gram_h - gram_b))),
            'energy_h': e_h,
            'energy_body': e_b,
            'dir_max_abs_vs_h': float(np.max(np.abs(d_h - d_b))),
        })
    record('random_rotations_unit_gram_and_direction_energy_match_h',
           unit_ok and gram_ok and energy_ok and differ_ok,
           {'position_energy': pos_energy, 'samples': gram_details})

    r_fixed = _rand_rotation(rng)
    rmat_fixed = r_fixed.T.astype(np.float32)
    unit_before = body_gen.unit_directions.copy()
    body_before = body_gen.body_directions.copy()
    d_first = body_gen(rmat_fixed)
    d_second = body_gen(rmat_fixed)
    record('repeated_call_does_not_accumulate_rotation_or_rewrite_cad',
           np.array_equal(d_first, d_second)
           and np.array_equal(body_gen.unit_directions, unit_before)
           and np.array_equal(body_gen.body_directions, body_before)
           and np.array_equal(keypoints, cad_snapshot)
           and np.array_equal(val_gen(rmat_fixed), h_gen(rmat_fixed)),
           {'repeat_max_abs': float(np.max(np.abs(d_first - d_second))),
            'cad_unchanged': bool(np.array_equal(keypoints, cad_snapshot))})

    q_cam = _rand_rotation(rng)
    r0 = _rand_rotation(rng)
    d0 = body_gen(r0.T)
    d1 = body_gen((q_cam @ r0).T)
    expected_q = (q_cam @ d0.astype(np.float64).T).T
    row_form = d0.astype(np.float64) @ q_cam.T
    record('camera_rotation_qr_equals_q_applied_to_original_output',
           np.allclose(d1, expected_q, atol=1e-6)
           and np.allclose(d1, row_form, atol=1e-6),
           {'max_abs_column': float(np.max(np.abs(d1 - expected_q))),
            'max_abs_row_qt': float(np.max(np.abs(d1 - row_form)))})

    # Loss uses original G and the new direction; G / geom_pos stay H.
    loss_fn = build_loss('geom_dir_mse', num_keypoints=11)
    g_t = torch.from_numpy(g_map.astype(np.float32)).unsqueeze(0)
    d_h_t = torch.from_numpy(h_gen(rmat_fixed).astype(np.float32)).unsqueeze(0)
    d_b_t = torch.from_numpy(body_gen(rmat_fixed).astype(np.float32)).unsqueeze(0)
    torch.manual_seed(11)
    pred = torch.randn(1, 44, 112, 112)
    pred[:, 11:22] += 0.15
    pred[:, 22:33] -= 0.07
    loss_h = float(loss_fn(pred, g_t, d_h_t))
    pos_h = float(loss_fn.last_components['geom_pos'])
    ori_h = float(loss_fn.last_components['geom_ori'])
    loss_b = float(loss_fn(pred, g_t, d_b_t))
    pos_b = float(loss_fn.last_components['geom_pos'])
    ori_b = float(loss_fn.last_components['geom_ori'])
    zero_pred = torch.zeros_like(pred)
    zero_h = float(loss_fn(zero_pred, g_t, d_h_t))
    zero_ori_h = float(loss_fn.last_components['geom_ori'])
    zero_b = float(loss_fn(zero_pred, g_t, d_b_t))
    zero_ori_b = float(loss_fn.last_components['geom_ori'])
    y_h = _target_maps(g_map, d_h_t[0].numpy())
    y_b = _target_maps(g_map, d_b_t[0].numpy())
    record('aux_loss_uses_new_direction_while_g_and_geom_pos_stay_h',
           torch.equal(g_t, g_t.clone())
           and abs(pos_h - pos_b) <= 1e-7
           and abs(ori_h - ori_b) > 1e-6
           and abs(loss_h - loss_b) > 1e-6
           and float(torch.max(torch.abs(y_h[:11] - y_b[:11]))) == 0.0
           and float(torch.max(torch.abs(y_h[11:] - y_b[11:]))) > 1e-4
           and d_h_t.shape == (1, 11, 3)
           and d_b_t.dtype == torch.float32,
           {'geom_pos_h': pos_h, 'geom_pos_body': pos_b,
            'geom_ori_h': ori_h, 'geom_ori_body': ori_b,
            'loss_h': loss_h, 'loss_body': loss_b,
            'g2d_max_abs': float(torch.max(torch.abs(y_h[11:] - y_b[11:])))})
    record('nonzero_asymmetric_pred_direction_loss_differs_zero_pred_energy_matches',
           abs(ori_h - ori_b) > 1e-6
           and abs(zero_ori_h - zero_ori_b) <= 1e-5
           and abs(zero_h - zero_b) <= 1e-5,
           {'nonzero_ori_h': ori_h, 'nonzero_ori_body': ori_b,
            'zero_ori_h': zero_ori_h, 'zero_ori_body': zero_ori_b,
            'zero_loss_h': zero_h, 'zero_loss_body': zero_b,
            'note': 'equal zero-pred energy is expected; lower direction '
                    'loss is not an accuracy claim'})

    rng_before = _rng_snapshot()
    _ = h_gen(rmat_fixed)
    _ = body_gen(rmat_fixed)
    _ = hm_gen(kp_norm)
    rng_after = _rng_snapshot()
    record('new_labels_do_not_consume_extra_rng',
           _rng_equal(rng_before, rng_after),
           {'rng_unchanged': _rng_equal(rng_before, rng_after)})

    # ------------------------------------------------------------------
    # 3. Same-init model对照: CPU FP32 and CUDA BF16
    # ------------------------------------------------------------------
    pretrained = _abs(c_arm.MODEL.BACKBONE.PRETRAINED)
    use_pretrained = os.path.isfile(pretrained)
    model_h, cfg_h_model = _build_model(
        H_CFG, pretrained=use_pretrained, seed=2025)
    model_arm, _ = _build_model(
        ARM_CFG, pretrained=use_pretrained, seed=2025)
    sd_h = model_h.state_dict()
    sd_arm = model_arm.state_dict()
    same_init = (list(sd_h) == list(sd_arm)
                 and all(torch.equal(sd_h[k], sd_arm[k]) for k in sd_h))
    record('same_seed_h_and_body_rotation_weights_identical',
           same_init and use_pretrained,
           {'keys': len(sd_h), 'pretrained_loaded': use_pretrained,
            'pretrained_path': pretrained})

    rng_batch = np.random.default_rng(7)
    images = torch.randn(2, 3, 448, 448)
    heatmap = _heatmap_targets(cfg_h_model, 2, rng_batch)
    r_batch = _rand_rotation(rng_batch)
    rmat_batch = r_batch.T.astype(np.float32)
    dir_h = torch.stack([
        torch.from_numpy(h_gen(rmat_batch)) for _ in range(2)], dim=0)
    dir_b = torch.stack([
        torch.from_numpy(body_gen(rmat_batch)) for _ in range(2)], dim=0)

    cpu = torch.device('cpu')
    model_h.to(cpu)
    model_arm.to(cpu)
    maps_h_cpu = _main_heatmaps(model_h, images, cpu, amp_bf16=False)
    maps_b_cpu = _main_heatmaps(model_arm, images, cpu, amp_bf16=False)
    rng_cpu = _rng_snapshot()
    step_h_cpu = _train_step(
        model_h, images, heatmap, dir_h, cpu, amp_bf16=False)
    # Replay the same features/weights/RNG: reload identical init before the arm.
    model_arm.load_state_dict(sd_h, strict=True)
    random.setstate(rng_cpu['py'])
    np.random.set_state(rng_cpu['np'])
    torch.set_rng_state(rng_cpu['torch'])
    step_b_cpu = _train_step(
        model_arm, images, heatmap, dir_b, cpu, amp_bf16=False)
    cpu_maps = _max_abs(maps_h_cpu, maps_b_cpu)
    cpu_hmap = abs(step_h_cpu['hmap'] - step_b_cpu['hmap'])
    cpu_main_grad = _grad_max_abs(
        step_h_cpu['main_grads'], step_b_cpu['main_grads'])
    proj_ok = all(p['finite'] and p['nonzero'] for p in step_b_cpu['proj'])
    record('cpu_fp32_main_heatmap_loss_and_main_head_grads_match_h',
           cpu_maps <= 1e-6 and cpu_hmap <= 1e-6 and cpu_main_grad <= 1e-6
           and abs(step_h_cpu['geom_pos'] - step_b_cpu['geom_pos']) <= 1e-6
           and abs(step_h_cpu['geom_ori'] - step_b_cpu['geom_ori']) > 1e-6
           and proj_ok,
           {'main_maps_max_abs': cpu_maps,
            'hmap_abs': cpu_hmap,
            'main_head_grad_max_abs': cpu_main_grad,
            'geom_pos_h': step_h_cpu['geom_pos'],
            'geom_pos_body': step_b_cpu['geom_pos'],
            'geom_ori_h': step_h_cpu['geom_ori'],
            'geom_ori_body': step_b_cpu['geom_ori'],
            'backbone_grad_norm_h': step_h_cpu['backbone_grad_norm'],
            'backbone_grad_norm_body': step_b_cpu['backbone_grad_norm'],
            'projections': step_b_cpu['proj'],
            'expected_total_h': step_h_cpu['hmap'] + 0.1 * step_h_cpu['geom_dir'],
            'total_h': step_h_cpu['total']})

    cuda_detail = {'available': bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        model_h.to(device)
        model_arm.to(device)
        sd_h_cuda = {k: v.to(device) for k, v in sd_h.items()}
        model_h.load_state_dict(sd_h_cuda, strict=True)
        maps_h1 = _main_heatmaps(model_h, images, device, amp_bf16=True)
        rng_cuda = _rng_snapshot()
        step_h1 = _train_step(
            model_h, images, heatmap, dir_h, device, amp_bf16=True)
        model_h.load_state_dict(sd_h_cuda, strict=True)
        maps_h2 = _main_heatmaps(model_h, images, device, amp_bf16=True)
        random.setstate(rng_cuda['py'])
        np.random.set_state(rng_cuda['np'])
        torch.set_rng_state(rng_cuda['torch'])
        if 'cuda' in rng_cuda:
            torch.cuda.set_rng_state_all(rng_cuda['cuda'])
        step_h2 = _train_step(
            model_h, images, heatmap, dir_h, device, amp_bf16=True)
        hh_maps = _max_abs(maps_h1, maps_h2)
        hh_hmap = abs(step_h1['hmap'] - step_h2['hmap'])
        hh_grad = _grad_max_abs(step_h1['main_grads'], step_h2['main_grads'])
        model_arm.load_state_dict(sd_h_cuda, strict=True)
        maps_b = _main_heatmaps(model_arm, images, device, amp_bf16=True)
        random.setstate(rng_cuda['py'])
        np.random.set_state(rng_cuda['np'])
        torch.set_rng_state(rng_cuda['torch'])
        if 'cuda' in rng_cuda:
            torch.cuda.set_rng_state_all(rng_cuda['cuda'])
        step_b_cuda = _train_step(
            model_arm, images, heatmap, dir_b, device, amp_bf16=True)
        hb_maps = _max_abs(maps_h1, maps_b)
        hb_hmap = abs(step_h1['hmap'] - step_b_cuda['hmap'])
        hb_grad = _grad_max_abs(
            step_h1['main_grads'], step_b_cuda['main_grads'])
        proj_ok_cuda = all(
            p['finite'] and p['nonzero'] for p in step_b_cuda['proj'])
        # Allow the H-vs-arm main-path gap to sit at the H-vs-H jitter floor.
        maps_tol = max(1e-5, 10.0 * hh_maps)
        hmap_tol = max(1e-5, 10.0 * hh_hmap)
        grad_tol = max(1e-5, 10.0 * hh_grad)
        cuda_detail.update({
            'h_vs_h_main_maps_max_abs': hh_maps,
            'h_vs_h_hmap_abs': hh_hmap,
            'h_vs_h_main_grad_max_abs': hh_grad,
            'h_vs_arm_main_maps_max_abs': hb_maps,
            'h_vs_arm_hmap_abs': hb_hmap,
            'h_vs_arm_main_grad_max_abs': hb_grad,
            'geom_ori_h': step_h1['geom_ori'],
            'geom_ori_body': step_b_cuda['geom_ori'],
            'geom_pos_h': step_h1['geom_pos'],
            'geom_pos_body': step_b_cuda['geom_pos'],
            'backbone_grad_norm_h': step_h1['backbone_grad_norm'],
            'backbone_grad_norm_body': step_b_cuda['backbone_grad_norm'],
            'projections': step_b_cuda['proj'],
            'tolerances_used': {
                'maps': maps_tol, 'hmap': hmap_tol, 'grad': grad_tol},
        })
        record('cuda_bf16_main_path_matches_h_within_h_vs_h_jitter',
               hb_maps <= maps_tol and hb_hmap <= hmap_tol
               and hb_grad <= grad_tol
               and abs(step_h1['geom_pos'] - step_b_cuda['geom_pos'])
               <= max(1e-5, 10.0 * abs(step_h1['geom_pos'] - step_h2['geom_pos']))
               and proj_ok_cuda,
               cuda_detail)
        model_h.to(cpu)
        model_arm.to(cpu)
        torch.cuda.empty_cache()
    else:
        record('cuda_bf16_main_path_matches_h_within_h_vs_h_jitter',
               False, {'missing': 'CUDA is not available'})

    # ------------------------------------------------------------------
    # 4. Eval reload, strip, and default-path forwards
    # ------------------------------------------------------------------
    model_eval, _ = _build_model(
        ARM_CFG, pretrained=use_pretrained, seed=2025)
    saved = {k: v.detach().cpu().clone()
             for k, v in model_eval.state_dict().items()}
    reload_model, _ = _build_model(
        ARM_CFG, pretrained=False, seed=7)
    reload_model.load_state_dict(saved, strict=True)
    model_eval = reload_model
    model_eval.eval()
    x_eval = torch.randn(2, 3, 448, 448)
    calls = [0]

    def _count_hook(module, inputs, output):
        calls[0] += 1

    handle = model_eval.heads[1].register_forward_hook(_count_hook)
    with torch.no_grad():
        out_eval = model_eval(x_eval, is_train=False)
    handle.remove()
    heatmaps_before = out_eval[0].detach().clone()
    model_strip = copy.deepcopy(model_eval)
    model_strip.eval()
    model_strip.strip_training_only_heads()
    with torch.no_grad():
        out_strip = model_strip(x_eval, is_train=False)
    heatmaps_after = out_strip[0]
    record('eval_reload_skips_aux_head_and_strip_keeps_11_heatmaps',
           calls[0] == 0
           and len(out_eval) == 1
           and tuple(heatmaps_before.shape) == (2, 11, 112, 112)
           and tuple(heatmaps_after.shape) == (2, 11, 112, 112)
           and torch.equal(heatmaps_before, heatmaps_after)
           and len(model_strip.heads) == 1,
           {'aux_head_calls': calls[0],
            'eval_outputs': len(out_eval),
            'shape_before': list(heatmaps_before.shape),
            'shape_after': list(heatmaps_after.shape),
            'max_abs_strip': float(
                (heatmaps_before - heatmaps_after).abs().max())})

    def _eval_maps(path):
        model, _ = _build_model(path, pretrained=False, seed=123)
        model.eval()
        with torch.no_grad():
            out = model(x_eval, is_train=False)
        return tuple(out[0].shape), int(len(out)), bool(
            torch.isfinite(out[0]).all())

    base_shape, base_n, base_finite = _eval_maps(BASE_CFG)
    b_shape, b_n, b_finite = _eval_maps(B_CFG)
    h_shape, h_n, h_finite = _eval_maps(H_CFG)
    record('baseline_b_h_default_eval_paths_emit_11_heatmaps',
           base_shape == (2, 11, 112, 112) and base_n == 1 and base_finite
           and b_shape == (2, 11, 112, 112) and b_n == 1 and b_finite
           and h_shape == (2, 11, 112, 112) and h_n == 1 and h_finite,
           {'baseline': {'shape': list(base_shape), 'n': base_n},
            'b': {'shape': list(b_shape), 'n': b_n},
            'h': {'shape': list(h_shape), 'n': h_n}})

    results['all_passed'] = bool(ok)
    results['pretrained_used_for_init_compare'] = bool(use_pretrained)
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
