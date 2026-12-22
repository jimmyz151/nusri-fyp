"""No-training verification for dense P (artificial geometry + synthetic tensors).

Never reads SPEED+ images, masks, styles or labels; only mesh asset, camera and
configs, plus artificial tensors.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation as Rot

import _init_paths
from config import cfg, update_config
from dataset.target_generators.dense_generator import DenseSurfaceLabeler
from nets import build_spnv2
from nets.heads.dense import DenseSurfaceHead
from nets.loss.dense_loss import DenseSurfaceLoss
from engine.dense_inference import _do_valid_dense, _params_from_cfg
from utils.dense_geometry import (
    crop_to_original_points, grid_to_crop_coords, grid_to_crop_points,
    original_in_image, original_to_crop_points,
    project_object_points_original, rays_object_frame, valid_grid_geometry,
)
from utils.dense_pnp import (
    FAIL_DEGENERATE_COLLINEAR, FAIL_INSUFFICIENT_CORRESPONDENCES,
    decode_dense_logits, solve_dense_pose_from_correspondences,
)
from utils.dense_surface import (
    MESH_TO_OBJECT, build_surface_asset, deterministic_fps, get_dense_asset,
    mesh_geometry_summary, raycast_mesh, sha256_file,
)
from utils.metrics import error_orientation, error_translation
from utils.postprocess import quat2dcm
from utils.utils import load_camera_intrinsics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
MESH_SHA = '8d4b46c77bdd5b5cfa7964ff7500deb016a0c97371c0505813e0e4ff07f839ab'


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_cfg(path, opts=()):
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=_abs(path), opts=list(opts)))
    return c


def flatten_cfg(node, prefix=''):
    out = {}
    if hasattr(node, 'keys') and not isinstance(node, dict):
        for key in node.keys():
            value = node[key]
            name = f'{prefix}.{key}' if prefix else key
            if hasattr(value, 'keys') or isinstance(value, dict):
                out.update(flatten_cfg(value, name))
            else:
                out[name] = value
    return out


def _raises(fn, exc=(ValueError, AssertionError)):
    try:
        fn()
    except exc:
        return True
    return False


class _DummyDenseModel(nn.Module):
    def __init__(self, logits):
        super(_DummyDenseModel, self).__init__()
        self.register_buffer('logits', logits)

    def forward(self, x, is_train=False, gpu=None, **targets):
        return [self.logits]


class _DummyLoader(object):
    def __init__(self, images, targets):
        self.images, self.targets = images, targets
        self.dataset = [0]

    def __len__(self):
        return 1

    def __iter__(self):
        yield self.images, self.targets


def _manual_loss(pred, valid, fg, frag, xyz, beta=1.0):
    B, C, H, W = pred.shape
    F = (C - 1) // 4
    pred_f = pred.float()
    fg_l, frag_l = pred_f[:, 0], pred_f[:, 1:1 + F]
    offsets = pred_f[:, 1 + F:].reshape(B, F, 3, H, W)
    vals = []
    for b in range(B):
        vm = valid[b].bool()
        fm = fg[b].bool() & vm
        nv, nf = int(vm.sum().item()), int(fm.sum().item())
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            fg_l[b], fm.float(), reduction='none')
        lfg = (bce * vm.float()).sum() / max(nv, 1)
        ce = torch.nn.functional.cross_entropy(
            frag_l[b:b + 1], frag[b:b + 1].long(), reduction='none')[0]
        lfr = (ce * fm.float()).sum() / max(nf, 1)
        lxyz = 0.0
        fm_f = fm.float()
        for d in range(3):
            sel = offsets[b, frag[b].long(), d, torch.arange(H)[:, None],
                         torch.arange(W)[None, :]]
            s = torch.nn.functional.smooth_l1_loss(
                sel, xyz[b, d].float(), reduction='none', beta=beta)
            lxyz = lxyz + (s * fm_f).sum() / max(nf, 1)
        vals.append(lfg + lfr + lxyz / 3.0)
    return torch.stack(vals).mean()


def build_checks():
    results = {'checks': {}, 'tolerances': {}, 'blockers': []}
    ok = True

    def rec(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)
        if not passed:
            print('FAIL', name, detail)

    dense_cfg = load_cfg('configs/active/zznet-S-dense-p.yaml')
    base_cfg = load_cfg('configs/active/zznet-S-baseline.yaml')
    h_cfg = load_cfg('configs/active/zznet-S-midgeom-h.yaml')
    fd, fh, fb = flatten_cfg(dense_cfg), flatten_cfg(h_cfg), flatten_cfg(base_cfg)

    recipe_ok = (
        dense_cfg.MODE == 'dense' and dense_cfg.MODEL.HEAD.NAMES == ['dense']
        and dense_cfg.MODEL.HEAD.LOSS_HEADS == ['dense']
        and list(dense_cfg.MODEL.HEAD.LOSS_FACTORS) == [1.0]
        and list(dense_cfg.MODEL.HEAD.LOSS_NUMS) == [1]
        and dense_cfg.TEST.HEAD == ['dense']
        and dense_cfg.TEST.POSE_PROTOCOL == 'dense_pnp'
        and dense_cfg.EXP_NAME == 'zznet-S_baseline_v3_dense_p_261222_seed2025'
        and dense_cfg.SEED == 2025 and dense_cfg.AUTO_RESUME is False
        and dense_cfg.TRAIN.END_EPOCH == 30
        and dense_cfg.TRAIN.IMAGES_PER_GPU == 32
        and list(dense_cfg.DATASET.INPUT_SIZE) == [448, 448]
        and dense_cfg.TRAIN.OPTIMIZER == 'AdamW'
        and dense_cfg.TRAIN.LR == 1.0e-3 and dense_cfg.TRAIN.WD == 1.0e-4
        and dense_cfg.TRAIN.ADAM_EPS == 1.0e-4
        and dense_cfg.TRAIN.SCHEDULER == 'cosine'
        and dense_cfg.TRAIN.WARMUP_EPOCHS == 1
        and dense_cfg.TRAIN.CLIP_GRAD_NORM == 1.0
        and dense_cfg.TRAIN.AMP_DTYPE == 'bf16'
        and dense_cfg.TRAIN.VALID_FREQ == 5
        and dense_cfg.TRAIN.VALID_FRACTION == 0.1
        and dense_cfg.MODEL.BACKBONE.NAME == 'vitpose_vits16'
        and dense_cfg.MODEL.BACKBONE.VIT_MODEL_NAME == 'deit3_small_patch16_224'
        and not dense_cfg.MIDDLE_SUPERVISION.ENABLE
        and not dense_cfg.CONSISTENCY.ENABLE and not dense_cfg.DISTILL.ENABLE
        and dense_cfg.LOCAL_EXPOSURE.ENABLE
        and dense_cfg.LOCAL_EXPOSURE.REGION == 'surface'
        and dense_cfg.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP is True
        and dense_cfg.AUGMENT.DEEPAUGMENT.SHIFT_ONLY is False
        and dense_cfg.MODEL.NECK.NAME == 'none'
        and dense_cfg.MODEL.PRETRAIN_FILE is None
        and not dense_cfg.DIST.MULTIPROCESSING_DISTRIBUTED
        and dense_cfg.DENSE.NUM_ANCHORS == 64
        and dense_cfg.DENSE.MESH_SHA256.lower() == MESH_SHA
        and dense_cfg.TEST.REPORT_COST is True)
    rec('config_dense_recipe', recipe_ok,
        {'exp_name': dense_cfg.EXP_NAME, 'seed': dense_cfg.SEED})

    d_keys = [k for k in fd if k.startswith(('AUGMENT', 'LOCAL_EXPOSURE'))]
    h_keys = [k for k in fh if k.startswith(('AUGMENT', 'LOCAL_EXPOSURE'))]
    aug_diff = sorted(k for k in d_keys if fd.get(k) != fh.get(k))
    opt_keys = ['TRAIN.END_EPOCH', 'TRAIN.IMAGES_PER_GPU', 'TRAIN.OPTIMIZER',
                'TRAIN.LR', 'TRAIN.WD', 'TRAIN.ADAM_EPS', 'TRAIN.SCHEDULER',
                'TRAIN.WARMUP_EPOCHS', 'TRAIN.CLIP_GRAD_NORM',
                'TRAIN.AMP_DTYPE', 'TRAIN.VALID_FREQ', 'TRAIN.VALID_FRACTION',
                'DATASET.INPUT_SIZE', 'MODEL.BACKBONE.PRETRAINED']
    opt_diff = sorted(k for k in opt_keys if fd.get(k) != fh.get(k))
    rec('config_aug_budget_match_H',
        not aug_diff and set(h_keys) == set(d_keys) and not opt_diff,
        {'aug_diff': aug_diff, 'opt_diff': opt_diff})
    rec('config_historical_paths_unchanged',
        base_cfg.MODE == 'baseline' and base_cfg.TEST.POSE_PROTOCOL == 'spnv3'
        and base_cfg.MODEL.HEAD.NAMES == ['heatmap']
        and h_cfg.MODE == 'research' and h_cfg.TEST.POSE_PROTOCOL == 'spnv3'
        and h_cfg.MODEL.HEAD.NAMES == ['heatmap', 'geom_dir'])
    bad_cases = {
        'baseline_dense_head': lambda: load_cfg(
            'configs/active/zznet-S-baseline.yaml',
            ['MODEL.HEAD.NAMES', "['dense']"]),
        'dense_spnv3': lambda: load_cfg(
            'configs/active/zznet-S-dense-p.yaml',
            ['TEST.POSE_PROTOCOL', 'spnv3']),
        'dense_mid': lambda: load_cfg(
            'configs/active/zznet-S-dense-p.yaml',
            ['MIDDLE_SUPERVISION.ENABLE', 'True']),
        'dense_cons': lambda: load_cfg(
            'configs/active/zznet-S-dense-p.yaml',
            ['CONSISTENCY.ENABLE', 'True']),
        'dense_distill': lambda: load_cfg(
            'configs/active/zznet-S-dense-p.yaml',
            ['DISTILL.ENABLE', 'True']),
        'spnv3_dense_pnp': lambda: load_cfg(
            'configs/active/zznet-S-baseline.yaml',
            ['TEST.POSE_PROTOCOL', 'dense_pnp']),
        'dense_probe': lambda: load_cfg(
            'configs/active/zznet-S-dense-p.yaml',
            ['TEST.PROBE_ENABLE', 'True']),
        'dense_ensemble': lambda: load_cfg(
            'configs/active/zznet-S-dense-p.yaml',
            ['TEST.ENSEMBLE_MODELS', "['x']"]),
        'dense_bad_thresh': lambda: load_cfg(
            'configs/active/zznet-S-dense-p.yaml', ['DENSE.REPROJ_PX', '-1']),
        'dense_bad_anchors': lambda: load_cfg(
            'configs/active/zznet-S-dense-p.yaml', ['DENSE.NUM_ANCHORS', '0']),
        'dense_pretrain_file': lambda: load_cfg(
            'configs/active/zznet-S-dense-p.yaml',
            ['MODEL.PRETRAIN_FILE', '/tmp/x.pth']),
    }
    bad_res = {k: _raises(v) for k, v in bad_cases.items()}
    rec('config_illegal_dense_rejected', all(bad_res.values()), bad_res)

    # Mesh asset.
    mesh_path = _abs(os.path.join(dense_cfg.DATASET.ROOT, dense_cfg.DENSE.MESH))
    actual_sha = sha256_file(mesh_path)
    rec('mesh_hash_matches_config', actual_sha == MESH_SHA,
        {'path': mesh_path, 'sha256': actual_sha,
         'mesh_to_object': MESH_TO_OBJECT.tolist()})
    t0 = time.perf_counter()
    asset = get_dense_asset(dense_cfg)
    asset_ms = (time.perf_counter() - t0) * 1000.0
    asset2 = build_surface_asset(
        mesh_path, expected_sha256=MESH_SHA,
        num_anchors=dense_cfg.DENSE.NUM_ANCHORS,
        num_samples=dense_cfg.DENSE.SAMPLE_POINTS,
        seed=dense_cfg.DENSE.ASSET_SEED, min_radius=dense_cfg.DENSE.MIN_RADIUS)
    rec('asset_deterministic_nonempty',
        asset['asset_sha256'] == asset2['asset_sha256']
        and np.array_equal(asset['anchors'], asset2['anchors'])
        and np.array_equal(asset['radii'], asset2['radii'])
        and np.isfinite(asset['anchors']).all()
        and np.isfinite(asset['radii']).all() and (asset['radii'] > 0).all()
        and int((asset['fragment_counts'] == 0).sum()) == 0
        and float(asset['radii'].min()) >= dense_cfg.DENSE.MIN_RADIUS,
        {'asset_sha256': asset['asset_sha256'], 'build_ms': asset_ms,
         'radii_min': float(asset['radii'].min()),
         'radii_max': float(asset['radii'].max()),
         'fragment_min': int(asset['fragment_counts'].min()),
         'fragment_max': int(asset['fragment_counts'].max())})
    geom = mesh_geometry_summary(asset)
    kp_dist = asset.get('keypoint_surface_distance_m')
    rec('mesh_keypoint_alignment',
        kp_dist is not None and float(np.max(kp_dist)) < 0.02,
        {'max_m': float(np.max(kp_dist)) if kp_dist is not None else None,
         'dist_m': [round(float(v), 5) for v in kp_dist] if kp_dist is not None else None,
         'vertices': geom['vertices'], 'faces': geom['faces'],
         'bounds_min': geom['bounds_min'], 'bounds_max': geom['bounds_max'],
         'surface_area_m2': geom['surface_area_m2'],
         'signed_volume_m3': geom['signed_volume_m3'],
         'edge_hist': geom['edge_incidence_histogram'],
         'manifold_edges_only': geom['manifold_edges_only']})
    pts = np.array([[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.], [0., 2., 0.]])
    fps = deterministic_fps(pts, 3)
    expect_first = int(np.argmax(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))
    rec('fps_deterministic_tie',
        fps.tolist() == deterministic_fps(pts, 3).tolist()
        and fps[0] == expect_first and len(set(fps.tolist())) == 3,
        {'selected': fps.tolist(), 'first': expect_first})
    results['blockers'].append(
        'NeuS mesh reconstruction-data provenance (whether synthetic validation '
        'or HIL material influenced reconstruction) is not documented in the repo; '
        'dataset license file is CC BY-NC-SA 4.0 (speedplusv2/LICENSE.md), mesh-'
        'specific license/provenance unknown. Do not claim pure synthetic '
        'geometry supervision; disclose potential information leakage.')

    # Grid / affine / boundary.
    gp = grid_to_crop_points()
    rec('grid_udp_endpoint',
        np.allclose(gp[0, 0], [0, 0]) and np.allclose(gp[-1, -1], [447, 447])
        and np.allclose(grid_to_crop_coords([[111., 111.]]), [[447., 447.]]),
        {'corner0': gp[0, 0].tolist(), 'corner1': gp[-1, -1].tolist()})
    tpts = np.array([[0., 0.], [123.4, 56.7], [447., 447.]])
    aff_i = (448.0 / 800.0, 448.0 / 800.0, 760.0, 340.0)
    aff_a = (1.3, 0.8, 210.0, 95.0)
    rec('affine_roundtrip_iso_aniso',
        np.allclose(original_to_crop_points(crop_to_original_points(tpts, aff_i), aff_i), tpts)
        and np.allclose(original_to_crop_points(crop_to_original_points(tpts, aff_a), aff_a), tpts))
    cam = load_camera_intrinsics(dense_cfg.DATASET.CAMERA)
    gv = valid_grid_geometry(aff_i, cam, dense_cfg.DATASET.IMAGE_SIZE)
    aff_out = (448.0 / 1000.0, 448.0 / 1000.0, -150.0, -100.0)
    bv = valid_grid_geometry(aff_out, cam, dense_cfg.DATASET.IMAGE_SIZE)
    expect = original_in_image(crop_to_original_points(grid_to_crop_points(), aff_out),
                               dense_cfg.DATASET.IMAGE_SIZE)
    rec('boundary_reflected_padding_excluded',
        gv['valid'].all() and (not bv['valid'].all()) and bv['valid'].any()
        and np.array_equal(bv['valid'], expect),
        {'valid': int(bv['valid'].sum()), 'invalid': int((~bv['valid']).sum())})

    # Artificial mesh raycast front/back, occlusion, positive depth.
    tmp = tempfile.mkdtemp(prefix='zznet_dense_verify_')
    mesh_a = os.path.join(tmp, 'two_planes.obj')
    with open(mesh_a, 'w') as fh:
        fh.write('v -0.6 -0.6 0.5\nv 0.6 -0.6 0.5\nv 0.6 0.6 0.5\nv -0.6 0.6 0.5\n')
        fh.write('v -0.2 -0.2 -0.5\nv 0.2 -0.2 -0.5\nv 0.2 0.2 -0.5\nv -0.2 0.2 -0.5\n')
        fh.write('f 1 2 3\nf 1 3 4\nf 5 6 7\nf 5 7 8\n')
    tiny = build_surface_asset(mesh_a, num_anchors=2, num_samples=128, seed=7,
                               min_radius=1e-4)
    origin = np.array([0., 0., 3.])
    dirs = np.array([[0., 0., -1.], [0.5, 0., -1.]])
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    th, fh_hit = raycast_mesh(tiny, origin, dirs)
    dirs_miss = np.array([[1.0, 1.0, -3.]])
    dirs_miss = dirs_miss / np.linalg.norm(dirs_miss, axis=1, keepdims=True)
    tm, fm = raycast_mesh(tiny, origin, dirs_miss)
    mesh_b = os.path.join(tmp, 'back_only.obj')
    with open(mesh_b, 'w') as fh:
        fh.write('v -0.2 -0.2 -0.5\nv 0.2 -0.2 -0.5\nv 0.2 0.2 -0.5\nv -0.2 0.2 -0.5\n')
        fh.write('f 1 2 3\nf 1 3 4\n')
    back_asset = build_surface_asset(mesh_b, num_anchors=1, num_samples=64,
                                     seed=8, min_radius=1e-4)
    tb, fb_hit = raycast_mesh(back_asset, origin, dirs[:1])
    rec('raycast_front_back_occlusion_miss',
        abs(float(th[0]) - 2.5) < 1e-9
        and abs(float(tb[0]) - 3.5) < 1e-9
        and (not np.isfinite(tm[0])) and fm[0] < 0
        and th[0] < tb[0] and tb[0] > 0,
        {'front_t': float(th[0]), 'back_t': float(tb[0]),
         'miss_face': int(fm[0])})

    # Artificial non-unit pose, nonzero distortion, labeler geometry + decode.
    K = np.array([[800., 0., 960.], [0., 800., 600.], [0., 0., 1.]])
    dist = np.array([-0.12, 0.04, 0.0015, -0.001, 0.0])
    cam_s = {'cameraMatrix': K, 'distCoeffs': dist}
    R_oc = Rot.from_rotvec([0.35, -0.42, 1.05]).as_matrix()
    t_s = np.array([0.06, -0.08, 3.4])
    R_store = R_oc.T
    kp_dummy = np.array([[0.15, 0.35, 0.487], [-0.15, 0.35, 0.487],
                         [0.15, -0.35, 0.487], [-0.15, -0.35, 0.487],
                         [0.15, 0.15, 0.5], [-0.15, 0.15, 0.5],
                         [0.15, -0.15, 0.5], [-0.15, -0.15, 0.5],
                         [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5], [0.5, -0.5, 0.5]])
    uv_d = cv2.projectPoints(kp_dummy.reshape(-1, 1, 3),
                             cv2.Rodrigues(R_oc)[0], t_s, K, dist)[0].reshape(-1, 2)
    box = np.r_[uv_d.min(0), uv_d.max(0)]
    side = max(max(box[2] - box[0], box[3] - box[1]) * 1.2, 1.0)
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    sx = 448.0 / side
    aff_s = (sx, sx, cx - side / 2, cy - side / 2)
    lab = DenseSurfaceLabeler(tiny, cam_s, (1920, 1200))
    out = lab.build_targets(aff_s, R_store, t_s)
    fg = out['fg']
    ys, xs = np.nonzero(fg)
    rec('labeler_masks_and_shapes',
        out['valid'].shape == (112, 112) and out['frag'].shape == (112, 112)
        and out['xyz'].shape == (3, 112, 112) and out['fg_count'] > 0
        and out['fg_count'] <= out['valid_count']
        and np.all(out['valid'][fg])
        and np.all(out['frag'][fg] >= 0) and np.all(out['frag'][fg] < 2)
        and out['xyz'][:, fg].shape[0] == 3,
        {'fg_count': out['fg_count'], 'valid_count': out['valid_count'],
         'fragment_unique': sorted(np.unique(out['frag'][fg]).tolist())})
    if ys.size:
        fi = out['frag'][ys, xs]
        local = out['xyz'][:, ys, xs].T
        decoded = tiny['anchors'][fi] + tiny['radii'][fi, None] * local
        xy = np.stack((xs, ys), axis=-1).astype(np.float64)
        orig_xy = crop_to_original_points(grid_to_crop_coords(xy), aff_s)
        norm_xy = cv2.undistortPoints(
            orig_xy.reshape(-1, 1, 2), K, dist.reshape(-1, 1)).reshape(-1, 2)
        Xcam = decoded @ R_oc.T + t_s[None, :]
        proj_norm = Xcam[:, :2] / Xcam[:, 2:3]
        depth_ok = bool((Xcam[:, 2] > 0).all())
        err_norm = float(np.max(np.abs(proj_norm - norm_xy)))
        qs = Rot.from_matrix(R_oc).as_quat()
        qrepo = np.array([qs[3], qs[0], qs[1], qs[2]])
        proj_orig = project_object_points_original(
            decoded, quat2dcm(qrepo), t_s, cam_s)
        err_pix = float(np.max(np.abs(proj_orig - orig_xy)))
    else:
        depth_ok, err_norm, err_pix = False, float('inf'), float('inf')
    rec('labeler_inverse_decode_depth_projection',
        depth_ok and err_norm < 1e-6 and err_pix < 1e-2,
        {'depth_positive': depth_ok, 'norm_err': err_norm, 'pix_err': err_pix})

    # Decoder channel layout, tie break, top-2 interface, nonfinite cleanup.
    F = int(tiny['num_anchors'])
    grid = 8
    lg = np.full((1 + 4 * F, grid, grid), -20.0, dtype=np.float32)
    pairs = [(6, 7), (6, 6), (5, 7)]
    fg_vals = [0.9, 0.6, 0.8]
    f_pick = [1, 0, 1]
    offs = [np.array([0.1, -0.2, 0.3]), np.array([-0.5, 0.25, 1.0]),
            np.array([0.0, -0.4, 0.2])]
    for (yy, xx), fp, f_idx, off in zip(pairs, fg_vals, f_pick, offs):
        lg[0, yy, xx] = np.log(fp / (1 - fp))
        lg[1:1 + F, yy, xx] = 0.0
        lg[1 + f_idx, yy, xx] = 5.0
        lg[1 + F + 3 * f_idx:1 + F + 3 * f_idx + 3, yy, xx] = off
    params = _params_from_cfg(dense_cfg)
    dec = decode_dense_logits(
        lg, tiny['anchors'], tiny['radii'], aff_s,
        camera=cam_s, image_size=(1920, 1200), grid_size=grid,
        input_size=448, fg_threshold=0.5, max_candidates=2, topk=2)
    probs = np.exp(5.0) / (np.exp(5.0) + max(F - 1, 0))
    order = sorted(range(3), key=lambda i: (-(fg_vals[i] * probs),
                                            pairs[i][0] * grid + pairs[i][1]))
    top = pairs[order[0]]
    exp_xyz = tiny['anchors'][f_pick[order[0]]] + \
        tiny['radii'][f_pick[order[0]]] * offs[order[0]]
    rec('decoder_channel_layout_ranking_top2',
        len(dec['pixel_yx']) == 2
        and int(dec['pixel_yx'][0][1]) * grid + int(dec['pixel_yx'][0][0])
        == top[1] * grid + top[0]
        and np.allclose(dec['xyz'][0], exp_xyz, atol=1e-5)
        and dec['top2']['xyz'].shape == (2, 2, 3)
        and dec['score'][0] >= dec['score'][1],
        {'pixel_yx': dec['pixel_yx'].tolist(),
         'score': dec['score'].tolist()})
    lg_bad = lg.copy()
    lg_bad[0, pairs[0][0], pairs[0][1]] = np.nan
    dec_bad = decode_dense_logits(
        lg_bad, tiny['anchors'], tiny['radii'], aff_s, camera=cam_s,
        image_size=(1920, 1200), grid_size=grid, input_size=448,
        fg_threshold=0.5, max_candidates=10, topk=1)
    rec('decoder_nonfinite_pixel_cleanup',
        dec_bad['logits_nonfinite'] is True
        and all((int(x), int(y)) != pairs[0] for x, y in dec_bad['pixel_yx']))

    # PnP: collinear/insufficient rejection, known pose recovery, planar allowed,
    # anisotropic camera conversion, non-finite cleanup, determinism.
    P = np.array([[i * 0.1, 0., 0.] for i in range(8)])
    uv0 = np.zeros((8, 2))
    col = solve_dense_pose_from_correspondences(
        uv0, uv0, P, aff_i, cam_s, image_id='col')
    few = solve_dense_pose_from_correspondences(
        uv0[:5], uv0[:5], P[:5], aff_i, cam_s, image_id='few')
    rng = np.random.default_rng(1234)
    Pn = rng.normal(size=(24, 3)) * np.array([0.35, 0.25, 0.15])
    Pn[:, 2] = 0.0
    R_obj = Rot.from_rotvec([0.55, -0.7, 1.3]).as_matrix()
    t_true = np.array([0.12, -0.18, 2.6])
    uv_o = cv2.projectPoints(Pn.reshape(-1, 1, 3), cv2.Rodrigues(R_obj)[0],
                             t_true, K, dist)[0].reshape(-1, 2)
    qs = Rot.from_matrix(R_obj).as_quat()
    qgt = np.array([qs[3], qs[0], qs[1], qs[2]])
    sols = {}
    for name, aff in (('iso', aff_i), ('aniso', aff_a)):
        sol = solve_dense_pose_from_correspondences(
            original_to_crop_points(uv_o, aff), uv_o, Pn, aff, cam_s,
            image_id='known')
        eq = error_orientation(sol['q'], qgt, 'quaternion') if sol['q'] is not None else float('inf')
        et = error_translation(sol['t'], t_true) if sol['t'] is not None else float('inf')
        rec(f'pnp_known_pose_{name}',
            not sol['reject'] and sol['planar'] and eq < 1e-3 and et < 1e-4
            and sol['coord_mode'] == ('original' if name == 'iso' else 'crop_updated_K'),
            {'err_q_deg': eq, 'err_t_m': et, 'inliers': sol['n_inliers'],
             'refine': sol['refinement_reason'], 'coord_mode': sol['coord_mode'],
             'threshold': sol['ransac_threshold']})
        sols[name] = sol
    rec('pnp_rejects_collinear_insufficient',
        col['reject'] and col['failure_code'] == FAIL_DEGENERATE_COLLINEAR
        and few['failure_code'] == FAIL_INSUFFICIENT_CORRESPONDENCES,
        {'col': col['failure_reason'], 'few': few['failure_reason']})
    uv_bad = uv_o.copy()
    uv_bad[0] = np.nan
    s1 = solve_dense_pose_from_correspondences(
        original_to_crop_points(uv_bad, aff_i), uv_bad, Pn, aff_i, cam_s,
        image_id='det')
    s2 = solve_dense_pose_from_correspondences(
        original_to_crop_points(uv_bad, aff_i), uv_bad, Pn, aff_i, cam_s,
        image_id='det')
    rec('pnp_nonfinite_cleanup_deterministic',
        not s1['reject'] and np.array_equal(s1['q'], s2['q'])
        and np.array_equal(s1['t'], s2['t']),
        {'q_equal': bool(np.array_equal(s1['q'], s2['q']))})

    # Loss tests.
    torch.manual_seed(7)
    B, Fl, H, W = 2, 2, 2, 2
    pred = torch.randn(B, 1 + 4 * Fl, H, W, requires_grad=True)
    valid = torch.tensor([[[True, True], [True, True]],
                          [[True, True], [True, False]]])
    fg = torch.tensor([[[True, True], [False, False]],
                       [[False, False], [False, False]]])
    frag = torch.tensor([[[0, 1], [0, 0]], [[1, 0], [0, 0]]], dtype=torch.long)
    xyz = torch.randn(B, 3, H, W)
    lfn = DenseSurfaceLoss(num_fragments=Fl, beta=1.0)
    loss = lfn(pred, valid, fg, frag, xyz)
    man = _manual_loss(pred, valid, fg, frag, xyz)
    comp = lfn.last_components
    rec('loss_masked_reduction_and_counts',
        abs(float(loss.detach()) - float(man.detach())) < 1e-6
        and comp['sample_count'] == B and comp['valid_counts'] == 7
        and comp['fg_counts'] == 2 and comp['xyz_valid_counts'] == 6
        and comp['empty_fg_samples'] == 1 and comp['empty_valid_samples'] == 0,
        {'loss': float(loss.detach()), 'manual': float(man.detach()),
         'counts': {k: comp[k] for k in ('valid_counts', 'fg_counts',
                                         'xyz_valid_counts',
                                         'empty_fg_samples',
                                         'empty_valid_samples')}})
    loss.backward()
    g = pred.grad
    go = g[:, 1 + Fl:].reshape(B, Fl, 3, H, W)
    rec('loss_gradient_finite_and_gt_fragment_only',
        torch.isfinite(g).all().item()
        and float(go[0, 0, :, 0, 1].abs().sum()) < 1e-7
        and float(go[0, 1, :, 0, 0].abs().sum()) < 1e-7
        and float(go[0, 0, :, 0, 0].abs().sum()) > 0
        and float(go[0, 1, :, 0, 1].abs().sum()) > 0
        and float(go[1].abs().sum()) == 0.0,
        {'grad_norm': float(g.norm())})
    p0 = torch.randn(1, 1 + 4 * Fl, H, W, requires_grad=True)
    z = torch.zeros(1, H, W, dtype=torch.bool)
    l0f = DenseSurfaceLoss(num_fragments=Fl)
    l0 = l0f(p0, z, z, torch.zeros(1, H, W, dtype=torch.long),
             torch.zeros(1, 3, H, W))
    l0.backward()
    rec('loss_all_invalid_zero_connected',
        all(float(l0f.last_components[k]) == 0.0
            for k in ('dense_fg', 'dense_frag', 'dense_xyz'))
        and l0.requires_grad and torch.isfinite(p0.grad).all().item()
        and float(p0.grad.abs().sum()) == 0.0)

    # Head / model checks.
    c_test = dense_cfg.clone()
    c_test.defrost()
    c_test.MODEL.BACKBONE.PRETRAINED = None
    c_test.freeze()
    head = DenseSurfaceHead(8, c_test)
    feat = torch.randn(2, 8, 4, 4)
    hout = head([feat])
    with torch.autocast('cpu', dtype=torch.bfloat16):
        hbf = head([feat])
    rec('head_257_channels_linear_bf16',
        head.head.out_channels == 257 and isinstance(head.head, nn.Conv2d)
        and hout.shape == (2, 257, 16, 16)
        and hbf.dtype == torch.bfloat16 and torch.isfinite(hbf).all().item(),
        {'channels': int(head.head.out_channels), 'bf16_dtype': str(hbf.dtype)})
    model = build_spnv2(c_test)
    tgt = {
        'dense_valid': torch.ones(1, 112, 112, dtype=torch.bool),
        'dense_fg': torch.zeros(1, 112, 112, dtype=torch.bool),
        'dense_frag': torch.zeros(1, 112, 112, dtype=torch.long),
        'dense_xyz': torch.zeros(1, 3, 112, 112),
    }
    tgt['dense_fg'][:, 20:60, 20:60] = True
    tgt['dense_frag'][:, 20:60, 20:60] = 1
    im = torch.randn(1, 3, 448, 448)
    model.train()
    t0 = time.perf_counter()
    lf, items = model(im, is_train=True, gpu=torch.device('cpu'), **tgt)
    lf.backward()
    fwd_ms = (time.perf_counter() - t0) * 1000.0
    bg = any(p.grad is not None and float(p.grad.abs().sum()) > 0
             for p in model.backbone.parameters())
    hg = any(p.grad is not None and float(p.grad.abs().sum()) > 0
             for p in model.heads.parameters())
    rec('model_train_forward_items_grads',
        torch.isfinite(lf).item() and bg and hg
        and set(('dense', 'dense_fg', 'dense_frag', 'dense_xyz')).issubset(items)
        and abs(float(lf) - (float(items['dense_fg']) +
                             float(items['dense_frag']) +
                             float(items['dense_xyz']))) < 1e-4,
        {'loss': float(lf), 'items': {k: float(v) for k, v in items.items()},
         'fwd_bwd_cpu_ms': fwd_ms})
    model.eval()
    with torch.no_grad():
        oe = model(im, is_train=False, gpu=torch.device('cpu'))
    rec('model_eval_output_no_targets',
        len(oe) == 1 and oe[0].shape == (1, 257, 112, 112)
        and torch.isfinite(oe[0]).all().item(),
        {'shape': list(oe[0].shape)})
    es = model.dense_head().pop_epoch_tb_metrics()
    rec('model_epoch_counts_stats',
        es.get('train/dense_sample_count') == 1
        and es.get('train/dense_valid_count') == 112 * 112
        and es.get('train/dense_fg_valid_count') == 40 * 40
        and 'train/dense_empty_sample_ratio' in es, es)
    et = {
        'dense_valid': torch.zeros(1, 112, 112, dtype=torch.bool),
        'dense_fg': torch.zeros(1, 112, 112, dtype=torch.bool),
        'dense_frag': torch.zeros(1, 112, 112, dtype=torch.long),
        'dense_xyz': torch.zeros(1, 3, 112, 112),
    }
    model.train()
    rec('head_all_empty_batch_raises',
        _raises(lambda: model(im, is_train=True, gpu=torch.device('cpu'), **et),
                (RuntimeError,)))

    # Evaluation path integration with synthetic logits + GT only for scoring.
    F_a = int(dense_cfg.DENSE.NUM_ANCHORS)
    anch, rad = asset['anchors'], asset['radii']
    K2 = np.array([[900., 0., 960.], [0., 900., 600.], [0., 0., 1.]])
    d2 = np.array([-0.08, 0.02, 0.0005, -0.0005, 0.0])
    cam2 = {'cameraMatrix': K2, 'distCoeffs': d2}
    R2 = Rot.from_rotvec([0.25, -0.35, 0.9]).as_matrix()
    t2 = np.array([0.05, -0.04, 3.2])
    sx2 = 448.0 / 760.0
    aff2 = (sx2, sx2, 700.0, 300.0)
    pix = [(20, 24), (22, 54), (24, 84), (50, 22), (52, 52), (54, 82),
           (78, 26), (80, 56), (82, 86), (34, 34), (66, 66), (40, 70)]
    xy_g = np.asarray([[x, y] for y, x in pix], dtype=np.float64)
    orig_xy = crop_to_original_points(grid_to_crop_coords(xy_g), aff2)
    norm_xy = cv2.undistortPoints(
        orig_xy.reshape(-1, 1, 2), K2, d2.reshape(-1, 1)).reshape(-1, 2)
    oo, dd, _, _ = rays_object_frame(R2.T, t2, norm_xy)
    n_pl = np.array([0.15, -0.2, 1.0])
    n_pl = n_pl / np.linalg.norm(n_pl)
    depth = (0.35 - oo @ n_pl) / (dd @ n_pl)
    okd = np.isfinite(depth) & (depth > 1e-4)
    pts_o = oo[None, :] + depth[okd, None] * dd[okd]
    pix = [pix[i] for i in np.flatnonzero(okd)]
    lg2 = np.full((1, 1 + 4 * F_a, 112, 112), -20.0, dtype=np.float32)
    for (yy, xx), pt in zip(pix, pts_o):
        lg2[0, 0, yy, xx] = 10.0
        lg2[0, 1:1 + F_a, yy, xx] = 0.0
        lg2[0, 1, yy, xx] = 10.0
        lg2[0, 1 + F_a:1 + F_a + 3, yy, xx] = ((pt - anch[0]) / rad[0]).astype(np.float32)
    qs = Rot.from_matrix(R2).as_quat()
    qrepo = np.array([qs[3], qs[0], qs[1], qs[2]])
    teval = {
        'domain': ['synthetic'], 'imgpath': ['fake_0001.jpg'],
        'quaternion': torch.from_numpy(qrepo.astype(np.float32)).unsqueeze(0),
        'translation': torch.from_numpy(t2.astype(np.float32)).unsqueeze(0),
        'roi_affine': torch.tensor(aff2, dtype=torch.float32).unsqueeze(0),
    }
    loader = _DummyLoader(torch.zeros(1, 3, 448, 448), teval)
    ecfg = dense_cfg.clone()
    ecfg.defrost()
    ecfg.TEST.IMAGES_PER_GPU = 1
    ecfg.VERBOSE = False
    ecfg.freeze()
    import dataset.target_generators.dense_generator as dgm
    orig_build = dgm.DenseSurfaceLabeler.build_targets
    called = {'n': 0}

    def _guard(self, *a, **k):
        called['n'] += 1
        raise RuntimeError('GT dense label generation must not run at eval')

    dgm.DenseSurfaceLabeler.build_targets = _guard
    try:
        with tempfile.TemporaryDirectory() as td:
            _, vm = _do_valid_dense(
                0, ecfg, _DummyDenseModel(torch.from_numpy(lg2)), loader,
                cam2, None, valid_fraction=None, log_dir=td,
                device=torch.device('cpu'), phase='Testing',
                save_artifacts=True, return_metrics=True, show_progress=False)
            files = []
            for dp, _, fns in os.walk(td):
                files += [os.path.relpath(os.path.join(dp, f), td) for f in fns]
    finally:
        dgm.DenseSurfaceLabeler.build_targets = orig_build
    rec('eval_no_gt_labels_known_pose_artifacts',
        called['n'] == 0 and vm['n'] == 1 and vm['n_valid'] == 1
        and vm['reject'] == 0 and vm['coverage'] == 1.0
        and vm['heat_eR'] < 1e-2
        and any(f.endswith('per_sample_performance.mat') for f in files)
        and any(f.endswith('dense_solver.json') for f in files)
        and any(f.endswith('mean_performance.txt') for f in files),
        {'n': vm['n'], 'valid': vm['n_valid'], 'reject': vm['reject'],
         'heat_eR_deg': vm['heat_eR'], 'files': sorted(files)})
    bad_model = _DummyDenseModel(torch.full((1, 1 + 4 * F_a, 112, 112), -10.0))
    with tempfile.TemporaryDirectory() as td:
        _, bm = _do_valid_dense(
            0, ecfg, bad_model, loader, cam2, None, valid_fraction=None,
            log_dir=td, device=torch.device('cpu'), phase='Testing',
            save_artifacts=True, return_metrics=True, show_progress=False)
        sj = None
        for dp, _, fns in os.walk(td):
            if 'dense_solver.json' in fns:
                sj = os.path.join(dp, 'dense_solver.json')
        with open(sj, encoding='utf-8') as f:
            payload = json.load(f)
    rec('eval_invalid_sample_not_zero_filled',
        bm['n'] == 1 and bm['reject'] == 1 and bm['n_valid'] == 0
        and bm['coverage'] == 0.0 and payload['coverage'] == 0.0
        and payload['full_failure_rate'] == 1.0
        and payload['E_q_deg_raw_valid_mean'] is None,
        {'metrics': bm, 'reasons': payload['failure_reasons']})

    # Deferred D2-B pipeline preserves dense targets / deterministic seed.
    from utils.style_pipeline import StyleBeforeAugment
    obj = StyleBeforeAugment.__new__(StyleBeforeAugment)
    obj._d2_stats = None
    obj.seed = 12345

    class _Fut(object):
        def result(self):
            return (torch.arange(3 * 4 * 4, dtype=torch.uint8).reshape(3, 4, 4),
                    np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32) * 448.0,
                    {'d2': None, 'stack': None})

    pt = {'boundingbox': torch.tensor([[1., 2., 3., 4.]]),
          'surface_map': torch.zeros(1, 4, 4, dtype=torch.uint8),
          'keypoints': torch.zeros(1, 11, 2),
          'dense_valid': torch.ones(1, 112, 112, dtype=torch.bool),
          'dense_fg': torch.zeros(1, 112, 112, dtype=torch.bool),
          'dense_frag': torch.zeros(1, 112, 112, dtype=torch.long),
          'dense_xyz': torch.zeros(1, 3, 112, 112),
          'dense_label_ms': torch.tensor([1.5]),
          'imgpath': ['x.png'], 'domain': ['synthetic']}
    im2, to = obj._collect([_Fut()], pt, None)
    rec('deferred_d2_preserves_dense_targets',
        'surface_map' not in to and 'dense_valid' in to
        and 'dense_fg' in to and 'dense_frag' in to and 'dense_xyz' in to
        and to['imgpath'] == ['x.png'] and to['domain'] == ['synthetic']
        and np.allclose(to['dense_xyz'], 0) and im2.shape == (1, 3, 4, 4)
        and obj._image_seed(5, 7) == (int(obj.seed) * 1000003 + 5 * 4096 + 7) % (2 ** 31),
        {'keys': sorted(to.keys())})

    results['static_estimates'] = {
        'note': 'static estimates only; not measured runtime/GPU memory',
        'dense_output_batch32_fp32_mb': 32 * 257 * 112 * 112 * 4 / 1024.0 ** 2,
        'dense_target_batch32_mb': 32 * 112 * 112 * (1 + 1 + 8 + 12) / 1024.0 ** 2,
        'label_ms_artificial_pose': out['label_ms'],
        'raycast_ms_artificial_pose': out['raycast_ms'],
        'asset_build_ms_first_call': asset_ms,
        'asset_sha256': asset['asset_sha256'],
    }
    results['dense_params'] = {
        'total': int(sum(p.numel() for p in model.parameters())),
        'backbone': int(sum(p.numel() for p in model.backbone.parameters())),
        'head': int(sum(p.numel() for p in model.heads.parameters())),
    }
    results['ok'] = bool(ok)
    results['passed'] = sum(1 for v in results['checks'].values() if v['pass'])
    results['total'] = len(results['checks'])
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='results/diagnostics/dense_p_verify/summary.json')
    args = ap.parse_args()
    res = build_checks()
    out = _abs(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({'ok': res['ok'], 'passed': res['passed'],
                      'total': res['total'], 'out': out,
                      'blockers': res['blockers']}, ensure_ascii=False))
    if not res['ok']:
        for k, v in res['checks'].items():
            if not v['pass']:
                print('FAILED:', k, v['detail'])
        sys.exit(1)


if __name__ == '__main__':
    main()
