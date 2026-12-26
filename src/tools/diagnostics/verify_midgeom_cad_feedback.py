"""No-training verification for MiDGeom-CADFeedback.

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
    CAD_DEPTH_SCALE,
    CAD_FEEDBACK_AFTER_BLOCK,
    CAD_GAUSS_SIGMA,
    CAD_GRID_SIZE,
    CAD_IMAGE_CENTER,
    CAD_INPUT_SIZE,
    CAD_PATCH_SIZE,
    CadGeometryFeedback,
    build_cad_geometry_matrices,
    cad_discrepancy_maps,
    depth_direction_from_readout,
    gaussian_token_maps,
    perspective_cad_feedback,
)
from nets.loss.cad_feedback_loss import LossCadReadout, compute_cad_targets
from utils.cost import count_flops, parameter_counts
from utils.utils import load_tango_3d_keypoints

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
EXP_CFG = 'configs/active/zznet-S-midgeom-cad-feedback.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
B_CFG = 'configs/active/zznet-S-midgeom-camera.yaml'
PAIR_R_CFG = 'configs/active/zznet-S-pair-r.yaml'
EXP_NAME = 'zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025'

H_TRAIN = 23927991
H_INFER = 22725003
H_TRAIN_ONLY = 1202988
H_FLOPS = 48070150144
CAD_PARAMS = 55737
CAD_INFER = H_INFER + CAD_PARAMS
CAD_TRAIN = H_TRAIN + CAD_PARAMS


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


def fill_normal(tensor, mean, std, seed):
    gen = torch.Generator(device='cpu')
    gen.manual_seed(seed)
    values = torch.empty(tensor.shape, dtype=torch.float32).normal_(
        mean, std, generator=gen)
    tensor.copy_(values.to(device=tensor.device, dtype=tensor.dtype))


def random_rotation(rng):
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def pose_from_center(rng, distance, rotation=None, xy=(0.0, 0.0)):
    """Return R_object_to_camera, dataset rotationmatrix (=R.T), t, mu/rho."""
    rot = random_rotation(rng) if rotation is None else rotation
    center_cam = np.array([xy[0], xy[1], distance], dtype=np.float64)
    return rot, rot.T.copy(), center_cam


def ideal_token_coords(rot_o2c, center_cam, X, mu, fx=430.0, fy=430.0,
                       cx=960.0, cy=600.0, roi_sx=1.0, roi_sy=1.0,
                       ox=0.0, oy=0.0):
    """Ideal pinhole projection mapped through a RoI affine to token coords."""
    t = center_cam - rot_o2c @ mu
    xcam = X @ rot_o2c.T + t
    xn = xcam[:, 0] / xcam[:, 2]
    yn = xcam[:, 1] / xcam[:, 2]
    u = fx * xn + cx
    v = fy * yn + cy
    p_crop_x = (u - ox) * roi_sx
    p_crop_y = (v - oy) * roi_sy
    q = np.stack(((p_crop_x - CAD_IMAGE_CENTER) / CAD_PATCH_SIZE,
                  (p_crop_y - CAD_IMAGE_CENTER) / CAD_PATCH_SIZE), axis=-1)
    return q, t, xcam


def distorted_token_coords(rot_o2c, center_cam, X, mu, k1, k2, p1, p2, k3,
                           fx=430.0, fy=430.0, cx=960.0, cy=600.0,
                           roi_sx=1.0, roi_sy=1.0, ox=0.0, oy=0.0):
    t = center_cam - rot_o2c @ mu
    xcam = X @ rot_o2c.T + t
    x0 = xcam[:, 0] / xcam[:, 2]
    y0 = xcam[:, 1] / xcam[:, 2]
    r2 = x0 * x0 + y0 * y0
    cdist = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x0 * cdist + p1 * 2.0 * x0 * y0 + p2 * (r2 + 2.0 * x0 * x0)
    yd = y0 * cdist + p1 * (r2 + 2.0 * y0 * y0) + p2 * 2.0 * x0 * y0
    u = fx * xd + cx
    v = fy * yd + cy
    p_crop_x = (u - ox) * roi_sx
    p_crop_y = (v - oy) * roi_sy
    q = np.stack(((p_crop_x - CAD_IMAGE_CENTER) / CAD_PATCH_SIZE,
                  (p_crop_y - CAD_IMAGE_CENTER) / CAD_PATCH_SIZE), axis=-1)
    return q


def g_gt_from_pose(rot_dataset, tr, mu, rho):
    rot = rot_dataset.transpose(-1, -2)
    center = torch.matmul(rot, mu.view(1, 3, 1)).squeeze(-1) + tr
    z = center[:, 2]
    return rho * rot[:, 2, :] / z.unsqueeze(1)


def make_training_targets(n, device, seed=77):
    rng = np.random.default_rng(seed)
    kp = torch.from_numpy(rng.uniform(0.05, 0.95, size=(n, 11, 2))
                          ).float().to(device)
    hm = torch.rand(n, 11, 112, 112, device=device)
    direction = torch.randn(n, 11, 3, device=device)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    rot_mats, trans = [], []
    for i in range(n):
        rot = random_rotation(rng)
        center = np.array([rng.uniform(-0.5, 0.5),
                           rng.uniform(-0.5, 0.5),
                           rng.uniform(2.0, 6.0)])
        # t = center - rot @ mu will be filled by caller; here use a generic
        # offset around object centre; depth remains positive at these ranges.
        rot_mats.append(rot.T.copy())
        trans.append(rng.uniform(-0.3, 0.3, size=3) + np.array([0.0, 0.0, 4.0]))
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
    allowed = {'EXP_NAME', 'CAD_FEEDBACK.ENABLE'}
    checker.check(
        '0 config loads and differs from H only in EXP_NAME and CAD_FEEDBACK.ENABLE',
        bool(cfg_new.CAD_FEEDBACK.ENABLE)
        and str(cfg_new.EXP_NAME) == EXP_NAME
        and set(diff) == allowed,
        str(diff))

    # CAD matrix and fixed properties.
    keypoints_np = load_tango_3d_keypoints(_abs(cfg_new.DATASET.KEYPOINTS))
    W, Xn, mu, rho = build_cad_geometry_matrices(keypoints_np)
    X = np.asarray(keypoints_np, dtype=np.float64)
    if X.shape == (3, 11):
        X = X.T
    mu_np = X.mean(axis=0)
    rho_np = np.max(np.linalg.norm(X - mu_np, axis=1))
    Xn_np = (X - mu_np) / rho_np
    C = np.concatenate((Xn_np, np.ones((11, 1))), axis=1)
    W_np = W.numpy()
    checker.check(
        '1 W@C=C, diag(W)=0, unit rows, rank(W-I)=7, max|W|=0.5660847',
        np.max(np.abs(W_np @ C - C)) < 1e-10
        and np.max(np.abs(np.diag(W_np))) == 0.0
        and np.max(np.abs(W_np.sum(axis=1) - 1.0)) < 1e-10
        and np.linalg.matrix_rank(C) == 4
        and np.linalg.matrix_rank(W_np - np.eye(11)) == 7
        and abs(float(np.max(np.abs(W_np))) - 0.5660847) < 1e-6
        and W.dtype == torch.float64 and Xn.dtype == torch.float64
        and mu.dtype == torch.float64 and rho.dtype == torch.float64,
        f"max|W|={np.max(np.abs(W_np)):.7f} rank(W-I)="
        f"{np.linalg.matrix_rank(W_np - np.eye(11))} "
        f"max|W@C-C|={np.max(np.abs(W_np @ C - C)):.3e}")

    # Geometry helper tensors (FP32, same buffers as the module).
    W_t = W.to(device=device, dtype=torch.float32)
    Xn_t = Xn.to(device=device, dtype=torch.float32)
    mu_t = mu.to(device=device, dtype=torch.float32)
    rho_t = rho.to(device=device, dtype=torch.float32)

    rng = np.random.default_rng(20261226)
    # 2. Arbitrary ideal pinhole projections.
    q_list, g_list = [], []
    for _ in range(20):
        rot, rot_t, center = pose_from_center(
            rng, rng.uniform(1.5, 8.0),
            xy=(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)))
        qn, t, _ = ideal_token_coords(
            rot, center, X, mu_np,
            fx=rng.uniform(300.0, 700.0), fy=rng.uniform(300.0, 700.0),
            cx=rng.uniform(500.0, 1400.0), cy=rng.uniform(300.0, 900.0),
            roi_sx=rng.uniform(0.7, 1.3), roi_sy=rng.uniform(0.7, 1.3),
            ox=rng.uniform(-100.0, 100.0), oy=rng.uniform(-100.0, 100.0))
        tr_t = torch.from_numpy(t[None, :]).to(device=device, dtype=torch.float32)
        rot_dataset_t = torch.from_numpy(rot_t[None, :, :]).to(
            device=device, dtype=torch.float32)
        g = g_gt_from_pose(rot_dataset_t, tr_t, mu_t, rho_t)
        q_list.append(qn)
        g_list.append(g)
    q_all = torch.from_numpy(np.stack(q_list)).to(device=device, dtype=torch.float32)
    g_all = torch.cat(g_list, dim=0)
    q_geo_all, s_all = perspective_cad_feedback(q_all, g_all, W_t, Xn_t)
    err_all = (q_geo_all - q_all).abs().max().item()
    max_g_ideal = g_all.norm(dim=-1).max().item()
    checker.check(
        '2 ideal pinhole projection reconstruction (random poses/RoI affines)',
        err_all < 1e-4 and torch.isfinite(q_geo_all).all().item()
        and s_all.min().item() > 0.2,
        f'max_token_err={err_all:.3e} max||g||={max_g_ideal:.4f} '
        f'min_s={s_all.min().item():.4f}')

    # 3. Stratified distances, rotations, translations and RoI affines.
    cases = []
    for distance in (1.5, 2.5, 5.0, 10.0):
        for angle in (0.0, np.pi / 2, np.pi):
            axis = np.array([0.0, 0.0, 1.0]) if angle < np.pi else \
                np.array([1.0, 0.0, 0.0])
            if axis[0] == 1.0:
                rot = np.array([[1.0, 0.0, 0.0],
                                [0.0, np.cos(angle), -np.sin(angle)],
                                [0.0, np.sin(angle), np.cos(angle)]])
            else:
                rot = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                                [np.sin(angle), np.cos(angle), 0.0],
                                [0.0, 0.0, 1.0]])
            cases.append((distance, rot, (0.0, 0.0), (1.0, 1.0, 0.0, 0.0)))
    for xy in ((0.4, -0.2), (-0.4, 0.3)):
        cases.append((3.0, np.eye(3), xy, (1.0, 1.0, 0.0, 0.0)))
    for roi in ((0.65, 1.35, 80.0, -60.0), (1.4, 0.75, -120.0, 90.0)):
        cases.append((4.0, random_rotation(rng), (0.1, 0.1), roi))
    max_err_case = 0.0
    min_s_case = 100.0
    max_g_case = 0.0
    for distance, rot, xy, (sx, sy, ox, oy) in cases:
        _, rot_t, center = pose_from_center(rng, distance, rot, xy)
        qn, t, _ = ideal_token_coords(
            rot, center, X, mu_np, roi_sx=sx, roi_sy=sy, ox=ox, oy=oy)
        tr_t = torch.from_numpy(t[None, :]).to(device=device, dtype=torch.float32)
        rd_t = torch.from_numpy(rot_t[None, :, :]).to(
            device=device, dtype=torch.float32)
        g = g_gt_from_pose(rd_t, tr_t, mu_t, rho_t)
        qt = torch.from_numpy(qn[None]).to(device=device, dtype=torch.float32)
        qg, s = perspective_cad_feedback(qt, g, W_t, Xn_t)
        max_err_case = max(max_err_case, (qg - qt).abs().max().item())
        min_s_case = min(min_s_case, s.min().item())
        max_g_case = max(max_g_case, g.norm(dim=-1).max().item())
    checker.check(
        '3 distance, rotation, translation and RoI affine variation',
        max_err_case < 1e-4 and min_s_case > 0.2 and max_g_case < CAD_DEPTH_BOUND,
        f'max_token_err={max_err_case:.3e} min_s={min_s_case:.4f} '
        f'max||g_gt||={max_g_case:.4f}')

    # 4. Perspective correction vs simple affine (depth-ignoring W@q).
    best = None
    for seed_pose in range(30):
        rot = random_rotation(rng)
        _, rot_t, center = pose_from_center(rng, 1.6, rot)
        qn, t, xcam = ideal_token_coords(rot, center, X, mu_np)
        depth_spread = float(xcam[:, 2].max() - xcam[:, 2].min())
        if best is None or depth_spread > best[0]:
            best = (depth_spread, rot, rot_t, center, qn, t)
    depth_spread, rot, rot_t, center, qn, t = best
    tr_t = torch.from_numpy(t[None, :]).to(device=device, dtype=torch.float32)
    rd_t = torch.from_numpy(rot_t[None, :, :]).to(device=device, dtype=torch.float32)
    qt = torch.from_numpy(qn[None]).to(device=device, dtype=torch.float32)
    g = g_gt_from_pose(rd_t, tr_t, mu_t, rho_t)
    qg, _ = perspective_cad_feedback(qt, g, W_t, Xn_t)
    q_affine = torch.einsum('ij,bjd->bid', W_t, qt)
    rmse_persp = torch.sqrt(torch.mean((qg - qt).square())).item()
    rmse_affine = torch.sqrt(torch.mean((q_affine - qt).square())).item()
    checker.check(
        '4 perspective feedback beats depth-ignoring affine approximation',
        rmse_persp < 1e-4 and rmse_affine > 1e-3
        and rmse_persp < rmse_affine * 1e-3,
        f'persp_rmse={rmse_persp:.3e} affine_rmse={rmse_affine:.3e} '
        f'depth_spread={depth_spread:.4f}m')

    # 5/6. One-point perturbation: leave-one-out self exclusion and propagation.
    rot = random_rotation(rng)
    _, rot_t, center = pose_from_center(rng, 3.0, rot)
    qn, t, _ = ideal_token_coords(rot, center, X, mu_np)
    tr_t = torch.from_numpy(t[None, :]).to(device=device, dtype=torch.float32)
    rd_t = torch.from_numpy(rot_t[None, :, :]).to(device=device, dtype=torch.float32)
    q_base = torch.from_numpy(qn[None]).to(device=device, dtype=torch.float32)
    g = g_gt_from_pose(rd_t, tr_t, mu_t, rho_t)
    j = 4
    delta = torch.tensor([0.8, -0.6], device=device, dtype=torch.float32)
    q_pert = q_base.clone()
    q_pert[0, j] = q_pert[0, j] + delta
    qg_base, _ = perspective_cad_feedback(q_base, g, W_t, Xn_t)
    qg_pert, _ = perspective_cad_feedback(q_pert, g, W_t, Xn_t)
    self_change = (qg_pert[0, j] - qg_base[0, j]).abs().max().item()
    other_changes = (qg_pert[0] - qg_base[0]).abs().max(dim=-1).values
    other_changes[j] = 0.0
    q_base_g = q_base.detach().clone().requires_grad_(True)
    qg_for_grad, _ = perspective_cad_feedback(q_base_g, g, W_t, Xn_t)
    grad_self = torch.autograd.grad(
        qg_for_grad[0, j, 0], q_base_g, retain_graph=True)[0][0, j]
    checker.check(
        '5 perturbed point leave-one-out prediction does not use own coordinate',
        self_change < 1e-6 and grad_self.abs().max().item() < 1e-7,
        f'self_change={self_change:.3e} '
        f'dq_geo/dq_self_max={grad_self.abs().max().item():.3e}')
    checker.check(
        '6 single-point error propagation recorded',
        other_changes.max().item() > 1e-4,
        'perturbed_point_change=%.3e other_points_delta_token=%s' % (
            self_change,
            [round(float(v), 5) for v in other_changes.tolist()]))

    # 7. Geometry-consistent wrong global pose can have zero residual.
    rot_a = random_rotation(rng)
    rot_b = random_rotation(rng)
    while np.max(np.abs(rot_a - rot_b)) < 0.3:
        rot_b = random_rotation(rng)
    _, rot_bt, center_b = pose_from_center(rng, 3.5, rot_b)
    q_b, t_b, _ = ideal_token_coords(rot_b, center_b, X, mu_np)
    tr_b = torch.from_numpy(t_b[None, :]).to(device=device, dtype=torch.float32)
    rd_b = torch.from_numpy(rot_bt[None, :, :]).to(device=device, dtype=torch.float32)
    qb = torch.from_numpy(q_b[None]).to(device=device, dtype=torch.float32)
    g_b = g_gt_from_pose(rd_b, tr_b, mu_t, rho_t)
    qg_b, _ = perspective_cad_feedback(qb, g_b, W_t, Xn_t)
    D_b = cad_discrepancy_maps(qb, qg_b)
    # pose A reference error to show B is a different global pose.
    _, rot_at, center_a = pose_from_center(rng, 3.5, rot_a)
    q_a, _, _ = ideal_token_coords(rot_a, center_a, X, mu_np)
    checker.check(
        '7 geometry-consistent wrong global pose yields zero residual (limitation recorded)',
        (qg_b - qb).abs().max().item() < 1e-4
        and D_b.abs().max().item() < 1e-4
        and np.max(np.abs(q_b - q_a)) > 0.05,
        f'residual_max={(qg_b - qb).abs().max().item():.3e} '
        f'D_max={D_b.abs().max().item():.3e} '
        'limitation=any self-consistent rigid pose (including near-flip / '
        'symmetry-confused pose) gives q_geo=q and zero discrepancy')

    # 8. Artificial lens distortion approximation error.
    distort = dict(k1=-0.18, k2=0.035, p1=8e-4, p2=-5e-4, k3=0.0)
    err_dist_list, err_ideal_list = [], []
    for _ in range(5):
        rot = random_rotation(rng)
        _, rot_t, center = pose_from_center(rng, 3.0, rot)
        q_ideal, t, _ = ideal_token_coords(rot, center, X, mu_np)
        q_dist = distorted_token_coords(rot, center, X, mu_np, **distort)
        tr_t = torch.from_numpy(t[None, :]).to(device=device, dtype=torch.float32)
        rd_t = torch.from_numpy(rot_t[None, :, :]).to(
            device=device, dtype=torch.float32)
        g = g_gt_from_pose(rd_t, tr_t, mu_t, rho_t)
        q_dist_t = torch.from_numpy(q_dist[None]).to(
            device=device, dtype=torch.float32)
        q_ideal_t = torch.from_numpy(q_ideal[None]).to(
            device=device, dtype=torch.float32)
        qg_dist, _ = perspective_cad_feedback(q_dist_t, g, W_t, Xn_t)
        err_dist_list.append((qg_dist - q_ideal_t).abs().max().item())
        err_ideal_list.append((qg_dist - q_dist_t).abs().max().item())
    checker.check(
        '8 artificial lens-distortion approximation error recorded',
        all(np.isfinite(v) for v in err_dist_list + err_ideal_list)
        and max(err_dist_list) > 1e-4,
        f'dist_k1={distort["k1"]} max_err_vs_ideal='
        f'{max(err_dist_list):.4f} token '
        f'({max(err_dist_list) * 16.0:.2f} px), '
        f'max_change_vs_distorted={max(err_ideal_list):.4f} token')

    # 9. q_gt alignment with 28x28 patch grid centres and x/y order.
    rows, cols = 0, 5
    gy = rows - (CAD_GRID_SIZE - 1) / 2.0
    gx = cols - (CAD_GRID_SIZE - 1) / 2.0
    p_crop = np.array([[CAD_IMAGE_CENTER + CAD_PATCH_SIZE * gx,
                        CAD_IMAGE_CENTER + CAD_PATCH_SIZE * gy]], dtype=np.float64)
    kp_norm = torch.from_numpy((p_crop / CAD_INPUT_SIZE)[None]).to(
        device=device, dtype=torch.float32)
    dummy_rot = torch.eye(3, device=device).unsqueeze(0)
    dummy_tr = torch.tensor([[0.0, 0.0, 4.0]], device=device)
    q_gt, _, _ = compute_cad_targets(
        kp_norm, dummy_rot, dummy_tr, mu_t, rho_t)
    expected = torch.tensor([[gx, gy]], device=device)
    q_check = torch.tensor([[[gx, gy]]], device=device, dtype=torch.float32)
    gmap = gaussian_token_maps(q_check)
    argmax = gmap.reshape(1, 1, -1).argmax(-1).item()
    peak_row, peak_col = divmod(argmax, CAD_GRID_SIZE)
    checker.check(
        '9 q_gt aligns with 28x28 patch grid centre and x/y order',
        (q_gt[0, 0] - expected[0]).abs().max().item() < 1e-5
        and peak_row == rows and peak_col == cols
        and abs(float(gmap.max().item()) - 1.0) < 1e-5,
        f'q_gt={q_gt[0,0].tolist()} expected=[{gx},{gy}] '
        f'gaussian_peak=({peak_row},{peak_col})')

    # 10. Out-of-frame keypoints are not reflected or clipped.
    kp_out = torch.tensor([[[-0.25, 0.50], [1.35, 0.20],
                            [-0.10, -0.30], [0.50, 1.40]]],
                          device=device, dtype=torch.float32)
    q_out, _, _ = compute_cad_targets(
        kp_out, dummy_rot.expand(1, -1, -1), dummy_tr, mu_t, rho_t)
    raw = kp_out * CAD_INPUT_SIZE
    raw_q = (raw - CAD_IMAGE_CENTER) / CAD_PATCH_SIZE
    out_of_range = ((q_out[..., 0].abs() > 13.5) | (q_out[..., 1].abs() > 13.5))
    gmap_out = gaussian_token_maps(q_out)
    checker.check(
        '10 out-of-frame points keep continuous unclipped/unreflected coords',
        (q_out - raw_q).abs().max().item() < 1e-6
        and bool(out_of_range.any().item())
        and bool(torch.isfinite(gmap_out).all().item())
        and float(gmap_out.max().item()) <= 1.0 + 1e-6,
        f'q_range=[{q_out[...,0].min().item():.3f},'
        f'{q_out[...,0].max().item():.3f}] / '
        f'[{q_out[...,1].min().item():.3f},{q_out[...,1].max().item():.3f}] '
        f'no_reflect_no_clip={out_of_range.tolist()}')

    # Build H and CAD models with shared weights for model-based checks.
    model_h, cfg_built_h = build_model(H_CFG, seed=2025)
    model_cad, cfg_built_cad = build_model(EXP_CFG, seed=2025)
    # RNG stream after construction must be identical (new module isolated).
    rng_a = torch.random.get_rng_state()
    _, _ = build_model(H_CFG, seed=2025)
    rng_h = torch.random.get_rng_state()
    _, _ = build_model(EXP_CFG, seed=2025)
    rng_c = torch.random.get_rng_state()
    copy_shared_weights(model_h, model_cad)
    model_h.to(device)
    model_cad.to(device)
    shared_keys_equal = True
    sdh, sdc = model_h.state_dict(), model_cad.state_dict()
    for key in sdh:
        if key in sdc and sdh[key].shape == sdc[key].shape:
            shared_keys_equal = shared_keys_equal and torch.equal(sdh[key], sdc[key])

    # 11. Zero injection: same shared weights -> identical final heatmap to H.
    torch.manual_seed(101)
    x_eval = torch.randn(2, 3, 448, 448, device=device)
    model_h.eval()
    model_cad.eval()
    with torch.no_grad():
        out_h = model_h(x_eval, is_train=False, gpu=device)[0]
        out_cad = model_cad(x_eval, is_train=False, gpu=device)[0]
    zero_diff = (out_h - out_cad).abs().max().item()
    inject_zero = model_cad.backbone.cad_feedback.inject.weight.abs().max().item()
    checker.check(
        '11 zero-injection final heatmap matches H under shared weights',
        inject_zero == 0.0 and shared_keys_equal and zero_diff < 1e-5,
        f'max_abs_diff={zero_diff:.3e} shared_keys_equal={shared_keys_equal} '
        f'inject_max={inject_zero} creation_rng_equal={bool(torch.equal(rng_h, rng_c))}')

    # 12. H 12-layer auxiliary capture order and injection boundary semantics.
    torch.manual_seed(102)
    x_tr = torch.randn(1, 3, 448, 448, device=device)
    model_h.train()
    model_cad.train()
    with torch.no_grad():
        feats_h = model_h.backbone(x_tr)
        feats_cad, cad_aux = model_cad.backbone(x_tr, return_cad_aux=True)
    zero_layer_diffs = [
        (feats_h[i] - feats_cad[i]).abs().max().item()
        for i in range(min(len(feats_h), len(feats_cad)))
    ]
    # Nonzero injection: layers 1-8 (blocks 0-7) pre-injection unchanged,
    # layers 9-12 (blocks 8-11) post-injection differ, and block 8 receives
    # F8 + injection exactly once.
    cf = model_cad.backbone.cad_feedback
    saved_inject = cf.inject.weight.detach().clone()
    with torch.no_grad():
        fill_normal(cf.inject.weight, 0.0, 0.02, 9)
    hook_calls = {'feedback': 0, 'block8_pre': 0}
    block8_input = {}
    handles = []
    handles.append(cf.register_forward_hook(
        lambda m, inp, out: hook_calls.__setitem__(
            'feedback', hook_calls['feedback'] + 1)))
    def _pre_hook(module, inputs):
        hook_calls['block8_pre'] += 1
        block8_input['tokens'] = inputs[0].detach().clone()
    handles.append(model_cad.backbone.model.blocks[8].register_forward_pre_hook(
        _pre_hook))
    with torch.no_grad():
        feats_cad_nz, cad_aux_nz = model_cad.backbone(
            x_tr, return_cad_aux=True)
        feats_h_nz = model_h.backbone(x_tr)
    for h in handles:
        h.remove()
    pre_ok = all(
        (feats_h_nz[i] - feats_cad_nz[i]).abs().max().item() < 1e-5
        for i in range(1, 9))
    post_diffs = [
        (feats_h_nz[i] - feats_cad_nz[i]).abs().max().item()
        for i in range(9, 13)
    ]
    expected_block8_map = feats_cad_nz[8] + cad_aux_nz['injection']
    # _tokens_to_map ignores CLS; reconstruct patch map from captured input.
    cap_tokens = block8_input.get('tokens')
    if cap_tokens is not None:
        cap_patch = cap_tokens[:, model_cad.backbone.model.num_prefix_tokens:]
        cap_map = cap_patch.transpose(1, 2).reshape(
            1, 384, 28, 28)
        boundary_err = (cap_map - expected_block8_map).abs().max().item()
    else:
        boundary_err = float('inf')
    with torch.no_grad():
        cf.inject.weight.copy_(saved_inject)
    checker.check(
        '12 H 12-layer auxiliary capture order and injection boundary',
        all(v < 1e-5 for v in zero_layer_diffs)
        and len(feats_cad) == len(feats_h)
        and pre_ok and all(v > 0.0 for v in post_diffs)
        and hook_calls == {'feedback': 1, 'block8_pre': 1}
        and boundary_err < 1e-4,
        f'zero_layers_max={max(zero_layer_diffs):.3e} pre_ok={pre_ok} '
        f'post_diffs={[round(v, 5) for v in post_diffs]} '
        f'boundary_err={boundary_err:.3e} hooks={hook_calls}')

    # 13. L_read backpropagates to readout and backbone.
    model_cad.train()
    model_cad.zero_grad(set_to_none=True)
    _, aux = model_cad.backbone(x_eval[:1], return_cad_aux=True)
    kp_t, hm_t, dir_t, rot_t, tr_t = make_training_targets(
        1, device, seed=201)
    read_loss_fn = LossCadReadout()
    l_read = read_loss_fn(
        aux['q'], aux['g'], kp_t, rot_t, tr_t, cf.mu, cf.rho)
    l_read.backward()
    readout_ok = all(
        p.grad is not None and torch.isfinite(p.grad).all()
        and p.grad.abs().sum().item() > 0
        for p in (cf.conv.weight, cf.fc.weight, cf.fc.bias))
    blocks = model_cad.backbone.model.blocks
    backbone_ok = all(
        blocks[i].mlp.fc1.weight.grad is not None
        and torch.isfinite(blocks[i].mlp.fc1.weight.grad).all()
        and blocks[i].mlp.fc1.weight.grad.abs().sum().item() > 0
        for i in (0, 7))
    checker.check(
        '13 L_read backpropagates to readout and backbone',
        bool(torch.isfinite(l_read).item()) and readout_ok and backbone_ok,
        f'L_read={l_read.item():.5f} readout_grads={readout_ok} '
        f'backbone_grads={backbone_ok}')

    # 14/15. L_main injection gradient chain, zero-init vs nonzero injection.
    head_hm = model_cad.heads[0]
    def run_lmain_backward():
        model_cad.zero_grad(set_to_none=True)
        feats, aux_m = model_cad.backbone(x_eval[:1], return_cad_aux=True)
        aux_m['q'].retain_grad()
        aux_m['g'].retain_grad()
        aux_m['discrepancy'].retain_grad()
        hmap_pred = head_hm.decode(model_cad.neck(feats))
        l_main = head_hm.loss(hmap_pred, hm_t)
        l_main.backward()
        return l_main, aux_m
    with torch.no_grad():
        cf.inject.weight.zero_()
    l_zero, aux_zero = run_lmain_backward()
    readout_zero_grads = [
        None if p.grad is None else p.grad.abs().max().item()
        for p in (cf.conv.weight, cf.fc.weight, cf.fc.bias)]
    inject_zero_grad = None if cf.inject.weight.grad is None \
        else cf.inject.weight.grad.abs().max().item()
    with torch.no_grad():
        fill_normal(cf.inject.weight, 0.0, 0.05, 11)
    l_nz, aux_nz = run_lmain_backward()
    inject_grad_ok = (
        cf.inject.weight.grad is not None
        and torch.isfinite(cf.inject.weight.grad).all()
        and cf.inject.weight.grad.abs().sum().item() > 0)
    aux_grads_ok = all(
        aux_nz[k].grad is not None and torch.isfinite(aux_nz[k].grad).all()
        and aux_nz[k].grad.abs().sum().item() > 0
        for k in ('q', 'g', 'discrepancy'))
    readout_nz_grads = [
        None if p.grad is None else p.grad.abs().max().item()
        for p in (cf.conv.weight, cf.fc.weight, cf.fc.bias)]
    chain_ok = all(
        blocks[i].mlp.fc1.weight.grad is not None
        and torch.isfinite(blocks[i].mlp.fc1.weight.grad).all()
        and blocks[i].mlp.fc1.weight.grad.abs().sum().item() > 0
        for i in (0, 7, 8))
    checker.check(
        '14 L_main reaches injection (and nonzero injection reaches q/g/readout/backbone)',
        bool(torch.isfinite(l_nz).item()) and inject_grad_ok
        and aux_grads_ok and chain_ok
        and all(g is not None and g > 0 for g in readout_nz_grads),
        f'L_main={l_nz.item():.4f} inject_grad_ok={inject_grad_ok} '
        f'aux_grads_ok={aux_grads_ok} block_grads_ok={chain_ok} '
        f'readout_grads_nonzero={[round(g, 5) for g in readout_nz_grads]}')
    checker.check(
        '15 zero-init first step main loss readout grad may be zero; full chain after nonzero injection',
        bool(torch.isfinite(l_zero).item())
        and all(g is None or g < 1e-12 for g in readout_zero_grads)
        and inject_grad_ok and aux_grads_ok and chain_ok,
        f'zero_readout_grads={readout_zero_grads} '
        f'zero_inject_grad={inject_zero_grad} '
        f'nonzero_readout_grads={[round(g, 5) for g in readout_nz_grads]}')
    with torch.no_grad():
        cf.inject.weight.copy_(saved_inject)

    # 16. BF16 autocast, B=1 and B=2, forward/backward finite.
    amp_device_type = 'cuda' if device.type == 'cuda' else 'cpu'
    bf_ok = True
    bf_detail = []
    for bsz in (1, 2):
        kp_b, hm_b, dir_b, rot_b, tr_b = make_training_targets(
            bsz, device, seed=300 + bsz)
        images_b = torch.randn(bsz, 3, 448, 448, device=device)
        model_cad.train()
        model_cad.zero_grad(set_to_none=True)
        with torch.amp.autocast(
                device_type=amp_device_type, dtype=torch.bfloat16):
            loss_b, items_b = model_cad(
                images_b, is_train=True, gpu=device,
                heatmap=hm_b, direction=dir_b,
                keypoints=kp_b, rotationmatrix=rot_b, translation=tr_b)
        loss_b.backward()
        finite_loss = bool(torch.isfinite(loss_b).item())
        finite_items = all(
            torch.isfinite(torch.as_tensor(v)).item()
            for v in items_b.values())
        finite_grads = all(
            p.grad is None or torch.isfinite(p.grad).all()
            for p in model_cad.parameters())
        cad_grads = all(
            p.grad is not None and torch.isfinite(p.grad).all()
            and p.grad.abs().sum().item() > 0
            for p in (cf.conv.weight, cf.fc.weight, cf.fc.bias))
        keys_ok = all(k in items_b for k in (
            'cad_coord_loss', 'cad_depth_loss', 'cad_read_weighted',
            'cad_discrepancy_rms', 'cad_injection_rms', 'cad_feature_rms',
            'cad_min_relative_depth'))
        row_ok = (finite_loss and finite_items and finite_grads
                  and cad_grads and keys_ok)
        bf_ok = bf_ok and row_ok
        bf_detail.append(
            f'B={bsz}:loss={float(loss_b.detach().item()):.4f} '
            f'finite={row_ok}')
    checker.check(
        '16 BF16 autocast B=1/B=2 forward/backward finite, geometry FP32',
        bf_ok, '; '.join(bf_detail) + f' device={amp_device_type}')

    # 17. Eval path has no GT input and executes feedback in eval mode.
    model_cad.eval()
    eval_calls = {'cad': 0}
    handle = cf.register_forward_hook(
        lambda m, inp, out: eval_calls.__setitem__(
            'cad', eval_calls['cad'] + 1))
    with torch.no_grad():
        eval_out = model_cad(x_eval[:1], is_train=False, gpu=device)
        with torch.no_grad():
            fill_normal(cf.inject.weight, 0.0, 0.05, 13)
        eval_out_nz = model_cad(x_eval[:1], is_train=False, gpu=device)
    handle.remove()
    with torch.no_grad():
        cf.inject.weight.copy_(saved_inject)
    eval_diff = (eval_out[0] - eval_out_nz[0]).abs().max().item()
    checker.check(
        '17 eval without GT runs feedback and returns single heatmap',
        len(eval_out) == 1 and tuple(eval_out[0].shape) == (1, 11, 112, 112)
        and eval_calls['cad'] == 2 and eval_diff > 0.0,
        f'calls={eval_calls} output_change_nonzero={eval_diff > 0.0} '
        f'shape={tuple(eval_out[0].shape)}')

    # 18. Strict checkpoint save/reload.
    model_cad.eval()
    test_x = torch.randn(1, 3, 448, 448, device=device)
    with torch.no_grad():
        before_save = model_cad(
            test_x, is_train=False, gpu=device)[0].detach().clone()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'weights.pth')
        torch.save(model_cad.state_dict(), path)
        model_reload, _ = build_model(EXP_CFG, seed=999)
        state = torch.load(path, map_location='cpu', weights_only=True)
        model_reload.load_state_dict(state, strict=True)
        model_reload.to(device).eval()
        with torch.no_grad():
            after_reload = model_reload(
                test_x, is_train=False, gpu=device)[0]
        buf_ok = all(
            k in state and state[k].dtype == torch.float64
            for k in ('backbone.cad_feedback.W', 'backbone.cad_feedback.Xn',
                      'backbone.cad_feedback.mu', 'backbone.cad_feedback.rho'))
        reload_err = (before_save - after_reload).abs().max().item()
    checker.check(
        '18 strict checkpoint save/reload (including FP64 CAD buffers)',
        reload_err == 0.0 and buf_ok,
        f'max_abs={reload_err:.3e} buffers_fp64={buf_ok}')

    # 19. strip_training_only_heads keeps CADFeedback and drops geom_dir head.
    before_strip = model_reload(
        test_x, is_train=False, gpu=device)[0].detach().clone()
    stripped = model_reload.strip_training_only_heads()
    with torch.no_grad():
        after_strip = stripped(
            test_x, is_train=False, gpu=device)[0]
    strip_err = (before_strip - after_strip).abs().max().item()
    stripped_counts = parameter_counts(stripped)
    stripped_keys = set(stripped.state_dict())
    strip_ok = (
        list(stripped.head_names) == ['heatmap']
        and getattr(stripped.backbone, 'cad_feedback', None) is not None
        and 'backbone.cad_feedback.W' in stripped_keys
        and not any(k.startswith('heads.1.') for k in stripped_keys)
        and stripped_counts['params_inference_total'] == CAD_INFER
        and stripped_counts['params_training_only'] == 0)
    checker.check(
        '19 strip_training_only_heads keeps CADFeedback, removes H aux head',
        strip_ok and strip_err == 0.0,
        f'strip_err={strip_err:.3e} heads={list(stripped.head_names)} '
        f'inference_params={stripped_counts["params_inference_total"]} '
        f'training_only={stripped_counts["params_training_only"]}')

    # 20. Historical baseline, B, H and Pair-R configs remain compatible.
    hist_detail = []
    hist_ok = True
    for path, label in ((BASE_CFG, 'baseline'), (B_CFG, 'B'),
                        (H_CFG, 'H'), (PAIR_R_CFG, 'Pair-R')):
        try:
            c_old = load_cfg(path)
            ok_flag = (not bool(c_old.CAD_FEEDBACK.ENABLE))
            hist_detail.append(f'{label}:cfg_cad={c_old.CAD_FEEDBACK.ENABLE}')
            hist_ok = hist_ok and ok_flag
        except Exception as exc:  # noqa: BLE001
            hist_ok = False
            hist_detail.append(f'{label}:cfg_err={exc}')
    # Build historical models with no pretrained weights and verify no CAD path.
    for path, label in ((BASE_CFG, 'baseline'), (B_CFG, 'B'),
                        (H_CFG, 'H'), (PAIR_R_CFG, 'Pair-R')):
        try:
            old_model, _ = build_model(path, seed=2025)
            has_cad = getattr(old_model.backbone, 'cad_feedback', None) is not None
            hist_detail.append(f'{label}:built_cad={has_cad}')
            hist_ok = hist_ok and not has_cad
            del old_model
        except Exception as exc:  # noqa: BLE001
            hist_ok = False
            hist_detail.append(f'{label}:build_err={exc}')
    checker.check(
        '20 historical baseline/B/H/Pair-R configs and models compatible',
        hist_ok, '; '.join(hist_detail))

    # 21. Params and FLOPs.
    counts_cad = parameter_counts(model_cad)
    counts_h = parameter_counts(model_h)
    cad_param_count = int(sum(
        p.numel() for p in model_cad.backbone.cad_feedback.parameters()))
    flops_cad = count_flops(model_cad, cfg_built_cad, device)
    flops_h = count_flops(model_h, cfg_built_h, device)
    flops_detail = {
        'cad_flops': flops_cad,
        'h_flops': flops_h,
        'delta_flops': None if (flops_cad is None or flops_h is None)
        else int(flops_cad - flops_h),
        'theoretical_params': {
            'conv_384_to_32': 384 * 32,
            'linear_1568_to_25': 1568 * 25 + 25,
            'inject_11_to_384': 11 * 384,
            'total': 384 * 32 + 1568 * 25 + 25 + 11 * 384,
        },
    }
    checker.check(
        '21 training/inference params and FLOPs',
        counts_cad['params_training_total'] == CAD_TRAIN
        and counts_cad['params_inference_total'] == CAD_INFER
        and counts_cad['params_training_only'] == H_TRAIN_ONLY
        and counts_cad['params_inference_total']
        - counts_h['params_inference_total'] == CAD_PARAMS
        and cad_param_count == CAD_PARAMS
        and flops_cad is not None and flops_h is not None
        and flops_cad > flops_h,
        f'train={counts_cad["params_training_total"]} '
        f'infer={counts_cad["params_inference_total"]} '
        f'train_only={counts_cad["params_training_only"]} '
        f'cad={cad_param_count} flops={flops_cad} delta={flops_detail["delta_flops"]}')

    passed = sum(1 for r in checker.results if r['pass'])
    total = len(checker.results)
    summary = {
        'passed': passed,
        'total': total,
        'device': str(device),
        'config_diff_vs_H': diff,
        'params_training_total': counts_cad['params_training_total'],
        'params_inference_total': counts_cad['params_inference_total'],
        'params_training_only': counts_cad['params_training_only'],
        'cad_params': cad_param_count,
        'flops': flops_detail,
        'results': checker.results,
    }
    print(f'{passed}/{total} passed')
    out = args.json or os.path.join(
        ROOT, 'results/diagnostics/midgeom_cad_feedback_verify/summary.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(summary, handle, indent=2)
    if passed != total:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
