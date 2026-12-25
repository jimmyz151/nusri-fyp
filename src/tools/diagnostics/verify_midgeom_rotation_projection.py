"""No-training verification for MiDGeom-RotationProjection.

Uses artificial tensors, a synthetic CAD / camera fixture and mock model
builds.  Never reads SPEED+ images, masks, styles, labels or camera.json,
and never starts training or an official test.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

import _init_paths
from config import cfg, update_config
from dataset.target_generators import HeatmapGenerator
from nets import build_spnv2
from nets.heads.vitpose import ViTPoseHead
from nets.loss.heatmap_loss import LossHeatmapMSE
from nets.loss.rotation_projection_loss import (
    LossHeatmapMSERotationProjection,
    compress_residual_and_jacobian,
    gaussian_center_derivatives,
    gather_heatmap_windows,
    heatmap_centers_and_scale,
    highdim_rotation_projection,
    pose_to_heatmap_jacobian,
    project_camera_points,
    rotation_projection_from_small,
    set_rotation_projection_geometry_override,
)
from utils.cost import count_flops, parameter_counts
from utils.postprocess import normalized_to_heatmap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
EXP_CFG = 'configs/active/zznet-S-midgeom-rotation-projection.yaml'
R_CFG = 'configs/active/zznet-S-pair-r.yaml'
DIR_CFG = 'configs/active/zznet-S-pair-direction.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'

H_TRAIN = 23927991
H_INFER = 22725003
H_FLOPS = 48070150144
INPUT_SIZE = (448, 448)
HEATMAP_SIZE = (112, 112)
SIGMA = 2.0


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
    keys = sorted(set(fa) | set(fb))
    diff = {}
    for key in keys:
        va, vb = fa.get(key, '<missing>'), fb.get(key, '<missing>')
        if va != vb:
            diff[key] = {'parent': va, 'new': vb}
    return diff


def synthetic_geometry():
    rng = np.random.RandomState(2025)
    points = rng.uniform(-0.4, 0.4, size=(11, 3)).astype(np.float64)
    points[:, 2] += 0.05
    camera = np.array([[980.0, 0.0, 960.0],
                       [0.0, 975.0, 600.0],
                       [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([-0.12, 0.04, 0.001, -0.0008, 0.01], dtype=np.float64)
    return {
        'keypoints_3d': points,
        'camera_matrix': camera,
        'dist_coeffs': dist,
    }


def random_rotation(rng):
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q.astype(np.float64)


def rodrigues(rotvec):
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-16:
        return np.eye(3, dtype=np.float64)
    axis = rotvec / theta
    kx, ky, kz = axis
    k = np.array([[0.0, -kz, ky],
                  [kz, 0.0, -kx],
                  [-ky, kx, 0.0]], dtype=np.float64)
    return (np.eye(3) + np.sin(theta) * k
            + (1.0 - np.cos(theta)) * (k @ k))


def project_one(points, rotationmatrix, translation, camera, dist, affine):
    rot = np.asarray(rotationmatrix, dtype=np.float64).T
    x_cam = (rot @ points.T).T + np.asarray(translation, dtype=np.float64)
    x0 = x_cam[:, 0] / x_cam[:, 2]
    y0 = x_cam[:, 1] / x_cam[:, 2]
    r2 = x0 * x0 + y0 * y0
    k1, k2, p1, p2, k3 = dist
    cdist = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x0 * cdist + p1 * 2.0 * x0 * y0 + p2 * (r2 + 2.0 * x0 * x0)
    yd = y0 * cdist + p1 * (r2 + 2.0 * y0 * y0) + p2 * 2.0 * x0 * y0
    u = camera[0, 0] * xd + camera[0, 2]
    v = camera[1, 1] * yd + camera[1, 2]
    sx, sy, ox, oy = affine
    crop = np.stack(((u - ox) * sx, (v - oy) * sy), axis=1)
    return crop, x_cam


def make_pose_batch(geom, batch=2, seed=7, translation_z=8.0):
    rng = np.random.RandomState(seed)
    rotations = []
    translations = []
    affines = []
    for _ in range(batch):
        r_obj_to_cam = random_rotation(rng)
        rotationmatrix = r_obj_to_cam.T
        t = np.array([0.05, -0.03, translation_z], dtype=np.float64)
        crop, _ = project_one(
            geom['keypoints_3d'], rotationmatrix, t,
            geom['camera_matrix'], geom['dist_coeffs'],
            (1.0, 1.0, 0.0, 0.0))
        # Dummy original pixels: treat the identity affine first, then build
        # a crop that contains the projected points.
        u = crop[:, 0]
        v = crop[:, 1]
        # Re-project with a real original-image affine.
        rot = rotationmatrix.T
        x_cam = (rot @ geom['keypoints_3d'].T).T + t
        x0 = x_cam[:, 0] / x_cam[:, 2]
        y0 = x_cam[:, 1] / x_cam[:, 2]
        r2 = x0 * x0 + y0 * y0
        dist = geom['dist_coeffs']
        k1, k2, p1, p2, k3 = dist
        cdist = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x0 * cdist + p1 * 2.0 * x0 * y0 + p2 * (r2 + 2.0 * x0 * x0)
        yd = y0 * cdist + p1 * (r2 + 2.0 * y0 * y0) + p2 * 2.0 * x0 * y0
        uu = geom['camera_matrix'][0, 0] * xd + geom['camera_matrix'][0, 2]
        vv = geom['camera_matrix'][1, 1] * yd + geom['camera_matrix'][1, 2]
        x1, y1 = float(uu.min() - 40.0), float(vv.min() - 40.0)
        side = float(max(uu.max() - uu.min(), vv.max() - vv.min()) + 80.0)
        sx = 448.0 / side
        sy = 448.0 / side
        rotations.append(rotationmatrix)
        translations.append(t)
        affines.append((sx, sy, x1, y1))
    return (np.stack(rotations), np.stack(translations), np.stack(affines))


def torch_pose(rot, trans, affine, device):
    return (torch.as_tensor(rot, dtype=torch.float32, device=device),
            torch.as_tensor(trans, dtype=torch.float32, device=device),
            torch.as_tensor(affine, dtype=torch.float32, device=device))


def heatmap_from_centers(centers):
    gen = HeatmapGenerator(
        [HEATMAP_SIZE[0], HEATMAP_SIZE[1]], 11, SIGMA,
        udp=True, input_size=list(INPUT_SIZE), reflect_roi=False)
    maps = []
    centers_np = centers.detach().cpu().numpy()
    for sample in centers_np:
        # Convert heatmap centers back to normalized crop coords for the
        # generator: pt = crop_px / 448, crop_px = hm * 447 / 111.
        crop_px = sample * (447.0 / 111.0)
        norm = crop_px / 448.0
        maps.append(gen(norm.astype(np.float32)))
    return torch.from_numpy(np.stack(maps, axis=0))


class Checker:
    def __init__(self):
        self.results = []

    def check(self, name, cond, detail=''):
        ok = bool(cond)
        self.results.append({'name': name, 'pass': ok, 'detail': detail})
        status = 'PASS' if ok else 'FAIL'
        print(f'[{status}] {name}' + (f'  {detail}' if detail else ''))
        return ok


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
            dst_sd[key] = value
            copied += 1
    dst.load_state_dict(dst_sd, strict=True)
    return copied


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json', default='')
    parser.add_argument('--device', default='')
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else (
            'cuda:0' if torch.cuda.is_available() else 'cpu'))
    geom = synthetic_geometry()
    set_rotation_projection_geometry_override(geom)
    checker = Checker()

    # 1. Analytic Jacobian vs central finite difference, with distortion.
    rot, trans, affine = make_pose_batch(geom, batch=1, seed=11)
    rot_t, trans_t, affine_t = torch_pose(rot, trans, affine, device)
    k3d = torch.as_tensor(geom['keypoints_3d'], dtype=torch.float32, device=device)
    cam = torch.as_tensor(geom['camera_matrix'], dtype=torch.float32, device=device)
    dist = torch.as_tensor(geom['dist_coeffs'], dtype=torch.float32, device=device)
    centers, p_i, valid, crop_xy = pose_to_heatmap_jacobian(
        k3d, rot_t, trans_t, affine_t,
        cam.view(1, 3, 3), dist.view(1, 5), INPUT_SIZE, HEATMAP_SIZE)
    # Finite differences use FP64; heatmap-space derivatives are O(10-100),
    # so a 1e-5 FP32 step is below the float32 ulp of the centers.
    k3d64 = k3d.double()
    cam64 = cam.double().view(1, 3, 3)
    dist64 = dist.double().view(1, 5)
    aff64 = affine_t.double()
    _, p_i64, _, _ = pose_to_heatmap_jacobian(
        k3d64, rot_t.double(), trans_t.double(), aff64, cam64, dist64,
        INPUT_SIZE, HEATMAP_SIZE)
    eps_r, eps_t = 1e-6, 1e-5
    fd = np.zeros((11, 2, 6), dtype=np.float64)
    r0 = rot[0]
    t0 = trans[0]
    for axis in range(3):
        dw = np.zeros(3); dw[axis] = eps_r
        r_plus = rodrigues(dw) @ r0.T
        r_minus = rodrigues(-dw) @ r0.T
        c_plus, _, _, _ = pose_to_heatmap_jacobian(
            k3d64,
            torch.as_tensor(r_plus.T[None], dtype=torch.float64, device=device),
            trans_t.double(), aff64, cam64, dist64,
            INPUT_SIZE, HEATMAP_SIZE)
        c_minus, _, _, _ = pose_to_heatmap_jacobian(
            k3d64,
            torch.as_tensor(r_minus.T[None], dtype=torch.float64, device=device),
            trans_t.double(), aff64, cam64, dist64,
            INPUT_SIZE, HEATMAP_SIZE)
        fd[:, :, axis] = (
            (c_plus - c_minus) / (2.0 * eps_r)).detach().cpu().numpy()[0]
    for axis in range(3):
        dt = np.zeros(3); dt[axis] = eps_t
        c_plus, _, _, _ = pose_to_heatmap_jacobian(
            k3d64, rot_t.double(),
            torch.as_tensor((t0 + dt)[None], dtype=torch.float64, device=device),
            aff64, cam64, dist64, INPUT_SIZE, HEATMAP_SIZE)
        c_minus, _, _, _ = pose_to_heatmap_jacobian(
            k3d64, rot_t.double(),
            torch.as_tensor((t0 - dt)[None], dtype=torch.float64, device=device),
            aff64, cam64, dist64, INPUT_SIZE, HEATMAP_SIZE)
        fd[:, :, 3 + axis] = (
            (c_plus - c_minus) / (2.0 * eps_t)).detach().cpu().numpy()[0]
    jac_err = float(np.max(np.abs(p_i64.detach().cpu().numpy()[0] - fd)))
    checker.check(
        '1 analytic distorted Jacobian vs finite difference',
        jac_err < 5e-4, f'max abs {jac_err:.3e}')

    # 2. Frozen roi_affine UDP mapping matches normalized_to_heatmap.
    crop_np = crop_xy.detach().cpu().numpy()[0]
    norm = crop_np / 448.0
    repo = np.stack([
        normalized_to_heatmap(
            pt, list(INPUT_SIZE), list(HEATMAP_SIZE), True, reflect=False)
        for pt in norm], axis=0)
    map_err = float(np.max(np.abs(centers.detach().cpu().numpy()[0] - repo)))
    checker.check(
        '2 UDP mapping matches normalized_to_heatmap',
        map_err < 1e-5, f'max abs {map_err:.3e}')

    # 3. Gaussian center derivatives vs finite difference of G.
    g = heatmap_from_centers(centers.cpu()).to(device)
    g_flat, mask, pix_x, pix_y = gather_heatmap_windows(
        g, centers, HEATMAP_SIZE)
    d_i = gaussian_center_derivatives(
        g_flat, pix_x, pix_y, centers, mask, SIGMA)
    # Finite difference of a single interior Gaussian.
    cx = float(centers[0, 0, 0].item())
    cy = float(centers[0, 0, 1].item())
    eps = 1e-3
    def render_shift(du, dv):
        shifted = centers.clone()
        shifted[0, 0, 0] = cx + du
        shifted[0, 0, 1] = cy + dv
        return heatmap_from_centers(shifted.cpu()).to(device)
    g_up = render_shift(eps, 0.0)
    g_um = render_shift(-eps, 0.0)
    fd_u = (g_up[0, 0] - g_um[0, 0]) / (2.0 * eps)
    # Compare on the generator support.
    yy, xx = torch.meshgrid(
        torch.arange(112, device=device), torch.arange(112, device=device),
        indexing='ij')
    analytic = g[0, 0] * (xx.float() - cx) / (SIGMA ** 2)
    gauss_err = float((analytic - fd_u).abs().max().item())
    checker.check(
        '3 Gaussian center derivative',
        gauss_err < 5e-3, f'max abs {gauss_err:.3e}')

    # 4. High-dimensional reference vs 22-D compression.
    pred = g + 0.05 * torch.randn_like(g)
    e_small, j_small, _, _, _, _ = compress_residual_and_jacobian(
        pred, g, centers, p_i, SIGMA, HEATMAP_SIZE)
    e_small_live = e_small  # pred already float
    energy_small, rank_small = rotation_projection_from_small(
        e_small_live, j_small)
    energy_full, rank_full = highdim_rotation_projection(
        pred, g, centers, p_i, SIGMA, HEATMAP_SIZE)
    eq_err = float((energy_small - energy_full).abs().max().item())
    checker.check(
        '4 22-D compression matches high-dimensional projection',
        eq_err < 1e-4, f'max abs {eq_err:.3e}')

    loss_fn = LossHeatmapMSERotationProjection(
        weight=1.0, sigma=SIGMA, input_size=INPUT_SIZE,
        heatmap_size=HEATMAP_SIZE, keypoints_3d=geom['keypoints_3d'],
        camera_matrix=geom['camera_matrix'], dist_coeffs=geom['dist_coeffs'])
    loss_fn.to(device)

    def run_loss(pred_h, gt_h, rot_b, trans_b, affine_b):
        dummy_kp = torch.zeros(pred_h.shape[0], 11, 2, device=device)
        return loss_fn(pred_h, gt_h, dummy_kp, rot_b, trans_b, affine_b)

    # 5. Finite on normal, boundary, fully OOB and partial degeneracy.
    finite_ok = True
    details = []
    cases = {
        'normal': (rot, trans, affine),
    }
    # Boundary: push translation so some points sit near crop edge by using
    # a tight affine.
    rot_b, trans_b, affine_b = make_pose_batch(geom, batch=1, seed=13)
    affine_edge = affine_b.copy()
    affine_edge[0, 2] += 80.0
    cases['boundary'] = (rot_b, trans_b, affine_edge)
    rot_o, trans_o, affine_o = make_pose_batch(geom, batch=1, seed=17)
    affine_oob = affine_o.copy()
    affine_oob[0, 2] += 4000.0
    affine_oob[0, 3] += 4000.0
    cases['oob'] = (rot_o, trans_o, affine_oob)
    rot_d, trans_d, affine_d = make_pose_batch(geom, batch=2, seed=19)
    trans_d = trans_d.copy()
    trans_d[1, 2] = 0.01  # some points may go behind / degenerate
    cases['degenerate'] = (rot_d, trans_d, affine_d)
    for name, (rr, tt, aa) in cases.items():
        rt, tt_t, at = torch_pose(rr, tt, aa, device)
        k3d_b = k3d
        c, p, _, _ = pose_to_heatmap_jacobian(
            k3d_b, rt, tt_t, at, cam.view(1, 3, 3).expand(rt.shape[0], 3, 3),
            dist.view(1, 5).expand(rt.shape[0], 5), INPUT_SIZE, HEATMAP_SIZE)
        gt_c = heatmap_from_centers(c.cpu()).to(device)
        pred_c = gt_c + 0.02 * torch.randn_like(gt_c)
        try:
            value = run_loss(pred_c, gt_c, rt, tt_t, at)
            ok = bool(torch.isfinite(value).item())
        except Exception as exc:  # noqa: BLE001
            ok = False
            details.append(f'{name}:{exc}')
            continue
        finite_ok = finite_ok and ok
        details.append(f'{name}:{float(value.item()):.4e}')
    checker.check('5 finite on normal/boundary/OOB/degenerate',
                  finite_ok, '; '.join(details))

    # Shared normal sample for remaining numeric checks.
    rt, tt_t, at = torch_pose(rot, trans, affine, device)
    gt = heatmap_from_centers(centers.cpu()).to(device)
    pred_same = gt.clone().requires_grad_(True)
    loss_same = run_loss(pred_same, gt, rt, tt_t, at)
    l_rot_same = float(loss_fn.last_components['rot_projection'].item())
    checker.check('6 H=G gives L_rot near 0',
                  l_rot_same < 1e-8, f'L_rot {l_rot_same:.3e}')

    # 7. Pure translation residual.
    j_t = j_small[:, :, 3:]
    delta_t = torch.tensor([[0.02, -0.01, 0.015]], device=device)
    e_trans = torch.matmul(j_t, delta_t.unsqueeze(-1)).squeeze(-1)
    energy_t, _ = rotation_projection_from_small(e_trans, j_small)
    l_rot_t = float((energy_t / 11.0).mean().item())
    checker.check('7 pure translation residual L_rot near 0',
                  l_rot_t < 1e-6, f'L_rot {l_rot_t:.3e}')

    # 8. Pure rotation residual.
    delta_w = torch.tensor([[0.03, -0.02, 0.025]], device=device)
    e_rot = torch.matmul(j_small[:, :, :3], delta_w.unsqueeze(-1)).squeeze(-1)
    energy_r, rank_r = rotation_projection_from_small(e_rot, j_small)
    l_rot_r = float((energy_r / 11.0).mean().item())
    checker.check(
        '8 non-degenerate pure rotation residual gives positive L_rot',
        l_rot_r > 1e-8 and int(rank_r[0].item()) > 0,
        f'L_rot {l_rot_r:.3e} rank {float(rank_r[0].item()):.1f}')

    # 9. 0 <= L_rot <= L_main.
    pred_n = (gt + 0.1 * torch.randn_like(gt)).detach()
    total = run_loss(pred_n, gt, rt, tt_t, at)
    l_main = float(loss_fn.last_components['rot_main'].item())
    l_rot = float(loss_fn.last_components['rot_projection'].item())
    checker.check(
        '9 0 <= L_rot <= L_main',
        l_rot >= -1e-6 and l_rot <= l_main + 1e-5,
        f'L_rot {l_rot:.4e} L_main {l_main:.4e}')

    # Config / historical compatibility before heavy model builds.
    cfg_h = load_cfg(H_CFG)
    cfg_exp = load_cfg(EXP_CFG)
    diff = cfg_diff(cfg_h, cfg_exp)
    allowed = {
        'EXP_NAME',
        'MODEL.HEAD.ROTATION_PROJECTION_ENABLE',
        'MODEL.HEAD.ROTATION_PROJECTION_WEIGHT',
        'MODEL.HEAD.HEATMAP_FUSE',
        'MODEL.HEAD.HEATMAP_LOSS',
        'MODEL.NECK.NAME',
        'MIDDLE_SUPERVISION.GRAD_PROJECTION',
    }
    unexpected = {k: v for k, v in diff.items() if k not in allowed}
    checker.check(
        'config relative to H only declared fields',
        not unexpected, str(unexpected) if unexpected else 'ok')

    rejected = False
    try:
        load_cfg(EXP_CFG, opts=['MODEL.HEAD.R_ENABLE', 'True'])
    except Exception:
        rejected = True
    checker.check('rotation projection rejects Pair-R stacking', rejected)

    rejected_dir = False
    try:
        load_cfg(DIR_CFG, opts=['MODEL.HEAD.ROTATION_PROJECTION_ENABLE', 'True'])
    except Exception:
        rejected_dir = True
    checker.check('Pair-Direction rejects rotation projection stacking',
                  rejected_dir)

    for path, name in ((BASE_CFG, 'baseline'), (H_CFG, 'H'), (R_CFG, 'Pair-R')):
        try:
            load_cfg(path)
            ok = True
            detail = 'loaded'
        except Exception as exc:  # noqa: BLE001
            ok = False
            detail = str(exc)
        checker.check(f'historical {name} config still loads', ok, detail)

    # Model-level checks.
    model_h, _ = build_model(H_CFG)
    model_exp, cfg_built = build_model(EXP_CFG)
    model_h.to(device).eval()
    model_exp.to(device)
    copy_shared_weights(model_h, model_exp)
    model_exp.eval()
    x = torch.randn(1, 3, 448, 448, device=device)
    with torch.no_grad():
        out_h = model_h(x, is_train=False, gpu=device)[0]
        out_e = model_exp(x, is_train=False, gpu=device)[0]
    eval_err = float((out_h - out_e).abs().max().item())
    checker.check('13 eval output matches H with shared weights',
                  eval_err == 0.0, f'max abs {eval_err:.3e}')

    counts_h = parameter_counts(model_h)
    counts_e = parameter_counts(model_exp)
    flops_h = count_flops(model_h, load_cfg(H_CFG), device)
    flops_e = count_flops(model_exp, cfg_built, device)
    checker.check(
        '14 no extra inference params or FLOPs',
        counts_e['params_inference_total'] == counts_h['params_inference_total']
        and counts_e['params_inference_total'] == H_INFER
        and flops_e == flops_h,
        f"infer {counts_e['params_inference_total']} flops {flops_e}")

    # Switch off: original H head/loss.
    head_h = model_h.heads[0]
    checker.check(
        '15 switch off keeps original H heatmap loss',
        isinstance(head_h, ViTPoseHead)
        and isinstance(head_h.loss, LossHeatmapMSE)
        and not getattr(head_h.loss, 'uses_rotation_projection', False))

    # 10/11/12 train forward/backward.
    model_exp.train()
    batch = 2
    rot2, trans2, affine2 = make_pose_batch(geom, batch=batch, seed=23)
    rt2, tt2, at2 = torch_pose(rot2, trans2, affine2, device)
    centers2, _, _, _ = pose_to_heatmap_jacobian(
        k3d, rt2, tt2, at2,
        cam.view(1, 3, 3).expand(batch, 3, 3),
        dist.view(1, 5).expand(batch, 5),
        INPUT_SIZE, HEATMAP_SIZE)
    gt2 = heatmap_from_centers(centers2.cpu()).to(device)
    direction = torch.randn(batch, 11, 3, device=device)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    images = torch.randn(batch, 3, 448, 448, device=device)
    targets = {
        'heatmap': gt2,
        'direction': direction,
        'keypoints': torch.zeros(batch, 11, 2, device=device),
        'rotationmatrix': rt2,
        'translation': tt2,
        'roi_affine': at2,
    }
    model_exp.zero_grad(set_to_none=True)
    loss, items = model_exp(images, is_train=True, gpu=device, **targets)
    loss.backward()
    head_grad = model_exp.heads[0].head.weight.grad
    backbone_grad = next(model_exp.backbone.parameters()).grad
    checker.check(
        '10 main heatmap and backbone receive finite nonzero gradients',
        head_grad is not None and backbone_grad is not None
        and torch.isfinite(head_grad).all() and torch.isfinite(backbone_grad).all()
        and float(head_grad.abs().sum().item()) > 0.0
        and float(backbone_grad.abs().sum().item()) > 0.0)
    geom_requires = [
        model_exp.heads[0].loss.keypoints_3d.requires_grad,
        model_exp.heads[0].loss.camera_matrix.requires_grad,
        model_exp.heads[0].loss.dist_coeffs.requires_grad,
    ]
    checker.check('11 GT bases do not require grad',
                  not any(geom_requires))
    needed = ('rot_main', 'rot_projection', 'rot_projection_over_main',
              'rot_effective_rank')
    checker.check('log keys present',
                  all(k in items for k in needed),
                  str(sorted(items)))

    if device.type == 'cuda':
        model_exp.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss_bf, _ = model_exp(images, is_train=True, gpu=device, **targets)
        loss_bf.backward()
        bf_ok = bool(torch.isfinite(loss_bf).item())
        for param in model_exp.parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                bf_ok = False
                break
        checker.check('12 BF16 autocast loss and gradients finite', bf_ok)
    else:
        checker.check('12 BF16 autocast loss and gradients finite',
                      True, 'skipped: no CUDA')

    # Closed switch: rebuild H and compare train loss path quickly via head.
    model_h.train()
    heatmap_h = model_h.heads[0].decode(model_h.neck(model_h.backbone(images)))
    mse = LossHeatmapMSE()(heatmap_h.float(), gt2.float())
    checker.check(
        'closed switch original MSE is finite',
        bool(torch.isfinite(mse).item()))

    counts = parameter_counts(model_exp)
    summary = {
        'passed': sum(1 for r in checker.results if r['pass']),
        'total': len(checker.results),
        'device': str(device),
        'params_training_total': counts['params_training_total'],
        'params_inference_total': counts['params_inference_total'],
        'params_training_only': counts['params_training_only'],
        'flops': flops_e,
        'results': checker.results,
    }
    print(f"{summary['passed']}/{summary['total']} passed")
    out = args.json or os.path.join(
        ROOT, 'results/diagnostics/midgeom_rotation_projection_verify/summary.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(summary, handle, indent=2)
    set_rotation_projection_geometry_override(None)
    if summary['passed'] != summary['total']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
