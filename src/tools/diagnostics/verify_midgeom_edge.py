"""No-training verification for MiDGeom-Edge (edge-extended direction support).

Uses only synthetic tensors and the repository static Tango 3D keypoint model.
Never reads /opt/data/private/SPEED+ images, masks, style or label files, and
never runs training or official tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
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
from nets.heads.geom_direction import GeomDirectionHead
from nets.loss import LOSSES, build_loss
from nets.loss.middle_geometry_loss import (
    BODY_EDGE_NEIGHBORS,
    LossGeomDirectionEdgeMSE,
    LossGeomDirectionGlobalMSE,
    LossGeomDirectionMSE,
    LossGeomDirectionWeightedMSE,
    body_edge_support,
    build_edge_extended_support,
    directed_edge_support,
    match_edge_support_energy,
    normalized_to_heatmap_torch,
)
from nets.build import _RESEARCH_TARGETS
from utils.cost import count_flops, parameter_counts
from utils.postprocess import normalized_to_heatmap
from utils.utils import load_tango_3d_keypoints

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

INPUT_SIZE = (448, 448)
HEATMAP_SIZE = (112, 112)  # (W, H)
SIGMA = 2.0
EDGE_EPS = 1e-12
BODY_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
)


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


def build_model(path, seed=2025, pretrained=False):
    c = load_cfg(path)
    c.defrost()
    if not pretrained:
        c.MODEL.BACKBONE.PRETRAINED = None
    c.freeze()
    torch.manual_seed(seed)
    np.random.seed(seed)
    return build_spnv2(c), c


def _heatmap_generator():
    return HeatmapGenerator(
        [HEATMAP_SIZE[0], HEATMAP_SIZE[1]], 11, SIGMA,
        udp=True, input_size=list(INPUT_SIZE), reflect_roi=False)


def _make_heatmaps(keypoints):
    gen = _heatmap_generator()
    maps = [gen(np.asarray(pts, dtype=np.float32)) for pts in keypoints]
    return torch.from_numpy(np.stack(maps, axis=0))


def _pack_target(support, direction):
    g = support
    d = direction
    x = g * d[:, :, 0, None, None]
    y = g * d[:, :, 1, None, None]
    z = g * d[:, :, 2, None, None]
    return torch.cat([g, x, y, z], dim=1)


def _ref_normalized_to_heatmap(pt):
    return normalized_to_heatmap(
        pt, INPUT_SIZE, HEATMAP_SIZE, udp=True, reflect=False)


def _ref_directed_edge(q_i, q_j, height, width, sigma, eps=EDGE_EPS):
    """Independent per-pixel reference for one directed edge."""
    qi = np.asarray(q_i, dtype=np.float64).reshape(2)
    qj = np.asarray(q_j, dtype=np.float64).reshape(2)
    field = np.zeros((height, width), dtype=np.float64)
    if (not np.isfinite(qi).all()) or (not np.isfinite(qj).all()):
        return field
    v = qj - qi
    length_sq = float(np.dot(v, v))
    if length_sq <= eps:
        return field
    two_sigma_sq = 2.0 * float(sigma) * float(sigma)
    for y in range(height):
        for x in range(width):
            p = np.array([float(x), float(y)], dtype=np.float64)
            t = float(np.dot(p - qi, v) / length_sq)
            t = min(1.0, max(0.0, t))
            closest = qi + t * v
            dist_sq = float(np.dot(p - closest, p - closest))
            field[y, x] = (1.0 - t) * np.exp(-dist_sq / two_sigma_sq)
    return field


def _ref_body_support(heatmap_xy, height, width, sigma):
    batch = heatmap_xy.shape[0]
    out = np.zeros((batch, 8, height, width), dtype=np.float64)
    for b in range(batch):
        for i, neigh in enumerate(BODY_EDGE_NEIGHBORS):
            w_a = _ref_directed_edge(
                heatmap_xy[b, i], heatmap_xy[b, neigh[0]],
                height, width, sigma)
            w_b = _ref_directed_edge(
                heatmap_xy[b, i], heatmap_xy[b, neigh[1]],
                height, width, sigma)
            out[b, i] = np.maximum(w_a, w_b)
    return out


def _finite_all(*tensors):
    return all(bool(torch.isfinite(t).all()) for t in tensors)


def build_checks(device):
    results = {'checks': {}, 'tolerances': {}, 'cost': {}}
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)

    paths = {
        'edge': 'configs/active/zznet-S-midgeom-edge.yaml',
        'H': 'configs/active/zznet-S-midgeom-h.yaml',
        'B': 'configs/active/zznet-S-midgeom-camera.yaml',
        'O': 'configs/active/zznet-S-midgeom-o.yaml',
        'C': 'configs/active/zznet-S-midgeom-c.yaml',
        'base': 'configs/active/zznet-S-baseline.yaml',
        'pair_r': 'configs/active/zznet-S-pair-r.yaml',
        'joint_q': 'configs/active/zznet-S-joint-q.yaml',
    }
    conf = {k: load_cfg(p) for k, p in paths.items()}
    flat = {k: flatten_cfg(v) for k, v in conf.items()}

    # ------------------------------------------------------------------
    # 1. Tango point order and the 8 undirected body edges
    # ------------------------------------------------------------------
    pts = np.asarray(
        load_tango_3d_keypoints(_abs('src/utils/models/tangoPoints.mat')),
        dtype=np.float64)
    z = pts[:, 2]
    upper = np.allclose(z[:4], z[0]) and np.all(z[:4] > z[4:8].max() + 0.1)
    lower = np.allclose(z[4:8], z[4])
    attach = np.all((z[8:] > z[4:8].max()) & (z[8:] < z[:4].min()))
    # Body rings: consecutive listed edges are the short rectangle sides;
    # diagonals are strictly longer.
    ring_ok = True
    for i, j in BODY_EDGES:
        dij = float(np.linalg.norm(pts[i] - pts[j]))
        if dij <= 0.0 or dij > 0.80:
            ring_ok = False
    diag_ok = (
        float(np.linalg.norm(pts[0] - pts[2])) > 1.0
        and float(np.linalg.norm(pts[1] - pts[3])) > 1.0
        and float(np.linalg.norm(pts[4] - pts[6])) > 0.85
        and float(np.linalg.norm(pts[5] - pts[7])) > 0.85
    )
    neighbor_ok = BODY_EDGE_NEIGHBORS == (
        (1, 3), (0, 2), (1, 3), (0, 2),
        (5, 7), (4, 6), (5, 7), (4, 6),
    )
    record('tango_order_and_eight_body_edges',
           pts.shape == (11, 3) and upper and lower and attach
           and ring_ok and diag_ok and neighbor_ok,
           {'points': pts.tolist(),
            'upper_z': z[:4].tolist(),
            'lower_z': z[4:8].tolist(),
            'attach_z': z[8:].tolist(),
            'neighbors': [list(v) for v in BODY_EDGE_NEIGHBORS]})

    # ------------------------------------------------------------------
    # 2. Original 11 camera-frame radial directions match H
    # ------------------------------------------------------------------
    gen = DirectionGenerator(pts, frame='camera')
    rng = np.random.RandomState(2025)
    rot = rng.normal(size=(3, 3))
    u, _, vt = np.linalg.svd(rot)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    d_edge = gen(rotation)
    d_h = gen(rotation)
    center = pts.mean(axis=0)
    unit = (pts - center[None, :])
    unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
    d_ref = (unit @ rotation).astype(np.float32)
    dir_err = float(np.max(np.abs(d_edge - d_ref)))
    record('radial_directions_match_h',
           d_edge.shape == (11, 3)
           and np.allclose(d_edge, d_h)
           and dir_err <= 1e-6
           and np.allclose(np.linalg.norm(d_edge, axis=1), 1.0, atol=1e-5),
           {'max_abs_vs_R_T_u': dir_err,
            'center': center.tolist()})

    # ------------------------------------------------------------------
    # 3. Identity / 90 deg / 180 deg camera directions
    # ------------------------------------------------------------------
    ident = np.eye(3, dtype=np.float64)
    rz90 = np.array([[0.0, -1.0, 0.0],
                     [1.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)
    rz180 = np.array([[-1.0, 0.0, 0.0],
                      [0.0, -1.0, 0.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
    # Dataset stores R; object-to-camera is R.T, and DirectionGenerator uses
    # U @ R.  Pass the stored matrix whose transpose is the desired rotation.
    cases = {
        'identity': ident,
        'rot90': rz90.T,
        'rot180': rz180.T,
    }
    rot_detail = {}
    rot_ok = True
    for name, stored in cases.items():
        got = gen(stored)
        expect = (unit @ stored).astype(np.float32)
        err = float(np.max(np.abs(got - expect)))
        rot_detail[name] = err
        rot_ok = rot_ok and err <= 1e-6
    d_id = gen(ident)
    d_90 = gen(rz90.T)
    d_180 = gen(rz180.T)
    # 90 deg about z: (x, y) -> (-y, x) in the object-to-camera map R_z(90).
    mapped_90 = np.stack([-d_id[:, 1], d_id[:, 0], d_id[:, 2]], axis=1)
    mapped_180 = np.stack([-d_id[:, 0], -d_id[:, 1], d_id[:, 2]], axis=1)
    rot_ok = (
        rot_ok
        and float(np.max(np.abs(d_90 - mapped_90))) <= 1e-6
        and float(np.max(np.abs(d_180 - mapped_180))) <= 1e-6
    )
    record('known_rotations_identity_90_180', rot_ok, rot_detail)

    # ------------------------------------------------------------------
    # 4. UDP mapping vs normalized_to_heatmap
    # ------------------------------------------------------------------
    samples = np.array([
        [0.0, 0.0],
        [1.0, 1.0],
        [0.5, 0.5],
        [0.123, 0.877],
        [-0.05, 0.4],
        [1.08, 0.2],
        [0.3, -0.2],
        [0.7, 1.15],
        [-0.1, 1.2],
        [0.0, 1.0],
        [1.0, 0.0],
    ], dtype=np.float64)
    ref = np.stack([_ref_normalized_to_heatmap(p) for p in samples], axis=0)
    torch_xy = normalized_to_heatmap_torch(
        torch.from_numpy(samples.astype(np.float64)),
        INPUT_SIZE, HEATMAP_SIZE, udp=True, reflect=False).numpy()
    map_err = float(np.max(np.abs(torch_xy - ref)))
    # Explicit formula checks required by the design.
    q0 = _ref_normalized_to_heatmap([0.0, 0.0])
    q1 = _ref_normalized_to_heatmap([1.0, 1.0])
    q_out = _ref_normalized_to_heatmap([-0.1, 1.2])
    formula_ok = (
        np.allclose(q0, [0.0, 0.0])
        and np.allclose(q1, [111.0, 111.0])
        and abs(q_out[0] - (-0.1 * 448.0 * 111.0 / 447.0)) <= 1e-9
        and abs(q_out[1] - (1.2 * 448.0 * 111.0 / 447.0)) <= 1e-9
        and q_out[0] < 0.0 and q_out[1] > 111.0
    )
    record('udp_mapping_matches_normalized_to_heatmap',
           map_err <= 1e-12 and formula_ok,
           {'max_abs_err': map_err, 'formula_ok': bool(formula_ok),
            'out_of_frame_example': q_out.tolist()})

    # ------------------------------------------------------------------
    # 5-7. Spatial weights on horizontal / vertical / diagonal / short / long
    # ------------------------------------------------------------------
    height = width = 112
    cases_w = {
        'horizontal': ([20.0, 40.0], [50.0, 40.0]),
        'vertical': ([30.0, 10.0], [30.0, 70.0]),
        'diagonal': ([15.0, 15.0], [45.0, 55.0]),
        'short': ([60.0, 60.0], [63.0, 60.0]),
        'long': ([8.0, 8.0], [100.0, 8.0]),
    }
    weight_detail = {}
    weight_ok = True
    for name, (a, b) in cases_w.items():
        qi = torch.tensor([a], dtype=torch.float32)
        qj = torch.tensor([b], dtype=torch.float32)
        wij = directed_edge_support(qi, qj, height, width, SIGMA)[0]
        wji = directed_edge_support(qj, qi, height, width, SIGMA)[0]
        # Peak at i, zero-ish at j, decreases along the interior.
        ia = (int(round(a[1])), int(round(a[0])))
        jb = (int(round(b[1])), int(round(b[0])))
        peak_i = float(wij[ia])
        at_j = float(wij[jb])
        peak_j = float(wji[jb])
        at_i_rev = float(wji[ia])
        mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]
        mid_ij = (int(round(mid[1])), int(round(mid[0])))
        mid_val = float(wij[mid_ij])
        case_ok = (
            peak_i > 0.99
            and at_j <= 1e-5
            and peak_j > 0.99
            and at_i_rev <= 1e-5
            and 0.0 < mid_val < peak_i
            and _finite_all(wij, wji)
        )
        # Interior samples along the segment should be monotonically
        # non-increasing in the directed weight when walking i -> j.
        n_samp = 9
        vals = []
        for s in np.linspace(0.0, 1.0, n_samp):
            px = a[0] + s * (b[0] - a[0])
            py = a[1] + s * (b[1] - a[1])
            vals.append(float(wij[int(round(py)), int(round(px))]))
        mono = all(vals[k] + 1e-5 >= vals[k + 1] for k in range(len(vals) - 1))
        weight_detail[name] = {
            'peak_i': peak_i, 'at_j': at_j, 'mid': mid_val,
            'reverse_peak_j': peak_j, 'reverse_at_i': at_i_rev,
            'along_edge': vals, 'monotonic': bool(mono),
        }
        weight_ok = weight_ok and case_ok and mono
    record('directed_edge_weights_shapes_and_orientation',
           weight_ok, weight_detail)

    # Check 6 is included above (max at i, decreases along the edge).
    record('weight_max_at_source_and_decreases_along_edge',
           weight_ok, {'cases': list(cases_w)})

    # Check 7: swapping endpoints reverses the directed support.
    swap_ok = all(
        weight_detail[name]['peak_i'] > 0.99
        and weight_detail[name]['at_j'] <= 1e-5
        and weight_detail[name]['reverse_peak_j'] > 0.99
        and weight_detail[name]['reverse_at_i'] <= 1e-5
        for name in cases_w)
    record('swapped_endpoints_reverse_directed_support',
           swap_ok, {k: weight_detail[k] for k in ('horizontal', 'diagonal')})

    # ------------------------------------------------------------------
    # 8. Crossing edges keep keypoint channels independent
    # ------------------------------------------------------------------
    # Place two body corners so their outgoing edges occupy different
    # channels even if the drawn segments cross in the image.
    kpts = np.full((1, 11, 2), 0.5, dtype=np.float32)
    kpts[0, 0] = [0.20, 0.20]
    kpts[0, 1] = [0.80, 0.80]
    kpts[0, 3] = [0.20, 0.80]
    kpts[0, 2] = [0.80, 0.20]
    kpts[0, 4] = [0.25, 0.50]
    kpts[0, 5] = [0.75, 0.50]
    kpts[0, 6] = [0.75, 0.60]
    kpts[0, 7] = [0.25, 0.60]
    g_cross = _make_heatmaps(kpts)
    s_cross = build_edge_extended_support(
        g_cross, torch.from_numpy(kpts), INPUT_SIZE, SIGMA)
    # Channel 0 support should follow edges 0-1 and 0-3, not copy channel 2.
    ch_diff = float((s_cross[0, 0] - s_cross[0, 2]).abs().max())
    record('crossing_edges_keep_keypoint_channels_independent',
           ch_diff > 1e-3 and _finite_all(s_cross),
           {'channel0_vs_channel2_max_abs': ch_diff})

    # ------------------------------------------------------------------
    # 9. Coincident projected endpoints: finite target and gradient
    # ------------------------------------------------------------------
    k_coin = np.full((1, 11, 2), 0.5, dtype=np.float32)
    k_coin[0, 0] = [0.40, 0.40]
    k_coin[0, 1] = [0.40, 0.40]
    k_coin[0, 3] = [0.55, 0.40]
    g_coin = _make_heatmaps(k_coin)
    d_coin = torch.from_numpy(gen(np.eye(3, dtype=np.float64))[None, ...])
    loss_edge = LossGeomDirectionEdgeMSE(
        num_keypoints=11, sigma=SIGMA, input_size=INPUT_SIZE)
    pred_coin = torch.zeros(1, 44, 112, 112, requires_grad=True)
    loss_coin = loss_edge(pred_coin, g_coin, d_coin, torch.from_numpy(k_coin))
    loss_coin.backward()
    s_coin = loss_edge.build_support(g_coin, torch.from_numpy(k_coin))
    # One degenerate neighbor: W_01 = 0, W_03 remains; S_0 stays finite.
    coin_ok = (
        bool(torch.isfinite(loss_coin.detach()))
        and bool(torch.isfinite(pred_coin.grad).all())
        and _finite_all(s_coin)
    )
    record('coincident_endpoints_finite_target_and_grad',
           coin_ok,
           {'loss': float(loss_coin.detach()),
            'support_max': float(s_coin.max())})

    # ------------------------------------------------------------------
    # 10. Single / double / all out-of-frame: no NaN/Inf
    # ------------------------------------------------------------------
    layouts = {
        'single': None,
        'double': None,
        'all': None,
    }
    oob = np.full((3, 11, 2), 0.5, dtype=np.float32)
    oob[0, 0] = [-0.15, 0.40]          # one endpoint out
    oob[1, 0] = [-0.20, -0.10]         # both axes of one point out
    oob[1, 1] = [1.20, 0.30]
    oob[2] = 1.40                      # all points out
    g_oob = _make_heatmaps(oob)
    d_oob = torch.from_numpy(
        np.stack([gen(np.eye(3, dtype=np.float64))] * 3, axis=0))
    pred_oob = torch.zeros(3, 44, 112, 112, requires_grad=True)
    loss_oob = loss_edge(pred_oob, g_oob, d_oob, torch.from_numpy(oob))
    loss_oob.backward()
    s_oob = loss_edge.build_support(g_oob, torch.from_numpy(oob))
    oob_ok = (
        bool(torch.isfinite(loss_oob.detach()))
        and bool(torch.isfinite(pred_oob.grad).all())
        and _finite_all(s_oob, g_oob)
    )
    # Fully out-of-frame zeros of G must not create a new direction target.
    zero_g = float(g_oob[2].abs().max()) <= 0.0
    zero_s = float(s_oob[2].abs().max()) <= 0.0
    record('out_of_frame_cases_finite_and_zero_support_preserved',
           oob_ok and (not zero_g or zero_s),
           {'loss': float(loss_oob.detach()),
            'all_out_G_max': float(g_oob[2].abs().max()),
            'all_out_S_max': float(s_oob[2].abs().max()),
            'layouts': list(layouts)})

    # ------------------------------------------------------------------
    # 11. Per-keypoint direction-target energy is preserved
    # ------------------------------------------------------------------
    k_e = np.zeros((2, 11, 2), dtype=np.float32)
    for i in range(11):
        k_e[0, i] = [0.18 + 0.06 * (i % 4), 0.22 + 0.07 * (i // 4)]
        k_e[1, i] = [0.30 + 0.05 * (i % 5), 0.35 + 0.04 * (i // 5)]
    g_e = _make_heatmaps(k_e)
    s_e = build_edge_extended_support(
        g_e, torch.from_numpy(k_e), INPUT_SIZE, SIGMA)
    e_g = torch.square(g_e.float()).sum(dim=(2, 3))
    e_s = torch.square(s_e.float()).sum(dim=(2, 3))
    abs_err = (e_s - e_g).abs()
    rel_err = abs_err / e_g.clamp_min(EDGE_EPS)
    energy_ok = bool((abs_err <= 1e-4 + 1e-4 * e_g).all())
    results['tolerances']['energy'] = {
        'max_abs': float(abs_err.max()),
        'max_rel': float(rel_err.max()),
    }
    record('per_keypoint_direction_energy_matched',
           energy_ok,
           results['tolerances']['energy'])

    # ------------------------------------------------------------------
    # 12. Attachments 8-10 identical to original H support G
    # ------------------------------------------------------------------
    attach_err = float((s_e[:, 8:] - g_e[:, 8:].float()).abs().max())
    record('attachment_targets_identical_to_h',
           attach_err == 0.0, {'max_abs': attach_err})

    # ------------------------------------------------------------------
    # 13. Position supervision identical to H
    # ------------------------------------------------------------------
    d_e = torch.from_numpy(
        np.stack([gen(np.eye(3, dtype=np.float64))] * 2, axis=0))
    pred_pos = torch.randn(2, 44, 112, 112)
    loss_h = LossGeomDirectionMSE(num_keypoints=11)
    l_edge = loss_edge(pred_pos, g_e, d_e, torch.from_numpy(k_e))
    l_h = loss_h(pred_pos, g_e, d_e)
    pos_err = abs(float(loss_edge.last_components['geom_pos'])
                  - float(loss_h.last_components['geom_pos']))
    record('position_supervision_identical_to_h',
           pos_err <= 1e-6,
           {'geom_pos_abs_err': pos_err,
            'edge_loss': float(l_edge.detach()),
            'h_loss': float(l_h.detach())})

    # ------------------------------------------------------------------
    # 14. Zero prediction: L_dir matches H because of energy matching
    # ------------------------------------------------------------------
    pred_zero = torch.zeros(2, 44, 112, 112)
    loss_edge(pred_zero, g_e, d_e, torch.from_numpy(k_e))
    loss_h(pred_zero, g_e, d_e)
    dir_zero_err = abs(float(loss_edge.last_components['geom_ori'])
                       - float(loss_h.last_components['geom_ori']))
    record('zero_prediction_ldir_matches_h',
           dir_zero_err <= 1e-4,
           {'geom_ori_abs_err': dir_zero_err,
            'edge_ori': float(loss_edge.last_components['geom_ori']),
            'h_ori': float(loss_h.last_components['geom_ori'])})

    # ------------------------------------------------------------------
    # 15. Exact 44-channel target -> L_pos and L_dir ~ 0
    # ------------------------------------------------------------------
    s_exact = loss_edge.build_support(g_e, torch.from_numpy(k_e))
    pred_exact = _pack_target(s_exact, d_e)
    # Position channels of the packed target must stay G, not S.
    pred_exact = pred_exact.clone()
    pred_exact[:, :11] = g_e
    loss_exact = loss_edge(pred_exact, g_e, d_e, torch.from_numpy(k_e))
    exact_ok = (
        abs(float(loss_edge.last_components['geom_pos'])) <= 1e-8
        and abs(float(loss_edge.last_components['geom_ori'])) <= 1e-6
        and abs(float(loss_exact.detach())) <= 1e-6
    )
    record('exact_target_losses_near_zero',
           exact_ok,
           {'geom_pos': float(loss_edge.last_components['geom_pos']),
            'geom_ori': float(loss_edge.last_components['geom_ori']),
            'loss': float(loss_exact.detach())})

    # ------------------------------------------------------------------
    # 16. Single-channel perturbation matches the hand formula
    # ------------------------------------------------------------------
    pred_p = pred_exact.clone()
    delta = 0.25
    # Channel 11 is direction-x of keypoint 0.
    pred_p[:, 11] = pred_p[:, 11] + delta
    loss_p = loss_edge(pred_p, g_e, d_e, torch.from_numpy(k_e))
    # Only sample/keypoint (b,0) changes; spatial sum of delta^2, then
    # keypoint-mean (/11) and batch-mean.  L_geo = 0.5 * L_dir.
    expected_dir = (delta ** 2) * (112 * 112) / 11.0
    expected_loss = 0.5 * expected_dir
    hand_ok = (
        abs(float(loss_edge.last_components['geom_ori']) - expected_dir) <= 1e-4
        and abs(float(loss_p.detach()) - expected_loss) <= 1e-4
        and abs(float(loss_edge.last_components['geom_pos'])) <= 1e-8
    )
    record('single_channel_perturbation_matches_hand_loss',
           hand_ok,
           {'geom_ori': float(loss_edge.last_components['geom_ori']),
            'expected_ori': expected_dir,
            'loss': float(loss_p.detach()),
            'expected_loss': expected_loss})

    # ------------------------------------------------------------------
    # 17. Vectorized implementation vs per-edge reference
    # ------------------------------------------------------------------
    q_ref = normalized_to_heatmap_torch(
        torch.from_numpy(k_e[:1]), INPUT_SIZE, HEATMAP_SIZE).numpy()
    ref_w = _ref_body_support(q_ref, 112, 112, SIGMA)
    vec_w = body_edge_support(
        torch.from_numpy(q_ref.astype(np.float32)), 112, 112, SIGMA).numpy()
    vec_err = float(np.max(np.abs(vec_w - ref_w)))
    record('vectorized_matches_per_edge_reference',
           vec_err <= 1e-5, {'max_abs_err': vec_err})

    # ------------------------------------------------------------------
    # Config / registry checks used by later items
    # ------------------------------------------------------------------
    diff_eh = sorted(k for k in set(flat['edge']) | set(flat['H'])
                     if flat['edge'].get(k) != flat['H'].get(k))
    expected_diff = ['EXP_NAME', 'MIDDLE_SUPERVISION.DIRECTION_LOSS']
    edge_cfg = conf['edge']
    recipe_ok = (
        edge_cfg.EXP_NAME == 'zznet-S_baseline_v2_midgeom_edge_261223_seed2025'
        and edge_cfg.SEED == 2025 and edge_cfg.AUTO_RESUME is False
        and edge_cfg.MODE == 'research'
        and edge_cfg.TRAIN.END_EPOCH == 30
        and edge_cfg.TRAIN.IMAGES_PER_GPU == 32
        and edge_cfg.TRAIN.OPTIMIZER == 'AdamW'
        and edge_cfg.TRAIN.AMP_DTYPE == 'bf16'
        and edge_cfg.MODEL.HEAD.NAMES == ['heatmap', 'geom_dir']
        and list(edge_cfg.MODEL.HEAD.LOSS_FACTORS) == [1.0, 0.1]
        and edge_cfg.MIDDLE_SUPERVISION.DIRECTION_LOSS == 'edge_extended'
        and edge_cfg.MIDDLE_SUPERVISION.MODE == 'multi_layer_projection'
        and list(edge_cfg.MIDDLE_SUPERVISION.BLOCK_INDICES) == list(range(12))
        and edge_cfg.TEST.POSE_PROTOCOL == 'spnv3'
        and edge_cfg.TEST.HEAD == ['heatmap']
        and edge_cfg.DATASET.UDP is True
        and edge_cfg.DATASET.ROI.REFLECT_KEYPOINTS is False
    )
    rejected = {}
    bad_cases = (
        ('wrong_frame', paths['edge'],
         ['MIDDLE_SUPERVISION.DIRECTION_FRAME', 'viewpoint']),
        ('wrong_mode', paths['edge'],
         ['MIDDLE_SUPERVISION.MODE', 'deepest_projection',
          'MIDDLE_SUPERVISION.BLOCK_INDICES', '[11]']),
        ('grad_proj', paths['edge'],
         ['MIDDLE_SUPERVISION.GRAD_PROJECTION', 'True']),
        ('joint_q', paths['edge'],
         ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q']),
        ('pair_r', paths['edge'],
         ['MODEL.HEAD.R_ENABLE', 'True']),
        ('pair_residual', paths['edge'],
         ['MODEL.HEAD.PAIR_RESIDUAL', 'True']),
        ('baseline', paths['base'],
         ['MIDDLE_SUPERVISION.DIRECTION_LOSS', 'edge_extended']),
        ('disabled', paths['edge'],
         ['MIDDLE_SUPERVISION.ENABLE', 'False']),
    )
    for label, base_path, opts in bad_cases:
        try:
            load_cfg(base_path, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    record('config_diff_only_necessary_fields',
           diff_eh == expected_diff and recipe_ok and all(rejected.values()),
           {'edge_vs_H_diff': diff_eh, 'recipe_ok': bool(recipe_ok),
            'rejected': rejected})

    registry_ok = (
        LOSSES.get('geom_dir_edge_mse') is LossGeomDirectionEdgeMSE
        and LOSSES.get('geom_dir_mse') is LossGeomDirectionMSE
        and LOSSES.get('geom_dir_weighted_mse') is LossGeomDirectionWeightedMSE
        and LOSSES.get('geom_dir_global_mse') is LossGeomDirectionGlobalMSE
        and getattr(LossGeomDirectionEdgeMSE, 'uses_keypoints', False) is True
        and not getattr(LossGeomDirectionMSE, 'uses_keypoints', False)
    )

    # ------------------------------------------------------------------
    # 18-19, 21-25. Model build, gradients, BF16, inference, history
    # ------------------------------------------------------------------
    model_e, cfg_e = build_model(paths['edge'], seed=2025)
    model_h, cfg_h = build_model(paths['H'], seed=2025)
    model_e.to(device)
    model_h.to(device)
    counts_e = parameter_counts(model_e)
    counts_h = parameter_counts(model_h)
    params_ok = (
        counts_e['params_training_total'] == counts_h['params_training_total']
        and counts_e['params_inference_total']
        == counts_h['params_inference_total']
        and counts_e['params_trainable'] == counts_h['params_trainable']
    )
    record('trainable_parameter_count_identical_to_h',
           params_ok,
           {'edge_training': counts_e['params_training_total'],
            'H_training': counts_h['params_training_total'],
            'edge_inference': counts_e['params_inference_total'],
            'H_inference': counts_h['params_inference_total'],
            'edge_trainable': counts_e['params_trainable'],
            'H_trainable': counts_h['params_trainable']})

    # Copy shared inference weights so heatmap equality is well-defined.
    sd_h = model_h.state_dict()
    sd_e = model_e.state_dict()
    shared = {k: sd_h[k] for k in sd_e if k in sd_h and sd_e[k].shape == sd_h[k].shape}
    model_e.load_state_dict(shared, strict=False)
    model_h.load_state_dict(sd_h, strict=True)

    img = torch.randn(1, 3, 448, 448, device=device)
    g_one = g_e[:1].to(device)
    d_one = d_e[:1].to(device)
    p_one = torch.from_numpy(k_e[:1]).to(device)

    model_e.train()
    model_e.zero_grad(set_to_none=True)
    loss_train, items_train = model_e(
        img, is_train=True, gpu=device,
        heatmap=g_one, direction=d_one, keypoints=p_one)
    loss_train.backward()
    proj_ok = True
    proj_detail = {}
    head = model_e.heads[1]
    for idx, module in enumerate(head.depth_projections):
        grad = module.proj.weight.grad
        has = grad is not None and bool(torch.isfinite(grad).all()) and float(
            grad.abs().sum()) > 0.0
        proj_detail[f'proj{idx}'] = None if grad is None else float(grad.abs().sum())
        proj_ok = proj_ok and has
    block_ok = True
    block_detail = {}
    for idx, block in enumerate(model_e.backbone.model.blocks):
        grads = [p.grad for p in block.parameters() if p.requires_grad]
        finite = all(g is None or bool(torch.isfinite(g).all()) for g in grads)
        nonzero = any(g is not None and float(g.abs().sum()) > 0.0 for g in grads)
        block_detail[f'block{idx}'] = {'finite': finite, 'nonzero': nonzero}
        block_ok = block_ok and finite and nonzero
    record('all_12_aux_projections_receive_finite_nonzero_grad',
           proj_ok and block_ok and bool(torch.isfinite(loss_train.detach()))
           and 'keypoints' in model_e.head_target_keys
           and 'keypoints' not in model_h.head_target_keys
           and 'keypoints' not in _RESEARCH_TARGETS,
           {'proj': proj_detail, 'blocks': block_detail,
            'items': {k: float(v) for k, v in items_train.items()}})

    # BF16: target, loss and gradients stay finite.
    bf16_ok = False
    bf16_detail = {}
    if device.type == 'cuda':
        model_e.zero_grad(set_to_none=True)
        model_e.train()
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss_bf, items_bf = model_e(
                img, is_train=True, gpu=device,
                heatmap=g_one, direction=d_one, keypoints=p_one)
        loss_bf.backward()
        support_bf = model_e.heads[1].loss.build_support(g_one, p_one)
        grads_finite = all(
            p.grad is None or bool(torch.isfinite(p.grad).all())
            for p in model_e.parameters())
        bf16_ok = (
            bool(torch.isfinite(loss_bf.detach()))
            and _finite_all(support_bf)
            and grads_finite
            and all(torch.isfinite(v).all() if torch.is_tensor(v) else True
                    for v in items_bf.values())
        )
        bf16_detail = {
            'loss': float(loss_bf.detach()),
            'support_dtype': str(support_bf.dtype),
            'grads_finite': bool(grads_finite),
        }
    else:
        bf16_detail = {'skipped': 'cuda unavailable'}
        bf16_ok = False
    record('bf16_target_loss_and_grad_finite', bf16_ok, bf16_detail)

    # Inference skips edge target generation and the auxiliary head.
    calls = {'loss': 0, 'head': 0}
    orig_loss_fwd = model_e.heads[1].loss.forward
    orig_head_fwd = model_e.heads[1].forward

    def _count_loss(*args, **kwargs):
        calls['loss'] += 1
        return orig_loss_fwd(*args, **kwargs)

    def _count_head(*args, **kwargs):
        calls['head'] += 1
        return orig_head_fwd(*args, **kwargs)

    model_e.heads[1].loss.forward = _count_loss
    model_e.heads[1].forward = _count_head
    model_e.eval()
    model_h.eval()
    with torch.no_grad():
        out_e = model_e(img, is_train=False, gpu=device)
        out_h = model_h(img, is_train=False, gpu=device)
    model_e.heads[1].loss.forward = orig_loss_fwd
    model_e.heads[1].forward = orig_head_fwd
    heat_e = out_e[0]
    heat_h = out_h[0]
    infer_skip_ok = (
        calls['loss'] == 0 and calls['head'] == 0
        and getattr(model_e.heads[1], 'training_only', False) is True
        and model_e.backbone._aux_handle is None
        and model_e.backbone._aux_handles == []
    )
    record('inference_skips_edge_target_and_aux_head',
           infer_skip_ok, {'calls': calls})

    heat_err = float((heat_e - heat_h).abs().max())
    record('shared_weight_inference_heatmap_matches_h',
           heat_err == 0.0 and tuple(heat_e.shape) == (1, 11, 112, 112),
           {'max_abs': heat_err, 'shape': list(heat_e.shape)})

    model_e.strip_training_only_heads()
    model_e.eval()
    with torch.no_grad():
        out_strip = model_e(img, is_train=False, gpu=device)[0]
    strip_ok = (
        len(model_e.heads) == 1
        and model_e.head_names == ['heatmap']
        and float((out_strip - heat_h).abs().max()) == 0.0
        and all(not getattr(h, 'training_only', False) for h in model_e.heads)
    )
    record('strip_training_only_heads_keeps_original_inference',
           strip_ok,
           {'heads': list(model_e.head_names),
            'max_abs_vs_h': float((out_strip - heat_h).abs().max())})

    # Historical modes still build.
    hist_ok = True
    hist_detail = {}
    for key in ('H', 'B', 'O', 'C', 'base'):
        try:
            model_k, cfg_k = build_model(paths[key], seed=2025)
            hist_detail[key] = {
                'heads': list(cfg_k.MODEL.HEAD.NAMES),
                'direction_loss': str(cfg_k.MIDDLE_SUPERVISION.DIRECTION_LOSS),
                'n_heads': len(model_k.heads),
            }
            if key == 'H':
                hist_ok = hist_ok and isinstance(
                    model_k.heads[1].loss, LossGeomDirectionMSE)
            if key == 'O':
                hist_ok = hist_ok and isinstance(
                    model_k.heads[1].loss, LossGeomDirectionGlobalMSE)
            if key == 'C':
                hist_ok = hist_ok and isinstance(
                    model_k.heads[1].loss, LossGeomDirectionWeightedMSE)
            if key == 'base':
                hist_ok = hist_ok and cfg_k.MODEL.HEAD.NAMES == ['heatmap']
            del model_k
        except Exception as exc:  # noqa: BLE001
            hist_ok = False
            hist_detail[key] = {'error': str(exc)}
    record('historical_h_b_o_and_other_modes_still_build',
           hist_ok and registry_ok, hist_detail)

    # Measured inference FLOPs on the unstripped H/Edge pair.  Rebuild Edge
    # because strip mutated model_e.
    model_e2, cfg_e2 = build_model(paths['edge'], seed=2025)
    model_h2, cfg_h2 = build_model(paths['H'], seed=2025)
    model_e2.to(device)
    model_h2.to(device)
    flops_e = count_flops(model_e2, cfg_e2, device)
    flops_h = count_flops(model_h2, cfg_h2, device)
    results['cost'] = {
        'edge_params_training': counts_e['params_training_total'],
        'edge_params_inference': counts_e['params_inference_total'],
        'edge_params_trainable': counts_e['params_trainable'],
        'H_params_training': counts_h['params_training_total'],
        'H_params_inference': counts_h['params_inference_total'],
        'edge_flops': flops_e,
        'H_flops': flops_h,
        'device': str(device),
    }

    results['all_passed'] = bool(ok)
    results['n_checks'] = len(results['checks'])
    results['n_passed'] = sum(1 for v in results['checks'].values() if v['pass'])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', default=None,
                        help='optional path to write the JSON summary')
    parser.add_argument('--device', default=None,
                        help='cuda:0 or cpu; default cuda if available')
    args = parser.parse_args()
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    out = build_checks(device)
    text = json.dumps(out, indent=2)
    print(text)
    print(f"summary: {out['n_passed']}/{out['n_checks']} passed")
    if args.json:
        path = _abs(args.json)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as handle:
            handle.write(text + '\n')
    if not out['all_passed']:
        sys.exit(1)


if __name__ == '__main__':
    main()
