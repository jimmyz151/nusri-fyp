"""No-training verification for PairGeometry auxiliary supervision.

Covers MiDGeom-PairGeometry and Pair-PairGeometry.  Uses only artificial
tensors and the repository Tango CAD keypoints.  Never reads SPEED+ images,
masks, styles or labels, and never starts training or an official test.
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
from dataset.target_generators import (
    DirectionGenerator,
    HeatmapGenerator,
    PairGeometryDirectionGenerator,
)
from nets import build_spnv2
from nets.heads.geom_direction import (
    PAIR_GEOMETRY_CHANNELS,
    PAIR_GEOMETRY_INIT_INDICES,
    PAIR_GEOMETRY_UNITS,
)
from nets.heads.vitpose_pair_r import ATTACHMENT_INDICES, PAIR_I, PAIR_J
from nets.loss.middle_geometry_loss import (
    LossGeomDirectionMSE,
    LossPairGeometryMSE,
    PAIR_GEOMETRY_ATTACHMENTS,
    PAIR_GEOMETRY_I,
    PAIR_GEOMETRY_J,
    PAIR_GEOMETRY_NORM_KEYPOINTS,
    _split_pair_geometry_prediction,
    build_pair_geometry_targets,
)
from utils.cost import count_flops, parameter_counts
from utils.utils import load_tango_3d_keypoints

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

PATHS = {
    'h': 'configs/active/zznet-S-midgeom-h.yaml',
    'r': 'configs/active/zznet-S-pair-r.yaml',
    't': 'configs/active/zznet-S-pair-t.yaml',
    'edge': 'configs/active/zznet-S-midgeom-edge.yaml',
    'residual': 'configs/active/zznet-S-midgeom-pair-residual.yaml',
    'exp1': 'configs/active/zznet-S-midgeom-pair-geometry.yaml',
    'exp2': 'configs/active/zznet-S-pair-pair-geometry.yaml',
    'base': 'configs/active/zznet-S-baseline.yaml',
}

EXP1_TRAIN = 23925927
EXP1_INFER = 22725003
EXP1_FLOPS = 48070150144
EXP2_TRAIN = 24046503
EXP2_INFER = 22845579
EXP2_FLOPS = 48185985024
H_AUX = 1202988
NEW_AUX = 1200924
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


def build_model(path, seed=2025, pretrained=False):
    c = load_cfg(path)
    c.defrost()
    if not pretrained:
        c.MODEL.BACKBONE.PRETRAINED = None
    c.MODEL.PRETRAIN_FILE = None
    c.freeze()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_before = torch.random.get_rng_state().clone()
    model = build_spnv2(c)
    rng_after = torch.random.get_rng_state().clone()
    return model, c, rng_before, rng_after


def heatmap_generator():
    return HeatmapGenerator(
        [HEATMAP_SIZE[0], HEATMAP_SIZE[1]], 11, SIGMA,
        udp=True, input_size=list(INPUT_SIZE), reflect_roi=False)


def make_heatmaps(keypoints):
    gen = heatmap_generator()
    maps = [gen(np.asarray(pts, dtype=np.float32)) for pts in keypoints]
    return torch.from_numpy(np.stack(maps, axis=0))


def random_rotation(rng):
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    if float(r[0, 0]) == 0.0:
        q[:, 0] *= -1.0
        if np.linalg.det(q) < 0:
            q[:, 1] *= -1.0
    return q.astype(np.float64)


def _finite(t):
    return torch.is_tensor(t) and bool(torch.isfinite(t).all())


def _state_equal(a, b, skip_keys=()):
    sa, sb = a.state_dict(), b.state_dict()
    keys_a = [k for k in sa if k not in skip_keys]
    keys_b = [k for k in sb if k not in skip_keys]
    if keys_a != keys_b:
        return False, {
            'only_a': sorted(set(keys_a) - set(keys_b)),
            'only_b': sorted(set(keys_b) - set(keys_a)),
        }
    worst = 0.0
    for key in keys_a:
        if sa[key].shape != sb[key].shape:
            return False, {'key': key, 'shape_a': list(sa[key].shape),
                           'shape_b': list(sb[key].shape)}
        diff = float((sa[key].float() - sb[key].float()).abs().max())
        worst = max(worst, diff)
        if diff != 0.0:
            return False, {'key': key, 'max_abs': diff}
    return True, {'max_abs': worst, 'n_keys': len(keys_a)}


def _common_state_equal(parent, child):
    sp, sc = parent.state_dict(), child.state_dict()
    keys = [k for k in sp if k in sc and sp[k].shape == sc[k].shape]
    worst = 0.0
    mismatch = []
    for key in keys:
        diff = float((sp[key].float() - sc[key].float()).abs().max())
        worst = max(worst, diff)
        if diff != 0.0:
            mismatch.append({'key': key, 'max_abs': diff})
    skipped_parent = sorted(set(sp) - set(keys))
    skipped_child = sorted(set(sc) - set(keys))
    return (not mismatch), {
        'max_abs': worst,
        'n_common': len(keys),
        'mismatch': mismatch[:8],
        'parent_only_or_shape': skipped_parent,
        'child_only_or_shape': skipped_child,
    }


def reference_targets(heatmap, direction):
    """Independent loop implementation of T and V."""
    g = heatmap.detach().cpu().numpy().astype(np.float64)
    d = direction.detach().cpu().numpy().astype(np.float64)
    batch, _, height, width = g.shape
    target_pos = np.zeros((batch, 7, height, width), dtype=np.float64)
    target_dir = np.zeros((batch, 7, 3, height, width), dtype=np.float64)
    for b in range(batch):
        for k, (idx_i, idx_j) in enumerate(zip(PAIR_GEOMETRY_I, PAIR_GEOMETRY_J)):
            gi = g[b, idx_i]
            gj = g[b, idx_j]
            target_pos[b, k] = gi + gj
            delta = gi - gj
            for c in range(3):
                target_dir[b, k, c] = delta * d[b, k, c]
        for a, idx_a in enumerate(PAIR_GEOMETRY_ATTACHMENTS):
            ga = g[b, idx_a]
            target_pos[b, 4 + a] = ga
            for c in range(3):
                target_dir[b, 4 + a, c] = ga * d[b, 4 + a, c]
    return (torch.from_numpy(target_pos.astype(np.float32)),
            torch.from_numpy(target_dir.astype(np.float32)))


def pack_pair_pred(pos, direction):
    """Pack [B,7,H,W] and [B,7,3,H,W] into [B,28,H,W]."""
    return torch.cat(
        (pos, direction[:, :, 0], direction[:, :, 1], direction[:, :, 2]),
        dim=1)


def loop_pair_loss(pred, heatmap, direction):
    pos_pred, dir_pred = _split_pair_geometry_prediction(pred.float())
    target_pos, target_dir = reference_targets(heatmap, direction)
    target_pos = target_pos.to(device=pred.device, dtype=torch.float32)
    target_dir = target_dir.to(device=pred.device, dtype=torch.float32)
    batch = pred.shape[0]
    l_pos = 0.0
    l_dir = 0.0
    for b in range(batch):
        for k in range(7):
            l_pos = l_pos + torch.square(
                pos_pred[b, k] - target_pos[b, k]).sum()
            for c in range(3):
                l_dir = l_dir + torch.square(
                    dir_pred[b, k, c] - target_dir[b, k, c]).sum()
    denom = float(batch * 11)
    l_pos = l_pos / denom
    l_dir = l_dir / denom
    return 0.5 * (l_pos + l_dir), l_pos, l_dir


def original_h_joint_zero_loss(heatmap, direction_11):
    loss_fn = LossGeomDirectionMSE(num_keypoints=11)
    pred = torch.zeros(
        heatmap.shape[0], 44, heatmap.shape[2], heatmap.shape[3],
        dtype=torch.float32, device=heatmap.device)
    return loss_fn(pred, heatmap.float(), direction_11.float())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--json',
        default='results/diagnostics/pair_geometry_verify/summary.json')
    args = parser.parse_args()

    results = {
        'checks': {},
        'n_pass': 0,
        'n_total': 0,
        'device': 'cpu',
        'config_diff': {},
        'params_flops': {},
        'max_errors': {},
    }
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    results['device'] = str(device)

    def record(name, passed, detail=None):
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        results['n_total'] += 1
        if passed:
            results['n_pass'] += 1
        status = 'PASS' if passed else 'FAIL'
        print(f'[{status}] {name}')
        if detail is not None and not passed:
            print('   ', detail)

    cad = load_tango_3d_keypoints(
        _abs('src/utils/models/tangoPoints.mat')).astype(np.float64)

    # ------------------------------------------------------------------
    # 1. Config parse
    # ------------------------------------------------------------------
    hist_ok = True
    hist_detail = {}
    loaded = {}
    for label in ('h', 'r', 't', 'edge', 'residual', 'exp1', 'exp2'):
        try:
            loaded[label] = load_cfg(PATHS[label])
            hist_detail[label] = {
                'exp': loaded[label].EXP_NAME,
                'loss': str(loaded[label].MIDDLE_SUPERVISION.DIRECTION_LOSS),
                'r': bool(loaded[label].MODEL.HEAD.R_ENABLE),
            }
        except Exception as exc:  # noqa: BLE001
            hist_ok = False
            hist_detail[label] = str(exc)
    record('01_new_and_historical_configs_parse', hist_ok, hist_detail)

    diff1 = cfg_diff(loaded['h'], loaded['exp1']) if 'exp1' in loaded else {}
    diff2 = cfg_diff(loaded['t'], loaded['exp2']) if 'exp2' in loaded else {}
    results['config_diff'] = {'exp1_vs_h': diff1, 'exp2_vs_pair_t': diff2}
    expected1 = {
        'EXP_NAME': {
            'parent': 'zznet-S_baseline_v2_midgeom_h_261220_seed2025',
            'new': 'zznet-S_baseline_v2_midgeom_pair_geometry_261224_seed2025',
        },
        'MIDDLE_SUPERVISION.DIRECTION_LOSS': {
            'parent': 'gaussian_target',
            'new': 'pair_geometry',
        },
    }
    expected2 = {
        'EXP_NAME': {
            'parent': 'zznet-S_baseline_v3_pair_t_261222_seed2025',
            'new': 'zznet-S_baseline_v3_pair_pair_geometry_261224_seed2025',
        },
        'MIDDLE_SUPERVISION.DIRECTION_LOSS': {
            'parent': 'gaussian_target',
            'new': 'pair_geometry',
        },
    }
    recipe1 = False
    recipe2 = False
    if 'exp1' in loaded and 'exp2' in loaded:
        c1, c2 = loaded['exp1'], loaded['exp2']
        recipe1 = (
            c1.MODE == 'research' and c1.SEED == 2025
            and c1.AUTO_RESUME is False
            and c1.MODEL.HEAD.R_ENABLE is False
            and c1.MODEL.HEAD.R_WITH_MIDGEOM_H is False
            and c1.MODEL.HEAD.PAIR_RESIDUAL is False
            and str(c1.MODEL.HEAD.PAIR_VARIANT) == 'none'
            and c1.MODEL.HEAD.NAMES == ['heatmap', 'geom_dir']
            and [float(v) for v in c1.MODEL.HEAD.LOSS_FACTORS] == [1.0, 0.1]
            and c1.MIDDLE_SUPERVISION.ENABLE is True
            and str(c1.MIDDLE_SUPERVISION.MODE) == 'multi_layer_projection'
            and list(c1.MIDDLE_SUPERVISION.BLOCK_INDICES) == list(range(12))
            and str(c1.MIDDLE_SUPERVISION.DIRECTION_FRAME) == 'camera'
            and str(c1.MIDDLE_SUPERVISION.DIRECTION_LOSS) == 'pair_geometry'
            and c1.MIDDLE_SUPERVISION.GRAD_PROJECTION is False
            and c1.TRAIN.END_EPOCH == 30
            and c1.TRAIN.IMAGES_PER_GPU == 32
            and c1.TEST.POSE_PROTOCOL == 'spnv3'
        )
        recipe2 = (
            c2.MODE == 'research' and c2.SEED == 2025
            and c2.AUTO_RESUME is False
            and c2.MODEL.HEAD.R_ENABLE is True
            and c2.MODEL.HEAD.R_WITH_MIDGEOM_H is True
            and c2.MODEL.HEAD.R_DYNAMIC_POSITION is False
            and float(c2.MODEL.HEAD.R_PAIR_WEIGHT) == 0.10
            and float(c2.MODEL.HEAD.R_ASSIGN_WEIGHT) == 0.25
            and int(c2.MODEL.HEAD.R_CONTEXT_DIM) == 32
            and c2.MODEL.HEAD.PAIR_RESIDUAL is False
            and str(c2.MODEL.HEAD.PAIR_VARIANT) == 'none'
            and c2.MODEL.HEAD.NAMES == ['heatmap', 'geom_dir']
            and [float(v) for v in c2.MODEL.HEAD.LOSS_FACTORS] == [1.0, 0.1]
            and str(c2.MIDDLE_SUPERVISION.DIRECTION_LOSS) == 'pair_geometry'
            and c2.MIDDLE_SUPERVISION.GRAD_PROJECTION is False
        )
    record('02_resolved_config_diff_only_declared_fields',
           diff1 == expected1 and diff2 == expected2 and recipe1 and recipe2,
           {'exp1_vs_h': diff1, 'exp2_vs_t': diff2,
            'recipe1': recipe1, 'recipe2': recipe2})

    rejected = {}
    bad_cases = (
        ('pair_geometry_baseline', PATHS['base'],
         ['MIDDLE_SUPERVISION.DIRECTION_LOSS', 'pair_geometry']),
        ('pair_geometry_viewpoint', PATHS['exp1'],
         ['MIDDLE_SUPERVISION.DIRECTION_FRAME', 'viewpoint']),
        ('pair_geometry_single_block', PATHS['exp1'],
         ['MIDDLE_SUPERVISION.MODE', 'single']),
        ('pair_geometry_grad_proj', PATHS['exp1'],
         ['MIDDLE_SUPERVISION.GRAD_PROJECTION', 'True']),
        ('pair_r_without_combo', PATHS['exp2'],
         ['MODEL.HEAD.R_WITH_MIDGEOM_H', 'False']),
        ('pair_s_stack', PATHS['exp2'],
         ['MODEL.HEAD.R_DYNAMIC_POSITION', 'True']),
        ('pair_residual_stack', PATHS['exp1'],
         ['MODEL.HEAD.PAIR_RESIDUAL', 'True']),
        ('pair_geometry_joint_q', PATHS['exp1'],
         ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q']),
        ('pair_geometry_split', PATHS['exp1'],
         ['MODEL.HEAD.PAIR_VARIANT', 'split']),
        ('r_plus_middle_without_combo', PATHS['r'],
         ['MIDDLE_SUPERVISION.ENABLE', 'True']),
        ('disabled', PATHS['exp1'],
         ['MIDDLE_SUPERVISION.ENABLE', 'False']),
    )
    for label, base_path, opts in bad_cases:
        try:
            load_cfg(base_path, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    record('03_illegal_combinations_rejected', all(rejected.values()), rejected)

    # ------------------------------------------------------------------
    # 2. 3D directions
    # ------------------------------------------------------------------
    pair_ok = (
        tuple(PAIR_I) == (0, 1, 4, 5)
        and tuple(PAIR_J) == (2, 3, 6, 7)
        and tuple(ATTACHMENT_INDICES) == (8, 9, 10)
        and tuple(PAIR_GEOMETRY_I) == tuple(PAIR_I)
        and tuple(PAIR_GEOMETRY_J) == tuple(PAIR_J)
        and tuple(PAIR_GEOMETRY_ATTACHMENTS) == tuple(ATTACHMENT_INDICES)
        and len(set(PAIR_GEOMETRY_I + PAIR_GEOMETRY_J
                    + PAIR_GEOMETRY_ATTACHMENTS)) == 11
    )
    record('04_pair_and_attachment_indices_match_pair_r', pair_ok, {
        'pair_i': list(PAIR_GEOMETRY_I),
        'pair_j': list(PAIR_GEOMETRY_J),
        'attachments': list(PAIR_GEOMETRY_ATTACHMENTS),
    })

    gen_pair = PairGeometryDirectionGenerator(cad, frame='camera')
    gen_h = DirectionGenerator(cad, frame='camera')
    unit_norms = np.linalg.norm(gen_pair.unit_directions.astype(np.float64),
                                axis=1)
    unit_ok = bool(np.all(np.abs(unit_norms - 1.0) < 1e-6))
    record('05_unit_direction_norms', unit_ok, {
        'norms': unit_norms.tolist(),
        'max_abs_err': float(np.max(np.abs(unit_norms - 1.0))),
    })

    att_h = gen_h.unit_directions[8:11]
    att_pair = gen_pair.unit_directions[4:7]
    att_err = float(np.max(np.abs(att_h - att_pair)))
    record('06_attachment_directions_match_original_h', att_err == 0.0, {
        'max_abs': att_err,
        'center': gen_pair.center.tolist(),
        'h_center': gen_h.center.tolist(),
    })

    rng = np.random.RandomState(2025)
    rot_err = 0.0
    cad_err = 0.0
    for _ in range(16):
        rot = random_rotation(rng)
        d_pair = gen_pair(rot).astype(np.float64)
        for k, (idx_i, idx_j) in enumerate(zip(PAIR_GEOMETRY_I, PAIR_GEOMETRY_J)):
            delta_cam = rot.T @ (cad[idx_i] - cad[idx_j])
            delta_cam = delta_cam / np.linalg.norm(delta_cam)
            rot_err = max(rot_err, float(np.max(np.abs(d_pair[k] - delta_cam))))
            row = (cad[idx_i] - cad[idx_j])
            row = row / np.linalg.norm(row)
            cad_err = max(cad_err, float(np.max(np.abs(
                d_pair[k] - (row @ rot)))))
        d_h = gen_h(rot).astype(np.float64)
        for a, idx_a in enumerate(PAIR_GEOMETRY_ATTACHMENTS):
            rot_err = max(rot_err, float(np.max(np.abs(
                d_pair[4 + a] - d_h[idx_a]))))
    record('07_camera_rotation_convention_matches_cad',
           rot_err < 1e-6 and cad_err < 1e-6, {
               'max_abs_vs_rotated_delta': rot_err,
               'max_abs_row_form': cad_err,
           })
    results['max_errors']['direction_rotation'] = rot_err

    # ------------------------------------------------------------------
    # 3. Target construction
    # ------------------------------------------------------------------
    rng_pts = np.random.RandomState(7)
    pts = rng_pts.uniform(0.15, 0.85, size=(4, 11, 2)).astype(np.float32)
    heat = make_heatmaps(pts)
    dirs = []
    for _ in range(4):
        dirs.append(gen_pair(random_rotation(rng_pts)))
    direction = torch.from_numpy(np.stack(dirs, axis=0))
    t_vec, v_vec = build_pair_geometry_targets(heat, direction)
    t_ref, v_ref = reference_targets(heat, direction)
    t_err = float((t_vec.cpu() - t_ref).abs().max())
    v_err = float((v_vec.cpu() - v_ref).abs().max())
    record('08_vectorized_targets_match_loop_reference',
           t_err < 1e-6 and v_err < 1e-6, {
               't_max_abs': t_err, 'v_max_abs': v_err,
               't_shape': list(t_vec.shape), 'v_shape': list(v_vec.shape),
           })
    results['max_errors']['target_vectorized'] = max(t_err, v_err)

    # Swap pair ids and direction definition: T and V stay the same.
    heat_swap = heat.clone()
    dir_swap = direction.clone()
    for k, (idx_i, idx_j) in enumerate(zip(PAIR_GEOMETRY_I, PAIR_GEOMETRY_J)):
        heat_swap[:, idx_i] = heat[:, idx_j]
        heat_swap[:, idx_j] = heat[:, idx_i]
        dir_swap[:, k] = -direction[:, k]
    t_swap, v_swap = build_pair_geometry_targets(heat_swap, dir_swap)
    swap_t = float((t_swap - t_vec).abs().max())
    swap_v = float((v_swap - v_vec).abs().max())
    record('09_pair_swap_leaves_targets_unchanged',
           swap_t < 1e-6 and swap_v < 1e-6, {
               't_max_abs': swap_t, 'v_max_abs': swap_v,
           })

    overlap_pts = np.full((1, 11, 2), 0.5, dtype=np.float32)
    overlap_pts[0, 8:] = np.array(
        [[0.3, 0.3], [0.7, 0.3], [0.5, 0.7]], dtype=np.float32)
    g_ov = make_heatmaps(overlap_pts)
    d_ov = torch.from_numpy(gen_pair(np.eye(3, dtype=np.float64))[None])
    t_ov, v_ov = build_pair_geometry_targets(g_ov, d_ov)
    overlap_t = float((t_ov[:, 0] - 2.0 * g_ov[:, 0]).abs().max())
    overlap_v = float(v_ov[:, 0].abs().max())
    record('10_full_overlap_gives_t_2g_and_v_zero',
           overlap_t < 1e-6 and overlap_v < 1e-6, {
               't_max_abs': overlap_t, 'v_max_abs': overlap_v,
               't_max': float(t_ov[:, 0].max()),
           })

    one_out = pts[:1].copy()
    one_out[0, 0] = np.array([-0.15, 0.50], dtype=np.float32)
    g_one = make_heatmaps(one_out)
    d_one = direction[:1]
    t_one, v_one = build_pair_geometry_targets(g_one, d_one)
    remain = g_one[:, 2]
    one_t = float((t_one[:, 0] - (g_one[:, 0] + remain)).abs().max())
    expected_v = (g_one[:, 0] - remain).unsqueeze(1) * d_one[:, 0, :, None, None]
    one_v = float((v_one[:, 0] - expected_v).abs().max())
    sign_ok = True
    if float(remain.max()) > 0.0 and float(g_one[:, 0].max()) == 0.0:
        # Only j remains: V should follow -d on the remaining support.
        support = remain > 1e-6
        if bool(support.any()):
            gathered = v_one[:, 0][:, :, support[0]]
            d_b = d_one[:, 0, :, None]
            sign_ok = bool(((gathered * d_b) <= 1e-6).all())
    record('11_single_out_of_frame_keeps_other_gaussian_and_sign',
           one_t < 1e-6 and one_v < 1e-6 and sign_ok
           and float(g_one[:, 0].abs().sum()) >= 0.0, {
               't_max_abs': one_t, 'v_max_abs': one_v,
               'g_i_sum': float(g_one[:, 0].sum()),
               'g_j_sum': float(remain.sum()),
               'sign_ok': sign_ok,
           })

    both_out = pts[:1].copy()
    both_out[0, 0] = np.array([-1.5, -1.5], dtype=np.float32)
    both_out[0, 2] = np.array([2.5, 2.5], dtype=np.float32)
    g_both = make_heatmaps(both_out)
    t_both, v_both = build_pair_geometry_targets(g_both, d_one)
    both_zero = (
        float(g_both[:, 0].abs().max()) == 0.0
        and float(g_both[:, 2].abs().max()) == 0.0
        and float(t_both[:, 0].abs().max()) == 0.0
        and float(v_both[:, 0].abs().max()) == 0.0
    )
    record('12_both_out_of_frame_without_support_is_zero', both_zero, {
        'g_i_max': float(g_both[:, 0].abs().max()),
        'g_j_max': float(g_both[:, 2].abs().max()),
        't_max': float(t_both[:, 0].abs().max()),
        'v_max': float(v_both[:, 0].abs().max()),
    })

    tail_pts = pts[:1].copy()
    tail_pts[0, 0] = np.array([-0.02, 0.50], dtype=np.float32)
    g_tail = make_heatmaps(tail_pts)
    t_tail, v_tail = build_pair_geometry_targets(g_tail, d_one)
    tail_kept = float(g_tail[:, 0].sum()) > 0.0
    tail_t = float((t_tail[:, 0] - (g_tail[:, 0] + g_tail[:, 2])).abs().max())
    record('13_partial_gaussian_tail_is_kept',
           tail_kept and tail_t < 1e-6, {
               'tail_sum': float(g_tail[:, 0].sum()),
               't_max_abs': tail_t,
               'v_sum': float(v_tail[:, 0].abs().sum()),
           })

    support = (heat[:, list(PAIR_GEOMETRY_I)] != 0) | (
        heat[:, list(PAIR_GEOMETRY_J)] != 0)
    outside_t = t_vec[:, :4][~support]
    outside_v = v_vec[:, :4][~support.unsqueeze(2).expand_as(v_vec[:, :4])]
    outside_ok = (
        (outside_t.numel() == 0 or float(outside_t.abs().max()) == 0.0)
        and (outside_v.numel() == 0 or float(outside_v.abs().max()) == 0.0)
    )
    att_support = heat[:, 8:11] != 0
    att_out_t = t_vec[:, 4:][~att_support]
    att_out_v = v_vec[:, 4:][~att_support.unsqueeze(2).expand_as(v_vec[:, 4:])]
    outside_ok = outside_ok and (
        att_out_t.numel() == 0 or float(att_out_t.abs().max()) == 0.0
    ) and (
        att_out_v.numel() == 0 or float(att_out_v.abs().max()) == 0.0
    )
    record('14_no_response_outside_original_gaussian_support', outside_ok, {
        'pair_outside_t': 0.0 if outside_t.numel() == 0
        else float(outside_t.abs().max()),
    })

    # ------------------------------------------------------------------
    # 4. Energy matching, >= 64 artificial poses
    # ------------------------------------------------------------------
    rng_e = np.random.RandomState(11)
    energy_err = 0.0
    joint_err = 0.0
    n_pose = 64
    energy_pts = rng_e.uniform(0.05, 0.95, size=(n_pose, 11, 2)).astype(np.float32)
    energy_pts[0, 0] = energy_pts[0, 2]
    energy_heat = make_heatmaps(energy_pts)
    energy_dirs = []
    energy_dirs_h = []
    for _ in range(n_pose):
        rot = random_rotation(rng_e)
        energy_dirs.append(gen_pair(rot))
        energy_dirs_h.append(gen_h(rot))
    energy_dir = torch.from_numpy(np.stack(energy_dirs, axis=0))
    energy_dir_h = torch.from_numpy(np.stack(energy_dirs_h, axis=0))
    t_e, v_e = build_pair_geometry_targets(energy_heat, energy_dir)
    for k, (idx_i, idx_j) in enumerate(zip(PAIR_GEOMETRY_I, PAIR_GEOMETRY_J)):
        lhs = t_e[:, k].square() + v_e[:, k].square().sum(dim=1)
        rhs = 2.0 * (energy_heat[:, idx_i].square() + energy_heat[:, idx_j].square())
        energy_err = max(energy_err, float((lhs - rhs).abs().max()))
    pair_joint = (t_e.square().sum(dim=(1, 2, 3))
                  + v_e.square().sum(dim=(1, 2, 3, 4)))
    h_joint = 2.0 * energy_heat.square().sum(dim=(1, 2, 3))
    joint_err = float((pair_joint - h_joint).abs().max())
    record('15_pixelwise_and_joint_target_energy_match_h',
           energy_err < 1e-5 and joint_err < 1e-4, {
               'n_pose': n_pose,
               'pixel_max_abs': energy_err,
               'joint_max_abs': joint_err,
           })
    results['max_errors']['energy_pixel'] = energy_err
    results['max_errors']['energy_joint'] = joint_err

    # ------------------------------------------------------------------
    # 5. Loss
    # ------------------------------------------------------------------
    loss_fn = LossPairGeometryMSE(num_keypoints=11)
    t_gt, v_gt = build_pair_geometry_targets(heat, direction)
    pred_ideal = pack_pair_pred(t_gt, v_gt)
    loss_ideal = loss_fn(pred_ideal, heat, direction)
    record('16_ideal_prediction_loss_near_zero',
           float(loss_ideal.detach()) < 1e-10, {
               'l_geo': float(loss_ideal.detach()),
           })

    pred_zero = torch.zeros_like(pred_ideal)
    loss_zero = loss_fn(pred_zero, heat, direction)
    loss_h_zero = original_h_joint_zero_loss(heat, torch.from_numpy(
        np.stack([gen_h(random_rotation(np.random.RandomState(3 + i)))
                  for i in range(heat.shape[0])], axis=0)))
    # Use the matching camera directions for original H on the same rotations
    # already stored in `direction` / reconstructed below.
    h_dirs = []
    rng_h = np.random.RandomState(7)
    _ = rng_h.uniform(0.15, 0.85, size=(4, 11, 2))
    for _ in range(4):
        h_dirs.append(gen_h(random_rotation(rng_h)))
    direction_h = torch.from_numpy(np.stack(h_dirs, axis=0))
    loss_h_zero = original_h_joint_zero_loss(heat, direction_h)
    zero_err = abs(float(loss_zero.detach()) - float(loss_h_zero.detach()))
    record('17_zero_prediction_joint_loss_matches_original_h',
           zero_err < 1e-5, {
               'pair_geo': float(loss_zero.detach()),
               'h_geo': float(loss_h_zero.detach()),
               'abs_err': zero_err,
           })
    results['max_errors']['zero_joint_loss'] = zero_err

    pred_delta = pred_ideal.clone()
    pred_delta[0, 7, 10, 12] += 0.25  # x-direction of unit 0, one pixel
    loss_delta = loss_fn(pred_delta, heat, direction)
    # Only one pixel of one XYZ channel changes: delta L_dir = 0.25^2 / (B*11)
    # L_geo = 0.5 * L_dir_delta
    expected_delta = 0.5 * ((0.25 ** 2) / (heat.shape[0] * 11.0))
    hand_err = abs(float((loss_delta - loss_ideal).detach()) - expected_delta)
    record('18_single_pixel_perturbation_matches_hand_calculation',
           hand_err < 1e-7, {
               'delta_loss': float((loss_delta - loss_ideal).detach()),
               'expected': expected_delta,
               'abs_err': hand_err,
           })

    loop_loss, loop_pos, loop_dir = loop_pair_loss(pred_delta, heat, direction)
    vec_err = abs(float(loss_delta.detach()) - float(loop_loss.detach()))
    record('19_loop_loss_matches_vectorized_loss', vec_err < 1e-6, {
        'vectorized': float(loss_delta.detach()),
        'loop': float(loop_loss.detach()),
        'abs_err': vec_err,
        'loop_pos': float(loop_pos.detach()),
        'loop_dir': float(loop_dir.detach()),
    })

    # Denominator 11: repeating the 7-unit mean would change the value.
    loss_fn(pred_zero, heat, direction)
    pos_pred, dir_pred = _split_pair_geometry_prediction(pred_zero.float())
    wrong_mean7 = (
        (pos_pred - t_gt).square().sum() / (heat.shape[0] * 7.0))
    right_den = (
        (pos_pred - t_gt).square().sum() / (heat.shape[0] * 11.0))
    denom_ok = (
        abs(float(loss_fn.last_components['geom_pos']) - float(right_den)) < 1e-6
        and abs(float(right_den) - float(wrong_mean7)) > 1e-4
    )
    # XYZ summed: averaging XYZ would divide L_dir by 3.
    dir_sum = (dir_pred - v_gt).square().sum() / (heat.shape[0] * 11.0)
    dir_avg = dir_sum / 3.0
    xyz_ok = (
        abs(float(loss_fn.last_components['geom_ori']) - float(dir_sum)) < 1e-6
        and abs(float(dir_sum) - float(dir_avg)) > 1e-4
    )
    record('20_denominator_11_and_xyz_summed', denom_ok and xyz_ok, {
        'geom_pos': float(loss_fn.last_components['geom_pos']),
        'right_den': float(right_den),
        'wrong_mean7': float(wrong_mean7),
        'geom_ori': float(loss_fn.last_components['geom_ori']),
        'dir_sum': float(dir_sum),
        'dir_avg_xyz': float(dir_avg),
    })

    # ------------------------------------------------------------------
    # 6-8. Init, gradients, full model, params/FLOPs
    # ------------------------------------------------------------------
    model_h, cfg_h, _, rng_h_after = build_model(PATHS['h'], seed=2025)
    model_1, cfg_1, _, rng_1_after = build_model(PATHS['exp1'], seed=2025)
    model_t, cfg_t, _, rng_t_after = build_model(PATHS['t'], seed=2025)
    model_2, cfg_2, _, rng_2_after = build_model(PATHS['exp2'], seed=2025)

    common_h, common_h_detail = _common_state_equal(model_h, model_1)
    common_t, common_t_detail = _common_state_equal(model_t, model_2)
    aux_common, aux_common_detail = _common_state_equal(
        model_1.heads[1], model_2.heads[1])
    proj_ok = True
    proj_detail = {}
    for idx in range(12):
        w_h = model_h.heads[1].depth_projections[idx].proj.weight
        w_1 = model_1.heads[1].depth_projections[idx].proj.weight
        w_t = model_t.heads[1].depth_projections[idx].proj.weight
        w_2 = model_2.heads[1].depth_projections[idx].proj.weight
        d_h1 = float((w_h - w_1).abs().max().detach())
        d_t2 = float((w_t - w_2).abs().max().detach())
        d_12 = float((w_1 - w_2).abs().max().detach())
        proj_detail[f'proj{idx}'] = {
            'h_vs_exp1': d_h1, 't_vs_exp2': d_t2, 'exp1_vs_exp2': d_12}
        proj_ok = proj_ok and d_h1 == 0.0 and d_t2 == 0.0 and d_12 == 0.0

    extract_ok = True
    extract_detail = {}
    src_w = model_h.heads[1].head.weight.detach()
    dst_w = model_1.heads[1].head.weight.detach()
    src_b = model_h.heads[1].head.bias.detach()
    dst_b = model_1.heads[1].head.bias.detach()
    for group in range(4):
        for dst_k, src_k in enumerate(PAIR_GEOMETRY_INIT_INDICES):
            dw = float((dst_w[group * 7 + dst_k]
                        - src_w[group * 11 + src_k]).abs().max())
            db = float((dst_b[group * 7 + dst_k]
                        - src_b[group * 11 + src_k]).abs().max())
            extract_detail[f'g{group}_k{dst_k}'] = {'w': dw, 'b': db}
            extract_ok = extract_ok and dw == 0.0 and db == 0.0
    rng_ok = bool(torch.equal(rng_h_after, rng_1_after)
                  and torch.equal(rng_t_after, rng_2_after))
    record('21_common_init_projections_and_rng_match_parents',
           common_h and common_t and aux_common and proj_ok and extract_ok
           and rng_ok
           and tuple(model_1.heads[1].head.weight.shape) == (28, 128, 1, 1)
           and tuple(model_2.heads[1].head.weight.shape) == (28, 128, 1, 1)
           and int(cfg_1.DATASET.NUM_KEYPOINTS) == 11
           and int(model_1.heads[1].num_keypoints) == 11
           and int(model_1.heads[1].num_geometry_units) == 7,
           {'common_h': common_h_detail, 'common_t': common_t_detail,
            'aux_common': aux_common_detail, 'proj': proj_detail,
            'extract_ok': extract_ok, 'rng_ok': rng_ok})

    model_h.to(device)
    model_1.to(device)
    model_t.to(device)
    model_2.to(device)
    img1 = torch.randn(1, 3, 448, 448, device=device)
    img2 = torch.randn(2, 3, 448, 448, device=device)

    model_h.eval()
    model_1.eval()
    model_t.eval()
    model_2.eval()
    with torch.no_grad():
        pred_h = model_h(img1, is_train=False, gpu=device)[0]
        pred_1 = model_1(img1, is_train=False, gpu=device)[0]
        pred_t = model_t(img1, is_train=False, gpu=device)[0]
        pred_2 = model_2(img1, is_train=False, gpu=device)[0]
    main_h = float((pred_h - pred_1).abs().max())
    main_t = float((pred_t - pred_2).abs().max())
    record('22_main_head_initial_prediction_matches_parents',
           main_h == 0.0 and main_t == 0.0
           and tuple(pred_1.shape) == (1, 11, 112, 112)
           and tuple(pred_2.shape) == (1, 11, 112, 112), {
               'exp1_vs_h': main_h, 'exp2_vs_t': main_t,
           })

    # Training targets for models.
    train_pts = rng_pts.uniform(0.2, 0.8, size=(2, 11, 2)).astype(np.float32)
    train_heat = make_heatmaps(train_pts).to(device)
    train_dir = torch.from_numpy(np.stack(
        [gen_pair(random_rotation(rng_pts)) for _ in range(2)], axis=0)).to(device)
    train_kp = torch.from_numpy(train_pts).to(device)

    def _block_grads(model):
        detail = {}
        ok = True
        for idx, block in enumerate(model.backbone.model.blocks):
            grads = [p.grad for p in block.parameters() if p.requires_grad]
            finite = all(g is None or bool(torch.isfinite(g).all()) for g in grads)
            nonzero = any(g is not None and float(g.abs().sum()) > 0.0
                          for g in grads)
            detail[f'block{idx}'] = {'finite': finite, 'nonzero': nonzero}
            ok = ok and finite and nonzero
        return ok, detail

    model_1.train()
    model_1.zero_grad(set_to_none=True)
    feats_1 = model_1.backbone(img2)
    feats_1 = model_1.neck(feats_1)
    l_geo_only, geo_items = model_1.heads[1](
        feats_1, heatmap=train_heat, direction=train_dir)
    l_geo_only.backward()
    geo_blocks_ok, geo_blocks = _block_grads(model_1)
    aux_grad_ok = all(
        p.grad is not None and bool(torch.isfinite(p.grad).all())
        and float(p.grad.abs().sum()) > 0.0
        for p in model_1.heads[1].parameters())
    record('23_pair_geometry_loss_sends_finite_nonzero_grad_to_12_blocks',
           geo_blocks_ok and aux_grad_ok and _finite(l_geo_only)
           and tuple(model_1.heads[1].decode(feats_1).shape) == (2, 28, 112, 112),
           {'blocks': geo_blocks, 'l_geo': float(l_geo_only.detach()),
            'items': {k: float(v) for k, v in geo_items.items()}})

    model_1.zero_grad(set_to_none=True)
    loss_1, items_1 = model_1(
        img2, is_train=True, gpu=device,
        heatmap=train_heat, direction=train_dir)
    expected_1 = items_1['hmap'] + 0.1 * items_1['geom_dir']
    loss_1.backward()
    main_grad_1 = any(
        p.grad is not None and float(p.grad.abs().sum()) > 0.0
        for p in model_1.heads[0].parameters())
    aux_grad_1 = any(
        p.grad is not None and float(p.grad.abs().sum()) > 0.0
        for p in model_1.heads[1].parameters())
    factor_ok_1 = abs(float(loss_1.detach()) - float(expected_1)) < 1e-5
    record('24_exp1_total_loss_main_aux_grads_and_single_0p1',
           factor_ok_1 and main_grad_1 and aux_grad_1 and _finite(loss_1), {
               'total': float(loss_1.detach()),
               'hmap': float(items_1['hmap']),
               'geom_dir': float(items_1['geom_dir']),
               'expected': float(expected_1),
           })

    model_2.train()
    model_2.zero_grad(set_to_none=True)
    loss_2, items_2 = model_2(
        img2, is_train=True, gpu=device,
        heatmap=train_heat, direction=train_dir, keypoints=train_kp)
    expected_2 = items_2['hmap'] + 0.1 * items_2['geom_dir']
    r_ok = (
        abs(float(items_2['r_pair_weighted'])
            - 0.10 * float(items_2['r_pair'])) < 1e-6
        and abs(float(items_2['r_assign_weighted'])
                - 0.25 * float(items_2['r_assign'])) < 1e-6
        and abs(float(items_2['hmap']) - (
            float(items_2['r_main']) + float(items_2['r_pair_weighted'])
            + float(items_2['r_assign_weighted']))) < 1e-5
        and abs(float(loss_2.detach()) - float(expected_2)) < 1e-5
    )
    loss_2.backward()
    r_head = model_2.heads[0]
    identity_ok = (
        r_head.context_fc2.weight.grad is not None
        and bool(torch.isfinite(r_head.context_fc2.weight.grad).all())
        and float(r_head.context_fc2.weight.grad.abs().sum()) > 0.0
        and r_head.local_proj.weight.grad is not None
        and bool(torch.isfinite(r_head.local_proj.weight.grad).all())
        and float(r_head.local_proj.weight.grad.abs().sum()) > 0.0
    )
    geo_blocks_2, geo_blocks_2_detail = _block_grads(model_2)
    record('25_exp2_r_weights_identity_context_and_0p1_once',
           r_ok and identity_ok and geo_blocks_2 and _finite(loss_2), {
               'total': float(loss_2.detach()),
               'hmap': float(items_2['hmap']),
               'geom_dir': float(items_2['geom_dir']),
               'r_pair': float(items_2['r_pair']),
               'r_assign': float(items_2['r_assign']),
               'r_pair_weighted': float(items_2['r_pair_weighted']),
               'r_assign_weighted': float(items_2['r_assign_weighted']),
               'blocks': geo_blocks_2_detail,
           })

    fp32_ok = _finite(loss_1) and _finite(loss_2)
    bf16_ok = False
    bf16_detail = {}
    if device.type == 'cuda':
        model_1.zero_grad(set_to_none=True)
        model_2.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss_1b, items_1b = model_1(
                img2, is_train=True, gpu=device,
                heatmap=train_heat, direction=train_dir)
            loss_2b, items_2b = model_2(
                img2, is_train=True, gpu=device,
                heatmap=train_heat, direction=train_dir, keypoints=train_kp)
        loss_1b.backward()
        loss_2b.backward()
        grads_finite = all(
            p.grad is None or bool(torch.isfinite(p.grad).all())
            for p in list(model_1.parameters()) + list(model_2.parameters()))
        bf16_ok = (
            bool(torch.isfinite(loss_1b.detach()))
            and bool(torch.isfinite(loss_2b.detach()))
            and grads_finite
            and model_1.heads[1].loss.last_components['geom_pos'].dtype
            == torch.float32
        )
        bf16_detail = {
            'loss1': float(loss_1b.detach()),
            'loss2': float(loss_2b.detach()),
            'geom_pos_dtype': str(
                model_1.heads[1].loss.last_components['geom_pos'].dtype),
            'grads_finite': bool(grads_finite),
        }
    else:
        bf16_detail = {'skipped': 'cuda unavailable'}
    record('26_fp32_and_cuda_bf16_autocast', fp32_ok and bf16_ok, bf16_detail)

    # Full model train/infer, B=1 already covered; B=2 train above.
    model_1.eval()
    model_2.eval()
    with torch.no_grad():
        out_1b1 = model_1(img1, is_train=False, gpu=device)
        out_1b2 = model_1(img2, is_train=False, gpu=device)
        out_2b1 = model_2(img1, is_train=False, gpu=device)
        out_2b2 = model_2(img2, is_train=False, gpu=device)
    infer_ok = (
        isinstance(out_1b1, list) and len(out_1b1) == 1
        and tuple(out_1b1[0].shape) == (1, 11, 112, 112)
        and tuple(out_1b2[0].shape) == (2, 11, 112, 112)
        and tuple(out_2b1[0].shape) == (1, 11, 112, 112)
        and tuple(out_2b2[0].shape) == (2, 11, 112, 112)
        and model_1.backbone._aux_handle is None
        and model_1.backbone._aux_handles == []
        and getattr(model_1.heads[1], 'training_only', False) is True
    )
    record('27_inference_outputs_11_heatmaps_without_gt', infer_ok, {
        'b1': list(out_1b1[0].shape),
        'b2': list(out_1b2[0].shape),
    })

    stripped_1 = build_model(PATHS['exp1'], seed=2025)[0].to(device)
    stripped_1.load_state_dict(model_1.state_dict(), strict=True)
    stripped_1.eval()
    with torch.no_grad():
        before = stripped_1(img1, is_train=False, gpu=device)[0]
    stripped_1.strip_training_only_heads()
    stripped_1.eval()
    with torch.no_grad():
        after = stripped_1(img1, is_train=False, gpu=device)[0]
    strip_err = float((before - after).abs().max())
    record('28_strip_aux_head_eval_output_identical', strip_err == 0.0, {
        'max_abs': strip_err,
        'n_heads_after': len(stripped_1.heads),
    })

    ckpt_ok = True
    ckpt_detail = {}
    with tempfile.TemporaryDirectory() as tmp:
        for label, model in (('exp1', model_1), ('exp2', model_2)):
            path = os.path.join(tmp, f'{label}.pth.tar')
            torch.save({'state_dict': model.state_dict()}, path)
            loaded_model = build_model(
                PATHS[label], seed=1)[0]
            blob = torch.load(path, map_location='cpu')
            loaded_model.load_state_dict(blob['state_dict'], strict=True)
            loaded_model.to(device).eval()
            model.eval()
            with torch.no_grad():
                a = model(img1, is_train=False, gpu=device)[0]
                b = loaded_model(img1, is_train=False, gpu=device)[0]
            err = float((a - b).abs().max())
            ckpt_detail[label] = err
            ckpt_ok = ckpt_ok and err == 0.0
    record('29_checkpoint_strict_save_and_reload', ckpt_ok, ckpt_detail)

    hist_build = True
    hist_build_detail = {}
    for label in ('h', 'r', 't', 'edge', 'residual', 'base'):
        try:
            m, _, _, _ = build_model(PATHS[label], seed=2025)
            hist_build_detail[label] = int(sum(p.numel() for p in m.parameters()))
        except Exception as exc:  # noqa: BLE001
            hist_build = False
            hist_build_detail[label] = str(exc)
    record('30_historical_models_still_build', hist_build, hist_build_detail)

    counts_1 = parameter_counts(model_1)
    counts_2 = parameter_counts(model_2)
    counts_h = parameter_counts(model_h)
    counts_t = parameter_counts(model_t)
    flops_1 = count_flops(model_1, cfg_1, device)
    flops_2 = count_flops(model_2, cfg_2, device)
    aux_1 = int(sum(p.numel() for p in model_1.heads[1].parameters()))
    aux_h = int(sum(p.numel() for p in model_h.heads[1].parameters()))
    params_ok = (
        counts_1['params_training_total'] == EXP1_TRAIN
        and counts_1['params_inference_total'] == EXP1_INFER
        and counts_2['params_training_total'] == EXP2_TRAIN
        and counts_2['params_inference_total'] == EXP2_INFER
        and flops_1 == EXP1_FLOPS
        and flops_2 == EXP2_FLOPS
        and aux_h == H_AUX
        and aux_1 == NEW_AUX
        and (H_AUX - NEW_AUX) == (44 - 28) * (128 + 1)
        and counts_h['params_training_total'] - counts_1['params_training_total']
        == 2064
        and counts_t['params_training_total'] - counts_2['params_training_total']
        == 2064
    )
    results['params_flops'] = {
        'exp1_training': counts_1['params_training_total'],
        'exp1_inference': counts_1['params_inference_total'],
        'exp1_flops': flops_1,
        'exp2_training': counts_2['params_training_total'],
        'exp2_inference': counts_2['params_inference_total'],
        'exp2_flops': flops_2,
        'aux_h': aux_h,
        'aux_pair_geometry': aux_1,
        'expected': {
            'exp1_training': EXP1_TRAIN,
            'exp1_inference': EXP1_INFER,
            'exp1_flops': EXP1_FLOPS,
            'exp2_training': EXP2_TRAIN,
            'exp2_inference': EXP2_INFER,
            'exp2_flops': EXP2_FLOPS,
        },
        'latency': 'missing',
        'peak_memory': 'missing',
        'train_time': 'missing',
    }
    record('31_parameter_and_flop_counts_match_expected', params_ok,
           results['params_flops'])

    out_path = args.json
    if out_path:
        out_abs = _abs(out_path)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        with open(out_abs, 'w') as handle:
            json.dump(results, handle, indent=2, default=str)
        print(f'wrote {out_abs}')
    print(f"{results['n_pass']}/{results['n_total']} passed")
    return 0 if results['n_pass'] == results['n_total'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
