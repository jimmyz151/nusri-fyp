"""No-training verification for MiDGeom-CADVoting.

Uses only artificial tensors, random rigid poses and the repository Tango CAD
file.  Never reads SPEED+ images, masks, styles or labels and never starts
training, subset evaluation, real-data probes or tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import math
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
    CAD_FEEDBACK_AFTER_BLOCK,
    CAD_GRID_SIZE,
    CAD_READOUT_DEPTH_OUT,
    CAD_READOUT_LINEAR_STD,
    CAD_TOKEN_CENTER,
    CAD_VOTING_CHANNELS,
    CadGeometryFeedback,
    CadGeometryReadout,
    build_cad_geometry_matrices,
    cad_discrepancy_maps,
    perspective_cad_feedback,
    spatial_voting_coordinates,
)
from nets.loss.cad_feedback_loss import LossCadReadout, compute_cad_targets
from utils.cost import count_flops, parameter_counts
from utils.utils import load_tango_3d_keypoints

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
PARENT_CFG = 'configs/active/zznet-S-midgeom-cad-feedback.yaml'
EXP_CFG = 'configs/active/zznet-S-midgeom-cad-voting.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
B_CFG = 'configs/active/zznet-S-midgeom-camera.yaml'
READOUT_CFG = 'configs/active/zznet-S-midgeom-cad-readout.yaml'
PAIR_R_CFG = 'configs/active/zznet-S-pair-r.yaml'
EXP_NAME = 'zznet-S_baseline_v2_midgeom_cad_voting_261227_seed2025'

H_TRAIN = 23927991
H_INFER = 22725003
H_TRAIN_ONLY = 1202988
H_FLOPS = 48070150144
CAD_PARAMS = 384 * 32 + 32 * 33 + 1568 * 3 + 3 + 11 * 384
EXP_TRAIN = H_TRAIN + CAD_PARAMS
EXP_INFER = H_INFER + CAD_PARAMS
EXP_FLOPS = 48097706726
KNOWN_CAD_KEYS = {
    'cad_coord_loss',
    'cad_depth_loss',
    'cad_read_weighted',
    'cad_discrepancy_rms',
    'cad_injection_rms',
    'cad_feature_rms',
    'cad_min_relative_depth',
}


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
    for key, value in src_sd.items():
        if key in dst_sd and dst_sd[key].shape == value.shape:
            dst_sd[key] = value.clone()
    dst.load_state_dict(dst_sd, strict=True)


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


def pose_from_center(rng, distance, rotation=None):
    rot = random_rotation(rng) if rotation is None else rotation
    center = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3),
                       distance], dtype=np.float64)
    return rot, rot.T.copy(), center


def make_training_targets(n, device, seed=77):
    rng = np.random.default_rng(seed)
    kp = torch.from_numpy(rng.uniform(0.05, 0.95, size=(n, 11, 2))
                          ).float().to(device)
    hm = torch.rand(n, 11, 112, 112, device=device)
    direction = torch.randn(n, 11, 3, device=device)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    rot_mats, trans = [], []
    for _ in range(n):
        rot = random_rotation(rng)
        rot_mats.append(rot.T.copy())
        trans.append(rng.uniform(-0.3, 0.3, size=3)
                     + np.array([0.0, 0.0, rng.uniform(2.5, 6.0)]))
    rot_t = torch.from_numpy(np.stack(rot_mats)).float().to(device)
    trans = torch.from_numpy(np.stack(trans)).float().to(device)
    return kp, hm, direction, rot_t, trans


def reference_spatial_voting(raw):
    """Independent FP64 reference for spatial_voting_coordinates."""
    arr = np.asarray(raw.detach().cpu().numpy(), dtype=np.float64)
    b, c, h, w = arr.shape
    k = c // 3
    coords_y, coords_x = np.meshgrid(
        np.arange(h, dtype=np.float64) - CAD_TOKEN_CENTER,
        np.arange(w, dtype=np.float64) - CAD_TOKEN_CENTER, indexing='ij')
    out = np.zeros((b, k, 2), dtype=np.float64)
    for bi in range(b):
        for ki in range(k):
            score = arr[bi, 3 * ki].reshape(-1)
            shift = score - score.max()
            exp = np.exp(shift)
            weight = exp / exp.sum()
            off_x = arr[bi, 3 * ki + 1].reshape(-1)
            off_y = arr[bi, 3 * ki + 2].reshape(-1)
            out[bi, ki, 0] = np.sum(
                weight * (coords_x.reshape(-1) + off_x))
            out[bi, ki, 1] = np.sum(
                weight * (coords_y.reshape(-1) + off_y))
    return torch.from_numpy(out)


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
    cfg_parent = load_cfg(PARENT_CFG)
    diff = cfg_diff(cfg_parent, cfg_new)
    allowed = {'EXP_NAME', 'CAD_FEEDBACK.READOUT'}
    checker.check(
        '0 config differs from CADFeedback only in EXP_NAME and READOUT voting',
        bool(cfg_new.CAD_FEEDBACK.ENABLE)
        and str(cfg_new.CAD_FEEDBACK.READOUT) == 'voting'
        and not bool(cfg_new.CAD_FEEDBACK.DECOUPLE_READOUT)
        and str(cfg_new.EXP_NAME) == EXP_NAME
        and int(cfg_new.SEED) == 2025 and int(cfg_new.TRAIN.END_EPOCH) == 30
        and set(diff) == allowed
        and cfg_new.MODEL.HEAD.NAMES == ['heatmap', 'geom_dir']
        and [float(v) for v in cfg_new.MODEL.HEAD.LOSS_FACTORS]
        == [1.0, 0.1]
        and cfg_new.TEST.HEAD == ['heatmap']
        and cfg_new.TEST.POSE_PROTOCOL == 'spnv3',
        str(diff))

    # 1. Invalid / stacked configurations are rejected.
    reject_ok = True
    reject_detail = []
    cases = [
        ('bad readout', EXP_CFG, ['CAD_FEEDBACK.READOUT', 'bad']),
        ('voting without feedback', BASE_CFG,
         ['CAD_FEEDBACK.READOUT', 'voting']),
        ('voting + CADDecoupled', EXP_CFG,
         ['CAD_FEEDBACK.DECOUPLE_READOUT', 'True']),
        ('voting + no multi projection', EXP_CFG,
         ['MIDDLE_SUPERVISION.BLOCK_INDICES', '[0]']),
    ]
    for label, path, opts in cases:
        try:
            load_cfg(path, opts)
            reject_ok = False
            reject_detail.append(f'{label}:accepted')
        except ValueError as exc:
            reject_detail.append(f'{label}:rejected')
    try:
        CadGeometryReadout(384, 11, readout='bad')
        reject_ok = False
        reject_detail.append('ctor bad readout:accepted')
    except ValueError:
        reject_detail.append('ctor bad readout:rejected')
    checker.check(
        '1 invalid readout and CADDecoupled stacking rejected',
        reject_ok, '; '.join(reject_detail))

    # 2. Parent feedback geometry matrices unchanged.
    keypoints_np = load_tango_3d_keypoints(_abs(cfg_new.DATASET.KEYPOINTS))
    W, Xn, mu, rho = build_cad_geometry_matrices(keypoints_np)
    X = np.asarray(keypoints_np, dtype=np.float64)
    if X.shape == (3, 11):
        X = X.T
    mu_np = X.mean(axis=0)
    C = np.concatenate(((X - mu_np) / rho.numpy(),
                        np.ones((11, 1))), axis=1)
    checker.check(
        '2 fixed CAD leave-one-out matrices unchanged',
        np.max(np.abs(W.numpy() @ C - C)) < 1e-10
        and np.max(np.abs(np.diag(W.numpy()))) == 0.0
        and np.max(np.abs(W.numpy().sum(axis=1) - 1.0)) < 1e-10
        and W.dtype == torch.float64 and Xn.dtype == torch.float64
        and mu.dtype == torch.float64 and rho.dtype == torch.float64,
        f'max|W@C-C|={np.max(np.abs(W.numpy() @ C - C)):.3e}')

    # 3. Same-seed init: shared backbone/H/readout conv, exact parent depth
    # init, isolated construction RNG, new vote conv only for q.
    torch.manual_seed(2025)
    np.random.seed(2025)
    model_h, cfg_h_built = build_model(H_CFG, seed=2025)
    rng_h = torch.random.get_rng_state()
    torch.manual_seed(2025)
    np.random.seed(2025)
    model_parent, cfg_parent_built = build_model(PARENT_CFG, seed=2025)
    rng_parent = torch.random.get_rng_state()
    torch.manual_seed(2025)
    np.random.seed(2025)
    model_new, cfg_new_built = build_model(EXP_CFG, seed=2025)
    rng_new = torch.random.get_rng_state()

    parent_cf = model_parent.backbone.cad_feedback
    new_cf = model_new.backbone.cad_feedback
    shared_equal = True
    sdh, sdn = model_h.state_dict(), model_new.state_dict()
    for key in sdh:
        if key in sdn and sdh[key].shape == sdn[key].shape:
            shared_equal = shared_equal and torch.equal(sdh[key], sdn[key])
    parent_shared_equal = True
    sdp = model_parent.state_dict()
    for key in sdh:
        if key in sdp and sdh[key].shape == sdp[key].shape:
            parent_shared_equal = parent_shared_equal and torch.equal(
                sdh[key], sdp[key])
    conv_equal = torch.equal(parent_cf.conv.weight, new_cf.conv.weight)
    depth_weight_ok = torch.equal(
        new_cf.depth_fc.weight, parent_cf.fc.weight[2 * 11:2 * 11 + 3])
    depth_bias_ok = float(new_cf.depth_fc.bias.detach().abs().max()) == 0.0
    vote_bound = math.sqrt(6.0 / float(32 + 33))
    vote_ok = (
        tuple(new_cf.vote.weight.shape) == (33, 32, 1, 1)
        and new_cf.vote.bias is None
        and float(new_cf.vote.weight.abs().max()) <= vote_bound + 1e-7
        and float(new_cf.vote.weight.abs().min()) > 0.0)
    no_fc = not hasattr(new_cf, 'fc') and hasattr(parent_cf, 'fc')
    buffers_equal = all(
        torch.equal(getattr(parent_cf, name), getattr(new_cf, name))
        for name in ('W', 'Xn', 'mu', 'rho'))
    inject_zero = float(new_cf.inject.weight.abs().max()) == 0.0
    checker.check(
        '3 same-seed init: shared weights, parent depth slice, isolated RNG',
        shared_equal and parent_shared_equal and conv_equal
        and depth_weight_ok and depth_bias_ok and vote_ok and no_fc
        and buffers_equal and inject_zero
        and parent_cf.readout == 'fc' and new_cf.readout == 'voting'
        and torch.equal(rng_h, rng_parent) and torch.equal(rng_h, rng_new)
        and str(cfg_parent_built.CAD_FEEDBACK.READOUT) == 'fc',
        f'shared_equal={shared_equal} conv_equal={conv_equal} '
        f'depth_slice_equal={depth_weight_ok} vote_bound={vote_bound:.5f} '
        f'rng_equal={torch.equal(rng_h, rng_new)}/{torch.equal(rng_h, rng_parent)}')

    # 4/5. Independent spatial voting reference and semantics.
    torch.manual_seed(401)
    raw = torch.randn(2, CAD_VOTING_CHANNELS, CAD_GRID_SIZE, CAD_GRID_SIZE)
    q_vote = spatial_voting_coordinates(raw)
    q_ref = reference_spatial_voting(raw)
    ref_err = float((q_vote - q_ref).abs().max())
    checker.check(
        '4 spatial voting matches independent FP64 reference over 784 positions',
        tuple(q_vote.shape) == (2, 11, 2)
        and q_vote.dtype == torch.float32 and ref_err < 1e-5,
        f'max_q_err={ref_err:.3e}')

    raw_u = torch.zeros(1, 33, 28, 28)
    raw_u[:, 1::3] = 1.25
    raw_u[:, 2::3] = -2.5
    q_u = spatial_voting_coordinates(raw_u)
    raw_peak = torch.zeros(1, 33, 28, 28)
    raw_peak[0, 0, 3, 5] = 50.0
    q_peak = spatial_voting_coordinates(raw_peak)
    dx = torch.zeros(1, 33, 28, 28)
    dx[0, 1] = 1.0
    dy = torch.zeros(1, 33, 28, 28)
    dy[0, 2] = 1.0
    q_dx = spatial_voting_coordinates(dx)
    q_dy = spatial_voting_coordinates(dy)
    raw_out = torch.zeros(1, 33, 28, 28)
    raw_out[:, 1::3] = 100.0
    raw_out[:, 2::3] = -100.0
    q_out = spatial_voting_coordinates(raw_out)
    raw_grad = raw.clone().requires_grad_(True)
    q_grad = spatial_voting_coordinates(raw_grad)
    q_grad.square().sum().backward()
    score_grad = raw_grad.grad[:, 0::3].reshape(1, 11, -1)
    score_sum_grad = float(score_grad.sum(dim=-1).abs().max())
    offset_grad_ok = (
        raw_grad.grad[:, 1::3].abs().min() > 0.0
        and raw_grad.grad[:, 2::3].abs().min() > 0.0)
    semantics_ok = (
        torch.allclose(q_u, torch.tensor([1.25, -2.5]).expand(1, 11, 2),
                       atol=1e-5)
        and torch.allclose(q_peak[0, 0],
                           torch.tensor([5.0 - CAD_TOKEN_CENTER,
                                         3.0 - CAD_TOKEN_CENTER]), atol=1e-4)
        and abs(float(q_dx[0, 0, 0]) - 1.0) < 1e-5
        and abs(float(q_dx[0, 0, 1])) < 1e-6
        and abs(float(q_dy[0, 0, 1]) - 1.0) < 1e-5
        and abs(float(q_dy[0, 0, 0])) < 1e-6
        and float(q_out[0, 0, 0]) > 50.0 and float(q_out[0, 0, 1]) < -50.0
        and score_sum_grad < 1e-5 and offset_grad_ok)
    checker.check(
        '5 voting coordinate/offset semantics, x/y grouping, unbounded offsets, gradients',
        semantics_ok,
        f'uniform_q={q_u[0,0].tolist()} peak_q={q_peak[0,0].tolist()} '
        f'out_q={q_out[0,0].tolist()} max|sum_p dscore|='
        f'{score_sum_grad:.2e} offset_grad_ok={offset_grad_ok}')

    # 6. Block 8 extraction matches parent; readout depth identical to parent.
    F8 = torch.randn(2, 384, 28, 28)
    q_new, g_new = CadGeometryReadout.forward(new_cf, F8)
    q_par, g_par = CadGeometryReadout.forward(parent_cf, F8)
    with torch.no_grad():
        z_new = new_cf.act(new_cf.conv(new_cf.norm(F8.float())))
        z_parent = parent_cf.act(parent_cf.conv(parent_cf.norm(F8.float())))
    z_err = float((z_new - z_parent).abs().max())
    checker.check(
        '6 Block 8 Z [B,32,28,28] unchanged; depth path matches parent',
        tuple(z_new.shape) == (2, 32, 28, 28) and z_err < 1e-6
        and tuple(q_new.shape) == (2, 11, 2)
        and tuple(g_new.shape) == (2, 3)
        and q_new.dtype == torch.float32 and g_new.dtype == torch.float32
        and torch.allclose(g_new, g_par, atol=1e-6, rtol=1e-5)
        and float((q_new - q_par).abs().max()) > 0.0
        and float(g_new.norm(dim=-1).max()) < CAD_DEPTH_BOUND,
        f'z_err={z_err:.3e} max_q_diff_parent={float((q_new - q_par).abs().max()):.3f} '
        f'max_g_diff_parent={float((g_new - g_par).abs().max()):.3e}')

    # Full model setup for integration checks.
    copy_shared_weights(model_h, model_new)
    copy_shared_weights(model_h, model_parent)
    model_h.to(device)
    model_new.to(device)
    model_parent.to(device)
    new_cf = model_new.backbone.cad_feedback

    # 7. Zero injection: same shared weights -> identical final heatmap to H.
    torch.manual_seed(101)
    x_eval = torch.randn(2, 3, 448, 448, device=device)
    model_h.eval()
    model_new.eval()
    model_parent.eval()
    with torch.no_grad():
        out_h = model_h(x_eval, is_train=False, gpu=device)[0]
        out_new = model_new(x_eval, is_train=False, gpu=device)[0]
        out_par = model_parent(x_eval, is_train=False, gpu=device)[0]
    zero_diff_h = float((out_h - out_new).abs().max())
    zero_diff_par = float((out_h - out_par).abs().max())
    checker.check(
        '7 zero injection: voting final heatmap equals H and CADFeedback',
        zero_diff_h < 1e-5 and zero_diff_par < 1e-5,
        f'max_abs_vs_H={zero_diff_h:.3e} max_abs_parent_vs_H={zero_diff_par:.3e}')

    # 8. H 12-layer auxiliary capture, injection boundary and geometry aux.
    torch.manual_seed(102)
    x_tr = torch.randn(1, 3, 448, 448, device=device)
    model_h.train()
    model_new.train()
    with torch.no_grad():
        feats_h = model_h.backbone(x_tr)
        feats_new, aux_zero = model_new.backbone(x_tr, return_cad_aux=True)
    zero_layer_diffs = [
        float((feats_h[i] - feats_new[i]).abs().max())
        for i in range(min(len(feats_h), len(feats_new)))
    ]
    aux_shape_ok = (
        tuple(aux_zero['q'].shape) == (1, 11, 2)
        and tuple(aux_zero['g'].shape) == (1, 3)
        and tuple(aux_zero['q_geo'].shape) == (1, 11, 2)
        and tuple(aux_zero['discrepancy'].shape) == (1, 11, 28, 28)
        and tuple(aux_zero['injection'].shape) == (1, 384, 28, 28)
        and tuple(aux_zero['relative_depth'].shape) == (1, 11)
        and bool(torch.isfinite(aux_zero['discrepancy']).all())
        and float(aux_zero['relative_depth'].min()) > 0.2
        and 'q_loss' not in aux_zero and 'g_loss' not in aux_zero)
    saved_inject = new_cf.inject.weight.detach().clone()
    with torch.no_grad():
        fill_normal(new_cf.inject.weight, 0.0, 0.02, 9)
    hook_calls = {'feedback': 0, 'block8_pre': 0, 'vote': 0}
    block8_input = {}
    handles = []
    handles.append(new_cf.register_forward_hook(
        lambda m, inp, out: hook_calls.__setitem__(
            'feedback', hook_calls['feedback'] + 1)))
    handles.append(new_cf.vote.register_forward_hook(
        lambda m, inp, out: hook_calls.__setitem__(
            'vote', hook_calls['vote'] + 1)))

    def _block8_pre_hook(module, inputs):
        hook_calls['block8_pre'] += 1
        block8_input['tokens'] = inputs[0].detach().clone()

    handles.append(model_new.backbone.model.blocks[8].register_forward_pre_hook(
        _block8_pre_hook))
    with torch.no_grad():
        feats_nz, aux_nz = model_new.backbone(x_tr, return_cad_aux=True)
        feats_h_nz = model_h.backbone(x_tr)
    for h in handles:
        h.remove()
    pre_ok = all(
        float((feats_h_nz[i] - feats_nz[i]).abs().max()) < 1e-5
        for i in range(1, 9))
    post_diffs = [
        float((feats_h_nz[i] - feats_nz[i]).abs().max())
        for i in range(9, 13)
    ]
    cap_tokens = block8_input.get('tokens')
    if cap_tokens is not None:
        cap_map = cap_tokens[:, model_new.backbone.model.num_prefix_tokens:
                             ].transpose(1, 2).reshape(1, 384, 28, 28)
        boundary_err = float(
            (cap_map - (feats_nz[8] + aux_nz['injection'])).abs().max())
    else:
        boundary_err = float('inf')
    with torch.no_grad():
        new_cf.inject.weight.copy_(saved_inject)
    checker.check(
        '8 H 12-layer capture, injection boundary, full CAD aux shapes, single readout',
        all(v < 1e-5 for v in zero_layer_diffs)
        and len(feats_new) == len(feats_h)
        and pre_ok and all(v > 0.0 for v in post_diffs)
        and hook_calls == {'feedback': 1, 'block8_pre': 1, 'vote': 1}
        and boundary_err < 1e-4 and aux_shape_ok,
        f'zero_layers_max={max(zero_layer_diffs):.3e} pre_ok={pre_ok} '
        f'post_diffs={[round(v, 5) for v in post_diffs]} '
        f'boundary_err={boundary_err:.3e} hooks={hook_calls} '
        f'aux_ok={aux_shape_ok}')

    # 9. Isolated gradient paths: vote only affects q, depth_fc only affects g.
    F8_d = F8.to(device)
    new_cf.zero_grad(set_to_none=True)
    q_only, g_only = CadGeometryReadout.forward(new_cf, F8_d)
    q_only.sum().backward(retain_graph=True)
    vote_q_grad = float(new_cf.vote.weight.grad.abs().sum())
    depth_q_grad = None if new_cf.depth_fc.weight.grad is None \
        else float(new_cf.depth_fc.weight.grad.abs().sum())
    new_cf.zero_grad(set_to_none=True)
    q_only, g_only = CadGeometryReadout.forward(new_cf, F8_d)
    g_only.sum().backward()
    vote_g_grad = None if new_cf.vote.weight.grad is None \
        else float(new_cf.vote.weight.grad.abs().sum())
    depth_g_grad = float(new_cf.depth_fc.weight.grad.abs().sum())
    checker.check(
        '9 isolated gradient paths: vote -> q only, depth_fc -> g only',
        vote_q_grad > 0.0 and (depth_q_grad is None or depth_q_grad == 0.0)
        and (vote_g_grad is None or vote_g_grad == 0.0)
        and depth_g_grad > 0.0,
        f'vote_q_grad={vote_q_grad:.4e} depth_q_grad={depth_q_grad} '
        f'vote_g_grad={vote_g_grad} depth_g_grad={depth_g_grad:.4e}')

    # 10. Training loss composition L_main + 0.1*L_geo + 0.1*L_read, no extras.
    kp_t, hm_t, dir_t, rot_t, tr_t = make_training_targets(2, device, seed=301)
    model_new.train()
    model_new.zero_grad(set_to_none=True)
    loss_total, items = model_new(
        x_eval, is_train=True, gpu=device, heatmap=hm_t, direction=dir_t,
        keypoints=kp_t, rotationmatrix=rot_t, translation=tr_t)
    expected = (items['hmap'] + 0.1 * items['geom_dir']
                + items['cad_read_weighted'])
    cad_keys = {k for k in items if str(k).startswith('cad_')}
    weighted_ok = torch.allclose(
        items['cad_read_weighted'],
        0.1 * (items['cad_coord_loss'] + items['cad_depth_loss']),
        atol=1e-6)
    checker.check(
        '10 loss composition and no added voting/offset/confidence/segmentation terms',
        cad_keys == KNOWN_CAD_KEYS and weighted_ok
        and torch.allclose(loss_total, expected, atol=1e-5, rtol=1e-5),
        f'total={float(loss_total.detach()):.6f} '
        f'expected={float(expected.detach()):.6f} cad_keys={sorted(cad_keys)}')

    # 11. Full training backward reaches vote, depth, conv, injection and backbone.
    loss_total.backward()
    readout_grads_ok = all(
        p.grad is not None and torch.isfinite(p.grad).all()
        and p.grad.abs().sum().item() > 0
        for p in (new_cf.vote.weight, new_cf.depth_fc.weight,
                  new_cf.depth_fc.bias, new_cf.conv.weight))
    inject_grad_ok = (
        new_cf.inject.weight.grad is not None
        and torch.isfinite(new_cf.inject.weight.grad).all()
        and new_cf.inject.weight.grad.abs().sum().item() > 0)
    blocks = model_new.backbone.model.blocks
    block_grads_ok = all(
        blocks[i].mlp.fc1.weight.grad is not None
        and torch.isfinite(blocks[i].mlp.fc1.weight.grad).all()
        and blocks[i].mlp.fc1.weight.grad.abs().sum().item() > 0
        for i in (0, 7))
    finite_all = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in model_new.parameters())
    checker.check(
        '11 L_total backpropagates through vote/depth/conv/inject and backbone',
        readout_grads_ok and inject_grad_ok and block_grads_ok and finite_all
        and bool(torch.isfinite(loss_total.detach()).item()),
        f'readout_grads={readout_grads_ok} inject_grad={inject_grad_ok} '
        f'block_grads={block_grads_ok} finite_all={finite_all}')

    # 12. BF16 autocast B=1/B=2 forward/backward finite; readout stays FP32.
    amp_type = 'cuda' if device.type == 'cuda' else 'cpu'
    bf_ok = True
    bf_detail = []
    for bsz in (1, 2):
        kp_b, hm_b, dir_b, rot_b, tr_b = make_training_targets(
            bsz, device, seed=400 + bsz)
        images_b = torch.randn(bsz, 3, 448, 448, device=device)
        model_new.train()
        model_new.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=amp_type, dtype=torch.bfloat16):
            loss_b, items_b = model_new(
                images_b, is_train=True, gpu=device, heatmap=hm_b,
                direction=dir_b, keypoints=kp_b, rotationmatrix=rot_b,
                translation=tr_b)
        loss_b.backward()
        f8_b = torch.randn(bsz, 384, 28, 28, device=device)
        with torch.amp.autocast(device_type=amp_type, dtype=torch.bfloat16):
            q_b, g_b = CadGeometryReadout.forward(new_cf, f8_b)
        read_grads = all(
            p.grad is not None and torch.isfinite(p.grad).all()
            and p.grad.abs().sum().item() > 0
            for p in (new_cf.vote.weight, new_cf.depth_fc.weight,
                      new_cf.depth_fc.bias))
        row_ok = (
            bool(torch.isfinite(loss_b).item())
            and all(torch.isfinite(torch.as_tensor(v)).item()
                    for v in items_b.values())
            and all(p.grad is None or torch.isfinite(p.grad).all()
                    for p in model_new.parameters())
            and read_grads
            and q_b.dtype == torch.float32 and g_b.dtype == torch.float32)
        bf_ok = bf_ok and row_ok
        bf_detail.append(
            f'B={bsz}:loss={float(loss_b.detach().item()):.4f} finite={row_ok}')
    checker.check(
        '12 BF16 autocast B=1/B=2 finite, vote/depth gradients, readout FP32',
        bf_ok, '; '.join(bf_detail) + f' device={amp_type}')

    # 13. Eval without GT executes voting feedback and returns one heatmap.
    model_new.eval()
    eval_calls = {'cad': 0, 'vote': 0}
    h1 = new_cf.register_forward_hook(
        lambda m, inp, out: eval_calls.__setitem__(
            'cad', eval_calls['cad'] + 1))
    h2 = new_cf.vote.register_forward_hook(
        lambda m, inp, out: eval_calls.__setitem__(
            'vote', eval_calls['vote'] + 1))
    with torch.no_grad():
        eval_new = model_new(x_eval[:1], is_train=False, gpu=device)
        fill_normal(new_cf.inject.weight, 0.0, 0.05, 13)
        eval_new_nz = model_new(x_eval[:1], is_train=False, gpu=device)
    h1.remove()
    h2.remove()
    with torch.no_grad():
        new_cf.inject.weight.copy_(saved_inject)
    eval_diff = float((eval_new[0] - eval_new_nz[0]).abs().max())
    checker.check(
        '13 eval without GT runs voting feedback and returns single heatmap',
        len(eval_new) == 1
        and tuple(eval_new[0].shape) == (1, 11, 112, 112)
        and eval_calls == {'cad': 2, 'vote': 2} and eval_diff > 0.0,
        f'calls={eval_calls} output_change={eval_diff > 0.0} '
        f'shape={tuple(eval_new[0].shape)}')

    # 14. Strict checkpoint save/reload with FP64 buffers and vote/depth params.
    model_new.eval()
    test_x = torch.randn(1, 3, 448, 448, device=device)
    with torch.no_grad():
        before_save = model_new(
            test_x, is_train=False, gpu=device)[0].detach().clone()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'weights.pth')
        torch.save(model_new.state_dict(), path)
        reloaded, _ = build_model(EXP_CFG, seed=999)
        state = torch.load(path, map_location='cpu', weights_only=True)
        reloaded.load_state_dict(state, strict=True)
        reloaded.to(device).eval()
        with torch.no_grad():
            after_reload = reloaded(
                test_x, is_train=False, gpu=device)[0]
        buf_ok = all(
            k in state and state[k].dtype == torch.float64
            for k in ('backbone.cad_feedback.W', 'backbone.cad_feedback.Xn',
                      'backbone.cad_feedback.mu', 'backbone.cad_feedback.rho'))
        keys_ok = (
            'backbone.cad_feedback.vote.weight' in state
            and 'backbone.cad_feedback.depth_fc.weight' in state
            and 'backbone.cad_feedback.fc.weight' not in state)
        reload_err = float((before_save - after_reload).abs().max())
    checker.check(
        '14 strict checkpoint save/reload includes vote/depth and FP64 buffers',
        reload_err == 0.0 and buf_ok and keys_ok,
        f'max_abs={reload_err:.3e} buffers_fp64={buf_ok} keys_ok={keys_ok}')

    # 15. strip_training_only_heads keeps voting feedback, drops H aux head.
    before_strip = model_new(
        test_x, is_train=False, gpu=device)[0].detach().clone()
    stripped = reloaded.strip_training_only_heads()
    with torch.no_grad():
        after_strip = stripped(
            test_x, is_train=False, gpu=device)[0]
    strip_err = float((before_strip - after_strip).abs().max())
    stripped_counts = parameter_counts(stripped)
    stripped_keys = set(stripped.state_dict())
    strip_ok = (
        list(stripped.head_names) == ['heatmap']
        and getattr(stripped.backbone, 'cad_feedback', None) is not None
        and 'backbone.cad_feedback.vote.weight' in stripped_keys
        and 'backbone.cad_feedback.depth_fc.weight' in stripped_keys
        and 'backbone.cad_feedback.W' in stripped_keys
        and not any(k.startswith('heads.1.') for k in stripped_keys)
        and stripped_counts['params_inference_total'] == EXP_INFER
        and stripped_counts['params_training_only'] == 0)
    checker.check(
        '15 strip_training_only_heads keeps voting CAD feedback',
        strip_ok and strip_err == 0.0,
        f'strip_err={strip_err:.3e} heads={list(stripped.head_names)} '
        f'inference_params={stripped_counts["params_inference_total"]} '
        f'training_only={stripped_counts["params_training_only"]}')

    # 16. Params and FLOPs.
    counts_new = parameter_counts(model_new)
    counts_h = parameter_counts(model_h)
    cad_param_count = int(sum(
        p.numel() for p in new_cf.parameters()))
    flops_new = count_flops(model_new, cfg_new_built, device)
    flops_h = count_flops(model_h, cfg_h_built, device)
    checker.check(
        '16 training/inference params and FLOPs match measured values',
        counts_new['params_training_total'] == EXP_TRAIN
        and counts_new['params_inference_total'] == EXP_INFER
        and counts_new['params_training_only'] == H_TRAIN_ONLY
        and counts_new['params_inference_total']
        - counts_h['params_inference_total'] == CAD_PARAMS
        and cad_param_count == CAD_PARAMS
        and flops_new == EXP_FLOPS and flops_h == H_FLOPS,
        f'train={counts_new["params_training_total"]} '
        f'infer={counts_new["params_inference_total"]} '
        f'train_only={counts_new["params_training_only"]} '
        f'cad={cad_param_count} flops={flops_new} (H={flops_h})')

    # 17. Historical configs compatible; READOUT defaults to original 'fc'.
    hist_ok = True
    hist_detail = []
    for path, label in ((BASE_CFG, 'baseline'), (B_CFG, 'B'),
                        (H_CFG, 'H'), (PARENT_CFG, 'CADFeedback'),
                        (READOUT_CFG, 'CADReadout'), (PAIR_R_CFG, 'Pair-R')):
        try:
            c_old = load_cfg(path)
            ok = (str(c_old.CAD_FEEDBACK.READOUT) == 'fc'
                  and not bool(c_old.CAD_FEEDBACK.DECOUPLE_READOUT))
            hist_detail.append(f'{label}:readout={c_old.CAD_FEEDBACK.READOUT},ok={ok}')
            hist_ok = hist_ok and ok
        except Exception as exc:  # noqa: BLE001
            hist_ok = False
            hist_detail.append(f'{label}:err={exc}')
    checker.check(
        '17 historical configs keep default fc readout and no decoupling',
        hist_ok, '; '.join(hist_detail))

    passed = sum(1 for r in checker.results if r['pass'])
    total = len(checker.results)
    summary = {
        'passed': passed,
        'total': total,
        'device': str(device),
        'config_diff_vs_parent': diff,
        'params_training_total': counts_new['params_training_total'],
        'params_inference_total': counts_new['params_inference_total'],
        'params_training_only': counts_new['params_training_only'],
        'cad_params': cad_param_count,
        'flops': {
            'voting': flops_new,
            'h': flops_h,
            'delta': int(flops_new - flops_h),
            'theoretical_params': {
                'conv_384_to_32': 384 * 32,
                'vote_conv_32_to_33': 32 * 33,
                'depth_linear_1568_to_3': 1568 * 3 + 3,
                'inject_11_to_384': 11 * 384,
                'total': CAD_PARAMS,
            },
        },
        'results': checker.results,
    }
    print(f'{passed}/{total} passed')
    out = args.json or os.path.join(
        ROOT, 'results/diagnostics/midgeom_cad_voting_verify/summary.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(summary, handle, indent=2)
    if passed != total:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
