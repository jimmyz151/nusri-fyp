"""No-training verification for MiDGeom-CADDecoupled.

Uses only artificial tensors, random rigid poses and the repository Tango CAD
file.  Never reads SPEED+ images, masks, styles or labels and never starts
training, subset evaluation, real-data probes or tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
import tempfile
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

import _init_paths
from config import cfg, update_config
from nets import build_spnv2
from nets.layers.cad_feedback import (
    CAD_FEEDBACK_AFTER_BLOCK,
    CadGeometryFeedback,
    CadGeometryReadout,
)
from nets.loss.cad_feedback_loss import LossCadReadout
from utils.cost import count_flops, parameter_counts

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

PARENT_CFG = 'configs/active/zznet-S-midgeom-cad-feedback.yaml'
EXP_CFG = 'configs/active/zznet-S-midgeom-cad-decoupled.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
B_CFG = 'configs/active/zznet-S-midgeom-camera.yaml'
H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
CAD_READOUT_CFG = 'configs/active/zznet-S-midgeom-cad-readout.yaml'
EXP_NAME = 'zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025'

H_TRAIN = 23927991
H_INFER = 22725003
H_TRAIN_ONLY = 1202988
CAD_PARAMS = 55737
CAD_TRAIN = H_TRAIN + CAD_PARAMS
CAD_INFER = H_INFER + CAD_PARAMS
CAD_FLOPS = 48096119910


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
        trans.append(rng.uniform(-0.3, 0.3, size=3) + np.array([0.0, 0.0, 4.0]))
    rot_t = torch.from_numpy(np.stack(rot_mats)).float().to(device)
    trans = torch.from_numpy(np.stack(trans)).float().to(device)
    return kp, hm, direction, rot_t, trans


def _flatten_values(obj, prefix=''):
    out = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            out.update(_flatten_values(value, f'{prefix}.{key}' if prefix else key))
    elif torch.is_tensor(obj):
        out[prefix] = obj.detach().float().reshape(-1).cpu()
    return out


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

    # 0. Config isolation and validation.
    cfg_parent = load_cfg(PARENT_CFG)
    cfg_new = load_cfg(EXP_CFG)
    diff = cfg_diff(cfg_parent, cfg_new)
    allowed = {'EXP_NAME', 'CAD_FEEDBACK.DECOUPLE_READOUT'}
    invalid_rejected = False
    try:
        load_cfg(EXP_CFG, ['CAD_FEEDBACK.ENABLE', 'False'])
    except ValueError:
        invalid_rejected = True
    checker.check(
        '0 config differs from CADFeedback only in EXP_NAME and '
        'DECOUPLE_READOUT; orphan switch rejected',
        bool(cfg_parent.CAD_FEEDBACK.ENABLE)
        and not bool(cfg_parent.CAD_FEEDBACK.DECOUPLE_READOUT)
        and bool(cfg_new.CAD_FEEDBACK.ENABLE)
        and bool(cfg_new.CAD_FEEDBACK.DECOUPLE_READOUT)
        and str(cfg_new.EXP_NAME) == EXP_NAME
        and str(cfg_new.SEED) == '2025'
        and int(cfg_new.TRAIN.END_EPOCH) == 30
        and set(diff) == allowed
        and invalid_rejected,
        f'valid_diff={diff} invalid_orphan_rejected={invalid_rejected}')

    # Build parent and decoupled models.  They must have the same parameter
    # set/count: the shared readout is not duplicated and nothing is frozen.
    model_parent, cfg_parent_built = build_model(PARENT_CFG, seed=2025)
    model_new, cfg_new_built = build_model(EXP_CFG, seed=2025)
    cf_parent = model_parent.backbone.cad_feedback
    cf_new = model_new.backbone.cad_feedback
    parent_keys = set(model_parent.state_dict())
    new_keys = set(model_new.state_dict())
    shared_readout_params = int(sum(
        p.numel() for p in cf_new.parameters()))
    checker.check(
        '1 single shared readout: identical state_dict keys and parameter counts',
        isinstance(cf_new, CadGeometryFeedback)
        and bool(cf_new.decouple_readout)
        and not bool(cf_parent.decouple_readout)
        and parent_keys == new_keys
        and shared_readout_params == CAD_PARAMS
        and parameter_counts(model_new) == parameter_counts(model_parent),
        f'state_keys_equal={parent_keys == new_keys} '
        f'cad_params={shared_readout_params} '
        f'train={parameter_counts(model_new)["params_training_total"]} '
        f'infer={parameter_counts(model_new)["params_inference_total"]} '
        f'training_only={parameter_counts(model_new)["params_training_only"]}')

    # Copy all shared weights bit-for-bit and use the same nonzero injection
    # so the forward path is exercised, not just the zero-initialized one.
    copied = copy_shared_weights(model_parent, model_new)
    with torch.no_grad():
        fill_normal(cf_parent.inject.weight, 0.0, 0.05, 31)
        fill_normal(cf_new.inject.weight, 0.0, 0.05, 31)
    model_parent.to(device)
    model_new.to(device)
    cf_parent = model_parent.backbone.cad_feedback
    cf_new = model_new.backbone.cad_feedback
    same_shared = all(
        torch.equal(model_parent.state_dict()[k], model_new.state_dict()[k])
        for k in parent_keys
    )
    checker.check(
        '2 same-weight copy includes every key (including shared readout)',
        same_shared and copied == len(parent_keys),
        f'copied={copied}/{len(parent_keys)} same={same_shared}')

    # 3. New/old forward outputs identical (eval and train loss values).
    torch.manual_seed(101)
    x_eval = torch.randn(2, 3, 448, 448, device=device)
    model_parent.eval()
    model_new.eval()
    with torch.no_grad():
        out_parent = model_parent(x_eval, is_train=False, gpu=device)[0]
        out_new = model_new(x_eval, is_train=False, gpu=device)[0]
    eval_diff = (out_parent - out_new).abs().max().item()

    kp_t, hm_t, dir_t, rot_t, tr_t = make_training_targets(1, device, seed=77)
    x_tr = torch.randn(1, 3, 448, 448, device=device)
    model_parent.train()
    model_new.train()
    torch.manual_seed(123)
    loss_parent, items_parent = model_parent(
        x_tr, is_train=True, gpu=device,
        heatmap=hm_t, direction=dir_t, keypoints=kp_t,
        rotationmatrix=rot_t, translation=tr_t)
    torch.manual_seed(123)
    loss_new, items_new = model_new(
        x_tr, is_train=True, gpu=device,
        heatmap=hm_t, direction=dir_t, keypoints=kp_t,
        rotationmatrix=rot_t, translation=tr_t)
    train_loss_diff = abs(float(loss_parent.detach()) - float(loss_new.detach()))
    vals_parent = _flatten_values(items_parent)
    vals_new = _flatten_values(items_new)
    keys_equal = set(vals_parent) == set(vals_new)
    item_diff = max(
        (vals_parent[k] - vals_new[k]).abs().max().item()
        for k in vals_parent if k in vals_new) if keys_equal else float('inf')
    checker.check(
        '3 same-weight eval heatmap and training loss/log values identical',
        eval_diff == 0.0 and keys_equal and train_loss_diff == 0.0
        and item_diff == 0.0,
        f'eval_max_abs_diff={eval_diff:.3e} '
        f'train_loss_diff={train_loss_diff:.3e} '
        f'item_max_abs_diff={item_diff:.3e} '
        f'item_keys_equal={keys_equal}')

    # 4. Training calls the same R twice: R(F8) with grad, then
    #    R(F8.detach()); inference calls it once and returns no loss outputs.
    origin_forward = CadGeometryReadout.forward
    calls = []

    def counting_forward(module, feature, *args, **kwargs):
        calls.append({
            'module': id(module),
            'shape': tuple(feature.shape),
            'requires_grad': bool(feature.requires_grad),
        })
        return origin_forward(module, feature, *args, **kwargs)

    with mock.patch.object(CadGeometryReadout, 'forward', counting_forward):
        model_new.train()
        _, aux_train = model_new.backbone(x_tr, return_cad_aux=True)
        train_calls = list(calls)
        calls.clear()
        model_new.eval()
        with torch.no_grad():
            _, aux_eval = model_new.backbone(x_tr, return_cad_aux=True)
        eval_calls = list(calls)
    q_loss_diff = (aux_train['q_loss'] - aux_train['q']).abs().max().item()
    g_loss_diff = (aux_train['g_loss'] - aux_train['g']).abs().max().item()
    same_r = (len(train_calls) == 2
              and train_calls[0]['module'] == id(cf_new)
              and train_calls[1]['module'] == id(cf_new))
    checker.check(
        '4 training runs R(F8) then R(F8.detach()) on the same R; eval runs '
        'only the feedback path',
        same_r
        and train_calls[0]['requires_grad'] is True
        and train_calls[1]['requires_grad'] is False
        and 'q_loss' in aux_train and 'g_loss' in aux_train
        and q_loss_diff == 0.0 and g_loss_diff == 0.0
        and len(eval_calls) == 1
        and 'q_loss' not in aux_eval and 'g_loss' not in aux_eval,
        f'train_calls={train_calls} eval_calls={eval_calls} '
        f'q_loss_diff={q_loss_diff:.3e} g_loss_diff={g_loss_diff:.3e}')

    # 5. L_read on R(F8.detach()) has zero direct gradient to the backbone.
    model_new.train()
    model_new.zero_grad(set_to_none=True)
    _, aux = model_new.backbone(x_tr[:1], return_cad_aux=True)
    read_loss_fn = LossCadReadout()
    l_read_new = read_loss_fn(
        aux['q_loss'], aux['g_loss'], kp_t, rot_t, tr_t, cf_new.mu, cf_new.rho)
    l_read_new.backward()
    encoder_grads = [
        p.grad for name, p in model_new.backbone.named_parameters()
        if not name.startswith('cad_feedback.')
    ]
    encoder_zero = all(
        g is None or g.abs().max().item() < 1e-12 for g in encoder_grads)
    inject_zero = (cf_new.inject.weight.grad is None
                   or cf_new.inject.weight.grad.abs().max().item() < 1e-12)
    readout_grads = [
        None if p.grad is None else p.grad.abs().max().item()
        for p in (cf_new.conv.weight, cf_new.fc.weight, cf_new.fc.bias)]
    readout_grad_ok = all(
        g is not None and g > 0.0 for g in readout_grads)
    checker.check(
        '5 L_read on R(F8.detach()) gives no direct gradient to backbone; '
        'readout receives gradients',
        bool(torch.isfinite(l_read_new).item())
        and encoder_zero and inject_zero and readout_grad_ok,
        f'L_read={l_read_new.item():.6f} encoder_grads_zero={encoder_zero} '
        f'inject_grad_zero={inject_zero} readout_grad_max={readout_grads}')

    # 6. L_read gradient to readout equals original CADFeedback L_read.
    def readout_l_read_grads(model, mode):
        cf = model.backbone.cad_feedback
        model.train()
        model.zero_grad(set_to_none=True)
        _, aux_m = model.backbone(x_tr[:1], return_cad_aux=True)
        q_key, g_key = ('q_loss', 'g_loss') if mode == 'decoupled' else ('q', 'g')
        loss_fn = LossCadReadout()
        l_read = loss_fn(
            aux_m[q_key], aux_m[g_key], kp_t, rot_t, tr_t, cf.mu, cf.rho)
        l_read.backward()
        grads = [
            None if p.grad is None else p.grad.detach().clone()
            for p in (cf.conv.weight, cf.fc.weight, cf.fc.bias)]
        return float(l_read.detach()), grads

    model_parent.train()
    model_new.train()
    l_read_parent, grads_parent = readout_l_read_grads(model_parent, 'parent')
    l_read_new2, grads_new2 = readout_l_read_grads(model_new, 'decoupled')
    if all(g is not None for g in grads_parent + grads_new2):
        grad_diff = max(
            (a - b).abs().max().item()
            for a, b in zip(grads_parent, grads_new2))
    else:
        grad_diff = float('inf')
    checker.check(
        '6 under same weights, L_read value and readout gradients match '
        'original CADFeedback',
        abs(l_read_parent - l_read_new2) == 0.0 and grad_diff == 0.0
        and all(g is not None and torch.isfinite(g).all().item()
                and g.abs().sum().item() > 0
                for g in grads_parent + grads_new2),
        f'L_read_parent={l_read_parent:.6f} L_read_new={l_read_new2:.6f} '
        f'readout_grad_max_abs_diff={grad_diff:.3e}')

    # 7. Geometric feedback still propagates gradients to the backbone.
    model_new.train()
    saved_inject = cf_new.inject.weight.detach().clone()
    with torch.no_grad():
        fill_normal(cf_new.inject.weight, 0.0, 0.05, 11)
    model_new.zero_grad(set_to_none=True)
    feats, aux_g = model_new.backbone(x_tr[:1], return_cad_aux=True)
    for key in ('q', 'g', 'discrepancy'):
        aux_g[key].retain_grad()
    head_hm = model_new.heads[0]
    hmap_pred = head_hm.decode(model_new.neck(feats))
    l_main = head_hm.loss(hmap_pred, hm_t)
    l_main.backward()
    blocks = model_new.backbone.model.blocks
    block_grads = [
        None if blocks[i].mlp.fc1.weight.grad is None
        else blocks[i].mlp.fc1.weight.grad.abs().sum().item()
        for i in range(len(blocks))]
    inject_grad = (None if cf_new.inject.weight.grad is None
                   else cf_new.inject.weight.grad.abs().max().item())
    aux_grads = [
        None if aux_g[key].grad is None
        else aux_g[key].grad.abs().sum().item()
        for key in ('q', 'g', 'discrepancy')]
    feedback_readout_grads = [
        None if p.grad is None else p.grad.abs().max().item()
        for p in (cf_new.conv.weight, cf_new.fc.weight, cf_new.fc.bias)]
    lmain_chain_ok = (
        bool(torch.isfinite(l_main).item())
        and inject_grad is not None and inject_grad > 0
        and all(g is not None and g > 0 for g in aux_grads)
        and all(g is not None and g > 0 for g in feedback_readout_grads)
        and all(g is not None and g > 0 for g in block_grads))
    checker.check(
        '7 original geometry feedback still backpropagates L_main to backbone',
        lmain_chain_ok,
        f'L_main={l_main.item():.4f} inject_grad={inject_grad} '
        f'aux_grad_sums={aux_grads} '
        f'readout_grad_max={feedback_readout_grads} '
        f'block_grad_sums={[None if g is None else round(g, 4) for g in block_grads]}')
    with torch.no_grad():
        cf_new.inject.weight.copy_(saved_inject)

    # 8. BF16 autocast B=1/B=2 training forward/backward finite with all
    #    existing CADTensorBoard log fields.
    amp_device_type = 'cuda' if device.type == 'cuda' else 'cpu'
    bf_ok = True
    bf_detail = []
    expected_keys = (
        'cad_coord_loss', 'cad_depth_loss', 'cad_read_weighted',
        'cad_discrepancy_rms', 'cad_injection_rms', 'cad_feature_rms',
        'cad_min_relative_depth')
    for bsz in (1, 2):
        kp_b, hm_b, dir_b, rot_b, tr_b = make_training_targets(
            bsz, device, seed=300 + bsz)
        images_b = torch.randn(bsz, 3, 448, 448, device=device)
        model_new.train()
        model_new.zero_grad(set_to_none=True)
        with torch.amp.autocast(
                device_type=amp_device_type, dtype=torch.bfloat16):
            loss_b, items_b = model_new(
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
            for p in model_new.parameters())
        cad_grads = all(
            p.grad is not None and torch.isfinite(p.grad).all()
            and p.grad.abs().sum().item() > 0
            for p in (cf_new.conv.weight, cf_new.fc.weight, cf_new.fc.bias))
        keys_ok = all(k in items_b for k in expected_keys)
        row_ok = (finite_loss and finite_items and finite_grads
                  and cad_grads and keys_ok)
        bf_ok = bf_ok and row_ok
        bf_detail.append(
            f'B={bsz}:loss={float(loss_b.detach().item()):.4f} '
            f'finite={row_ok}')
    checker.check(
        '8 BF16 autocast B=1/B=2 forward/backward finite with same log fields',
        bf_ok, '; '.join(bf_detail) + f' device={amp_device_type}')

    # 9. Strict checkpoint save/reload and same state_dict schema as parent.
    model_new.eval()
    test_x = torch.randn(1, 3, 448, 448, device=device)
    with torch.no_grad():
        before_save = model_new(
            test_x, is_train=False, gpu=device)[0].detach().clone()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'weights.pth')
        torch.save(model_new.state_dict(), path)
        model_reload, _ = build_model(EXP_CFG, seed=999)
        state = torch.load(path, map_location='cpu', weights_only=True)
        schema_equal = set(state) == parent_keys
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
        '9 strict checkpoint save/reload with same schema and FP64 buffers',
        reload_err == 0.0 and buf_ok and schema_equal,
        f'max_abs={reload_err:.3e} buffers_fp64={buf_ok} '
        f'schema_equal={schema_equal}')

    # 10. Inference and strip_training_only_heads keep CADFeedback untouched.
    model_reload.eval()
    calls.clear()
    with mock.patch.object(CadGeometryReadout, 'forward', counting_forward):
        with torch.no_grad():
            stripped_before = model_reload(
                test_x, is_train=False, gpu=device)[0]
            stripped_calls = len(calls)
    stripped = model_reload.strip_training_only_heads()
    with torch.no_grad():
        stripped_after = stripped(test_x, is_train=False, gpu=device)[0]
    strip_err = (stripped_before - stripped_after).abs().max().item()
    stripped_counts = parameter_counts(stripped)
    stripped_keys = set(stripped.state_dict())
    strip_ok = (
        list(stripped.head_names) == ['heatmap']
        and getattr(stripped.backbone, 'cad_feedback', None) is not None
        and 'backbone.cad_feedback.W' in stripped_keys
        and not any(k.startswith('heads.1.') for k in stripped_keys)
        and stripped_counts['params_inference_total'] == CAD_INFER
        and stripped_counts['params_training_only'] == 0
        and stripped_calls == 1)
    checker.check(
        '10 inference runs only feedback path; strip keeps CAD module',
        strip_ok and strip_err == 0.0,
        f'readout_calls_in_eval={stripped_calls} strip_err={strip_err:.3e} '
        f'heads={list(stripped.head_names)} '
        f'inference_params={stripped_counts["params_inference_total"]} '
        f'training_only={stripped_counts["params_training_only"]}')

    # 11. Params / FLOPs identical to parent CADFeedback.
    counts_new = parameter_counts(model_new)
    counts_parent = parameter_counts(model_parent)
    flops_new = count_flops(model_new, cfg_new_built, device)
    flops_parent = count_flops(model_parent, cfg_parent_built, device)
    checker.check(
        '11 training/inference params and FLOPs equal parent CADFeedback',
        counts_new['params_training_total'] == CAD_TRAIN
        and counts_new['params_inference_total'] == CAD_INFER
        and counts_new['params_training_only'] == H_TRAIN_ONLY
        and counts_new == counts_parent
        and flops_new is not None and flops_new == flops_parent
        and flops_new == CAD_FLOPS,
        f'train={counts_new["params_training_total"]} '
        f'infer={counts_new["params_inference_total"]} '
        f'train_only={counts_new["params_training_only"]} '
        f'flops={flops_new} parent_flops={flops_parent}')

    # 12. Historical configs and parent behavior remain compatible.
    hist_ok = True
    hist_detail = []
    for path, label in ((BASE_CFG, 'baseline'), (B_CFG, 'B'),
                        (H_CFG, 'H'), (CAD_READOUT_CFG, 'CADReadout'),
                        (PARENT_CFG, 'CADFeedback')):
        try:
            c_old = load_cfg(path)
            flag = bool(c_old.CAD_FEEDBACK.DECOUPLE_READOUT)
            old_model, _ = build_model(path, seed=2025)
            has_cad = getattr(old_model.backbone, 'cad_feedback', None) is not None
            if label == 'CADFeedback':
                flag_ok = (not flag
                           and has_cad
                           and not old_model.backbone.cad_feedback.decouple_readout)
            elif label == 'CADReadout':
                flag_ok = (not flag and not has_cad)
            else:
                flag_ok = (not flag and not has_cad)
            hist_ok = hist_ok and flag_ok
            hist_detail.append(
                f'{label}:decouple={flag},cad={has_cad}')
            del old_model
        except Exception as exc:  # noqa: BLE001
            hist_ok = False
            hist_detail.append(f'{label}:err={exc}')
    checker.check(
        '12 historical baseline/B/H/CADReadout/CADFeedback configs compatible',
        hist_ok, '; '.join(hist_detail))

    passed = sum(1 for r in checker.results if r['pass'])
    total = len(checker.results)
    summary = {
        'passed': passed,
        'total': total,
        'device': str(device),
        'config_diff_vs_CADFeedback': diff,
        'params_training_total': counts_new['params_training_total'],
        'params_inference_total': counts_new['params_inference_total'],
        'params_training_only': counts_new['params_training_only'],
        'cad_params': shared_readout_params,
        'flops': flops_new,
        'results': checker.results,
    }
    print(f'{passed}/{total} passed')
    out = args.json or os.path.join(
        ROOT, 'results/diagnostics/midgeom_cad_decoupled_verify/summary.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(summary, handle, indent=2)
    if passed != total:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
