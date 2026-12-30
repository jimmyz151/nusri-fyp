"""No-training verification for MiDGeom-CADPartial.

Uses only artificial tensors, random legal poses and the repository Tango CAD
file.  Never reads SPEED+ images, masks, styles or labels and never starts
training, optimizer updates, subset evaluation, real-data probes or tests.
Does not overwrite the historical CADFeedback / CADDecoupled / CADVoting
verification reports.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

import _init_paths
from config import cfg, update_config
from nets import build_spnv2
from nets.layers import cad_feedback as cad_module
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
EXP_CFG = 'configs/active/zznet-S-midgeom-cad-partial.yaml'
DECOUPLED_CFG = 'configs/active/zznet-S-midgeom-cad-decoupled.yaml'
VOTING_CFG = 'configs/active/zznet-S-midgeom-cad-voting.yaml'
H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
EXP_NAME = 'zznet-S_baseline_v2_midgeom_cad_partial_261229_seed2025'

H_TRAIN = 23927991
H_INFER = 22725003
H_TRAIN_ONLY = 1202988
H_FLOPS = 48070150144
CAD_PARAMS = 55737
CAD_TRAIN = H_TRAIN + CAD_PARAMS
CAD_INFER = H_INFER + CAD_PARAMS
CAD_FLOPS = 48096119910
READOUT_PARAMS = (384 * 32 + 1568 * 25 + 25 + 11 * 384)

OLD_REPORTS = (
    'results/diagnostics/midgeom_cad_feedback_verify/summary.json',
    'results/diagnostics/midgeom_cad_decoupled_verify/summary.json',
    'results/diagnostics/midgeom_cad_voting_verify/summary.json',
)
OLD_SCRIPTS = (
    ('verify_midgeom_cad_feedback.py', 'CADFeedback'),
    ('verify_midgeom_cad_decoupled.py', 'CADDecoupled'),
    ('verify_midgeom_cad_voting.py', 'CADVoting'),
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


def cfg_diff(a, b):
    fa, fb = flatten_cfg(a), flatten_cfg(b)
    diff = {}
    for key in sorted(set(fa) | set(fb)):
        va, vb = fa.get(key, '<missing>'), fb.get(key, '<missing>')
        if va != vb:
            diff[key] = {'parent': va, 'new': vb}
    return diff


def build_model(path, seed=2025, opts=()):
    c = load_cfg(path, opts)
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


def _max_tensor_diff(a, b):
    if a is None or b is None:
        return None
    return float((a.detach().float() - b.detach().float()).abs().max().item())


def _sha256(path):
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _autocast_on(device_type):
    try:
        if device_type == 'cuda':
            return bool(torch.is_autocast_enabled('cuda'))
        return bool(torch.is_autocast_enabled('cpu'))
    except TypeError:
        if device_type == 'cuda':
            return bool(torch.is_autocast_enabled())
        return bool(torch.is_autocast_cpu_enabled())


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
    parser.add_argument('--skip-legacy-verifiers', action='store_true')
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else (
            'cuda:0' if torch.cuda.is_available() else 'cpu'))
    amp_device_type = 'cuda' if device.type == 'cuda' else 'cpu'
    checker = Checker()

    # 0. Config isolation and validation.
    cfg_parent = load_cfg(PARENT_CFG)
    cfg_exp = load_cfg(EXP_CFG)
    diff = cfg_diff(cfg_parent, cfg_exp)
    allowed = {'EXP_NAME', 'CAD_FEEDBACK.READOUT_GRAD_SCALE'}
    recipe_ok = (
        str(cfg_exp.SEED) == '2025'
        and int(cfg_exp.TRAIN.END_EPOCH) == 30
        and int(cfg_exp.TRAIN.IMAGES_PER_GPU) == 32
        and float(cfg_exp.TRAIN.LR) == 1.0e-3
        and str(cfg_exp.TRAIN.OPTIMIZER) == 'AdamW'
        and str(cfg_exp.TRAIN.SCHEDULER) == 'cosine'
        and int(cfg_exp.TRAIN.WARMUP_EPOCHS) == 1
        and str(cfg_exp.TRAIN.AMP_DTYPE) == 'bf16'
        and bool(cfg_exp.AUTO_RESUME) is False
        and float(cfg_exp.MODEL.HEAD.LOSS_FACTORS[1]) == 0.1
    )
    explicit_flags = (
        bool(cfg_exp.CAD_FEEDBACK.ENABLE)
        and str(cfg_exp.CAD_FEEDBACK.READOUT) == 'fc'
        and bool(cfg_exp.CAD_FEEDBACK.DECOUPLE_READOUT) is False
        and abs(float(cfg_exp.CAD_FEEDBACK.READOUT_GRAD_SCALE) - 0.5) < 1e-12
        and abs(float(cfg_parent.CAD_FEEDBACK.READOUT_GRAD_SCALE) - 1.0) < 1e-12
        and bool(cfg_parent.CAD_FEEDBACK.ENABLE)
        and str(cfg_parent.CAD_FEEDBACK.READOUT) == 'fc'
        and bool(cfg_parent.CAD_FEEDBACK.DECOUPLE_READOUT) is False
    )
    checker.check(
        '0a config differs from CADFeedback only in EXP_NAME and '
        'READOUT_GRAD_SCALE; fixed recipe and parent flags preserved',
        str(cfg_exp.EXP_NAME) == EXP_NAME and set(diff) == allowed
        and recipe_ok and explicit_flags,
        f'diff={diff} recipe_ok={recipe_ok} explicit_flags={explicit_flags}')

    # Invalid config combinations / types must be rejected.
    bad_cases = [
        ('orphan-scale-base', BASE_CFG, ['CAD_FEEDBACK.READOUT_GRAD_SCALE', '0.5']),
        ('orphan-scale-H', H_CFG, ['CAD_FEEDBACK.READOUT_GRAD_SCALE', '0.5']),
        ('disable-enable', EXP_CFG, ['CAD_FEEDBACK.ENABLE', 'False']),
        ('decouple-plus-scale', DECOUPLED_CFG,
         ['CAD_FEEDBACK.READOUT_GRAD_SCALE', '0.5']),
        ('voting-plus-scale', VOTING_CFG,
         ['CAD_FEEDBACK.READOUT_GRAD_SCALE', '0.5']),
        ('exp-readout-voting', EXP_CFG, ['CAD_FEEDBACK.READOUT', 'voting']),
        ('exp-decouple-true', EXP_CFG,
         ['CAD_FEEDBACK.DECOUPLE_READOUT', 'True']),
        ('negative-scale', EXP_CFG,
         ['CAD_FEEDBACK.READOUT_GRAD_SCALE', '-0.1']),
        ('overflow-scale', EXP_CFG,
         ['CAD_FEEDBACK.READOUT_GRAD_SCALE', '1.1']),
        ('nan-scale', EXP_CFG,
         ['CAD_FEEDBACK.READOUT_GRAD_SCALE', 'nan']),
        ('inf-scale', EXP_CFG,
         ['CAD_FEEDBACK.READOUT_GRAD_SCALE', 'inf']),
        ('bool-true-scale', EXP_CFG,
         ['CAD_FEEDBACK.READOUT_GRAD_SCALE', 'True']),
        ('bool-false-scale', EXP_CFG,
         ['CAD_FEEDBACK.READOUT_GRAD_SCALE', 'False']),
    ]
    bad_detail = []
    bad_ok = True
    for name, path, opts in bad_cases:
        rejected = False
        try:
            load_cfg(path, opts)
        except (ValueError, TypeError):
            rejected = True
        bad_ok = bad_ok and rejected
        bad_detail.append(f'{name}:{rejected}')
    checker.check(
        '0b invalid READOUT_GRAD_SCALE types/ranges and illegal combinations '
        'rejected', bad_ok, '; '.join(bad_detail))

    cfg_exp0 = load_cfg(EXP_CFG, ['CAD_FEEDBACK.READOUT_GRAD_SCALE', '0.0'])
    cfg_exp1 = load_cfg(EXP_CFG, ['CAD_FEEDBACK.READOUT_GRAD_SCALE', '1.0'])
    cfg_dec = load_cfg(DECOUPLED_CFG)
    cfg_vot = load_cfg(VOTING_CFG)
    cfg_h = load_cfg(H_CFG)
    legacy_ok = (
        float(cfg_exp0.CAD_FEEDBACK.READOUT_GRAD_SCALE) == 0.0
        and float(cfg_exp1.CAD_FEEDBACK.READOUT_GRAD_SCALE) == 1.0
        and float(cfg_dec.CAD_FEEDBACK.READOUT_GRAD_SCALE) == 1.0
        and bool(cfg_dec.CAD_FEEDBACK.DECOUPLE_READOUT)
        and float(cfg_vot.CAD_FEEDBACK.READOUT_GRAD_SCALE) == 1.0
        and str(cfg_vot.CAD_FEEDBACK.READOUT) == 'voting'
        and not bool(cfg_h.CAD_FEEDBACK.ENABLE)
    )
    checker.check(
        '0c legacy configs accepted: lambda 0/1 overrides, DECOUPLE_READOUT '
        'True with default scale, voting default, H disabled',
        legacy_ok,
        f'exp0={cfg_exp0.CAD_FEEDBACK.READOUT_GRAD_SCALE} '
        f'exp1={cfg_exp1.CAD_FEEDBACK.READOUT_GRAD_SCALE} '
        f'dec_scale={cfg_dec.CAD_FEEDBACK.READOUT_GRAD_SCALE} '
        f'decouple={cfg_dec.CAD_FEEDBACK.DECOUPLE_READOUT} '
        f'voting_scale={cfg_vot.CAD_FEEDBACK.READOUT_GRAD_SCALE}')

    # Module constructor rejects the same invalid values directly.
    kp_path = _abs(cfg_exp.DATASET.KEYPOINTS)
    module_bad = [
        ('bool-true', dict(readout='fc', decouple_readout=False,
                           readout_grad_scale=True)),
        ('bool-false', dict(readout='fc', decouple_readout=False,
                            readout_grad_scale=False)),
        ('nan', dict(readout='fc', decouple_readout=False,
                     readout_grad_scale=float('nan'))),
        ('inf', dict(readout='fc', decouple_readout=False,
                     readout_grad_scale=float('inf'))),
        ('neg', dict(readout='fc', decouple_readout=False,
                     readout_grad_scale=-0.1)),
        ('over', dict(readout='fc', decouple_readout=False,
                      readout_grad_scale=1.1)),
        ('voting', dict(readout='voting', decouple_readout=False,
                        readout_grad_scale=0.5)),
        ('decouple', dict(readout='fc', decouple_readout=True,
                          readout_grad_scale=0.5)),
    ]
    mod_bad_ok = True
    mod_bad_detail = []
    for name, kwargs in module_bad:
        rejected = False
        try:
            CadGeometryFeedback(384, 11, keypoints_path=kp_path, seed=0,
                                **kwargs)
        except (ValueError, TypeError):
            rejected = True
        mod_bad_ok = mod_bad_ok and rejected
        mod_bad_detail.append(f'{name}:{rejected}')
    checker.check(
        '0d CadGeometryFeedback constructor rejects invalid scale / illegal '
        'combinations', mod_bad_ok, '; '.join(mod_bad_detail))

    # 1. Construction: state_dict schema, params, RNG isolation, effective scale.
    rng_after = {}
    model_parent, cfg_parent_built = build_model(PARENT_CFG, seed=2025)
    rng_after['parent'] = torch.random.get_rng_state().clone()
    model_exp, cfg_exp_built = build_model(EXP_CFG, seed=2025)
    rng_after['exp'] = torch.random.get_rng_state().clone()
    model_exp0, _ = build_model(
        EXP_CFG, seed=2025,
        opts=['CAD_FEEDBACK.READOUT_GRAD_SCALE', '0.0'])
    model_dec, cfg_dec_built = build_model(DECOUPLED_CFG, seed=2025)
    rng_after['dec'] = torch.random.get_rng_state().clone()
    model_vot, cfg_vot_built = build_model(VOTING_CFG, seed=2025)
    model_h, cfg_h_built = build_model(H_CFG, seed=2025)

    cf_parent = model_parent.backbone.cad_feedback
    cf_exp = model_exp.backbone.cad_feedback
    cf_exp0 = model_exp0.backbone.cad_feedback
    cf_dec = model_dec.backbone.cad_feedback
    cf_vot = model_vot.backbone.cad_feedback
    keys_parent = set(model_parent.state_dict())
    keys_exp = set(model_exp.state_dict())
    keys_exp0 = set(model_exp0.state_dict())
    keys_dec = set(model_dec.state_dict())
    same_init = all(
        torch.equal(model_parent.state_dict()[k], model_exp.state_dict()[k])
        and torch.equal(model_parent.state_dict()[k], model_exp0.state_dict()[k])
        and torch.equal(model_parent.state_dict()[k], model_dec.state_dict()[k])
        for k in keys_parent
    ) if keys_parent == keys_exp == keys_exp0 == keys_dec else False
    cf_attrs = (
        cf_parent.readout_grad_scale == 1.0
        and cf_parent.effective_scale == 1.0
        and cf_parent.use_separate_readout_loss is False
        and cf_parent.decouple_readout is False
        and cf_exp.readout_grad_scale == 0.5
        and cf_exp.effective_scale == 0.5
        and cf_exp.use_separate_readout_loss is True
        and cf_exp.decouple_readout is False
        and cf_exp0.readout_grad_scale == 0.0
        and cf_exp0.effective_scale == 0.0
        and cf_exp0.use_separate_readout_loss is True
        and cf_dec.readout_grad_scale == 1.0
        and cf_dec.effective_scale == 0.0
        and cf_dec.use_separate_readout_loss is True
        and cf_dec.decouple_readout is True
        and cf_vot.effective_scale == 1.0
        and cf_vot.use_separate_readout_loss is False
        and cf_vot.decouple_readout is False
    )
    inject_zero = all(
        cf.inject.weight.abs().max().item() == 0.0
        for cf in (cf_parent, cf_exp, cf_exp0, cf_dec, cf_vot))
    buffers_fp64 = all(
        k in model_exp.state_dict()
        and model_exp.state_dict()[k].dtype == torch.float64
        for k in ('backbone.cad_feedback.W', 'backbone.cad_feedback.Xn',
                  'backbone.cad_feedback.mu', 'backbone.cad_feedback.rho'))
    cad_param_count = int(sum(p.numel() for p in cf_exp.parameters()))
    counts_parent = parameter_counts(model_parent)
    counts_exp = parameter_counts(model_exp)
    counts_h = parameter_counts(model_h)
    checker.check(
        '1 construction: same state_dict schema/init and RNG as CADFeedback; '
        'effective scale / use_separate attrs; zero-init inject; no new params',
        keys_parent == keys_exp == keys_exp0 == keys_dec
        and same_init
        and torch.equal(rng_after['parent'], rng_after['exp'])
        and torch.equal(rng_after['parent'], rng_after['dec'])
        and cf_attrs and inject_zero and buffers_fp64
        and cad_param_count == READOUT_PARAMS == CAD_PARAMS
        and counts_exp == counts_parent
        and counts_exp['params_training_total'] == CAD_TRAIN
        and counts_exp['params_inference_total'] == CAD_INFER
        and counts_exp['params_training_only'] == H_TRAIN_ONLY
        and counts_h['params_training_total'] == H_TRAIN
        and counts_h['params_inference_total'] == H_INFER,
        f'keys_equal={keys_parent == keys_exp == keys_exp0 == keys_dec} '
        f'init_equal={same_init} rng_equal={bool(torch.equal(rng_after["parent"], rng_after["exp"]))} '
        f'cf_attrs={cf_attrs} inject_zero={inject_zero} '
        f'buffers_fp64={buffers_fp64} cad_params={cad_param_count} '
        f'train={counts_exp["params_training_total"]} '
        f'infer={counts_exp["params_inference_total"]} '
        f'train_only={counts_exp["params_training_only"]}')

    # Shared weights copy; set the same fixed nonzero injection for all arms.
    copied = sum(copy_shared_weights(model_parent, m) for m in (
        model_exp, model_exp0, model_dec))
    with torch.no_grad():
        for cf in (cf_parent, cf_exp, cf_exp0, cf_dec, cf_vot):
            fill_normal(cf.inject.weight, 0.0, 0.05, 31)
    for m in (model_parent, model_exp, model_exp0, model_dec, model_vot, model_h):
        m.to(device)
    cf_parent = model_parent.backbone.cad_feedback
    cf_exp = model_exp.backbone.cad_feedback
    cf_exp0 = model_exp0.backbone.cad_feedback
    cf_dec = model_dec.backbone.cad_feedback
    cf_vot = model_vot.backbone.cad_feedback
    same_shared = all(
        torch.equal(model_parent.state_dict()[k], model_exp.state_dict()[k])
        and torch.equal(model_parent.state_dict()[k],
                        model_dec.state_dict()[k])
        for k in keys_parent)
    checker.check(
        '2 same-weight copy covers all keys bit-for-bit (shared readout and '
        'inject)',
        same_shared and copied == 3 * len(keys_parent),
        f'copied={copied} expected={3 * len(keys_parent)} same={same_shared}')

    # 3. Eval and train outputs/loss values match across lambda=1/0.5/0 and
    #    old CADDecoupled endpoint.
    torch.manual_seed(101)
    x_eval = torch.randn(2, 3, 448, 448, device=device)
    eval_outputs = {}
    for label, model in (('parent', model_parent), ('exp', model_exp),
                         ('exp0', model_exp0), ('dec', model_dec)):
        model.eval()
        with torch.no_grad():
            eval_outputs[label] = model(
                x_eval, is_train=False, gpu=device)[0].detach().clone()
    eval_diffs = {
        label: _max_tensor_diff(eval_outputs['parent'], eval_outputs[label])
        for label in ('exp', 'exp0', 'dec')
    }

    kp_t, hm_t, dir_t, rot_t, tr_t = make_training_targets(1, device, seed=77)
    torch.manual_seed(123)
    x_tr = torch.randn(1, 3, 448, 448, device=device)
    train_targets = dict(heatmap=hm_t, direction=dir_t, keypoints=kp_t,
                         rotationmatrix=rot_t, translation=tr_t)
    train_res = {}
    for label, model in (('parent', model_parent), ('exp', model_exp),
                         ('exp0', model_exp0), ('dec', model_dec)):
        model.train()
        torch.manual_seed(123)
        loss, items = model(x_tr, is_train=True, gpu=device, **train_targets)
        train_res[label] = (loss.detach().clone(), items)
    loss_diffs = {
        label: _max_tensor_diff(train_res['parent'][0], train_res[label][0])
        for label in ('exp', 'exp0', 'dec')
    }
    vals_parent = _flatten_values(train_res['parent'][1])
    keys_equal = True
    item_diffs = {}
    for label in ('exp', 'exp0', 'dec'):
        vals = _flatten_values(train_res[label][1])
        keys_equal = keys_equal and set(vals) == set(vals_parent)
        item_diffs[label] = max(
            (_max_tensor_diff(vals_parent[k], vals[k])
             for k in vals_parent if k in vals), default=0.0)
    loss_tol = 1e-6
    checker.check(
        '3 same-weight eval heatmap and training total loss / log values match '
        'CADFeedback (lambda 1/0.5/0) and old Decoupled endpoint',
        all(v is not None and v <= loss_tol for v in eval_diffs.values())
        and all(v is not None and v <= loss_tol for v in loss_diffs.values())
        and keys_equal
        and all(v <= loss_tol for v in item_diffs.values()),
        f'eval_diffs={eval_diffs} loss_diffs={loss_diffs} '
        f'item_diffs={item_diffs} keys_equal={keys_equal} tol={loss_tol:.1e}')

    # 4. Readout call counts: lambda=1 train 1, lambda<1 train 2, eval 1;
    #    voting train 1; H has no CAD module.  Also check q_loss/g_loss outputs.
    origin_forward = CadGeometryReadout.forward
    calls = []

    def counting_forward(module, feature, *args, **kwargs):
        calls.append({
            'module': id(module),
            'shape': tuple(feature.shape),
            'requires_grad': bool(feature.requires_grad),
            'is_leaf': bool(feature.is_leaf),
            'has_grad_fn': bool(feature.grad_fn is not None),
        })
        return origin_forward(module, feature, *args, **kwargs)

    call_info = {}
    with mock.patch.object(CadGeometryReadout, 'forward', counting_forward):
        for label, model in (('parent', model_parent), ('exp', model_exp),
                             ('exp0', model_exp0), ('dec', model_dec),
                             ('voting', model_vot)):
            calls.clear()
            model.train()
            _, aux_train = model.backbone(x_tr, return_cad_aux=True)
            tr_calls = list(calls)
            calls.clear()
            model.eval()
            with torch.no_grad():
                out_eval = model(x_eval[:1], is_train=False, gpu=device)
            ev_calls = list(calls)
            call_info[label] = {
                'train_calls': tr_calls,
                'eval_calls': ev_calls,
                'aux_train_keys': sorted(aux_train.keys()),
                'out_len': len(out_eval),
                'aux_eval_keys': None,
            }
            # Backbone eval aux key check (no loss outputs).
            model.eval()
            with torch.no_grad():
                _, aux_eval = model.backbone(x_tr, return_cad_aux=True)
            call_info[label]['aux_eval_keys'] = sorted(aux_eval.keys())
        calls.clear()
        model_h.train()
        model_h.backbone(x_tr)
        h_train_calls = list(calls)
        model_h.eval()
        with torch.no_grad():
            out_h_eval = model_h(x_eval[:1], is_train=False, gpu=device)
        h_eval_calls = list(calls)
        h_cf = getattr(model_h.backbone, 'cad_feedback', None)
    calls_ok = (
        len(call_info['parent']['train_calls']) == 1
        and len(call_info['exp']['train_calls']) == 2
        and len(call_info['exp0']['train_calls']) == 2
        and len(call_info['dec']['train_calls']) == 2
        and len(call_info['voting']['train_calls']) == 1
        and all(len(call_info[k]['eval_calls']) == 1
                for k in ('parent', 'exp', 'exp0', 'dec', 'voting'))
        and all(call_info[k]['out_len'] == 1
                for k in ('parent', 'exp', 'exp0', 'dec', 'voting'))
        and len(h_train_calls) == 0 and len(h_eval_calls) == 0
        and h_cf is None and len(out_h_eval) == 1
        and 'q_loss' not in call_info['parent']['aux_train_keys']
        and 'g_loss' not in call_info['parent']['aux_train_keys']
        and 'q_loss' in call_info['exp']['aux_train_keys']
        and 'g_loss' in call_info['exp']['aux_train_keys']
        and 'q_loss' in call_info['exp0']['aux_train_keys']
        and 'q_loss' in call_info['dec']['aux_train_keys']
        and 'q_loss' not in call_info['voting']['aux_train_keys']
        and 'q_loss' not in call_info['parent']['aux_eval_keys']
        and 'q_loss' not in call_info['exp']['aux_eval_keys']
        and call_info['exp']['train_calls'][1]['requires_grad'] is True
        and call_info['exp']['train_calls'][1]['has_grad_fn'] is True
        and call_info['exp']['train_calls'][1]['is_leaf'] is False
        and call_info['exp0']['train_calls'][1]['requires_grad'] is False
        and call_info['dec']['train_calls'][1]['requires_grad'] is False
        and all(call_info[k]['train_calls'][0]['requires_grad'] is True
                for k in ('parent', 'exp', 'exp0', 'dec', 'voting'))
    )
    qg_loss_diffs = {}
    with mock.patch.object(CadGeometryReadout, 'forward', counting_forward):
        for label, model in (('exp', model_exp), ('exp0', model_exp0),
                             ('dec', model_dec)):
            model.train()
            _, aux_t = model.backbone(x_tr, return_cad_aux=True)
            qg_loss_diffs[label] = {
                'q': _max_tensor_diff(aux_t['q_loss'], aux_t['q']),
                'g': _max_tensor_diff(aux_t['g_loss'], aux_t['g']),
            }
    checker.check(
        '4 readout call counts (lambda=1 train 1; lambda<1 train 2; eval 1; '
        'voting train 1; H 0) and q_loss/g_loss outputs',
        calls_ok
        and all(v['q'] is not None and v['q'] <= 1e-6
                and v['g'] is not None and v['g'] <= 1e-6
                for v in qg_loss_diffs.values()),
        f'parent_calls={len(call_info["parent"]["train_calls"])}/'
        f'{len(call_info["parent"]["eval_calls"])} '
        f'exp_calls={len(call_info["exp"]["train_calls"])}/'
        f'{len(call_info["exp"]["eval_calls"])} '
        f'exp0_calls={len(call_info["exp0"]["train_calls"])}/'
        f'{len(call_info["exp0"]["eval_calls"])} '
        f'dec_calls={len(call_info["dec"]["train_calls"])}/'
        f'{len(call_info["dec"]["eval_calls"])} '
        f'voting_calls={len(call_info["voting"]["train_calls"])}/'
        f'{len(call_info["voting"]["eval_calls"])} '
        f'H_calls={len(h_train_calls)}/{len(h_eval_calls)} '
        f'qg_loss_diffs={qg_loss_diffs}')

    # 5. Direct gradient of 0.1*L_read w.r.t original pre-injection F8 leaf.
    torch.manual_seed(777)
    F8_data = torch.randn(1, 384, 28, 28, device=device)
    cls_data = torch.randn(1, 1, 384, device=device)
    direct = {}
    for label, cf in (('lam1', cf_parent),
                      ('lam05', cf_exp), ('lam0', cf_exp0)):
        cf.train()
        F8_leaf = F8_data.clone().requires_grad_(True)
        tokens = torch.cat(
            [cls_data, F8_leaf.flatten(2).transpose(1, 2)], dim=1)
        tokens_new, aux = cf(tokens)
        if cf.use_separate_readout_loss:
            q_sup, g_sup = aux['q_loss'], aux['g_loss']
        else:
            q_sup, g_sup = aux['q'], aux['g']
        l_read = LossCadReadout()(
            q_sup, g_sup, kp_t, rot_t, tr_t, cf.mu, cf.rho)
        params = [cf.conv.weight, cf.fc.weight, cf.fc.bias]
        grads = torch.autograd.grad(
            0.1 * l_read, [F8_leaf] + params,
            allow_unused=True, retain_graph=True)
        direct[label] = {
            'l_read': float(l_read.detach()),
            'grad_f8': None if grads[0] is None else grads[0].detach().clone(),
            'param_grads': [
                None if g is None else g.detach().clone() for g in grads[1:]],
        }
    g_ref = direct['lam1']['grad_f8']
    g_half = direct['lam05']['grad_f8']
    g_zero = direct['lam0']['grad_f8']
    ref_nonzero = (g_ref is not None and bool(torch.isfinite(g_ref).all())
                   and g_ref.abs().max().item() > 0.0)
    half_err = (_max_tensor_diff(g_half, 0.5 * g_ref)
                if g_half is not None and g_ref is not None else None)
    zero_ok = (g_zero is None
               or (bool(torch.isfinite(g_zero).all())
                   and g_zero.abs().max().item() <= 1e-12))
    read_param_errs = []
    for idx in range(3):
        ref_p = direct['lam1']['param_grads'][idx]
        if ref_p is None or ref_p.abs().sum().item() <= 0.0:
            read_param_errs = [None]
            break
        for label in ('lam05', 'lam0'):
            other = direct[label]['param_grads'][idx]
            read_param_errs.append(_max_tensor_diff(ref_p, other))
    read_params_ok = (
        len(read_param_errs) == 6
        and all(v is not None and v <= 1e-6 for v in read_param_errs)
        and all(
            direct[label]['param_grads'][i] is not None
            and bool(torch.isfinite(direct[label]['param_grads'][i]).all())
            and direct[label]['param_grads'][i].abs().max().item() > 0.0
            for label in ('lam1', 'lam05', 'lam0') for i in range(3))
    )
    l_read_diffs = max(
        abs(direct[l]['l_read'] - direct['lam1']['l_read'])
        for l in ('lam05', 'lam0'))
    direct_tol = 1e-6
    ref_grad_text = 'None' if g_ref is None else f'{g_ref.abs().max().item():.6e}'
    zero_grad_text = ('None' if g_zero is None
                      else f'{g_zero.abs().max().item():.3e}')
    read_err_text = ('None' if (not read_param_errs
                               or any(v is None for v in read_param_errs))
                     else f'{max(read_param_errs):.3e}')
    checker.check(
        '5 direct 0.1*L_read gradient wrt original pre-injection F8: '
        'lambda=1 nonzero; lambda=0.5 elementwise 0.5x; lambda=0 detached; '
        'readout conv/FC/bias gradients elementwise unchanged',
        ref_nonzero and half_err is not None and half_err <= direct_tol
        and zero_ok and read_params_ok and l_read_diffs <= direct_tol,
        f'L_read={direct["lam1"]["l_read"]:.6f} '
        f'ref_grad_max={ref_grad_text} '
        f'half_max_abs_err={half_err} zero_grad_none={g_zero is None} '
        f'zero_grad_max={zero_grad_text} '
        f'readout_param_max_abs_err={read_err_text} '
        f'L_read_max_diff={l_read_diffs:.3e} tol={direct_tol:.1e}')

    # 6. Zero vs fixed nonzero injection; downstream scalar feedback grad to
    #    readout params nonzero and identical across lambda=1/0.5/0.
    downstream = {}
    saved_inject = {
        label: cf.inject.weight.detach().clone()
        for label, cf in (('lam1', cf_parent), ('lam05', cf_exp),
                          ('lam0', cf_exp0), ('dec', cf_dec))
    }
    with torch.no_grad():
        cf_parent.inject.weight.zero_()
    cf_parent.train()
    F8_leaf = F8_data.clone().requires_grad_(False)
    tokens = torch.cat([cls_data, F8_leaf.flatten(2).transpose(1, 2)], dim=1)
    tokens_new, _ = cf_parent(tokens)
    scalar0 = tokens_new.float().square().mean()
    grads0 = torch.autograd.grad(
        scalar0, [cf_parent.conv.weight, cf_parent.fc.weight,
                  cf_parent.fc.bias], allow_unused=True)
    zero_inject_feedback_zero = all(
        g is None or g.abs().max().item() <= 1e-12 for g in grads0)
    with torch.no_grad():
        cf_parent.inject.weight.copy_(saved_inject['lam1'])
    for label, cf in (('lam1', cf_parent), ('lam05', cf_exp),
                      ('lam0', cf_exp0), ('dec', cf_dec)):
        cf.train()
        tokens_new, _ = cf(tokens)
        scalar = tokens_new.float().square().mean()
        grads = torch.autograd.grad(
            scalar, [cf.conv.weight, cf.fc.weight, cf.fc.bias],
            allow_unused=True, retain_graph=True)
        downstream[label] = [
            None if g is None else g.detach().clone() for g in grads]
    downstream_ref = downstream['lam1']
    downstream_ok = all(
        g is not None and bool(torch.isfinite(g).all())
        and g.abs().max().item() > 0.0 for g in downstream_ref)
    downstream_errs = []
    for label in ('lam05', 'lam0', 'dec'):
        for i in range(3):
            err = _max_tensor_diff(downstream_ref[i], downstream[label][i])
            downstream_errs.append(err)
    downstream_err_max = max(
        (v for v in downstream_errs if v is not None), default=None)
    checker.check(
        '6 nonzero injection: downstream scalar feedback->readout gradients '
        'nonzero and identical across lambda=1/0.5/0 (zero inject gives zero)',
        zero_inject_feedback_zero and downstream_ok
        and len([v for v in downstream_errs if v is not None]) == 9
        and downstream_err_max is not None and downstream_err_max <= 1e-6,
        f'zero_inject_grads_zero={zero_inject_feedback_zero} '
        f'nonzero_ok={downstream_ok} max_abs_err={downstream_err_max} '
        f'tol=1e-6')

    # 7. End-to-end through build.py real loss entry (differentiable total
    #    loss; not detached losses['cad_read_weighted']).
    end_targets = make_training_targets(1, device, seed=401)
    kp_e, hm_e, dir_e, rot_e, tr_e = end_targets
    torch.manual_seed(556)
    x_end = torch.randn(1, 3, 448, 448, device=device)
    end_dict = dict(heatmap=hm_e, direction=dir_e, keypoints=kp_e,
                    rotationmatrix=rot_e, translation=tr_e)

    def run_end_to_end(model, use_amp=False):
        cf = model.backbone.cad_feedback
        model.train()
        captured = {}

        def pre_hook(module, inputs):
            captured['tokens'] = inputs[0]

        handle = cf.register_forward_pre_hook(pre_hook)
        torch.manual_seed(555)
        ctx = (torch.amp.autocast(device_type=amp_device_type,
                                  dtype=torch.bfloat16)
               if use_amp else nullcontext())
        try:
            with ctx:
                loss, items = model(
                    x_end, is_train=True, gpu=device, **end_dict)
        finally:
            handle.remove()
        tokens = captured.get('tokens')
        params = [cf.conv.weight, cf.fc.weight, cf.fc.bias]
        grads = torch.autograd.grad(
            loss, [tokens] + params, allow_unused=True, retain_graph=False)
        g_tokens = grads[0]
        g_params = [None if g is None else g.detach().clone()
                    for g in grads[1:]]
        if g_tokens is not None:
            g_f8 = g_tokens[:, 1:].transpose(1, 2).reshape(
                1, 384, 28, 28).detach().float().clone()
        else:
            g_f8 = None
        return {
            'loss': loss.detach().clone(),
            'requires_grad': bool(loss.requires_grad),
            'items': items,
            'tokens': None if tokens is None else tokens.detach().clone(),
            'g_f8': g_f8,
            'g_params': g_params,
        }

    end = {}
    for label, model in (('lam1', model_parent), ('lam05', model_exp),
                         ('lam0', model_exp0)):
        end[label] = run_end_to_end(model, use_amp=False)
    end_loss_diff = max(
        _max_tensor_diff(end['lam1']['loss'], end[l]['loss'])
        for l in ('lam05', 'lam0'))
    end_tokens_diff = max(
        _max_tensor_diff(end['lam1']['tokens'], end[l]['tokens'])
        for l in ('lam05', 'lam0'))
    g1, g05, g0 = end['lam1']['g_f8'], end['lam05']['g_f8'], end['lam0']['g_f8']
    g_vecs_ok = all(g is not None and bool(torch.isfinite(g).all()) for g in (g1, g05, g0))
    g_direct1 = g1 - g0 if g_vecs_ok else None
    g_direct_nonzero = (g_direct1 is not None
                        and g_direct1.abs().max().item() > 0.0)
    eq_err = (_max_tensor_diff(g05, g0 + 0.5 * g_direct1)
              if g_vecs_ok else None)
    end_param_errs = []
    for i in range(3):
        ref = end['lam1']['g_params'][i]
        for label in ('lam05', 'lam0'):
            end_param_errs.append(_max_tensor_diff(ref, end[label]['g_params'][i]))
    end_param_ok = (
        all(v is not None and v <= 1e-5 for v in end_param_errs)
        and all(
            end[label]['g_params'][i] is not None
            and bool(torch.isfinite(end[label]['g_params'][i]).all())
            and end[label]['g_params'][i].abs().max().item() > 0.0
            for label in ('lam1', 'lam05', 'lam0') for i in range(3)))
    detached_log_ok = all(
        bool(torch.is_tensor(end[l]['items']['cad_read_weighted']))
        and not bool(end[l]['items']['cad_read_weighted'].requires_grad)
        for l in ('lam1', 'lam05', 'lam0'))
    end_tol = 2e-4
    g_direct_text = ('None' if g_direct1 is None
                     else f'{g_direct1.abs().max().item():.4e}')
    end_param_text = ('None' if any(v is None for v in end_param_errs)
                      else f'{max(end_param_errs):.3e}')
    checker.check(
        '7 build.py real total-loss entry (FP32): differentiable loss; '
        'G_total(0.5)=G_other+0.5*G_direct(1) wrt pre-injection F8; readout '
        'param gradients unchanged; detached cad_read_weighted not used',
        all(end[l]['requires_grad'] for l in end)
        and end_loss_diff is not None and end_loss_diff <= 1e-6
        and end_tokens_diff is not None and end_tokens_diff <= 1e-6
        and g_vecs_ok and g_direct_nonzero
        and eq_err is not None and eq_err <= end_tol
        and end_param_ok and detached_log_ok,
        f'loss_diff={end_loss_diff} tokens_diff={end_tokens_diff} '
        f'G_direct_1_max={g_direct_text} '
        f'G_total_relation_max_abs_err={eq_err} tol={end_tol:.1e} '
        f'readout_param_err={end_param_text} '
        f'detached_log={detached_log_ok}')

    # 8. Missing-key / eval-module error paths in build.py (no q/g fallback).
    model_exp.train()
    orig_fwd = CadGeometryFeedback.forward

    def stripped_forward(self, tokens):
        tokens_new, aux = orig_fwd(self, tokens)
        if isinstance(aux, dict):
            aux.pop('q_loss', None)
            aux.pop('g_loss', None)
        return tokens_new, aux

    missing_key_raised = False
    missing_key_msg = ''
    with mock.patch.object(CadGeometryFeedback, 'forward', stripped_forward):
        try:
            model_exp(x_end, is_train=True, gpu=device, **end_dict)
        except RuntimeError as exc:
            missing_key_raised = True
            missing_key_msg = str(exc)
    eval_module_raised = False
    eval_module_msg = ''
    model_exp.train()
    model_exp.backbone.cad_feedback.eval()
    try:
        model_exp(x_end, is_train=True, gpu=device, **end_dict)
    except RuntimeError as exc:
        eval_module_raised = True
        eval_module_msg = str(exc)
    finally:
        model_exp.backbone.cad_feedback.train()
        model_exp.train()
    checker.check(
        '8 build.py explicitly errors when q_loss/g_loss are missing or the '
        'CAD module is in eval state; no fallback to feedback-path q/g',
        missing_key_raised and 'q_loss' in missing_key_msg
        and eval_module_raised and 'separate' in eval_module_msg.lower(),
        f'missing_key={missing_key_raised}:{missing_key_msg!r} '
        f'eval_module={eval_module_raised}:{eval_module_msg!r}')

    # 9. Outer BF16 / inner FP32 check and BF16 end-to-end relation.
    inner32 = True
    inner32_detail = []
    bf16_forward_ok = True
    bf16_detail = []
    for label, model in (('parent', model_parent), ('exp', model_exp),
                         ('exp0', model_exp0), ('dec', model_dec),
                         ('voting', model_vot)):
        model.train()
        with torch.amp.autocast(device_type=amp_device_type,
                                dtype=torch.bfloat16):
            _, aux_bf = model.backbone(x_tr, return_cad_aux=True)
        keys32 = ['q', 'g', 'q_geo', 'relative_depth',
                  'discrepancy', 'injection', 'feature']
        if label in ('exp', 'exp0', 'dec'):
            keys32 += ['q_loss', 'g_loss']
        dtypes_ok = all(
            k in aux_bf and torch.is_tensor(aux_bf[k])
            and aux_bf[k].dtype == torch.float32 for k in keys32)
        inner32 = inner32 and dtypes_ok
        inner32_detail.append(f'{label}:{dtypes_ok}')

    # Verify perspective_cad_feedback executes with autocast disabled while
    # the outer BF16 autocast is active, and inputs are FP32.
    probe = {}
    orig_perspective = cad_module.perspective_cad_feedback

    def probing_perspective(q, g, W, Xn):
        probe['autocast_on'] = _autocast_on(amp_device_type)
        probe['q_dtype'] = str(q.dtype)
        probe['g_dtype'] = str(g.dtype)
        return orig_perspective(q, g, W, Xn)

    with mock.patch.object(cad_module, 'perspective_cad_feedback',
                           probing_perspective):
        model_exp.train()
        with torch.amp.autocast(device_type=amp_device_type,
                                dtype=torch.bfloat16):
            probe['outer_on'] = _autocast_on(amp_device_type)
            model_exp.backbone(x_tr, return_cad_aux=True)
    inner32_scope_ok = (
        probe.get('outer_on') is True
        and probe.get('autocast_on') is False
        and probe.get('q_dtype') == 'torch.float32'
        and probe.get('g_dtype') == 'torch.float32')

    amp_ok = True
    for bsz in (1, 2):
        kp_b, hm_b, dir_b, rot_b, tr_b = make_training_targets(
            bsz, device, seed=700 + bsz)
        x_b = torch.randn(bsz, 3, 448, 448, device=device)
        model_exp.train()
        model_exp.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=amp_device_type,
                                dtype=torch.bfloat16):
            loss_b, items_b = model_exp(
                x_b, is_train=True, gpu=device,
                heatmap=hm_b, direction=dir_b, keypoints=kp_b,
                rotationmatrix=rot_b, translation=tr_b)
        loss_b.backward()
        finite_loss = bool(torch.isfinite(loss_b).item())
        finite_items = all(
            torch.isfinite(torch.as_tensor(v)).item()
            for v in items_b.values())
        finite_grads = all(
            p.grad is None or torch.isfinite(p.grad).all()
            for p in model_exp.parameters())
        cad_grads = all(
            p.grad is not None and torch.isfinite(p.grad).all()
            and p.grad.abs().sum().item() > 0.0
            for p in (cf_exp.conv.weight, cf_exp.fc.weight, cf_exp.fc.bias))
        keys_ok = all(k in items_b for k in (
            'cad_coord_loss', 'cad_depth_loss', 'cad_read_weighted',
            'cad_discrepancy_rms', 'cad_injection_rms', 'cad_feature_rms',
            'cad_min_relative_depth'))
        row_ok = (finite_loss and finite_items and finite_grads
                  and cad_grads and keys_ok)
        amp_ok = amp_ok and row_ok
        bf16_detail.append(f'B={bsz}:{row_ok}')

    bf16_eq = {}
    for label, model in (('lam1', model_parent), ('lam05', model_exp),
                         ('lam0', model_exp0)):
        bf16_eq[label] = run_end_to_end(model, use_amp=True)
    bf_loss_diff = max(
        _max_tensor_diff(bf16_eq['lam1']['loss'], bf16_eq[l]['loss'])
        for l in ('lam05', 'lam0'))
    bg1, bg05, bg0 = (bf16_eq['lam1']['g_f8'], bf16_eq['lam05']['g_f8'],
                      bf16_eq['lam0']['g_f8'])
    bf_vecs_ok = all(g is not None and bool(torch.isfinite(g).all())
                     for g in (bg1, bg05, bg0))
    bf_eq_err = (_max_tensor_diff(bg05, bg0 + 0.5 * (bg1 - bg0))
                 if bf_vecs_ok else None)
    # BF16 outer tokens round gradients; use a documented tolerance.
    bf16_tol = 5.0e-2
    checker.check(
        '9 outer BF16 / inner FP32: geometry aux outputs FP32, autocast '
        'disabled inside feedback, BF16 forward/backward finite, total-loss '
        'gradient relation within BF16 tolerance',
        inner32 and inner32_scope_ok and amp_ok
        and bf_vecs_ok and bf_loss_diff is not None and bf_loss_diff <= 1e-2
        and bf_eq_err is not None and bf_eq_err <= bf16_tol,
        f'inner32={inner32_detail} scope={probe} amp={bf16_detail} '
        f'bf16_loss_diff={bf_loss_diff} bf16_relation_max_abs_err={bf_eq_err} '
        f'tol={bf16_tol:.1e}')

    # 10. Inference has no second readout; strict save/reload; state_dict schema.
    model_exp.eval()
    test_x = torch.randn(1, 3, 448, 448, device=device)
    with torch.no_grad():
        before_save = model_exp(
            test_x, is_train=False, gpu=device)[0].detach().clone()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'weights.pth')
        torch.save(model_exp.state_dict(), path)
        model_reload, _ = build_model(EXP_CFG, seed=999)
        state = torch.load(path, map_location='cpu', weights_only=True)
        schema_equal = set(state) == keys_parent
        model_reload.load_state_dict(state, strict=True)
        model_reload.to(device).eval()
        with torch.no_grad():
            after_reload = model_reload(
                test_x, is_train=False, gpu=device)[0]
        reload_err = _max_tensor_diff(before_save, after_reload)
        stripped = model_reload.strip_training_only_heads()
        with torch.no_grad():
            after_strip = stripped(
                test_x, is_train=False, gpu=device)[0]
        strip_err = _max_tensor_diff(before_save, after_strip)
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
        '10 inference single readout path, strict reload with same schema/FP64 '
        'buffers, strip keeps CADPartial module and inference params',
        schema_equal and reload_err == 0.0 and strip_err == 0.0 and strip_ok
        and buffers_fp64,
        f'reload_err={reload_err:.3e} strip_err={strip_err:.3e} '
        f'schema_equal={schema_equal} strip_ok={strip_ok}')

    # 11. Params / FLOPs equal parent CADFeedback; increments vs H; timing of
    #     the training-time second readout.
    flops_parent = count_flops(model_parent, cfg_parent_built, device)
    flops_exp = count_flops(model_exp, cfg_exp_built, device)
    flops_h = count_flops(model_h, cfg_h_built, device)
    delta_params_train = (counts_exp['params_training_total']
                          - counts_h['params_training_total'])
    delta_params_infer = (counts_exp['params_inference_total']
                          - counts_h['params_inference_total'])
    delta_flops = (None if flops_exp is None or flops_h is None
                   else int(flops_exp - flops_h))

    # Timing of one readout call (the extra training-time readout for lambda<1).
    cf_timing = model_exp.backbone.cad_feedback
    cf_timing.train()
    f8_timing = torch.randn(32, 384, 28, 28, device=device)
    for _ in range(5):
        cf_timing.conv(cf_timing.norm(f8_timing))
    samples = []
    n_iters = 30
    for _ in range(n_iters):
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            out_t = CadGeometryReadout.forward(cf_timing, f8_timing)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            CadGeometryReadout.forward(cf_timing, f8_timing)
            samples.append((time.perf_counter() - t0) * 1000.0)
        del out_t
    samples = np.asarray(samples, dtype=np.float64)
    second_readout_ms = {
        'batch': 32,
        'median_ms': float(np.median(samples)),
        'p95_ms': float(np.percentile(samples, 95)),
        'repeats': int(n_iters),
        'device': str(device),
    }
    checker.check(
        '11 params/FLOPs equal parent CADFeedback; delta vs H recorded; '
        'training second-readout time measured',
        counts_exp == counts_parent
        and flops_exp is not None and flops_parent is not None
        and flops_exp == flops_parent == CAD_FLOPS
        and flops_h == H_FLOPS
        and delta_params_train == CAD_PARAMS
        and delta_params_infer == CAD_PARAMS
        and delta_flops == CAD_FLOPS - H_FLOPS
        and second_readout_ms['median_ms'] > 0.0,
        f'train={counts_exp["params_training_total"]} '
        f'infer={counts_exp["params_inference_total"]} '
        f'train_only={counts_exp["params_training_only"]} '
        f'flops={flops_exp} parent_flops={flops_parent} '
        f'delta_params_train_vs_H={delta_params_train} '
        f'delta_params_infer_vs_H={delta_params_infer} '
        f'delta_flops_vs_H={delta_flops} '
        f'second_readout_ms={second_readout_ms}')

    # 12. Historical CADFeedback / CADDecoupled / CADVoting self-checks still
    #     pass, and their existing summary reports are not overwritten.
    legacy_ok = True
    legacy_detail = []
    old_hashes_before = {p: _sha256(_abs(p)) for p in OLD_REPORTS}
    if not args.skip_legacy_verifiers:
        with tempfile.TemporaryDirectory() as tmpdir:
            for script, label in OLD_SCRIPTS:
                out_json = os.path.join(tmpdir, f'{label}.json')
                script_path = os.path.join(
                    ROOT, 'src', 'tools', 'diagnostics', script)
                cmd = [sys.executable, script_path,
                       '--device', str(device), '--json', out_json]
                env = dict(os.environ)
                proc = subprocess.run(
                    cmd, cwd=ROOT, env=env, capture_output=True, text=True)
                passed = total = None
                if os.path.isfile(out_json):
                    try:
                        with open(out_json) as handle:
                            data = json.load(handle)
                        passed, total = data.get('passed'), data.get('total')
                    except Exception:  # noqa: BLE001
                        pass
                ok = (proc.returncode == 0 and passed is not None
                      and total is not None and passed == total)
                legacy_ok = legacy_ok and ok
                legacy_detail.append(
                    f'{label}:rc={proc.returncode}:{passed}/{total}')
    else:
        legacy_detail.append('skipped')
    old_hashes_after = {p: _sha256(_abs(p)) for p in OLD_REPORTS}
    reports_preserved = old_hashes_before == old_hashes_after
    checker.check(
        '12 existing CADFeedback / CADDecoupled / CADVoting no-data checks '
        'remain compatible; old summary reports untouched',
        legacy_ok and reports_preserved,
        f"legacy={' ; '.join(legacy_detail)} "
        f'reports_preserved={reports_preserved}')

    passed = sum(1 for r in checker.results if r['pass'])
    total = len(checker.results)
    summary = {
        'passed': passed,
        'total': total,
        'device': str(device),
        'config_diff_vs_CADFeedback': diff,
        'params_training_total': counts_exp['params_training_total'],
        'params_inference_total': counts_exp['params_inference_total'],
        'params_training_only': counts_exp['params_training_only'],
        'cad_params': cad_param_count,
        'flops': flops_exp,
        'delta_vs_H': {
            'params_training_total': delta_params_train,
            'params_inference_total': delta_params_infer,
            'flops': delta_flops,
        },
        'training_second_readout_timing': second_readout_ms,
        'tolerances': {
            'loss_output_forward': loss_tol,
            'direct_readout_gradient': direct_tol,
            'downstream_feedback_gradient': 1e-6,
            'end_to_end_total_loss_relation_fp32': end_tol,
            'end_to_end_readout_param_grad_fp32': 1e-5,
            'end_to_end_relation_bf16_outer': bf16_tol,
        },
        'max_errors': {
            'forward_eval_diffs': eval_diffs,
            'forward_loss_diffs': loss_diffs,
            'forward_item_diffs': item_diffs,
            'direct_grad_f8_half': half_err,
            'readout_param_direct_grad': None if not read_param_errs else max(
                (v for v in read_param_errs if v is not None), default=None),
            'downstream_feedback_grad': downstream_err_max,
            'end_to_end_G_total_relation_fp32': eq_err,
            'end_to_end_G_total_relation_bf16': bf_eq_err,
        },
        'results': checker.results,
    }
    print(f'{passed}/{total} passed')
    out = args.json or os.path.join(
        ROOT, 'results/diagnostics/midgeom_cad_partial_verify/summary.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(summary, handle, indent=2)
    if passed != total:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
