#!/usr/bin/env python
"""No-data verification for MiDGeom-LayerDecay / MiDGeom-BackboneLR.

Builds the real H architecture with pretrained loading disabled, uses
artificial tensors and人工参数, and never reads /opt/data/private/SPEED+
images, masks, styles or labels.  Does not start training or official tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import copy
import hashlib
import json
import math
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

import _init_paths
from config import cfg, update_config
from nets import build_spnv2
from solver.build import adjust_learning_rate, get_optimizer
from solver.backbone_lr import (
    apply_base_lr, backbone_lr_checkpoint_metadata,
    build_backbone_lr_param_groups, capture_backbone_init_snapshot,
    compute_backbone_drift, cosine_base_lr, group_lr_scale,
    mean_block_lr_scale, validate_resume_optimizer)
from utils.checkpoints import load_checkpoint, save_checkpoint
from utils.cost import count_flops, parameter_counts

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
DECAY_CFG = 'configs/active/zznet-S-midgeom-layer-decay.yaml'
UNIFORM_CFG = 'configs/active/zznet-S-midgeom-backbone-lr.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
OUT_DIR = os.path.join(ROOT, 'results', 'diagnostics',
                       'midgeom_lr_verify_270101')
PRETRAINED = os.path.join(
    ROOT, 'checkpoints/pretrained/deit3_small_patch16_224_in22k_ft_in1k.pth')
PRETRAINED_SHA256 = (
    '7936e7042985f488f71bc6ba469ce740886783ba13ca674fef5013786a14584f')
IGNORE_CFG_KEYS = {
    'EXP_NAME',
    'TRAIN.BACKBONE_LR_MODE',
    'TRAIN.LAYER_DECAY',
    'TRAIN.BACKBONE_LR_SCALE',
}
EXPECTED_DECAY_SCALES = {
    'patch_embed': 0.90 ** 12,
    'pos_embed': 0.90 ** 12,
    'cls_token': 0.90 ** 12,
    'backbone_norm': 1.0,
    'heatmap_head': 1.0,
    'geom_dir_head': 1.0,
}
for _i in range(1, 13):
    EXPECTED_DECAY_SCALES['block_{:02d}'.format(_i)] = 0.90 ** (12 - _i)
    EXPECTED_DECAY_SCALES['depth_proj_{:02d}'.format(_i)] = 1.0
UNIFORM_SCALE = 0.5979753862658334
WARMUP_ITERS = 8


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_cfg(path, opts=()):
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=_abs(path), opts=list(opts)))
    return c


def _record_factory(results):
    def record(name, passed, detail=None):
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        results['ok'] = results['ok'] and bool(passed)
        extra = ''
        if detail is not None:
            extra = ' ' + json.dumps(detail, default=str)
        print('[{}] {}{}'.format('PASS' if passed else 'FAIL', name, extra))
    return record


def _flatten_cfg(node, prefix=''):
    items = {}
    if hasattr(node, 'items'):
        for key, value in node.items():
            path = '{}.{}'.format(prefix, key) if prefix else str(key)
            if hasattr(value, 'items'):
                items.update(_flatten_cfg(value, path))
            else:
                items[path] = value
        return items
    items[prefix] = node
    return items


def _build_model(path, seed=2025):
    c = load_cfg(path)
    c.defrost()
    c.MODEL.BACKBONE.PRETRAINED = None
    c.freeze()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    return build_spnv2(c), c


def _legacy_optimizer(cfg_like, model):
    param = filter(lambda p: p.requires_grad, model.parameters())
    kwargs = {
        'lr': cfg_like.TRAIN.LR,
        'weight_decay': cfg_like.TRAIN.WD,
        'betas': (cfg_like.TRAIN.GAMMA1, cfg_like.TRAIN.GAMMA2),
        'eps': float(cfg_like.TRAIN.ADAM_EPS),
    }
    return torch.optim.AdamW(param, **kwargs)


def _legacy_adjust(optimizer, epoch, cfg_like):
    lr = cosine_base_lr(epoch, cfg_like)
    for param_group in optimizer.param_groups:
        if 'fix_lr' in param_group and param_group['fix_lr']:
            param_group['lr'] = cfg_like.TRAIN.LR
        else:
            param_group['lr'] = lr
    return lr


def _legacy_warmup(optimizer, cfg_like, epoch, idx, n_iters):
    warmup_iters = int(cfg_like.TRAIN.WARMUP_EPOCHS) * max(1, n_iters)
    if warmup_iters > 0 and epoch * max(1, n_iters) + idx < warmup_iters:
        factor = (epoch * max(1, n_iters) + idx + 1) / warmup_iters
        for param_group in optimizer.param_groups:
            if 'fix_lr' in param_group and param_group['fix_lr']:
                continue
            param_group['lr'] = cfg_like.TRAIN.LR * factor


def _simulate_epoch_lrs(optimizer, cfg_like, n_iters=WARMUP_ITERS):
    history = []
    for epoch in range(int(cfg_like.TRAIN.END_EPOCH)):
        adjust_learning_rate(optimizer, epoch, cfg_like)
        warmup_iters = 0
        if cfg_like.TRAIN.SCHEDULER == 'cosine' and cfg_like.TRAIN.WARMUP_EPOCHS > 0:
            warmup_iters = int(cfg_like.TRAIN.WARMUP_EPOCHS) * max(1, n_iters)
        for idx in range(n_iters):
            if warmup_iters > 0 and epoch * max(1, n_iters) + idx < warmup_iters:
                factor = (epoch * max(1, n_iters) + idx + 1) / warmup_iters
                apply_base_lr(optimizer, cfg_like.TRAIN.LR * factor)
            snapshot = {
                'epoch': epoch,
                'idx': idx,
                'base_lr': float(getattr(
                    optimizer, '_zznet_base_lr',
                    optimizer.param_groups[0]['lr'])),
                'groups': [
                    {
                        'name': g.get('group_name'),
                        'lr': float(g['lr']),
                        'scale': group_lr_scale(g),
                    }
                    for g in optimizer.param_groups
                ],
            }
            history.append(snapshot)
    return history


def _expected_base_at(epoch, idx, cfg_like, n_iters=WARMUP_ITERS):
    warmup_iters = int(cfg_like.TRAIN.WARMUP_EPOCHS) * max(1, n_iters)
    if warmup_iters > 0 and epoch * max(1, n_iters) + idx < warmup_iters:
        factor = (epoch * max(1, n_iters) + idx + 1) / float(warmup_iters)
        return float(cfg_like.TRAIN.LR) * factor
    return float(cosine_base_lr(epoch, cfg_like))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _adamw_reference_step(param, grad, state, lr, beta1, beta2, eps, wd):
    if 'step' not in state:
        state['step'] = 0
        state['m'] = torch.zeros_like(param)
        state['v'] = torch.zeros_like(param)
    state['step'] += 1
    param = param * (1.0 - lr * wd)
    state['m'].mul_(beta1).add_(grad, alpha=1.0 - beta1)
    state['v'].mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    bc1 = 1.0 - beta1 ** state['step']
    bc2 = 1.0 - beta2 ** state['step']
    denom = state['v'].sqrt().div_(math.sqrt(bc2)).add_(eps)
    param = param - (lr / bc1) * state['m'] / denom
    return param


def check_config(record, results):
    h = load_cfg(H_CFG)
    decay = load_cfg(DECAY_CFG)
    uniform = load_cfg(UNIFORM_CFG)
    base = load_cfg(BASE_CFG)
    record('A1_h_yaml_loads_mode_off',
           str(h.TRAIN.BACKBONE_LR_MODE) == 'off'
           and float(h.TRAIN.LAYER_DECAY) == 0.90
           and float(h.TRAIN.BACKBONE_LR_SCALE) == 1.0
           and str(h.MODE) == 'research',
           {'mode': h.TRAIN.BACKBONE_LR_MODE,
            'decay': float(h.TRAIN.LAYER_DECAY),
            'scale': float(h.TRAIN.BACKBONE_LR_SCALE)})
    record('A2_new_yamls_load',
           str(decay.TRAIN.BACKBONE_LR_MODE) == 'layer_decay'
           and str(uniform.TRAIN.BACKBONE_LR_MODE) == 'uniform'
           and str(decay.MODE) == 'research'
           and str(uniform.MODE) == 'research'
           and decay.EXP_NAME ==
           'zznet-S_baseline_v2.2_midgeom_layer_decay_270101_seed2025'
           and uniform.EXP_NAME ==
           'zznet-S_baseline_v2.2_midgeom_backbone_lr_270101_seed2025',
           {'decay_mode': decay.TRAIN.BACKBONE_LR_MODE,
            'uniform_mode': uniform.TRAIN.BACKBONE_LR_MODE,
            'uniform_scale': float(uniform.TRAIN.BACKBONE_LR_SCALE)})

    h_flat = _flatten_cfg(h)
    diffs = {}
    for name, other in (('layer_decay', decay), ('uniform', uniform)):
        other_flat = _flatten_cfg(other)
        changed = {}
        keys = set(h_flat) | set(other_flat)
        for key in sorted(keys):
            if key in IGNORE_CFG_KEYS:
                continue
            if h_flat.get(key) != other_flat.get(key):
                changed[key] = {'h': h_flat.get(key), name: other_flat.get(key)}
        diffs[name] = changed
    record('A3_new_yamls_match_h_except_lr_keys',
           diffs['layer_decay'] == {} and diffs['uniform'] == {},
           diffs)

    illegal = []
    cases = [
        ('bad_mode', H_CFG, ['TRAIN.BACKBONE_LR_MODE', 'both']),
        ('zero_scale', UNIFORM_CFG, ['TRAIN.BACKBONE_LR_SCALE', '0.0']),
        ('neg_decay', DECAY_CFG, ['TRAIN.LAYER_DECAY', '-0.1']),
        ('decay_gt_one', DECAY_CFG, ['TRAIN.LAYER_DECAY', '1.1']),
        ('layer_decay_wrong_scale', DECAY_CFG,
         ['TRAIN.BACKBONE_LR_SCALE', '0.5']),
        ('uniform_wrong_mean', UNIFORM_CFG,
         ['TRAIN.BACKBONE_LR_SCALE', '0.5']),
        ('baseline_mode_on_research_key', BASE_CFG,
         ['TRAIN.BACKBONE_LR_MODE', 'layer_decay']),
    ]
    all_rejected = True
    for name, path, opts in cases:
        rejected = False
        err = None
        try:
            load_cfg(path, opts)
        except Exception as exc:  # noqa: BLE001 - expected rejection
            rejected = True
            err = '{}: {}'.format(type(exc).__name__, exc)
        illegal.append({'name': name, 'rejected': rejected, 'error': err})
        all_rejected = all_rejected and rejected
    decay_text = open(_abs(DECAY_CFG)).read()
    for name, text in (
            ('yaml_nan_decay', decay_text.replace(
                'LAYER_DECAY: 0.90', 'LAYER_DECAY: .nan')),
            ('yaml_inf_decay', decay_text.replace(
                'LAYER_DECAY: 0.90', 'LAYER_DECAY: .inf')),
    ):
        path = os.path.join('/tmp', 'zznet_lr_{}.yaml'.format(name))
        with open(path, 'w') as handle:
            handle.write(text)
        rejected = False
        err = None
        try:
            load_cfg(path)
        except Exception as exc:  # noqa: BLE001 - expected rejection
            rejected = True
            err = '{}: {}'.format(type(exc).__name__, exc)
        illegal.append({'name': name, 'rejected': rejected, 'error': err})
        all_rejected = all_rejected and rejected
    record('A4_illegal_mode_and_scales_rejected', all_rejected, illegal)

    record('A5_baseline_yaml_mode_off',
           str(base.TRAIN.BACKBONE_LR_MODE) == 'off'
           and str(base.MODE) == 'baseline'
           and float(base.TRAIN.LR) == 0.001,
           {'mode': base.TRAIN.BACKBONE_LR_MODE,
            'run_mode': base.MODE,
            'lr': float(base.TRAIN.LR)})

    sha_ok = os.path.isfile(PRETRAINED) and _sha256(PRETRAINED) == PRETRAINED_SHA256
    record('A6_pretrained_sha256_unchanged', sha_ok,
           {'path': PRETRAINED, 'sha256': PRETRAINED_SHA256})
    results['configs'] = {
        'h_mode': str(h.TRAIN.BACKBONE_LR_MODE),
        'decay_mode': str(decay.TRAIN.BACKBONE_LR_MODE),
        'uniform_mode': str(uniform.TRAIN.BACKBONE_LR_MODE),
        'uniform_scale': float(uniform.TRAIN.BACKBONE_LR_SCALE),
        'mean_block_scale': mean_block_lr_scale(0.90, 12),
    }


def check_groups(record, results):
    model_h, cfg_h = _build_model(H_CFG, seed=2025)
    model_d, cfg_d = _build_model(DECAY_CFG, seed=2025)
    model_u, cfg_u = _build_model(UNIFORM_CFG, seed=2025)

    names_h = [(n, tuple(p.shape), p.requires_grad)
               for n, p in model_h.named_parameters()]
    names_d = [(n, tuple(p.shape), p.requires_grad)
               for n, p in model_d.named_parameters()]
    names_u = [(n, tuple(p.shape), p.requires_grad)
               for n, p in model_u.named_parameters()]
    record('B1_B3_same_seed_architecture_and_param_names',
           names_h == names_d == names_u
           and sum(p.numel() for p in model_h.parameters()) == 23927991,
           {'n_named': len(names_h),
            'trainable': int(sum(p.numel() for p in model_h.parameters()
                                 if p.requires_grad))})

    opt_h = get_optimizer(cfg_h, model_h)
    opt_d = get_optimizer(cfg_d, model_d)
    opt_u = get_optimizer(cfg_u, model_u)

    def coverage(model, optimizer):
        seen = []
        for group in optimizer.param_groups:
            seen.extend(id(p) for p in group['params'])
        trainable = [p for p in model.parameters() if p.requires_grad]
        return (len(seen) == len(set(seen))
                and set(seen) == set(id(p) for p in trainable)
                and all(p.requires_grad for p in trainable))

    record('B4_no_missing_or_duplicate_params',
           coverage(model_d, opt_d) and coverage(model_u, opt_u),
           {'decay_groups': len(opt_d.param_groups),
            'uniform_groups': len(opt_u.param_groups)})

    decay_scales = {g['group_name']: float(g['lr_scale'])
                    for g in opt_d.param_groups}
    scale_ok = all(
        abs(decay_scales[name] - expected) <= 1e-15
        for name, expected in EXPECTED_DECAY_SCALES.items())
    record('B5_layer_decay_block_scales', scale_ok, decay_scales)

    depth_ok = all(abs(decay_scales['depth_proj_{:02d}'.format(i)] - 1.0) <= 0
                   for i in range(1, 13))
    uniform_depth_ok = all(
        abs(float(g['lr_scale']) - 1.0) <= 0
        for g in opt_u.param_groups
        if str(g['group_name']).startswith('depth_proj_'))
    record('B6_all_depth_projections_scale_one',
           depth_ok and uniform_depth_ok,
           {'decay_depth': {k: v for k, v in decay_scales.items()
                            if k.startswith('depth_proj_')}})

    record('B7_all_params_require_grad',
           all(p.requires_grad for p in model_h.parameters())
           and all(p.requires_grad for p in model_d.parameters())
           and all(p.requires_grad for p in model_u.parameters()),
           {'h': True, 'decay': True, 'uniform': True})

    record('B8_default_h_optimizer_single_group',
           len(opt_h.param_groups) == 1
           and 'lr_scale' not in opt_h.param_groups[0]
           and abs(float(opt_h.param_groups[0]['lr']) - 1e-3) <= 0
           and abs(float(opt_h.param_groups[0]['weight_decay']) - 1e-4) <= 0,
           {'n_groups': len(opt_h.param_groups),
            'keys': sorted(opt_h.param_groups[0].keys())})

    names_d = [g['group_name'] for g in opt_d.param_groups]
    names_u = [g['group_name'] for g in opt_u.param_groups]
    n_d = [sum(p.numel() for p in g['params']) for g in opt_d.param_groups]
    n_u = [sum(p.numel() for p in g['params']) for g in opt_u.param_groups]
    record('B9_shared_group_topology',
           names_d == names_u and n_d == n_u,
           {'names': names_d, 'counts': n_d})

    uniform_scales = {g['group_name']: float(g['lr_scale'])
                      for g in opt_u.param_groups}
    uniform_ok = True
    for name, scale in uniform_scales.items():
        if name in ('heatmap_head', 'geom_dir_head') or name.startswith(
                'depth_proj_'):
            uniform_ok = uniform_ok and abs(scale - 1.0) <= 0
        else:
            uniform_ok = uniform_ok and abs(scale - UNIFORM_SCALE) <= 1e-15
    record('B10_uniform_backbone_scale', uniform_ok, uniform_scales)

    peak_table = []
    for group in opt_d.param_groups:
        peak_table.append({
            'group_name': group['group_name'],
            'n_trainable': int(sum(p.numel() for p in group['params'])),
            'lr_scale': float(group['lr_scale']),
            'peak_lr': 1e-3 * float(group['lr_scale']),
            'weight_decay': float(group['weight_decay']),
        })
    results['layer_decay_groups'] = peak_table
    results['uniform_groups'] = [
        {
            'group_name': g['group_name'],
            'n_trainable': int(sum(p.numel() for p in g['params'])),
            'lr_scale': float(g['lr_scale']),
            'peak_lr': 1e-3 * float(g['lr_scale']),
            'weight_decay': float(g['weight_decay']),
        }
        for g in opt_u.param_groups
    ]
    results['models'] = {
        'h': model_h, 'decay': model_d, 'uniform': model_u,
        'cfg_h': cfg_h, 'cfg_d': cfg_d, 'cfg_u': cfg_u,
        'opt_h': opt_h, 'opt_d': opt_d, 'opt_u': opt_u,
    }


def check_schedule(record, results):
    cfg_d = results['models']['cfg_d']
    cfg_u = results['models']['cfg_u']
    cfg_h = results['models']['cfg_h']
    opt_d = get_optimizer(cfg_d, results['models']['decay'])
    opt_u = get_optimizer(cfg_u, results['models']['uniform'])
    opt_h = get_optimizer(cfg_h, results['models']['h'])

    hist_d = _simulate_epoch_lrs(opt_d, cfg_d)
    hist_u = _simulate_epoch_lrs(opt_u, cfg_u)
    hist_h = []
    for epoch in range(int(cfg_h.TRAIN.END_EPOCH)):
        _legacy_adjust(opt_h, epoch, cfg_h)
        for idx in range(WARMUP_ITERS):
            _legacy_warmup(opt_h, cfg_h, epoch, idx, WARMUP_ITERS)
            hist_h.append(float(opt_h.param_groups[0]['lr']))

    def pick(history, epoch, idx):
        for row in history:
            if row['epoch'] == epoch and row['idx'] == idx:
                return row
        raise KeyError((epoch, idx))

    probes = [
        ('warmup_first', 0, 0),
        ('warmup_mid', 0, WARMUP_ITERS // 2),
        ('warmup_last', 0, WARMUP_ITERS - 1),
        ('first_cosine', 1, 0),
        ('epoch_5', 4, 0),
        ('epoch_15', 14, 0),
        ('epoch_30', 29, 0),
    ]
    probe_ok = True
    probe_detail = {}
    for label, epoch, idx in probes:
        expected_base = _expected_base_at(epoch, idx, cfg_d)
        row_d = pick(hist_d, epoch, idx)
        row_u = pick(hist_u, epoch, idx)
        local_ok = abs(row_d['base_lr'] - expected_base) <= 1e-15
        for group in row_d['groups']:
            local_ok = local_ok and abs(
                group['lr'] - expected_base * group['scale']) <= 1e-15
        for group in row_u['groups']:
            local_ok = local_ok and abs(
                group['lr'] - expected_base * group['scale']) <= 1e-15
        probe_ok = probe_ok and local_ok
        probe_detail[label] = {
            'expected_base': expected_base,
            'decay_base': row_d['base_lr'],
            'decay_block01': next(g['lr'] for g in row_d['groups']
                                  if g['name'] == 'block_01'),
            'uniform_block01': next(g['lr'] for g in row_u['groups']
                                    if g['name'] == 'block_01'),
        }
    record('C1_schedule_group_lr_equals_base_times_scale', probe_ok, probe_detail)

    # Re-applying the same base lr must not square the scale.
    apply_base_lr(opt_d, 1e-3)
    first = [float(g['lr']) for g in opt_d.param_groups]
    apply_base_lr(opt_d, 1e-3)
    second = [float(g['lr']) for g in opt_d.param_groups]
    record('C2_no_repeated_scale_multiply', first == second,
           {'first_block01': first[3], 'second_block01': second[3]})

    last_warm = pick(hist_d, 0, WARMUP_ITERS - 1)
    first_cos = pick(hist_d, 1, 0)
    record('C3_warmup_boundary_no_jump',
           abs(last_warm['base_lr'] - first_cos['base_lr']) <= 1e-15
           and all(abs(a['lr'] - b['lr']) <= 1e-15
                   for a, b in zip(last_warm['groups'], first_cos['groups'])),
           {'warmup_last_base': last_warm['base_lr'],
            'cosine_first_base': first_cos['base_lr']})

    mean_ok = True
    mean_detail = {}
    for label, epoch, idx in probes:
        row_d = pick(hist_d, epoch, idx)
        row_u = pick(hist_u, epoch, idx)
        block_lrs = [g['lr'] for g in row_d['groups']
                     if str(g['name']).startswith('block_')]
        mean_lr = sum(block_lrs) / float(len(block_lrs))
        uniform_block = next(g['lr'] for g in row_u['groups']
                             if g['name'] == 'block_01')
        local_ok = abs(mean_lr - uniform_block) <= 1e-15
        mean_ok = mean_ok and local_ok
        mean_detail[label] = {
            'decay_block_mean': mean_lr,
            'uniform_block': uniform_block,
        }
    record('C4_layer_decay_block_mean_equals_uniform_block_lr',
           mean_ok, mean_detail)

    off_match = True
    hist_h_new = []
    opt_h2 = get_optimizer(cfg_h, results['models']['h'])
    for epoch in range(int(cfg_h.TRAIN.END_EPOCH)):
        adjust_learning_rate(opt_h2, epoch, cfg_h)
        warmup_iters = int(cfg_h.TRAIN.WARMUP_EPOCHS) * WARMUP_ITERS
        for idx in range(WARMUP_ITERS):
            if epoch * WARMUP_ITERS + idx < warmup_iters:
                factor = (epoch * WARMUP_ITERS + idx + 1) / warmup_iters
                opt_h2.param_groups[0]['lr'] = cfg_h.TRAIN.LR * factor
            hist_h_new.append(float(opt_h2.param_groups[0]['lr']))
    off_match = hist_h == hist_h_new
    record('C5_off_schedule_matches_legacy_curve', off_match,
           {'n': len(hist_h), 'first': hist_h[0], 'last': hist_h[-1]})
    results['schedule_probes'] = probe_detail


def check_optimizer_numeric(record, results):
    torch.manual_seed(0)
    p1 = torch.nn.Parameter(torch.tensor([0.3, -0.2, 0.5]))
    p2 = torch.nn.Parameter(torch.tensor([1.0, -1.5]))
    g1 = torch.tensor([0.05, -0.01, 0.02])
    g2 = torch.tensor([-0.03, 0.04])
    groups = [
        {'params': [p1], 'lr': 1e-3 * 0.3, 'weight_decay': 1e-4,
         'group_name': 'shallow', 'lr_scale': 0.3},
        {'params': [p2], 'lr': 1e-3, 'weight_decay': 1e-4,
         'group_name': 'head', 'lr_scale': 1.0},
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-4)
    p1.grad = g1.clone()
    p2.grad = g2.clone()
    before1 = p1.detach().clone()
    before2 = p2.detach().clone()
    opt.step()
    ref_state1, ref_state2 = {}, {}
    ref1 = _adamw_reference_step(
        before1.clone(), g1, ref_state1, 1e-3 * 0.3, 0.9, 0.999, 1e-4, 1e-4)
    ref2 = _adamw_reference_step(
        before2.clone(), g2, ref_state2, 1e-3, 0.9, 0.999, 1e-4, 1e-4)
    record('D1_grouped_adamw_matches_reference',
           torch.allclose(p1.detach(), ref1, atol=1e-7, rtol=1e-6)
           and torch.allclose(p2.detach(), ref2, atol=1e-7, rtol=1e-6),
           {'p1_max': float((p1.detach() - ref1).abs().max()),
            'p2_max': float((p2.detach() - ref2).abs().max())})

    record('D2_weight_decay_unchanged',
           all(abs(float(g['weight_decay']) - 1e-4) <= 0
               for g in results['models']['opt_d'].param_groups)
           and all(abs(float(g['weight_decay']) - 1e-4) <= 0
                   for g in results['models']['opt_u'].param_groups)
           and abs(float(results['models']['opt_h'].param_groups[0]
                         ['weight_decay']) - 1e-4) <= 0,
           {'wd': 1e-4})

    a = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    b = torch.nn.Parameter(torch.tensor([0.0, 12.0]))
    a.grad = torch.tensor([3.0, 4.0])
    b.grad = torch.tensor([0.0, 12.0])
    total_before = math.sqrt(9 + 16 + 0 + 144)
    clip_grad_norm_([a, b], 1.0)
    total_after = math.sqrt(float((a.grad ** 2).sum() + (b.grad ** 2).sum()))
    record('D3_global_grad_clip_still_global',
           abs(total_before - 13.0) <= 1e-6 and abs(total_after - 1.0) <= 1e-5,
           {'before': total_before, 'after': total_after})

    model_a, cfg_h = _build_model(H_CFG, seed=2025)
    model_b, _ = _build_model(H_CFG, seed=2025)
    opt_new = get_optimizer(cfg_h, model_a)
    opt_old = _legacy_optimizer(cfg_h, model_b)
    torch.manual_seed(7)
    x = torch.randn(2, 3, 448, 448)
    for model, opt in ((model_a, opt_new), (model_b, opt_old)):
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(x, is_train=False)
        loss = out[0].float().pow(2).mean()
        loss.backward()
        clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    max_diff = 0.0
    for pa, pb in zip(model_a.parameters(), model_b.parameters()):
        max_diff = max(max_diff, float((pa.detach() - pb.detach()).abs().max()))
    record('D4_off_path_matches_legacy_adamw_step',
           max_diff <= 1e-7, {'max_abs_diff': max_diff})


def check_resume(record, results):
    cfg_d = results['models']['cfg_d']
    cfg_u = results['models']['cfg_u']
    model_d, _ = _build_model(DECAY_CFG, seed=2025)
    opt = get_optimizer(cfg_d, model_d)
    apply_base_lr(opt, 5e-4)
    for param in model_d.parameters():
        param.grad = torch.ones_like(param) * 0.01
    opt.step()
    payload = {
        'epoch': 3,
        'state_dict': model_d.state_dict(),
        'best_state_dict': model_d.state_dict(),
        'best_score': 1.0,
        'optimizer': opt.state_dict(),
        'scaler': None,
        'backbone_lr': backbone_lr_checkpoint_metadata(cfg_d, opt),
        'backbone_init_snapshot': None,
    }
    tmp_dir = os.path.join(OUT_DIR, 'resume_tmp')
    os.makedirs(tmp_dir, exist_ok=True)
    ckpt = os.path.join(tmp_dir, 'checkpoint.pth.tar')
    torch.save(payload, ckpt)

    model_r, _ = _build_model(DECAY_CFG, seed=2025)
    opt_r = get_optimizer(cfg_d, model_r)
    load_checkpoint(ckpt, model_r, opt_r, None, cfg=cfg_d)
    names = [g.get('group_name') for g in opt_r.param_groups]
    scales = [float(g.get('lr_scale')) for g in opt_r.param_groups]
    saved_groups = payload['optimizer']['param_groups']
    order_ok = names == [g.get('group_name') for g in saved_groups]
    scale_ok = scales == [float(g.get('lr_scale')) for g in saved_groups]
    moment_ok = True
    step_ok = True
    live_state = opt_r.state_dict()['state']
    saved_state = payload['optimizer']['state']
    if set(live_state) != set(saved_state):
        moment_ok = False
    else:
        for key in saved_state:
            for field in ('exp_avg', 'exp_avg_sq'):
                if not torch.equal(live_state[key][field].cpu(),
                                   saved_state[key][field].cpu()):
                    moment_ok = False
            if int(live_state[key]['step']) != int(saved_state[key]['step']):
                step_ok = False
    record('E1_resume_restores_groups_scales_moments_step',
           order_ok and scale_ok and moment_ok and step_ok,
           {'n_groups': len(names), 'order_ok': order_ok,
            'scale_ok': scale_ok, 'moment_ok': moment_ok, 'step_ok': step_ok})

    adjust_learning_rate(opt, 4, cfg_d)
    adjust_learning_rate(opt_r, 4, cfg_d)
    curve_ok = all(
        abs(float(a['lr']) - float(b['lr'])) <= 0
        for a, b in zip(opt.param_groups, opt_r.param_groups))
    record('E2_resume_lr_curve_matches', curve_ok,
           {'epoch5_block01': float(opt_r.param_groups[3]['lr'])})

    for model, optimizer in ((model_d, opt), (model_r, opt_r)):
        optimizer.zero_grad(set_to_none=True)
        for param in model.parameters():
            param.grad = torch.ones_like(param) * 0.02
        optimizer.step()
    update_diff = 0.0
    for pa, pb in zip(model_d.parameters(), model_r.parameters()):
        update_diff = max(
            update_diff, float((pa.detach() - pb.detach()).abs().max()))
    record('E3_resume_next_update_matches', update_diff <= 1e-7,
           {'max_abs_diff': update_diff})

    mismatch = []
    model_u, _ = _build_model(UNIFORM_CFG, seed=2025)
    opt_u = get_optimizer(cfg_u, model_u)
    rejected = False
    err = None
    try:
        validate_resume_optimizer(payload, cfg_u, opt_u)
    except Exception as exc:  # noqa: BLE001
        rejected = True
        err = str(exc)
    mismatch.append({'case': 'decay_ckpt_into_uniform',
                     'rejected': rejected, 'error': err})

    model_h, cfg_h = _build_model(H_CFG, seed=2025)
    opt_h = get_optimizer(cfg_h, model_h)
    h_payload = {
        'optimizer': opt_h.state_dict(),
        'backbone_lr': backbone_lr_checkpoint_metadata(cfg_h, opt_h),
    }
    rejected_h = False
    err_h = None
    try:
        validate_resume_optimizer(h_payload, cfg_d, opt_r)
    except Exception as exc:  # noqa: BLE001
        rejected_h = True
        err_h = str(exc)
    mismatch.append({'case': 'off_ckpt_into_layer_decay',
                     'rejected': rejected_h, 'error': err_h})

    tampered = copy.deepcopy(payload)
    tampered['backbone_lr']['groups'][0]['lr_scale'] = 0.5
    tampered['optimizer']['param_groups'][0]['lr_scale'] = 0.5
    rejected_s = False
    err_s = None
    try:
        validate_resume_optimizer(tampered, cfg_d, opt_r)
    except Exception as exc:  # noqa: BLE001
        rejected_s = True
        err_s = str(exc)
    mismatch.append({'case': 'tampered_lr_scale',
                     'rejected': rejected_s, 'error': err_s})
    record('E4_mismatched_resume_is_rejected',
           rejected and rejected_h and rejected_s, mismatch)

    snap = capture_backbone_init_snapshot(model_d)
    with torch.no_grad():
        next(model_d.backbone.model.patch_embed.parameters()).add_(0.01)
    drifts = compute_backbone_drift(model_d, snap)
    record('E5_drift_observe_only_nonzero_after_manual_change',
           drifts['patch_embed'] > 0.0
           and all(math.isfinite(v) for v in drifts.values()),
           {'patch_embed': drifts['patch_embed'],
            'block_01': drifts['block_01']})


def check_inference(record, results):
    model_h, cfg_h = _build_model(H_CFG, seed=2025)
    model_d, cfg_d = _build_model(DECAY_CFG, seed=2025)
    model_u, cfg_u = _build_model(UNIFORM_CFG, seed=2025)
    state = model_h.state_dict()
    model_d.load_state_dict(state, strict=True)
    model_u.load_state_dict(state, strict=True)
    counts = {
        'h': parameter_counts(model_h),
        'decay': parameter_counts(model_d),
        'uniform': parameter_counts(model_u),
    }
    record('F1_training_and_inference_params',
           counts['h']['params_training_total'] == 23927991
           and counts['h']['params_inference_total'] == 22725003
           and counts['decay']['params_training_total'] == 23927991
           and counts['decay']['params_inference_total'] == 22725003
           and counts['uniform']['params_training_total'] == 23927991
           and counts['uniform']['params_inference_total'] == 22725003,
           {k: {'train': v['params_training_total'],
                'infer': v['params_inference_total']}
            for k, v in counts.items()})

    flops = {}
    for name, model, c in (('h', model_h, cfg_h),
                           ('decay', model_d, cfg_d),
                           ('uniform', model_u, cfg_u)):
        model.eval()
        flops[name] = count_flops(model, c, torch.device('cpu'),
                                  input_size=(448, 448))
    record('F2_inference_flops',
           flops['h'] == 48070150144
           and flops['decay'] == flops['h']
           and flops['uniform'] == flops['h'],
           flops)

    torch.manual_seed(11)
    x = torch.randn(1, 3, 448, 448)
    outs = []
    for model in (model_h, model_d, model_u):
        model.eval()
        with torch.no_grad():
            outs.append(model(x, is_train=False)[0].detach().cpu())
    same = (torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2]))
    record('F3_eval_outputs_identical',
           same,
           {'max_abs_decay': float((outs[0] - outs[1]).abs().max()),
            'max_abs_uniform': float((outs[0] - outs[2]).abs().max())})
    results['cost'] = {
        'params_training_total': counts['h']['params_training_total'],
        'params_inference_total': counts['h']['params_inference_total'],
        'flops': flops['h'],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=OUT_DIR)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    results = {'ok': True, 'checks': {}}
    record = _record_factory(results)
    check_config(record, results)
    check_groups(record, results)
    check_schedule(record, results)
    check_optimizer_numeric(record, results)
    check_resume(record, results)
    check_inference(record, results)

    serializable = {
        'ok': results['ok'],
        'checks': results['checks'],
        'configs': results.get('configs'),
        'layer_decay_groups': results.get('layer_decay_groups'),
        'uniform_groups': results.get('uniform_groups'),
        'schedule_probes': results.get('schedule_probes'),
        'cost': results.get('cost'),
    }
    out_json = os.path.join(args.out, 'summary.json')
    with open(out_json, 'w') as handle:
        json.dump(serializable, handle, indent=2, default=str)
    print('Wrote', out_json)
    print('ALL_PASS' if results['ok'] else 'HAS_FAILURES')
    return 0 if results['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
