"""No-training verification for MiDGeom-M (mean/delta) and MiDGeom-N (grad proj).

Uses only synthetic tensors and repository config/asset files; never reads
/opt/data/private/SPEED+ images, masks, style or label files, and never runs
training or official tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import copy
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

import _init_paths
from config import cfg, update_config
from nets import build_spnv2
from nets.heads.geom_direction import GeomDirectionHead
from engine.grad_projection import (
    apply_grad_projection,
    build_grad_groups,
    finalize_grad_projection_stats,
    make_grad_projection_accumulator,
    project_group,
)
from engine import trainer as trainer_module
from utils.cost import parameter_counts

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))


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


def build_model(path, seed=2025, pretrained=False):
    c = load_cfg(path)
    c.defrost()
    if not pretrained:
        c.MODEL.BACKBONE.PRETRAINED = None
    c.freeze()
    torch.manual_seed(seed)
    np.random.seed(seed)
    return build_spnv2(c), c


def _tiny_head(mode, num_layers=12, seed=7, in_channels=4):
    torch.manual_seed(seed)
    return GeomDirectionHead(
        in_channels, 2, mid_channels=8, feature_index=1,
        loss_name='geom_dir_mse', supervision_mode=mode,
        block_indices=list(range(num_layers)), seed=123)


def _targets(batch, height, width, seed=123):
    g = torch.Generator(device='cpu')
    g.manual_seed(seed)
    hm = torch.rand(batch, 11, height, width, generator=g)
    d = torch.randn(batch, 11, 3, generator=g)
    d = d / d.norm(dim=-1, keepdim=True)
    return hm, d


class _ParamHolder(nn.Module):
    def __init__(self, *shapes):
        super(_ParamHolder, self).__init__()
        for i, shape in enumerate(shapes):
            self.register_parameter(f'w{i}', nn.Parameter(torch.randn(*shape) * 0.1))


class _FakeBlock(nn.Module):
    def __init__(self):
        super(_FakeBlock, self).__init__()
        self.p1 = nn.Parameter(torch.tensor(0.2))
        self.p2 = nn.Parameter(torch.tensor(-0.1))


class _FakeBackboneInner(nn.Module):
    def __init__(self):
        super(_FakeBackboneInner, self).__init__()
        self.patch_embed = _ParamHolder((1,))
        self.blocks = nn.ModuleList([_FakeBlock() for _ in range(12)])
        self.norm = _ParamHolder((1,))


class _FakeBackbone(nn.Module):
    def __init__(self):
        super(_FakeBackbone, self).__init__()
        self.model = _FakeBackboneInner()


class _FakeSPNv2(nn.Module):
    """Tiny module with the ownership layout and forward terms of MiDGeom-N."""

    def __init__(self):
        super(_FakeSPNv2, self).__init__()
        self.backbone = _FakeBackbone()
        self.neck = nn.Identity()
        self.heads = nn.ModuleList([_ParamHolder((1,)), _ParamHolder((1,), (1,))])
        self.head_names = ['heatmap', 'geom_dir']
        self.grad_projection = True
        self.last_grad_terms = None
        self.last_terms = None
        self.last_distill_terms = None
        self.consistency = None

    def forward(self, images, is_train=False, gpu=None, **targets):
        x = self.backbone.model.patch_embed.w0 * images.float().mean()
        for block in self.backbone.model.blocks:
            x = torch.tanh(x + block.p1 * 0.3) + block.p2 * 0.1
        main_pred = x * self.backbone.model.norm.w0 * self.heads[0].w0
        main_term = (main_pred - 1.0).square().mean()
        geom_pred = x * self.heads[1].w0 + self.heads[1].w1
        geo_loss = (geom_pred + 1.0).square().mean()
        aux_term = 0.1 * geo_loss
        loss = main_term + aux_term
        self.last_grad_terms = {'main': main_term, 'aux': aux_term}
        self.last_terms = None
        self.last_distill_terms = None
        items = {'hmap': main_term.detach(), 'geom_dir': geo_loss.detach()}
        return loss, items


class _ListLoader:
    def __init__(self, batch):
        self.batch = batch

    def __len__(self):
        return 1

    def __iter__(self):
        yield self.batch


class _CountingAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        super(_CountingAdamW, self).__init__(*args, **kwargs)
        self.step_calls = 0

    def step(self, *args, **kwargs):
        self.step_calls += 1
        return super(_CountingAdamW, self).step(*args, **kwargs)


def _run_trainer_probe(grad_projection):
    c = load_cfg('configs/active/zznet-S-midgeom-n.yaml')
    c.defrost()
    c.MIDDLE_SUPERVISION.GRAD_PROJECTION = bool(grad_projection)
    c.FP16 = False
    c.CUDA = False
    c.TRAIN.WARMUP_EPOCHS = 0
    c.TRAIN.SCHEDULER = 'step'
    c.TRAIN.END_EPOCH = 1
    c.TRAIN.VERBOSE = False
    c.CONSISTENCY.ENABLE = False
    c.DISTILL.ENABLE = False
    c.freeze()

    model = _FakeSPNv2()
    model.grad_projection = bool(grad_projection)
    optimizer = _CountingAdamW(model.parameters(), lr=1e-3)

    clip_calls = {'n': 0}
    orig_clip = trainer_module.clip_grad_norm_

    def _clip(*args, **kwargs):
        clip_calls['n'] += 1
        return orig_clip(*args, **kwargs)

    backward_calls = {'n': 0}
    orig_backward = torch.Tensor.backward

    def _backward(self, *args, **kwargs):
        backward_calls['n'] += 1
        return orig_backward(self, *args, **kwargs)

    proj_calls = {'n': 0}
    orig_apply = trainer_module.apply_grad_projection

    def _apply(*args, **kwargs):
        proj_calls['n'] += 1
        return orig_apply(*args, **kwargs)

    trainer_module.clip_grad_norm_ = _clip
    trainer_module.apply_grad_projection = _apply
    torch.Tensor.backward = _backward
    try:
        images = torch.randn(2, 3, 4, 4)
        loader = _ListLoader((images, {}))
        stats, _ = trainer_module.do_train(
            0, c, model, loader, optimizer,
            device=torch.device('cpu'), scaler=None, rank=0)
        grads_present = sum(1 for p in model.parameters() if p.grad is not None)
        grads_finite = all(bool(torch.isfinite(p.grad).all())
                           for p in model.parameters() if p.grad is not None)
        terms_cleared = model.last_grad_terms is None
    finally:
        trainer_module.clip_grad_norm_ = orig_clip
        trainer_module.apply_grad_projection = orig_apply
        torch.Tensor.backward = orig_backward
    return {
        'step_calls': optimizer.step_calls,
        'clip_calls': clip_calls['n'],
        'backward_calls': backward_calls['n'],
        'projection_calls': proj_calls['n'],
        'grads_present': grads_present,
        'grads_finite': grads_finite,
        'terms_cleared': terms_cleared,
        'stats': stats,
    }


def build_checks():
    results = {'checks': {}, 'tolerances': {}}
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)

    paths = {
        'H': 'configs/active/zznet-S-midgeom-h.yaml',
        'M': 'configs/active/zznet-S-midgeom-m.yaml',
        'N': 'configs/active/zznet-S-midgeom-n.yaml',
        'F': 'configs/active/zznet-S-midgeom-f.yaml',
        'G': 'configs/active/zznet-S-midgeom-g.yaml',
        'I': 'configs/active/zznet-S-midgeom-i.yaml',
        'B': 'configs/active/zznet-S-midgeom-camera.yaml',
        'base': 'configs/active/zznet-S-baseline.yaml',
    }
    conf = {k: load_cfg(p) for k, p in paths.items()}
    flat = {k: flatten_cfg(v) for k, v in conf.items()}

    # ------------------------------------------------------------------
    # 1. Config fairness and validation
    # ------------------------------------------------------------------
    diff_mh = sorted(k for k in set(flat['M']) | set(flat['H'])
                     if flat['M'].get(k) != flat['H'].get(k))
    diff_nh = sorted(k for k in set(flat['N']) | set(flat['H'])
                     if flat['N'].get(k) != flat['H'].get(k))
    compat = all(
        conf[k].MIDDLE_SUPERVISION.GRAD_PROJECTION is False
        and conf[k].MIDDLE_SUPERVISION.MODE == expected
        for k, expected in (
            ('B', 'single'), ('F', 'balanced'), ('G', 'learnable_fusion'),
            ('H', 'multi_layer_projection'), ('I', 'deepest_projection'))
    ) and conf['base'].MIDDLE_SUPERVISION.ENABLE is False
    rejected = {}
    for label, base_path, opts in (
            ('unknown_mode', paths['M'],
             ['MIDDLE_SUPERVISION.MODE', 'average']),
            ('mean_delta_wrong_len', paths['M'],
             ['MIDDLE_SUPERVISION.BLOCK_INDICES', '[0, 1]']),
            ('gradproj_off_mode', paths['M'],
             ['MIDDLE_SUPERVISION.GRAD_PROJECTION', 'True']),
            ('gradproj_f_balanced', paths['F'],
             ['MIDDLE_SUPERVISION.GRAD_PROJECTION', 'True']),
            ('gradproj_wrong_factors', paths['N'],
             ['MODEL.HEAD.LOSS_FACTORS', '[1.0, 0.2]']),
            ('gradproj_ddp', paths['N'],
             ['DIST.MULTIPROCESSING_DISTRIBUTED', 'True']),
            ('mean_delta_requires_12', paths['M'],
             ['MIDDLE_SUPERVISION.BLOCK_INDICES', '[0, 1, 2]'])):
        try:
            load_cfg(base_path, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    record('config_M_N_fair_and_historical_configs_unchanged',
           diff_mh == ['EXP_NAME', 'MIDDLE_SUPERVISION.MODE']
           and diff_nh == ['EXP_NAME', 'MIDDLE_SUPERVISION.GRAD_PROJECTION']
           and conf['M'].MIDDLE_SUPERVISION.MODE == 'mean_delta_projection'
           and conf['N'].MIDDLE_SUPERVISION.MODE == 'multi_layer_projection'
           and conf['N'].MIDDLE_SUPERVISION.GRAD_PROJECTION is True
           and conf['M'].MIDDLE_SUPERVISION.GRAD_PROJECTION is False
           and compat and all(rejected.values()),
           {'M_vs_H_diff': diff_mh, 'N_vs_H_diff': diff_nh,
            'historical_configs_ok': compat, 'rejected': rejected})

    # ------------------------------------------------------------------
    # 2. M decomposition dimensions, formula, FP32 and reconstruction
    # ------------------------------------------------------------------
    head_m = _tiny_head('mean_delta_projection', in_channels=384)
    torch.manual_seed(101)
    layers_fp32 = [torch.randn(2, 384, 2, 2) * (0.3 + 0.2 * i) for i in range(12)]
    dummy = torch.zeros(2, 384, 2, 2)
    parsed = head_m._layer_features([dummy] + layers_fp32)
    inputs_m = head_m._mean_delta_inputs(parsed)
    expected_avg = torch.stack(layers_fp32, dim=0).mean(dim=0)
    dims_ok = (len(inputs_m) == 12
               and all(tuple(x.shape) == (2, 384, 2, 2) for x in inputs_m)
               and all(x.dtype == torch.float32 for x in inputs_m)
               and torch.allclose(inputs_m[0], expected_avg, atol=1e-6))
    diffs_ok = all(
        torch.allclose(inputs_m[i], layers_fp32[i] - layers_fp32[i - 1],
                       atol=1e-6)
        for i in range(1, 12))
    # FP32 even when the block outputs arrive in BF16
    layers_bf16 = [x.bfloat16() for x in layers_fp32]
    inputs_bf16 = head_m._mean_delta_inputs(layers_bf16)
    fp32_ok = all(x.dtype == torch.float32 for x in inputs_bf16)
    # Reconstruction of all 12 original features from avg + 11 deltas.
    avg = inputs_m[0]
    delta = inputs_m[1:]
    weight_sum = torch.zeros_like(avg)
    for idx in range(1, 12):
        weight_sum = weight_sum + float(12 - idx) * delta[idx - 1]
    recon = [avg - weight_sum / 12.0]
    for idx in range(1, 12):
        recon.append(recon[-1] + delta[idx - 1])
    recon_err = max(float((a - b).abs().max()) for a, b in zip(recon, layers_fp32))
    record('M_mean_and_11_delta_dimensions_formula_fp32_and_reconstruction',
           dims_ok and diffs_ok and fp32_ok and recon_err < 1e-5,
           {'num_inputs': len(inputs_m),
            'shapes': [list(x.shape) for x in inputs_m],
            'fp32_with_bf16_input': fp32_ok,
            'max_reconstruction_abs_err': recon_err})

    # ------------------------------------------------------------------
    # 3. M gradient propagation through all 12 inputs (both diff ends)
    # ------------------------------------------------------------------
    head_mg = _tiny_head('mean_delta_projection', seed=11, in_channels=384)
    layers_g = [torch.randn(2, 384, 2, 2, requires_grad=True) for _ in range(12)]
    pred = head_mg.decode([torch.zeros(2, 384, 2, 2)] + layers_g)
    hm_g = torch.rand(pred.shape[0], 2, pred.shape[2], pred.shape[3])
    dir_g = torch.randn(2, 2, 3)
    dir_g = dir_g / dir_g.norm(dim=-1, keepdim=True)
    loss_g = head_mg.loss(pred, hm_g, dir_g)
    loss_g.backward()
    layer_grad_info = []
    grad_ok = True
    for idx, layer in enumerate(layers_g):
        grad = layer.grad
        info = None if grad is None else {
            'finite': bool(torch.isfinite(grad).all()),
            'max_abs': float(grad.abs().max()),
        }
        layer_grad_info.append(info)
        if (grad is None or not info['finite'] or float(grad.abs().max()) <= 0):
            grad_ok = False
    proj_grads_ok = all(
        module.proj.weight.grad is not None
        and bool(torch.isfinite(module.proj.weight.grad).all())
        and float(module.proj.weight.grad.abs().max()) > 0
        for module in head_mg.depth_projections)
    record('M_gradients_propagate_to_all_layers_and_projections',
           grad_ok and proj_grads_ok,
           {'layers': layer_grad_info,
            'all_projection_weight_grads_nonzero': proj_grads_ok})

    # ------------------------------------------------------------------
    # 4. M 12 independent projection modules and parameter count
    # ------------------------------------------------------------------
    modules = list(head_m.depth_projections)
    weights = [m.proj.weight for m in modules]
    distinct = (len(modules) == 12
                and len({id(w) for w in weights}) == 12
                and len({w.data_ptr() for w in weights}) == 12
                and all(w.shape == (32, 384, 1, 1) for w in weights))
    indep_ok = True
    probe_x = torch.randn(1, 384, 2, 2)
    torch.manual_seed(303)
    mod_a = copy.deepcopy(modules[0])
    mod_b = copy.deepcopy(modules[1])
    out_b_before = mod_b(probe_x).detach().clone()
    with torch.no_grad():
        mod_a.proj.weight.zero_()
    out_b_after = mod_b(probe_x).detach().clone()
    indep_ok = distinct and torch.equal(out_b_before, out_b_after)
    tiny_proj_params = sum(p.numel() for m in modules for p in m.parameters())
    record('M_twelve_independent_projection_modules',
           indep_ok and tiny_proj_params == 12 * 384 * 32,
           {'distinct_modules_and_storage': distinct,
            'modifying_one_leaves_other_output_unchanged': bool(
                torch.equal(out_b_before, out_b_after)),
            'tiny_projection_params': tiny_proj_params,
            'expected_in_channels384_params': 12 * 384 * 32})

    # ------------------------------------------------------------------
    # 5. Full M / N / H models: params, head equality, routing and eval
    # ------------------------------------------------------------------
    model_h, cfg_h = build_model(paths['H'], seed=2025)
    model_m, cfg_m = build_model(paths['M'], seed=2025)
    model_n, cfg_n = build_model(paths['N'], seed=2025)
    model_base, cfg_base = build_model(paths['base'], seed=2025)
    model_v19, cfg_v19 = build_model(
        'configs/active/zznet-S-d2b-surface-exposure.yaml', seed=2025)

    counts = {
        'H': parameter_counts(model_h),
        'M': parameter_counts(model_m),
        'N': parameter_counts(model_n),
        'base': parameter_counts(model_base),
    }
    key_m = list(model_m.state_dict().keys())
    key_h = list(model_h.state_dict().keys())
    key_n = list(model_n.state_dict().keys())
    shape_m = {k: tuple(v.shape) for k, v in model_m.state_dict().items()}
    shape_h = {k: tuple(v.shape) for k, v in model_h.state_dict().items()}
    head_m_params = sum(p.numel() for p in model_m.heads[1].parameters())
    head_h_params = sum(p.numel() for p in model_h.heads[1].parameters())
    proj_params_m = sum(p.numel() for p in model_m.heads[1].depth_projections.parameters())
    record('M_N_training_params_unchanged_vs_H_no_new_params',
           counts['M']['params_training_total'] == 23927991
           and counts['N']['params_training_total'] == 23927991
           and counts['H']['params_training_total'] == 23927991
           and counts['M']['params_inference_total'] == 22725003
           and counts['N']['params_inference_total'] == 22725003
           and head_m_params == head_h_params == 1202988
           and proj_params_m == 147456
           and key_m == key_h == key_n and shape_m == shape_h,
           {'training_total': {k: counts[k]['params_training_total']
                               for k in ('H', 'M', 'N')},
            'inference_total': {k: counts[k]['params_inference_total']
                                for k in ('H', 'M', 'N')},
            'head_params_M': head_m_params,
            'projection_params_M': proj_params_m,
            'state_dict_keys_equal': key_m == key_h == key_n})

    # M training forward emits connected total = main + 0.1*aux and all
    # projection modules receive gradients in a real 448-frame-style path.
    x_small = torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(123))
    hm_small, dir_small = _targets(1, 16, 16, seed=6)
    model_m.train()
    total_m, items_m = model_m(x_small, is_train=True, gpu=torch.device('cpu'),
                               heatmap=hm_small, direction=dir_small)
    expected_m = float(items_m['hmap']) + 0.1 * float(items_m['geom_dir'])
    total_m_value = float(total_m.detach())
    total_m_ok = (bool(torch.isfinite(total_m.detach()))
                  and abs(total_m_value - expected_m) <= 1e-4 * max(1.0, abs(expected_m))
                  and {'hmap', 'geom_dir', 'geom_pos', 'geom_ori'} <= set(items_m))
    del total_m
    model_m.zero_grad(set_to_none=True)
    # Aux-only backward on real 12-block M captures all 12 block gradients.
    model_m_feats = model_m.neck(model_m.backbone(x_small))
    aux_m = model_m.heads[1].loss(
        model_m.heads[1].decode(model_m_feats), hm_small, dir_small)
    aux_m.backward()
    m_block_grads = []
    for block in model_m.backbone.model.blocks:
        vals = [p.grad for p in block.parameters() if p.grad is not None]
        m_block_grads.append(bool(vals) and all(bool(torch.isfinite(g).all()) for g in vals))
    record('M_full_model_forward_loss_and_aux_gradient_reaches_blocks_1_12',
           total_m_ok and all(m_block_grads),
           {'total': total_m_value, 'expected': expected_m,
            'items': {k: float(v) for k, v in items_m.items()},
            'blocks_with_finite_aux_grad': sum(m_block_grads)})

    # Eval paths: hooks removed, aux head/projections never called, shared
    # weights match baseline/v1.9 output bit-for-bit.
    model_m.zero_grad(set_to_none=True)
    model_m.train()
    probe_loss = model_m(x_small, is_train=True, gpu=torch.device('cpu'),
                         heatmap=hm_small, direction=dir_small)[0]
    cache_cleared = model_m.backbone._aux_outputs == {}
    del probe_loss

    # Explicit relation of N's connected terms to detached loss_items.
    model_n.zero_grad(set_to_none=True)
    model_n.train()
    total_n, items_n = model_n(x_small, is_train=True, gpu=torch.device('cpu'),
                               heatmap=hm_small, direction=dir_small)
    terms_n = model_n.last_grad_terms
    aux_weight_ok = (terms_n is not None
                     and abs(float(terms_n['main'].detach())
                             - float(items_n['hmap']))
                     <= 1e-5 * max(1.0, abs(float(items_n['hmap'])))
                     and abs(float(terms_n['aux'].detach())
                             - 0.1 * float(items_n['geom_dir']))
                     <= 1e-5 * max(1.0, abs(0.1 * float(items_n['geom_dir']))))
    total_n_value = float(total_n.detach())
    model_n.last_grad_terms = None
    del total_n
    total_n_ok = (bool(np.isfinite(total_n_value))
                  and abs(total_n_value
                          - (float(items_n['hmap']) + 0.1 * float(items_n['geom_dir'])))
                  <= 1e-4 * max(1.0, abs(total_n_value)))

    # eval for M and N
    eval_info = {}
    eval_ok = True
    shared_sd = model_base.state_dict()
    model_base.eval()
    model_v19.eval()
    with torch.no_grad():
        out_base = model_base(x_small, is_train=False, gpu=torch.device('cpu'))[0]
        out_v19 = model_v19(x_small, is_train=False, gpu=torch.device('cpu'))[0]
    for label, model in (('M', model_m), ('N', model_n)):
        model.load_state_dict(shared_sd, strict=False)
        model.eval()
        hooks_removed = (len(model.backbone._aux_handles) == 0
                         and model.backbone._aux_handle is None)
        calls = {'geom_head': 0, 'projections': 0}
        handles = [
            model.heads[1].register_forward_hook(
                lambda m, i, o: calls.__setitem__(
                    'geom_head', calls['geom_head'] + 1)),
        ]
        if hasattr(model.heads[1], 'depth_projections'):
            handles.append(model.heads[1].depth_projections.register_forward_hook(
                lambda m, i, o: calls.__setitem__(
                    'projections', calls['projections'] + 1)))
        try:
            with torch.no_grad():
                out = model(x_small, is_train=False, gpu=torch.device('cpu'))
                backbone_out = model.backbone(x_small)
        finally:
            for h in handles:
                h.remove()
        model_m = model if label == 'M' else model_m
        model_n = model if label == 'N' else model_n
        ok_label = (hooks_removed and calls == {'geom_head': 0, 'projections': 0}
                    and len(out) == 1 and len(backbone_out) == 1
                    and bool(torch.equal(out[0], out_base))
                    and bool(torch.equal(out_base, out_v19)))
        eval_info[label] = {
            'hooks_removed': hooks_removed,
            'calls': calls,
            'model_outputs': len(out),
            'backbone_outputs': len(backbone_out),
            'output_equal_baseline': bool(torch.equal(out[0], out_base)),
            'baseline_equal_v19': bool(torch.equal(out_base, out_v19)),
        }
        eval_ok = eval_ok and ok_label
    record('M_N_eval_removes_hooks_skips_aux_and_projection_matches_baseline',
           cache_cleared and aux_weight_ok and total_n_ok and eval_ok,
           {'cache_cleared_after_train': cache_cleared,
            'N_total_loss_equals_main_plus_0p1_aux': total_n_ok,
            'N_connected_terms_match_hmap_and_0p1_geom': aux_weight_ok,
            'eval': eval_info})

    # M/N forward skip aux in eval already verified; stripped params match.
    strip_info = {}
    for label, model in (('M', model_m), ('N', model_n)):
        strip = copy.deepcopy(model)
        strip.eval()
        strip.strip_training_only_heads()
        cnt = parameter_counts(strip)
        strip_info[label] = {
            'params_inference_total': cnt['params_inference_total'],
            'params_training_only': cnt['params_training_only'],
            'keys_equal_base': list(strip.state_dict().keys()) == list(shared_sd.keys()),
        }
    record('M_N_strip_training_only_compatible_with_baseline',
           all(v['params_inference_total'] == 22725003
               and v['params_training_only'] == 0
               and v['keys_equal_base'] for v in strip_info.values()),
           strip_info)

    # ------------------------------------------------------------------
    # 6. N pure-tensor gradient projection math
    # ------------------------------------------------------------------
    torch.manual_seed(404)
    mains = [torch.randn(3, 4), torch.randn(2, 5)]
    # Construct aux so that the group inner product is negative.
    auxs = [torch.randn(3, 4), torch.randn(2, 5)]
    dot0 = sum(float((a * b).sum()) for a, b in zip(mains, auxs))
    if dot0 >= 0:
        auxs = [b - 2.0 * a for a, b in zip(mains, auxs)]
    projected, info = project_group(mains, auxs)
    gm_dot_proj = sum(float((a * p).sum()) for a, p in zip(mains, projected))
    gm_norm = sum(float((a * a).sum()) for a in mains) ** 0.5
    pa_norm = sum(float((p * p).sum()) for p in projected) ** 0.5
    conflict_ok = (bool(info['conflict'])
                   and abs(gm_dot_proj) <= 1e-5 * max(1.0, gm_norm * pa_norm))
    # Formula match
    s = sum(float((a * b).sum()) for a, b in zip(mains, auxs))
    d = sum(float((a * a).sum()) for a in mains)
    expected_proj = [b - (s / d) * a for a, b in zip(mains, auxs)]
    formula_err = max(float((p - q).abs().max())
                      for p, q in zip(projected, expected_proj))
    # Non-conflict case: keep aux gradient unchanged.
    aux_non = [0.5 * a + torch.randn(*a.shape) * 0.05
               for a in mains]
    s_non = sum(float((a * b).sum()) for a, b in zip(mains, aux_non))
    if s_non < 0:
        aux_non = [0.5 * a for a in mains]
    proj_non, info_non = project_group(mains, aux_non)
    non_conflict_ok = (not bool(info_non['conflict'])
                       and all(torch.allclose(p, a, atol=1e-7)
                               for p, a in zip(proj_non, aux_non)))
    # Zero / near-zero main gradient safe handling.
    zero_mains = [torch.zeros(2, 2)]
    zero_aux = [torch.ones(2, 2) * -3.0]
    proj_zero, info_zero = project_group(zero_mains, zero_aux)
    tiny_mains = [torch.ones(2, 2) * 1e-8]
    tiny_aux = [-torch.ones(2, 2) * 0.5]
    proj_tiny, info_tiny = project_group(tiny_mains, tiny_aux)
    zero_ok = (not bool(info_zero['conflict'])
               and torch.equal(proj_zero[0], zero_aux[0])
               and bool(torch.isfinite(info_zero['projected_aux_norm']))
               and abs(float(info_zero['projected_aux_norm']) - 6.0) < 1e-5
               and not bool(info_tiny['conflict'])
               and torch.equal(proj_tiny[0], tiny_aux[0])
               and bool(torch.isfinite(info_tiny['projected_aux_norm'])))
    results['tolerances']['conflict_projection'] = {
        'main_dot_projected_aux': gm_dot_proj,
        'main_norm': gm_norm, 'projected_aux_norm': pa_norm,
        'formula_max_abs_err': formula_err,
    }
    record('N_conflict_projection_orthogonal_and_nonconflict_unchanged',
           conflict_ok and formula_err < 1e-5 and non_conflict_ok,
           results['tolerances']['conflict_projection'])
    record('N_zero_and_tiny_main_gradient_safe',
           zero_ok,
           {'zero_main_conflict': bool(info_zero['conflict']),
            'zero_main_projected_aux_norm': float(info_zero['projected_aux_norm']),
            'tiny_main_conflict': bool(info_tiny['conflict']),
            'tiny_main_projected_equals_aux': bool(
                torch.equal(proj_tiny[0], tiny_aux[0]))})

    # ------------------------------------------------------------------
    # 7. N full-model integration: reference gradients vs projected grads
    # ------------------------------------------------------------------
    model_n_i, _ = build_model(paths['N'], seed=2025)
    model_n_i.train()
    model_n_i.zero_grad(set_to_none=True)
    total_ni, items_ni = model_n_i(x_small, is_train=True,
                                   gpu=torch.device('cpu'),
                                   heatmap=hm_small, direction=dir_small)
    terms_ni = model_n_i.last_grad_terms
    groups = build_grad_groups(model_n_i)
    acc = make_grad_projection_accumulator(groups)
    params = groups['all']
    # Independent reference gradients, keeping the graph for the production call.
    ref_main = torch.autograd.grad(
        terms_ni['main'], params, retain_graph=True, allow_unused=True,
        create_graph=False)
    ref_aux = torch.autograd.grad(
        terms_ni['aux'], params, retain_graph=True, allow_unused=True,
        create_graph=False)
    ref_main_map = {id(p): g for p, g in zip(params, ref_main)}
    ref_aux_map = {id(p): g for p, g in zip(params, ref_aux)}

    def _expected_group(group_params):
        gm = [ref_main_map[id(p)] for p in group_params
              if ref_main_map[id(p)] is not None and ref_aux_map[id(p)] is not None]
        ga = [ref_aux_map[id(p)] for p in group_params
              if ref_main_map[id(p)] is not None and ref_aux_map[id(p)] is not None]
        if not gm:
            return {}
        gm_f = [g.float() for g in gm]
        ga_f = [g.float() for g in ga]
        s = sum((a * b).sum() for a, b in zip(gm_f, ga_f))
        d = sum((a * a).sum() for a in gm_f)
        conflict = bool((s < 0) & (d > 1e-12))
        coeff = (s / d) if conflict else torch.zeros_like(s)
        out = {}
        for p in group_params:
            g_m = ref_main_map[id(p)]
            g_a = ref_aux_map[id(p)]
            if g_m is None and g_a is None:
                out[id(p)] = None
            elif g_m is None:
                out[id(p)] = g_a
            elif g_a is None:
                out[id(p)] = g_m
            else:
                out[id(p)] = g_m.float() + (g_a.float() - coeff * g_m.float())
        return out

    expected = {}
    for _, gp in groups['shared']:
        expected.update(_expected_group(gp))
    for p in groups['main_only']:
        expected[id(p)] = ref_main_map[id(p)]
    for p in groups['aux_only']:
        expected[id(p)] = ref_aux_map[id(p)]
    apply_grad_projection(model_n_i, terms_ni['main'], terms_ni['aux'],
                          groups=groups, accumulators=acc)
    model_n_i.last_grad_terms = None
    max_err = 0.0
    max_scale = 0.0
    for p in params:
        exp = expected[id(p)]
        if exp is None:
            keep = p.grad is None
        else:
            keep = p.grad is not None
        if not keep:
            max_err = float('inf')
            continue
        if exp is not None:
            err = float((p.grad.float() - exp.float()).abs().max())
            scale = float(exp.float().abs().max())
            max_err = max(max_err, err)
            max_scale = max(max_scale, scale)
    # Main-only / aux-only ownership: check gradients equal their side exactly.
    main_only_ok = all(
        (ref_main_map[id(p)] is None and p.grad is None)
        or (ref_main_map[id(p)] is not None
            and torch.equal(p.grad, ref_main_map[id(p)]))
        for p in groups['main_only'])
    aux_only_ok = all(
        (ref_aux_map[id(p)] is None and p.grad is None)
        or (ref_aux_map[id(p)] is not None
            and torch.equal(p.grad, ref_aux_map[id(p)]))
        for p in groups['aux_only'])
    stats_ni, rows_ni = finalize_grad_projection_stats(acc)
    stats_ok = (len(rows_ni) == len(groups['shared'])
                and all(row['valid'] == 1 for row in rows_ni.values())
                and all(np.isfinite(v) for v in stats_ni.values()))
    # Conflict groups: (final - main) dot main ~ 0
    conflict_orth_ok = True
    conflict_groups = 0
    for name, gp in groups['shared']:
        gm = [ref_main_map[id(p)] for p in gp
              if ref_main_map[id(p)] is not None and ref_aux_map[id(p)] is not None]
        ga = [ref_aux_map[id(p)] for p in gp
              if ref_main_map[id(p)] is not None and ref_aux_map[id(p)] is not None]
        s = sum(float((a.float() * b.float()).sum()) for a, b in zip(gm, ga))
        d = sum(float((a.float() * a.float()).sum()) for a in gm)
        if s < 0 and d > 1e-12:
            conflict_groups += 1
            dot = 0.0
            for p in gp:
                g_m = ref_main_map[id(p)]
                if g_m is None or ref_aux_map[id(p)] is None:
                    continue
                proj_aux = p.grad.float() - g_m.float()
                dot += float((g_m.float() * proj_aux).sum())
            norm2 = d
            if abs(dot) > 1e-4 * max(1.0, norm2):
                conflict_orth_ok = False
    results['tolerances']['N_full_model_integration'] = {
        'max_abs_err_vs_manual_formula': max_err,
        'gradient_scale': max_scale,
        'conflict_groups': conflict_groups,
        'shared_groups': len(groups['shared']),
    }
    record('N_full_model_projection_matches_manual_formula_and_ownership',
           max_err <= 1e-5 * max(1.0, max_scale)
           and main_only_ok and aux_only_ok and stats_ok and conflict_orth_ok,
           {'max_abs_err': max_err, 'max_grad_scale': max_scale,
            'main_only_grads_exact': main_only_ok,
            'aux_only_grads_exact': aux_only_ok,
            'stats_valid_all_groups': stats_ok,
            'conflict_groups': conflict_groups,
            'shared_groups': len(groups['shared']),
            'conflict_orthogonality_ok': conflict_orth_ok,
            'params_covered': len(params),
            'stats_sample': {k: stats_ni[k] for k in sorted(stats_ni)[:6]}})
    model_n_i.zero_grad(set_to_none=True)

    # ------------------------------------------------------------------
    # 8. N trainer integration: backward/clip/step counts (tiny synthetic)
    # ------------------------------------------------------------------
    n_probe = _run_trainer_probe(True)
    n_trainer_ok = (
        n_probe['step_calls'] == 1 and n_probe['clip_calls'] == 1
        and n_probe['backward_calls'] == 0
        and n_probe['projection_calls'] == 1
        and n_probe['grads_present'] > 0 and n_probe['grads_finite']
        and n_probe['terms_cleared']
        and any(k.startswith('gradproj/block01/') for k in n_probe['stats'])
        and any(k.startswith('gradproj/block12/') for k in n_probe['stats'])
        and any(k.startswith('gradproj/input/') for k in n_probe['stats'])
        and all(np.isfinite(v) for v in n_probe['stats'].values()))
    off_probe = _run_trainer_probe(False)
    off_trainer_ok = (
        off_probe['step_calls'] == 1 and off_probe['clip_calls'] == 1
        and off_probe['backward_calls'] == 1
        and off_probe['projection_calls'] == 0
        and not any(k.startswith('gradproj/') for k in off_probe['stats']))
    record('N_trainer_single_projection_clip_step_no_extra_backward',
           n_trainer_ok and off_trainer_ok,
           {'N_on': {k: v for k, v in n_probe.items() if k != 'stats'},
            'projection_stats_keys': len([k for k in n_probe['stats']
                                          if k.startswith('gradproj/')]),
            'N_off': {k: v for k, v in off_probe.items() if k != 'stats'},
            'N_off_projection_stats_keys': len([k for k in off_probe['stats']
                                                if k.startswith('gradproj/')])})

    # ------------------------------------------------------------------
    # 9. BF16 forward / gradient stability on small synthetic inputs
    # ------------------------------------------------------------------
    bf16_info = {}
    bf16_ok = True
    for label, model in (('M', model_m), ('N', model_n)):
        model.train()
        model.zero_grad(set_to_none=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            total, items = model(x_small, is_train=True,
                                 gpu=torch.device('cpu'),
                                 heatmap=hm_small, direction=dir_small)
        loss_finite = bool(torch.isfinite(total.detach()))
        items_finite = all(bool(torch.isfinite(v).all()) for v in items.values())
        if label == 'M':
            total.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            grads_finite = all(bool(torch.isfinite(g).all()) for g in grads)
            ok_l = loss_finite and items_finite and grads_finite
            extra = {'backward_finite': grads_finite}
            model.last_grad_terms = None
        else:
            terms = model.last_grad_terms
            groups = build_grad_groups(model)
            apply_grad_projection(model, terms['main'], terms['aux'],
                                  groups=groups)
            model.last_grad_terms = None
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            grads_finite = all(bool(torch.isfinite(g).all()) for g in grads)
            ok_l = loss_finite and items_finite and grads_finite
            extra = {'projected_backward_finite': grads_finite}
            del total, items
        bf16_info[label] = {'loss_finite': loss_finite,
                            'items_finite': items_finite, **extra}
        bf16_ok = bf16_ok and ok_l
    record('M_N_bf16_forward_and_gradients_are_finite',
           bf16_ok, bf16_info)

    results['all_passed'] = bool(ok)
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
