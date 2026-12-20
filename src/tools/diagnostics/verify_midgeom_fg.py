"""No-training verification for MiDGeom-F / MiDGeom-G (v2 multi-depth arms).

Covers config fairness, 12-block direct feature extraction without the final
LayerNorm, balanced depth sampling (batch balance, full-cycle coverage, label
order, gradient isolation, equivalence to uniform multi-layer supervision,
Block 10 reduction to MiDGeom-B), learnable depth fusion (zero-init softmax,
Block 10 one-hot reduction to MiDGeom-B, optimizer ownership, non-zero
gradients), one GeomDirectionHead call per batch, exact loss composition,
eval() hook removal and aux-head skipping, shared-weight inference equality
with B / v1.9, deployment stripping, BF16 numerical stability, and global RNG
invariance.  Uses synthetic tensors and repository assets only; never reads
/opt/data/private/SPEED+ images, masks, style or label files.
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

import torch

import _init_paths
from config import cfg, update_config
from nets import build_spnv2
from nets.heads.geom_direction import GeomDirectionHead
from solver import get_optimizer
from utils.cost import count_flops, parameter_counts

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
    import numpy as np
    np.random.seed(seed)
    return build_spnv2(c), c


def _targets(batch, height, width, seed=123):
    g = torch.Generator(device='cpu')
    g.manual_seed(seed)
    hm = torch.rand(batch, 11, height, width, generator=g)
    d = torch.randn(batch, 11, 3, generator=g)
    d = d / d.norm(dim=-1, keepdim=True)
    return hm, d


def _tiny_head(mode, num_layers=12, seed=7):
    torch.manual_seed(seed)
    return GeomDirectionHead(
        4, 2, mid_channels=8, feature_index=1, loss_name='geom_dir_mse',
        supervision_mode=mode, block_indices=list(range(num_layers)), seed=123)


def _draw_assignments(head, batch_size, steps):
    head.sampling_step.zero_()
    out = []
    for _ in range(steps):
        out.append(head._balanced_assignment(batch_size, torch.device('cpu')))
        head.sampling_step += 1
    return out


def build_checks():
    results = {'checks': {}, 'tolerances': {}}
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)

    path_b = 'configs/active/zznet-S-midgeom-camera.yaml'
    path_f = 'configs/active/zznet-S-midgeom-f.yaml'
    path_g = 'configs/active/zznet-S-midgeom-g.yaml'
    path_c = 'configs/active/zznet-S-midgeom-c.yaml'
    path_d = 'configs/active/zznet-S-midgeom-d.yaml'
    path_a = 'configs/active/zznet-S-midgeom-fixed.yaml'
    path_v19 = 'configs/active/zznet-S-d2b-surface-exposure.yaml'
    path_base = 'configs/active/zznet-S-baseline.yaml'

    c_b = load_cfg(path_b)
    c_f = load_cfg(path_f)
    c_g = load_cfg(path_g)
    c_c = load_cfg(path_c)
    c_d = load_cfg(path_d)
    c_a = load_cfg(path_a)
    c_v19 = load_cfg(path_v19)
    c_base = load_cfg(path_base)
    fb, ff, fg = flatten_cfg(c_b), flatten_cfg(c_f), flatten_cfg(c_g)

    # ------------------------------------------------------------------
    # 1. Config fairness F/G vs B
    # ------------------------------------------------------------------
    diff_fb = sorted(k for k in set(ff) | set(fb) if ff.get(k) != fb.get(k))
    diff_gb = sorted(k for k in set(fg) | set(fb) if fg.get(k) != fb.get(k))
    expected_diff = ['EXP_NAME', 'MIDDLE_SUPERVISION.BLOCK_INDICES',
                     'MIDDLE_SUPERVISION.MODE']
    record('config_F_G_vs_B_differ_only_in_declared_fields',
           diff_fb == expected_diff and diff_gb == expected_diff
           and c_f.MIDDLE_SUPERVISION.MODE == 'balanced'
           and c_g.MIDDLE_SUPERVISION.MODE == 'learnable_fusion'
           and c_f.MIDDLE_SUPERVISION.BLOCK_INDICES == list(range(12))
           and c_g.MIDDLE_SUPERVISION.BLOCK_INDICES == list(range(12))
           and c_f.MIDDLE_SUPERVISION.DIRECTION_FRAME == 'camera'
           and c_g.MIDDLE_SUPERVISION.DIRECTION_FRAME == 'camera'
           and c_f.MIDDLE_SUPERVISION.DIRECTION_LOSS == 'gaussian_target'
           and c_g.MIDDLE_SUPERVISION.DIRECTION_LOSS == 'gaussian_target',
           {'F_diff': diff_fb, 'G_diff': diff_gb,
            'F_EXP_NAME': c_f.EXP_NAME, 'G_EXP_NAME': c_g.EXP_NAME})

    # ------------------------------------------------------------------
    # 2. Existing baseline / A / B / C / D configs still validate
    # ------------------------------------------------------------------
    compat = {
        'baseline': c_base.MODE == 'baseline' and c_base.MIDDLE_SUPERVISION.ENABLE is False,
        'v19': c_v19.MIDDLE_SUPERVISION.ENABLE is False,
        'A': c_a.MIDDLE_SUPERVISION.MODE == 'single'
             and c_a.MIDDLE_SUPERVISION.BLOCK_INDICES == []
             and c_a.MIDDLE_SUPERVISION.DIRECTION_FRAME == 'fixed',
        'B': c_b.MIDDLE_SUPERVISION.MODE == 'single'
             and c_b.MIDDLE_SUPERVISION.BLOCK_INDICES == []
             and c_b.MIDDLE_SUPERVISION.DIRECTION_FRAME == 'camera',
        'C': c_c.MIDDLE_SUPERVISION.MODE == 'single'
             and c_c.MIDDLE_SUPERVISION.DIRECTION_LOSS == 'spatially_weighted',
        'D': c_d.MIDDLE_SUPERVISION.MODE == 'single'
             and c_d.MIDDLE_SUPERVISION.DIRECTION_FRAME == 'viewpoint',
    }
    rejected = {}
    for label, base_path, opts in (
            ('unknown_mode', path_f,
             ['MIDDLE_SUPERVISION.MODE', 'average']),
            ('single_with_multi_indices', path_b,
             ['MIDDLE_SUPERVISION.BLOCK_INDICES', '[0, 1]']),
            ('multi_without_indices', path_f,
             ['MIDDLE_SUPERVISION.BLOCK_INDICES', '[]']),
            ('unsorted_indices', path_g,
             ['MIDDLE_SUPERVISION.BLOCK_INDICES', '[2, 1]'])):
        try:
            load_cfg(base_path, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    record('existing_configs_still_validate_and_invalid_modes_rejected',
           all(compat.values()) and all(rejected.values()),
           {'compatible': compat, 'rejected': rejected})

    # ------------------------------------------------------------------
    # 3. 12 direct block outputs: order, shape, no final LayerNorm
    # ------------------------------------------------------------------
    model_f, cfg_f = build_model(path_f, seed=2025)
    model_g, cfg_g = build_model(path_g, seed=2025)
    model_b, cfg_b = build_model(path_b, seed=2025)
    model_v19, cfg_v19 = build_model(path_v19, seed=2025)
    model_f.train()
    model_g.train()

    def _raw_layers(model, x):
        raw = {}
        handles = []
        for idx, block in enumerate(model.backbone.model.blocks):
            def _hook(module, inputs, output, idx=idx):
                raw[idx] = output[0] if isinstance(output, tuple) else output
            handles.append(block.register_forward_hook(_hook))
        try:
            feats = model.backbone(x)
        finally:
            for h in handles:
                h.remove()
        return feats, raw

    x448 = torch.randn(1, 3, 448, 448)
    feat_info = {}
    feat_ok = True
    for label, model in (('F', model_f), ('G', model_g)):
        with torch.no_grad():
            feats, raw = _raw_layers(model, x448)
        layers = feats[1:13]
        shapes = [tuple(f.shape) for f in layers]
        order_ok = len(feats) == 13 and len(layers) == 12
        equal_raw = True
        for idx in range(12):
            manual = raw[idx][:, 1:].transpose(1, 2).reshape(1, 384, 28, 28)
            if not torch.equal(layers[idx], manual):
                equal_raw = False
        final_manual = model.backbone.model.norm(raw[11])[:, 1:].transpose(
            1, 2).reshape(1, 384, 28, 28)
        pre_norm_is_last = torch.equal(layers[11], raw[11][:, 1:].transpose(
            1, 2).reshape(1, 384, 28, 28))
        final_is_normed = torch.equal(feats[0], final_manual)
        diff_norm = float((layers[11] - feats[0]).abs().max())
        ok_model = (order_ok and equal_raw and pre_norm_is_last
                    and final_is_normed and diff_norm > 1e-4
                    and all(s == (1, 384, 28, 28) for s in shapes)
                    and all(bool(torch.isfinite(f).all()) for f in layers)
                    and model.backbone._aux_outputs == {})
        feat_info[label] = {
            'num_features': len(feats), 'shapes_unique': sorted(set(shapes)),
            'equal_raw_order': equal_raw, 'block12_pre_norm': pre_norm_is_last,
            'final_is_normed': final_is_normed, 'pre_vs_final_max_abs': diff_norm,
            'cache_cleared': model.backbone._aux_outputs == {},
        }
        feat_ok = feat_ok and ok_model
    record('twelve_direct_block_features_in_order_without_final_norm',
           feat_ok, feat_info)

    # ------------------------------------------------------------------
    # 4. F batch balance (dynamic batch size and layer count)
    # ------------------------------------------------------------------
    balance = {}
    balance_ok = True
    for num_layers, batch_sizes in (
            (12, (32, 7, 5, 3)), (8, (5, 11)), (5, (2, 7))):
        head = _tiny_head('balanced', num_layers=num_layers)
        for bs in batch_sizes:
            assignments = _draw_assignments(head, bs, 9)
            max_diff = 0
            for a in assignments:
                counts = torch.bincount(a, minlength=num_layers)
                max_diff = max(max_diff, int(counts.max() - counts.min()))
                if int(counts.min()) != bs // num_layers or int(counts.max()) != (
                        (bs + num_layers - 1) // num_layers):
                    max_diff = max(max_diff, 99)
                if bool((a < 0).any()) or bool((a >= num_layers).any()):
                    max_diff = max(max_diff, 99)
            balance[f'L{num_layers}_B{bs}'] = max_diff
            balance_ok = balance_ok and max_diff <= 1
    record('F_balanced_batch_counts_differ_by_at_most_one',
           balance_ok, balance)

    # ------------------------------------------------------------------
    # 5. F full-cycle coverage (32x12 -> 3 batches, 8 per layer) + resume
    # ------------------------------------------------------------------
    head_cycle = _tiny_head('balanced', num_layers=12)
    assignments_cycle = _draw_assignments(head_cycle, 32, 3)
    cumulative = torch.zeros(12, dtype=torch.long)
    for a in assignments_cycle:
        cumulative += torch.bincount(a, minlength=12)
    cycle_ok = bool((cumulative == 8).all())
    # Advance the persisted step counter to a mid-cycle state, then verify
    # that a fresh head loading the checkpoint continues the same sequence.
    head_cycle.sampling_step.zero_()
    for _ in range(5):
        head_cycle.sampling_step += 1
    state = copy.deepcopy(head_cycle.state_dict())
    next_a = []
    for _ in range(3):
        next_a.append(head_cycle._balanced_assignment(32, torch.device('cpu')))
        head_cycle.sampling_step += 1
    resumed = _tiny_head('balanced', num_layers=12)
    resumed.load_state_dict(state)
    resumed_a = []
    for _ in range(3):
        resumed_a.append(resumed._balanced_assignment(32, torch.device('cpu')))
        resumed.sampling_step += 1
    resume_ok = all(torch.equal(x, y) for x, y in zip(next_a, resumed_a))
    record('F_complete_cycle_gives_8_per_layer_and_resume_is_reproducible',
           cycle_ok and resume_ok,
           {'cycle_length': 3, 'cumulative_counts': cumulative.tolist(),
            'resume_reproducible': resume_ok,
            'next_step_saved': int(state['sampling_step'])})

    # ------------------------------------------------------------------
    # 6. F selects exactly one layer per sample, keeps original batch order
    # ------------------------------------------------------------------
    head_sel = _tiny_head('balanced', num_layers=12)
    b_sel = 32
    layers_id = [torch.full((b_sel, 4, 1, 1), float(l * 1000), dtype=torch.float32)
                 + torch.arange(b_sel, dtype=torch.float32).view(b_sel, 1, 1, 1)
                 for l in range(12)]
    full_sel = [torch.zeros(1, 4, 1, 1)] + layers_id
    head_sel.sampling_step.zero_()
    expected_assign = head_sel._balanced_assignment(b_sel, torch.device('cpu'))
    selected = head_sel._select_balanced(head_sel._layer_features(full_sel))
    order_ok = True
    for b in range(b_sel):
        want = float(expected_assign[b] * 1000 + b)
        if not bool((selected[b] == want).all()):
            order_ok = False
            break
    # Forward uses the selected feature and original-order targets unchanged.
    head_sel.sampling_step.zero_()
    head_sel._sample_counts = [0] * 12
    captured = {}

    def _capture_select(layer_features):
        out = GeomDirectionHead._select_balanced(head_sel, layer_features)
        captured['selected'] = out
        return out

    head_sel._select_balanced = _capture_select
    hm_sel = torch.rand(b_sel, 2, 4, 4)
    dir_sel = torch.randn(b_sel, 2, 3)
    dir_sel = dir_sel / dir_sel.norm(dim=-1, keepdim=True)
    loss_fwd, _ = head_sel(full_sel, heatmap=hm_sel, direction=dir_sel)
    manual_loss = head_sel.loss(
        head_sel._decode_map(captured['selected']), hm_sel, dir_sel)
    del head_sel._select_balanced
    record('F_each_sample_selects_one_layer_and_preserves_label_order',
           order_ok and selected.shape[0] == b_sel
           and torch.allclose(loss_fwd.detach(), manual_loss.detach(), atol=1e-6),
           {'assignment_counts': torch.bincount(
               expected_assign, minlength=12).tolist(),
            'loss_match_max_abs': float(
                (loss_fwd.detach() - manual_loss.detach()).abs().max())})

    # ------------------------------------------------------------------
    # 7. F gradient isolation: unselected rows get no selection gradient
    # ------------------------------------------------------------------
    torch.manual_seed(31)
    head_grad = _tiny_head('balanced', num_layers=12)
    b_grad = 32
    layers_grad = [torch.randn(b_grad, 4, 2, 2, requires_grad=True)
                   for _ in range(12)]
    head_grad.sampling_step.zero_()
    assign_grad = head_grad._balanced_assignment(b_grad, torch.device('cpu'))
    selected_g = head_grad._select_balanced(layers_grad)
    hm_g = torch.rand(b_grad, 2, 8, 8)
    dir_g = torch.randn(b_grad, 2, 3)
    dir_g = dir_g / dir_g.norm(dim=-1, keepdim=True)
    loss_g = head_grad.loss(head_grad._decode_map(selected_g), hm_g, dir_g)
    loss_g.backward()
    iso_ok = True
    per_layer = {}
    for l, feat in enumerate(layers_grad):
        mask = (assign_grad == l)
        g = feat.grad
        if g is None:
            iso_ok = False
            per_layer[str(l)] = None
            continue
        sel_abs = float(g[mask].abs().max()) if int(mask.sum()) else 0.0
        unsel_abs = float(g[~mask].abs().max()) if int((~mask).sum()) else 0.0
        finite = bool(torch.isfinite(g).all())
        if not (finite and int(mask.sum()) > 0 and sel_abs > 0
                and unsel_abs == 0.0):
            iso_ok = False
        per_layer[str(l)] = {
            'selected': int(mask.sum()), 'selected_grad_max': sel_abs,
            'unselected_grad_max': unsel_abs, 'finite': finite}
    record('F_unselected_direct_features_get_zero_selection_gradient',
           iso_ok, per_layer)

    # ------------------------------------------------------------------
    # 8. F full-cycle average loss/gradient equals uniform multi-depth
    # ------------------------------------------------------------------
    torch.manual_seed(41)
    head_bal = _tiny_head('balanced', num_layers=12)
    head_bal.sampling_step.zero_()
    head_uni = copy.deepcopy(head_bal)
    b_cyc = 32
    base_layers = [torch.randn(1, 4, 2, 2, requires_grad=True)
                   for _ in range(12)]
    hm1 = torch.rand(1, 2, 8, 8)
    dir1 = torch.randn(1, 2, 3)
    dir1 = dir1 / dir1.norm(dim=-1, keepdim=True)
    hm_exp = hm1.expand(b_cyc, -1, -1, -1)
    dir_exp = dir1.expand(b_cyc, -1, -1)

    layers_cycle = [l.expand(b_cyc, -1, -1, -1) for l in base_layers]
    total_cycle = 0
    for _ in range(3):
        loss_t, _ = head_bal([torch.zeros(1, 4, 2, 2)] + layers_cycle,
                             heatmap=hm_exp, direction=dir_exp)
        total_cycle = total_cycle + loss_t
    total_cycle = total_cycle / 3.0
    total_cycle.backward()
    f_loss = float(total_cycle.detach())
    f_feat_grads = [l.grad.detach().clone() for l in base_layers]
    f_param_grads = {n: p.grad.detach().clone()
                     for n, p in head_bal.named_parameters()
                     if p.grad is not None}
    for l in base_layers:
        l.grad = None
    for p in head_uni.parameters():
        p.grad = None

    layers_uni = [l.expand(b_cyc, -1, -1, -1) for l in base_layers]
    total_uni = 0
    for l in range(12):
        pred_u = head_uni._decode_map(layers_uni[l])
        total_uni = total_uni + head_uni.loss(pred_u, hm_exp, dir_exp)
    total_uni = total_uni / 12.0
    total_uni.backward()
    u_loss = float(total_uni.detach())
    max_feat_diff = max(
        float((a - b.grad.detach()).abs().max())
        for a, b in zip(f_feat_grads, base_layers))
    max_feat_scale = max(float(a.abs().max()) for a in f_feat_grads)
    max_param_diff = 0.0
    max_param_scale = 0.0
    for n, p in head_uni.named_parameters():
        ref = f_param_grads.get(n)
        if ref is None or p.grad is None:
            max_param_diff = max(max_param_diff, 1e9)
            continue
        max_param_diff = max(
            max_param_diff, float((ref - p.grad.detach()).abs().max()))
        max_param_scale = max(max_param_scale, float(ref.abs().max()))
    loss_diff = abs(f_loss - u_loss)
    grad_ok = (loss_diff <= 1e-4 * max(1.0, abs(u_loss))
               and max_feat_diff <= 1e-4 * max(1e-6, max_feat_scale)
               and max_param_diff <= 1e-4 * max(1e-6, max_param_scale))
    results['tolerances']['balanced_cycle_vs_uniform'] = {
        'loss_abs_diff': loss_diff,
        'feature_grad_abs_diff': max_feat_diff,
        'param_grad_abs_diff': max_param_diff,
        'param_grad_scale': max_param_scale,
    }
    record('F_full_cycle_matches_uniform_multi_depth_loss_and_gradients',
           grad_ok, results['tolerances']['balanced_cycle_vs_uniform'])

    # ------------------------------------------------------------------
    # 9. F forced Block 10 equals MiDGeom-B output and loss
    # ------------------------------------------------------------------
    missing_f, unexpected_f = model_f.load_state_dict(
        model_b.state_dict(), strict=False)
    head_f = model_f.heads[1]
    orig_assign = head_f._balanced_assignment
    head_f._balanced_assignment = (
        lambda batch_size, device: torch.full(
            (batch_size,), 9, dtype=torch.long, device=device))
    x_small = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(5))
    hm_small, dir_small = _targets(2, 16, 16, seed=6)
    model_b.train()
    model_f.train()
    model_b.zero_grad(set_to_none=True)
    model_f.zero_grad(set_to_none=True)
    with torch.no_grad():
        feats_b = model_b.neck(model_b.backbone(x_small))
        feats_f = model_f.neck(model_f.backbone(x_small))
        pred_b = model_b.heads[1].decode(feats_b)
        pred_f = model_f.heads[1].decode(feats_f)
    total_b, items_b = model_b(x_small, is_train=True, gpu=torch.device('cpu'),
                               heatmap=hm_small, direction=dir_small)
    total_f, items_f = model_f(x_small, is_train=True, gpu=torch.device('cpu'),
                               heatmap=hm_small, direction=dir_small)
    head_f._balanced_assignment = orig_assign
    pred_diff = float((pred_f - pred_b).abs().max())
    loss_diff9 = abs(float(total_f.detach()) - float(total_b.detach()))
    item_diff = max(abs(float(items_f[k]) - float(items_b[k]))
                    for k in ('hmap', 'geom_dir', 'geom_pos', 'geom_ori'))
    record('F_forced_block10_matches_B_output_and_loss',
           pred_diff <= 1e-5 and loss_diff9 <= 1e-4
           and item_diff <= 1e-4,
           {'pred_max_abs': pred_diff, 'total_loss_abs_diff': loss_diff9,
            'item_max_diff': item_diff,
            'missing_keys_when_loading_B': missing_f})

    # ------------------------------------------------------------------
    # 10. G initial softmax weights are exactly 1/12
    # ------------------------------------------------------------------
    head_g = model_g.heads[1]
    init_w = torch.softmax(head_g.depth_logits.detach().float(), dim=0)
    init_ok = (
        tuple(head_g.depth_logits.shape) == (12,)
        and bool((head_g.depth_logits.detach() == 0).all())
        and bool(torch.allclose(init_w, torch.full((12,), 1.0 / 12.0),
                                atol=1e-7))
        and abs(float(init_w.sum()) - 1.0) < 1e-6
        and head_g.depth_logits.requires_grad
        and head_g.depth_logits.dtype == torch.float32)
    tb_init = head_g.pop_epoch_tb_metrics()
    record('G_initial_depth_weights_are_uniform_one_twelfth',
           init_ok and len(tb_init) == 13
           and all(abs(v - (1.0 / 12.0 if '/block' in k else 2.48490665)) < 1e-4
                   for k, v in tb_init.items()),
           {'weights': init_w.tolist(), 'sum': float(init_w.sum()),
            'tb_metric_count': len(tb_init)})

    # ------------------------------------------------------------------
    # 11. G forced Block 10 one-hot equals MiDGeom-B
    # ------------------------------------------------------------------
    missing_g, unexpected_g = model_g.load_state_dict(
        model_b.state_dict(), strict=False)
    head_g = model_g.heads[1]
    with torch.no_grad():
        head_g.depth_logits.fill_(-100.0)
        head_g.depth_logits[9] = 100.0
    onehot = torch.softmax(head_g.depth_logits.detach().float(), dim=0)
    model_g.train()
    model_g.zero_grad(set_to_none=True)
    with torch.no_grad():
        feats_go = model_g.neck(model_g.backbone(x_small))
        pred_go = model_g.heads[1].decode(feats_go)
        pred_bo = model_b.heads[1].decode(
            model_b.neck(model_b.backbone(x_small)))
    total_go, items_go = model_g(x_small, is_train=True, gpu=torch.device('cpu'),
                                 heatmap=hm_small, direction=dir_small)
    pred_diff_g = float((pred_go - pred_bo).abs().max())
    loss_diff_g = abs(float(total_go.detach()) - float(total_b.detach()))
    item_diff_g = max(abs(float(items_go[k]) - float(items_b[k]))
                      for k in ('hmap', 'geom_dir', 'geom_pos', 'geom_ori'))
    onehot_ok = (abs(float(onehot[9]) - 1.0) < 1e-7
                 and float(onehot[:9].sum() + onehot[10:].sum()) < 1e-7)
    results['tolerances']['G_onehot_block10_vs_B'] = {
        'pred_max_abs': pred_diff_g,
        'loss_abs_diff': loss_diff_g,
        'item_max_diff': item_diff_g,
        'onehot_error': float((onehot - torch.nn.functional.one_hot(
            torch.tensor(9), 12).float()).abs().max()),
    }
    record('G_forced_block10_onehot_matches_B_within_numeric_tolerance',
           onehot_ok and pred_diff_g <= 1e-4 and loss_diff_g <= 1e-4
           and item_diff_g <= 1e-4,
           results['tolerances']['G_onehot_block10_vs_B'])

    # ------------------------------------------------------------------
    # 12. G depth_logits managed by the optimizer; gradients finite
    # ------------------------------------------------------------------
    with torch.no_grad():
        head_g.depth_logits.zero_()
    model_g.zero_grad(set_to_none=True)
    optimizer = get_optimizer(cfg_g, model_g)
    group = optimizer.param_groups[0]
    managed_ids = {id(p) for p in group['params']}
    all_param_ids = {id(p) for p in model_g.parameters() if p.requires_grad}
    logits_managed = id(head_g.depth_logits) in managed_ids
    total_loss_g, items_g = model_g(
        x_small[:1], is_train=True, gpu=torch.device('cpu'),
        heatmap=hm_small[:1], direction=dir_small[:1])
    total_loss_g.backward()
    lg = head_g.depth_logits.grad
    opt_ok = (
        logits_managed and all_param_ids <= managed_ids
        and len(optimizer.param_groups) == 1
        and group['lr'] == cfg_g.TRAIN.LR
        and group['weight_decay'] == cfg_g.TRAIN.WD
        and float(group['eps']) == float(cfg_g.TRAIN.ADAM_EPS)
        and lg is not None and tuple(lg.shape) == (12,)
        and bool(torch.isfinite(lg).all()))
    record('G_depth_logits_managed_by_optimizer_with_finite_gradients',
           opt_ok,
           {'logits_in_optimizer': logits_managed,
            'optimizer_param_elements': int(sum(p.numel() for p in group['params'])),
            'model_param_elements': int(sum(p.numel() for p in model_g.parameters())),
            'lr': group['lr'], 'weight_decay': group['weight_decay'],
            'eps': float(group['eps']),
            'depth_logits_grad_finite': bool(torch.isfinite(lg).all()),
            'depth_logits_grad_max_abs': float(lg.abs().max())})

    # ------------------------------------------------------------------
    # 13. G non-zero depth gradients for non-identical layer features
    # ------------------------------------------------------------------
    torch.manual_seed(53)
    head_g13 = _tiny_head('learnable_fusion', num_layers=12)
    layers13 = [(torch.randn(2, 4, 2, 2) * (1.0 + 0.1 * i)).requires_grad_(True)
                for i in range(12)]
    full13 = [torch.zeros(2, 4, 2, 2)] + layers13
    hm13 = torch.rand(2, 2, 8, 8)
    dir13 = torch.randn(2, 2, 3)
    dir13 = dir13 / dir13.norm(dim=-1, keepdim=True)
    loss13, _ = head_g13(full13, heatmap=hm13, direction=dir13)
    loss13.backward()
    dgrad = head_g13.depth_logits.grad
    layer_grad_ok = all(f.grad is not None and bool(torch.isfinite(f.grad).all())
                        and float(f.grad.abs().max()) > 0 for f in layers13)
    g13_ok = (dgrad is not None and bool(torch.isfinite(dgrad).all())
              and float(dgrad.abs().max()) > 0 and layer_grad_ok)
    record('G_fusion_params_get_nonzero_gradient_from_distinct_depths',
           g13_ok,
           {'loss': float(loss13.detach()),
            'depth_logits_grad': dgrad.tolist() if dgrad is not None else None,
            'grad_max_abs': float(dgrad.abs().max()) if dgrad is not None else None,
            'all_layers_receive_gradient': layer_grad_ok})

    # ------------------------------------------------------------------
    # 14. F/G call GeomDirectionHead exactly once per training forward
    # ------------------------------------------------------------------
    calls = {}
    forward_losses = {}
    for label, model in (('F', model_f), ('G', model_g)):
        model.train()
        counter = {'n': 0}
        handle = model.heads[1].register_forward_pre_hook(
            lambda module, inputs, c=counter: c.__setitem__('n', c['n'] + 1))
        try:
            total, items = model(
                x_small, is_train=True, gpu=torch.device('cpu'),
                heatmap=hm_small, direction=dir_small)
        finally:
            handle.remove()
        calls[label] = counter['n']
        forward_losses[label] = (total, items)
    record('F_G_each_training_forward_calls_geom_head_once',
           calls == {'F': 1, 'G': 1}, calls)

    # ------------------------------------------------------------------
    # 15. Total loss strictly equals L_main + 0.1 * L_aux
    # ------------------------------------------------------------------
    loss15 = {}
    loss15_ok = True
    for label in ('F', 'G'):
        total, items = forward_losses[label]
        total_v = float(total.detach())
        expected = float(items['hmap']) + 0.1 * float(items['geom_dir'])
        diff = abs(total_v - expected)
        loss15[label] = {'total': total_v, 'expected': expected,
                         'abs_diff': diff,
                         'factor_ok': abs(
                             float(cfg_f.MODEL.HEAD.LOSS_FACTORS[1]) - 0.1) < 1e-12}
        if diff > 1e-5 * max(1.0, abs(expected)):
            loss15_ok = False
    record('total_loss_equals_main_plus_0p1_aux_for_F_and_G',
           loss15_ok, loss15)

    # ------------------------------------------------------------------
    # 16. eval() skips aux head, removes multi hooks and clears caches
    # ------------------------------------------------------------------
    eval_info = {}
    eval_ok = True
    for label, model in (('F', model_f), ('G', model_g)):
        # Training forward must not leave graph references in the cache.
        model.train()
        _ = model(x_small[:1], is_train=True, gpu=torch.device('cpu'),
                  heatmap=hm_small[:1], direction=dir_small[:1])
        cache_cleared = (model.backbone._aux_outputs == {}
                         and model.backbone._aux_output is None
                         and not model.backbone._aux_capture)
        model.eval()
        hooks_removed = (len(model.backbone._aux_handles) == 0
                         and model.backbone._aux_handle is None)
        counter = {'n': 0}
        handle = model.heads[1].register_forward_hook(
            lambda module, inputs, output, c=counter:
                c.__setitem__('n', c['n'] + 1))
        try:
            with torch.no_grad():
                out = model(x_small, is_train=False, gpu=torch.device('cpu'))
                backbone_maps = model.backbone(x_small)
        finally:
            handle.remove()
        ok_label = (cache_cleared and hooks_removed and counter['n'] == 0
                    and len(out) == 1
                    and tuple(out[0].shape) == (2, 11, 16, 16)
                    and len(backbone_maps) == 1)
        eval_info[label] = {
            'cache_cleared_after_train_forward': cache_cleared,
            'hooks_removed_in_eval': hooks_removed,
            'aux_head_calls_in_eval': counter['n'],
            'model_outputs_in_eval': len(out),
            'backbone_outputs_in_eval': len(backbone_maps),
        }
        eval_ok = eval_ok and ok_label
    record('eval_skips_aux_head_removes_multi_hooks_and_clears_caches',
           eval_ok, eval_info)

    # ------------------------------------------------------------------
    # 17. Shared-weight inference matches B and v1.9 baseline
    # ------------------------------------------------------------------
    sd_b = model_b.state_dict()
    sd_v19 = model_v19.state_dict()
    shared_v19 = {k: v for k, v in sd_b.items() if k in sd_v19}
    missing_v, unexpected_v = model_v19.load_state_dict(shared_v19, strict=False)
    missing_f2, _ = model_f.load_state_dict(sd_b, strict=False)
    missing_g2, _ = model_g.load_state_dict(sd_b, strict=False)
    model_b.eval()
    model_v19.eval()
    model_f.eval()
    model_g.eval()
    x_eval = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(123))
    with torch.no_grad():
        out_b = model_b(x_eval, is_train=False)[0]
        out_v19 = model_v19(x_eval, is_train=False)[0]
        out_f = model_f(x_eval, is_train=False)[0]
        out_g = model_g(x_eval, is_train=False)[0]
    infer_info = {
        'F_vs_B_max_abs': float((out_f - out_b).abs().max()),
        'G_vs_B_max_abs': float((out_g - out_b).abs().max()),
        'B_vs_v19_max_abs': float((out_b - out_v19).abs().max()),
        'v19_keys_missing_when_loading_B': list(missing_v),
    }
    record('shared_weight_inference_matches_B_and_v1p9',
           bool(torch.equal(out_f, out_b))
           and bool(torch.equal(out_g, out_b))
           and bool(torch.equal(out_b, out_v19))
           and not missing_v and not unexpected_v,
           infer_info)

    # ------------------------------------------------------------------
    # 18. Stripped state_dict compatible; params / inference FLOPs
    # ------------------------------------------------------------------
    counts = {
        'B': parameter_counts(model_b),
        'F': parameter_counts(model_f),
        'G': parameter_counts(model_g),
        'baseline_v19': parameter_counts(model_v19),
    }
    strip_info = {}
    strip_ok = True
    for label, model in (('F', model_f), ('G', model_g)):
        strip = copy.deepcopy(model)
        strip.eval()
        strip.strip_training_only_heads()
        keys_strip = list(strip.state_dict().keys())
        keys_base = list(sd_v19.keys())
        try:
            strip.load_state_dict(sd_v19, strict=True)
            loaded_ok = True
        except Exception:
            loaded_ok = False
        with torch.no_grad():
            out_strip = strip(x_eval, is_train=False)[0]
        scount = parameter_counts(strip)
        ok_strip = (keys_strip == keys_base and loaded_ok
                    and scount['params_inference_total'] == 22725003
                    and scount['params_training_only'] == 0
                    and bool(torch.equal(out_strip, out_v19)))
        strip_info[label] = {
            'keys_equal_v19': keys_strip == keys_base,
            'strict_state_dict_load': loaded_ok,
            'strip_params': scount['params_total'],
            'output_max_abs_vs_v19': float((out_strip - out_v19).abs().max()),
            'ok': ok_strip,
        }
        strip_ok = strip_ok and ok_strip
    model_b.eval()
    model_v19.eval()
    model_f.eval()
    model_g.eval()
    flops = {
        'baseline_v19': count_flops(model_v19, cfg_v19, torch.device('cpu'),
                                    input_size=(448, 448)),
        'F': count_flops(model_f, cfg_f, torch.device('cpu'),
                         input_size=(448, 448)),
        'G': count_flops(model_g, cfg_g, torch.device('cpu'),
                         input_size=(448, 448)),
    }
    param_ok = (counts['B']['params_training_total'] == 23780535
                and counts['F']['params_training_total'] == 23780535
                and counts['G']['params_training_total'] == 23780547
                and counts['F']['params_inference_total'] == 22725003
                and counts['G']['params_inference_total'] == 22725003)
    flops_ok = (flops['baseline_v19'] == 48070150144
                and flops['F'] == 48070150144
                and flops['G'] == 48070150144)
    record('stripped_state_dict_compatible_and_params_flops_match',
           strip_ok and param_ok and flops_ok,
           {'strip': strip_info,
            'params_training_total': {
                'B': counts['B']['params_training_total'],
                'F': counts['F']['params_training_total'],
                'G': counts['G']['params_training_total']},
            'params_inference_total': {
                'B': counts['B']['params_inference_total'],
                'F': counts['F']['params_inference_total'],
                'G': counts['G']['params_inference_total']},
            'flops': flops})

    # ------------------------------------------------------------------
    # 19. BF16 numerical stability and finite gradients
    # ------------------------------------------------------------------
    bf16_info = {}
    bf16_ok = True
    for label, model in (('F', model_f), ('G', model_g)):
        model.train()
        model.zero_grad(set_to_none=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            total_loss, items = model(
                x_small[:1], is_train=True, gpu=torch.device('cpu'),
                heatmap=hm_small[:1], direction=dir_small[:1])
        loss_finite = bool(torch.isfinite(total_loss.detach()).all())
        items_finite = all(bool(torch.isfinite(v).all()) for v in items.values())
        total_loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        grads_finite = all(bool(torch.isfinite(g).all()) for g in grads)
        extra = {}
        if label == 'G':
            lg = model.heads[1].depth_logits.grad
            extra['depth_logits_grad_finite'] = (
                lg is not None and bool(torch.isfinite(lg).all()))
            extra['depth_logits_grad_max_abs'] = (
                float(lg.abs().max()) if lg is not None else None)
            ok_bf = (loss_finite and items_finite and grads_finite
                     and extra['depth_logits_grad_finite'])
        else:
            ok_bf = loss_finite and items_finite and grads_finite
        bf16_info[label] = {
            'loss': float(total_loss.detach()),
            'loss_finite': loss_finite,
            'items_finite': items_finite,
            'grad_count': len(grads),
            'grads_finite': grads_finite,
            **extra,
        }
        bf16_ok = bf16_ok and ok_bf
    model_f.zero_grad(set_to_none=True)
    model_g.zero_grad(set_to_none=True)
    record('bf16_forward_and_backward_are_finite_for_F_and_G',
           bf16_ok, bf16_info)

    # ------------------------------------------------------------------
    # 20. F sampling does not alter the main training RNG sequence
    # ------------------------------------------------------------------
    # Construction: head factory preserves RNG vs B.
    def _build_rng(path):
        c = load_cfg(path)
        c.defrost()
        c.MODEL.BACKBONE.PRETRAINED = None
        c.freeze()
        torch.manual_seed(2025)
        build_spnv2(c)
        return torch.random.get_rng_state()

    rng_b = _build_rng(path_b)
    rng_f = _build_rng(path_f)
    rng_g = _build_rng(path_g)
    build_rng_ok = torch.equal(rng_b, rng_f) and torch.equal(rng_b, rng_g)

    # Sampling alone: local generator must leave the global RNG untouched.
    head20 = _tiny_head('balanced', num_layers=12)
    torch.manual_seed(911)
    state0 = torch.random.get_rng_state()
    head20.sampling_step.zero_()
    for _ in range(4):
        _ = head20._balanced_assignment(32, torch.device('cpu'))
        head20.sampling_step += 1
    state_after_assign = torch.random.get_rng_state()
    assign_rng_ok = torch.equal(state0, state_after_assign)

    # Full F training forward (selection increment + backbone) preserves RNG.
    torch.manual_seed(911)
    state_fwd = torch.random.get_rng_state()
    model_f.train()
    model_f.zero_grad(set_to_none=True)
    _ = model_f(x_small[:1], is_train=True, gpu=torch.device('cpu'),
                heatmap=hm_small[:1], direction=dir_small[:1])
    state_after_fwd = torch.random.get_rng_state()
    fwd_rng_ok = torch.equal(state_fwd, state_after_fwd)
    model_f.zero_grad(set_to_none=True)
    record('F_sampling_preserves_main_training_RNG_sequence',
           build_rng_ok and assign_rng_ok and fwd_rng_ok,
           {'construction_rng_equal_vs_B': bool(
               torch.equal(rng_b, rng_f) and torch.equal(rng_b, rng_g)),
            'assignment_preserves_global_rng': assign_rng_ok,
            'F_forward_preserves_global_rng': fwd_rng_ok})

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
