"""No-training verification for Pair-T (original Pair-R + original MiDGeom-H).

Uses only synthetic tensors, artificial targets and repository assets.  It
never reads /opt/data/private/SPEED+ images, masks, styles or labels, and it
never starts training or a test.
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
from dataset.target_generators import DirectionGenerator, HeatmapGenerator
from nets import build_spnv2
from nets.build import _BASELINE_TARGETS, _RESEARCH_TARGETS
from nets.heads import GeomDirectionHead, ViTPosePairRHead
from utils.cost import count_flops, parameter_counts
from utils.utils import load_tango_3d_keypoints

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
PAIR_T_CFG = 'configs/active/zznet-S-pair-t.yaml'
PAIR_R_CFG = 'configs/active/zznet-S-pair-r.yaml'
MIDGEOM_H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
H_BLOCKS = list(range(12))
R_INFER_PARAMS = 22845579
H_TRAIN_ONLY = 1202988
T_TRAIN_PARAMS = 24048567
T_INFER_FLOPS = 48185985024


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_cfg(path, opts=()):
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=_abs(path), opts=list(opts)))
    return c


def make_hm_gen(c):
    out = [int(s / int(c.DATASET.OUTPUT_SIZE[0])) for s in c.DATASET.INPUT_SIZE]
    return HeatmapGenerator(
        out, int(c.DATASET.NUM_KEYPOINTS), float(c.DATASET.SIGMA),
        udp=bool(c.DATASET.UDP), input_size=list(c.DATASET.INPUT_SIZE),
        reflect_roi=bool(c.DATASET.ROI.REFLECT_KEYPOINTS))


def make_targets(c, batch=2, seed=7):
    rng = np.random.RandomState(seed)
    pts = rng.uniform(0.15, 0.85, size=(batch, 11, 2)).astype(np.float32)
    hm_gen = make_hm_gen(c)
    heatmaps = np.stack([hm_gen(pts[b]).astype(np.float32) for b in range(batch)])
    direction_gen = DirectionGenerator(
        load_tango_3d_keypoints(_abs(c.DATASET.KEYPOINTS)), frame='camera')
    directions = []
    for _ in range(batch):
        rot = np.eye(3, dtype=np.float32)
        trans = np.array([0.0, 0.0, 5.0], dtype=np.float32)
        directions.append(direction_gen(rot, trans).astype(np.float32))
    return {
        'heatmap': torch.from_numpy(heatmaps),
        'keypoints': torch.from_numpy(pts),
        'direction': torch.from_numpy(np.stack(directions, axis=0)),
    }


def build_model(c, seed=2025, pretrained=False):
    cc = c.clone()
    cc.defrost()
    if not pretrained:
        cc.MODEL.BACKBONE.PRETRAINED = None
    cc.MODEL.PRETRAIN_FILE = None
    cc.freeze()
    torch.manual_seed(seed)
    np.random.seed(seed)
    return build_spnv2(cc), cc


def _finite(t):
    return torch.is_tensor(t) and bool(torch.isfinite(t).all())


def _max_abs(t):
    return float(t.detach().abs().max()) if torch.is_tensor(t) else None


def _state_equal(a, b, prefix=None):
    sa, sb = a.state_dict(), b.state_dict()
    keys_a = [k for k in sa if prefix is None or k.startswith(prefix)]
    keys_b = [k for k in sb if prefix is None or k.startswith(prefix)]
    if keys_a != keys_b:
        return False, {'missing_a': sorted(set(keys_b) - set(keys_a)),
                       'missing_b': sorted(set(keys_a) - set(keys_b))}
    worst = 0.0
    for key in keys_a:
        diff = float((sa[key].float() - sb[key].float()).abs().max())
        worst = max(worst, diff)
        if diff != 0.0:
            return False, {'key': key, 'max_abs': diff}
    return True, {'max_abs': worst, 'n_keys': len(keys_a)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json', default='')
    args = parser.parse_args()

    results = {'checks': {}, 'n_pass': 0, 'n_total': 0, 'device': 'cpu'}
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

    # ------------------------------------------------------------------
    # 1-5. Config load / combination isolation
    # ------------------------------------------------------------------
    hist_ok = True
    hist_detail = {}
    for label, path in (('baseline', BASE_CFG), ('pair_r', PAIR_R_CFG),
                        ('midgeom_h', MIDGEOM_H_CFG)):
        try:
            c = load_cfg(path)
            hist_detail[label] = {
                'mode': c.MODE,
                'r_enable': bool(c.MODEL.HEAD.R_ENABLE),
                'combo': bool(c.MODEL.HEAD.R_WITH_MIDGEOM_H),
                'middle': bool(c.MIDDLE_SUPERVISION.ENABLE),
            }
        except Exception as exc:  # noqa: BLE001
            hist_ok = False
            hist_detail[label] = str(exc)
    record('01_historical_baseline_r_h_configs_load', hist_ok, hist_detail)

    t_ok = False
    t_detail = {}
    try:
        c_t = load_cfg(PAIR_T_CFG)
        t_ok = (
            c_t.MODE == 'research' and c_t.SEED == 2025
            and c_t.EXP_NAME == 'zznet-S_baseline_v3_pair_t_261222_seed2025'
            and c_t.MODEL.HEAD.R_ENABLE is True
            and c_t.MODEL.HEAD.R_WITH_MIDGEOM_H is True
            and c_t.MODEL.HEAD.R_DYNAMIC_POSITION is False
            and float(c_t.MODEL.HEAD.R_PAIR_WEIGHT) == 0.10
            and float(c_t.MODEL.HEAD.R_ASSIGN_WEIGHT) == 0.25
            and c_t.MODEL.HEAD.NAMES == ['heatmap', 'geom_dir']
            and c_t.MODEL.HEAD.LOSS_HEADS == ['heatmap', 'geom_dir']
            and [float(v) for v in c_t.MODEL.HEAD.LOSS_FACTORS] == [1.0, 0.1]
            and [int(v) for v in c_t.MODEL.HEAD.LOSS_NUMS] == [1, 1]
            and c_t.MIDDLE_SUPERVISION.ENABLE is True
            and str(c_t.MIDDLE_SUPERVISION.MODE) == 'multi_layer_projection'
            and list(c_t.MIDDLE_SUPERVISION.BLOCK_INDICES) == H_BLOCKS
            and str(c_t.MIDDLE_SUPERVISION.DIRECTION_FRAME) == 'camera'
            and str(c_t.MIDDLE_SUPERVISION.DIRECTION_LOSS) == 'gaussian_target'
            and c_t.MIDDLE_SUPERVISION.GRAD_PROJECTION is False
            and c_t.TEST.HEAD == ['heatmap']
            and c_t.TEST.POSE_PROTOCOL == 'spnv3'
            and c_t.TEST.PROBE_ENABLE is False
            and c_t.AUTO_RESUME is False
            and c_t.TRAIN.END_EPOCH == 30
            and c_t.TRAIN.IMAGES_PER_GPU == 32
            and c_t.TRAIN.CLIP_GRAD_NORM == 1.0
            and c_t.TRAIN.AMP_DTYPE == 'bf16'
        )
        t_detail = {'exp_name': c_t.EXP_NAME}
    except Exception as exc:  # noqa: BLE001
        c_t = None
        t_detail = {'error': str(exc)}
    record('02_pair_t_config_passes', t_ok, t_detail)

    r_middle_rejected = False
    try:
        load_cfg(PAIR_R_CFG, ['MIDDLE_SUPERVISION.ENABLE', 'True'])
    except Exception:
        r_middle_rejected = True
    combo_off_rejected = False
    try:
        load_cfg(PAIR_T_CFG, ['MODEL.HEAD.R_WITH_MIDGEOM_H', 'False'])
    except Exception:
        combo_off_rejected = True
    record('03_r_plus_middle_rejected_when_combo_off',
           r_middle_rejected and combo_off_rejected,
           {'pair_r_middle': r_middle_rejected,
            'pair_t_combo_off': combo_off_rejected})

    non_h = {
        'midgeom_b_single': [
            'MIDDLE_SUPERVISION.MODE', 'single',
            'MIDDLE_SUPERVISION.BLOCK_INDICES', '[]',
        ],
        'midgeom_g_fusion': [
            'MIDDLE_SUPERVISION.MODE', 'learnable_fusion',
        ],
        'midgeom_i_deepest': [
            'MIDDLE_SUPERVISION.MODE', 'deepest_projection',
            'MIDDLE_SUPERVISION.BLOCK_INDICES', '[11]',
        ],
        'midgeom_m_delta': [
            'MIDDLE_SUPERVISION.MODE', 'mean_delta_projection',
        ],
        'midgeom_n_proj': ['MIDDLE_SUPERVISION.GRAD_PROJECTION', 'True'],
        'midgeom_o_global': [
            'MIDDLE_SUPERVISION.DIRECTION_LOSS', 'gaussian_target_global',
        ],
        'wrong_weight': ['MODEL.HEAD.LOSS_FACTORS', '[1.0, 0.2]'],
        'consistency': ['CONSISTENCY.ENABLE', 'True'],
        'distill': ['DISTILL.ENABLE', 'True'],
        'joint_q': ['MODEL.HEAD.HEATMAP_LOSS', 'mse_joint_q'],
        'viewpoint': ['MIDDLE_SUPERVISION.DIRECTION_FRAME', 'viewpoint'],
        'combo_without_r': ['MODEL.HEAD.R_ENABLE', 'False'],
    }
    rejected = {}
    for label, opts in non_h.items():
        try:
            load_cfg(PAIR_T_CFG, opts)
            rejected[label] = False
        except Exception:
            rejected[label] = True
    record('04_non_h_combinations_rejected', all(rejected.values()), rejected)

    s_and_t_rejected = False
    try:
        load_cfg(PAIR_T_CFG, ['MODEL.HEAD.R_DYNAMIC_POSITION', 'True'])
    except Exception:
        s_and_t_rejected = True
    record('05_s_and_t_simultaneously_rejected', s_and_t_rejected)

    if c_t is None:
        _write(results, args.json)
        return 1

    # ------------------------------------------------------------------
    # Build models once for the remaining checks
    # ------------------------------------------------------------------
    model_t, c_t_built = build_model(c_t, seed=2025, pretrained=False)
    model_r, c_r_built = build_model(load_cfg(PAIR_R_CFG), seed=2025,
                                     pretrained=False)
    model_h, _ = build_model(load_cfg(MIDGEOM_H_CFG), seed=2025,
                             pretrained=False)
    model_t = model_t.to(device)
    targets = make_targets(c_t_built, batch=2, seed=11)
    targets_dev = {k: v.to(device) for k, v in targets.items()}
    images = torch.randn(2, 3, 448, 448, device=device)

    heatmap_head = model_t.heads[model_t.head_names.index('heatmap')]
    geom_head = model_t.heads[model_t.head_names.index('geom_dir')]
    record('heads_are_original_r_and_h',
           isinstance(heatmap_head, ViTPosePairRHead)
           and isinstance(geom_head, GeomDirectionHead)
           and geom_head.training_only is True
           and geom_head.supervision_mode == 'multi_layer_projection'
           and list(geom_head.block_indices) == H_BLOCKS
           and int(geom_head.feature_index) == 1,
           {'feature_index': int(geom_head.feature_index),
            'head_names': list(model_t.head_names)})

    whitelist_ok = (
        _BASELINE_TARGETS == ('heatmap',)
        and 'direction' in _RESEARCH_TARGETS
        and 'keypoints' not in _RESEARCH_TARGETS
        and 'keypoints' in model_t.head_target_keys
        and 'direction' in model_t.head_target_keys
        and 'heatmap' in model_t.head_target_keys
        and 'keypoints' in model_r.head_target_keys
        and 'direction' in model_r.head_target_keys
    )
    record('target_whitelist_research_direction_and_r_keypoints',
           whitelist_ok,
           {'t_keys': list(model_t.head_target_keys),
            'r_keys': list(model_r.head_target_keys),
            'research': list(_RESEARCH_TARGETS),
            'baseline': list(_BASELINE_TARGETS)})

    # 6. Each task receives its own targets
    missing = {}
    model_t.train()
    try:
        model_t(images, is_train=True, gpu=device,
                heatmap=targets_dev['heatmap'],
                direction=targets_dev['direction'])
        missing['r_without_keypoints'] = False
    except Exception:
        missing['r_without_keypoints'] = True
    try:
        model_t(images, is_train=True, gpu=device,
                heatmap=targets_dev['heatmap'],
                keypoints=targets_dev['keypoints'])
        missing['h_without_direction'] = False
    except Exception:
        missing['h_without_direction'] = True
    both_ok = False
    try:
        loss_full, items_full = model_t(
            images, is_train=True, gpu=device, **targets_dev)
        both_ok = _finite(loss_full) and 'hmap' in items_full \
            and 'geom_dir' in items_full
    except Exception as exc:  # noqa: BLE001
        items_full = {'error': str(exc)}
        loss_full = None
    record('06_tasks_receive_their_own_targets',
           missing['r_without_keypoints'] and missing['h_without_direction']
           and both_ok, {'missing': missing, 'items': list(items_full)
                         if isinstance(items_full, dict) else items_full})

    # 7. Pair-R forward uses only features[0]
    model_t.train()
    with torch.no_grad():
        feats_train = model_t.backbone(images)
    r_only0 = False
    r_detail = {'n_features': len(feats_train)}
    if len(feats_train) == 13:
        h_a = heatmap_head.decode(feats_train)
        scrambled = [feats_train[0]] + [
            torch.randn_like(feat) for feat in feats_train[1:]]
        h_b = heatmap_head.decode(scrambled)
        r_only0 = torch.equal(h_a, h_b) and tuple(feats_train[0].shape) == (
            2, 384, 28, 28)
        r_detail['max_abs'] = float((h_a - h_b).detach().abs().max())
    record('07_pair_r_uses_only_features0', r_only0, r_detail)

    # 8. H receives 12 direct block outputs, not final LN
    model_t.eval()
    with torch.no_grad():
        feats_eval = model_t.backbone(images)
    model_t.train()
    captured = {}
    handles = []
    for idx in H_BLOCKS:
        def _hook(i):
            def hook(module, inputs, output):
                captured[i] = output[0] if isinstance(output, tuple) else output
            return hook
        handles.append(
            model_t.backbone.model.blocks[idx].register_forward_hook(_hook(idx)))
    with torch.no_grad():
        feats_train = model_t.backbone(images)
    for handle in handles:
        handle.remove()
    h_maps_ok = (
        len(feats_eval) == 1
        and len(feats_train) == 13
        and all(tuple(feat.shape) == (2, 384, 28, 28) for feat in feats_train)
    )
    layer_match = True
    layer_vs_final = []
    if h_maps_ok:
        for i, idx in enumerate(H_BLOCKS):
            tokens = captured[idx][:, model_t.backbone.model.num_prefix_tokens:]
            mapped = tokens.transpose(1, 2).reshape(2, 384, 28, 28)
            if not torch.allclose(feats_train[1 + i], mapped, atol=0, rtol=0):
                layer_match = False
            layer_vs_final.append(
                float((feats_train[1 + i] - feats_train[0]).abs().max()))
        block12_is_not_final = layer_vs_final[-1] > 0
    else:
        block12_is_not_final = False
    record('08_h_receives_12_direct_block_outputs',
           h_maps_ok and layer_match and block12_is_not_final,
           {'n_train': len(feats_train), 'n_eval': len(feats_eval),
            'block12_vs_final_max': None if not layer_vs_final
            else layer_vs_final[-1]})

    # 9. 12 projection modules are independent
    projections = list(geom_head.depth_projections)
    ids = [id(module.proj.weight) for module in projections]
    independent = (
        len(projections) == 12
        and len(set(ids)) == 12
        and all(module.proj.bias is None for module in projections)
        and all(module.norm.elementwise_affine is False for module in projections)
        and all(tuple(module.proj.weight.shape) == (32, 384, 1, 1)
                for module in projections)
    )
    if independent:
        with torch.no_grad():
            before = [module.proj.weight.detach().clone()
                      for module in projections]
            projections[0].proj.weight.add_(1.0)
            changed = [
                float((module.proj.weight - before[i]).abs().max())
                for i, module in enumerate(projections)]
            projections[0].proj.weight.copy_(before[0])
        independent = changed[0] > 0 and all(v == 0.0 for v in changed[1:])
    else:
        changed = None
    record('09_twelve_projection_modules_independent', independent,
           {'n': len(projections), 'changed': changed})

    # 10. L_total = L_R + 0.1 L_geo, no double weighting
    model_t.train()
    cached = {}
    orig_backbone_forward = model_t.backbone.forward

    def _capture_backbone(x):
        out = orig_backbone_forward(x)
        cached['feats'] = out
        return out

    model_t.backbone.forward = _capture_backbone
    loss_full, items_full = model_t(
        images, is_train=True, gpu=device, **targets_dev)
    model_t.backbone.forward = orig_backbone_forward
    feats = cached['feats']
    l_r, r_items = heatmap_head(
        feats, heatmap=targets_dev['heatmap'],
        keypoints=targets_dev['keypoints'],
        direction=targets_dev['direction'])
    l_geo, g_items = geom_head(
        feats, heatmap=targets_dev['heatmap'],
        keypoints=targets_dev['keypoints'],
        direction=targets_dev['direction'])
    expected = l_r + 0.1 * l_geo
    loss_ok = (
        torch.allclose(loss_full, expected, atol=1e-6, rtol=1e-5)
        and torch.allclose(items_full['hmap'], l_r.detach(), atol=1e-6)
        and torch.allclose(items_full['geom_dir'], l_geo.detach(), atol=1e-6)
        and torch.allclose(items_full['r_pair_weighted'],
                           0.10 * items_full['r_pair'], atol=1e-6)
        and torch.allclose(items_full['r_assign_weighted'],
                           0.25 * items_full['r_assign'], atol=1e-6)
        and torch.allclose(
            items_full['hmap'],
            items_full['r_main'] + items_full['r_pair_weighted']
            + items_full['r_assign_weighted'], atol=1e-5)
        and 'geom_weighted' in items_full
        and torch.allclose(items_full['geom_weighted'],
                           0.1 * items_full['geom_dir'], atol=1e-6)
        and model_t.grad_projection is False
        and model_t.last_grad_terms is None
    )
    record('10_total_loss_equals_lr_plus_0p1_lgeo', loss_ok, {
        'total': float(loss_full.detach()),
        'l_r': float(l_r.detach()),
        'l_geo': float(l_geo.detach()),
        'expected': float(expected.detach()),
        'hmap': float(items_full['hmap']),
        'geom_dir': float(items_full['geom_dir']),
    })

    # 11-13. Gradients to backbone / H / R, no extra backward or projection
    model_t.zero_grad(set_to_none=True)
    model_t.train()
    images_g = images.detach().clone().requires_grad_(True)
    loss_g, _ = model_t(images_g, is_train=True, gpu=device, **targets_dev)
    loss_g.backward()
    backbone_grads = [
        p.grad for p in model_t.backbone.parameters() if p.grad is not None]
    backbone_ok = (
        bool(backbone_grads)
        and all(_finite(g) for g in backbone_grads)
        and any(float(g.abs().max()) > 0 for g in backbone_grads)
    )
    # Separate connectivity: main-only and aux-only both reach the backbone.
    model_t.zero_grad(set_to_none=True)
    feats_conn = model_t.backbone(images.detach())
    l_r_only, _ = heatmap_head(
        feats_conn, heatmap=targets_dev['heatmap'],
        keypoints=targets_dev['keypoints'])
    g_r = torch.autograd.grad(
        l_r_only, model_t.backbone.model.blocks[0].mlp.fc1.weight,
        retain_graph=True, allow_unused=True)[0]
    l_geo_only, _ = geom_head(
        feats_conn, heatmap=targets_dev['heatmap'],
        direction=targets_dev['direction'])
    g_h = torch.autograd.grad(
        l_geo_only, model_t.backbone.model.blocks[0].mlp.fc1.weight,
        retain_graph=False, allow_unused=True)[0]
    both_reach = (
        g_r is not None and _finite(g_r) and float(g_r.abs().max()) > 0
        and g_h is not None and _finite(g_h) and float(g_h.abs().max()) > 0
    )
    record('11_main_and_aux_both_backprop_to_backbone',
           backbone_ok and both_reach, {
               'backbone_ok': backbone_ok,
               'r_block0_grad': None if g_r is None else float(g_r.abs().max()),
               'h_block0_grad': None if g_h is None else float(g_h.abs().max()),
           })

    # Check 11 used autograd.grad after zero_grad; refill .grad for module checks.
    model_t.zero_grad(set_to_none=True)
    model_t.train()
    loss_g2, _ = model_t(images, is_train=True, gpu=device, **targets_dev)
    loss_g2.backward()
    proj_grads = [module.proj.weight.grad for module in projections]
    geom_grads = [p.grad for p in geom_head.parameters() if p.grad is not None]
    r_assign = [
        heatmap_head.context_norm.weight.grad,
        heatmap_head.context_fc1.weight.grad,
        heatmap_head.context_fc2.weight.grad,
        heatmap_head.local_proj.weight.grad,
        heatmap_head.head.weight.grad,
    ]
    grads_ok = (
        all(g is not None and _finite(g) and float(g.abs().max()) > 0
            for g in proj_grads)
        and bool(geom_grads) and all(_finite(g) for g in geom_grads)
        and any(float(g.abs().max()) > 0 for g in geom_grads)
        and all(g is not None and _finite(g) for g in r_assign)
        and float(heatmap_head.local_proj.weight.grad.abs().max()) > 0
        and float(heatmap_head.context_fc2.weight.grad.abs().max()) > 0
    )
    record('12_projection_geom_and_r_assignment_have_finite_grads', grads_ok, {
        'proj_grad_max': [None if g is None else float(g.abs().max())
                          for g in proj_grads],
        'local_proj': None if r_assign[3] is None
        else float(r_assign[3].abs().max()),
    })
    record('13_no_grad_projection_or_extra_backward',
           model_t.grad_projection is False
           and model_t.last_grad_terms is None
           and c_t_built.MIDDLE_SUPERVISION.GRAD_PROJECTION is False,
           {'grad_projection': model_t.grad_projection})

    # 14-15. train/eval/train hooks and eval aux skip
    hook_trace = []
    cache_trace = []
    for mode in ('train', 'eval', 'train', 'eval', 'train'):
        if mode == 'train':
            model_t.train()
        else:
            model_t.eval()
        hook_trace.append(len(model_t.backbone._aux_handles))
        with torch.no_grad():
            _ = model_t.backbone(images[:1])
        cache_trace.append({
            'capture': bool(model_t.backbone._aux_capture),
            'n_outputs': len(model_t.backbone._aux_outputs),
            'single': model_t.backbone._aux_output is not None,
        })
    hooks_ok = hook_trace == [12, 0, 12, 0, 12]
    cache_ok = all(
        (not item['capture']) and item['n_outputs'] == 0 and (not item['single'])
        for item in cache_trace)
    record('14_train_eval_switch_no_duplicate_hooks_or_cache',
           hooks_ok and cache_ok,
           {'hooks': hook_trace, 'cache': cache_trace})

    aux_calls = {'n': 0}
    orig_forward = geom_head.forward

    def _count_forward(*a, **k):
        aux_calls['n'] += 1
        return orig_forward(*a, **k)

    geom_head.forward = _count_forward
    model_t.eval()
    with torch.no_grad():
        out_eval = model_t(images[:1], is_train=False, gpu=device)
    geom_head.forward = orig_forward
    eval_ok = (
        aux_calls['n'] == 0
        and isinstance(out_eval, list) and len(out_eval) == 1
        and tuple(out_eval[0].shape) == (1, 11, 112, 112)
        and _finite(out_eval[0])
        and len(model_t.backbone._aux_handles) == 0
    )
    record('15_eval_aux_head_calls_are_zero', eval_ok, {
        'aux_calls': aux_calls['n'],
        'out_shape': None if not isinstance(out_eval, list)
        else tuple(out_eval[0].shape),
    })

    # 16. Shared backbone + R weights: T eval matches independent R
    model_r = model_r.to(device)
    model_r.backbone.load_state_dict(model_t.backbone.state_dict(), strict=True)
    model_r.heads[0].load_state_dict(heatmap_head.state_dict(), strict=True)
    model_t.eval()
    model_r.eval()
    with torch.no_grad():
        out_t = model_t(images, is_train=False, gpu=device)[0]
        out_r = model_r(images, is_train=False, gpu=device)[0]
    match_r = torch.equal(out_t, out_r)
    record('16_t_eval_matches_independent_r_with_shared_weights', match_r, {
        'max_abs': float((out_t - out_r).abs().max()),
    })

    # 17-19. strip, checkpoint, deployment alignment
    model_t.eval()
    with torch.no_grad():
        before_strip = model_t(images[:1], is_train=False, gpu=device)[0]
    stripped = model_t
    stripped.strip_training_only_heads()
    stripped.eval()
    with torch.no_grad():
        after_strip = stripped(images[:1], is_train=False, gpu=device)[0]
    record('17_strip_training_only_heads_keeps_eval_output',
           torch.equal(before_strip, after_strip)
           and stripped.head_names == ['heatmap']
           and isinstance(stripped.heads[0], ViTPosePairRHead),
           {'max_abs': float((before_strip - after_strip).abs().max()),
            'heads': list(stripped.head_names)})

    # Rebuild a fresh T for checkpointing; the previous one was stripped.
    model_ckpt, _ = build_model(c_t, seed=2025, pretrained=False)
    model_ckpt = model_ckpt.to(device)
    ckpt_ok = False
    ckpt_detail = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'pair_t.pth.tar')
        torch.save({'state_dict': model_ckpt.state_dict(),
                    'head_names': list(model_ckpt.head_names)}, path)
        fresh, _ = build_model(c_t, seed=7, pretrained=False)
        payload = torch.load(path, map_location='cpu')
        fresh.load_state_dict(payload['state_dict'], strict=True)
        fresh = fresh.to(device).eval()
        model_ckpt.eval()
        with torch.no_grad():
            a = model_ckpt(images[:1], is_train=False, gpu=device)[0]
            b = fresh(images[:1], is_train=False, gpu=device)[0]
        ckpt_ok = torch.equal(a, b) and payload['head_names'] == [
            'heatmap', 'geom_dir']
        ckpt_detail = {'max_abs': float((a - b).abs().max())}
    record('18_full_checkpoint_strict_reload', ckpt_ok, ckpt_detail)

    model_deploy, _ = build_model(c_t, seed=2025, pretrained=False)
    model_deploy.strip_training_only_heads()
    r_keys = set(model_r.state_dict().keys())
    d_keys = set(model_deploy.state_dict().keys())
    align_ok = r_keys == d_keys and all(
        model_r.state_dict()[k].shape == model_deploy.state_dict()[k].shape
        for k in r_keys)
    record('19_stripped_t_aligns_with_r_deployment_structure', align_ok, {
        'only_r': sorted(r_keys - d_keys)[:8],
        'only_t': sorted(d_keys - r_keys)[:8],
        'n_keys': len(r_keys),
    })

    # 20. FP32 / BF16 finite
    model_fp, _ = build_model(c_t, seed=2025, pretrained=False)
    model_fp = model_fp.to(device)
    model_fp.train()
    loss_fp, items_fp = model_fp(
        images, is_train=True, gpu=device, **targets_dev)
    model_fp.eval()
    with torch.no_grad():
        out_fp = model_fp(images, is_train=False, gpu=device)[0]
    fp_ok = _finite(loss_fp) and _finite(out_fp) and all(
        _finite(v) if torch.is_tensor(v) else True for v in items_fp.values())
    bf_ok = False
    bf_detail = {'fp32': fp_ok}
    if device.type == 'cuda':
        model_fp.train()
        with torch.autocast('cuda', enabled=True, dtype=torch.bfloat16):
            loss_bf, items_bf = model_fp(
                images, is_train=True, gpu=device, **targets_dev)
        model_fp.eval()
        with torch.no_grad(), torch.autocast(
                'cuda', enabled=True, dtype=torch.bfloat16):
            out_bf = model_fp(images, is_train=False, gpu=device)[0]
        bf_ok = (
            _finite(loss_bf) and _finite(out_bf)
            and all(_finite(v) if torch.is_tensor(v) else True
                    for v in items_bf.values())
        )
        bf_detail.update({
            'bf16_loss': float(loss_bf.detach()),
            'bf16_out_finite': _finite(out_bf),
        })
    else:
        bf_detail['reason'] = 'no CUDA BF16 device; coverage not claimed'
    record('20_fp32_and_bf16_artificial_tensors_finite',
           fp_ok and bf_ok, bf_detail)

    # 21. Params / FLOPs measured, not copied from theory
    model_cost, c_cost = build_model(c_t, seed=2025, pretrained=False)
    counts = parameter_counts(model_cost)
    model_r_cost, c_r_cost = build_model(load_cfg(PAIR_R_CFG), seed=2025,
                                         pretrained=False)
    counts_r = parameter_counts(model_r_cost)
    flops_device = torch.device('cpu')
    flops_t = count_flops(model_cost.cpu().eval(), c_cost, flops_device)
    flops_r = count_flops(model_r_cost.cpu().eval(), c_r_cost, flops_device)
    cost_ok = (
        counts['params_training_total'] == T_TRAIN_PARAMS
        and counts['params_inference_total'] == R_INFER_PARAMS
        and counts['params_training_only'] == H_TRAIN_ONLY
        and counts_r['params_inference_total'] == R_INFER_PARAMS
        and flops_t == T_INFER_FLOPS
        and flops_r == T_INFER_FLOPS
        and flops_t == flops_r
    )
    record('21_measured_train_infer_params_and_infer_flops', cost_ok, {
        't_train': counts['params_training_total'],
        't_infer': counts['params_inference_total'],
        't_train_only': counts['params_training_only'],
        'r_infer': counts_r['params_inference_total'],
        'flops_t': flops_t,
        'flops_r': flops_r,
        'theory_train': T_TRAIN_PARAMS,
        'theory_infer': R_INFER_PARAMS,
        'theory_flops': T_INFER_FLOPS,
    })

    # Initialization fairness (section 10)
    rng_r = None
    torch.manual_seed(2025)
    np.random.seed(2025)
    model_r_init, _ = build_model(load_cfg(PAIR_R_CFG), seed=2025,
                                  pretrained=False)
    rng_r = torch.random.get_rng_state().clone()
    torch.manual_seed(2025)
    np.random.seed(2025)
    model_t_init, _ = build_model(c_t, seed=2025, pretrained=False)
    rng_t = torch.random.get_rng_state().clone()
    torch.manual_seed(2025)
    np.random.seed(2025)
    model_h_init, _ = build_model(load_cfg(MIDGEOM_H_CFG), seed=2025,
                                  pretrained=False)
    bb_ok, bb_detail = _state_equal(
        model_r_init.backbone, model_t_init.backbone)
    rh_ok, rh_detail = _state_equal(model_r_init.heads[0], model_t_init.heads[0])
    hh_ok, hh_detail = _state_equal(model_h_init.heads[1], model_t_init.heads[1])
    rng_ok = torch.equal(rng_r, rng_t)
    # Independent modules must not share storage.
    proj_ptrs = [module.proj.weight.data_ptr()
                 for module in model_t_init.heads[1].depth_projections]
    no_share = len(set(proj_ptrs)) == 12
    record('init_backbone_and_r_head_match_r_h_head_matches_h',
           bb_ok and rh_ok and hh_ok and rng_ok and no_share, {
               'backbone': bb_detail, 'r_head': rh_detail, 'h_head': hh_detail,
               'rng_match_after_build': rng_ok, 'projection_storage_unique': no_share,
           })

    results['all_pass'] = results['n_pass'] == results['n_total']
    print(f"{results['n_pass']}/{results['n_total']} passed")
    _write(results, args.json)
    return 0 if results['all_pass'] else 1


def _write(results, path):
    if not path:
        return
    out = path if os.path.isabs(path) else os.path.join(ROOT, path)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(results, handle, indent=2, default=str)


if __name__ == '__main__':
    raise SystemExit(main())
