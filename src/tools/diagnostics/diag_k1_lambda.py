"""K1 lambda sensitivity diagnostic (diagnostic only, no training).

Uses the existing K1 pre-training gradient probe on the same 32 fixed frames,
same crop/augmentation seeds and same student initialisation:

* initialization student (official DeiT III-S/16 + seed-2025 head init)
* converged zznet_v1.1 seed-2025 reference model

The per-batch gradient norms and GT/KD cosine statistics already stored in
results/diagnostics/k1_precheck/gradient_probe_*.json are reused analytically
for every candidate lambda (no extra forward/backward for those tables).

A separate single pass recomputes per-parameter g_GT and g_KD once for the
converged reference (the only missing information) to simulate one offline
AdamW step per micro-batch from the matching seed-2025 checkpoint optimizer
state; the model is never updated.  The initialization run has no matching
optimizer state, which is recorded as a limitation.

No HIL data, no training, no reported table, no modification of the K1 config.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import hashlib
import json
import math
import os
import os.path as osp
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import _init_paths
import diag_lib as D
import diag_p_common as C
from diag_k1_precheck import (
    _bchw, _heatmap_generator, _load_train, _module_parameter_groups,
    _normalize_tensor_hwc, _prepare_batch, _sha256,
)
from diag_p4_distill import V11TrainAugmenter
from nets.build import build_spnv2
from nets.loss.heatmap_loss import _weighted_heatmap_mse
from utils.distill import build_teacher_ensemble, preserve_rng_state

SEEDS = (2025, 2026, 2027)
LAMBDAS = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
GROUPS = ('full', 'backbone', 'backbone_last_block', 'head', 'head_final_1x1')
EPS = 1e-12


def _load_json(path):
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {'n': 0, 'mean': None, 'median': None, 'p95': None, 'max': None}
    return {
        'n': int(values.size),
        'mean': float(values.mean()),
        'median': float(np.median(values)),
        'p95': float(np.percentile(values, 95)),
        'max': float(values.max()),
    }


def _combined_metrics(n_gt, n_kd, cos, lam, limit, full_n_gt, full_n_tot,
                      eps=EPS):
    """Analytic joint-gradient metrics from |g_gt|, |g_kd| and cosine."""
    dot = float(cos) * n_gt * n_kd
    n_tot_unscaled = math.sqrt(max(0.0, n_gt * n_gt + 2.0 * lam * dot
                                   + lam * lam * n_kd * n_kd))
    n_joint = n_tot_unscaled / (1.0 + lam)
    n_diff_unscaled = math.sqrt(max(
        0.0, n_gt * n_gt + n_kd * n_kd - 2.0 * dot))
    n_diff = (lam / (1.0 + lam)) * n_diff_unscaled
    cos_joint_gt = (n_gt * n_gt + lam * dot) / max(
        n_gt * n_tot_unscaled, eps)
    cos_joint_gt = float(np.clip(cos_joint_gt, -1.0, 1.0))
    # Global gradient clipping uses the full-model gradient norm.
    c_gt = limit / (full_n_gt + 1e-6) if full_n_gt > limit else 1.0
    c_jt = limit / (full_n_tot + 1e-6) if full_n_tot > limit else 1.0
    # Clipped effective change for this module.
    dot_mod_joint_gt = (n_gt * n_gt + lam * dot) / (1.0 + lam)
    n_diff_clipped = math.sqrt(max(
        0.0,
        (c_jt * n_joint) ** 2 + (c_gt * n_gt) ** 2
        - 2.0 * c_jt * c_gt * dot_mod_joint_gt))
    denom_gt = max(c_gt * n_gt, eps)
    denom_joint = max(c_jt * n_joint, eps)
    return {
        'teacher_share': float((lam * n_kd) / max(n_gt + lam * n_kd, eps)),
        'joint_norm': float(n_joint),
        'joint_over_gt_norm': float(n_joint / max(n_gt, eps)),
        'effective_grad_change_rel_gt': float(n_diff / max(n_gt, eps)),
        'effective_grad_change_rel_joint': float(n_diff / max(n_joint, eps)),
        'cosine_joint_vs_gt': float(cos_joint_gt),
        'angle_joint_vs_gt_deg': float(np.degrees(np.arccos(cos_joint_gt))),
        'clip_gt_factor': float(c_gt),
        'clip_joint_factor': float(c_jt),
        'joint_norm_over_gt_norm_clipped': float(
            denom_joint / max(denom_gt, eps)),
        'effective_grad_change_rel_gt_clipped': float(
            n_diff_clipped / denom_gt),
        'effective_grad_change_rel_joint_clipped': float(
            n_diff_clipped / max(denom_joint, eps)),
    }


def analytic_sensitivity(precheck_dir, lambdas, limit):
    out = {}
    for tag in ('initialization', 'converged_v11_seed2025'):
        path = Path(precheck_dir) / f'gradient_probe_{tag}.json'
        if not path.is_file():
            raise FileNotFoundError(path)
        data = _load_json(path)
        rows = []
        for batch_index, batch in enumerate(data['batches']):
            for group in GROUPS:
                n_gt = float(batch[f'{group}_grad_norm_gt'])
                n_kd = float(batch[f'{group}_grad_norm_kd'])
                cos = float(batch[f'{group}_grad_cosine_gt_kd'])
                # Full-model norms are required for clipping factors.
                full_n_gt = float(batch['full_grad_norm_gt'])
                full_n_kd = float(batch['full_grad_norm_kd'])
                full_cos = float(batch['full_grad_cosine_gt_kd'])
                full_dot = full_cos * full_n_gt * full_n_kd
                for lam in lambdas:
                    full_n_tot = math.sqrt(max(
                        0.0, full_n_gt * full_n_gt
                        + 2.0 * lam * full_dot
                        + lam * lam * full_n_kd * full_n_kd)) / (1.0 + lam)
                    metrics = _combined_metrics(
                        n_gt, n_kd, cos, lam, limit, full_n_gt, full_n_tot)
                    row = {
                        'state': tag,
                        'lambda': float(lam),
                        'batch': int(batch_index),
                        'module': group,
                        'positions': batch.get('positions'),
                        'filenames': batch.get('filenames'),
                    }
                    row.update(metrics)
                    rows.append(row)
        out[tag] = rows
    return out


def _aggregate(rows):
    summary = {}
    state_tags = sorted({row['state'] for row in rows})
    metric_keys = [k for k in rows[0].keys()
                   if k not in ('state', 'lambda', 'batch', 'module',
                                'positions', 'filenames')]
    for tag in state_tags:
        summary[tag] = {}
        for lam in sorted({row['lambda'] for row in rows
                           if row['state'] == tag}):
            summary[tag][f'{lam:g}'] = {}
            for group in GROUPS:
                sub = [row for row in rows
                       if row['state'] == tag and row['lambda'] == lam
                       and row['module'] == group]
                summary[tag][f'{lam:g}'][group] = {
                    key: _stats([row[key] for row in sub])
                    for key in metric_keys
                }
    return summary


def _load_model_weights(cfg, path, device):
    with preserve_rng_state():
        init_cfg = cfg.clone()
        init_cfg.defrost()
        init_cfg.MODEL.BACKBONE.PRETRAINED = None
        init_cfg.MODEL.PRETRAIN_FILE = None
        init_cfg.freeze()
        model = build_spnv2(init_cfg)
        state = torch.load(str(path), map_location='cpu', weights_only=False)
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


def _optimizer_state_to_device(optimizer_state, device):
    step = optimizer_state['state'][0]['step']
    step_value = int(step.item()) if torch.is_tensor(step) else int(step)
    old_m, old_v = [], []
    for key in range(len(optimizer_state['state'])):
        entry = optimizer_state['state'][key]
        old_m.append(entry['exp_avg'].to(device=device, dtype=torch.float32))
        old_v.append(entry['exp_avg_sq'].to(device=device, dtype=torch.float32))
    return old_m, old_v, step_value


def _adamw_update_from_grad(param, grad, old_m, old_v, group, step_value):
    beta1, beta2 = group['betas']
    eps = float(group['eps'])
    lr = float(group['lr'])
    wd = float(group['weight_decay'])
    step = step_value + 1
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    m = old_m * beta1 + (1.0 - beta1) * grad
    v = old_v * beta2 + (1.0 - beta2) * (grad * grad)
    denom = torch.sqrt(v) / math.sqrt(bc2) + eps
    update = -(lr * wd) * param.detach().float() - (lr / bc1) * (m / denom)
    return update


def adamw_simulation(args, cfg, manifest, lambdas):
    weights = D.resolve_path(str(args.converged_weights))
    checkpoint = D.resolve_path(str(args.optimizer_checkpoint))
    if not weights.is_file() or not checkpoint.is_file():
        raise FileNotFoundError(f'{weights} or {checkpoint} missing')
    split, _ = _load_train(cfg)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    generator = _heatmap_generator(cfg)
    indices = [int(i) for i in manifest['selection']['indices']]
    positions = [int(i) for i in manifest['gradient_subset']['positions']]
    batch_frames = int(manifest['gradient_probe_setting']['gradient_batch_frames'])

    student = _load_model_weights(cfg, weights, args.device)
    ck = torch.load(str(checkpoint), map_location='cpu', weights_only=False)
    if 'optimizer' not in ck:
        raise ValueError('checkpoint has no optimizer state')
    opt = ck['optimizer']
    if len(opt['param_groups']) != 1:
        raise ValueError('expected one optimizer param group')
    group = dict(opt['param_groups'][0])
    params = [p for p in student.parameters() if p.requires_grad]
    if len(opt['state']) != len(params):
        raise ValueError(
            f'optimizer state has {len(opt["state"])} entries; '
            f'model has {len(params)} trainable params')
    old_m, old_v, step_value = _optimizer_state_to_device(opt, args.device)
    groups = _module_parameter_groups(student, params)
    # Check weight equality between model_final and checkpoint state_dict.
    state_diff = 0.0
    if 'state_dict' in ck:
        for key, value in student.state_dict().items():
            if key in ck['state_dict']:
                diff = float((value.detach().cpu().float()
                              - ck['state_dict'][key].float()).abs().max())
                state_diff = max(state_diff, diff)

    with preserve_rng_state():
        teachers = build_teacher_ensemble(cfg, device=args.device)
    augmenter = V11TrainAugmenter(cfg, args.device, args.aug_seed, split_id=0)
    augmenter.prepare_gates(len(indices))

    rows = []
    cross = []
    existing_path = Path(args.precheck_dir) / 'gradient_probe_converged_v11_seed2025.json'
    existing = _load_json(existing_path) if existing_path.is_file() else None
    for batch_index, start in enumerate(range(0, len(positions), batch_frames)):
        batch_positions = positions[start:start + batch_frames]
        items = _prepare_batch(cfg, split, indices, batch_positions, camera,
                               xyz, generator, args.aug_seed, args.load_workers)
        clean_crops = [it['crop'] for it in items]
        _, mean_hm = teachers.forward_with_members(
            _bchw(clean_crops), device=args.device)
        teacher_hm = mean_hm.detach()
        student_crops = augmenter.augment_batch(
            clean_crops, [it['bbox'] for it in items], batch_positions)
        images = _normalize_tensor_hwc(student_crops).to(args.device)
        gt_hm = torch.from_numpy(
            np.stack([it['gt_hm'] for it in items], axis=0)).float().to(
                args.device)
        with torch.enable_grad():
            features = student.backbone(images)
            features = student.neck(features)
            hm = student.heads[0].decode(features)
            loss_gt = _weighted_heatmap_mse(hm, gt_hm, None)
            loss_kd = _weighted_heatmap_mse(hm, teacher_hm, None)
            param_list = [p for p in student.parameters() if p.requires_grad]
            g_gt = torch.autograd.grad(loss_gt, param_list, retain_graph=True,
                                       allow_unused=True)
            g_kd = torch.autograd.grad(loss_kd, param_list, retain_graph=False,
                                       allow_unused=True)
        # Cross-check recomputed full-model stats against the saved probe.
        if existing is not None and batch_index < len(existing['batches']):
            saved = existing['batches'][batch_index]
            n_gt = math.sqrt(sum(float((g.float() ** 2).sum()) for g in g_gt
                                 if g is not None))
            n_kd = math.sqrt(sum(float((g.float() ** 2).sum()) for g in g_kd
                                 if g is not None))
            dot = sum(float((a.float() * b.float()).sum())
                      for a, b in zip(g_gt, g_kd)
                      if a is not None and b is not None)
            cos = dot / max(n_gt * n_kd, EPS)
            cross.append({
                'batch': batch_index,
                'recomputed_norm_gt': n_gt,
                'saved_norm_gt': float(saved['full_grad_norm_gt']),
                'abs_diff_norm_gt': abs(n_gt - float(saved['full_grad_norm_gt'])),
                'recomputed_norm_kd': n_kd,
                'saved_norm_kd': float(saved['full_grad_norm_kd']),
                'abs_diff_norm_kd': abs(n_kd - float(saved['full_grad_norm_kd'])),
                'recomputed_cos': cos,
                'saved_cos': float(saved['full_grad_cosine_gt_kd']),
                'abs_diff_cos': abs(cos - float(saved['full_grad_cosine_gt_kd'])),
            })

        # Simpler dedicated local pass for clean per-batch reporting.
        local = {
            lam: {g: {'norm_gt': 0.0, 'norm_joint': 0.0, 'dot': 0.0,
                      'diff2': 0.0} for g in GROUPS}
            for lam in lambdas
        }
        with torch.no_grad():
            for idx, param in enumerate(params):
                gg = g_gt[idx] if g_gt[idx] is not None else torch.zeros_like(param)
                gk = g_kd[idx] if g_kd[idx] is not None else torch.zeros_like(param)
                gg = gg.detach().float()
                gk = gk.detach().float()
                p = param.detach().float()
                upd_gt = _adamw_update_from_grad(
                    p, gg, old_m[idx], old_v[idx], group, step_value)
                gt_norm2 = float((upd_gt * upd_gt).sum().item())
                mods = [g for g in GROUPS if idx in groups[g]]
                for lam in lambdas:
                    gt = (gg + lam * gk) / (1.0 + lam)
                    upd_jt = _adamw_update_from_grad(
                        p, gt, old_m[idx], old_v[idx], group, step_value)
                    jt_norm2 = float((upd_jt * upd_jt).sum().item())
                    dotv = float((upd_gt * upd_jt).sum().item())
                    diff2 = float(((upd_jt - upd_gt) ** 2).sum().item())
                    for g in mods:
                        local[lam][g]['norm_gt'] += gt_norm2
                        local[lam][g]['norm_joint'] += jt_norm2
                        local[lam][g]['dot'] += dotv
                        local[lam][g]['diff2'] += diff2
        for lam in lambdas:
            for g in GROUPS:
                a = local[lam][g]
                update_norm_gt = math.sqrt(max(0.0, a['norm_gt']))
                update_norm_jt = math.sqrt(max(0.0, a['norm_joint']))
                cos_upd = a['dot'] / max(update_norm_gt * update_norm_jt, EPS)
                cos_upd = float(np.clip(cos_upd, -1.0, 1.0))
                rows.append({
                    'lambda': float(lam),
                    'batch': int(batch_index),
                    'module': g,
                    'positions': batch_positions,
                    'update_norm_gt': update_norm_gt,
                    'update_norm_joint': update_norm_jt,
                    'update_magnitude_ratio': update_norm_jt / max(
                        update_norm_gt, EPS),
                    'update_cosine_joint_vs_gt': cos_upd,
                    'update_angle_deg': float(np.degrees(np.arccos(cos_upd))),
                    'update_change_rel_gt': math.sqrt(max(0.0, a['diff2']))
                    / max(update_norm_gt, EPS),
                    'update_change_rel_joint': math.sqrt(max(0.0, a['diff2']))
                    / max(update_norm_jt, EPS),
                })
        print(f'K1 lambda adamw: batch {batch_index + 1}/'
              f'{len(range(0, len(positions), batch_frames))}', flush=True)

    batch_frame = pd.DataFrame(rows)
    summary = {
        'weights': str(weights),
        'weights_sha256': _sha256(weights),
        'optimizer_checkpoint': str(checkpoint),
        'optimizer_checkpoint_sha256': _sha256(checkpoint),
        'model_checkpoint_state_max_abs_diff': state_diff,
        'optimizer': {
            'param_groups': [
                {k: v for k, v in group.items() if k != 'params'}],
            'step_before': step_value,
            'state_entries': len(opt['state']),
            'note': ('offline one-step AdamW from the stored epoch-30 seed-2025 '
                     'checkpoint state; lr/betas/eps/weight_decay copied from '
                     'the checkpoint; model parameters are not modified'),
        },
        'positions': positions,
        'batch_frames': batch_frames,
        'batches': rows,
        'summary': {},
        'cross_check_vs_saved_probe': cross,
        'requested_lambdas': list(lambdas),
        'evaluated_lambdas': [f'{x:g}' for x in lambdas],
        'limitations': [
            'Initialization student has no matching optimizer state; AdamW '
            'simulation is reported for the converged v1.1 reference only.',
            'AdamW simulation uses the gradient_probe micro-batch of 4 frames '
            'and the stored final-training optimizer state/lr, not a fresh '
            'training sequence.',
            'Gradient probe precision is FP32 with micro-batch 4; training '
            'uses BF16 autocast and batch 32. Compare ratios/cosines, not '
            'absolute norms.',
        ],
    }
    keys = ['update_norm_gt', 'update_norm_joint', 'update_magnitude_ratio',
            'update_cosine_joint_vs_gt', 'update_angle_deg',
            'update_change_rel_gt', 'update_change_rel_joint']
    for lam in lambdas:
        summary['summary'][f'{lam:g}'] = {}
        for g in GROUPS:
            sub = [row for row in rows if row['lambda'] == lam
                   and row['module'] == g]
            summary['summary'][f'{lam:g}'][g] = {
                key: _stats([row[key] for row in sub]) for key in keys}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg', default='configs/active/zznet-S-k1-kd.yaml')
    parser.add_argument('--precheck-dir',
                        default='results/diagnostics/k1_precheck')
    parser.add_argument('--converged-weights',
                        default='checkpoints/zznet-S_baseline_v1_noflip_shift_261213_seed2025/model_final.pth.tar')
    parser.add_argument('--optimizer-checkpoint',
                        default='checkpoints/zznet-S_baseline_v1_noflip_shift_261213_seed2025/checkpoint.pth.tar')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--load-workers', type=int, default=4)
    parser.add_argument('--aug-seed', type=int, default=20261217)
    parser.add_argument('--skip-adamw', action='store_true')
    parser.add_argument('--out', default='results/diagnostics/k1_lambda_sensitivity')
    args = parser.parse_args()

    from config import cfg, update_config
    run_cfg = cfg.clone()
    update_config(run_cfg, SimpleNamespace(cfg=args.cfg, opts=[]))
    outdir = Path(args.out)
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(
            f'output directory exists and is non-empty: {outdir}')
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = _load_json(Path(args.precheck_dir) / 'manifest.json')
    limit = float(run_cfg.TRAIN.CLIP_GRAD_NORM)
    lambdas = list(LAMBDAS)
    analytic_rows = analytic_sensitivity(args.precheck_dir, lambdas, limit)
    all_rows = analytic_rows['initialization'] + analytic_rows['converged_v11_seed2025']
    frame = pd.DataFrame([{
        **row,
        'positions': json.dumps(row['positions']),
        'filenames': json.dumps(row['filenames']),
    } for row in all_rows])
    frame.to_csv(outdir / 'per_batch_metrics.csv', index=False)

    payload = {
        'version': 'diag-k1-lambda-v1-20261217',
        'purpose': 'K1 lambda sensitivity diagnostic (synthetic data only, no training)',
        'precheck_manifest': {
            'path': str(Path(args.precheck_dir) / 'manifest.json'),
            'sha256': _sha256(Path(args.precheck_dir) / 'manifest.json'),
        },
        'precheck_gradient_probe': {
            'initialization': {
                'path': str(Path(args.precheck_dir) /
                            'gradient_probe_initialization.json'),
                'sha256': _sha256(Path(args.precheck_dir) /
                                  'gradient_probe_initialization.json'),
            },
            'converged_v11_seed2025': {
                'path': str(Path(args.precheck_dir) /
                            'gradient_probe_converged_v11_seed2025.json'),
                'sha256': _sha256(Path(args.precheck_dir) /
                                  'gradient_probe_converged_v11_seed2025.json'),
            },
        },
        'lambdas': lambdas,
        'clip_grad_norm_limit': limit,
        'analytic_source': ('per-batch g_gt/g_kd norms and GT/KD cosine from '
                            'the existing K1 precheck gradient probes; '
                            'candidate lambdas are linear combinations, no '
                            'extra forward/backward for analytic tables'),
        'framing_note': ('teacher_share = lambda*|g_kd|/(|g_gt|+lambda*|g_kd|); '
                         'effective change = |g_joint-g_gt|/|g_gt| with '
                         'g_joint=(g_gt+lambda*g_kd)/(1+lambda); clipped '
                         'uses the global full-model gradient norm limit'),
        'definitions': {
            'teacher_share': 'lambda*||g_KD||/(||g_GT||+lambda*||g_KD||)',
            'effective_grad_change_rel_gt': '||g_total-g_GT||/||g_GT||',
            'cosine_joint_vs_gt': 'cos(g_total, g_GT)',
            'clipped': 'both pure-GT and joint gradients scaled by global clipping factor',
        },
        'summary': _aggregate(all_rows),
        'adamw_simulation': None,
        'limitations': [
            'Analytic lambda metrics reuse the saved 8 micro-batch (4 frames) '
            'gradient probes; same fixed 32 frames, same crop/augmentation '
            'seeds and same student initialization as the K1 precheck.',
            'Gradient probe precision is FP32 with micro-batch 4; training '
            'uses BF16 autocast and batch 32.',
        ],
    }
    if not args.skip_adamw:
        adamw = adamw_simulation(args, run_cfg, manifest, lambdas)
        payload['adamw_simulation'] = adamw
        pd.DataFrame([{
            **row,
            'positions': json.dumps(row['positions']),
        } for row in adamw['batches']]).to_csv(
            outdir / 'adamw_per_batch.csv', index=False)
    D.write_json(outdir / 'summary.json', C.json_safe(payload))
    print(json.dumps({
        'out': str(outdir),
        'lambdas': lambdas,
        'adamw_included': payload['adamw_simulation'] is not None,
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
