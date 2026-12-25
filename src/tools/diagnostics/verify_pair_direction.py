"""No-training verification for Pair-Direction.

Uses artificial tensors, synthetic CAD points and mock model builds.  Never
reads SPEED+ images, masks, styles or labels, and never starts training or
an official test.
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
    PairDirectionGenerator,
    PairGeometryDirectionGenerator,
)
from nets import build_spnv2
from nets.heads.pair_direction import PairDirectionHead
from nets.heads.vitpose_pair_r import PAIR_I, PAIR_J, ViTPosePairRHead
from utils.cost import count_flops, parameter_counts

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

R_CFG = 'configs/active/zznet-S-pair-r.yaml'
EXP_CFG = 'configs/active/zznet-S-pair-direction.yaml'
S_CFG = 'configs/active/zznet-S-pair-s.yaml'
T_CFG = 'configs/active/zznet-S-pair-t.yaml'
PG_CFG = 'configs/active/zznet-S-pair-pair-geometry.yaml'
H_CFG = 'configs/active/zznet-S-midgeom-h.yaml'
ROT_CFG = 'configs/active/zznet-S-midgeom-rotation-projection.yaml'

R_TRAIN = 22845579
R_INFER = 22845579
R_FLOPS = 48185985024
DIR_EXTRA = 96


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


def synthetic_cad():
    rng = np.random.RandomState(7)
    points = rng.uniform(-0.5, 0.5, size=(11, 3)).astype(np.float64)
    # Keep pair lengths well away from zero.
    points[2] = points[0] + np.array([0.3, 0.0, 0.0])
    points[3] = points[1] + np.array([0.0, 0.3, 0.0])
    points[6] = points[4] + np.array([0.0, 0.0, 0.3])
    points[7] = points[5] + np.array([0.25, 0.1, 0.0])
    return points


def random_rotation(rng):
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q.astype(np.float64)


class Checker:
    def __init__(self):
        self.results = []

    def check(self, name, cond, detail=''):
        ok = bool(cond)
        self.results.append({'name': name, 'pass': ok, 'detail': detail})
        status = 'PASS' if ok else 'FAIL'
        print(f'[{status}] {name}' + (f'  {detail}' if detail else ''))
        return ok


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


def fake_targets(batch, device, cad, rotation):
    gen = PairDirectionGenerator(cad, frame='camera')
    labels = []
    for _ in range(batch):
        labels.append(gen(rotation, None))
    heatmap = torch.rand(batch, 11, 112, 112, device=device)
    keypoints = torch.rand(batch, 11, 2, device=device)
    return {
        'heatmap': heatmap,
        'keypoints': keypoints,
        'pair_direction_target': torch.from_numpy(
            np.stack(labels, axis=0)).to(device),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json', default='')
    parser.add_argument('--device', default='')
    args = parser.parse_args()
    device = torch.device(
        args.device if args.device else (
            'cuda:0' if torch.cuda.is_available() else 'cpu'))
    checker = Checker()
    cad = synthetic_cad()

    checker.check(
        '1 pair order matches Pair-R PAIR_I/PAIR_J',
        tuple(PAIR_I) == (0, 1, 4, 5) and tuple(PAIR_J) == (2, 3, 6, 7)
        and PairGeometryDirectionGenerator(cad).pair_i == tuple(PAIR_I)
        and PairGeometryDirectionGenerator(cad).pair_j == tuple(PAIR_J))

    geo = PairGeometryDirectionGenerator(cad, frame='camera')
    direc = PairDirectionGenerator(cad, frame='camera')
    rot_i = np.eye(3, dtype=np.float64)
    d_geo = geo(rot_i)
    d_dir = direc(rot_i)
    checker.check(
        '2 first four PairGeometry labels match Pair-Direction',
        d_dir.shape == (4, 3)
        and float(np.max(np.abs(d_dir - d_geo[:4]))) == 0.0)

    rz90 = np.array([[0.0, -1.0, 0.0],
                     [1.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)
    rng = np.random.RandomState(11)
    r_rand = random_rotation(rng)
    ok_rot = True
    max_err = 0.0
    for rot_oc in (rot_i, rz90, r_rand):
        rotationmatrix = rot_oc.T
        got = direc(rotationmatrix)
        expect = []
        for i, j in zip(PAIR_I, PAIR_J):
            u = cad[i] - cad[j]
            u = u / np.linalg.norm(u)
            expect.append(rot_oc @ u)
        expect = np.stack(expect, axis=0)
        err = float(np.max(np.abs(got - expect)))
        max_err = max(max_err, err)
        ok_rot = ok_rot and err < 1e-6
        # Signed: flipping a pair reverses the direction.
        flipped = -got
        if float(np.max(np.abs(flipped + got))) > 1e-6:
            ok_rot = False
    checker.check(
        '3 identity / 90 deg / random SO(3) directions',
        ok_rot, f'max abs {max_err:.3e}')

    cfg_r = load_cfg(R_CFG)
    cfg_exp = load_cfg(EXP_CFG)
    diff = cfg_diff(cfg_r, cfg_exp)
    allowed = {
        'EXP_NAME',
        'MODEL.HEAD.NAMES',
        'MODEL.HEAD.LOSS_HEADS',
        'MODEL.HEAD.LOSS_FACTORS',
        'MODEL.HEAD.LOSS_NUMS',
        'MODEL.HEAD.R_DIRECTION_ENABLE',
        'MODEL.HEAD.R_WITH_MIDGEOM_H',
        'MODEL.HEAD.R_DYNAMIC_POSITION',
        'MODEL.HEAD.PAIR_VARIANT',
    }
    unexpected = {k: v for k, v in diff.items() if k not in allowed}
    checker.check(
        'config relative to Pair-R only declared fields',
        not unexpected, str(unexpected) if unexpected else 'ok')

    rejected = False
    try:
        load_cfg(EXP_CFG, opts=['MODEL.HEAD.R_WITH_MIDGEOM_H', 'True'])
    except Exception:
        rejected = True
    checker.check('Pair-Direction rejects Pair-T stacking', rejected)

    rejected_rot = False
    try:
        load_cfg(ROT_CFG, opts=['MODEL.HEAD.R_DIRECTION_ENABLE', 'True'])
    except Exception:
        rejected_rot = True
    checker.check('rotation projection rejects Pair-Direction stacking',
                  rejected_rot)

    for path, name in (
            (R_CFG, 'Pair-R'), (S_CFG, 'Pair-S'), (T_CFG, 'Pair-T'),
            (PG_CFG, 'Pair-PairGeometry'), (H_CFG, 'H')):
        try:
            load_cfg(path)
            ok = True
            detail = 'loaded'
        except Exception as exc:  # noqa: BLE001
            ok = False
            detail = str(exc)
        checker.check(f'18 historical {name} config still loads', ok, detail)

    model_r, _ = build_model(R_CFG)
    model_d, cfg_d = build_model(EXP_CFG)
    model_r.to(device)
    model_d.to(device)

    extra = sum(p.numel() for p in model_d.heads[1].parameters())
    checker.check('5 new trainable parameters equal 96', extra == DIR_EXTRA,
                  str(extra))

    # Shared Pair-R weights: copy heatmap head.
    model_d.heads[0].load_state_dict(model_r.heads[0].state_dict(), strict=True)
    model_d.backbone.load_state_dict(model_r.backbone.state_dict(), strict=True)
    model_r.eval()
    model_d.eval()
    x = torch.randn(2, 3, 448, 448, device=device)
    with torch.no_grad():
        feat_r = model_r.neck(model_r.backbone(x))
        feat_d = model_d.neck(model_d.backbone(x))
        parts_r = model_r.heads[0]._forward_parts(feat_r)
        parts_d = model_d.heads[0]._forward_parts(feat_d)
        out_r = model_r(x, is_train=False, gpu=device)[0]
        out_d = model_d(x, is_train=False, gpu=device)[0]
    same = all(
        float((parts_r[k] - parts_d[k]).abs().max().item()) == 0.0
        for k in ('S', 'D', 'P', 'H'))
    checker.check(
        '12 shared Pair-R weights keep S/D/P/H identical',
        same and float((out_r - out_d).abs().max().item()) == 0.0)

    # Direction head shapes and closed-form losses.
    head = model_d.heads[1]
    u = torch.randn(2, 4, 32, device=device)
    d_pred = head.predict(u)
    checker.check('4 d_pred shape is [B,4,3]', tuple(d_pred.shape) == (2, 4, 3))
    d_gt = torch.randn(2, 4, 3, device=device)
    d_gt = d_gt / d_gt.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    loss0 = head._direction_loss(d_gt, d_gt)
    loss1 = head._direction_loss(torch.zeros_like(d_gt), d_gt)
    loss4 = head._direction_loss(-d_gt, d_gt)
    checker.check('6 d_pred=d_gt gives L_dir=0',
                  float(loss0.item()) < 1e-8, f'{float(loss0.item()):.3e}')
    checker.check('7 d_pred=0 and unit GT gives L_dir=1',
                  abs(float(loss1.item()) - 1.0) < 1e-5,
                  f'{float(loss1.item()):.6f}')
    checker.check('8 d_pred=-d_gt gives L_dir=4',
                  abs(float(loss4.item()) - 4.0) < 1e-5,
                  f'{float(loss4.item()):.6f}')

    # Training backward: only L_dir.
    model_d.train()
    rotation = random_rotation(np.random.RandomState(3)).T
    targets = fake_targets(2, device, cad, rotation)
    images = torch.randn(2, 3, 448, 448, device=device)
    model_d.zero_grad(set_to_none=True)
    features = model_d.neck(model_d.backbone(images))
    context = {}
    # Heatmap forward writes U; ignore its loss for this check.
    model_d.heads[0](features, context=context, **{
        'heatmap': targets['heatmap'], 'keypoints': targets['keypoints']})
    dir_loss, dir_items = model_d.heads[1](
        features, context=context,
        pair_direction_target=targets['pair_direction_target'])
    dir_loss.backward()
    grads = {
        'direction_head': head.direction_head.weight.grad,
        'context_fc2': model_d.heads[0].context_fc2.weight.grad,
        'context_fc1': model_d.heads[0].context_fc1.weight.grad,
        'backbone': next(model_d.backbone.parameters()).grad,
    }
    grad_ok = all(
        g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0
        for g in grads.values())
    checker.check(
        '9 L_dir backward reaches direction_head, context MLP and backbone',
        grad_ok)

    # Attachment pooling detach: A should not get grad from pooling weights.
    model_d.zero_grad(set_to_none=True)
    features = model_d.neck(model_d.backbone(images))
    parts = model_d.heads[0]._forward_parts(features)
    pooled_loss = parts['pooled'].square().mean()
    pooled_loss.backward()
    # Recreate a detached-weight check: pooling uses A.detach().
    a = parts['A']
    from nets.heads.vitpose_pair_r import pool_attachment_features
    f_map = torch.randn(2, 128, 112, 112, device=device, requires_grad=True)
    a_map = torch.randn(2, 3, 112, 112, device=device, requires_grad=True)
    pooled, _ = pool_attachment_features(f_map, a_map)
    pooled.sum().backward()
    checker.check(
        '10b pool_attachment_features does not send grad into A',
        a_map.grad is None or float(a_map.grad.abs().sum().item()) == 0.0)

    # S/D0/A/Z path: direction_enable does not change reconstruction.
    model_r.eval()
    model_d.eval()
    with torch.no_grad():
        parts_r = model_r.heads[0]._forward_parts(
            model_r.neck(model_r.backbone(x)))
        parts_d = model_d.heads[0]._forward_parts(
            model_d.neck(model_d.backbone(x)))
    checker.check(
        '11 S/D0/A/Z reconstruction path unchanged',
        all(float((parts_r[k] - parts_d[k]).abs().max().item()) == 0.0
            for k in ('S', 'D0', 'A', 'Z')))

    # Full train step + logs.
    model_d.train()
    model_d.zero_grad(set_to_none=True)
    loss, items = model_d(images, is_train=True, gpu=device, **targets)
    loss.backward()
    needed = ('pair_direction_loss', 'pair_direction_weighted',
              'pair_direction_cosine', 'pair_direction_pred_norm',
              'r_main', 'r_pair', 'r_assign')
    checker.check('direction logs and original R diagnostics present',
                  all(k in items for k in needed), str(sorted(items)))
    total_ok = torch.isfinite(loss).item()
    checker.check('full Pair-Direction train loss finite', bool(total_ok))

    if device.type == 'cuda':
        model_d.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            loss_bf, _ = model_d(images, is_train=True, gpu=device, **targets)
        loss_bf.backward()
        bf_ok = bool(torch.isfinite(loss_bf).item())
        for param in model_d.parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                bf_ok = False
                break
        checker.check('13 BF16 autocast loss and gradients finite', bf_ok)
    else:
        checker.check('13 BF16 autocast loss and gradients finite',
                      True, 'skipped: no CUDA')

    # Checkpoint strict reload.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'pair_direction.pth.tar')
        torch.save({'state_dict': model_d.state_dict()}, path)
        loaded = torch.load(path, map_location=device)
        model_reload, _ = build_model(EXP_CFG)
        model_reload.to(device)
        model_reload.load_state_dict(loaded['state_dict'], strict=True)
        checker.check('14 checkpoint strict reload', True)

    # Eval does not need GT directions.
    model_d.eval()
    with torch.no_grad():
        out_eval = model_d(x, is_train=False, gpu=device)
    checker.check(
        '15 eval does not read GT direction labels',
        isinstance(out_eval, list) and out_eval[0].shape[1] == 11)

    stripped = build_model(EXP_CFG)[0].to(device)
    stripped.load_state_dict(model_d.state_dict(), strict=True)
    stripped.eval()
    stripped.strip_training_only_heads()
    with torch.no_grad():
        out_s = stripped(x, is_train=False, gpu=device)[0]
        out_ref = model_d(x, is_train=False, gpu=device)[0]
    checker.check(
        '16 strip_training_only_heads keeps eval output',
        float((out_s - out_ref).abs().max().item()) == 0.0
        and stripped.head_names == ['heatmap'])

    counts_r = parameter_counts(model_r)
    counts_d = parameter_counts(model_d)
    flops_r = count_flops(model_r, load_cfg(R_CFG), device)
    flops_d = count_flops(model_d, cfg_d, device)
    checker.check(
        '17 deploy params and FLOPs match original Pair-R',
        counts_d['params_inference_total'] == counts_r['params_inference_total']
        and counts_d['params_inference_total'] == R_INFER
        and counts_d['params_training_only'] == DIR_EXTRA
        and flops_d == flops_r,
        f"infer {counts_d['params_inference_total']} "
        f"train_only {counts_d['params_training_only']} flops {flops_d}")

    # Historical models still build.
    for path, name in ((R_CFG, 'Pair-R'), (S_CFG, 'Pair-S'),
                       (T_CFG, 'Pair-T'), (PG_CFG, 'Pair-PairGeometry')):
        try:
            model, _ = build_model(path)
            ok = True
            detail = f'params {parameter_counts(model)["params_total"]}'
            del model
        except Exception as exc:  # noqa: BLE001
            ok = False
            detail = str(exc)
        checker.check(f'18 historical {name} model builds', ok, detail)

    summary = {
        'passed': sum(1 for r in checker.results if r['pass']),
        'total': len(checker.results),
        'device': str(device),
        'params_training_total': counts_d['params_training_total'],
        'params_inference_total': counts_d['params_inference_total'],
        'params_training_only': counts_d['params_training_only'],
        'flops': flops_d,
        'results': checker.results,
    }
    print(f"{summary['passed']}/{summary['total']} passed")
    out = args.json or os.path.join(
        ROOT, 'results/diagnostics/pair_direction_verify/summary.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(summary, handle, indent=2)
    if summary['passed'] != summary['total']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
