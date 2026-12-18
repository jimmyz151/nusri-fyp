"""No-training style/order probe for SPNv3.

Historical B-line probe; the current main line is zznet-S (see TODO.md).
Applies the actual online style augmentor and the actual RandConv/RandAugment
pipeline to a fixed set of crops, then measures:
  - pose error (heatmap + EPnP)
  - mirror-pair feature cosine / margin (same metric as probe_feature_mirror)

Conditions:
  clean, randaug_only, style_only, style_then_aug (current order),
  aug_then_style (ONLINE_TEXTURE_BEFORE_AUGMENT=False).

DeepAugment is intentionally excluded so the probe isolates style and order.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import csv
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
from scipy.io import loadmat

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(os.path.dirname(_TOOLS_DIR))
sys.path.insert(0, _SRC_DIR)
sys.path.insert(0, _TOOLS_DIR)

from config import cfg, update_config
from nets import build_spnv2
from dataset.ROISPEEDPLUSDataset import ROISPEEDPLUSDataset
from dataset.target_generators import HeatmapGenerator
from dataset.transforms import build_transforms
from utils.style_augment import OnlineStyleAugmentor
from utils.deepaugment import OnlineDeepAugmentor
from utils.postprocess import solve_pose_from_heatmaps
from utils.metrics import error_orientation
from utils.utils import load_camera_intrinsics, load_tango_3d_keypoints
from probe_feature_mirror import feature_metrics, choose_baseline_pairs

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MIRROR_IDX = {0: 3, 3: 0, 1: 2, 2: 1, 4: 7, 7: 4,
              5: 6, 6: 5, 8: 9, 9: 8, 10: 10}
MIRROR_PAIR_KEYS = [(0, 3), (1, 2), (4, 7), (5, 6), (8, 9)]


def heatmap_margin_metrics(heatmap, kp):
    """Per-keypoint competition between the own and the mirror-partner peak.

    For channel ``k`` the own peak is the max in a 3x3 window around GT
    keypoint ``k``; the mirror peak is the same window around GT ``mirror(k)``.
    ``margin`` is own - mirror, so a negative margin means the mirror partner
    is the stronger response.  Also returns the identity of the global argmax
    (nearest GT: own / mirror / other), mirroring the audit's peak_identity.
    """
    n_k, height, width = heatmap.shape
    idx = heatmap.reshape(n_k, -1).argmax(1).numpy()
    xs, ys = idx % width, idx // width
    gt = kp * np.array([width, height], dtype=np.float32)

    def peak(channel, loc):
        x, y = float(loc[0]), float(loc[1])
        x0, x1 = max(0, int(round(x)) - 1), min(width, int(round(x)) + 2)
        y0, y1 = max(0, int(round(y)) - 1), min(height, int(round(y)) + 2)
        if x1 <= x0 or y1 <= y0:
            return float('nan')
        return float(heatmap[channel, y0:y1, x0:x1].max())

    own, mirror, margins, identities = [], [], [], []
    dist_own, dist_mirror = [], []
    for k in range(n_k):
        m = MIRROR_IDX[k]
        own_v = peak(k, gt[k])
        mirror_v = peak(k, gt[m])
        own.append(own_v)
        mirror.append(mirror_v)
        margins.append(own_v - mirror_v)
        dist = np.linalg.norm(gt - np.array([xs[k], ys[k]], dtype=np.float32),
                              axis=1)
        nearest = int(dist.argmin())
        identities.append('own' if nearest == k
                          else ('mirror' if nearest == m else 'other'))
        dist_own.append(float(dist[k]))
        dist_mirror.append(float(dist[m]))

    mirrored = [k for k in range(n_k) if MIRROR_IDX[k] != k]
    lr_keys = [k for k in mirrored if k not in (8, 9)]
    pair_margins = {}
    for a, b in MIRROR_PAIR_KEYS:
        pair_margins['hm_margin_{}{}'.format(a, b)] = float(
            np.mean([margins[a], margins[b]]))

    return {
        'hm_margin': float(np.mean([margins[k] for k in mirrored])),
        'hm_margin_lr': float(np.mean([margins[k] for k in lr_keys])),
        'own_peak': float(np.mean([own[k] for k in mirrored])),
        'mirror_peak': float(np.mean([mirror[k] for k in mirrored])),
        'own_share': float(np.mean([i == 'own' for i in identities])),
        'mirror_share': float(np.mean([i == 'mirror' for i in identities])),
        'other_share': float(np.mean([i == 'other' for i in identities])),
        'n_mirror': int(sum(i == 'mirror' for i in identities)),
        'n_other': int(sum(i == 'other' for i in identities)),
        'peak_err_px': float(np.mean(dist_own)),
        **pair_margins,
    }, identities, margins, own, mirror, dist_own, dist_mirror


def to_tensor(img):
    x = img.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1)).float()


def apply_style(style_aug, img, device):
    x = torch.from_numpy(img.astype(np.float32) / 255.0)
    x = x.permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        styled = style_aug(x, normalized=False).clamp(0.0, 1.0)
    return (styled[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def apply_deepaug(deepaug, img, device):
    x = torch.from_numpy(img.astype(np.float32) / 255.0)
    x = x.permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        out = deepaug(x, normalized=False).clamp(0.0, 1.0)
    return (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def make_dataset(csv_path, out_res, num_keypts):
    cfg.defrost()
    cfg.TEST.TEST_CSV = csv_path
    cfg.freeze()
    gen = HeatmapGenerator(out_res, num_keypts,
                           cfg.DATASET.SIGMA, udp=cfg.DATASET.UDP,
                           input_size=cfg.DATASET.INPUT_SIZE)
    return ROISPEEDPLUSDataset(cfg, split='test', transforms=None,
                               target_generators=[gen])


def union_flips(perf_mat, perf_mats):
    base = np.asarray(loadmat(perf_mat)['heat_eR']).squeeze()
    base_flips = set(np.where(base >= 170.0)[0].tolist())
    union = set(base_flips)
    for path in perf_mats:
        if not os.path.exists(path):
            print('missing perf mat:', path)
            continue
        er = np.asarray(loadmat(path)['heat_eR']).squeeze()
        union.update(np.where(er >= 170.0)[0].tolist())
    return sorted(union), base_flips


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default='configs/archive/legacy_spnv3/SPNv3_baseline_v3_261128.yaml')
    parser.add_argument('--ckpt', default='checkpoints/SPNv3_baseline_v3_261128/model_best.pth.tar')
    parser.add_argument('--perf-mat', default='results/tables/legacy_spnv3/SPNv3_baseline_v3_261128/lightbox/per_sample_performance.mat')
    parser.add_argument('--perf-mats', nargs='*', default=[
        'results/tables/legacy_spnv3/SPNv3_baseline_v3_261128/lightbox/per_sample_performance.mat',
        'results/tables/legacy_spnv3/SPNv3_baseline_v3_261128_seed2026/lightbox/per_sample_performance.mat',
        'results/tables/legacy_spnv3/SPNv3_baseline_v3_261128_seed2027/lightbox/per_sample_performance.mat',
        'results/tables/legacy_spnv3/SPNv3_baseline_v3_261128_ens3/lightbox/per_sample_performance.mat',
        'results/tables/legacy_spnv3/SPNv3_baseline_v4_261128/lightbox/per_sample_performance.mat',
        'results/tables/legacy_spnv3/SPNv3_baseline_v5_261129/lightbox/per_sample_performance.mat',
    ])
    parser.add_argument('--synthetic-csv', default='synthetic/labels/validation.csv')
    parser.add_argument('--synthetic-num', type=int, default=20)
    parser.add_argument('--num-flips', type=int, default=26)
    parser.add_argument('--conditions',
                        default='clean,style_only,style_then_aug,aug_then_style,'
                                'deepaug_only,deepaug_then_style,style_then_deepaug')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='experiments/probes/style_mechanism/style_mechanism.csv')
    parser.add_argument('--out-keypoint', default='',
                        help='optional per-keypoint CSV (one row per sample x '
                             'condition x keypoint)')
    args = parser.parse_args()

    update_config(cfg, argparse.Namespace(cfg=args.cfg, opts=[]))
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    print('device:', device)

    model = build_spnv2(cfg)
    model.load_state_dict(torch.load(args.ckpt, map_location='cpu'), strict=True)
    model = model.to(device).eval()

    camera = load_camera_intrinsics(cfg.DATASET.CAMERA)
    keypts_3d = load_tango_3d_keypoints(cfg.DATASET.KEYPOINTS)
    points_3d = keypts_3d
    baseline_pairs, mirror_dist = choose_baseline_pairs(points_3d)
    print('mirror 3D distance: {:.3f} m'.format(mirror_dist))

    out_res = [int(s / cfg.DATASET.OUTPUT_SIZE[0]) for s in cfg.DATASET.INPUT_SIZE]

    style_aug = OnlineStyleAugmentor(alpha=0.5, device=device)
    print('deepaugment weights:', cfg.AUGMENT.DEEPAUGMENT.WEIGHTS)
    deepaug = OnlineDeepAugmentor(
        cfg.AUGMENT.DEEPAUGMENT.WEIGHTS, prob=1.0, device=device,
        input_size=cfg.AUGMENT.DEEPAUGMENT.INPUT_SIZE)
    pixel_aug = build_transforms(cfg, is_train=True, load_labels=True,
                                 defer_online=False)
    norm_only = A.Compose([
        A.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        ToTensorV2(),
    ])

    def apply_pixel(img):
        return pixel_aug(image=img,
                         bboxes=[[0.0, 0.0, 1.0, 1.0]],
                         class_labels=['tango'])['image']

    def style_then_aug(img):
        return apply_pixel(apply_style(style_aug, img, device))

    def aug_then_style(img):
        x = apply_pixel(img)
        with torch.no_grad():
            return style_aug(x.unsqueeze(0).to(device), normalized=True)[0].cpu()

    def style_only(img):
        return norm_only(image=apply_style(style_aug, img, device))['image']

    def style_alpha(img, alpha):
        style_aug.alpha = float(alpha)
        return norm_only(image=apply_style(style_aug, img, device))['image']

    def deepaug_only(img):
        return norm_only(image=apply_deepaug(deepaug, img, device))['image']

    def deepaug_then_style(img):
        return norm_only(image=apply_style(
            style_aug, apply_deepaug(deepaug, img, device), device))['image']

    def style_then_deepaug(img):
        return norm_only(image=apply_deepaug(
            deepaug, apply_style(style_aug, img, device), device))['image']

    conditions = {
        'clean': lambda img: norm_only(image=img)['image'],
        'randaug_only': lambda img: apply_pixel(img),
        'style_only': style_only,
        'style_then_aug': style_then_aug,
        'aug_then_style': aug_then_style,
        'deepaug_only': deepaug_only,
        'deepaug_then_style': deepaug_then_style,
        'style_then_deepaug': style_then_deepaug,
        'style_a0.25': lambda img: style_alpha(img, 0.25),
        'style_a0.50': lambda img: style_alpha(img, 0.50),
        'style_a0.75': lambda img: style_alpha(img, 0.75),
        'style_a1.00': lambda img: style_alpha(img, 1.00),
    }
    wanted = {c.strip() for c in args.conditions.split(',') if c.strip()}
    conditions = {k: v for k, v in conditions.items() if k in wanted}
    print('conditions:', list(conditions))

    flips, base_flips = union_flips(args.perf_mat, args.perf_mats)
    if args.num_flips > 0:
        flips = flips[:args.num_flips]
    print('union flips ({}): {}'.format(len(flips), flips))

    lightbox_ds = make_dataset('lightbox/labels/lightbox.csv', out_res,
                               cfg.DATASET.NUM_KEYPOINTS)
    synth_ds = make_dataset(args.synthetic_csv, out_res, cfg.DATASET.NUM_KEYPOINTS)
    rng = random.Random(args.seed)
    synth_idx = sorted(rng.sample(range(len(synth_ds)),
                                  min(args.synthetic_num, len(synth_ds))))

    rows = []
    kp_rows = []
    items = [('synthetic', 'synthetic', i, synth_ds) for i in synth_idx]
    items += [('lightbox_flip_v3' if i in base_flips else 'lightbox_flip_union',
               'lightbox', i, lightbox_ds) for i in flips]

    for n, (group, domain, index, ds) in enumerate(items):
        img, targets = ds[index]
        kp = targets['keypoints'].numpy()
        roi_affine = tuple(float(v) for v in targets['roi_affine'])
        q_gt = targets['quaternion'].numpy()
        kp_t = torch.from_numpy(kp).float().to(device)

        for name, fn in conditions.items():
            # Style / DeepAugment draw from torch RNG; seed per sample x
            # condition so paired comparisons see the same augmentation.
            if name.startswith(('style_', 'deepaug_', 'aug_')):
                torch.manual_seed(args.seed * 100003 + index * 997
                                  + sum(ord(c) for c in name))
            x = fn(img)
            if x.dim() == 3:
                x = x.unsqueeze(0)
            x = x.to(device)
            with torch.no_grad():
                features = model.backbone(x)
                feat = features[0]
                heatmap = model.heads[model.test_h_idx[0]](features)[0].cpu()

            _, q_pr, _, _ = solve_pose_from_heatmaps(
                heatmap, cfg.DATASET.INPUT_SIZE, None, camera, keypts_3d,
                udp=cfg.DATASET.UDP, roi_affine=roi_affine,
                use_ransac=False, camera_check=False)
            er = float('nan') if q_pr is None else float(
                error_orientation(q_pr, q_gt, 'quaternion'))

            hm_metrics, identities, hm_margins, own, mirror, dist_own, \
                dist_mirror = heatmap_margin_metrics(heatmap, kp)

            with torch.no_grad():
                grid = (kp_t * 2.0 - 1.0).view(1, -1, 1, 2)
                sampled = F.grid_sample(feat, grid, mode='bilinear',
                                        align_corners=False)
                fvec = sampled.squeeze(-1).squeeze(0).transpose(0, 1).cpu()
            m = feature_metrics(fvec, baseline_pairs)
            centered = fvec - fvec.mean(dim=0, keepdim=True)
            centered = F.normalize(centered, dim=1)
            feat_pair = {}
            for a, b in MIRROR_PAIR_KEYS:
                feat_pair['feat_sim_{}{}'.format(a, b)] = float(
                    torch.dot(centered[a], centered[b]))
            feat_pair['sim_89'] = feat_pair['feat_sim_89']
            feat_pair['margin_89'] = feat_pair['feat_sim_89'] - m['sim_base']
            feat_pair['feat_margin_lr'] = m['margin']

            rows.append({'group': group, 'domain': domain, 'index': index,
                         'condition': name, 'eR': er, **m, **hm_metrics,
                         **feat_pair})
            for k in range(len(identities)):
                kp_rows.append({
                    'group': group, 'domain': domain, 'index': index,
                    'condition': name, 'keypoint': k,
                    'partner': MIRROR_IDX[k],
                    'own_peak': own[k], 'mirror_peak': mirror[k],
                    'hm_margin': hm_margins[k],
                    'identity': identities[k],
                    'dist_own_px': dist_own[k],
                    'dist_mirror_px': dist_mirror[k],
                    'feat_sim_pair': feat_pair[
                        'feat_sim_{}{}'.format(min(k, MIRROR_IDX[k]),
                                               max(k, MIRROR_IDX[k]))]
                    if MIRROR_IDX[k] != k else float('nan'),
                })
        if (n + 1) % 10 == 0:
            print('  {}/{}'.format(n + 1, len(items)))

    print('\n{:22s} {:20s} {:>5s} {:>8s} {:>8s} {:>7s} {:>10s} {:>9s} {:>8s} '
          '{:>9s} {:>8s} {:>8s}'.format(
              'group', 'condition', 'n', 'eR_mean', 'eR_med', '>=170',
              'sim_mirror', 'margin', 'rank', 'hm_margin', 'own', 'mirror'))
    for group in ['synthetic', 'lightbox_flip_v3', 'lightbox_flip_union']:
        for name in conditions:
            vals = [r for r in rows if r['group'] == group and r['condition'] == name]
            if not vals:
                continue
            er = np.array([r['eR'] for r in vals], dtype=np.float64)
            valid = er[~np.isnan(er)]
            print('{:22s} {:20s} {:5d} {:8.2f} {:8.2f} {:7d} {:10.4f} {:9.4f} '
                  '{:8.3f} {:9.4f} {:8.3f} {:8.3f}'.format(
                      group, name, len(vals),
                      float(np.mean(valid)) if valid.size else float('nan'),
                      float(np.median(valid)) if valid.size else float('nan'),
                      int(np.sum(valid >= 170.0)),
                      np.mean([r['sim_mirror'] for r in vals]),
                      np.mean([r['margin'] for r in vals]),
                      np.mean([r['rank_mean'] for r in vals]),
                      np.mean([r['hm_margin'] for r in vals]),
                      np.mean([r['own_share'] for r in vals]),
                      np.mean([r['mirror_share'] for r in vals])))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        fields = ['group', 'domain', 'index', 'condition', 'eR', 'sim_mirror',
                  'sim_base', 'margin', 'rank_mean', 'rank1', 'top2',
                  'raw_sim_mirror', 'sim_03', 'sim_12', 'sim_47', 'sim_56',
                  'sim_89', 'margin_89', 'feat_margin_lr',
                  'hm_margin', 'hm_margin_lr', 'hm_margin_03', 'hm_margin_12',
                  'hm_margin_47', 'hm_margin_56', 'hm_margin_89',
                  'own_peak', 'mirror_peak', 'own_share', 'mirror_share',
                  'other_share', 'n_mirror', 'n_other', 'peak_err_px',
                  'feat_sim_03', 'feat_sim_12', 'feat_sim_47', 'feat_sim_56',
                  'feat_sim_89']
        with open(args.out, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        print('wrote', args.out)

    if args.out_keypoint:
        os.makedirs(os.path.dirname(args.out_keypoint), exist_ok=True)
        fields = ['group', 'domain', 'index', 'condition', 'keypoint',
                  'partner', 'own_peak', 'mirror_peak', 'hm_margin',
                  'identity', 'dist_own_px', 'dist_mirror_px', 'feat_sim_pair']
        with open(args.out_keypoint, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(kp_rows)
        print('wrote', args.out_keypoint)


if __name__ == '__main__':
    main()
