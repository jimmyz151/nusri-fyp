"""No-training feature separability probe for the mirror-pair hypothesis.

Historical B-line probe; the current main line is zznet-S (see TODO.md).
For each lightbox crop, take the v3 ViT 1/16 feature map, sample it at the 11
GT keypoint locations, and measure how similar the mirror-pair features are:
  0<->3, 1<->2, 4<->7, 5<->6
The primary metric is the centered cosine similarity (common component removed)
relative to distance-matched non-mirror pairs, plus the rank of the mirror
partner among the other 10 keypoints.

Groups: known lightbox >=170 deg flips, their pose/brightness-matched controls,
all non-flip lightbox samples, and synthetic validation samples.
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
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import cfg, update_config
from nets import build_spnv2
from dataset.ROISPEEDPLUSDataset import ROISPEEDPLUSDataset
from dataset.target_generators import HeatmapGenerator
from utils.utils import load_tango_3d_keypoints

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MIRROR_PAIRS = [(0, 3), (1, 2), (4, 7), (5, 6)]


def normalize(img):
    x = img.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1)).float().unsqueeze(0)


def make_dataset(csv_path, out_res, num_keypts):
    cfg.defrost()
    cfg.TEST.TEST_CSV = csv_path
    cfg.freeze()
    gen = HeatmapGenerator(out_res, num_keypts,
                           cfg.DATASET.SIGMA, udp=cfg.DATASET.UDP,
                           input_size=cfg.DATASET.INPUT_SIZE)
    return ROISPEEDPLUSDataset(cfg, split='test', transforms=None,
                               target_generators=[gen])


def extract_features(model, img, kp, device):
    """Return [K, C] ViT 1/16 features sampled at normalized keypoints."""
    with torch.no_grad():
        feat = model.backbone(normalize(img).to(device))[0]  # [1,C,H,W]
        grid = (torch.from_numpy(kp).float().to(device) * 2.0 - 1.0)
        grid = grid.view(1, -1, 1, 2)
        sampled = F.grid_sample(feat, grid, mode='bilinear',
                                align_corners=False)
        return sampled.squeeze(-1).squeeze(0).transpose(0, 1).cpu()  # [K,C]


def choose_baseline_pairs(points_3d):
    """Non-mirror pairs whose 3D distance is close to the mirror-pair distance."""
    mirror = {frozenset(p) for p in MIRROR_PAIRS}
    md = float(np.mean([np.linalg.norm(points_3d[i] - points_3d[j])
                        for i, j in MIRROR_PAIRS]))
    pairs = []
    for i in range(len(points_3d)):
        for j in range(i + 1, len(points_3d)):
            if frozenset((i, j)) in mirror or (i, j) == (8, 9):
                continue
            d = float(np.linalg.norm(points_3d[i] - points_3d[j]))
            if abs(d - md) <= 0.10:
                pairs.append((i, j))
    return pairs, md


def feature_metrics(feat, baseline_pairs):
    raw = F.normalize(feat, dim=1)
    centered = feat - feat.mean(dim=0, keepdim=True)
    centered = F.normalize(centered, dim=1)

    pair_sims = {}
    for i, j in MIRROR_PAIRS:
        pair_sims['sim_{}{}'.format(i, j)] = float(
            torch.dot(centered[i], centered[j]))
    mirror_sim = float(np.mean(list(pair_sims.values())))
    base_sims = [float(torch.dot(centered[i], centered[j]))
                 for i, j in baseline_pairs]
    base_sim = float(np.mean(base_sims))

    # Rank of the mirror partner among the other 10 keypoints (1 = closest).
    sim = centered @ centered.t()
    ranks = []
    for i, j in MIRROR_PAIRS:
        for a, b in ((i, j), (j, i)):
            ranks.append(int((sim[a] > sim[a, b]).sum()))
    rank_mean = float(np.mean(ranks))
    rank1 = float(np.mean([r == 1 for r in ranks]))
    top2 = float(np.mean([r <= 2 for r in ranks]))

    raw_pair_sims = {k: float(torch.dot(raw[i], raw[j]))
                     for (i, j), k in zip(MIRROR_PAIRS, pair_sims)}
    return {
        'sim_mirror': mirror_sim,
        'sim_base': base_sim,
        'margin': mirror_sim - base_sim,
        'rank_mean': rank_mean,
        'rank1': rank1,
        'top2': top2,
        'raw_sim_mirror': float(np.mean(list(raw_pair_sims.values()))),
        **pair_sims,
    }


def select_controls(flip_idx, control_idx, data, k):
    flip = data[flip_idx]
    scored = []
    for c in control_idx:
        ctrl = data[c]
        layout = float(np.mean(np.linalg.norm(
            (flip['kp'] - ctrl['kp']) * 448.0, axis=1)))
        mean_diff = abs(flip['crop_mean'] - ctrl['crop_mean'])
        scored.append((layout + 100.0 * mean_diff, c, layout, mean_diff))
    scored.sort(key=lambda x: x[0])
    return scored[:k]


def summarize(rows, groups, pair_keys):
    print('\n{:20s} {:>5s} {:>11s} {:>10s} {:>9s} {:>8s} {:>7s} {:>7s}'.format(
        'group', 'n', 'sim_mirror', 'sim_base', 'margin', 'rank_mean', 'rank1',
        'top2'))
    for group in groups:
        vals = [r for r in rows if r['group'] == group]
        if not vals:
            continue
        print('{:20s} {:5d} {:11.4f} {:10.4f} {:9.4f} {:8.3f} {:7.1%} {:7.1%}'.format(
            group, len(vals),
            np.mean([r['sim_mirror'] for r in vals]),
            np.mean([r['sim_base'] for r in vals]),
            np.mean([r['margin'] for r in vals]),
            np.mean([r['rank_mean'] for r in vals]),
            np.mean([r['rank1'] for r in vals]),
            np.mean([r['top2'] for r in vals])))

    print('\nper-pair centered cosine')
    print('{:20s} {:>8s} {:>8s} {:>8s} {:>8s}'.format(
        'group', *['{}{}'.format(i, j) for i, j in MIRROR_PAIRS]))
    for group in groups:
        vals = [r for r in rows if r['group'] == group]
        if not vals:
            continue
        print('{:20s} {:8.4f} {:8.4f} {:8.4f} {:8.4f}'.format(
            group, *[np.mean([r[k] for r in vals]) for k in pair_keys]))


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
    parser.add_argument('--probe-csv', default='experiments/probes/lowlight_mechanism/lightbox_600.csv')
    parser.add_argument('--synthetic-csv', default='synthetic/labels/validation.csv')
    parser.add_argument('--synthetic-num', type=int, default=100)
    parser.add_argument('--controls', type=int, default=5)
    parser.add_argument('--num-control-pool', type=int, default=200)
    parser.add_argument('--nonflip-sample', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='experiments/probes/feature_mirror/feature_mirror_union.csv')
    args = parser.parse_args()

    update_config(cfg, argparse.Namespace(cfg=args.cfg, opts=[]))
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    print('device:', device)

    model = build_spnv2(cfg)
    model.load_state_dict(torch.load(args.ckpt, map_location='cpu'), strict=True)
    model = model.to(device).eval()

    points_3d = load_tango_3d_keypoints(cfg.DATASET.KEYPOINTS)
    baseline_pairs, mirror_dist = choose_baseline_pairs(points_3d)
    print('mirror 3D distance: {:.3f} m'.format(mirror_dist))
    print('baseline pairs:', baseline_pairs)

    out_res = [int(s / cfg.DATASET.OUTPUT_SIZE[0]) for s in cfg.DATASET.INPUT_SIZE]

    # Known flips: v3 for the core 5, union across the audit runs for the
    # broader test (audit says 27; the available mats reproduce 26).
    mat = loadmat(args.perf_mat)
    heat_er = np.asarray(mat['heat_eR']).squeeze()
    base_flips = np.where(heat_er >= 170.0)[0].tolist()
    base_set = set(base_flips)
    union = set(base_flips)
    for path in args.perf_mats:
        if not os.path.exists(path):
            print('missing perf mat:', path)
            continue
        er = np.asarray(loadmat(path)['heat_eR']).squeeze()
        union.update(np.where(er >= 170.0)[0].tolist())
    flip_idx = sorted(union)
    print('v3 >=170 deg flips:', base_flips)
    print('union >=170 deg flips ({}): {}'.format(len(flip_idx), flip_idx))

    # Control pool: non-flip indices from the no-training probe subset.
    with open(args.probe_csv) as f:
        probe_rows = list(csv.DictReader(f))
    probe_idx = sorted({int(r['index']) for r in probe_rows})
    control_pool = [i for i in probe_idx if i not in set(flip_idx)]
    rng = random.Random(args.seed)
    if len(control_pool) > args.num_control_pool:
        control_pool = rng.sample(control_pool, args.num_control_pool)

    lightbox_ds = make_dataset('lightbox/labels/lightbox.csv', out_res,
                               cfg.DATASET.NUM_KEYPOINTS)
    need = sorted(set(flip_idx) | set(control_pool))
    data = {}
    print('loading lightbox samples for {} indices'.format(len(need)))
    for n, index in enumerate(need):
        img, targets = lightbox_ds[index]
        data[index] = {
            'crop_mean': float(img.mean()) / 255.0,
            'kp': targets['keypoints'].numpy(),
        }
        if (n + 1) % 100 == 0:
            print('  {}/{}'.format(n + 1, len(need)))

    # Match controls on 2D keypoint layout + crop brightness before extracting
    # features, so CPU runs only pay for the selected controls.
    matches_by_flip = {}
    feature_indices = set(flip_idx)
    for index in flip_idx:
        matches = select_controls(index, control_pool, data, args.controls)
        matches_by_flip[index] = matches
        feature_indices.update([c for _, c, _, _ in matches])

    nonflip_pool = [i for i in control_pool if i not in feature_indices]
    nonflip_sample = rng.sample(nonflip_pool,
                                min(args.nonflip_sample, len(nonflip_pool)))
    feature_indices.update(nonflip_sample)

    print('extracting features for {} lightbox samples'.format(len(feature_indices)))
    for n, index in enumerate(sorted(feature_indices)):
        img, targets = lightbox_ds[index]
        data[index]['feat'] = extract_features(
            model, img, targets['keypoints'].numpy(), device)
        if (n + 1) % 50 == 0:
            print('  {}/{}'.format(n + 1, len(feature_indices)))

    rows = []
    for index in flip_idx:
        metrics = feature_metrics(data[index]['feat'], baseline_pairs)
        group = 'lightbox_flip_v3' if index in base_set else 'lightbox_flip_union'
        rows.append({'group': group, 'index': index,
                     'crop_mean': data[index]['crop_mean'], **metrics})
        for score, c, layout, mean_diff in matches_by_flip[index]:
            m = feature_metrics(data[c]['feat'], baseline_pairs)
            rows.append({'group': 'matched_control', 'index': c,
                         'crop_mean': data[c]['crop_mean'],
                         'match_layout_px': layout,
                         'match_mean_diff': mean_diff, **m})

    for index in nonflip_sample:
        m = feature_metrics(data[index]['feat'], baseline_pairs)
        rows.append({'group': 'lightbox_nonflip', 'index': index,
                     'crop_mean': data[index]['crop_mean'], **m})

    # Synthetic reference.
    synth_ds = make_dataset(args.synthetic_csv, out_res, cfg.DATASET.NUM_KEYPOINTS)
    synth_idx = rng.sample(range(len(synth_ds)),
                           min(args.synthetic_num, len(synth_ds)))
    print('extracting synthetic features for {} samples'.format(len(synth_idx)))
    for n, index in enumerate(sorted(synth_idx)):
        img, targets = synth_ds[index]
        feat = extract_features(model, img, targets['keypoints'].numpy(), device)
        m = feature_metrics(feat, baseline_pairs)
        rows.append({'group': 'synthetic', 'index': index,
                     'crop_mean': float(img.mean()) / 255.0, **m})
        if (n + 1) % 100 == 0:
            print('  {}/{}'.format(n + 1, len(synth_idx)))

    pair_keys = ['sim_{}{}'.format(i, j) for i, j in MIRROR_PAIRS]
    summarize(rows, ['lightbox_flip_v3', 'lightbox_flip_union',
                     'matched_control', 'lightbox_nonflip', 'synthetic'],
              pair_keys)

    for group in ['lightbox_flip_v3', 'lightbox_flip_union']:
        print('\n{} details (centered cosine):'.format(group))
        for r in rows:
            if r['group'] != group:
                continue
            print('  idx={} mean={:.3f} mirror={:.4f} base={:.4f} '
                  'margin={:+.4f} rank={:.2f} pairs=[{}]'.format(
                      r['index'], r['crop_mean'], r['sim_mirror'],
                      r['sim_base'], r['margin'], r['rank_mean'],
                      ', '.join('{:.3f}'.format(r[k]) for k in pair_keys)))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        fields = ['group', 'index', 'crop_mean', 'sim_mirror', 'sim_base',
                  'margin', 'rank_mean', 'rank1', 'top2', 'raw_sim_mirror',
                  'match_layout_px', 'match_mean_diff'] + pair_keys
        with open(args.out, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        print('wrote', args.out)


if __name__ == '__main__':
    main()
