"""Task 2: freeze the synthetic stress validation set.

The set is a deterministic subset of the official synthetic validation split
(11,994 frames) plus a fixed list of perturbations.  It is never built from
HIL failures and no HIL image, mask or label is read.

Perturbations are applied to the 448 RoI crop, not to the 1920x1200 original:
the model sees the crop, the GT RoI is still the 11-point extent, and the same
parameter has the same meaning at every distance.  Box terms act on the crop
box before resampling; photometric terms act on the resampled crop.

    clean                 control
    overexpose            soft local saturation disc, r=0.22 side, toward 250
    shadow                soft local dark disc, r=0.26 side, factor 0.25
    blur                  Gaussian sigma 8 px on the 448 crop
    occlude               r=0.18 side disc filled with 128
    box_shift_x10         box centre +10% of the original side in x
    box_scale09           box side x0.90, same centre
    overexpose_shadow     overexpose + an independent shadow disc
    blur_box_shift        blur + the same +10% box shift
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import hashlib
import json

import numpy as np

import _init_paths
import diag_lib as D


def source_csv(cfg):
    return D.resolve_path(cfg.DATASET.ROOT) / cfg.DATASET.DATANAME / cfg.TRAIN.VAL_CSV


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def frame_stats(cfg, split, indices):
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    distances, sides, angles = [], [], []
    for index in indices:
        row = split.iloc[int(index)]
        q = np.asarray(row[5:9], dtype=np.float64)
        t = np.asarray(row[9:12], dtype=np.float64)
        gt = D.project_gt(row, camera, xyz)
        sides.append(float(max(np.ptp(gt[:, 0]), np.ptp(gt[:, 1]))))
        distances.append(float(np.linalg.norm(t)))
        angles.append(float(2.0 * np.degrees(np.arccos(
            min(1.0, abs(q[0] / max(np.linalg.norm(q), 1e-12)))))))
    return {
        'distance_m': D.summarize_errors(distances),
        'gt_side_px': D.summarize_errors(sides),
        'quaternion_angle_deg': D.summarize_errors(angles),
    }


def build(args):
    cfg = D.load_config(args.seed)
    split = D.load_split(cfg)
    rng = np.random.default_rng(args.seed)
    indices = np.sort(rng.choice(len(split), size=min(args.frames, len(split)),
                                 replace=False))
    csv = source_csv(cfg)
    payload = {
        'version': 'stress-v1-20261214',
        'source_csv': str(csv),
        'source_sha256': sha256(csv),
        'source_rows': int(len(split)),
        'selection': {
            'frames': int(len(indices)),
            'seed': int(args.seed),
            'method': 'numpy default_rng choice without replacement, sorted',
            'indices': [int(i) for i in indices],
            'filenames': [str(split.iloc[int(i), 0]) for i in indices],
        },
        'conditions': D.STRESS,
        'condition_order': list(D.STRESS),
        'sampled_stats': frame_stats(cfg, split, indices),
        'frame_count': int(len(split)),
        'note': ('Fixed subset of the official synthetic validation split; '
                 'never built from HIL failures and never used to select a '
                 'weight, seed, epoch or threshold.'),
    }
    out = D.ensure_dir(args.out)
    D.write_json(out / 'manifest.json', payload)
    print(json.dumps({k: payload[k] for k in
                      ('version', 'source_rows', 'selection', 'sampled_stats')},
                     indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('build', 'show'))
    parser.add_argument('--frames', type=int, default=512)
    parser.add_argument('--seed', type=int, default=20261214)
    parser.add_argument('--out', default='results/diagnostics/stress')
    args = parser.parse_args()
    if args.stage == 'build':
        build(args)
    else:
        with open(D.ensure_dir(args.out) / 'manifest.json', 'r',
                  encoding='utf-8') as handle:
            manifest = json.load(handle)
        print(json.dumps(manifest['selection'], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
