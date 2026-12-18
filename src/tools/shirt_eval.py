"""SHIRT external-trajectory adapter (ROE1 / ROE2).

SHIRT is the external holdout: fixed weights, frame by frame, no finetune and no
filtering.  The lightbox image folders are the hardware-in-the-loop sub-domain;
the synthetic folders are renderer companions on the same trajectory and stay
diagnostic.  Values are reported raw (no SPEED+ HIL star thresholds).

Stages:
    prepare  write <trajectory>/<domain>/labels/<domain>.csv from roeN.json
    check    schema/pose/projection audit plus a sampled image-geometry check
    run      print or run the frozen-weight evaluation (requires --frozen)

`prepare` and `run` print commands unless --execute is set.  SHIRT stays sealed
until the method is frozen, so `run --execute` also requires --frozen.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

import _init_paths
from config import cfg, update_config
from tools.diagnostics.audit_spnv3 import SHIRT_COUNTS, check_shirt, summary
from utils.experiment_paths import table_dir
from utils.postprocess import project_keypoints
from utils.utils import load_camera_intrinsics, load_tango_3d_keypoints

CONFIG = 'configs/active/zznet-S-shirt-eval.yaml'
TRAJECTORIES = ('roe1', 'roe2')
DOMAINS = ('lightbox', 'synthetic')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def build_config(args):
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=args.cfg, opts=[]))
    return c


def labels_path(root, traj, domain):
    return root/traj/domain/'labels'/f'{domain}.csv'


def prepare(args, c):
    root = Path(c.DATASET.ROOT)/c.DATASET.DATANAME
    for traj in args.trajectories:
        missing = [d for d in args.domains
                   if not labels_path(root, traj, d).is_file()]
        if not missing:
            print(f'{traj}: labels already exist for {", ".join(args.domains)}')
            continue
        present = [d for d in DOMAINS if labels_path(root, traj, d).is_file()]
        if present:
            raise SystemExit(
                f'{traj}: mixed label state ({", ".join(present)} present); '
                'remove those CSVs to regenerate both sub-domains')
        cmd = [sys.executable, 'src/tools/preprocess.py', '--cfg', args.cfg,
               '--jsonfile', f'{traj}/{traj}.json', '--labels-only']
        print(shlex.join(cmd), flush=True)
        if args.execute:
            subprocess.run(cmd, check=True)
            for domain in missing:
                if not labels_path(root, traj, domain).is_file():
                    raise RuntimeError(f'preprocessing did not write {domain}.csv')


def geometry_ratio(root, traj, domain, K, dist, xyz, sample, seed=13):
    """Mean distance from projected keypoints to image edges vs background.

    This is the image-level half of the geometry check: the CSV audit proves
    the labels are self-consistent, this proves the camera/pose convention puts
    the same 3D points on the spacecraft in the pixels.  A wrong frame
    convention moves keypoints onto the background and the ratio goes above 1.
    """
    with (root/traj/f'{traj}.json').open(encoding='utf-8') as f:
        entries = json.load(f)
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(entries), min(sample, len(entries)), replace=False)
    kp_dist, bg_dist = [], []
    for index in picks:
        e = entries[int(index)]
        uv = project_keypoints(np.array(e['q_vbs2tango_true'], dtype=np.float64),
                               np.array(e['r_Vo2To_vbs_true'], dtype=np.float64),
                               K, dist, xyz).T
        image = cv2.imread(str(root/traj/domain/'images'/e['filename']),
                           cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(root/traj/domain/'images'/e['filename'])
        height, width = image.shape
        grad = image.astype(np.float32)
        gx = cv2.Sobel(grad, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(grad, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)
        edge = (magnitude > np.percentile(magnitude, 99.0))
        distance = cv2.distanceTransform((1 - edge).astype(np.uint8),
                                         cv2.DIST_L2, 5)
        points = np.round(uv).astype(int)
        inside = ((points[:, 0] >= 0) & (points[:, 0] < width)
                  & (points[:, 1] >= 0) & (points[:, 1] < height))
        visible = points[inside]
        if not len(visible):
            continue
        kp_dist += [float(distance[y, x]) for x, y in visible]
        x1, y1 = visible.min(0)
        x2, y2 = visible.max(0)
        side = max(x2 - x1, y2 - y1)
        tries = sampled = 0
        while tries < 400 and sampled < 40:
            tries += 1
            x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
            if x1 - .2*side < x < x2 + .2*side and y1 - .2*side < y < y2 + .2*side:
                continue
            bg_dist.append(float(distance[y, x]))
            sampled += 1
    if not kp_dist or not bg_dist:
        raise ValueError(f'{traj}/{domain}: no visible keypoints for the geometry check')
    kp_mean, bg_mean = float(np.mean(kp_dist)), float(np.mean(bg_dist))
    if kp_mean >= bg_mean:
        raise ValueError(f'{traj}/{domain}: keypoints are not closer to image edges '
                         f'than the background (kp {kp_mean:.2f} px, bg {bg_mean:.2f} px)')
    return dict(kp_edge_px=kp_mean, background_edge_px=bg_mean,
                ratio=kp_mean/bg_mean, frames=len(picks))


def check(args, c):
    root = Path(c.DATASET.ROOT)/c.DATASET.DATANAME
    cam = load_camera_intrinsics(c.DATASET.CAMERA)
    if [int(cam['Nu'].item()), int(cam['Nv'].item())] != c.DATASET.IMAGE_SIZE:
        raise ValueError('Image size differs from camera.json')
    xyz = load_tango_3d_keypoints(c.DATASET.KEYPOINTS).astype(float)
    K, dist = cam['cameraMatrix'], cam['distCoeffs']
    for traj in args.trajectories:
        for domain in args.domains:
            missing = [p for p in (root/traj/f'{traj}.json',
                                   labels_path(root, traj, domain))
                       if not p.is_file()]
            if missing:
                raise FileNotFoundError(f'{missing[0]} (run the prepare stage first)')
            check_shirt(root, traj, domain, SHIRT_COUNTS[f'{traj}/{domain}'],
                        K, dist, xyz, np.array(c.DATASET.IMAGE_SIZE))
            row = geometry_ratio(root, traj, domain, K, dist, xyz, args.sample)
            print(f'{traj}/{domain}: keypoint {row["kp_edge_px"]:.2f} px vs '
                  f'background {row["background_edge_px"]:.2f} px '
                  f'(ratio {row["ratio"]:.2f})')


def resolve_run(args, c):
    weight = Path(c.OUTPUT_DIR)/args.run/'model_final.pth.tar'
    if not weight.is_file():
        raise FileNotFoundError(weight)
    return weight


def run(args, c):
    if args.execute and not args.frozen:
        raise SystemExit('SHIRT is sealed until the method is frozen; '
                         'pass --frozen to confirm the evaluated method is frozen')
    root = Path(c.DATASET.ROOT)/c.DATASET.DATANAME
    weight = resolve_run(args, c)
    exp = args.exp
    if not exp:
        seed = re.search(r'_seed(\d+)$', args.run)
        exp = f'zznet-S_shirt-eval_v1_{time.strftime("%y%m%d")}'
        if seed:
            exp += f'_seed{seed.group(1)}'
    jobs = []
    for traj in args.trajectories:
        for domain in args.domains:
            if not labels_path(root, traj, domain).is_file():
                raise FileNotFoundError(
                    f'{labels_path(root, traj, domain)} (run the prepare stage first)')
            dest = Path(table_dir(c.RESULT_DIR, exp))/traj/domain
            if dest.exists():
                raise FileExistsError(f'Existing SHIRT evaluation: {dest}')
            cmd = [sys.executable, 'src/tools/test.py', '--cfg', args.cfg,
                   'EXP_NAME', exp,
                   'TEST.MODEL_FILE', str(weight.resolve()),
                   'TEST.TEST_CSV', f'{traj}/{domain}/labels/{domain}.csv']
            jobs.append((cmd, dest, traj, domain))
    for cmd, dest, traj, domain in jobs:
        print(shlex.join(cmd), flush=True)
        if not args.execute:
            continue
        subprocess.run(cmd, check=True)
        n = SHIRT_COUNTS[f'{traj}/{domain}']
        rows = summary(dest, n, hil=False)
        record = dict(run=args.run, weight=str(weight.resolve()),
                      weight_sha256=sha256(weight), config=args.cfg,
                      config_sha256=sha256(args.cfg), trajectory=traj,
                      domain=domain, protocol='A + spnv3, raw values',
                      n=n, pose=float(rows[0]), q_deg=float(rows[1]),
                      t_norm=float(rows[2]),
                      labels_sha256=sha256(labels_path(root, traj, domain)),
                      metrics_sha256=sha256(dest/'per_sample_performance.mat'),
                      predictions_sha256=sha256(dest/'predictions_pose.mat'))
        with (dest/'external_eval.json').open('x', encoding='utf-8') as f:
            json.dump(record, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('prepare', 'check', 'run'))
    ap.add_argument('--cfg', default=CONFIG)
    ap.add_argument('--trajectories', nargs='+', choices=TRAJECTORIES,
                    default=list(TRAJECTORIES))
    ap.add_argument('--domains', nargs='+', choices=DOMAINS, default=['lightbox'])
    ap.add_argument('--run', help='frozen zznet-S run under checkpoints/ (run stage)')
    ap.add_argument('--exp', help='output experiment name (default: derived from --run)')
    ap.add_argument('--sample', type=int, default=16,
                    help='frames per domain in the sampled image-geometry check')
    ap.add_argument('--frozen', action='store_true',
                    help='confirm the evaluated method is frozen (required to execute SHIRT)')
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args()
    if len(set(args.trajectories)) != len(args.trajectories) or \
            len(set(args.domains)) != len(args.domains):
        ap.error('Repeated trajectory or domain')
    if args.stage != 'run' and (args.run or args.exp or args.frozen):
        ap.error('--run/--exp/--frozen apply to the run stage only')
    if args.stage == 'run' and not args.run:
        ap.error('the run stage requires --run')
    if args.stage != 'check' and args.sample != 16:
        ap.error('--sample applies to the check stage only')

    c = build_config(args)
    if args.stage == 'prepare':
        prepare(args, c)
    elif args.stage == 'check':
        check(args, c)
    else:
        run(args, c)


if __name__ == '__main__':
    main()
