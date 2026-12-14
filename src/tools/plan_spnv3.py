"""Print a single-GPU experiment plan. Only --execute starts jobs.

Historical SPNv3-S reproduction helper (B/S replay). The main line is
``src/tools/zznet_s.py`` with ``configs/active/zznet-S-baseline.yaml``; do not mix
these scores with zznet-S.
"""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import _init_paths
from config import cfg, update_config
from utils.experiment_paths import table_dir

TEMPLATE = 'configs/archive/legacy_spnv3/SPNv3_S_baseline_v1_261213.yaml'
PREFIX = 'SPNv3_S_baseline_v1'
SEEDS = (2025, 2026, 2027)
FLAGS = {
    'a': ('AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP','True'),
    'j': ('DATASET.ROI.KEEP_KEYPOINTS','True'),
    'r': ('DATASET.ROI.REFLECT_KEYPOINTS','False'),
    'f': ('AUGMENT.DEFAULT_FLARE','True'),
    'b': ('MODEL.HEAD.VITPOSE_DECONV_BIAS','False'),
    'c': ('TRAIN.CLIP_GRAD_NORM','0.0'),
}
SPLITS = dict(synthetic='synthetic/labels/validation.csv',
              lightbox='lightbox/labels/lightbox.csv', sunlamp='sunlamp/labels/sunlamp.csv')


def exp(arm, seed):
    return f'{PREFIX}_{arm}_261213_seed{seed}'


def resolve(arm, seed, name):
    overrides = [] if arm == 'base' else [item for ch in arm for item in FLAGS[ch]]
    opts = ['EXP_NAME',name,'AUTO_RESUME','False','SEED',str(seed),
            'VERBOSE','False', *overrides]
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=TEMPLATE, opts=opts))
    if c.TEST.PROBE_ENABLE or c.DIST.MULTIPROCESSING_DISTRIBUTED:
        raise ValueError('Disable online probes and distributed training')
    return opts


def make_jobs(arm, stage, seeds):
    if arm != 'base' and (not arm or arm != ''.join(k for k in FLAGS if k in arm)):
        raise ValueError(f"Arm must be base or a subset of {''.join(FLAGS)}, in that order")
    if 'j' in arm and 'r' in arm:
        raise ValueError('Use j and r separately: j keeps points inside the crop')
    for seed in (seeds if stage != 'ensemble' else [SEEDS[0]]):
        run = exp(arm, seed)
        name = f'{PREFIX}_{arm}ens3_261213' if stage == 'ensemble' else run
        opts = resolve(arm, seed, name)
        if stage == 'train':
            folders = [Path('checkpoints')/name, Path('logs')/name,
                       Path(table_dir('results', name))]
            for folder in folders:
                if folder.exists():
                    raise FileExistsError(f'Existing run: {folder}')
            yield ['src/train.py','--cfg',TEMPLATE,*opts]
            continue
        if stage == 'ensemble':
            members = [f'checkpoints/{exp(arm,s)}/model_best.pth.tar' for s in SEEDS]
            opts += ['TEST.ENSEMBLE_MODELS', repr(members)]
        else:
            opts += ['TEST.MODEL_FILE', f'{run}/model_best.pth.tar']
        for d, split in SPLITS.items():
            folder = Path(table_dir('results', name))/d
            if folder.exists():
                raise FileExistsError(f'Existing results: {folder}')
            args = [*opts, 'TEST.TEST_CSV', split]
            c = cfg.clone()
            update_config(c, SimpleNamespace(cfg=TEMPLATE,opts=args))
            yield ['src/tools/test.py','--cfg',TEMPLATE,*args]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['train','test','ensemble'])
    p.add_argument('arms', nargs='+')
    p.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=list(SEEDS))
    p.add_argument('--execute', action='store_true', help='run commands sequentially')
    args = p.parse_args()
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        p.error('Duplicate arm or seed')
    if args.stage == 'ensemble' and tuple(args.seeds) != SEEDS:
        p.error('Ensembling requires the three preset seeds')
    jobs = [job for arm in args.arms for job in make_jobs(arm, args.stage, args.seeds)]
    for job in jobs:
        cmd = [sys.executable, *job]
        print(shlex.join(cmd), flush=True)
        if args.execute:
            subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
