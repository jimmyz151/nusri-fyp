"""zznet-S runs. train/test print commands unless --execute is set.

The `ensemble` stage is diagnostic only: three-seed heatmap averaging (paper †)
with `configs/active/zznet-S-ens3diag.yaml`. It never feeds `report`.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

import _init_paths
from config import cfg, update_config
from tools.diagnostics.audit_spnv3 import COUNTS, summary
from utils.experiment_paths import table_dir

CONFIG = 'configs/active/zznet-S-baseline.yaml'
ENSEMBLE_CONFIG = 'configs/active/zznet-S-ens3diag.yaml'
DIAG_TAG = '_ensdiag'
SEEDS = (2025, 2026, 2027)
SPLITS = dict(synthetic='synthetic/labels/validation.csv',
              lightbox='lightbox/labels/lightbox.csv', sunlamp='sunlamp/labels/sunlamp.csv')
# Each control changes exactly one field in the main recipe.
ARMS = {
    'base': (),
    'init': ('MODEL.HEAD.VITPOSE_INIT', 'torch'),
    'k2': ('MODEL.HEAD.VITPOSE_DECONV_KERNEL', '2'),
    'bias': ('MODEL.HEAD.VITPOSE_DECONV_BIAS', 'True'),
    'rcafter': ('AUGMENT.RANDCONV_FIRST', 'False'),
    'flare': ('AUGMENT.DEFAULT_FLARE', 'False'),
    'batch': ('AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE', 'batch'),
    'shift': ('AUGMENT.DEEPAUGMENT.SHIFT_ONLY', 'False'),
    'noflip': ('AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP', 'True'),
    'keep': ('DATASET.ROI.KEEP_KEYPOINTS', 'True'),
    'noflip_keep': ('AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP', 'True',
                    'DATASET.ROI.KEEP_KEYPOINTS', 'True'),
    'noflip_shift': ('AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP', 'True',
                     'AUGMENT.DEEPAUGMENT.SHIFT_ONLY', 'False'),
    'eps': ('TRAIN.ADAM_EPS', '1e-8'),
}
# Table 8, SPNv3-S, in summary() order: pose, q* [deg], normalized t*.
TARGETS = {'lightbox': (0.069, 3.044, 0.016), 'sunlamp': (0.097, 4.371, 0.020)}


def recipe(arm, seed):
    suffix = '' if arm == 'base' else '_' + arm
    name = f'zznet-S_baseline_v1{suffix}_261213_seed{seed}'
    opts = ['EXP_NAME', name, 'SEED', str(seed), *ARMS[arm]]
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=CONFIG, opts=opts))
    if (c.MODE != 'baseline' or c.MODEL.BACKBONE.NAME != 'vitpose_vits16'
            or c.AUTO_RESUME
            or c.DIST.MULTIPROCESSING_DISTRIBUTED or c.TRAIN.BEGIN_EPOCH != 0
            or c.TRAIN.END_EPOCH != 30 or c.TRAIN.IMAGES_PER_GPU != 32
            or c.DATASET.INPUT_SIZE != [448, 448] or c.DATASET.SIGMA != 2):
        raise ValueError('Check the zznet-S recipe before launching')
    return c, opts


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


# TensorBoard switches only choose which scalars get written; they never reach the
# model, loss, optimizer or data pipeline. Seed 2025 was launched at 14:36, before
# TRAIN.TENSORBOARD_ALL existed, so its saved config.txt has no such line. Exempt
# exactly these keys on both sides instead of rewriting a training record or
# re-running the seed. Every other key stays byte-exact, so a real recipe change
# still fails the check. ENSEMBLE_DIAGNOSTIC is a test-only gate added after the
# three seeds finished; it never reaches training.
_LOG_ONLY_KEYS = frozenset({'TENSORBOARD', 'TENSORBOARD_ALL', 'ENSEMBLE_DIAGNOSTIC',
                            'TB_IMAGES', 'TB_IMAGE_SAMPLES'})

# 仓库在 2026-12 由 `speNet` 改名为 `zznet`。ROOT、DATASET.KEYPOINTS、
# AUGMENT.DEEPAUGMENT.WEIGHTS 的值是绝对路径，训练记录里仍是旧根。两个根都替换成
# 同一个占位符再比对，只消除仓库位置差异；其余每一个字符仍然逐字节比对，
# 真正的配方改动照样失败。不重写训练记录，也不重跑 seed。
_LEGACY_ROOT = '/opt/data/private/speNet'


def _repo_roots():
    current = str(Path(__file__).resolve().parents[2])
    return sorted({current, _LEGACY_ROOT}, key=len, reverse=True)


# Snapshot of the shipped defaults, captured at import before any run mutates
# the global config.  A record written before a key existed uses this value for
# that key, so adding a default does not invalidate an old run; changing a
# recorded value still fails.
from config.default import DEFAULT_CONFIG_TEXT as _DEFAULT_CONFIG_TEXT


def _config_fields(text):
    """Dotted key -> normalized printed line (`TEST.HEAD` -> `HEAD: [...]`)."""
    fields = {}
    stack = []
    for raw in text.splitlines():
        if ':' not in raw or not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip())
        name = raw.split(':', 1)[0].strip()
        stack = stack[:max(0, indent // 2)] + [name]
        value = raw.strip()
        for root in _repo_roots():
            value = value.replace(root, '<ROOT>')
        fields['.'.join(stack)] = value
    return fields


def _training_config(text):
    # Compare every printed leaf value; only monitoring switches that never
    # reach the model, loss, optimizer or data pipeline are exempt.
    return {key: value for key, value in _config_fields(text).items()
            if key.rsplit('.', 1)[-1] not in _LOG_ONLY_KEYS}


def _config_drift(saved, current, defaults):
    """Fields whose current value differs from the record (or the default)."""
    drift = [key for key, value in current.items()
             if saved.get(key, defaults.get(key)) != value]
    drift += sorted(set(saved) - set(current))
    return drift


def identity(c):
    # Check the effective training config saved by train.py, including the seed.
    logs = list((Path(c.LOG_DIR)/c.EXP_NAME).glob('train_*/config.txt'))
    if len(logs) != 1:
        raise ValueError(f'{c.EXP_NAME}: missing, resumed or mismatched training run')
    saved = _training_config(logs[0].read_text(encoding='utf-8'))
    current = _training_config(str(c))
    drift = _config_drift(saved, current, _training_config(_DEFAULT_CONFIG_TEXT))
    if drift:
        raise ValueError(f'{c.EXP_NAME}: missing, resumed or mismatched training run '
                         f'(fields: {drift[:5]})')
    weight = Path(c.OUTPUT_DIR)/c.EXP_NAME/'model_final.pth.tar'
    return dict(run=c.EXP_NAME, seed=c.SEED, epoch=c.TRAIN.END_EPOCH,
                config_sha256=sha256(logs[0]), model_sha256=sha256(weight))


def evidence(dest, info):
    return dict(info, split=SPLITS[dest.name],
                metrics_sha256=sha256(dest/'per_sample_performance.mat'),
                predictions_sha256=sha256(dest/'predictions_pose.mat'))


def folder(c, domain):
    return Path(table_dir(c.RESULT_DIR, c.EXP_NAME))/domain


def ensemble_recipe():
    # 诊断配置自己带 EXP_NAME 和集成成员；这里只校验它确实停在诊断口径上。
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=ENSEMBLE_CONFIG, opts=[]))
    if not c.TEST.ENSEMBLE_DIAGNOSTIC or DIAG_TAG not in c.EXP_NAME:
        raise ValueError('Check the ensemble diagnostic config')
    if len(c.TEST.ENSEMBLE_MODELS) != len(SEEDS):
        raise ValueError('The ensemble diagnostic must list every seed')
    return c


def ensemble_members(c):
    # 成员必须正好是三个 seed 的训练产物：权重 hash 取自训练记录，不接受替换。
    members = [identity(recipe('base', seed)[0]) for seed in SEEDS]
    listed = [Path(p).parent.name for p in c.TEST.ENSEMBLE_MODELS]
    if listed != [m['run'] for m in members]:
        raise ValueError('ENSEMBLE_MODELS must point at the three seed training runs')
    if len({m['model_sha256'] for m in members}) != len(members):
        raise ValueError('Repeated model across seeds')
    return members


def ensemble_evidence(dest, c, members):
    return dict(run=c.EXP_NAME, seeds=list(SEEDS), split=SPLITS[dest.name],
                config_sha256=sha256(Path(ENSEMBLE_CONFIG)),
                members=[dict(run=m['run'], seed=m['seed'],
                              model_sha256=m['model_sha256']) for m in members],
                metrics_sha256=sha256(dest/'per_sample_performance.mat'),
                predictions_sha256=sha256(dest/'predictions_pose.mat'))


def launch_ensemble(args):
    c = ensemble_recipe()
    members = ensemble_members(c)
    jobs = []
    for domain in args.domains:
        dest = folder(c, domain)
        if args.execute and dest.exists():
            raise FileExistsError(dest)
        cmd = [sys.executable, 'src/tools/test.py', '--cfg', ENSEMBLE_CONFIG,
               'TEST.TEST_CSV', SPLITS[domain]]
        jobs.append((cmd, dest))
    for cmd, dest in jobs:
        print(shlex.join(cmd), flush=True)
        if args.execute:
            subprocess.run(cmd, check=True)
            with (dest/'ensemble_diagnostic.json').open('x', encoding='utf-8') as f:
                json.dump(ensemble_evidence(dest, c, members), f, indent=2)


def launch(args):
    jobs = []
    for seed in args.seeds:
        c, opts = recipe(args.arm, seed)
        if args.stage == 'train':
            cmd = [sys.executable, 'src/train.py', '--cfg', CONFIG, *opts]
            jobs.append((cmd, None, None))
            continue
        info = identity(c) if args.execute else None
        for domain in args.domains:
            dest = folder(c, domain)
            if args.execute and dest.exists():
                raise FileExistsError(dest)
            cmd = [sys.executable, 'src/tools/test.py', '--cfg', CONFIG, *opts,
                   'TEST.MODEL_FILE', f'{c.EXP_NAME}/model_final.pth.tar',
                   'TEST.TEST_CSV', SPLITS[domain]]
            jobs.append((cmd, dest, info))
    for cmd, dest, info in jobs:
        print(shlex.join(cmd), flush=True)
        if args.execute:
            subprocess.run(cmd, check=True)
            if dest is not None:
                with (dest/'single_model.json').open('x', encoding='utf-8') as f:
                    json.dump(evidence(dest, info), f, indent=2)


def report(arm):
    rows = {d: [] for d in COUNTS}
    hashes = set()
    for seed in SEEDS:
        c, _ = recipe(arm, seed)
        info = identity(c)
        if info['model_sha256'] in hashes:
            raise ValueError('Repeated model across seeds')
        hashes.add(info['model_sha256'])
        for domain, n in COUNTS.items():
            dest = folder(c, domain)
            record = json.loads((dest/'single_model.json').read_text(encoding='utf-8'))
            if record != evidence(dest, info):
                raise ValueError(f'{dest}: model, config or split mismatch')
            rows[domain].append(summary(dest, n))

    passed = True
    for domain, scores in rows.items():
        mean = np.mean(scores, axis=0)
        print(domain, '[pose, q_deg, t_norm] mean', mean, 'std(ddof=0)', np.std(scores, axis=0))
        if domain in TARGETS:
            delta = mean - TARGETS[domain]
            print(domain, 'delta vs Table 8', delta)
            passed &= bool(delta[0] <= 0)
    print(arm, 'both HIL pose targets met:', passed)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('train', 'test', 'report', 'ensemble'))
    ap.add_argument('--arm', choices=list(ARMS), default='base')
    ap.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=list(SEEDS))
    ap.add_argument('--domains', nargs='+', choices=list(COUNTS), default=list(COUNTS))
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.domains)) != len(args.domains):
        ap.error('Repeated seed or domain')
    if args.stage != 'test' and args.domains != list(COUNTS):
        ap.error('--domains applies to test and ensemble only')
    if args.stage == 'ensemble' and args.arm != 'base':
        ap.error('ensemble is a baseline diagnostic; no --arm')
    if args.stage == 'report':
        if args.seeds != list(SEEDS) or args.execute:
            ap.error('report is read-only and requires all three seeds')
        report(args.arm)
    elif args.stage == 'ensemble':
        if args.seeds != list(SEEDS):
            ap.error('ensemble requires all three seeds')
        launch_ensemble(args)
    else:
        launch(args)


if __name__ == '__main__':
    main()
