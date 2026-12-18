"""P4: teacher distillability diagnostic for the v1.1 three-seed ensemble.

Diagnostic only.  Frozen zznet_v1.1 seed 2025/2026/2027 model_final weights
(eval, frozen parameters, no gradients), strict spnv3 decode, synthetic train
and synthetic validation frames only.  No HIL data, no training, no change to
any reported table or evaluation protocol.

Two independent source splits are evaluated:
  * train       : fixed 2,048-frame subset of synthetic/labels/train.csv
  * validation  : fixed 2,048-frame subset of synthetic/labels/validation.csv
                  (reuses the existing frozen validation manifest when present)

Four conditions per source split:
  * clean       : standard GT RoI x1.2 crop, no augmentation
  * train_aug   : complete zznet_v1.1 training pipeline:
                  random training crop (K in [1.0, 1.5], centre jitter 10%)
                  -> RC_mix -> DeepAugment (p=0.5) -> online style (p=0.5)
                  -> 5-of-10 RandAugment-style pixel ops.
                  Geometry and the GT heatmap are generated from the same
                  affine/keypoints; pixel ops do not move geometry.
  * overexpose_shadow : standard GT RoI x1.2 crop + fixed stress condition
                  (diag_lib.STRESS['overexpose_shadow']).
  * train_aug_overexpose_shadow : train_aug output + the same fixed stress
                  applied to the augmented 448 crop (independent diagnostic).

The three teachers always receive the exact same augmented image tensor for a
condition; augmentation parameters are sampled once per frame and never per
teacher.  Existing augmentation modules (RC_mix, DeepAugment CAE, online style,
RandAugment ops) are reused directly.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import hashlib
import json
import os.path as osp
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch

import _init_paths
import diag_lib as D
import diag_p_common as C
from diag_p2_ensemble import SEEDS, _add_eval
from dataset.target_generators import HeatmapGenerator
from dataset.transforms.build import _randaugment_ops
from dataset.transforms.randconv import apply_rc_mix_batch
from utils.deepaugment import OnlineDeepAugmentor
from utils.roi import (
    bbox_to_crop, crop_resize, points_to_crop, shift_box, square_expand_box,
)
from utils.style_augment import OnlineStyleAugmentor

CONDITIONS = ('clean', 'train_aug', 'overexpose_shadow',
              'train_aug_overexpose_shadow')
STRESS_CONDITION = 'overexpose_shadow'
DISPERSION_BINS = ((0.0, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 10.0),
                   (10.0, np.inf))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _load_csv(cfg, csv_rel):
    path = Path(cfg.DATASET.ROOT) / cfg.DATASET.DATANAME / str(csv_rel)
    return pd.read_csv(path, header=None), path


def _select_indices(total, frames, seed):
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(int(total), size=min(int(frames), int(total)),
                              replace=False))


def _heatmap_generator(cfg):
    return HeatmapGenerator(
        [int(in_size / cfg.DATASET.OUTPUT_SIZE[0])
         for in_size in cfg.DATASET.INPUT_SIZE],
        cfg.DATASET.NUM_KEYPOINTS, cfg.DATASET.SIGMA,
        udp=cfg.DATASET.UDP, input_size=cfg.DATASET.INPUT_SIZE,
        reflect_roi=cfg.DATASET.ROI.REFLECT_KEYPOINTS)


class V11PixelTransforms:
    """v1.1 5-of-10 RandAugment ops without the final normalization.

    The output is HWC uint8; normalisation is performed by the shared
    diag_lib.forward_heatmaps path so every condition/teacher sees identical
    tensor pixels.  With the same RNG seed this matches build_transforms(...,
    defer_online=False) before its Normalize/ToTensorV2 tail.
    """

    def __init__(self, cfg):
        if not cfg.AUGMENT.RANDAUGMENT:
            raise ValueError('P4 expects the v1.1 RANDAUGMENT=True pipeline')
        ops = _randaugment_ops(bool(cfg.AUGMENT.DEFAULT_FLARE))
        n_ops = min(int(cfg.AUGMENT.RANDAUGMENT_N), len(ops))
        self.compose = A.Compose(
            [A.SomeOf(ops, n=n_ops, replace=False, p=1.0)],
            bbox_params=A.BboxParams(format='albumentations',
                                     label_fields=['class_labels']))

    def __call__(self, image_hwc, bbox):
        out = self.compose(
            image=image_hwc, bboxes=[list(map(float, bbox))],
            class_labels=['tango'])
        image = out['image']
        if image.dtype != np.uint8:
            image = np.clip(np.round(image), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(image)


class V11TrainAugmenter:
    """Single shared v1.1 online training augmentation stream.

    Follows utils/style_pipeline.py: RC_mix (RANDCONV_FIRST + RANDCONV_MIX) ->
    per-image masked DeepAugment -> per-image masked online style -> per-image
    pixel ops.  The gate draws are made in chunks of 32, matching the training
    submission batch, and the stream is seeded once per source split; thus
    every frame gets one deterministic augmented image that is reused by all
    three teachers.
    """

    def __init__(self, cfg, device, seed, split_id):
        if not (cfg.AUGMENT.RANDCONV_FIRST and cfg.AUGMENT.RANDCONV_MIX
                and cfg.AUGMENT.APPLY_RANDOM_CONV):
            raise ValueError('P4 expects v1.1 RC_mix-first augmentation')
        if not cfg.AUGMENT.ONLINE_TEXTURE:
            raise ValueError('P4 expects v1.1 online texture randomization')
        if not cfg.AUGMENT.DEEPAUGMENT.ENABLE:
            raise ValueError('P4 expects v1.1 DeepAugment enabled')
        if bool(cfg.DATASET.ROI.KEEP_KEYPOINTS):
            raise ValueError('P4 expects v1.1 KEEP_KEYPOINTS=False')

        self.cfg = cfg
        self.device = torch.device(device)
        self.seed = int(seed)
        self.split_id = int(split_id)
        self.style_prob = float(cfg.AUGMENT.RANDOM_TEXTURE.PROB)
        self.deepaug_prob = float(cfg.AUGMENT.DEEPAUGMENT.PROB)
        self.randconv_prob = float(cfg.AUGMENT.RANDOM_CONV_PROB)

        self.style_augmentor = OnlineStyleAugmentor(
            cfg.AUGMENT.RANDOM_TEXTURE.ALPHA, device=device)
        self.deepaugment = OnlineDeepAugmentor(
            str(D.resolve_path(cfg.AUGMENT.DEEPAUGMENT.WEIGHTS)),
            prob=1.0, device=device,
            input_size=int(cfg.AUGMENT.DEEPAUGMENT.INPUT_SIZE),
            resample_prob=float(cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_PROB),
            resample_scope=str(cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE),
            skip_global_flip=bool(cfg.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP),
            shift_only=bool(cfg.AUGMENT.DEEPAUGMENT.SHIFT_ONLY))
        self.pixel = V11PixelTransforms(cfg)
        self.gate_batch = int(cfg.TRAIN.IMAGES_PER_GPU)
        self._seed_stream()
        self.style_masks = None
        self.deepaug_masks = None

    def _seed_stream(self):
        stream_seed = (self.seed * 1000003
                       + self.split_id * 100003) % (2 ** 31)
        random.seed(stream_seed)
        np.random.seed(stream_seed)
        torch.manual_seed(stream_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(stream_seed)
        self.gate_rng = random.Random(
            (self.seed * 7919 + self.split_id * 104729) % (2 ** 31))
        self.deepaugment._perturbed = None
        self.deepaugment.latent_counts[:] = 0

    def prepare_gates(self, n_frames):
        # Same order as StyleBeforeAugment._submit: per submitted batch, draw
        # style mask first, then DeepAugment mask; use the training batch size.
        style_masks, deepaug_masks = [], []
        pos = 0
        while pos < int(n_frames):
            chunk = min(self.gate_batch, int(n_frames) - pos)
            style_masks += [self.gate_rng.random() < self.style_prob
                            for _ in range(chunk)]
            deepaug_masks += [self.gate_rng.random() < self.deepaug_prob
                              for _ in range(chunk)]
            pos += chunk
        self.style_masks = np.asarray(style_masks, dtype=bool)
        self.deepaug_masks = np.asarray(deepaug_masks, dtype=bool)

    @staticmethod
    def _rc_seed(base_seed, position):
        return int((base_seed * 1000003 + int(position) * 4096) % (2 ** 31))

    def _pixel_seed(self, position):
        return int((self.seed * 1000003 + self.split_id * 100003
                    + int(position) * 4096 + 17) % (2 ** 31))

    @torch.no_grad()
    def augment_batch(self, crops_hwc, bboxes, positions):
        n = len(crops_hwc)
        if self.style_masks is None or len(self.style_masks) < max(positions) + 1:
            raise RuntimeError('prepare_gates(n_frames) must be called first')
        images = torch.from_numpy(
            np.stack([np.ascontiguousarray(c).transpose(2, 0, 1)
                      for c in crops_hwc], axis=0)).to(torch.uint8)

        # 1) RC_mix on raw uint8 values, following StyleBeforeAugment.
        seeds = [self._rc_seed(self.seed, int(p)) for p in positions]
        x = images.to(self.device).float()
        mixed = apply_rc_mix_batch(x, seeds, prob=self.randconv_prob)
        images = mixed.clamp(0.0, 255.0).round().to(torch.uint8).cpu()

        style_selected = [i for i, p in enumerate(positions)
                          if bool(self.style_masks[int(p)])]
        deepaug_selected = [i for i, p in enumerate(positions)
                            if bool(self.deepaug_masks[int(p)])]

        # 2) DeepAugment then online style on [0,1] float, exact pipeline order.
        if deepaug_selected or style_selected:
            x = images.to(self.device).float().div_(255.0)
            if deepaug_selected:
                idx = torch.tensor(deepaug_selected, dtype=torch.long,
                                   device=self.device)
                x[idx] = self.deepaugment(x[idx], normalized=False)
            if style_selected:
                idx = torch.tensor(style_selected, dtype=torch.long,
                                   device=self.device)
                x[idx] = self.style_augmentor(x[idx], normalized=False)
            styled = x.clamp(0.0, 1.0).mul_(255.0).round().to(
                torch.uint8).cpu().numpy()
        else:
            styled = images.numpy()

        # 3) Per-image 5-of-10 pixel ops with isolated RNG (does not disturb
        #    the DeepAugment/style stream).
        out = []
        for i, p in enumerate(positions):
            hwc = np.ascontiguousarray(styled[i].transpose(1, 2, 0))
            py_state = random.getstate()
            np_state = np.random.get_state()
            try:
                seed = self._pixel_seed(p)
                random.seed(seed)
                np.random.seed(seed)
                cv2.setRNGSeed(seed)
                out.append(self.pixel(hwc, bboxes[i]))
            finally:
                random.setstate(py_state)
                np.random.set_state(np_state)
        return out


def _raw_box(gt):
    points = np.asarray(gt, dtype=np.float64).reshape(-1, 2)
    return np.array([points[:, 0].min(), points[:, 1].min(),
                     points[:, 0].max(), points[:, 1].max()],
                    dtype=np.float64)


def _train_crop(image, gt, cfg, geom_rng):
    raw_box = _raw_box(gt)
    k = geom_rng.uniform(float(cfg.DATASET.ROI.K_MIN),
                         float(cfg.DATASET.ROI.K_MAX))
    box = square_expand_box(raw_box, k, float(cfg.DATASET.ROI.MIN_SIDE))
    jitter = float(cfg.DATASET.ROI.CENTER_JITTER) * (box[2] - box[0])
    if jitter > 0:
        box = shift_box(box, geom_rng.uniform(-jitter, jitter),
                        geom_rng.uniform(-jitter, jitter))
    crop, affine = crop_resize(
        image, box, tuple(map(int, cfg.DATASET.INPUT_SIZE)),
        border_mode=str(cfg.DATASET.ROI.CROP_BORDER))
    kp_norm = points_to_crop(gt, affine, cfg.DATASET.INPUT_SIZE)
    bbox = np.clip(bbox_to_crop(raw_box, affine, cfg.DATASET.INPUT_SIZE),
                   0.0, 1.0).astype(np.float32)
    return crop, affine, kp_norm, bbox


def _prepare_raw_frame(cfg, row, root, camera, xyz, generator, position,
                       geom_seed_base, split_id):
    filename = str(row[0])
    image = cv2.imread(osp.join(root, 'synthetic/images', filename),
                       cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(filename)
    gt = D.project_gt(row, camera, xyz)

    # Standard evaluation crop (GT RoI x1.2), used by clean and fixed stress.
    clean_crop, clean_affine, kp_clean, _ = D.prepare_crop(
        image, gt, val_k=float(cfg.DATASET.ROI.VAL_K),
        out_size=tuple(map(int, cfg.DATASET.INPUT_SIZE)))
    clean_meta = {
        'filename': filename, 'gt': gt, 'affine': clean_affine,
        'gt_crop': kp_clean * np.asarray(D.INPUT_SIZE),
        'q_gt': np.asarray(row[5:9], dtype=np.float64),
        't_gt': np.asarray(row[9:12], dtype=np.float64),
    }
    clean_hm = generator(kp_clean)
    clean_roundtrip = float(np.max(np.linalg.norm(
        D.crop_to_original(kp_clean * np.asarray(D.INPUT_SIZE),
                           clean_affine) - gt, axis=1)))

    # Complete training geometry crop, deterministic per manifest position.
    geom_seed = int((geom_seed_base * 1000003 + split_id * 100003
                     + int(position) * 7919 + 31) % (2 ** 31))
    geom_rng = random.Random(geom_seed)
    train_crop, train_affine, kp_train, bbox = _train_crop(
        image, gt, cfg, geom_rng)
    train_meta = {
        'filename': filename, 'gt': gt, 'affine': train_affine,
        'gt_crop': kp_train * np.asarray(D.INPUT_SIZE),
        'q_gt': np.asarray(row[5:9], dtype=np.float64),
        't_gt': np.asarray(row[9:12], dtype=np.float64),
    }
    train_hm = generator(kp_train)
    # Keypoints and heatmap target are generated from the same normalised
    # coordinates; re-projecting them through the crop affine must return the
    # original GT projection exactly.
    train_roundtrip = float(np.max(np.linalg.norm(
        D.crop_to_original(kp_train * np.asarray(D.INPUT_SIZE),
                           train_affine) - gt, axis=1)))
    return {
        'filename': filename,
        'clean_crop': np.ascontiguousarray(clean_crop),
        'clean_meta': clean_meta,
        'clean_hm': clean_hm,
        'train_crop': np.ascontiguousarray(train_crop),
        'train_meta': train_meta,
        'train_hm': train_hm,
        'train_bbox': bbox,
        'clean_roundtrip': clean_roundtrip,
        'train_roundtrip': train_roundtrip,
    }


def _prepare_batch(cfg, gen, root, camera, xyz, split, indices, positions,
                   geom_seed, split_id, workers):
    function = lambda p: _prepare_raw_frame(
        cfg, split.iloc[int(indices[p])], root, camera, xyz, gen, p,
        geom_seed, split_id)
    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            return list(pool.map(function, positions))
    return [function(p) for p in positions]


def _eval_and_record(crops, metas, target_hms, frame_rows,
                     models, camera, xyz, device, condition):
    # One augmented image list per condition; the loop below passes the exact
    # same list/tensor to each teacher, never re-sampling augmentation.
    teacher_hms = [D.forward_heatmaps(model, crops, device) for model in models]
    ensemble_hm = np.mean(np.stack(teacher_hms, axis=0), axis=0)
    for i, meta in enumerate(metas):
        row = {'filename': meta['filename']}
        dark_list, q_list, seed_errors = [], [], []
        for seed, hms in zip(SEEDS, teacher_hms):
            res = C.eval_heatmap(hms[i], meta, camera, xyz)
            _add_eval(row, f'seed{seed}', res)
            row[f'seed{seed}_heatmap_mse'] = float(
                np.mean((hms[i] - target_hms[i]) ** 2))
            dark_list.append(res['dark_px'])
            q_list.append(res['q_pred'])
            seed_errors.append(res['er'])
        res_ens = C.eval_heatmap(ensemble_hm[i], meta, camera, xyz)
        _add_eval(row, 'ensemble', res_ens)
        row['ensemble_heatmap_mse'] = float(
            np.mean((ensemble_hm[i] - target_hms[i]) ** 2))
        spread_mean, spread_max, spread_frac = C.keypoint_spread(dark_list)
        row['seed_kp_spread_mean_px'] = spread_mean
        row['seed_kp_spread_max_px'] = spread_max
        row['seed_kp_spread_frac_gt10'] = spread_frac
        row['seed_pose_dispersion_deg'] = C.pose_dispersion_deg(q_list)
        row['seed_mean_er'] = float(np.nanmean(seed_errors))
        row['seed_min_er'] = float(np.nanmin(seed_errors))
        row['seed_max_er'] = float(np.nanmax(seed_errors))
        row['seed_fail30_any'] = bool(any(
            bool(row[f'seed{s}_fail30']) for s in SEEDS))
        row['seed_fail30_all'] = bool(all(
            bool(row[f'seed{s}_fail30']) for s in SEEDS))
        frame_rows[condition].append(row)


def _summarize_condition(frame, condition):
    prefixes = [f'seed{s}' for s in SEEDS] + ['ensemble']
    summary = {
        'condition': condition,
        'frames': int(len(frame)),
        'metrics': {},
        'paired_vs_each_seed': {},
        'failure_relation': {},
        'dispersion_bins': {},
    }
    for prefix in prefixes:
        metric = C.summarize_column(frame, prefix)
        mse = frame[f'{prefix}_heatmap_mse'].to_numpy(dtype=np.float64)
        metric['heatmap_mse_mean'] = float(np.nanmean(mse))
        metric['heatmap_mse_median'] = float(np.nanmedian(mse))
        summary['metrics'][prefix] = metric

    for seed in SEEDS:
        summary['paired_vs_each_seed'][f'seed{seed}'] = C.paired_compare(
            frame, f'seed{seed}', 'ensemble')
    summary['ensemble_vs_seed_mean_error'] = C.bootstrap_paired(
        frame['ensemble_er'].to_numpy(dtype=np.float64)
        - frame['seed_mean_er'].to_numpy(dtype=np.float64))
    frame['seed_mean_heatmap_mse'] = frame[
        [f'seed{s}_heatmap_mse' for s in SEEDS]].mean(axis=1)
    summary['ensemble_vs_seed_mean_heatmap_mse'] = C.bootstrap_paired(
        frame['ensemble_heatmap_mse'].to_numpy(dtype=np.float64)
        - frame['seed_mean_heatmap_mse'].to_numpy(dtype=np.float64))
    summary['frame_fraction_ensemble_better_than_seed_mean'] = float(
        (frame['ensemble_er'].to_numpy(dtype=np.float64)
         < frame['seed_mean_er'].to_numpy(dtype=np.float64)).mean())
    summary['oracle_min_seed_error_mean'] = float(
        frame['seed_min_er'].to_numpy(dtype=np.float64).mean())
    summary['teacher_dispersion'] = {
        col: D.summarize_errors(frame[col].to_numpy(dtype=np.float64))
        for col in ('seed_kp_spread_mean_px', 'seed_kp_spread_max_px',
                    'seed_kp_spread_frac_gt10', 'seed_pose_dispersion_deg')
    }

    ens_f = frame['ensemble_fail30'].astype(bool).to_numpy()
    any_seed_f = frame['seed_fail30_any'].astype(bool).to_numpy()
    all_seed_f = frame['seed_fail30_all'].astype(bool).to_numpy()
    summary['failure_relation'] = {
        'any_seed_f30': int(any_seed_f.sum()),
        'all_seeds_f30': int(all_seed_f.sum()),
        'ensemble_f30': int(ens_f.sum()),
        'ensemble_f30_when_any_seed_f30': int((ens_f & any_seed_f).sum()),
        'ensemble_passes_when_any_seed_f30': int((~ens_f & any_seed_f).sum()),
        'ensemble_fails_when_all_seeds_pass': int((ens_f & ~any_seed_f).sum()),
        'ensemble_passes_when_all_seeds_f30': int((~ens_f & all_seed_f).sum()),
        'ensemble_fails_when_all_seeds_f30': int((ens_f & all_seed_f).sum()),
    }
    for low, high in DISPERSION_BINS:
        mask = ((frame['seed_kp_spread_mean_px'] >= low)
                & (frame['seed_kp_spread_mean_px'] < high)).to_numpy()
        if not mask.any():
            continue
        key = f'{low:g}-{high:g}'
        sub = frame.loc[mask]
        summary['dispersion_bins'][key] = {
            'frames': int(mask.sum()),
            'seed_mean_er': float(sub['seed_mean_er'].mean()),
            'ensemble_er': float(sub['ensemble_er'].mean()),
            'diff_ensemble_minus_seed_mean': float(
                (sub['ensemble_er'] - sub['seed_mean_er']).mean()),
            'seed_fail30_any': int(sub['seed_fail30_any'].astype(bool).sum()),
            'ensemble_fail30': int(sub['ensemble_fail30'].astype(bool).sum()),
        }
    return summary


def _load_split_manifest(args, cfg, outdir):
    train_split, train_csv = _load_csv(cfg, cfg.TRAIN.TRAIN_CSV)
    val_split, val_csv = _load_csv(cfg, cfg.TRAIN.VAL_CSV)

    train_indices = _select_indices(len(train_split), args.frames,
                                    args.train_seed)
    val_selection = {
        'source': 'fixed random subset',
        'seed': int(args.val_seed),
        'method': 'numpy default_rng choice without replacement, sorted',
    }
    val_indices = None
    if args.val_manifest and Path(args.val_manifest).is_file():
        with open(args.val_manifest, 'r', encoding='utf-8') as handle:
            existing = json.load(handle)
        source = existing.get('source_csv')
        if source and Path(source).resolve() == val_csv.resolve():
            val_indices = np.asarray(
                existing['selection']['indices'], dtype=np.int64)
            val_selection = {
                'source': 'reused existing frozen manifest',
                'manifest': str(args.val_manifest),
                'manifest_sha256': _sha256(args.val_manifest),
                'seed': int(existing['selection'].get('seed', args.val_seed)),
                'method': existing['selection'].get('method', ''),
            }
    if val_indices is None:
        val_indices = _select_indices(len(val_split), args.frames,
                                      args.val_seed)
    val_indices = val_indices[:min(int(args.frames), len(val_indices))]
    train_indices = train_indices[:min(int(args.frames), len(train_indices))]
    if args.limit_frames:
        train_indices = train_indices[:min(int(args.limit_frames),
                                           len(train_indices))]
        val_indices = val_indices[:min(int(args.limit_frames), len(val_indices))]

    manifest = {
        'version': 'diag-p4-distill-manifest-v1-20261217',
        'purpose': 'P4 teacher distillability diagnostic (no training)',
        'seeds': {
            'train_selection': int(args.train_seed),
            'validation_selection': int(args.val_seed),
            'augmentation': int(args.aug_seed),
            'teachers': list(SEEDS),
        },
        'sources': {
            'train': {
                'csv': str(train_csv),
                'sha256': _sha256(train_csv),
                'rows': int(len(train_split)),
                'selection': {
                    'seed': int(args.train_seed),
                    'method': 'numpy default_rng choice without replacement, sorted',
                    'requested_frames': int(args.frames),
                    'frames': int(len(train_indices)),
                    'indices': [int(i) for i in train_indices],
                    'filenames': [str(train_split.iloc[int(i), 0])
                                  for i in train_indices],
                },
            },
            'validation': {
                'csv': str(val_csv),
                'sha256': _sha256(val_csv),
                'rows': int(len(val_split)),
                'selection': dict(
                    val_selection,
                    requested_frames=int(args.frames),
                    frames=int(len(val_indices)),
                    indices=[int(i) for i in val_indices],
                    filenames=[str(val_split.iloc[int(i), 0])
                               for i in val_indices]),
            },
        },
        'conditions': list(CONDITIONS),
        'condition_definitions': {
            'clean': 'standard GT RoI x1.2 crop, no augmentation',
            'train_aug': (
                'complete zznet_v1.1 training augmentation: random training '
                'crop K in [K_MIN,K_MAX] + centre jitter -> RC_mix -> '
                'DeepAugment (p=PROB) -> online style (p=PROB) -> 5-of-10 '
                'RandAugment-style pixel ops; GT heatmap recomputed from the '
                'same crop keypoints'),
            'overexpose_shadow': (
                'standard GT RoI x1.2 crop + frozen diag_lib.STRESS'
                '["overexpose_shadow"] photometric perturbation'),
            'train_aug_overexpose_shadow': (
                'complete v1.1 train_aug output followed by the same frozen '
                'overexpose_shadow photometric perturbation (independent '
                'diagnostic; stress applied last on the 448 crop)'),
        },
        'teacher_input_policy': (
            'one augmented image per frame per condition; the exact same '
            'uint8 image list is passed to all three frozen teachers'),
        'augmentation_seed_note': (
            'per-split geometry uses geom_seed=(aug_seed*1000003 + split_id*'
            '100003 + position*7919 + 31) mod 2^31; RC_mix and pixel-op '
            'seeds are position-based; online DeepAugment/style use the '
            'shared stream seeded from aug_seed/split_id with 32-frame gate '
            'chunks; all teachers share the resulting image'),
    }
    # Save manifest and effective config snapshot before any inference.
    manifest_path = Path(outdir) / 'manifest.json'
    D.write_json(manifest_path, C.json_safe(manifest))
    config_path = Path(outdir) / 'config_snapshot.txt'
    config_path.write_text(str(cfg), encoding='utf-8')
    manifest['config_snapshot'] = {
        'path': str(config_path),
        'sha256': _sha256(config_path),
    }
    # Rewrite once with the snapshot metadata; keep the same content otherwise.
    D.write_json(manifest_path, C.json_safe(manifest))
    return {
        'train': (train_split, train_indices),
        'validation': (val_split, val_indices),
        'manifest': manifest,
        'manifest_path': manifest_path,
        'config_path': config_path,
    }


def run_split(args, split_name, split_df, indices, manifest_info, models,
              cfg, camera, xyz, generator, outdir):
    root = osp.join(cfg.DATASET.ROOT, cfg.DATASET.DATANAME)
    split_id = 0 if split_name == 'train' else 1
    conditions = [c for c in args.conditions if c in CONDITIONS]
    need_train_aug = any(c in ('train_aug', 'train_aug_overexpose_shadow')
                         for c in conditions)

    augmenter = None
    if need_train_aug:
        augmenter = V11TrainAugmenter(cfg, args.device, args.aug_seed,
                                      split_id)
        augmenter.prepare_gates(len(indices))

    rows_by_condition = {c: [] for c in conditions}
    geometry_max = {'clean': 0.0, 'train_aug': 0.0}
    frame_rows = {c: [] for c in conditions}
    n_total = len(indices)
    batch = int(args.batch_frames)
    for start in range(0, n_total, batch):
        positions = list(range(start, min(start + batch, n_total)))
        prepared = _prepare_batch(
            cfg, generator, root, camera, xyz, split_df, indices, positions,
            args.aug_seed, split_id, args.load_workers)
        clean_crops = [item['clean_crop'] for item in prepared]
        clean_metas = [item['clean_meta'] for item in prepared]
        clean_hms = [item['clean_hm'] for item in prepared]
        train_metas = [item['train_meta'] for item in prepared]
        train_hms = [item['train_hm'] for item in prepared]
        train_bboxes = [item['train_bbox'] for item in prepared]
        for item in prepared:
            geometry_max['clean'] = max(geometry_max['clean'],
                                        float(item['clean_roundtrip']))
            geometry_max['train_aug'] = max(geometry_max['train_aug'],
                                            float(item['train_roundtrip']))
        if geometry_max['clean'] > 1e-5 or geometry_max['train_aug'] > 1e-5:
            raise RuntimeError(f'{split_name}: crop/keypoint roundtrip failed '
                               f'{geometry_max}')

        train_aug_crops = None
        if need_train_aug:
            train_crops = [item['train_crop'] for item in prepared]
            train_aug_crops = augmenter.augment_batch(
                train_crops, train_bboxes, positions)

        variants = {}
        if 'clean' in conditions:
            variants['clean'] = (clean_crops, clean_metas, clean_hms)
        if 'overexpose_shadow' in conditions:
            variants['overexpose_shadow'] = (
                [D.apply_photometric(c, STRESS_CONDITION)
                 for c in clean_crops],
                clean_metas, clean_hms)
        if 'train_aug' in conditions:
            variants['train_aug'] = (train_aug_crops, train_metas, train_hms)
        if 'train_aug_overexpose_shadow' in conditions:
            variants['train_aug_overexpose_shadow'] = (
                [D.apply_photometric(c, STRESS_CONDITION)
                 for c in train_aug_crops],
                train_metas, train_hms)

        for condition in conditions:
            crops, metas, target_hms = variants[condition]
            _eval_and_record(crops, metas, target_hms, frame_rows,
                             models, camera, xyz, args.device, condition)

        done = min(start + batch, n_total)
        if done % 128 == 0 or done == n_total:
            print(f'P4 {split_name}: {done}/{n_total} frames', flush=True)

    split_summary = {
        'split': split_name,
        'frames': int(len(indices)),
        'geometry_check': {
            'clean_crop_roundtrip_px_max': geometry_max['clean'],
            'train_aug_crop_roundtrip_px_max': geometry_max['train_aug'],
            'note': ('GT keypoints are mapped through the exact crop affine '
                     'and inverted; the heatmap target is generated from the '
                     'same normalised keypoints as meta gt_crop'),
        },
        'conditions': {},
    }
    if augmenter is not None:
        split_summary['augmentation_counters'] = {
            'deepaugment_selected': int(augmenter.deepaug_masks.sum()),
            'style_selected': int(augmenter.style_masks.sum()),
            'deepaugment_latent_option_counts':
                [int(v) for v in augmenter.deepaugment.latent_counts],
        }
    for condition in conditions:
        frame = pd.DataFrame(frame_rows[condition])
        frame.to_csv(osp.join(outdir, f'per_frame_{split_name}_{condition}.csv'),
                     index=False)
        summary = _summarize_condition(frame, condition)
        split_summary['conditions'][condition] = summary
        metrics = summary['metrics']
        ens = metrics['ensemble']
        seed_mean = float(np.mean(
            [metrics[f'seed{s}']['er_mean'] for s in SEEDS]))
        print(
            f'P4 {split_name}/{condition}: '
            f'seed_mean E_q {seed_mean:.4f} F30 '
            f'{[metrics[f"seed{s}"]["fail30_count"] for s in SEEDS]} | '
            f'ensemble E_q {ens["er_mean"]:.4f} F30 '
            f'{ens["fail30_count"]} J6 {ens["j6_count"]}', flush=True)
    return split_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', default='noflip_shift')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--frames', type=int, default=2048)
    parser.add_argument('--limit-frames', type=int, default=0)
    parser.add_argument('--batch-frames', type=int, default=16)
    parser.add_argument('--load-workers', type=int, default=4)
    parser.add_argument('--train-seed', type=int, default=20261217)
    parser.add_argument('--val-seed', type=int, default=20261215)
    parser.add_argument('--aug-seed', type=int, default=20261217)
    parser.add_argument('--val-manifest',
                        default='results/diagnostics/nearside_stress/manifest.json')
    parser.add_argument('--splits', default='train,validation')
    parser.add_argument('--conditions', default=','.join(CONDITIONS))
    parser.add_argument('--out', default='results/diagnostics/p4_distill')
    args = parser.parse_args()
    args.conditions = [c.strip() for c in args.conditions.split(',')
                       if c.strip()]
    unknown = [c for c in args.conditions if c not in CONDITIONS]
    if unknown:
        raise SystemExit(f'unknown conditions {unknown}; known {CONDITIONS}')
    splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    unknown = [s for s in splits if s not in ('train', 'validation')]
    if unknown:
        raise SystemExit(f'unknown splits {unknown}')

    outdir = D.ensure_dir(args.out)
    # Resolve the v1.1 config before selecting frames / writing snapshots.
    cfg = D.load_config(SEEDS[0], args.arm)
    manifest_info = _load_split_manifest(args, cfg, outdir)
    camera = D.load_camera(cfg)
    xyz = D.load_xyz(cfg)
    generator = _heatmap_generator(cfg)

    models = []
    weights = []
    for seed in SEEDS:
        cfg_s, model_s, weight_s = D.load_model(seed, args.device, args.arm)
        model_s.eval()
        for param in model_s.parameters():
            param.requires_grad_(False)
        models.append(model_s)
        weights.append({
            'seed': int(seed),
            'path': str(weight_s),
            'sha256': _sha256(weight_s),
        })
        print(f'P4 loaded teacher seed {seed}: {weight_s}', flush=True)

    payload = {
        'version': 'diag-p4-distill-v1-20261217',
        'purpose': 'P4 teacher distillability diagnostic (no training)',
        'arm': args.arm,
        'seeds': list(SEEDS),
        'weights': weights,
        'weights_frozen': True,
        'gradients_disabled': True,
        'model_eval': True,
        'manifest': {
            'path': str(manifest_info['manifest_path']),
            'sha256': _sha256(manifest_info['manifest_path']),
            'config_snapshot': manifest_info['manifest']['config_snapshot'],
        },
        'conditions': args.conditions,
        'protocol': (
            'strict spnv3: GT RoI x1.2 (clean/stress), all 11 peaks, '
            'Huang UDP/DARK, plain EPnP; synthetic raw angular error, '
            'fail30 = raw error > 30 deg, J6 = >=6 points DARK error > 10 px'),
        'splits': {},
    }
    for split_name in splits:
        split_df, indices = manifest_info[split_name]
        payload['splits'][split_name] = run_split(
            args, split_name, split_df, indices, manifest_info, models, cfg,
            camera, xyz, generator, outdir)
    D.write_json(osp.join(outdir, 'summary.json'), C.json_safe(payload))
    print(json.dumps(C.json_safe(payload), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
