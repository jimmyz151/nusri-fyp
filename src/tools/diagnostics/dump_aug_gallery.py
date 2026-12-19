"""Dump one clean RoI crop and one image per augmentation op.

Every panel starts from the *same* clean 448x448 crop and applies exactly one
augmentation from the current zznet-S v1.9 / D2-B training recipe
(``configs/active/zznet-S-midgeom-camera.yaml``).  The panels are illustrative:
they are not cumulative, and no ImageNet normalization is applied.

The source frame is a copy under ``results/reference/`` (outside SPEED+), so
this script never reads any image, mask, style, or label file under SPEED+.
D2 local exposure needs a surface map; without the SPEED+ Legrand mask this
script builds an illustrative two-face map from the crop foreground (left and
right halves of the detected object) and says so in the panel title.

Usage:
    PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master" \
    $PY src/tools/diagnostics/dump_aug_gallery.py
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
import random
from types import SimpleNamespace

import albumentations as A
import cv2
import numpy as np
import yaml

import _init_paths  # noqa: F401
from utils.roi import square_expand_box, crop_resize, bbox_to_crop

SEED = 20261219
INPUT_SIZE = (448, 448)
VAL_K = 1.2
SRC_IMAGE = 'results/reference/zznet_baseline/lightbox/150+/img004658.jpg'
CFG_YAML = 'configs/active/zznet-S-midgeom-camera.yaml'
OUT_DIR = 'results/diagnostics/aug_gallery'


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    cv2.setRNGSeed(seed)


def detect_foreground_box(frame_bgr):
    """Dark-background lightbox frame: threshold above border background."""
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gb = cv2.GaussianBlur(g, (7, 7), 0)
    border = np.concatenate([g[:8].ravel(), g[-8:].ravel(),
                             g[:, :8].ravel(), g[:, -8:].ravel()])
    bg = float(np.median(border))
    mask = (gb > bg + max(12.0, 3.0 * float(np.std(border)))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    big = [i for i in range(1, n)
           if stats[i, cv2.CC_STAT_AREA] > 0.003 * mask.size]
    if not big:
        raise RuntimeError('Could not detect the spacecraft in the source frame')
    fg = np.isin(lab, big)
    ys, xs = np.nonzero(fg)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1],
                    dtype=np.float64), fg


def make_illustrative_surface(crop_bgr):
    """Two-face pseudo surface map (ids 1/2) from the crop foreground."""
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([g[:6].ravel(), g[-6:].ravel(),
                             g[:, :6].ravel(), g[:, -6:].ravel()])
    bg = float(np.median(border))
    fg = (g > bg + 12.0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    keep = [i for i in range(1, n)
            if stats[i, cv2.CC_STAT_AREA] > 0.002 * fg.size]
    fg = np.isin(lab, keep)
    ys, xs = np.nonzero(fg)
    if len(xs) == 0:
        raise RuntimeError('Empty foreground when building the D2 surface map')
    split_x = int(np.median(xs))
    h, w = g.shape
    xx = np.arange(w)[None, :]
    surface = np.zeros((h, w), dtype=np.uint8)
    surface[fg & (xx <= split_x)] = 1
    surface[fg & (xx > split_x)] = 2
    return surface, fg


def save_rgb(path, image_bgr):
    ok = cv2.imwrite(path, image_bgr)
    if not ok:
        raise RuntimeError('Failed to write ' + path)


def uint8_round(x):
    return x.clamp(0.0, 1.0).mul(255.0).round().byte()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', default=SRC_IMAGE)
    ap.add_argument('--cfg', default=CFG_YAML)
    ap.add_argument('--out', default=OUT_DIR)
    ap.add_argument('--seed', type=int, default=SEED)
    args = ap.parse_args()

    with open(args.cfg, 'r') as f:
        cfg = yaml.safe_load(f)
    os.makedirs(args.out, exist_ok=True)

    frame = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(args.image)
    raw_box, _ = detect_foreground_box(frame)
    box = square_expand_box(raw_box, VAL_K, 1.0)
    clean, affine = crop_resize(frame, box, INPUT_SIZE, border_mode='reflect101')
    bbox_norm = np.clip(bbox_to_crop(raw_box, affine, INPUT_SIZE), 0.0, 1.0)

    panels = [('00_clean_crop', 'clean crop (448x448, RoI K=1.2)', clean)]

    # ---- GPU/online augmentations, invoked one at a time on the clean crop.
    # RC_mix: training applies it on uint8-valued floats (0..255), prob=0.5.
    # seed 5 keeps the draw in a moderate (non near-black) regime for display.
    rc_seed = 5
    seed_all(rc_seed)
    from dataset.transforms.randconv import apply_rc_mix_batch
    x = torch.from_numpy(np.ascontiguousarray(clean.transpose(2, 0, 1)))[None].float()
    mixed = apply_rc_mix_batch(x, [rc_seed], prob=1.0)
    rc = mixed.clamp(0.0, 255.0).round().byte()[0].permute(1, 2, 0).numpy()
    panels.append(('01_rc_mix', 'RC_mix (kernel k in {1,3,5,7}, p=0.5)', rc))

    # DeepAugment CAE (same weights / distortion as training).
    seed_all()
    from utils.deepaugment import OnlineDeepAugmentor
    deepaug = OnlineDeepAugmentor(
        cfg['AUGMENT']['DEEPAUGMENT']['WEIGHTS'], prob=1.0, device='cpu',
        input_size=cfg['AUGMENT']['DEEPAUGMENT']['INPUT_SIZE'],
        resample_prob=cfg['AUGMENT']['DEEPAUGMENT']['RESAMPLE_PROB'],
        resample_scope=cfg['AUGMENT']['DEEPAUGMENT']['RESAMPLE_SCOPE'],
        skip_global_flip=cfg['AUGMENT']['DEEPAUGMENT']['SKIP_GLOBAL_FLIP'],
        shift_only=cfg['AUGMENT']['DEEPAUGMENT']['SHIFT_ONLY'])
    x = torch.from_numpy(np.ascontiguousarray(clean.transpose(2, 0, 1)))[None].div(255.0)
    da = uint8_round(deepaug(x, normalized=False))[0].permute(1, 2, 0).numpy()
    panels.append(('02_deepaugment_cae',
                   'DeepAugment (CAE, no global flip, p=0.5)', da))

    # Online texture randomization (Ghiasi style, alpha=0.5).
    seed_all()
    from utils.style_augment import OnlineStyleAugmentor
    style_aug = OnlineStyleAugmentor(
        cfg['AUGMENT']['RANDOM_TEXTURE']['ALPHA'], device='cpu')
    x = torch.from_numpy(np.ascontiguousarray(clean.transpose(2, 0, 1)))[None].div(255.0)
    st = uint8_round(style_aug(x, normalized=False))[0].permute(1, 2, 0).numpy()
    panels.append(('03_online_style',
                   'Online style (Ghiasi, alpha=0.5, p=0.5)', st))

    # ---- SPNv3 Table 1 pixel ops, each concrete op shown on its own.
    table1 = [
        ('04_random_brightness_contrast', 'RandomBrightnessContrast',
         A.RandomBrightnessContrast(p=1.0)),
        ('05_gaussian_blur', 'GaussianBlur', A.GaussianBlur(p=1.0)),
        ('06_median_blur', 'MedianBlur', A.MedianBlur(p=1.0)),
        ('07_defocus', 'Defocus', A.Defocus(p=1.0)),
        ('08_gauss_noise', 'GaussNoise', A.GaussNoise(p=1.0)),
        ('09_iso_noise', 'ISONoise', A.ISONoise(p=1.0)),
        ('10_multiplicative_noise', 'MultiplicativeNoise',
         A.MultiplicativeNoise(p=1.0)),
        ('11_posterize', 'Posterize', A.Posterize(p=1.0)),
        ('12_sharpen', 'Sharpen', A.Sharpen(p=1.0)),
        ('13_solarize', 'Solarize', A.Solarize(p=1.0)),
        ('14_spatter', 'Spatter', A.Spatter(p=1.0)),
        ('15_equalize', 'Equalize', A.Equalize(p=1.0)),
        ('16_random_gamma', 'RandomGamma', A.RandomGamma(p=1.0)),
    ]
    for key, title, op in table1:
        # MultiplicativeNoise is usually tiny; seed 5 gives a visible draw.
        seed_all(5 if key == '10_multiplicative_noise' else args.seed)
        img = op(image=clean)['image']
        panels.append((key, 'Table1: ' + title, img))

    # BoxSunFlare: albumentations flare center restricted to the GT box.
    seed_all()
    from dataset.transforms.build import BoxSunFlare
    flare_transform = A.Compose(
        [BoxSunFlare(p=1.0)],
        bbox_params=A.BboxParams(format='albumentations',
                                 label_fields=['class_labels']))
    flare = flare_transform(image=clean, bboxes=[bbox_norm.tolist()],
                            class_labels=['tango'])['image']
    panels.append(('17_box_sun_flare',
                   'Table1: BoxSunFlare (flare center in GT box)', flare))

    # ---- D2-B local exposure with an illustrative two-face surface map.
    le = SimpleNamespace(**cfg['LOCAL_EXPOSURE'])
    surface, fg = make_illustrative_surface(clean)
    from dataset.transforms.local_exposure import apply_local_exposure_once
    d2_img = None
    d2_stats = None
    for seed in range(1, 2000):
        seed_all(seed)
        out, stats, _ = apply_local_exposure_once(
            clean, surface, None, le, seed, force_trigger=True)
        if stats.get('region_count') == 2:
            d2_img, d2_stats = out, stats
            break
    if d2_img is None:
        seed_all(args.seed)
        d2_img, d2_stats, _ = apply_local_exposure_once(
            clean, surface, None, le, args.seed, force_trigger=True)
    panels.append(('18_d2_local_exposure',
                   'D2-B LocalExposure (illustrative surface map)', d2_img))

    # ---- Write individual PNGs + a small metadata record.
    info = {
        'source_image': args.image,
        'source_size': [int(frame.shape[1]), int(frame.shape[0])],
        'raw_box': [float(v) for v in raw_box],
        'crop_box': [float(v) for v in box],
        'affine': [float(v) for v in affine],
        'seed': args.seed,
        'illustrative_seed_overrides': {
            '01_rc_mix': 5, '10_multiplicative_noise': 5,
        },
        'config': args.cfg,
        'd2_illustrative_mask': {
            'note': 'two-face split of crop foreground; not the SPEED+ Legrand mask',
            'foreground_px': int(fg.sum()),
            'face_px': [int((surface == 1).sum()), int((surface == 2).sum())],
            'region_count': int(d2_stats.get('region_count', 0)),
            'roles': d2_stats.get('roles', []),
            'faces': d2_stats.get('faces', []),
        },
        'panels': [],
    }
    for key, title, img in panels:
        path = os.path.join(args.out, key + '.png')
        save_rgb(path, img)
        info['panels'].append({'key': key, 'title': title, 'path': path})
    with open(os.path.join(args.out, 'info.json'), 'w') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    # ---- Contact sheets.
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    def make_sheet(items, cols, name, fig_width):
        rows = int(np.ceil(len(items) / float(cols)))
        fig = Figure(figsize=(fig_width, fig_width * rows / cols),
                     dpi=150)
        FigureCanvasAgg(fig)
        for i, (_, title, img) in enumerate(items):
            ax = fig.add_subplot(rows, cols, i + 1)
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                      interpolation='nearest')
            ax.set_axis_off()
            ax.set_title(title, fontsize=9.5)
        fig.tight_layout(pad=0.6)
        path = os.path.join(args.out, name)
        fig.savefig(path, dpi=150)
        print('saved', path)

    stage_keys = {'00_clean_crop', '01_rc_mix', '02_deepaugment_cae',
                  '03_online_style', '18_d2_local_exposure'}
    stage_items = [p for p in panels if p[0] in stage_keys]
    table_items = [p for p in panels if p[0] not in stage_keys]
    make_sheet(stage_items, 5, 'sheet_stage_aug.png', 15.0)
    make_sheet(table_items, 7, 'sheet_table1_aug.png', 21.0)
    print('saved', len(panels), 'panels to', args.out)


if __name__ == '__main__':
    import torch  # noqa: E402  (imported after argparse for --help speed)
    main()
