"""Legrand surface mask helpers for training-time consistency sampling.

The masks live under DATASET.ROOT/DATASET.SURFACE_MASK_DIR as one uint8 PNG
per frame: 0 = no visible body face (background / padding), 1..6 = face id.
Only the synthetic training split may read them; validation and inference
never load the mask files.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import os.path as osp

import cv2
import numpy as np


def surface_mask_path(mask_dir, filename):
    """Resolve one frame's mask PNG (same stem as the RGB image)."""
    stem = osp.splitext(osp.basename(str(filename)))[0]
    return osp.join(str(mask_dir), stem + '.png')


def load_surface_mask(mask_dir, filename):
    path = surface_mask_path(mask_dir, filename)
    if not osp.isfile(path):
        raise FileNotFoundError(f'Legrand surface mask not found: {path}')
    mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f'Could not read Legrand surface mask: {path}')
    if mask.ndim == 3:
        mask = mask[..., 0]
    # The generator writes 0..6; reject unexpected files loudly.
    if mask.size and int(mask.max()) > 6:
        raise ValueError(f'Unexpected Legrand surface mask values in {path}: '
                         f'max={int(mask.max())}')
    return mask


def warp_surface_mask(mask, affine, out_size, image_size=(1920, 1200)):
    """Nearest-neighbour mask in the same crop as the RGB image."""
    height, width = mask.shape[:2]
    sx, sy, ox, oy = affine
    scale_x = float(image_size[0]) / float(width)
    scale_y = float(image_size[1]) / float(height)
    mat = np.array([[sx * scale_x, 0.0, -ox * sx],
                    [0.0, sy * scale_y, -oy * sy]], dtype=np.float64)
    return cv2.warpAffine(mask, mat, (int(out_size[0]), int(out_size[1])),
                          flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def surface_tokens_from_warped(warped, purity, patch_size=16):
    """Collapse a 448x448 surface map to 28x28 tokens.

    A token is valid only when one single surface (class 1..6) covers at
    least ``purity`` of its 16x16 patch.  Background, padding and mixed
    boundary patches become 0, so both consistency arms see the same valid
    token set.  Returns int64 [H/patch, W/patch] with 0 = invalid, 1..6 = face.
    """
    h, w = warped.shape[:2]
    ps = int(patch_size)
    if h % ps or w % ps:
        raise ValueError(f'surface map {h}x{w} is not divisible by patch {ps}')
    gh, gw = h // ps, w // ps
    patches = warped.reshape(gh, ps, gw, ps)
    # Count each surface separately; the patch is single-surface only when
    # the winning surface itself reaches the purity threshold.
    counts = np.stack([(patches == c).sum(axis=(1, 3)) for c in range(1, 7)],
                      axis=0)
    best = counts.argmax(axis=0) + 1
    best_count = counts.max(axis=0)
    valid = best_count >= float(purity) * float(ps * ps)
    return np.where(valid, best, 0).astype(np.int64)


def split_tokens(tokens):
    """Return a dict listing the patch grid positions of each surface class."""
    out = {}
    for c in range(1, 7):
        ys, xs = np.nonzero(tokens == c)
        if ys.size:
            out[c] = list(zip(ys.tolist(), xs.tolist()))
    return out
