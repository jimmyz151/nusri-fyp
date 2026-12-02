'''
RoI utilities.

All boxes are [x1, y1, x2, y2] in pixels unless stated otherwise.  Cropping is
done with a single affine warp so that sub-pixel boxes and reflected borders are
handled consistently at train and test time.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import cv2
import numpy as np


def square_expand_box(box, expand=1.0, min_side=1.0):
    """Make a box square around its center and scale the side length.

    `expand` is applied to the longer side before squaring.  Out-of-image parts
    are intentionally kept: `crop_resize` pads with reflection.
    """
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float64)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(x2 - x1, y2 - y1) * float(expand)
    side = max(side, float(min_side))
    half = 0.5 * side
    return np.array([cx - half, cy - half, cx + half, cy + half], dtype=np.float64)


def shift_box(box, dx, dy):
    box = np.asarray(box, dtype=np.float64).copy()
    box[[0, 2]] += dx
    box[[1, 3]] += dy
    return box


def crop_resize(image, box, out_size, interpolation=cv2.INTER_LINEAR):
    """Crop `box` from `image` and resize to `out_size` with one affine warp.

    Returns:
        out, (sx, sy, ox, oy)
        where original = crop_pixel / (sx, sy) + (ox, oy).
    """
    out_w, out_h = int(out_size[0]), int(out_size[1])
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float64)
    side_x = max(x2 - x1, 1e-6)
    side_y = max(y2 - y1, 1e-6)
    sx = out_w / side_x
    sy = out_h / side_y

    mat = np.array([[sx, 0.0, -x1 * sx],
                    [0.0, sy, -y1 * sy]], dtype=np.float64)
    out = cv2.warpAffine(
        image, mat, (out_w, out_h),
        flags=interpolation,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return out, (sx, sy, x1, y1)


def points_to_crop(points, affine, out_size):
    """Map [N, 2] pixel points (original frame) to normalized crop coordinates."""
    sx, sy, ox, oy = affine
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    px = (points[:, 0] - ox) * sx / float(out_size[0])
    py = (points[:, 1] - oy) * sy / float(out_size[1])
    return np.stack((px, py), axis=-1)


def bbox_to_crop(box_px, affine, out_size):
    """Map a pixel bbox in the original frame to normalized crop coordinates."""
    box = np.asarray(box_px, dtype=np.float64)
    if box.ndim == 1:
        box = box[None, :]
    out = np.empty_like(box)
    sx, sy, ox, oy = affine
    out[:, [0, 2]] = (box[:, [0, 2]] - ox) * sx / float(out_size[0])
    out[:, [1, 3]] = (box[:, [1, 3]] - oy) * sy / float(out_size[1])
    return out[0]


def mask_crop_resize(mask, box, out_size):
    """Nearest-neighbour crop + resize for a binary mask."""
    out, _ = crop_resize(
        mask, box, out_size,
        interpolation=cv2.INTER_NEAREST,
    )
    return out
