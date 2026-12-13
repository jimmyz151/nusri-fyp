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


def _warp_border(border_mode):
    mode = str(border_mode)
    if mode == 'reflect101':
        return cv2.BORDER_REFLECT_101, None
    if mode == 'constant':
        return cv2.BORDER_CONSTANT, 0
    raise ValueError(
        "crop border must be 'reflect101' or 'constant', got %r" % (border_mode,))


def crop_resize(image, box, out_size, interpolation=cv2.INTER_LINEAR,
                border_mode='reflect101'):
    """Crop `box` from `image` and resize to `out_size` with one affine warp.

    `border_mode` is `reflect101` (default) or `constant` (fill 0).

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
    border, border_value = _warp_border(border_mode)
    warp_kwargs = dict(flags=interpolation, borderMode=border)
    if border_value is not None:
        warp_kwargs['borderValue'] = border_value
    out = cv2.warpAffine(image, mat, (out_w, out_h), **warp_kwargs)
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


def krn_clamp_edges(box, width, height):
    """Truncate each edge with int(), then clamp into the image.

    Order matches speedplusbaseline ``RandomCrop``: round toward zero first,
    then clip. Out-of-frame pixels are dropped. Nothing is reflected or filled.
    A window that misses the image entirely becomes a 1px strip on that border
    so the later resize is defined.
    """
    x1, y1, x2, y2 = [float(v) for v in np.asarray(box, dtype=np.float64).reshape(4)]
    width = int(width)
    height = int(height)
    xmin = max(0, int(x1))
    xmax = min(width, int(x2))
    ymin = max(0, int(y1))
    ymax = min(height, int(y2))
    if xmax <= xmin:
        if int(x2) <= 0:
            xmin, xmax = 0, min(1, width)
        else:
            xmax = width
            xmin = max(0, width - 1)
    if ymax <= ymin:
        if int(y2) <= 0:
            ymin, ymax = 0, min(1, height)
        else:
            ymax = height
            ymin = max(0, height - 1)
    return xmin, xmax, ymin, ymax


def krn_resized_crop(image, box, out_size, width, height,
                     interpolation=cv2.INTER_LINEAR):
    """Clamp `box` into the frame and resize that rectangle to `out_size`.

    Returns:
        out, (sx, sy, ox, oy)
        where original = crop_pixel / (sx, sy) + (ox, oy), and (ox, oy) is
        the clamped integer origin. Keypoints divide by the clamped width
        and height, so an axis can stay outside [0, 1].
    """
    out_w, out_h = int(out_size[0]), int(out_size[1])
    xmin, xmax, ymin, ymax = krn_clamp_edges(box, width, height)
    crop = image[ymin:ymax, xmin:xmax]
    out = cv2.resize(crop, (out_w, out_h), interpolation=interpolation)
    side_x = float(xmax - xmin)
    side_y = float(ymax - ymin)
    sx = out_w / side_x
    sy = out_h / side_y
    return out, (sx, sy, float(xmin), float(ymin))
