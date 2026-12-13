'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import logging
import numpy as np

from utils.postprocess import normalized_to_heatmap

logger = logging.getLogger(__name__)

class HeatmapGenerator():
    """ Adopted from the repository below:
    https://github.com/HRNet/HigherHRNet-Human-Pose-Estimation/blob/master/lib/dataset/target_generators/target_generators.py
    """
    def __init__(self, output_res, num_keypts, sigma=-1, udp=False,
                 input_size=None, reflect_roi=True):
        self.output_res = output_res # (W, H)
        self.num_keypts = num_keypts
        self.udp = udp
        self.reflect_roi = reflect_roi
        # UDP measures size in pixel intervals (resolution - 1), not pixels.
        self.input_size = input_size
        if self.udp and (input_size is None or len(input_size) != 2):
            raise ValueError('UDP heatmap targets require input_size [W, H]')

        if sigma < 0:
            # sigma = self.output_res/64
            logger.warning('Warning! Set sigma > 0 for heatmaps')

        self.sigma = sigma
        size = 6*sigma + 3
        x = np.arange(0, size, 1, float)
        y = x[:, np.newaxis]
        x0, y0 = 3*sigma + 1, 3*sigma + 1

        # Gaussian kernel
        self.g = np.exp(- ((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma ** 2))

    def _subpixel_window(self, cx, cy):
        """Gaussian evaluated on the integer grid around a continuous center.
        Returns (patch, y0, y1, x0, x1) clipped to the heatmap, or None."""
        sigma = self.sigma
        xl = max(0, int(np.floor(cx - 3 * sigma - 1)))
        xr = min(self.output_res[0], int(np.ceil(cx + 3 * sigma + 2)))
        yt = max(0, int(np.floor(cy - 3 * sigma - 1)))
        yb = min(self.output_res[1], int(np.ceil(cy + 3 * sigma + 2)))
        if xl >= xr or yt >= yb:
            return None

        xs = np.arange(xl, xr, dtype=np.float32)
        ys = np.arange(yt, yb, dtype=np.float32)
        patch = np.exp(- ((xs[np.newaxis, :] - cx) ** 2 + (ys[:, np.newaxis] - cy) ** 2)
                       / (2 * sigma ** 2))
        return patch, yt, yb, xl, xr

    def __call__(self, keypts):
        # keypts: [num_keypts, 2]
        assert keypts.ndim == 2 and keypts.shape[0] == self.num_keypts, \
                     'Keypoints must be [N x 2]'

        hms = np.zeros((self.num_keypts, self.output_res[1], self.output_res[0]),
                       dtype=np.float32)
        sigma = self.sigma

        for idx, pt in enumerate(keypts):
            # Shared with solve_pose_from_heatmaps. Reflects outside the RoI
            # (normalized [0, 1]); crop_resize reflects at the original image.
            # pt == 1 saturates onto the last heatmap bin.
            xy = normalized_to_heatmap(
                pt, self.input_size, self.output_res, self.udp,
                reflect=self.reflect_roi)
            cx, cy = float(xy[0]), float(xy[1])

            if self.udp:
                window = self._subpixel_window(cx, cy)
                if window is None:
                    continue
                patch, yt, yb, xl, xr = window
                np.maximum(hms[idx, yt:yb, xl:xr], patch,
                           out=hms[idx, yt:yb, xl:xr])
                continue

            x, y = int(cx), int(cy)
            if (x < -3*sigma-1 or x >= self.output_res[0] + 3*sigma+1 or
                    y < -3*sigma-1 or y >= self.output_res[1] + 3*sigma+1):
                continue

            ul = int(np.round(x - 3 * sigma - 1)), int(np.round(y - 3 * sigma - 1))
            br = int(np.round(x + 3 * sigma + 2)), int(np.round(y + 3 * sigma + 2))

            c, d = max(0, -ul[0]), min(br[0], self.output_res[0]) - ul[0]
            a, b = max(0, -ul[1]), min(br[1], self.output_res[1]) - ul[1]

            cc, dd = max(0, ul[0]), min(br[0], self.output_res[0])
            aa, bb = max(0, ul[1]), min(br[1], self.output_res[1])

            hms[idx, aa:bb, cc:dd] = np.maximum(
                hms[idx, aa:bb, cc:dd], self.g[a:b, c:d])

        return hms

if __name__=='__main__':
    import sys
    np.set_printoptions(threshold=sys.maxsize)
    np.set_printoptions(precision=3, suppress=True, linewidth=200)

    h = HeatmapGenerator((25, 25), 1, sigma=2)
    keypts = np.array([[0.5, 0.5]], dtype=np.float32)
    heatmap = np.squeeze(h(keypts))

    print(heatmap)
