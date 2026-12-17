'''
RandConv augmentation (SPNv3).

A random k x k convolution kernel is convolved with the image and blended with
the original image using a random weight.  The operation is applied before the
RandAugment-style pixel operations, following the description in the SPNv3
paper (kernel size sampled from {1, 3, 5, 7}).
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.core.transforms_interface import ImageOnlyTransform


class RandomConv(ImageOnlyTransform):
    def __init__(self, k_choices=(1, 3, 5, 7), alpha_range=(0.1, 1.0), p=0.5):
        super(RandomConv, self).__init__(always_apply=False, p=p)
        self.k_choices = tuple(k_choices)
        self.alpha_range = tuple(alpha_range)

    def get_params(self):
        k = int(random.choice(self.k_choices))
        kernel = np.random.randn(k, k).astype(np.float32)
        # Keep the filtered image in a similar dynamic range as the input.
        kernel /= max(float(np.abs(kernel).sum()), 1e-6)
        alpha = float(random.uniform(*self.alpha_range))
        return {'kernel': kernel, 'alpha': alpha}

    def apply(self, img, kernel=None, alpha=0.5, **params):
        filtered = cv2.filter2D(img, -1, kernel)
        return cv2.addWeighted(img, 1.0 - alpha, filtered, alpha, 0.0)

    def get_transform_init_args_names(self):
        return ('k_choices', 'alpha_range')


def rc_mix_active(seeds, prob=0.5):
    """Per-image RC_mix activation flags, matching ``apply_rc_mix_batch``."""
    flags = []
    for seed in seeds:
        rng = np.random.RandomState(int(seed) % (2 ** 31))
        flags.append(bool(float(rng.rand()) < float(prob)))
    return flags


def apply_rc_mix_batch(images, seeds, prob=0.5, k_choices=(1, 3, 5, 7)):
    """Xu RC_mix on an NCHW float tensor. No whitening and no bias.

    Each kept image uses a fresh k x k x 3 x 3 kernel,
    weight ~ N(0, 1/(3k^2)) with that variance, k in ``k_choices``.
    The blend is alpha * conv(x) + (1 - alpha) * x, alpha ~ U(0, 1).
    Zero padding keeps the spatial size. A draw >= prob leaves the image.
    """
    if images.ndim != 4 or int(images.shape[1]) != 3:
        raise ValueError('RC_mix expects NCHW images with 3 channels')
    out = images.clone()
    choices = tuple(int(k) for k in k_choices)
    with torch.no_grad():
        for index, seed in enumerate(seeds):
            rng = np.random.RandomState(int(seed) % (2 ** 31))
            if float(rng.rand()) >= float(prob):
                continue
            k = int(rng.choice(choices))
            std = 1.0 / math.sqrt(3.0 * k * k)
            weight_np = rng.normal(0.0, std, size=(3, 3, k, k)).astype(np.float32)
            weight = torch.from_numpy(weight_np).to(
                device=images.device, dtype=images.dtype)
            alpha = float(rng.uniform(0.0, 1.0))
            filtered = F.conv2d(out[index:index + 1], weight, padding=k // 2)
            out[index:index + 1] = (
                alpha * filtered + (1.0 - alpha) * out[index:index + 1])
    return out
