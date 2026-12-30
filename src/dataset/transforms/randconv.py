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


def _remove_first_moments(weight_np, k):
    """Remove x/y first spatial moments per [out, in] RC_mix kernel.

    Kernel sum and sum of squares are preserved (zero mean shift, DC kept).
    Degenerate inputs whose projection residual vanishes numerically use the
    de-meaned centered impulse direction with the original energy.
    """
    if k <= 1:
        return weight_np
    a = weight_np.astype(np.float64)
    y, x = np.mgrid[:k, :k] - k // 2

    def S(t):
        return t.sum(axis=(-2, -1), keepdims=True)

    def norm(t):
        return np.sqrt(S(t * t))

    mu = S(a) / (k * k)
    z = a - mu
    v = z - x * S(z * x) / S(x * x) - y * S(z * y) / S(y * y)
    # k > 1, so S(x*x) and S(y*y) are nonzero. Only protect degenerate
    # residuals (constant / pure linear kernels); k=1 already returned.
    b = ((x == 0) & (y == 0)).astype(np.float64) - 1.0 / (k * k)
    v = np.where(norm(v) <= 1e-12 * norm(z), b, v)
    return np.ascontiguousarray(
        mu + v * (norm(z) / norm(v)), dtype=np.float32)


def apply_rc_mix_batch(images, seeds, prob=0.5, k_choices=(1, 3, 5, 7),
                       zero_moment=False):
    """Xu RC_mix on an NCHW float tensor. No whitening and no bias.

    Each kept image uses a fresh k x k x 3 x 3 kernel,
    weight ~ N(0, 1/(3k^2)) with that variance, k in ``k_choices``.
    The blend is alpha * conv(x) + (1 - alpha) * x, alpha ~ U(0, 1).
    Zero padding keeps the spatial size. A draw >= prob leaves the image.
    With ``zero_moment=True``, triggered k>1 kernels remove x/y first spatial
    moments per [out,in] pair after sampling (no extra RNG draws).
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
            if zero_moment and k > 1:
                weight_np = _remove_first_moments(weight_np, k)
            weight = torch.from_numpy(weight_np).to(
                device=images.device, dtype=images.dtype)
            alpha = float(rng.uniform(0.0, 1.0))
            filtered = F.conv2d(out[index:index + 1], weight, padding=k // 2)
            out[index:index + 1] = (
                alpha * filtered + (1.0 - alpha) * out[index:index + 1])
    return out
