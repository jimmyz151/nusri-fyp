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

import random

import cv2
import numpy as np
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
