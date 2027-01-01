'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2

from .randomsunflare import RandomSunFlare
from .coarsedropout  import CoarseDropout
from .randconv      import RandomConv
from .local_exposure import LocalExposure


class BoxSunFlare(A.RandomSunFlare):
    """Albumentations 1.3.1 默认光斑，只替换采样中心的区域。"""
    @property
    def targets_as_params(self):
        return ['image', 'bboxes']

    def get_params_dependent_on_targets(self, params):
        roi = tuple(params['bboxes'][0][:4])
        return A.RandomSunFlare(flare_roi=roi).get_params_dependent_on_targets(params)


def _randaugment_ops(default_flare=False):
    """SPNv3 Table 1: operations sampled by RandAugment-style ``SomeOf``."""
    return [
        A.RandomBrightnessContrast(p=1.0),
        A.OneOf([A.GaussianBlur(p=1.0),
                 A.MedianBlur(p=1.0),
                 A.Defocus(p=1.0)], p=1.0),
        A.OneOf([A.GaussNoise(p=1.0),
                 A.ISONoise(p=1.0),
                 A.MultiplicativeNoise(p=1.0)], p=1.0),
        A.Posterize(p=1.0),
        A.Sharpen(p=1.0),
        A.Solarize(p=1.0),
        A.Spatter(p=1.0),
        A.Equalize(p=1.0),
        A.RandomGamma(p=1.0),
        BoxSunFlare(p=1.0) if default_flare else RandomSunFlare(num_flare_circles_lower=1,
                       num_flare_circles_upper=10, p=1.0),
    ]

def build_transforms(cfg, is_train=True, load_labels=True, defer_online=True):
    defer_pixel = is_train and defer_online and (
        (cfg.AUGMENT.ONLINE_TEXTURE and
         cfg.AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT) or
        cfg.AUGMENT.DEEPAUGMENT.ENABLE
    )
    local_exposure = bool(
        is_train and getattr(cfg, 'LOCAL_EXPOSURE', None) is not None
        and cfg.LOCAL_EXPOSURE.ENABLE)
    if defer_pixel:
        # Workers only load uint8 images; CUDA style/DeepAugment and pixel
        # transforms run in the training process, before the final ImageNet
        # normalization.  D2 is inserted in the worker build
        # (defer_online=False), after the Table 1 pixel ops.
        compose = A.Compose([ToTensorV2()], bbox_params=A.BboxParams(
            format='albumentations', label_fields=['class_labels']
        )) if load_labels else A.Compose([ToTensorV2()])
        compose._local_exposure_transform = None
        return compose

    transforms = []
    d2_transform = None

    # Resize the image
    # transforms = [A.Resize(cfg.DATASET.INPUT_SIZE[1],
    #                        cfg.DATASET.INPUT_SIZE[0])]

    # Add augmentation if training, skip if not
    if is_train:
        # RandConv is applied before the RandAugment-style operations.
        # RANDCONV_FIRST moves that same op ahead of DeepAugment and Style.
        # RANDCONV_MIX replaces it with RC_mix in the style pipeline.
        # getattr keeps a worker that was spawned from an older cfg alive.
        randconv_mix = bool(getattr(cfg.AUGMENT, 'RANDCONV_MIX', False))
        if (cfg.AUGMENT.APPLY_RANDOM_CONV
                and not cfg.AUGMENT.RANDCONV_FIRST
                and not randconv_mix):
            transforms += [RandomConv(p=cfg.AUGMENT.RANDOM_CONV_PROB)]

        if cfg.AUGMENT.RANDAUGMENT:
            ops = _randaugment_ops(cfg.AUGMENT.DEFAULT_FLARE)
            n_ops = min(int(cfg.AUGMENT.RANDAUGMENT_N), len(ops))
            transforms += [A.SomeOf(ops, n=n_ops, replace=False, p=1.0)]
        else:
            if cfg.AUGMENT.ADJUST_BRIGHTNESS_CONTRAST:
                transforms += [A.RandomBrightnessContrast(brightness_limit=0.2,
                                                          contrast_limit=0.2,
                                                          p=cfg.AUGMENT.P)]
            if cfg.AUGMENT.APPLY_RANDOM_ERASE:
                transforms += [CoarseDropout(max_holes=5,
                                             min_holes=1,
                                             max_ratio=0.5,
                                             min_ratio=0.2,
                                             p=cfg.AUGMENT.P)]
            if cfg.AUGMENT.APPLY_SOLAR_FLARE:
                transforms += [RandomSunFlare(num_flare_circles_lower=1,
                                              num_flare_circles_upper=10,
                                              p=cfg.AUGMENT.P)]
            if cfg.AUGMENT.APPLY_BLUR:
                transforms += [A.OneOf(
                    [
                        A.MotionBlur(blur_limit=(3,9)),
                        A.MedianBlur(blur_limit=(3,7)),
                        A.GlassBlur(sigma=0.5,
                                    max_delta=2)
                    ], p=cfg.AUGMENT.P
                )]
            if cfg.AUGMENT.APPLY_NOISE:
                transforms += [A.OneOf(
                    [
                        A.GaussNoise(var_limit=40**2), # variance [pix]
                        A.ISONoise(color_shift=(0.1, 0.5),
                                   intensity=(0.5, 1.0))
                    ], p=cfg.AUGMENT.P
                )]

    # D2 local exposure sits after the existing pixel augmentations and before
    # normalization; it only runs on the synthetic training split.
    if local_exposure:
        d2_transform = LocalExposure(cfg.LOCAL_EXPOSURE)
        transforms += [d2_transform]

    # Convert after pixel augmentations so color noise cannot reach the network.
    if cfg.AUGMENT.FORCE_GRAYSCALE_INPUT:
        transforms += [A.ToGray(p=1.0)]

    # Normalize by ImageNet stats, then turn into tensor
    transforms += [A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                   ToTensorV2()]

    # Compose and return
    if load_labels:
        transforms = A.Compose(
            transforms,
            A.BboxParams(format='albumentations',       # [xmin, ymin, xmax, ymax] (normalized)
                         label_fields=['class_labels']) # Placeholder
        )
    else:
        transforms = A.Compose(
            transforms
        )
    transforms._local_exposure_transform = d2_transform

    return transforms


def build_pixel_augment_transforms(cfg, load_labels=True):
    """RandAugment-only compose used before optional surface-pair D2.

    Matches the historical worker pixel path up to, but not including, D2,
    grayscale conversion and ImageNet normalization.
    """
    transforms = []
    randconv_mix = bool(getattr(cfg.AUGMENT, 'RANDCONV_MIX', False))
    if (cfg.AUGMENT.APPLY_RANDOM_CONV
            and not cfg.AUGMENT.RANDCONV_FIRST
            and not randconv_mix):
        transforms += [RandomConv(p=cfg.AUGMENT.RANDOM_CONV_PROB)]
    if cfg.AUGMENT.RANDAUGMENT:
        ops = _randaugment_ops(cfg.AUGMENT.DEFAULT_FLARE)
        n_ops = min(int(cfg.AUGMENT.RANDAUGMENT_N), len(ops))
        transforms += [A.SomeOf(ops, n=n_ops, replace=False, p=1.0)]
    if load_labels:
        compose = A.Compose(
            transforms,
            A.BboxParams(format='albumentations',
                         label_fields=['class_labels'])
        )
    else:
        compose = A.Compose(transforms)
    compose._local_exposure_transform = None
    return compose


def build_normalize_transform():
    """ImageNet normalize + tensor conversion used after D2 / surface-pair views."""
    return A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
