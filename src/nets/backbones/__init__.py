'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)

Backbone registry.

`MODE=baseline` accepts `vitpose_vits16` (main) and `vitpose_vitb16` (history).
`MODE=research` may also select `vitpose_vit`, whose timm/torchvision
architecture is set by `MODEL.BACKBONE.VIT_MODEL_NAME`.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from .vitpose import ViTPoseBackbone

BACKBONES = {
    'vitpose_vits16': ViTPoseBackbone,
    'vitpose_vitb16': ViTPoseBackbone,
    'vitpose_vit': ViTPoseBackbone,
}

BASELINE_BACKBONES = ('vitpose_vits16', 'vitpose_vitb16')


def register_backbone(name, factory):
    if name in BACKBONES:
        raise ValueError(f'duplicate backbone name: {name}')
    BACKBONES[name] = factory


def build_backbone(cfg):
    name = cfg.MODEL.BACKBONE.NAME
    if name not in BACKBONES:
        raise ValueError(
            f'unknown backbone {name!r}; available: {sorted(BACKBONES)}. '
            'Register a new backbone with nets.backbones.register_backbone.')
    return BACKBONES[name](cfg, None)


__all__ = [
    'ViTPoseBackbone',
    'BACKBONES',
    'BASELINE_BACKBONES',
    'register_backbone',
    'build_backbone',
]
