'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)

Neck registry.  `MODE=baseline` only allows `none`; research runs may pick any
registered neck.  A neck maps the backbone's feature list to a new list and
exposes `out_channels` for the head factory.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from .simple import IdentityNeck, ConvNeck

NECKS = {
    'none': IdentityNeck,
    'identity': IdentityNeck,
    'conv': ConvNeck,
}


def register_neck(name, factory):
    if name in NECKS:
        raise ValueError(f'duplicate neck name: {name}')
    NECKS[name] = factory


def build_neck(name, in_channels, cfg):
    if name not in NECKS:
        raise ValueError(
            f'unknown neck {name!r}; available: {sorted(NECKS)}. '
            'Register a new neck with nets.necks.register_neck.')
    if name in ('none', 'identity'):
        return NECKS[name](in_channels)
    return NECKS[name](in_channels, cfg.MODEL.NECK.CHANNELS,
                       act=cfg.MODEL.HEAD.VITPOSE_ACT)


__all__ = [
    'IdentityNeck',
    'ConvNeck',
    'NECKS',
    'register_neck',
    'build_neck',
]
