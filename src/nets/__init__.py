'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from .build import build_spnv2
from .ensemble import HeadEnsemble
from .backbones import BACKBONES, BASELINE_BACKBONES, register_backbone
from .heads import HEADS, LOSS_TAGS, head_loss_tag, register_head
from .necks import NECKS, register_neck
from .loss import LOSSES, register_loss

__all__ = [
    'build_spnv2',
    'HeadEnsemble',
    'BACKBONES',
    'BASELINE_BACKBONES',
    'HEADS',
    'NECKS',
    'LOSSES',
    'LOSS_TAGS',
    'head_loss_tag',
    'register_backbone',
    'register_head',
    'register_neck',
    'register_loss',
]
