'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch.nn as nn


class LayerNorm2d(nn.Module):
    """ 对 [B, C, H, W] 特征图做逐位置 LayerNorm。 """
    def __init__(self, num_channels, eps=1e-6, affine=True):
        super(LayerNorm2d, self).__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps,
                                 elementwise_affine=affine)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2).contiguous()
