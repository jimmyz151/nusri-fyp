'''
Research-only auxiliary losses.

These are only reachable from `MODE=research`; the frozen zznet-S path keeps
`LossHeatmapMSE`.  A research head may consume a target produced by a
research data adapter; nothing here reads the target domain.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F


class LossSegmentationCE(nn.Module):
    """Cross-entropy for an auxiliary segmentation head.

    `logits` is [B, C, h, w]; `target` is [B, h, w] or [B, 1, h, w] with class
    indices (255 = ignore).  The label is resized to the logit grid with
    nearest-neighbour sampling, so the head may stay at stride 4 or 16.
    """

    def __init__(self, ignore_index=255):
        super(LossSegmentationCE, self).__init__()
        self.ignore_index = int(ignore_index)

    def forward(self, logits, target):
        if target.ndim == 4:
            if target.shape[1] != 1:
                raise ValueError('segmentation target must be [B,H,W] or [B,1,H,W]')
            target = target[:, 0]
        if target.ndim != 3:
            raise ValueError('segmentation target must be [B,H,W] or [B,1,H,W]')
        label = target.unsqueeze(1).float()
        label = F.interpolate(label, size=logits.shape[-2:], mode='nearest')
        return F.cross_entropy(logits, label[:, 0].long(),
                               ignore_index=self.ignore_index)
