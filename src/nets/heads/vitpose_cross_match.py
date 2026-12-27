'''
MiDGeom-CrossMatch heatmap head.

Same ViTPose decoder and original heatmap MSE as MiDGeom-H.  Training adds a
single cross-view keypoint retrieval KL term on the second-GELU decoder feature
``z`` (no learnable parameters); inference calls the original decoder path and
returns only the 11 heatmaps without computing matching or reading pose labels.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import torch

from .vitpose import ViTPoseHead
from ..loss.cross_match_loss import LossCrossMatch


class ViTPoseCrossMatchHead(ViTPoseHead):
    """ViTPose head + training-only cross-view retrieval loss."""

    def __init__(self, in_channels, num_keypoints, mid_channels=128, act='relu',
                 deconv_kernel=2, deconv_bias=True, init='torch',
                 target_key='heatmap', loss_name='mse', loss_tag='hmap',
                 loss_kwargs=None, match_temperature=0.07, match_weight=0.03,
                 match_input_size=(448, 448)):
        weight = float(match_weight)
        if isinstance(match_weight, bool) or not math.isfinite(weight) \
                or weight <= 0.0:
            raise ValueError('cross match weight must be finite and positive')
        if loss_name != 'mse':
            raise ValueError("ViTPoseCrossMatchHead keeps loss_name 'mse'")
        super(ViTPoseCrossMatchHead, self).__init__(
            in_channels, num_keypoints, mid_channels=mid_channels, act=act,
            deconv_kernel=deconv_kernel, deconv_bias=deconv_bias, init=init,
            target_key=target_key, loss_name=loss_name, loss_tag=loss_tag,
            loss_kwargs=loss_kwargs)
        self.match_weight = weight
        self.match_loss = LossCrossMatch(
            temperature=match_temperature, input_size=match_input_size)
        self.last_loss_terms = None

    def forward(self, features, context=None, **targets):
        # Decode exactly once; keep the feature map local (never cached on self).
        z = self.decode_features(features)
        heatmap = self.head(z)
        if not targets:
            return heatmap

        required = (self.target_key, 'keypoints', 'rotationmatrix',
                    'translation')
        missing = [key for key in required if key not in targets]
        if missing:
            raise KeyError(
                'cross match heatmap head is missing training targets '
                f'{missing}')
        if getattr(self.loss, 'uses_teacher', False) \
                or getattr(self.loss, 'uses_keypoints', False) \
                or getattr(self.loss, 'uses_rotation_projection', False):
            raise ValueError(
                'ViTPoseCrossMatchHead supports the original MSE heatmap loss')

        gt = targets[self.target_key]
        loss_main = self.loss(heatmap, gt)
        loss_match, valid_fraction, pair_deg = self.match_loss(
            z, targets['keypoints'], targets['rotationmatrix'],
            targets['translation'], gt)
        loss = loss_main + self.match_weight * loss_match

        loss_item = {
            self.loss_tag: loss_main.detach(),
            'match_kl': loss_match.detach(),
            'match_weighted': (self.match_weight * loss_match).detach(),
            'match_valid_fraction': (
                valid_fraction.detach() if torch.is_tensor(valid_fraction)
                else valid_fraction),
            'match_pair_deg': (
                pair_deg.detach() if torch.is_tensor(pair_deg) else pair_deg),
        }
        for key, value in getattr(self.loss, 'last_components', {}).items():
            loss_item[key] = (
                value.detach() if torch.is_tensor(value) else value)
        self.last_loss_terms = getattr(self.loss, 'last_terms', None)
        return loss, loss_item
