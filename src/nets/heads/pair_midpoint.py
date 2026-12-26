'''
Training-only Pair-Midpoint auxiliary head.

Reads the original Pair-R decoded feature ``F_map [B, 128, 112, 112]`` from
the per-forward research context and predicts spatially normalized unordered
pair midpoint distributions with the same branch as Pair-Transport:

    q = p_i + p_j                     (continuous UDP heatmap coordinates)
    logits = PairMidpointBranch(F_map)  # 1x1 Conv(128->16)+PixelShuffle(2)
    logC = spatial LogSoftmax(logits)   # per sample, per pair, 223x223
    L_mid = KL(C_gt || exp(logC))

Only the auxiliary loss is computed here; the outer ``LOSS_FACTORS`` apply its
weight once.  The original Pair-R main path is not changed and inference never
executes this head.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pair_transport import (
    MIDPOINT_GRID,
    PairMidpointBranch,
    UDP_HEATMAP_SIZE,
    UDP_INPUT_SIZE,
    build_midpoint_probability_target,
    midpoint_kl_loss,
    pair_midpoint_coordinates,
    pair_valid_mask,
)
from .vitpose_pair_r import PAIR_I, PAIR_J

NUM_PAIRS = 4
NUM_KEYPOINTS = 11
HEATMAP_SIZE = 112
FEATURE_CHANNELS = 128


class PairMidpointHead(nn.Module):
    training_only = True

    def __init__(self, midpoint_weight=0.10, midpoint_sigma=1.0):
        super(PairMidpointHead, self).__init__()
        if isinstance(midpoint_weight, bool) \
                or not isinstance(midpoint_weight, (int, float)) \
                or not math.isfinite(float(midpoint_weight)) \
                or float(midpoint_weight) < 0.0:
            raise ValueError('midpoint_weight must be finite and nonnegative')
        if isinstance(midpoint_sigma, bool) \
                or not isinstance(midpoint_sigma, (int, float)) \
                or not math.isfinite(float(midpoint_sigma)) \
                or float(midpoint_sigma) <= 0.0:
            raise ValueError('midpoint_sigma must be finite and positive')
        self.midpoint_weight = float(midpoint_weight)
        self.midpoint_sigma = float(midpoint_sigma)
        # Same 1x1 Conv(128->16) + PixelShuffle(2) midpoint predictor as
        # Pair-Transport; no extra layers, MLP, attention or positional code.
        self.midpoint_branch = PairMidpointBranch(FEATURE_CHANNELS)
        self.loss_tag = 'pair_midpoint'
        self.last_loss_terms = None
        self.last_components = {}

    @staticmethod
    def _validate_targets(heatmap, keypoints, batch):
        if not torch.is_tensor(heatmap) or not torch.is_tensor(keypoints):
            raise ValueError(
                'Pair-Midpoint needs tensor heatmap and keypoints targets')
        if heatmap.ndim != 4:
            raise ValueError(
                f'heatmap target must be [B,{NUM_KEYPOINTS},{HEATMAP_SIZE},'
                f'{HEATMAP_SIZE}], got {tuple(heatmap.shape)}')
        if keypoints.ndim != 3 or keypoints.shape[1:] != (NUM_KEYPOINTS, 2):
            raise ValueError(
                f'keypoints target must be [B,{NUM_KEYPOINTS},2], got '
                f'{tuple(keypoints.shape)}')
        if heatmap.shape[1] != NUM_KEYPOINTS:
            raise ValueError(
                f'heatmap target has {heatmap.shape[1]} channels, expected '
                f'{NUM_KEYPOINTS}')
        if tuple(heatmap.shape[-2:]) != (HEATMAP_SIZE, HEATMAP_SIZE):
            raise ValueError(
                f'Pair-Midpoint expects {HEATMAP_SIZE}x{HEATMAP_SIZE} heatmap '
                f'targets, got {tuple(heatmap.shape[-2:])}')
        if heatmap.shape[0] != batch or keypoints.shape[0] != batch:
            raise ValueError(
                f'batch sizes differ: features {batch}, heatmap '
                f'{heatmap.shape[0]}, keypoints {keypoints.shape[0]}')
        if not torch.isfinite(heatmap).all():
            raise ValueError('heatmap target contains non-finite values')
        if not torch.isfinite(keypoints).all():
            raise ValueError('keypoints target contains non-finite values')
        return heatmap.float(), keypoints.float()

    def forward(self, features, context=None, **targets):
        del features
        if context is None or 'pair_midpoint_features' not in context:
            raise KeyError(
                'pair_midpoint head needs context["pair_midpoint_features"] '
                'from the original Pair-R heatmap head')
        f_map = context['pair_midpoint_features']
        if not torch.is_tensor(f_map) or f_map.ndim != 4 \
                or f_map.shape[1] != FEATURE_CHANNELS:
            raise ValueError(
                f'pair_midpoint features must be [B,{FEATURE_CHANNELS},H,W], '
                f'got {f_map.shape if torch.is_tensor(f_map) else type(f_map)}')

        if targets:
            if 'heatmap' not in targets:
                raise KeyError(
                    "'heatmap' target is missing for the pair_midpoint head")
            if 'keypoints' not in targets:
                raise KeyError(
                    "'keypoints' target is missing for the pair_midpoint head")
            heatmap, keypoints = self._validate_targets(
                targets['heatmap'], targets['keypoints'], f_map.shape[0])

        device_type = f_map.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            logits = self.midpoint_branch(f_map.float()).float()
            if tuple(logits.shape[1:]) != (
                    NUM_PAIRS, MIDPOINT_GRID, MIDPOINT_GRID):
                raise ValueError(
                    f'pair_midpoint logits must be [B,{NUM_PAIRS},'
                    f'{MIDPOINT_GRID},{MIDPOINT_GRID}], got '
                    f'{tuple(logits.shape)}')
            logC = F.log_softmax(
                logits.flatten(2), dim=-1).reshape_as(logits)
            if not targets:
                return logits

            valid = pair_valid_mask(keypoints, heatmap, PAIR_I, PAIR_J)
            q_gt, _ = pair_midpoint_coordinates(
                keypoints, PAIR_I, PAIR_J,
                input_size=UDP_INPUT_SIZE, heatmap_size=UDP_HEATMAP_SIZE,
                udp=True, reflect=False)
            c_gt = build_midpoint_probability_target(
                q_gt, valid, sigma=self.midpoint_sigma)
            loss, valid_count = midpoint_kl_loss(logC, c_gt, valid)

            with torch.no_grad():
                weighted = self.midpoint_weight * loss.detach()
                valid_pairs_mean = valid_count.float().mean().detach()
            items = {
                'r_midpoint': loss.detach(),
                'r_midpoint_weighted': weighted,
                'r_midpoint_valid_pairs': valid_pairs_mean,
            }
            self.last_components = items
            self.last_loss_terms = None
            return loss, items


__all__ = [
    'PairMidpointHead',
    'NUM_PAIRS',
    'NUM_KEYPOINTS',
]
