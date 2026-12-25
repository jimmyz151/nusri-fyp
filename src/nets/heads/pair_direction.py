'''
Training-only Pair-Direction auxiliary head.

Reads the original Pair-R dynamic identity vectors ``U [B,4,32]`` from the
per-forward research context and predicts one camera-frame pair direction
per body pair with a shared ``Linear(32, 3, bias=False)``.  The four pairs
share weights.  Inference never executes this head.

    d_pred = direction_head(U)          # [B, 4, 3]
    L_dir  = mean_{b,k} sum_c (d_pred - d_gt)^2

The outer ``LOSS_FACTORS`` apply the 0.10 weight once.  Cosine similarity
and prediction norms are detached diagnostics only.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_PAIRS = 4
CONTEXT_DIM = 32
DIRECTION_DIM = 3


class PairDirectionHead(nn.Module):
    training_only = True

    def __init__(self, context_dim=CONTEXT_DIM):
        super(PairDirectionHead, self).__init__()
        if int(context_dim) != CONTEXT_DIM:
            raise ValueError(
                f'Pair-Direction context dim is fixed to {CONTEXT_DIM}')
        self.context_dim = int(context_dim)
        self.direction_head = nn.Linear(
            self.context_dim, DIRECTION_DIM, bias=False)
        nn.init.xavier_uniform_(self.direction_head.weight)
        self.loss_tag = 'pair_direction'
        self.last_components = {}
        self.last_loss_terms = None

    def predict(self, identity_u):
        if identity_u.ndim != 3 or identity_u.shape[1:] != (
                NUM_PAIRS, self.context_dim):
            raise ValueError(
                f'pair identity U must be [B, {NUM_PAIRS}, {self.context_dim}], '
                f'got {tuple(identity_u.shape)}')
        return self.direction_head(identity_u)

    def _direction_loss(self, d_pred, d_gt):
        if d_gt.shape != d_pred.shape:
            raise ValueError(
                f'pair_direction_target shape {tuple(d_gt.shape)} does not '
                f'match prediction {tuple(d_pred.shape)}')
        if d_pred.shape[1:] != (NUM_PAIRS, DIRECTION_DIM):
            raise ValueError(
                f'd_pred must be [B, {NUM_PAIRS}, {DIRECTION_DIM}]')
        # XYZ summed, pairs and batch averaged.  Do not use MSELoss mean,
        # which would also divide by 3.
        per_pair = (d_pred - d_gt).square().sum(dim=-1)  # [B, 4]
        return per_pair.mean()

    def forward(self, features, context=None, **targets):
        del features
        if context is None or 'pair_identity_u' not in context:
            raise KeyError(
                'pair_direction head needs context["pair_identity_u"] from '
                'the original Pair-R heatmap head')
        identity_u = context['pair_identity_u']
        device_type = identity_u.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            d_pred = self.predict(identity_u.float())
            if not targets:
                return d_pred
            if 'pair_direction_target' not in targets:
                raise KeyError(
                    'pair_direction head needs the pair_direction_target '
                    'training label')
            d_gt = targets['pair_direction_target'].float()
            loss = self._direction_loss(d_pred, d_gt)
            with torch.no_grad():
                pred_norm = d_pred.norm(dim=-1).mean()
                cosine = F.cosine_similarity(
                    d_pred, d_gt, dim=-1, eps=1e-8).mean()
            items = {
                'pair_direction_loss': loss.detach(),
                'pair_direction_cosine': cosine.detach(),
                'pair_direction_pred_norm': pred_norm.detach(),
            }
            self.last_components = items
            self.last_loss_terms = None
            return loss, items


__all__ = [
    'PairDirectionHead',
    'NUM_PAIRS',
    'CONTEXT_DIM',
    'DIRECTION_DIM',
]
