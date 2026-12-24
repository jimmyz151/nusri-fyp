'''
Context-conditioned pairwise residual correction on the original ViTPose head.

Keeps the MiDGeom-H heatmap decoder and the independent 11-channel linear
output H0.  A Pair-R-style context branch reads the global mean of V and
predicted attachment maps (pooling weights detached) and produces a signed
per-pair residual Delta[B,4,112,112].  The four approximate-symmetric pairs
are corrected in opposite directions:

    H_i = H0_i + Delta_k
    H_j = H0_j - Delta_k
    H_8:11 = H0_8:11

so H_i + H_j = H0_i + H0_j at every pixel.  This sum constraint does not
imply that decoded coordinates, peaks or the final PnP pose stay unchanged.

The original 11-channel head is never reinterpreted as S / D0 / A.  Training
uses only the original LossHeatmapMSE on the corrected H; there is no L_pair,
L_assign or residual penalty.  context_fc2 is zero-initialized so the first
forward equals H0.  local_proj keeps Xavier init so the product branch can
start after the first optimizer step.

New parameter count: LayerNorm(768) 1,536 + Linear(768->128) 98,432 +
Linear(128->128) 16,512 + Conv1x1(128->32, bias=False) 4,096 = 120,576.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import torch
import torch.nn as nn

from .vitpose import ViTPoseHead
from .vitpose_pair_r import (
    ATTACHMENT_INDICES,
    PAIR_I,
    PAIR_J,
    R_CONTEXT_DIM,
    pool_attachment_features,
)

NUM_PAIRS = len(PAIR_I)
CONTEXT_IN = 768
HIDDEN_DIM = 128


def apply_pair_residual(H0, Delta):
    """Apply opposite pairwise corrections without writing into H0.

    H0: [B,11,H,W], Delta: [B,4,H,W].  Attachments 8-10 stay identical to H0.
    """
    if H0.ndim != 4 or Delta.ndim != 4:
        raise ValueError('pair residual expects H0 [B,11,H,W] and Delta [B,4,H,W]')
    if H0.shape[1] != 11 or Delta.shape[1] != NUM_PAIRS:
        raise ValueError(
            f'pair residual expects 11 heatmaps and {NUM_PAIRS} deltas, '
            f'got {H0.shape[1]} and {Delta.shape[1]}')
    if H0.shape[0] != Delta.shape[0] or H0.shape[2:] != Delta.shape[2:]:
        raise ValueError('H0 and Delta batch/spatial shapes must match')
    corr = torch.zeros_like(H0)
    corr[:, list(PAIR_I)] = Delta
    corr[:, list(PAIR_J)] = -Delta
    return H0 + corr


class ViTPosePairResidualHead(ViTPoseHead):
    """Original ViTPose heatmap head plus context-conditioned pair residual."""

    def __init__(self, in_channels, num_keypoints, mid_channels=128, act='relu',
                 deconv_kernel=2, deconv_bias=True, init='torch',
                 target_key='heatmap', loss_name='mse', loss_tag='hmap',
                 loss_kwargs=None, context_dim=R_CONTEXT_DIM):
        if loss_name != 'mse':
            raise ValueError("PairResidual head keeps the original 'mse' main loss")
        if int(num_keypoints) != 11 or int(in_channels) != 384 \
                or int(mid_channels) != 128:
            raise ValueError(
                'PairResidual head expects 11 keypoints, in_channels=384 '
                'and mid_channels=128')
        if int(context_dim) != R_CONTEXT_DIM:
            raise ValueError(
                f'PairResidual context dimension is fixed to {R_CONTEXT_DIM}')
        if loss_kwargs:
            raise ValueError(
                'PairResidual head keeps unweighted LossHeatmapMSE '
                '(no point_weights)')

        super(ViTPosePairResidualHead, self).__init__(
            in_channels, num_keypoints, mid_channels=mid_channels, act=act,
            deconv_kernel=deconv_kernel, deconv_bias=deconv_bias, init=init,
            target_key=target_key, loss_name=loss_name, loss_tag=loss_tag,
            loss_kwargs=None)

        self.context_dim = int(context_dim)
        self.num_pairs = NUM_PAIRS
        self.num_keypoints_r = int(num_keypoints)

        # Isolate the extra-module RNG so later GeomDirectionHead init matches
        # MiDGeom-H.  Restore CUDA RNG too when construction touches it.
        rng_state = torch.random.get_rng_state()
        cuda_states = None
        if torch.cuda.is_available():
            cuda_states = [state.clone() for state in torch.cuda.get_rng_state_all()]
        try:
            context_in = int(in_channels) + 3 * int(mid_channels)
            if context_in != CONTEXT_IN:
                raise ValueError(
                    f'PairResidual context input is fixed to {CONTEXT_IN}')
            self.context_norm = nn.LayerNorm(context_in, elementwise_affine=True)
            self.context_fc1 = nn.Linear(context_in, HIDDEN_DIM)
            self.context_fc2 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
            self.context_act = nn.GELU()
            self.local_proj = nn.Conv2d(
                int(mid_channels), self.context_dim, kernel_size=1, bias=False)

            nn.init.ones_(self.context_norm.weight)
            nn.init.zeros_(self.context_norm.bias)
            nn.init.xavier_uniform_(self.context_fc1.weight)
            nn.init.zeros_(self.context_fc1.bias)
            # Last linear starts at 0 so U = 0, Delta = 0 and H = H0.
            # local_proj stays Xavier; zeroing both would stall the product.
            nn.init.zeros_(self.context_fc2.weight)
            nn.init.zeros_(self.context_fc2.bias)
            nn.init.xavier_uniform_(self.local_proj.weight)
        finally:
            torch.random.set_rng_state(rng_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)

        self.i_idx = list(PAIR_I)
        self.j_idx = list(PAIR_J)
        self.attachment_idx = list(ATTACHMENT_INDICES)

    def _decode_base(self, features):
        """Original two-stage decoder and independent 11-channel output."""
        if not isinstance(features, (list, tuple)) or len(features) == 0:
            raise ValueError('PairResidual head expects features[0] from the backbone')
        V = features[0]
        x = self.act1(self.norm1(self.deconv1(V)))
        F_map = self.act2(self.norm2(self.deconv2(x)))
        H0 = self.head(F_map)
        return V, F_map, H0

    def _forward_parts(self, features):
        """Shared train/inference path: H0 plus FP32 pairwise residual."""
        V, F_map, H0 = self._decode_base(features)
        A = H0[:, 8:11]
        Z = self.local_proj(F_map)

        device_type = V.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            V32 = V.float()
            F32 = F_map.float()
            H0_32 = H0.float()
            A32 = A.float()
            Z32 = Z.float()

            pooled, nonempty = pool_attachment_features(F32, A32)
            batch = V32.shape[0]
            global_feat = V32.mean(dim=(2, 3))
            pooled_flat = pooled.reshape(batch, -1)
            context = torch.cat((global_feat, pooled_flat), dim=1)
            hidden = self.context_act(
                self.context_fc1(self.context_norm(context)))
            U = self.context_fc2(hidden).reshape(
                batch, self.num_pairs, self.context_dim)
            Delta = (torch.einsum('bkc,bchw->bkhw', U, Z32)
                     / math.sqrt(self.context_dim))
            H = apply_pair_residual(H0_32, Delta)

        return {
            'V': V32,
            'F': F32,
            'H0': H0_32,
            'A': A32,
            'Z': Z32,
            'pooled': pooled,
            'nonempty': nonempty,
            'U': U,
            'Delta': Delta,
            'H': H,
            'c': hidden,
        }

    def decode(self, features):
        return self._forward_parts(features)['H']


__all__ = [
    'ViTPosePairResidualHead',
    'apply_pair_residual',
    'NUM_PAIRS',
    'CONTEXT_IN',
]
