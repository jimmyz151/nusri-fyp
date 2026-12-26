'''
Approximate-symmetric pair R heatmap head (research only).

Replaces only the D2-B heatmap-head output representation.  The two-stage
ViTPose decoder and its original 1x1 Conv(128 -> 11) are kept; the 11 channels
are split into S[4] (shared pair-position regression), D0[4] (local identity
assignment logits) and A[3] (the three attachment heatmaps, indices 8-10).
A context branch pools *predicted* attachment maps (weights detached) together
with the global mean of V, projects to U[4, 32], and produces the dynamic
assignment term D = D0 + einsum('bkc,bchw->bkhw', U, Z) / sqrt(32) with
Z = Conv1x1(128 -> 32, bias=False)(F).  The reconstruction is

    P = sigmoid(D)
    H_I = S * P,  H_J = S * (1 - P),  H_8:11 = A

for fixed body pairs I=[0,1,4,5], J=[2,3,6,7], reordered back to the original
11-channel index order before leaving the head.  S and A stay linear real
outputs (no spatial softmax / clipping / saturating activation).

Pair-S (`R_DYNAMIC_POSITION`) reuses the same hidden context
c = GELU(context_fc1(context_norm(context_input))) and adds an independent
position branch: U_S = position_fc(c), Z_S = position_proj(F),
delta_S = einsum('bkc,bchw->bkhw', U_S, Z_S) / sqrt(32), S = S0 + delta_S.
The identity branch is unchanged.  Switch off creates no extra parameters.

All new parameter counts (first version): LayerNorm(768, affine) 1,536 +
Linear(768 -> 128) 98,432 + Linear(128 -> 128) 16,512 + Conv1x1(128 -> 32,
bias=False) 4,096 = 120,576.  Pair-S adds Linear(128 -> 128) 16,512 +
Conv1x1(128 -> 32, bias=False) 4,096 = 20,608.

Pair-Transport (`R_TRANSPORT_ENABLE`) keeps every original Pair-R module and
only adds an unordered-pair midpoint branch and spatial evidence transport on
the shared position map:

    q = p_i + p_j                       (continuous heatmap coords, 223x223)
    C = spatial softmax of logits      (1x1 Conv 128->16 + PixelShuffle(2))
    M(x) = sum_y C(x + y) * relu(S0)(y) (FFT 2-D cross-correlation, FP32)
    S = S0 + relu(alpha * M - relu(S0))

The identity branch D, P, U and attachment maps A are untouched.  Training
adds L_mid = KL(C_gt || C); L_pair explicitly supervises the original S0 while
L_main uses the fused S.  Training-only targets stay in the loss path.

Pair-Complement (`R_COMPLEMENT_ENABLE`, requires R_TRANSPORT_ENABLE) carries the
source endpoint identity with the spatial evidence: M and M_i = T_C(E_j) come
from one paired FP32 FFT, the shared position response S and gain B = relu(S) -
relu(S0) are unchanged, and only B is reassigned by W_i = clamp((M_i + eps*P) /
(M + eps), 0, 1): H_i = base*P + B*W_i, H_j = base*(1-P) + B*(1-W_i), with
base = S - B.  No new learnable parameter or loss is added.

Training adds L_total = L_main + R_PAIR_WEIGHT * L_pair +
R_ASSIGN_WEIGHT * L_assign (plus R_MIDPOINT_WEIGHT * L_mid under
Pair-Transport).  L_main is the original LossHeatmapMSE on all 11 channels.
Inference returns the reconstructed 11-channel heatmap tensor; the
training-only targets (heatmap, keypoints) are read only in the loss path.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vitpose import ViTPoseHead
from .pair_transport import (
    PairMidpointBranch,
    build_midpoint_probability_target,
    evidence_transport,
    evidence_transport_complement,
    fuse_evidence_complement,
    fuse_evidence_transport,
    midpoint_kl_loss,
    pair_midpoint_coordinates,
)

# Fixed Tango3Dpoints.T zero-based body pairs and attachments (11 unique ids).
PAIR_I = (0, 1, 4, 5)
PAIR_J = (2, 3, 6, 7)
ATTACHMENT_INDICES = (8, 9, 10)
# Channel order produced by cat([H_I, H_J, A], dim=1); applying this same
# index list restores the original keypoint order [0,1,2,3,4,5,6,7,8,9,10].
GROUPED_ORDER = (0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 10)
R_CONTEXT_DIM = 32
EPS = 1e-6


def _check_index_layout():
    all_indices = PAIR_I + PAIR_J + ATTACHMENT_INDICES
    if (len(all_indices) != 11 or len(set(all_indices)) != 11
            or sorted(all_indices) != list(range(11))):
        raise ValueError('R pair layout must cover 11 unique keypoint indices')
    if sorted(GROUPED_ORDER) != list(range(11)):
        raise ValueError('R grouped-to-original channel permutation is invalid')


_check_index_layout()


def reconstruct_heatmaps(S, P, A):
    """Build the 11 ordered heatmaps from S[B,4], P[B,4,h,w], A[B,3,h,w]."""
    h_i = S * P
    h_j = S * (1.0 - P)
    grouped = torch.cat((h_i, h_j, A), dim=1)
    return grouped[:, list(GROUPED_ORDER)]


def pool_attachment_features(F_map, A):
    """Pool F with detached relu(A)^2 weights; [B,3,128] plus nonempty mask.

    The pooling weights never carry a gradient into A; F still receives the
    gradient.  An all-nonpositive attachment map has zero weights and returns
    a zero pooled vector (denominator floors at 1e-6).
    """
    relu_sq = torch.relu(A.detach()).square()
    sums = relu_sq.sum(dim=(2, 3), keepdim=True)
    nonempty = sums > 0.0
    weights = relu_sq / torch.clamp(sums, min=EPS)
    b, c, h, w = F_map.shape
    # [B,3,HW] @ [B,HW,C] -> [B,3,C], attachment order 8, 9, 10 preserved.
    pooled = torch.bmm(
        weights.reshape(b, 3, h * w),
        F_map.reshape(b, c, h * w).transpose(1, 2),
    )
    return pooled, nonempty.squeeze(-1).squeeze(-1)


class ViTPosePairRHead(ViTPoseHead):
    """ViTPose decoder + pair-R reconstruction (research heatmap head)."""

    def __init__(self, in_channels, num_keypoints, mid_channels=128, act='relu',
                 deconv_kernel=2, deconv_bias=True, init='torch',
                 target_key='heatmap', loss_name='mse', loss_tag='hmap',
                 loss_kwargs=None,                  pair_weight=0.10, assign_weight=0.25,
                 context_dim=R_CONTEXT_DIM, dynamic_position=False,
                 direction_enable=False, transport_enable=False,
                 transport_weight=0.25, midpoint_weight=0.10,
                 midpoint_sigma=1.0, complement_enable=False,
                 midpoint_only=False):
        if loss_name != 'mse':
            raise ValueError("R head keeps the original 'mse' main loss")
        if int(num_keypoints) != 11 or int(in_channels) != 384 \
                or int(mid_channels) != 128:
            raise ValueError(
                'R head expects 11 keypoints, in_channels=384 and mid_channels=128')
        if int(context_dim) != R_CONTEXT_DIM:
            raise ValueError(f'R context dimension is fixed to {R_CONTEXT_DIM}')
        if loss_kwargs:
            raise ValueError('R head keeps unweighted LossHeatmapMSE (no point_weights)')
        if not isinstance(transport_enable, bool):
            raise ValueError('transport_enable must be boolean')
        if not isinstance(complement_enable, bool):
            raise ValueError('complement_enable must be boolean')
        if not isinstance(midpoint_only, bool):
            raise ValueError('midpoint_only must be boolean')
        if midpoint_only and (transport_enable or complement_enable
                              or dynamic_position or direction_enable):
            raise ValueError(
                'Pair-Midpoint (midpoint_only) cannot be stacked with '
                'Pair-Transport, Pair-Complement, Pair-S or Pair-Direction')
        for value, name in ((pair_weight, 'pair_weight'),
                            (assign_weight, 'assign_weight'),
                            (transport_weight, 'transport_weight'),
                            (midpoint_weight, 'midpoint_weight')):
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if isinstance(midpoint_sigma, bool) \
                or not isinstance(midpoint_sigma, (int, float)) \
                or not math.isfinite(float(midpoint_sigma)) \
                or float(midpoint_sigma) <= 0.0:
            raise ValueError('midpoint_sigma must be finite and positive')
        if transport_enable and dynamic_position:
            raise ValueError(
                'Pair-Transport cannot be stacked with R_DYNAMIC_POSITION')
        if transport_enable and direction_enable:
            raise ValueError(
                'Pair-Transport cannot be stacked with R_DIRECTION_ENABLE')
        if complement_enable and not transport_enable:
            raise ValueError(
                'Pair-Complement requires R_TRANSPORT_ENABLE True')

        # Original deconv/LayerNorm/GELU/1x1 Conv and ViTPose init happen here.
        super(ViTPosePairRHead, self).__init__(
            in_channels, num_keypoints, mid_channels=mid_channels, act=act,
            deconv_kernel=deconv_kernel, deconv_bias=deconv_bias, init=init,
            target_key=target_key, loss_name=loss_name, loss_tag=loss_tag,
            loss_kwargs=None)

        self.pair_weight = float(pair_weight)
        self.assign_weight = float(assign_weight)
        self.context_dim = int(context_dim)
        self.num_pairs = len(PAIR_I)
        self.num_keypoints_r = int(num_keypoints)
        self.dynamic_position = bool(dynamic_position)
        self.direction_enable = bool(direction_enable)
        self.transport_enable = bool(transport_enable)
        self.transport_weight = float(transport_weight)
        self.midpoint_weight = float(midpoint_weight)
        self.midpoint_sigma = float(midpoint_sigma)
        self.complement_enable = bool(complement_enable)
        self.midpoint_only = bool(midpoint_only)

        # Construct and initialize new layers after the original modules and
        # restore the CPU RNG state so the common/backbone/data stream is not
        # disturbed relative to the parent recipe.  Pair-S modules are built
        # only after every R module is initialized, still inside this guard.
        rng_state = torch.random.get_rng_state()
        try:
            context_in = int(in_channels) + 3 * int(mid_channels)  # 768
            self.context_norm = nn.LayerNorm(context_in, elementwise_affine=True)
            self.context_fc1 = nn.Linear(context_in, 128)
            self.context_fc2 = nn.Linear(128, 128)
            self.context_act = nn.GELU()
            self.local_proj = nn.Conv2d(
                int(mid_channels), self.context_dim, kernel_size=1, bias=False)

            nn.init.ones_(self.context_norm.weight)
            nn.init.zeros_(self.context_norm.bias)
            nn.init.xavier_uniform_(self.context_fc1.weight)
            nn.init.zeros_(self.context_fc1.bias)
            nn.init.xavier_uniform_(self.context_fc2.weight)
            nn.init.zeros_(self.context_fc2.bias)
            nn.init.xavier_uniform_(self.local_proj.weight)

            if self.dynamic_position:
                # One-sided zero init: position_fc starts at 0 so delta_S = 0
                # and S matches R; position_proj keeps Xavier so the two
                # projections are not copies of each other after RNG restore.
                self.position_fc = nn.Linear(128, 128, bias=True)
                self.position_proj = nn.Conv2d(
                    int(mid_channels), self.context_dim, kernel_size=1,
                    bias=False)
                nn.init.zeros_(self.position_fc.weight)
                nn.init.zeros_(self.position_fc.bias)
                nn.init.xavier_uniform_(self.position_proj.weight)

            if self.transport_enable:
                # Created after every original Pair-R module and inside the
                # same RNG guard so common modules and data streams stay fixed.
                self.midpoint_branch = PairMidpointBranch(int(mid_channels))
            else:
                self.midpoint_branch = None
        finally:
            torch.random.set_rng_state(rng_state)

        self.i_idx = list(PAIR_I)
        self.j_idx = list(PAIR_J)
        self.group_order = list(GROUPED_ORDER)
        self.last_loss_terms = None

    # ------------------------------------------------------------------ #
    # Forward geometry / representation
    # ------------------------------------------------------------------ #
    def _forward_parts(self, features):
        """Single shared decode + FP32 R reconstruction for train and inference."""
        if not isinstance(features, (list, tuple)) or len(features) == 0:
            raise ValueError('R head expects features[0] from the backbone')
        V = features[0]

        # Original ViTPose two-stage decoder, LayerNorm2d + act, then one 1x1
        # Conv(128 -> 11).  Conv output is split once: S[4], D0[4], A[3].
        x = self.act1(self.norm1(self.deconv1(V)))
        F_map = self.act2(self.norm2(self.deconv2(x)))
        raw = self.head(F_map)
        S0 = raw[:, 0:4]
        D0 = raw[:, 4:8]
        A = raw[:, 8:11]
        Z = self.local_proj(F_map)
        Z_S = self.position_proj(F_map) if self.dynamic_position else None

        device_type = V.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            V32 = V.float()
            F32 = F_map.float()
            S0_32 = S0.float()
            D0_32 = D0.float()
            A32 = A.float()
            Z32 = Z.float()

            pooled, nonempty = pool_attachment_features(F32, A32)
            b = V32.shape[0]
            global_feat = V32.mean(dim=(2, 3))          # [B,384]
            pooled_flat = pooled.reshape(b, -1)          # [B,384], order 8,9,10
            context = torch.cat((global_feat, pooled_flat), dim=1)  # [B,768]
            # Shared hidden context c; identity and (optional) position
            # branches each own their last Linear / local Conv.
            c = self.context_act(self.context_fc1(self.context_norm(context)))
            U = self.context_fc2(c).reshape(b, self.num_pairs, self.context_dim)

            dyn = torch.einsum('bkc,bchw->bkhw', U, Z32) / math.sqrt(self.context_dim)
            D = D0_32 + dyn
            P = torch.sigmoid(D)

            if self.dynamic_position:
                U_S = self.position_fc(c).reshape(
                    b, self.num_pairs, self.context_dim)
                Z_S32 = Z_S.float()
                delta_S = (torch.einsum('bkc,bchw->bkhw', U_S, Z_S32)
                           / math.sqrt(self.context_dim))
                S32 = S0_32 + delta_S
            else:
                U_S = None
                Z_S32 = None
                delta_S = None
                S32 = S0_32

            if self.transport_enable:
                # Unordered-pair midpoint distribution over q = p_i + p_j in
                # the 223x223 doubled coordinate grid; spatial LogSoftmax is
                # independent for every sample and pair.  Conv/PixelShuffle
                # also run in FP32 inside this autocast-disabled block.
                midpoint_logits = self.midpoint_branch(F32)
                logits32 = midpoint_logits.float()
                logC = F.log_softmax(
                    logits32.flatten(2), dim=-1).reshape_as(logits32)
                C = torch.exp(logC)
                if self.complement_enable:
                    M, M_i = evidence_transport_complement(C, S0_32, P)
                    H_i, H_j, S32, delta_transport, positive_gain, W_i = \
                        fuse_evidence_complement(
                            S0_32, M, M_i, P, self.transport_weight)
                    grouped = torch.cat((H_i, H_j, A32), dim=1)
                    H = grouped[:, self.group_order]
                else:
                    M = evidence_transport(C, S0_32)
                    S32, delta_transport = fuse_evidence_transport(
                        S0_32, M, self.transport_weight)
                    M_i = None
                    positive_gain = None
                    W_i = None
            else:
                logits32 = None
                logC = None
                C = None
                M = None
                delta_transport = None
                M_i = None
                positive_gain = None
                W_i = None
            if not self.transport_enable or not self.complement_enable:
                H = reconstruct_heatmaps(S32, P, A32)

        parts = {
            'V': V32, 'F': F32, 'S': S32, 'S0': S0_32, 'D0': D0_32, 'A': A32,
            'Z': Z32, 'pooled': pooled, 'nonempty': nonempty, 'U': U, 'D': D,
            'P': P, 'H': H, 'c': c,
        }
        if self.dynamic_position:
            parts['U_S'] = U_S
            parts['Z_S'] = Z_S32
            parts['delta_S'] = delta_S
        if self.transport_enable:
            parts['mid_logits'] = logits32
            parts['logC'] = logC
            parts['C'] = C
            parts['M'] = M
            parts['transport_delta'] = delta_transport
            if self.complement_enable:
                parts['M_i'] = M_i
                parts['positive_gain'] = positive_gain
                parts['W_i'] = W_i
                parts['H_i'] = H_i
                parts['H_j'] = H_j
        return parts

    def decode(self, features):
        return self._forward_parts(features)['H']

    # ------------------------------------------------------------------ #
    # Training loss (training-only target access stays here)
    # ------------------------------------------------------------------ #
    def _validate_targets(self, heatmap, keypoints, expected_shape):
        if not torch.is_tensor(heatmap) or not torch.is_tensor(keypoints):
            raise ValueError('R training needs tensor heatmap and keypoints targets')
        if heatmap.ndim != 4:
            raise ValueError(f'heatmap target must be [B,11,H,W], got {tuple(heatmap.shape)}')
        if keypoints.ndim != 3 or keypoints.shape[1:] != (self.num_keypoints_r, 2):
            raise ValueError(
                f'keypoints target must be [B,11,2], got {tuple(keypoints.shape)}')
        if heatmap.shape[1] != self.num_keypoints_r:
            raise ValueError(
                f'heatmap target has {heatmap.shape[1]} channels, expected 11')
        if tuple(heatmap.shape) != tuple(expected_shape):
            raise ValueError(
                f'heatmap target shape {tuple(heatmap.shape)} does not match '
                f'prediction {tuple(expected_shape)}')
        if keypoints.shape[0] != heatmap.shape[0]:
            raise ValueError('keypoints and heatmap batch sizes differ')
        if not torch.isfinite(heatmap).all():
            raise ValueError('heatmap target contains non-finite values')
        if not torch.isfinite(keypoints).all():
            raise ValueError('keypoints target contains non-finite values')
        return heatmap.float(), keypoints.float()

    def _training_loss(self, parts, heatmap, keypoints):
        # New-loss arithmetic always runs in FP32 with autocast disabled, even
        # when the trainer's outer BF16 autocast wraps model(...).
        device_type = parts['H'].device.type
        with torch.autocast(device_type=device_type, enabled=False):
            return self._training_loss_fp32(parts, heatmap, keypoints)

    def _training_loss_fp32(self, parts, heatmap, keypoints):
        G, p = self._validate_targets(heatmap, keypoints, parts['H'].shape)
        device = G.device

        i_idx = torch.as_tensor(self.i_idx, dtype=torch.long, device=device)
        j_idx = torch.as_tensor(self.j_idx, dtype=torch.long, device=device)

        # Explicit center validity v: both raw normalized coordinates inside
        # [0,1] and the GT channel has positive energy.  Out-of-frame tails may
        # still be nonzero, so G.sum()>0 alone is not sufficient.
        in_bounds = ((p[..., 0] >= 0.0) & (p[..., 0] <= 1.0)
                     & (p[..., 1] >= 0.0) & (p[..., 1] <= 1.0))
        energy = G.sum(dim=(2, 3))
        v = in_bounds & (energy > 0.0)                      # [B,11]

        # Main loss: original unweighted LossHeatmapMSE on all 11 channels.
        l_main = self.loss(parts['H'], G)

        G_i = G.index_select(1, i_idx)                      # [B,4,h,w]
        G_j = G.index_select(1, j_idx)
        T = G_i + G_j

        # Shared-position regression with spatial-sum / pair-mean / batch-mean;
        # keeps one- or two-out-of-frame tails.  Pair-S uses the updated S
        # (S0 + delta_S); historical R keeps S = S0; Pair-Transport explicitly
        # supervises the original S0 rather than the transported S.
        pair_source = parts['S0'] if self.transport_enable else parts['S']
        l_pair = (pair_source - T).square().sum(dim=(2, 3)).mean()

        # Stable T-weighted soft-label BCEWithLogits form (avoid dividing by
        # tiny per-pixel T):
        #   ell = sum_xy[G_i * softplus(-D) + G_j * softplus(D)] / max(sum_xy T, 1e-6)
        D = parts['D']
        ell_num = (G_i * F.softplus(-D) + G_j * F.softplus(D)).sum(dim=(2, 3))
        t_sum = T.sum(dim=(2, 3))
        ell = ell_num / torch.clamp(t_sum, min=EPS)         # [B,4]

        valid = (v.index_select(1, i_idx) & v.index_select(1, j_idx))  # [B,4]
        valid_f = valid.float()
        valid_count = valid_f.sum(dim=1)                    # [B]
        per_image = (ell * valid_f).sum(dim=1) / torch.clamp(valid_count, min=1.0)
        l_assign = per_image.mean()                         # differentiably 0 if empty

        if self.transport_enable:
            if tuple(G.shape[-2:]) != (112, 112):
                raise ValueError(
                    'Pair-Transport expects 112x112 heatmap targets, got '
                    f'{tuple(G.shape[-2:])}')
            # Continuous UDP endpoint coords -> q = p_i + p_j -> 223x223 C_gt.
            q_gt, _ = pair_midpoint_coordinates(
                p, self.i_idx, self.j_idx,
                input_size=(448.0, 448.0), heatmap_size=(112.0, 112.0),
                udp=True, reflect=False)
            C_gt = build_midpoint_probability_target(
                q_gt, valid, sigma=self.midpoint_sigma)
            l_mid, mid_valid_count = midpoint_kl_loss(
                parts['logC'], C_gt, valid)
            total = (l_main + self.pair_weight * l_pair
                     + self.assign_weight * l_assign
                     + self.midpoint_weight * l_mid)
        else:
            l_mid = None
            mid_valid_count = None
            total = (l_main + self.pair_weight * l_pair
                     + self.assign_weight * l_assign)

        # Detached diagnostics only; no graph is kept across batches.
        with torch.no_grad():
            empty_ratio = 1.0 - parts['nonempty'].float().mean()
            # Binary predictive entropy weighted by GT support T, restricted to
            # valid pairs; zero when a frame has no valid support pair.
            D_det = D.detach()
            P_det = torch.sigmoid(D_det)
            entropy = F.softplus(D_det) - P_det * D_det   # [B,4,h,w]
            ent_pair = ((T.detach() * entropy).sum(dim=(2, 3))
                        / torch.clamp(t_sum.detach(), min=EPS))
            ent_image = ((ent_pair * valid_f).sum(dim=1)
                         / torch.clamp(valid_count, min=1.0))
            entropy_mean = ent_image.mean()
            valid_pairs_mean = valid_count.mean()

        terms = {
            self.loss_tag: total.detach(),
            'r_main': l_main.detach(),
            'r_pair': l_pair.detach(),
            'r_assign': l_assign.detach(),
            'r_pair_weighted': (self.pair_weight * l_pair).detach(),
            'r_assign_weighted': (self.assign_weight * l_assign).detach(),
            'r_valid_pairs': valid_pairs_mean.detach(),
            'r_empty_pool_ratio': empty_ratio.detach(),
            'r_assign_entropy': entropy_mean.detach(),
        }
        if self.dynamic_position:
            # Detached scale diagnostics only; they never change the loss.
            with torch.no_grad():
                s_base_rms = parts['S0'].square().mean().sqrt()
                s_delta_rms = parts['delta_S'].square().mean().sqrt()
                s_delta_over_base = s_delta_rms / torch.clamp(
                    s_base_rms, min=EPS)
            terms['s_base_rms'] = s_base_rms.detach()
            terms['s_delta_rms'] = s_delta_rms.detach()
            terms['s_delta_over_base'] = s_delta_over_base.detach()
        if self.transport_enable:
            with torch.no_grad():
                delta_rms = parts['transport_delta'].square().mean().sqrt()
                source_rms = F.relu(parts['S0']).square().mean().sqrt()
                transport_valid_pairs = mid_valid_count.float().mean()
            terms['r_midpoint'] = l_mid.detach()
            terms['r_midpoint_weighted'] = (
                self.midpoint_weight * l_mid).detach()
            terms['r_transport_delta_rms'] = delta_rms.detach()
            terms['r_transport_source_rms'] = source_rms.detach()
            terms['r_transport_valid_pairs'] = transport_valid_pairs.detach()
            if self.complement_enable:
                # Detached scalar diagnostics only; never added to the loss.
                with torch.no_grad():
                    gain = parts['positive_gain']
                    gain_rms = gain.square().mean().sqrt()
                    gain_sum = gain.sum()
                    identity_change = (
                        (gain * (parts['W_i'] - parts['P']).abs()).sum()
                        / torch.clamp(gain_sum, min=EPS))
                    conservation = (
                        parts['H_i'] + parts['H_j'] - parts['S']).abs().max()
                terms['r_complement_positive_gain_rms'] = gain_rms.detach()
                terms['r_complement_identity_change'] = (
                    identity_change.detach())
                terms['r_complement_conservation_error'] = (
                    conservation.detach())
        self.last_loss_terms = None
        return total, terms

    def forward(self, features, context=None, **targets):
        parts = self._forward_parts(features)
        # Pair-Direction reads the original identity vectors from the current
        # forward context only.  The tensor stays connected; it is never cached
        # on the module.
        if (self.direction_enable and self.training and context is not None):
            context['pair_identity_u'] = parts['U']
        if targets:
            if self.target_key not in targets:
                raise KeyError(
                    f'{self.target_key!r} target is missing for the R heatmap head')
            if 'keypoints' not in targets:
                raise KeyError(
                    "'keypoints' target is missing for the R training loss")
            # Pair-Midpoint: expose the original decoded feature F_map to the
            # training-only auxiliary head through this forward's context only.
            # The tensor stays connected (no detach/no_grad, never cached on
            # the module); inference never enters this training-loss branch.
            if self.midpoint_only and context is not None:
                context['pair_midpoint_features'] = parts['F']
            return self._training_loss(
                parts, targets[self.target_key], targets['keypoints'])
        return parts['H']


__all__ = [
    'ViTPosePairRHead',
    'PAIR_I',
    'PAIR_J',
    'ATTACHMENT_INDICES',
    'GROUPED_ORDER',
    'R_CONTEXT_DIM',
    'reconstruct_heatmaps',
    'pool_attachment_features',
]
