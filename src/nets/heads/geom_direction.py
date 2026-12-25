'''
Training-only geometry-aware middle-layer supervision head.

Reads the direct output of a configured ViT block (default Block 10, 0-based
index 9; 384x28x28 after dropping CLS) and predicts 4K channels
[position K, x-direction K, y-direction K, z-direction K] at 112x112.
The head mirrors the P6 probe architecture: Input LayerNorm, two kernel-4
stride-2 transposed convolutions with LayerNorm2d + GELU, and a linear 1x1
prediction.  It is never executed in inference and never fused into the main
heatmap head.

Multi-depth modes:
- ``balanced`` (MiDGeom-F): every depth shares this one head; each sample of a
  batch is assigned to exactly one depth so that one batch covers all depths
  as evenly as possible (batch-balanced depth sampling).
- ``learnable_fusion`` (MiDGeom-G): all depths are normalised with an
  affine-free channel LayerNorm and combined by a global softmax over one
  learnable scalar per depth before the shared head.
- ``multi_layer_projection`` (MiDGeom-H): every block output gets its own
  independent affine-free LayerNorm + 1x1 Conv (384->32, no bias) + GELU
  projection; the 12 projected maps are concatenated on the channel axis and
  fed directly into the shared 44-channel head.
- ``deepest_projection`` (MiDGeom-I): same 12 independent projection modules as
  H, but all of them read the single Block 12 direct output captured by the
  backbone hook.  Used as an equal-capacity deepest-only control.
- ``mean_delta_projection`` (MiDGeom-M): the 12 block outputs are decomposed
  in FP32 into the all-layer mean F_avg and eleven adjacent-layer increments
  F_l - F_(l-1); the resulting 12 maps go through the same independent
  projection modules as H before channel concatenation.

MiDGeom-Structural keeps the same 12 independent projections and the single
shared 44-channel decoder.  The position path decodes raw Z; the direction
path decodes a parameter-free multi-depth local self-similarity map R(Z)
(two 16-channel groups per depth, per-depth spatial centering, L2
normalisation, radii 1/2 x 8 reflection-padded offsets, channel order
depth -> group -> radius -> direction).  No parameters are added.

PairGeometry keeps the H decoder and 12 independent projections, and only
changes the final linear output from 44 channels to 28 channels
[position 7, x 7, y 7, z 7].  ``dataset.num_keypoints`` stays 11; the head
tracks ``num_geometry_units = 7`` internally.  The 44-channel head is built
and initialised first so the 12 DepthProjection modules keep the original H
RNG stream; the 28-channel output then copies the randomly initialised
weights of keypoint indices [0, 1, 4, 5, 8, 9, 10] from each 11-channel
group.  No trained checkpoint is loaded.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers import LayerNorm2d
from ..loss import build_loss

# Number of independent 32-channel projections used by H / I (12 layers).
MULTI_PROJECTION_DEPTH = 12
# PairGeometry keeps 11 keypoints and 7 geometry units (4 pairs + 3 attachments).
PAIR_GEOMETRY_UNITS = 7
PAIR_GEOMETRY_CHANNELS = 28
# Per 11-channel group, copy randomly initialised H weights of these indices.
PAIR_GEOMETRY_INIT_INDICES = (0, 1, 4, 5, 8, 9, 10)

# MiDGeom-Structural: each depth's 32 channels are split into two 16-channel
# groups.  Two local radii x eight offsets give 2*2*8 = 32 structural channels.
STRUCTURAL_GROUPS = 2
STRUCTURAL_GROUP_CHANNELS = 16
STRUCTURAL_RADII = (1, 2)
STRUCTURAL_PAD = 2


def _structural_offsets(radius):
    """Fixed offset order: (-r,-r), (-r,0), (-r,+r), (0,-r), (0,+r), (+r,-r), (+r,0), (+r,+r)."""
    r = int(radius)
    return ((-r, -r), (-r, 0), (-r, r),
            (0, -r), (0, r),
            (r, -r), (r, 0), (r, r))


def _build_structural_features(z):
    """Build parameter-free local self-similarity features from projected maps.

    Input  ``z``: [B, 12*32, H, W] = concatenated independent depth projections.
    Split : [B, depth, group(2), group_channels(16), H, W].
    Steps : per (sample, depth, group, channel) spatial centering, L2
            normalisation over the 16 group channels, cosine similarity to the
            eight neighbours at radii r=1 and r=2 with reflection padding.
    Output: [B, 12*32, H, W] channel order depth -> group -> radius -> direction.
    Computed in FP32 with autocast disabled; gradients are preserved.
    """
    if z.ndim != 4:
        raise ValueError('structural input must be [B, C, H, W]')
    b, c, h, w = z.shape
    expected = (MULTI_PROJECTION_DEPTH * STRUCTURAL_GROUPS
                * STRUCTURAL_GROUP_CHANNELS)
    if c != expected:
        raise ValueError(
            f'structural input expects {expected} channels, got {c}')
    if h <= STRUCTURAL_PAD or w <= STRUCTURAL_PAD:
        raise ValueError('structural input H and W must exceed padding 2')

    device_type = z.device.type
    with torch.amp.autocast(device_type=device_type, enabled=False):
        x = z.float()
        x = x.reshape(
            b, MULTI_PROJECTION_DEPTH, STRUCTURAL_GROUPS,
            STRUCTURAL_GROUP_CHANNELS, h, w)
        # 1. spatial centering (per sample/depth/group/channel, never across them)
        centered = x - x.mean(dim=(-2, -1), keepdim=True)
        # 2. L2 normalisation along the 16-channel axis of each group
        normalized = F.normalize(centered, p=2, dim=3, eps=1e-6)
        q = normalized.reshape(b, c, h, w)
        # 3. local self-similarity with reflection padding (no circular wrap)
        q_pad = F.pad(q, (STRUCTURAL_PAD, STRUCTURAL_PAD,
                          STRUCTURAL_PAD, STRUCTURAL_PAD), mode='reflect')
        radius_maps = []
        for radius in STRUCTURAL_RADII:
            offset_maps = []
            for dy, dx in _structural_offsets(radius):
                y0 = STRUCTURAL_PAD + dy
                x0 = STRUCTURAL_PAD + dx
                shifted = q_pad[:, :, y0:y0 + h, x0:x0 + w]
                sim = (q * shifted).reshape(
                    b, MULTI_PROJECTION_DEPTH, STRUCTURAL_GROUPS,
                    STRUCTURAL_GROUP_CHANNELS, h, w).sum(dim=3)
                offset_maps.append(sim)
            radius_maps.append(torch.stack(offset_maps, dim=3))
        # [B, depth, group, radius, direction, H, W] -> [B, 384, H, W]
        structural = torch.stack(radius_maps, dim=3).reshape(b, c, h, w)
    return structural


class DepthProjection(nn.Module):
    """Independent per-depth projection: LayerNorm(no affine) -> 1x1 Conv -> GELU."""

    def __init__(self, in_channels, out_channels=32):
        super(DepthProjection, self).__init__()
        self.norm = nn.LayerNorm(in_channels, elementwise_affine=False)
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        return self.act(self.proj(x))


class GeomDirectionHead(nn.Module):
    training_only = True

    def __init__(self, in_channels, num_keypoints, mid_channels=128,
                 block_index=9, feature_index=1,
                 loss_name='geom_dir_mse', supervision_mode='single',
                 block_indices=None, seed=0, loss_kwargs=None,
                 pair_geometry=False, structural_direction=False):
        super(GeomDirectionHead, self).__init__()

        self.num_keypoints = int(num_keypoints)
        self.pair_geometry = bool(pair_geometry)
        self.structural_direction = bool(structural_direction)
        if self.pair_geometry:
            if self.num_keypoints != 11:
                raise ValueError(
                    'PairGeometry auxiliary head expects the 11-keypoint set')
            if str(supervision_mode) != 'multi_layer_projection':
                raise ValueError(
                    'PairGeometry auxiliary head requires '
                    "supervision_mode 'multi_layer_projection'")
            self.num_geometry_units = PAIR_GEOMETRY_UNITS
        else:
            self.num_geometry_units = self.num_keypoints
        if self.structural_direction:
            if self.pair_geometry:
                raise ValueError(
                    'Structural direction cannot be stacked with PairGeometry')
            if str(supervision_mode) != 'multi_layer_projection':
                raise ValueError(
                    'Structural direction requires '
                    "supervision_mode 'multi_layer_projection'")
            if str(loss_name) != 'geom_dir_mse':
                raise ValueError(
                    'Structural direction requires loss_name geom_dir_mse')
        # Always construct the original 44-channel output first so the later
        # DepthProjection modules consume the same RNG stream as MiDGeom-H.
        self.out_channels = 4 * self.num_keypoints
        self.block_index = int(block_index)
        self.feature_index = int(feature_index)
        self.loss_tag = 'geom_dir'
        self.supervision_mode = str(supervision_mode)
        if self.supervision_mode not in ('single', 'balanced',
                                         'learnable_fusion',
                                         'multi_layer_projection',
                                         'deepest_projection',
                                         'mean_delta_projection'):
            raise ValueError(
                f'unknown geom_dir supervision mode: {self.supervision_mode!r}')
        if self.supervision_mode == 'single':
            self.block_indices = [self.block_index]
        else:
            self.block_indices = [int(i) for i in (block_indices or [])]
            if not self.block_indices:
                raise ValueError(
                    f'geom_dir mode {self.supervision_mode!r} needs block_indices')
        if self.supervision_mode in ('multi_layer_projection',
                                     'mean_delta_projection'):
            if len(self.block_indices) != MULTI_PROJECTION_DEPTH:
                raise ValueError(
                    f'{self.supervision_mode} expects '
                    f'{MULTI_PROJECTION_DEPTH} block indices, got '
                    f'{len(self.block_indices)}')
        elif self.supervision_mode == 'deepest_projection':
            if len(self.block_indices) != 1:
                raise ValueError(
                    'deepest_projection expects exactly one block index for the '
                    f'shared Block 12 input, got {len(self.block_indices)}')
        self.num_layers = len(self.block_indices)
        self.sampling_seed = int(seed or 0)

        self.input_norm = nn.LayerNorm(in_channels)
        self.deconv1 = nn.ConvTranspose2d(
            in_channels, mid_channels, kernel_size=4, stride=2, padding=1,
            bias=False)
        self.norm1 = LayerNorm2d(mid_channels)
        self.act1 = nn.GELU()
        self.deconv2 = nn.ConvTranspose2d(
            mid_channels, mid_channels, kernel_size=4, stride=2, padding=1,
            bias=False)
        self.norm2 = LayerNorm2d(mid_channels)
        self.act2 = nn.GELU()
        # Linear output: direction components may be negative.  Only this final
        # 1x1 Conv changes initialization, matching the ViTPose main head's
        # std=0.001 / zero-bias setting so the auxiliary branch does not start
        # with large logits; the deconv stack keeps PyTorch default init.
        self.head = nn.Conv2d(mid_channels, self.out_channels, kernel_size=1)
        nn.init.normal_(self.head.weight, std=0.001)
        nn.init.zeros_(self.head.bias)

        kwargs = dict(loss_kwargs or {})
        kwargs.setdefault('num_keypoints', self.num_keypoints)
        self.loss = build_loss(loss_name, **kwargs)

        if self.supervision_mode == 'balanced':
            # Monotonic batch counter; a buffer (not a parameter) so checkpoint
            # resume reproduces the sampling sequence.  The sampler itself uses
            # a local torch.Generator and never touches the global RNG.
            self.register_buffer('sampling_step', torch.zeros((), dtype=torch.long))
            self._sample_counts = [0] * self.num_layers
        elif self.supervision_mode == 'learnable_fusion':
            # Global scalar fusion weight per depth; zero init -> softmax 1/L.
            self.depth_logits = nn.Parameter(
                torch.zeros(self.num_layers, dtype=torch.float32))
        elif self.supervision_mode in ('multi_layer_projection',
                                       'deepest_projection',
                                       'mean_delta_projection'):
            # 12 independent modules in H/I/M, constructed in the same order so
            # a shared seed gives corresponding modules equal weights.
            self.depth_projections = nn.ModuleList([
                DepthProjection(in_channels, out_channels=32)
                for _ in range(MULTI_PROJECTION_DEPTH)])

        if self.pair_geometry:
            self._replace_output_with_pair_geometry(mid_channels)

    def _replace_output_with_pair_geometry(self, mid_channels):
        """Swap the 44-channel output for 28 channels without changing RNG.

        The 12 DepthProjection modules are already initialised.  The new
        Conv2d is created inside an isolated RNG context and copies the
        randomly initialised 44-channel weights of indices
        [0, 1, 4, 5, 8, 9, 10] from each of the four original groups.
        """
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = None
        if torch.cuda.is_available():
            cuda_rng = torch.cuda.get_rng_state_all()
        try:
            new_head = nn.Conv2d(
                int(mid_channels), PAIR_GEOMETRY_CHANNELS, kernel_size=1)
            src_weight = self.head.weight.detach()
            src_bias = self.head.bias.detach()
            with torch.no_grad():
                for group in range(4):
                    src_offset = group * self.num_keypoints
                    dst_offset = group * PAIR_GEOMETRY_UNITS
                    for dst_k, src_k in enumerate(PAIR_GEOMETRY_INIT_INDICES):
                        new_head.weight[dst_offset + dst_k].copy_(
                            src_weight[src_offset + src_k])
                        new_head.bias[dst_offset + dst_k].copy_(
                            src_bias[src_offset + src_k])
            self.head = new_head
            self.out_channels = PAIR_GEOMETRY_CHANNELS
        finally:
            torch.random.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

    # ------------------------------------------------------------------ #
    # Depth feature selection / fusion
    # ------------------------------------------------------------------ #
    def _layer_features(self, features):
        if len(features) < self.feature_index + self.num_layers:
            raise ValueError(
                f'geom_dir head expects block features at indices '
                f'{self.feature_index}..{self.feature_index + self.num_layers - 1}, '
                f'got {len(features)} feature maps')
        layers = features[self.feature_index:
                          self.feature_index + self.num_layers]
        for feat in layers:
            if feat.ndim != 4:
                raise ValueError('geom_dir input feature must be [B, C, H, W]')
        return layers

    def _balanced_assignment(self, batch_size, device):
        """Return one depth id per batch sample, balanced across depths.

        One cycle covers ``num_layers // gcd(batch_size, num_layers)`` batches;
        within a cycle every layer receives the same number of samples.  The
        assignment is a deterministic function of the seed, the cycle index
        and the step within the cycle (checked by ``_sample_counts`` side
        effects in ``_select_balanced``).
        """
        num_layers = self.num_layers
        gcd = math.gcd(int(batch_size), num_layers)
        cycle_length = num_layers // gcd
        step = int(self.sampling_step.item())
        cycle = step // cycle_length
        step_in_cycle = step % cycle_length

        seed = int(self.sampling_seed) & 0x7fffffff
        order_seed = (seed * 1000003 + cycle * 7919 + 104729) & 0x7fffffff
        gen = torch.Generator(device='cpu')
        gen.manual_seed(order_seed)
        order = torch.randperm(num_layers, generator=gen)

        indices = (torch.arange(batch_size) + step_in_cycle * batch_size) % num_layers
        assignment = order[indices]

        perm_seed = (order_seed * 31 + step_in_cycle * 15485863 + 32452843) & 0x7fffffff
        gen.manual_seed(perm_seed)
        assignment = assignment[torch.randperm(batch_size, generator=gen)]
        return assignment.to(device)

    def _select_balanced(self, layer_features):
        batch_size = layer_features[0].shape[0]
        device = layer_features[0].device
        assignment = self._balanced_assignment(batch_size, device).long()

        chunks = []
        order_ids = []
        for layer_id, feat in enumerate(layer_features):
            sample_ids = torch.where(assignment == layer_id)[0]
            if sample_ids.numel():
                chunks.append(feat.index_select(0, sample_ids))
                order_ids.append(sample_ids)
        if not chunks:
            raise RuntimeError('balanced geom_dir selection chose no samples')
        selected = torch.cat(chunks, dim=0)
        selected = selected.index_select(0, torch.argsort(torch.cat(order_ids)))

        for layer_id in range(self.num_layers):
            self._sample_counts[layer_id] += int((assignment == layer_id).sum().item())
        if self.training:
            self.sampling_step += 1
        return selected

    @staticmethod
    def _normalize_feature(feat):
        """Affine-free LayerNorm over channels only, per spatial location."""
        c = feat.shape[1]
        feat = feat.permute(0, 2, 3, 1)
        feat = F.layer_norm(feat, (c,))
        return feat.permute(0, 3, 1, 2)

    def _fuse_learnable(self, layer_features):
        weights = torch.softmax(self.depth_logits.float(), dim=0)
        fused = None
        for weight, feat in zip(weights, layer_features):
            feat = self._normalize_feature(feat)
            term = weight * feat
            if fused is None:
                fused = term
            else:
                fused = fused + term
        return fused

    def _project_concat(self, layer_features):
        projected = [module(feat) for module, feat in
                     zip(self.depth_projections, layer_features)]
        return torch.cat(projected, dim=1)

    def _mean_delta_inputs(self, layer_features):
        """MiDGeom-M: FP32 mean + 11 adjacent-layer increments.

        Returns [F_avg, F_2-F_1, F_3-F_2, ..., F_12-F_11] in that fixed order.
        No detach, normalization, scaling or weighting is applied.
        """
        fp32_layers = [feat.float() for feat in layer_features]
        total = fp32_layers[0]
        for feat in fp32_layers[1:]:
            total = total + feat
        avg = total / float(len(fp32_layers))
        inputs = [avg]
        for idx in range(1, len(fp32_layers)):
            inputs.append(fp32_layers[idx] - fp32_layers[idx - 1])
        return inputs

    def _mean_delta_concat(self, layer_features):
        return self._project_concat(self._mean_delta_inputs(layer_features))

    def _decode_map(self, x):
        if x.ndim != 4:
            raise ValueError('geom_dir input feature must be [B, C, H, W]')
        x = x.permute(0, 2, 3, 1)
        x = self.input_norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act1(self.norm1(self.deconv1(x)))
        x = self.act2(self.norm2(self.deconv2(x)))
        return self.head(x)

    def decode(self, features):
        if self.supervision_mode == 'single':
            if len(features) <= self.feature_index:
                raise ValueError(
                    f'geom_dir head expects block feature at index '
                    f'{self.feature_index}, got {len(features)} feature maps')
            return self._decode_map(features[self.feature_index])
        if self.supervision_mode == 'multi_layer_projection':
            layer_features = self._layer_features(features)
            x = self._project_concat(layer_features)
            if self.structural_direction:
                # MiDGeom-Structural: shared decoder sees raw Z for position
                # and structural R for direction; direction path adds no Z.
                r = _build_structural_features(x)
                k = self.num_keypoints
                pred_position = self._decode_map(x)[:, :k]
                pred_direction = self._decode_map(r)[:, k:4 * k]
                return torch.cat([pred_position, pred_direction], dim=1)
        elif self.supervision_mode == 'mean_delta_projection':
            layer_features = self._layer_features(features)
            x = self._mean_delta_concat(layer_features)
        elif self.supervision_mode == 'deepest_projection':
            if len(features) <= self.feature_index:
                raise ValueError(
                    f'geom_dir head expects block feature at index '
                    f'{self.feature_index}, got {len(features)} feature maps')
            feat = features[self.feature_index]
            if feat.ndim != 4:
                raise ValueError('geom_dir input feature must be [B, C, H, W]')
            x = self._project_concat([feat] * MULTI_PROJECTION_DEPTH)
        else:
            layer_features = self._layer_features(features)
            if self.supervision_mode == 'balanced':
                x = self._select_balanced(layer_features)
            else:
                x = self._fuse_learnable(layer_features)
        return self._decode_map(x)

    def pop_epoch_tb_metrics(self):
        """Per-epoch monitoring values (tags as expected by TensorBoard)."""
        metrics = {}
        if self.supervision_mode == 'balanced':
            for layer_id, block in enumerate(self.block_indices):
                metrics[f'midgeom/sample_count/block{block + 1:02d}'] = \
                    float(self._sample_counts[layer_id])
            self._sample_counts = [0] * self.num_layers
        elif self.supervision_mode == 'learnable_fusion':
            weights = torch.softmax(
                self.depth_logits.detach().float(), dim=0).cpu()
            for layer_id, block in enumerate(self.block_indices):
                metrics[f'midgeom/weight/block{block + 1:02d}'] = \
                    float(weights[layer_id])
            entropy = -(weights * weights.clamp_min(1e-12).log()).sum()
            metrics['midgeom/weight_entropy'] = float(entropy)
        return metrics

    def forward(self, features, context=None, **targets):
        pred = self.decode(features)
        if not targets:
            return pred
        if 'heatmap' not in targets:
            raise KeyError('geom_dir head needs the heatmap target')
        if 'direction' not in targets:
            raise KeyError(
                'geom_dir head needs the direction target from the dataset '
                'target adapter')
        if getattr(self.loss, 'uses_keypoints', False):
            if 'keypoints' not in targets:
                raise KeyError(
                    'geom_dir head needs the keypoints target when the '
                    'direction loss declares uses_keypoints=True')
            loss = self.loss(
                pred, targets['heatmap'], targets['direction'],
                targets['keypoints'])
        else:
            loss = self.loss(pred, targets['heatmap'], targets['direction'])
        loss_item = {self.loss_tag: loss.detach()}
        for key, value in getattr(self.loss, 'last_components', {}).items():
            loss_item[key] = value.detach() if torch.is_tensor(value) else value
        self.last_loss_terms = getattr(self.loss, 'last_terms', None)
        return loss, loss_item
