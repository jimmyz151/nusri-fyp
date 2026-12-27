'''
Image-conditioned orientation competition on the MiDGeom-H main heatmap head.

The original ViTPose decoder (two stride-2 transposed convolutions +
LayerNorm2d + activation) is kept unchanged.  After its second activation the
128-channel feature map is multiplicatively modulated channel-wise; there is
no spatial offset and no second heatmap:

    x      = features[0]                         # [B, 384, 28, 28] final LN, no CLS
    z      = decode_features(features)           # [B, 128, 112, 112]
    raw    = orient(x.mean((2, 3))).reshape(B, 3, 3)
    A      = raw / sqrt(1 + ||raw||_F^2 / 3)     # bounded, ||A||_F < sqrt(3)
    gamma  = tanh(gate(A.flatten(1)))            # [B, 128]
    z_mod  = z * (1 + gamma[:, :, None, None])
    H      = self.head(z_mod)                    # [B, 11, 112, 112]

`orient` is a 384->9 linear layer (PyTorch default nonzero weight, zero bias)
and `gate` is a 9->128 linear layer without bias, zero-initialised so the
initial heatmap equals MiDGeom-H.  The new modules are constructed on CPU
inside `torch.random.fork_rng(devices=[])` with a local seed, so the shared H
modules and the data-pipeline RNG stream are untouched.

Training additionally scores A against 24 fixed proper signed-permutation
rotation matrices S_k (identity first).  The competing poses are
Q_k = R S_k with R = rotationmatrix.T (object-to-camera), and the fixed label
0 selects the GT pose.  Every candidate uses the same Frobenius inner product
trace(A^T Q_k) / (3 * tau); no learnable class bias is added and there is no
learnable 24-class classifier.  A itself is not SVD-projected and is never a
solver rotation output.

    L_head = L_main + WEIGHT * L_comp
    L_total = L_main(heatmap) + 0.1 * L_geo + WEIGHT * L_comp

Inference computes only the modulated heatmap and never builds candidates or
runs the cross-entropy.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vitpose import ViTPoseHead

ORIENT_IN_CHANNELS = 384
ORIENT_OUT_CHANNELS = 9
GATE_OUT_CHANNELS = 128
NUM_KEYPOINTS = 11


def rotation_set():
    """24 proper signed-permutation matrices with identity fixed first."""
    eye = torch.eye(3, dtype=torch.float32)
    group = [eye]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1., 1.), repeat=3):
            s = eye[list(perm)] * torch.tensor(signs, dtype=eye.dtype)[:, None]
            if torch.linalg.det(s).item() > 0 and not torch.equal(s, eye):
                group.append(s)
    return torch.stack(group)


def modulate(x, z, orient, gate):
    """FP32 bounded orientation preference and multiplicative channel gain."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        raw = orient(x.float().mean((2, 3))).reshape(-1, 3, 3)
        a = raw * torch.rsqrt(1 + raw.square().sum((1, 2), keepdim=True) / 3)
        gamma = gate(a.flatten(1)).tanh()
        out = z.float() * (1 + gamma[:, :, None, None])
    return out.to(z.dtype), a, gamma


def competition(a, rotationmatrix, rotations, tau=0.15):
    """Fixed-label 24-way orientation preference cross-entropy."""
    with torch.autocast(device_type=a.device.type, enabled=False):
        R = rotationmatrix.float().transpose(-1, -2)
        Q = R[:, None] @ rotations.float()[None]
        logits = torch.einsum("bij,bkij->bk", a.float(), Q) / (3 * tau)
        label = logits.new_zeros((a.shape[0],), dtype=torch.long)
        return F.cross_entropy(logits, label), logits.detach()


class ViTPoseRotationCompetitionHead(ViTPoseHead):
    """Original ViTPose decoder + image-conditioned channel modulation."""

    def __init__(self, in_channels, num_keypoints, mid_channels=128, act='relu',
                 deconv_kernel=2, deconv_bias=True, init='torch',
                 target_key='heatmap', loss_name='mse', loss_tag='hmap',
                 loss_kwargs=None, seed=0, temperature=0.15,
                 rotation_weight=0.05):
        if int(in_channels) != ORIENT_IN_CHANNELS:
            raise ValueError(
                f'RotationCompetition head expects in_channels='
                f'{ORIENT_IN_CHANNELS}, got {in_channels}')
        if int(num_keypoints) != NUM_KEYPOINTS:
            raise ValueError(
                f'RotationCompetition head expects {NUM_KEYPOINTS} keypoints')
        if int(mid_channels) != GATE_OUT_CHANNELS:
            raise ValueError(
                f'RotationCompetition head expects mid_channels='
                f'{GATE_OUT_CHANNELS}, got {mid_channels}')
        if loss_name != 'mse':
            raise ValueError(
                "RotationCompetition head keeps the original 'mse' main loss")
        if loss_kwargs:
            raise ValueError(
                'RotationCompetition head keeps unweighted LossHeatmapMSE '
                '(no point_weights)')
        temp = float(temperature)
        weight = float(rotation_weight)
        if isinstance(temperature, bool) or not math.isfinite(temp) \
                or temp <= 0.0:
            raise ValueError(
                'ROTATION_COMPETITION.TEMPERATURE must be finite and positive')
        if isinstance(rotation_weight, bool) or not math.isfinite(weight) \
                or weight <= 0.0:
            raise ValueError(
                'ROTATION_COMPETITION.WEIGHT must be finite and positive')
        if seed is None:
            seed = 0
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError('RotationCompetition seed must be an integer')

        # Original decoder, normalization, activation, 1x1 Conv and ViTPose
        # init happen here first.
        super(ViTPoseRotationCompetitionHead, self).__init__(
            in_channels, num_keypoints, mid_channels=mid_channels, act=act,
            deconv_kernel=deconv_kernel, deconv_bias=deconv_bias, init=init,
            target_key=target_key, loss_name=loss_name, loss_tag=loss_tag,
            loss_kwargs=None)

        self.temperature = temp
        self.rotation_weight = weight
        # New modules only: CPU construction, local seed, global RNG restored
        # by fork_rng so shared H modules and the data stream are unchanged.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.orient = nn.Linear(
                ORIENT_IN_CHANNELS, ORIENT_OUT_CHANNELS, bias=True,
                device='cpu', dtype=torch.float32)
            self.gate = nn.Linear(
                ORIENT_OUT_CHANNELS, GATE_OUT_CHANNELS, bias=False,
                device='cpu', dtype=torch.float32)
            with torch.no_grad():
                self.orient.bias.zero_()
                self.gate.weight.zero_()
            rotations = rotation_set()
        self.register_buffer('rotations', rotations, persistent=False)
        self.last_loss_terms = None

    def _forward_modulated(self, features):
        if not isinstance(features, (list, tuple)) or len(features) == 0:
            raise ValueError(
                'RotationCompetition head expects features[0] from backbone')
        x = features[0]
        if not torch.is_tensor(x) or x.ndim != 4 \
                or int(x.shape[1]) != ORIENT_IN_CHANNELS:
            raise ValueError(
                'RotationCompetition head expects features[0] '
                f'[B,{ORIENT_IN_CHANNELS},H,W], got '
                f'{tuple(x.shape) if torch.is_tensor(x) else type(x)}')
        # Decode exactly once; never cache graph tensors on the instance.
        z = self.decode_features(features)
        z_mod, a, gamma = modulate(x, z, self.orient, self.gate)
        heatmap = self.head(z_mod)
        return heatmap, a, gamma

    def decode(self, features):
        heatmap, _, _ = self._forward_modulated(features)
        return heatmap

    def forward(self, features, context=None, **targets):
        heatmap, a, gamma = self._forward_modulated(features)
        if not targets:
            return heatmap
        if self.target_key not in targets:
            raise KeyError(
                f'{self.target_key!r} target is missing; a research head '
                'needs a training target from the configured data adapter')
        if 'rotationmatrix' not in targets:
            raise KeyError(
                "rotationmatrix target is missing; ROTATION_COMPETITION needs "
                "targets['rotationmatrix'] from the data adapter")
        if getattr(self.loss, 'uses_teacher', False) \
                or getattr(self.loss, 'uses_keypoints', False) \
                or getattr(self.loss, 'uses_rotation_projection', False):
            raise ValueError(
                'ViTPoseRotationCompetitionHead supports the original MSE '
                'heatmap loss only')

        loss_main = self.loss(heatmap, targets[self.target_key])
        loss_ce, logits = competition(
            a, targets['rotationmatrix'], self.rotations, tau=self.temperature)
        weighted_ce = self.rotation_weight * loss_ce
        loss = loss_main + weighted_ce
        with torch.no_grad():
            top1 = (logits[:, 0] > logits[:, 1:].max(dim=1).values) \
                .float().mean()
            gamma_abs = gamma.detach().abs().mean()
        items = {
            self.loss_tag: loss_main.detach(),
            'rotation_ce': loss_ce.detach(),
            'rotation_weighted': weighted_ce.detach(),
            'rotation_top1': top1,
            'rotation_gamma_abs': gamma_abs,
        }
        self.last_loss_terms = None
        return loss, items


__all__ = [
    'ViTPoseRotationCompetitionHead',
    'rotation_set',
    'modulate',
    'competition',
    'ORIENT_IN_CHANNELS',
    'ORIENT_OUT_CHANNELS',
    'GATE_OUT_CHANNELS',
]
