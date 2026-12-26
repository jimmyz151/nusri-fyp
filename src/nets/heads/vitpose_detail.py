'''
MiDGeom-Detail heatmap head.

Keeps the original ViTPose decoder (two stride-2 transposed convolutions +
LayerNorm2d + GELU) and adds a high-resolution RGB detail residual before the
final 1x1 heatmap Conv:

  I [B,3,448,448]
    -> DetailEncoder (4x4 stride-4 Conv -> LN2d -> GELU -> depthwise 3x3 ->
       GELU -> pointwise 1x1) -> D [B,32,112,112]
  F [B,128,112,112] -> gate_conv (1x1) -> sigmoid -> A [B,32,112,112]
  D_gated = A * D
  DetailResidual = D_gated - LowPass(D_gated)   # fixed separable 7x7 kernel
  DeltaF = detail_proj(DetailResidual)         # 1x1, zero-initialised
  F_new = F + DeltaF
  H = original_heatmap_head(F_new)

The fixed low-pass kernel is h = [1,2,3,4,3,2,1]/16 and K = outer(h, h), applied
as two depthwise convolutions with reflection padding.  It is applied in FP32
and cast back to the main-path dtype; gradients are preserved everywhere.  The
detail modules are constructed under a saved/restored RNG state so the shared
H modules and the data-sampling RNG stream are not perturbed.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers import LayerNorm2d
from .vitpose import ViTPoseHead

DETAIL_CHANNELS = 32
DETAIL_IMAGE_CHANNELS = 3
DETAIL_KERNEL_1D = (1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0)
DETAIL_KERNEL_DENOM = 16.0
DETAIL_KERNEL_PAD = 3


@contextmanager
def _preserve_global_rng():
    """Restore the global RNG state after constructing/initialising new modules."""
    cpu_state = torch.random.get_rng_state()
    cuda_states = None
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        cuda_states = torch.cuda.get_rng_state_all()
    try:
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _init_kaiming(conv):
    """Convolution feeding a nonlinear block: Kaiming normal fan-in."""
    nn.init.kaiming_normal_(conv.weight, mode='fan_in', nonlinearity='relu')


def _init_xavier(conv):
    """Linear 1x1 projection: variance-preserving Xavier uniform."""
    nn.init.xavier_uniform_(conv.weight)


class DetailEncoder(nn.Module):
    """Lightweight RGB detail branch: [B,3,448,448] -> [B,32,112,112]."""

    def __init__(self, in_channels=DETAIL_IMAGE_CHANNELS,
                 channels=DETAIL_CHANNELS):
        super(DetailEncoder, self).__init__()
        self.in_channels = int(in_channels)
        self.channels = int(channels)
        self.stem = nn.Conv2d(self.in_channels, self.channels, kernel_size=4,
                              stride=4, padding=0, bias=False)
        self.norm = LayerNorm2d(self.channels)
        self.act1 = nn.GELU()
        self.depthwise = nn.Conv2d(self.channels, self.channels, kernel_size=3,
                                   stride=1, padding=1, groups=self.channels,
                                   bias=False)
        self.act2 = nn.GELU()
        self.pointwise = nn.Conv2d(self.channels, self.channels, kernel_size=1,
                                   bias=False)
        _init_kaiming(self.stem)
        _init_kaiming(self.depthwise)
        _init_xavier(self.pointwise)
        # LayerNorm2d uses affine nn.LayerNorm; keep the requested identity init.
        nn.init.ones_(self.norm.norm.weight)
        nn.init.zeros_(self.norm.norm.bias)

    def forward(self, image):
        if image.ndim != 4:
            raise ValueError('detail image must be [B, C, H, W]')
        x = self.stem(image)
        x = self.norm(x)
        x = self.act1(x)
        x = self.depthwise(x)
        x = self.act2(x)
        return self.pointwise(x)


class OverlappingDetailHighPass(nn.Module):
    """Fixed 7x7 separable low-pass high-pass residual (no fixed block grid).

    h = [1,2,3,4,3,2,1]/16, K = outer(h, h).  The low-pass uses horizontal then
    vertical reflection-padded depthwise convolutions.  Forward returns
    ``x - K * x``; internal convolution is FP32 and the output is cast back to
    the input dtype.
    """

    def __init__(self, channels=DETAIL_CHANNELS):
        super(OverlappingDetailHighPass, self).__init__()
        self.channels = int(channels)
        h = torch.tensor(DETAIL_KERNEL_1D, dtype=torch.float32) \
            / DETAIL_KERNEL_DENOM
        k2d = torch.outer(h, h)
        # Fixed, non-trainable buffers.
        self.register_buffer('kernel_1d', h, persistent=True)
        self.register_buffer('kernel_2d', k2d, persistent=True)

    def lowpass(self, x):
        c = int(x.shape[1])
        if c != self.channels:
            raise ValueError(
                f'high-pass expects {self.channels} channels, got {c}')
        if x.shape[-2] <= DETAIL_KERNEL_PAD or x.shape[-1] <= DETAIL_KERNEL_PAD:
            raise ValueError('high-pass input H and W must exceed padding 3')
        original_dtype = x.dtype
        device_type = x.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            xf = x.float()
            h = self.kernel_1d.to(device=xf.device, dtype=torch.float32)
            kh = h.view(1, 1, 1, 7).expand(c, 1, 1, 7).contiguous()
            kv = h.view(1, 1, 7, 1).expand(c, 1, 7, 1).contiguous()
            xh = F.pad(xf, (DETAIL_KERNEL_PAD, DETAIL_KERNEL_PAD, 0, 0),
                       mode='reflect')
            xh = F.conv2d(xh, kh, bias=None, stride=1, padding=0, groups=c)
            xv = F.pad(xh, (0, 0, DETAIL_KERNEL_PAD, DETAIL_KERNEL_PAD),
                       mode='reflect')
            low = F.conv2d(xv, kv, bias=None, stride=1, padding=0, groups=c)
        return low.to(original_dtype)

    def forward(self, x):
        original_dtype = x.dtype
        device_type = x.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            xf = x.float()
            # Recompute low-pass inside the same FP32 block so the subtraction
            # does not round the residual to the main-path dtype twice.
            h = self.kernel_1d.to(device=xf.device, dtype=torch.float32)
            kh = h.view(1, 1, 1, 7).expand(int(xf.shape[1]), 1, 1, 7).contiguous()
            kv = h.view(1, 1, 7, 1).expand(int(xf.shape[1]), 1, 7, 1).contiguous()
            xh = F.pad(xf, (DETAIL_KERNEL_PAD, DETAIL_KERNEL_PAD, 0, 0),
                       mode='reflect')
            xh = F.conv2d(xh, kh, bias=None, stride=1, padding=0,
                          groups=int(xf.shape[1]))
            xv = F.pad(xh, (0, 0, DETAIL_KERNEL_PAD, DETAIL_KERNEL_PAD),
                       mode='reflect')
            low = F.conv2d(xv, kv, bias=None, stride=1, padding=0,
                           groups=int(xf.shape[1]))
            residual = xf - low
        return residual.to(original_dtype)


class ViTPoseDetailHead(ViTPoseHead):
    """Original ViTPose heatmap head + MiDGeom-Detail RGB high-resolution residual."""

    def __init__(self, in_channels, num_keypoints, mid_channels=128, act='relu',
                 deconv_kernel=2, deconv_bias=True, init='torch',
                 target_key='heatmap', loss_name='mse', loss_tag='hmap',
                 loss_kwargs=None, detail_channels=DETAIL_CHANNELS,
                 image_channels=DETAIL_IMAGE_CHANNELS):
        super(ViTPoseDetailHead, self).__init__(
            in_channels, num_keypoints, mid_channels=mid_channels, act=act,
            deconv_kernel=deconv_kernel, deconv_bias=deconv_bias, init=init,
            target_key=target_key, loss_name=loss_name, loss_tag=loss_tag,
            loss_kwargs=loss_kwargs)
        self.mid_channels = int(mid_channels)
        self.detail_channels = int(detail_channels)
        self.image_channels = int(image_channels)
        self._last_detail_stats = None
        # New modules must not perturb the shared H modules or data RNG stream.
        with _preserve_global_rng():
            self.detail_encoder = DetailEncoder(
                in_channels=self.image_channels, channels=self.detail_channels)
            self.gate_conv = nn.Conv2d(self.mid_channels, self.detail_channels,
                                       kernel_size=1, bias=False)
            _init_xavier(self.gate_conv)
            self.highpass = OverlappingDetailHighPass(self.detail_channels)
            self.detail_proj = nn.Conv2d(self.detail_channels, self.mid_channels,
                                         kernel_size=1, bias=False)
            nn.init.zeros_(self.detail_proj.weight)

    @staticmethod
    def _rms(tensor):
        return tensor.detach().float().pow(2).mean().sqrt()

    def _collect_detail_stats(self, detail, gate, residual, delta, feature):
        with torch.no_grad():
            feature_rms = self._rms(detail)
            gate_f = gate.detach().float()
            gate_mean = gate_f.mean()
            gate_std = gate_f.std(unbiased=False)
            highpass_rms = self._rms(residual)
            injection_rms = self._rms(delta)
            decoder_rms = self._rms(feature)
            injection_ratio = injection_rms / torch.clamp_min(decoder_rms, 1e-8)
            weight_norm = self.detail_proj.weight.detach().float().norm()
        return {
            'detail_feature_rms': feature_rms,
            'detail_gate_mean': gate_mean,
            'detail_gate_std': gate_std,
            'detail_highpass_rms': highpass_rms,
            'detail_injection_rms': injection_rms,
            'detail_decoder_rms': decoder_rms,
            'detail_injection_ratio': injection_ratio,
            'detail_projection_weight_norm': weight_norm,
        }

    def _detail_image(self, context):
        if context is None or 'detail_image' not in context:
            raise KeyError(
                'detail heatmap head needs context["detail_image"] from the '
                'shared research context (the augmented, normalized images_a)')
        image = context['detail_image']
        if not torch.is_tensor(image) or image.ndim != 4 \
                or int(image.shape[1]) != self.image_channels:
            raise ValueError(
                'context["detail_image"] must be a tensor '
                f'[B,{self.image_channels},H,W]')
        return image

    def decode(self, features, context=None, collect_stats=False):
        # Original decoder path, unchanged.
        feature = features[0]
        feature = self.act1(self.norm1(self.deconv1(feature)))
        feature = self.act2(self.norm2(self.deconv2(feature)))
        # MiDGeom-Detail residual after the second GELU and before final 1x1.
        image = self._detail_image(context)
        detail = self.detail_encoder(image)
        if detail.shape[0] != feature.shape[0] \
                or detail.shape[-2:] != feature.shape[-2:]:
            raise ValueError(
                f'detail map {tuple(detail.shape)} does not match decoder '
                f'feature {tuple(feature.shape)}')
        gate = torch.sigmoid(self.gate_conv(feature))
        detail_gated = gate * detail
        residual = self.highpass(detail_gated)
        residual = residual.to(dtype=feature.dtype)
        delta = self.detail_proj(residual)
        fused = feature + delta
        heatmap = self.head(fused)
        if collect_stats:
            self._last_detail_stats = self._collect_detail_stats(
                detail, gate, residual, delta, feature)
        else:
            self._last_detail_stats = None
        return heatmap

    def forward(self, features, context=None, **targets):
        heatmap = self.decode(features, context=context,
                              collect_stats=bool(targets) and self.training)
        if not targets:
            return heatmap
        if self.target_key not in targets:
            raise KeyError(
                f'{self.target_key!r} target is missing; a research head '
                'needs a training target from the configured data adapter')
        # Detail head is only enabled with the original MSE heatmap loss.
        if not (getattr(self.loss, 'uses_teacher', False)
                or getattr(self.loss, 'uses_keypoints', False)
                or getattr(self.loss, 'uses_rotation_projection', False)):
            loss = self.loss(heatmap, targets[self.target_key])
        else:
            raise ValueError(
                'ViTPoseDetailHead supports the original MSE heatmap loss only')
        loss_item = {self.loss_tag: loss.detach()}
        for key, value in getattr(self.loss, 'last_components', {}).items():
            loss_item[key] = value.detach() if torch.is_tensor(value) else value
        if self._last_detail_stats is not None:
            for key, value in self._last_detail_stats.items():
                loss_item[key] = value.detach()
            self._last_detail_stats = None
        self.last_loss_terms = getattr(self.loss, 'last_terms', None)
        return loss, loss_item
