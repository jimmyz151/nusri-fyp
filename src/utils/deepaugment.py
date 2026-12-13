'''
DeepAugment for SPNv3 (Hendrycks et al.).

This ports the official CAE-based DeepAugment:
  - CAE architecture: DeepAugment/CAE_Model/cae_32x32x32_zero_pad_bin.py
  - weight perturbations: DeepAugment/CAE_distort_imagenet.py
  - weights: DeepAugment/CAE_Weights/model_final.state
    (https://github.com/hendrycks/imagenet-r)

The official script distorts images offline, one image at a time.  Here the CAE
runs on GPU inside the online augmentation pipeline: weights are perturbed
according to resample_scope and resample_prob, and the CAE's internal stochastic
binarization / latent distortions are kept.  This keeps training throughput
practical while preserving the augmentation's mechanism.

Throughput notes:
  - base weights stay resident on the GPU; a per-image perturbation only rewrites
    the 1-2 tensors it samples and the CAE runs functionally on that weight dict.
    The earlier port cloned the whole 21-layer state dict on CPU and called
    `load_state_dict` once per image, which cost as much as the CAE forward.
  - latent distortions are vectorized (one op per channel group instead of up to
    32 scalar CUDA writes per image) and run under bf16 autocast: the result is
    quantized to uint8 right after, so the reduced precision is invisible.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import gelu

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CAE(nn.Module):
    """CAE used by the official DeepAugment implementation.

    Submodules are kept so the official state dict loads unchanged; `forward`
    evaluates the same architecture functionally so a caller can pass a
    per-image weight dict without touching `self` parameters.
    """

    def __init__(self):
        super(CAE, self).__init__()

        # Encoder
        self.e_conv_1 = nn.Sequential(
            nn.ZeroPad2d((1, 2, 1, 2)),
            nn.Conv2d(3, 64, kernel_size=(5, 5), stride=(2, 2)),
            nn.LeakyReLU()
        )
        self.e_conv_2 = nn.Sequential(
            nn.ZeroPad2d((1, 2, 1, 2)),
            nn.Conv2d(64, 128, kernel_size=(5, 5), stride=(2, 2)),
            nn.LeakyReLU()
        )
        self.e_block_1 = nn.Sequential(
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1)),
            nn.LeakyReLU(),
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1)),
        )
        self.e_block_2 = nn.Sequential(
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1)),
            nn.LeakyReLU(),
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1)),
        )
        self.e_block_3 = nn.Sequential(
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1)),
            nn.LeakyReLU(),
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1)),
        )
        self.e_conv_3 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=(5, 5), stride=(1, 1), padding=(2, 2)),
            nn.Tanh()
        )

        # Decoder
        self.d_up_conv_1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1)),
            nn.LeakyReLU(),
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.ConvTranspose2d(64, 128, kernel_size=(2, 2), stride=(2, 2))
        )
        self.d_block_1 = nn.Sequential(
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1)),
            nn.LeakyReLU(),
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1)),
        )
        self.d_block_2 = nn.Sequential(
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1)),
            nn.LeakyReLU(),
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1)),
        )
        self.d_block_3 = nn.Sequential(
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1)),
            nn.LeakyReLU(),
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1)),
        )
        self.d_up_conv_2 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=(3, 3), stride=(1, 1)),
            nn.LeakyReLU(),
            nn.ZeroPad2d((1, 1, 1, 1)),
            nn.ConvTranspose2d(32, 256, kernel_size=(2, 2), stride=(2, 2))
        )
        self.d_up_conv_3 = nn.Sequential(
            nn.Conv2d(256, 16, kernel_size=(3, 3), stride=(1, 1)),
            nn.LeakyReLU(),
            nn.ReflectionPad2d((2, 2, 2, 2)),
            nn.Conv2d(16, 3, kernel_size=(3, 3), stride=(1, 1)),
            nn.Tanh()
        )

    def forward(self, x, weights=None, skip_global_flip=False, option=None,
                shift_only=False):
        if weights is None:
            weights = dict(self.named_parameters())
        latent = _distort_latent(_encode(x, weights), option, skip_global_flip, shift_only)
        return _decode(latent, weights)


def _conv(x, w, name, stride=1, padding=0):
    return F.conv2d(x, w[f'{name}.weight'], w[f'{name}.bias'],
                    stride=stride, padding=padding)


def _res_block(x, w, name):
    y = F.leaky_relu(_conv(F.pad(x, (1, 1, 1, 1)), w, f'{name}.1'))
    y = _conv(F.pad(y, (1, 1, 1, 1)), w, f'{name}.4')
    return y + x


def _encode(x, w):
    ec1 = F.leaky_relu(_conv(F.pad(x, (1, 2, 1, 2)), w, 'e_conv_1.1', stride=2))
    ec2 = F.leaky_relu(_conv(F.pad(ec1, (1, 2, 1, 2)), w, 'e_conv_2.1', stride=2))
    eblock1 = _res_block(ec2, w, 'e_block_1')
    eblock2 = _res_block(eblock1, w, 'e_block_2')
    eblock3 = _res_block(eblock2, w, 'e_block_3')
    return torch.tanh(_conv(eblock3, w, 'e_conv_3.0', padding=2))


def _decode(encoded, w):
    y = encoded * 2.0 - 1
    uc1 = F.leaky_relu(_conv(y, w, 'd_up_conv_1.0'))
    uc1 = F.conv_transpose2d(F.pad(uc1, (1, 1, 1, 1)),
                             w['d_up_conv_1.3.weight'], w['d_up_conv_1.3.bias'],
                             stride=2)
    dblock1 = _res_block(uc1, w, 'd_block_1')
    dblock2 = _res_block(dblock1, w, 'd_block_2')
    dblock3 = _res_block(dblock2, w, 'd_block_3')
    uc2 = F.leaky_relu(_conv(dblock3, w, 'd_up_conv_2.0'))
    uc2 = F.conv_transpose2d(F.pad(uc2, (1, 1, 1, 1)),
                             w['d_up_conv_2.3.weight'], w['d_up_conv_2.3.bias'],
                             stride=2)
    out = F.leaky_relu(_conv(uc2, w, 'd_up_conv_3.0'))
    out = _conv(F.pad(out, (2, 2, 2, 2), mode='reflect'), w, 'd_up_conv_3.3')
    return torch.tanh(out)


def _draw_counts(num_draws, size, device):
    """With-replacement index draws -> per-index counts on `device`."""
    draws = [random.randrange(size) for _ in range(num_draws)]
    return torch.bincount(torch.tensor(draws, dtype=torch.long),
                          minlength=size).to(device)


def _channel_mix_matrix(c, option, device, shift_only=False):
    """3x3 channel-mixing kernels of official options 6/7/8."""
    z = torch.zeros(c, c, 3, 3, device=device, dtype=torch.float32)
    idx = torch.arange(c, device=device)
    # 上游 6、7 从单位核开始，8 从零核开始，每通道只写一个采样位置。
    if option != 8 or not shift_only:
        z[idx, idx, 1, 1] = 1

    if option == 6:
        z = z + (torch.rand_like(z) - 0.5) * 0.2
    elif option == 7:
        sel = torch.rand(c, device=device) < 0.5
        n = int(sel.sum())
        if n:
            z[idx[sel],
              torch.randint(0, c, (n,), device=device),
              torch.randint(0, 3, (n,), device=device),
              torch.randint(0, 3, (n,), device=device)] = 1
    else:
        # 逐通道“粘性”重采样：20% 概率换一次偏移，保留原实现的马尔可夫口径
        sx, sy = np.random.randint(3, size=(2,))
        xs = torch.empty(c, dtype=torch.long)
        ys = torch.empty(c, dtype=torch.long)
        for j in range(c):
            if random.random() < 0.2:
                sx, sy = np.random.randint(3, size=(2,))
            xs[j] = int(sx)
            ys[j] = int(sy)
        z[idx, idx, xs.to(device), ys.to(device)] = 1
    return z


def _distort_latent(ec3, option=None, skip_global_flip=False, shift_only=False):
    """Official latent distortion followed by stochastic binarization."""
    device, dtype = ec3.device, ec3.dtype
    if option is None:
        option = int(np.random.choice(range(9)))
    else:
        option = int(option)
    c = ec3.shape[1]

    if option == 0:
        # 不改潜变量，二值化后再放大
        pass
    elif option == 1:
        mask = (torch.rand(1, 1, ec3.size(2), ec3.size(3),
                           device=device, dtype=dtype) > 0.2).to(dtype)
        ec3 = ec3 * mask
    elif option == 2:
        mask = ((torch.rand(1, 1, ec3.size(2), ec3.size(3),
                            device=device, dtype=dtype) > 0.1).to(dtype) * 2) - 1
        ec3 = ec3 * mask
    elif option == 3:
        num_channels = 10
        # 前 10 通道随机置换、其余保持原序：一个索引 op 完成
        perm = torch.cat([
            torch.randperm(num_channels, device=device),
            torch.arange(num_channels, c, device=device)])
        ec3 = ec3[:, perm]
    elif option in (4, 5):
        dims = [0, 1, 2] if ec3.size(0) == 1 else [1, 2]
        random.shuffle(dims)
        dims = tuple(dims[:2])
        # 整段翻转时张量多一个通道维，官方逐通道 (N,H,W) 的 dims 需要右移
        flip_dims = tuple(d if d == 0 else d + 1 for d in dims)
        ec3 = ec3.clone()
        if option == 4:
            # 5 次有放回抽通道：重复抽中翻两次等价于不翻，用奇偶校验一次翻转
            counts = _draw_counts(5, c, device)
            mask = (counts % 2).bool()
            ec3[:, mask] = torch.flip(ec3[:, mask], dims=flip_dims)
        elif not skip_global_flip:
            # 轴顺序反转不会抵消 flip。两半通道都翻转时会改变目标位置。
            half = c // 2
            ec3[:, :half] = torch.flip(ec3[:, :half], dims=flip_dims)
            ec3[:, half:] = torch.flip(
                ec3[:, half:], dims=tuple(reversed(flip_dims)))
    else:
        ec3 = F.conv2d(ec3, _channel_mix_matrix(c, option, device, shift_only), padding=1)

    # Stochastic binarization
    rand = torch.rand(ec3.shape, device=device, dtype=dtype)
    prob = (1 + ec3) / 2
    eps = torch.where(rand <= prob, 1 - ec3, -ec3 - 1)
    encoded = 0.5 * (ec3 + eps + 1)
    if option == 0:
        encoded = encoded * (
            3 + 2 * np.float32(np.random.uniform()) * (2 * torch.rand_like(encoded)))
    return encoded


# ---------------------------------------------------------------------------
# Official weight perturbation
# ---------------------------------------------------------------------------
WEIGHT_KEYS = [
    'e_conv_1.1.weight', 'e_conv_1.1.bias',
    'e_conv_2.1.weight', 'e_conv_2.1.bias',
    'e_block_1.1.weight', 'e_block_1.1.bias',
    'e_block_1.4.weight', 'e_block_1.4.bias',
    'e_block_2.1.weight', 'e_block_2.1.bias',
    'e_block_2.4.weight', 'e_block_2.4.bias',
    'e_block_3.1.weight', 'e_block_3.1.bias',
    'e_block_3.4.weight', 'e_block_3.4.bias',
    'e_conv_3.0.weight', 'e_conv_3.0.bias',
    'd_up_conv_1.0.weight', 'd_up_conv_1.0.bias',
    'd_up_conv_1.3.weight', 'd_up_conv_1.3.bias',
    'd_block_1.1.weight', 'd_block_1.1.bias',
    'd_block_1.4.weight', 'd_block_1.4.bias',
    'd_block_2.1.weight', 'd_block_2.1.bias',
    'd_block_2.4.weight', 'd_block_2.4.bias',
    'd_block_3.1.weight', 'd_block_3.1.bias',
    'd_block_3.4.weight', 'd_block_3.4.bias',
    'd_up_conv_2.0.weight', 'd_up_conv_2.0.bias',
    'd_up_conv_2.3.weight', 'd_up_conv_2.3.bias',
    'd_up_conv_3.0.weight', 'd_up_conv_3.0.bias',
    'd_up_conv_3.3.weight', 'd_up_conv_3.3.bias',
]

KEY_MAPPING = {}
for _i, _key in enumerate(WEIGHT_KEYS):
    _tpe = 'weight' if _i % 2 == 0 else 'bias'
    KEY_MAPPING[f'{_i // 2}.{_tpe}'] = _key

NUM_LAYERS = len(WEIGHT_KEYS) // 2  # 21
OPTION_LAYER_MAPPING = {
    0: range(11, NUM_LAYERS - 5),
    1: range(8, NUM_LAYERS - 7),
    2: range(8, NUM_LAYERS - 7),
    3: range(10, NUM_LAYERS - 7),
    4: range(8, NUM_LAYERS - 7),
    5: range(8, NUM_LAYERS - 7),
    6: range(8, NUM_LAYERS - 7),
    7: range(8, NUM_LAYERS - 7),
}


def _get_name(i, tpe):
    return KEY_MAPPING[f'{i}.{tpe}']


def perturb_weights(base):
    """Sample one random distortion; return only the tensors it overrides.

    `base` maps parameter names to GPU tensors.  The returned dict is meant to be
    merged over `base`; tensors that are not perturbed are reused as-is instead of
    cloning the whole 21-layer state dict for every image.
    """
    updates = {}
    option = random.randrange(len(OPTION_LAYER_MAPPING))
    layers = list(OPTION_LAYER_MAPPING[option])
    i = random.choice(layers)
    j = random.choice(layers)

    weight_i, bias_i = _get_name(i, 'weight'), _get_name(i, 'bias')
    weight_j, bias_j = _get_name(j, 'weight'), _get_name(j, 'bias')
    device = base[weight_i].device
    # 官方脚本用 weight.size(0) 抽通道，再以同一索引写 bias：conv_transpose
    # 的 weight.size(0) 是输入通道数、bias 是输出通道数，因此 bias 只改前缀。
    out_dims = base[weight_i].shape[0]

    if option == 0:
        for key in (weight_i, bias_i, weight_j, bias_j):
            updates[key] = torch.flip(base[key], (0,))
        if i == j:
            # 抽到同一层时官方会翻转两次（等于不变），dict 合并不能丢掉第一次
            updates[weight_i] = torch.flip(updates[weight_i], (0,))
            updates[bias_i] = torch.flip(updates[bias_i], (0,))
    elif option == 1:
        # 12 次有放回抽通道取反：重复抽中两次等于不取反，用奇偶校验一次完成
        counts = _draw_counts(12, out_dims, device)
        mask = (counts % 2).bool()
        weight = base[weight_i].clone()
        bias = base[bias_i].clone()
        weight[mask] = -weight[mask]
        bias[:out_dims][mask] = -bias[:out_dims][mask]
        updates[weight_i], updates[bias_i] = weight, bias
    elif option == 2:
        counts = _draw_counts(25, out_dims, device)
        mask = counts > 0
        weight = base[weight_i].clone()
        bias = base[bias_i].clone()
        weight[mask] = 0
        bias[:out_dims][mask] = 0
        updates[weight_i], updates[bias_i] = weight, bias
    elif option == 3:
        # -gelu 重复抽中会复合，按每个通道被抽中的次数逐层应用
        counts = _draw_counts(25, out_dims, device)
        weight = base[weight_i].clone()
        bias = base[bias_i].clone()
        for step in range(int(counts.max())):
            mask = counts > step
            weight[mask] = -gelu(weight[mask])
            bias[:out_dims][mask] = -gelu(bias[:out_dims][mask])
        updates[weight_i], updates[bias_i] = weight, bias
    elif option == 4:
        for step, key in enumerate((weight_i, weight_j)):
            u = np.float32(np.random.uniform())
            factor = 1 + 2 * u * (4 * torch.rand_like(base[key]))
            # 抽到同一层时第二次缩放在第一次结果上继续做（与官方顺序一致）
            src = updates[weight_i] if (step == 1 and i == j) else base[key]
            updates[key] = src * factor
    elif option == 5:
        weight = base[weight_i]
        if random.random() < 0.5:
            mask = torch.round(torch.rand_like(weight))
        else:
            mask = torch.round(torch.rand_like(weight)) * 2 - 1
        updates[weight_i] = weight * mask
    elif option == 6:
        k = random.randint(1, 3)
        updates[weight_i] = torch.rot90(base[weight_i], k=k, dims=(2, 3))
    else:
        out_filters = base[weight_i].shape[0]
        draws = [random.randrange(out_filters) for _ in range(out_filters // 5)]
        mask = torch.zeros(out_filters, dtype=torch.bool, device=device)
        mask[torch.tensor(draws, dtype=torch.long, device=device)] = True
        weight = base[weight_i].clone()
        weight[mask] = -weight[mask]
        updates[weight_i] = weight

    return updates


class OnlineDeepAugmentor(nn.Module):
    """Apply the CAE augmentation with per-image gating and weight resampling.

    `prob` gates whether the whole input is augmented at all (the training
    pipeline already passes an explicit per-sample subset, so `prob=1.0` is
    used there).  `resample_scope`/`resample_prob` control the CAE weight
    perturbation: 'batch' redraws once per forward call (v4 semantics),
    'image' redraws per image with probability `resample_prob` — the official
    DeepAugment script uses p=0.05 and otherwise keeps the previous draw,
    while `resample_prob=1.0` keeps the old per-image draw (v5 semantics).
    """

    def __init__(self, weights_path, prob=0.5, device='cuda', input_size=512,
                 resample_prob=1.0, resample_scope='image', skip_global_flip=False,
                 shift_only=False):
        super(OnlineDeepAugmentor, self).__init__()
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(
                f'DeepAugment CAE weights not found: {weights_path}')

        self.prob = float(prob)
        self.skip_global_flip = skip_global_flip
        self.shift_only = shift_only
        self.latent_counts = np.zeros(9, dtype=np.int64)
        self.device = torch.device(device)
        self.input_size = int(input_size) if input_size else 0
        self.resample_prob = 1.0 if resample_prob is None else float(resample_prob)
        if not 0.0 < self.resample_prob <= 1.0:
            raise ValueError('resample_prob must be in (0, 1]')
        self.resample_scope = str(resample_scope).lower()
        if self.resample_scope not in ('image', 'batch'):
            raise ValueError("resample_scope must be 'image' or 'batch'")
        # 未重采样时沿用上一次的扰动结果（官方语义：扰动按时间相关，不逐图独立）
        self._perturbed = None

        state = torch.load(weights_path, map_location='cpu',
                           weights_only=False)
        if 'state_dict' in state and isinstance(state['state_dict'], dict):
            state = state['state_dict']

        self.cae = CAE().to(self.device).eval()
        self.cae.load_state_dict(state)
        for param in self.cae.parameters():
            param.requires_grad_(False)

        # 基权重常驻 GPU：逐图扰动只需重写被选中的 1-2 个张量
        self.base_weights = {k: v.detach().to(self.device).float()
                             for k, v in self.cae.state_dict().items()}
        self.use_amp = self.device.type == 'cuda'

        self.register_buffer(
            'norm_mean', torch.tensor(IMAGENET_MEAN, dtype=torch.float32)
            .view(1, 3, 1, 1).to(self.device))
        self.register_buffer(
            'norm_std', torch.tensor(IMAGENET_STD, dtype=torch.float32)
            .view(1, 3, 1, 1).to(self.device))

    def _redraw(self):
        weights = self.base_weights.copy()
        weights.update(perturb_weights(self.base_weights))
        self._perturbed = weights

    @torch.no_grad()
    def forward(self, images, normalized=True):
        if images.shape[0] == 0 or random.random() >= self.prob:
            return images

        x = images.to(self.device).float()
        if normalized:
            x = x * self.norm_std + self.norm_mean
        x = x.clamp(0.0, 1.0)

        out_size = x.shape[-2:]
        if self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size),
                              mode='bilinear', align_corners=False)

        # 逐图扰动：按 resample_scope/resample_prob 决定何时重采样 CAE 权重扰动。
        # batch：每个 batch 重抽一次（v4 语义）；image：逐图按概率重抽，
        # 未重抽时沿用上一次扰动（官方 p=0.05；prob=1.0 即 v5 的逐图必抽）。
        if self._perturbed is None or self.resample_scope == 'batch':
            self._redraw()

        outs = []
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_amp):
            for i in range(x.size(0)):
                if self.resample_scope == 'image' and \
                        random.random() < self.resample_prob:
                    self._redraw()
                option = int(np.random.choice(range(9)))
                self.latent_counts[option] += 1
                outs.append(self.cae(x[i:i + 1], self._perturbed, option=option,
                                     skip_global_flip=self.skip_global_flip,
                                     shift_only=self.shift_only))
        out = torch.cat(outs, dim=0).float()

        out = F.interpolate(out, size=out_size, mode='bilinear',
                            align_corners=False).clamp(0.0, 1.0)

        if normalized:
            out = (out - self.norm_mean) / self.norm_std
        return out.to(images.dtype)
