'''
Fourier Amplitude Mix (MiDGeom-FourierMix, training only).

For a selected source crop x_i and a donor crop x_j from the same training
batch:

    F_i = FFT(x_i), F_j = FFT(x_j)
    A_mix = (1 - lam) * |F_i| + lam * |F_j|
    F_mix = A_mix * exp(j * angle(F_i))
    x_mix = Real(IFFT(F_mix))

Each image is selected independently with probability ``prob`` and
``lam ~ Uniform(lambda_min, lambda_max)``.  The source image phase and all
targets (keypoints, bbox/RoI, surface mask, heatmap/direction labels) stay
with the source image.

The sampling stream is per-image and salted independently from RC_mix, the
pixel-worker augmentations, DeepAugment/style gates and the style/DeepAugment
global RNGs, so enabling this operation does not change the original
augmentation draws.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
import torch

# Independent stream salt for Fourier Amplitude Mix ("FUMX").
FOURIER_MIX_STREAM_SALT = 0x46554D58


def fourier_mix_seed(seed, batch_idx, index):
    """Deterministic per-image seed on a stream separate from RC_mix."""
    return (int(seed) * 1000003 + FOURIER_MIX_STREAM_SALT
            + int(batch_idx) * 4096 + int(index)) % (2 ** 31)


def sample_fourier_mix_plan(num_images, batch_idx, seed, prob=0.5,
                            lambda_min=0.0, lambda_max=0.5):
    """Sample per-image activation, donor index and amplitude weight.

    Uses a local ``np.random.RandomState`` per image and never touches the
    global ``random`` / ``numpy`` / ``torch`` RNG state.  A donor is always
    another image of the same batch (``0 <= donor < num_images`` and
    ``donor != source``); batches with fewer than two images are left intact.
    """
    n = int(num_images)
    flags = [False] * n
    donors = [-1] * n
    lambdas = [0.0] * n
    if n <= 1:
        return flags, donors, lambdas

    p = float(prob)
    lo = float(lambda_min)
    hi = float(lambda_max)
    for i in range(n):
        rng = np.random.RandomState(fourier_mix_seed(seed, batch_idx, i))
        if float(rng.rand()) >= p:
            continue
        lam = float(rng.uniform(lo, hi))
        donor = int(rng.randint(0, n - 1))
        if donor >= i:
            donor += 1
        flags[i] = True
        donors[i] = donor
        lambdas[i] = lam
    return flags, donors, lambdas


def apply_fourier_amplitude_mix(images, flags, donors, lambdas):
    """Apply Fourier Amplitude Mix to ``images`` (NCHW).

    Source and donor are both read from the input batch before any write, so
    two selected images that pick each other are not applied sequentially.
    Unselected images are returned unchanged.  ``uint8`` input is rounded and
    clamped to ``[0, 255]`` after the real IFFT; floating input keeps its dtype
    and is not clamped.
    """
    if images.ndim != 4 or int(images.shape[1]) != 3:
        raise ValueError('Fourier Amplitude Mix expects NCHW images with 3 channels')
    n = int(images.shape[0])
    if len(flags) != n or len(donors) != n or len(lambdas) != n:
        raise ValueError('Fourier Amplitude Mix plan length must equal batch size')

    idx = []
    donor_idx = []
    lam_values = []
    for i, active in enumerate(flags):
        if not bool(active):
            continue
        donor = int(donors[i])
        if donor < 0 or donor >= n or donor == i:
            raise ValueError(
                f'Fourier Amplitude Mix donor {donor} for image {i} must be '
                'another image in the same batch')
        lam = float(lambdas[i])
        idx.append(i)
        donor_idx.append(donor)
        lam_values.append(lam)

    if not idx:
        return images

    out = images.clone()
    src = images[idx].float()
    donor = images[donor_idx].float()
    lam = torch.as_tensor(
        lam_values, device=images.device, dtype=torch.float32
    ).view(-1, 1, 1, 1)

    F_i = torch.fft.fft2(src, dim=(-2, -1))
    F_j = torch.fft.fft2(donor, dim=(-2, -1))
    amp_mix = (1.0 - lam) * torch.abs(F_i) + lam * torch.abs(F_j)
    phase = torch.angle(F_i)
    F_mix = torch.polar(amp_mix, phase)
    x_mix = torch.fft.ifft2(F_mix, dim=(-2, -1)).real

    if images.dtype == torch.uint8:
        x_mix = x_mix.clamp_(0.0, 255.0).round_().to(torch.uint8)
    else:
        x_mix = x_mix.to(images.dtype)
    out[idx] = x_mix
    return out
