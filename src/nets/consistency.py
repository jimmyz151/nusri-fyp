"""Surface-guided cross-lighting feature consistency (research only).

View A is the normal augmented training crop.  View B keeps View A's geometry
and label and only changes illumination: I_B = clip(g * I_A ** gamma, 0, 1),
sampled per sample with its own RNG.  The loss pulls the 28x28x384 backbone
features at the same spatial patches together, optionally sampling the points
uniformly or equally across the six Legrand body surfaces.

Inference never calls this module: the guided run keeps the single heatmap
head, 11 points, UDP/DARK and plain EPnP; only training pays the second
backbone forward.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _allocate_quotas(counts_row, num_points):
    """Spread `num_points` evenly over active surfaces, redistributing surplus.

    A small surface that cannot fill its share releases its remainder to the
    other active surfaces; when fewer than `num_points` valid tokens exist
    every token is used.
    """
    counts = [int(v) for v in counts_row]
    quotas = [0] * 6
    remaining = min(int(num_points), sum(counts))
    active = [i for i, c in enumerate(counts) if c > 0]
    while remaining > 0 and active:
        share = remaining // len(active)
        if share == 0:
            progressed = False
            for i in active[:remaining]:
                if quotas[i] < counts[i]:
                    quotas[i] += 1
                    remaining -= 1
                    progressed = True
                    if remaining == 0:
                        break
            active = [i for i in active if quotas[i] < counts[i]]
            if not progressed:
                break
            continue
        added = 0
        for i in active:
            take = min(share, counts[i] - quotas[i])
            quotas[i] += take
            remaining -= take
            added += take
        if added == 0:
            break
        active = [i for i in active if quotas[i] < counts[i]]
    return quotas


class ConsistencyLoss(nn.Module):
    """Compute the cross-view feature cosine loss and monitoring scalars."""

    def __init__(self, cfg):
        super().__init__()
        c = cfg.CONSISTENCY
        self.sample_mode = str(c.SAMPLE)
        self.feature_name = str(c.FEATURE)
        self.num_points = int(c.NUM_POINTS)
        self.weight = float(c.WEIGHT)
        self.surface_balanced = bool(c.SURFACE_BALANCED)
        self.gamma_min = float(c.GAMMA_MIN)
        self.gamma_max = float(c.GAMMA_MAX)
        self.gain_min = float(c.GAIN_MIN)
        self.gain_max = float(c.GAIN_MAX)
        self.eps = float(c.EPS)
        seed = int(cfg.SEED) if cfg.SEED is not None else 0
        self._seed = seed
        # Kept out of state_dict: only affects training randomness.
        self._generators = {}
        self._sample_gen = torch.Generator(device='cpu')
        self._sample_gen.manual_seed(self._seed + 7717)

    def _generators_for(self, device):
        key = str(device)
        gen = self._generators.get(key)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self._seed + 1103)
            self._generators[key] = gen
        return gen

    def lighting_view(self, images):
        """Build View B from ImageNet-normalized View A on the same device."""
        view_gen = self._generators_for(images.device)
        with torch.no_grad():
            x = images.float()
            mean = torch.tensor(IMAGENET_MEAN, device=x.device,
                                dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD, device=x.device,
                               dtype=torch.float32).view(1, 3, 1, 1)
            x01 = (x * std + mean).clamp(0.0, 1.0)
            shape = (x.shape[0], 1, 1, 1)
            gamma = torch.rand(shape, device=x.device, dtype=torch.float32,
                               generator=view_gen)
            gain = torch.rand(shape, device=x.device, dtype=torch.float32,
                              generator=view_gen)
            gamma = self.gamma_min + gamma * (self.gamma_max - self.gamma_min)
            gain = self.gain_min + gain * (self.gain_max - self.gain_min)
            out = torch.clamp(gain * torch.pow(x01, gamma), 0.0, 1.0)
            return ((out - mean) / std).detach()

    def _sample(self, tokens, device):
        """Pick up to NUM_POINTS tokens per sample and return flat indices.

        Sampling runs on CPU (a few dozen KB per batch) with its own RNG, so it
        never adds per-sample CUDA synchronizations or consumes augmentation
        randomness.  Only the selected indices are moved to the feature device.
        """
        b, h, w = tokens.shape
        flat = tokens.detach().to('cpu').reshape(b, h * w).long()
        counts = torch.stack([(flat == c).sum(dim=1) for c in range(1, 7)],
                             dim=1).to(torch.long)
        ar = torch.arange(b)
        gen = self._sample_gen

        if self.sample_mode == 'surface':
            quota_rows = [
                _allocate_quotas(counts[i].tolist(), self.num_points)
                for i in range(b)
            ]
            quotas = torch.tensor(quota_rows, dtype=torch.long)
            sel_b, sel_pos, sel_surf = [], [], []
            max_q = int(quotas.max().item()) if b else 0
            rank = torch.arange(max_q).view(1, -1)
            for ci in range(6):
                q_c = quotas[:, ci]
                if int(q_c.max().item()) == 0:
                    continue
                keys = torch.rand(b, h * w, dtype=torch.float32, generator=gen)
                keys = keys.masked_fill(flat != (ci + 1), -1.0)
                vals, idx = keys.topk(max_q, dim=1)
                keep = (rank < q_c[:, None]) & (vals >= 0.0)
                sel_b.append(ar[:, None].expand(b, max_q)[keep])
                sel_pos.append(idx[keep])
                sel_surf.append(torch.full((int(keep.sum().item()),),
                                           ci + 1, dtype=torch.long))
            if sel_b:
                sel_b = torch.cat(sel_b)
                sel_pos = torch.cat(sel_pos)
                sel_surf = torch.cat(sel_surf)
            else:
                sel_b = torch.empty(0, dtype=torch.long)
                sel_pos = torch.empty(0, dtype=torch.long)
                sel_surf = torch.empty(0, dtype=torch.long)
        else:
            k = min(self.num_points, h * w)
            keys = torch.rand(b, h * w, dtype=torch.float32, generator=gen)
            keys = keys.masked_fill(flat == 0, -1.0)
            vals, idx = keys.topk(k, dim=1)
            keep = vals >= 0.0
            sel_b = ar[:, None].expand(b, k)[keep]
            sel_pos = idx[keep]
            sel_surf = flat.gather(1, idx)[keep]

        sampled = torch.zeros(b, 6, dtype=torch.float32)
        if sel_b.numel():
            sampled = sampled.index_put(
                (sel_b, sel_surf - 1),
                torch.ones_like(sel_b, dtype=torch.float32), accumulate=True)

        valid_faces = (counts > 0).sum(dim=1).float()
        valid_tokens = counts.sum(dim=1).float()
        sampled_tokens = torch.zeros(
            b, dtype=torch.float32).index_add_(
                0, sel_b, torch.ones_like(sel_b, dtype=torch.float32))
        empty_ratio = (valid_tokens == 0).float().mean()

        stats = {
            'cons_valid_faces': float(valid_faces.mean()),
            'cons_valid_tokens': float(valid_tokens.mean()),
            'cons_sampled_tokens': float(sampled_tokens.mean()),
            'cons_empty_ratio': float(empty_ratio),
        }
        counts_f = counts.float().mean(dim=0)
        sampled_f = sampled.mean(dim=0)
        for i in range(6):
            stats[f'cons_valid_f{i + 1}'] = float(counts_f[i])
            stats[f'cons_sampled_f{i + 1}'] = float(sampled_f[i])
        return (sel_b.to(device), sel_pos.to(device), sel_surf.to(device),
                stats)

    def forward(self, feat_a, feat_b, tokens):
        """feat_a / feat_b: [B, C, H, W] (before the heatmap head)."""
        if feat_a.ndim != 4 or feat_b.ndim != 4:
            raise ValueError('consistency features must be [B, C, H, W]')
        if feat_a.shape != feat_b.shape:
            raise ValueError('View A and View B features must have the same shape')
        if tokens.ndim != 3:
            raise ValueError('surface tokens must be [B, H, W]')
        b, c, h, w = feat_a.shape
        tokens = tokens.to(feat_a.device).reshape(b, h, w)
        sel_b, sel_pos, sel_surf, stats = self._sample(tokens, feat_a.device)

        if sel_b.numel() == 0:
            zero = (feat_a.sum() + feat_b.sum()) * 0.0
            for key in list(stats):
                stats[key] = 0.0
            stats['cons_feat_cos'] = 0.0
            stats['cons_feat_norm_a'] = 0.0
            stats['cons_feat_norm_b'] = 0.0
            return zero, stats

        fa = feat_a.permute(0, 2, 3, 1).reshape(b, h * w, c)
        fb = feat_b.permute(0, 2, 3, 1).reshape(b, h * w, c)
        fa = fa[sel_b, sel_pos].float()
        fb = fb[sel_b, sel_pos].float()
        norm_a = torch.linalg.vector_norm(fa, dim=1)
        norm_b = torch.linalg.vector_norm(fb, dim=1)
        fa_n = F.normalize(fa, p=2, dim=1, eps=self.eps)
        fb_n = F.normalize(fb, p=2, dim=1, eps=self.eps)
        point_loss = 1.0 - (fa_n * fb_n).sum(dim=1)

        if self.surface_balanced:
            group_key = sel_b * 7 + (sel_surf - 1)
            n_groups = b * 7
            ones = torch.ones_like(point_loss)
            g_sum = torch.zeros(n_groups, device=feat_a.device,
                                dtype=torch.float32).index_add_(0, group_key,
                                                                point_loss)
            g_cnt = torch.zeros(n_groups, device=feat_a.device,
                                dtype=torch.float32).index_add_(0, group_key,
                                                                ones)
            valid_g = g_cnt > 0
            g_mean = torch.where(valid_g, g_sum / g_cnt.clamp(min=1.0),
                                 torch.zeros_like(g_sum))
            # One mean per (sample, surface), then equal weight per surface.
            group_sample = torch.arange(
                n_groups, device=feat_a.device, dtype=torch.long) // 7
            s_sum = torch.zeros(b, device=feat_a.device,
                                dtype=torch.float32).index_add_(
                                    0, group_sample[valid_g], g_mean[valid_g])
            s_cnt = torch.zeros(b, device=feat_a.device,
                                dtype=torch.float32).index_add_(
                                    0, group_sample[valid_g],
                                    torch.ones_like(g_mean[valid_g]))
            valid_s = s_cnt > 0
            loss = (s_sum[valid_s] / s_cnt[valid_s]).mean()
        else:
            ones = torch.ones_like(point_loss)
            s_sum = torch.zeros(b, device=feat_a.device,
                                dtype=torch.float32).index_add_(0, sel_b,
                                                                point_loss)
            s_cnt = torch.zeros(b, device=feat_a.device,
                                dtype=torch.float32).index_add_(0, sel_b, ones)
            valid_s = s_cnt > 0
            loss = (s_sum[valid_s] / s_cnt[valid_s]).mean()

        # One device-to-host copy for the three GPU feature scalars.
        feat_stats = torch.stack([
            1.0 - point_loss.mean(), norm_a.mean(), norm_b.mean(),
        ]).detach().cpu().tolist()
        stats['cons_feat_cos'] = float(feat_stats[0])
        stats['cons_feat_norm_a'] = float(feat_stats[1])
        stats['cons_feat_norm_b'] = float(feat_stats[2])
        return loss, stats
