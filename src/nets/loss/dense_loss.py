"""Dense P surface-fragment loss.

Default objective: ``L = L_fg + L_frag + L_xyz`` with per-sample masked means,
then a batch mean.  Channel layout matches ``utils.dense_pnp``:
``[fg(1), frag_logits(F), offsets(F*3)]``.

* ``L_fg``: BCEWithLogits on every valid pixel (foreground + background).
* ``L_frag``: cross-entropy on valid foreground pixels only.
* ``L_xyz``: SmoothL1(beta=1) on the 3 local offsets of the GT fragment only,
  averaged over valid foreground pixels and xyz components.

Each per-sample loss is a masked mean over its valid pixels/components.  A
sample with no foreground contributes a graph-connected zero to L_frag and
L_xyz; a sample with no valid pixels contributes graph-connected zeros to all
three.  Empty-sample ratios and whole-batch emptiness are reported through
``last_components`` and enforced by the dense head/trainer.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseSurfaceLoss(nn.Module):
    def __init__(self, num_fragments=64, beta=1.0):
        super(DenseSurfaceLoss, self).__init__()
        self.num_fragments = int(num_fragments)
        if self.num_fragments < 1:
            raise ValueError('num_fragments must be positive')
        self.beta = float(beta)
        if self.beta <= 0.0:
            raise ValueError('SmoothL1 beta must be positive')
        self.last_components = {}

    def forward(self, pred, valid, fg, frag, xyz):
        if pred.ndim != 4:
            raise ValueError(f'pred must be [B,C,H,W], got {tuple(pred.shape)}')
        batch, channels, height, width = pred.shape
        n_frag = self.num_fragments
        if channels != 1 + 4 * n_frag:
            raise ValueError(
                f'pred channels must be 1+4F={1 + 4 * n_frag}, got {channels}')
        if valid.shape != (batch, height, width) or \
                fg.shape != (batch, height, width) or \
                frag.shape != (batch, height, width):
            raise ValueError('dense valid/fg/frag target shapes do not match pred')
        if xyz.shape != (batch, 3, height, width):
            raise ValueError('dense_xyz target must be [B,3,H,W]')

        valid_b = valid.to(dtype=torch.bool)
        fg_b = fg.to(dtype=torch.bool) & valid_b
        frag_long = frag.to(dtype=torch.long)
        if frag_long.numel() and (frag_long.min() < 0 or
                                  frag_long.max() >= n_frag):
            raise ValueError(
                f'dense_frag labels must be in [0,{n_frag - 1}]')

        pred_f = pred.float()
        fg_logit = pred_f[:, 0]                                  # [B,H,W]
        frag_logits = pred_f[:, 1:1 + n_frag]                    # [B,F,H,W]
        offsets = pred_f[:, 1 + n_frag:].reshape(batch, n_frag, 3, height, width)
        xyz_f = xyz.float()

        fg_losses = []
        frag_losses = []
        xyz_losses = []
        valid_counts = 0
        fg_counts = 0
        empty_valid_samples = 0
        empty_fg_samples = 0
        for b in range(batch):
            vm = valid_b[b]
            fm = fg_b[b]
            n_valid = int(vm.sum().item())
            n_fg = int(fm.sum().item())
            valid_counts += n_valid
            fg_counts += n_fg
            if n_valid == 0:
                empty_valid_samples += 1
            if n_fg == 0:
                empty_fg_samples += 1

            vm_f = vm.to(dtype=pred_f.dtype)
            fm_f = fm.to(dtype=pred_f.dtype)

            bce = F.binary_cross_entropy_with_logits(
                fg_logit[b], fm_f, reduction='none')
            loss_fg = (bce * vm_f).sum() / float(max(n_valid, 1))

            ce = F.cross_entropy(
                frag_logits[b:b + 1], frag_long[b:b + 1],
                reduction='none')[0]
            loss_frag = (ce * fm_f).sum() / float(max(n_fg, 1))

            # Select the 3 offset channels belonging to the GT fragment.
            o = offsets[b].permute(1, 2, 3, 0).contiguous()  # [3,H,W,F]
            index = frag_long[b].view(1, height, width, 1).expand(3, height, width, 1)
            selected = torch.gather(o, -1, index).squeeze(-1)  # [3,H,W]
            smooth = F.smooth_l1_loss(
                selected, xyz_f[b], reduction='none', beta=self.beta)
            loss_xyz = (smooth * fm_f.unsqueeze(0)).sum() / float(max(n_fg * 3, 1))

            fg_losses.append(loss_fg)
            frag_losses.append(loss_frag)
            xyz_losses.append(loss_xyz)

        loss_fg_batch = torch.stack(fg_losses).mean()
        loss_frag_batch = torch.stack(frag_losses).mean()
        loss_xyz_batch = torch.stack(xyz_losses).mean()
        total = loss_fg_batch + loss_frag_batch + loss_xyz_batch

        self.last_components = {
            'dense': total.detach(),
            'dense_fg': loss_fg_batch.detach(),
            'dense_frag': loss_frag_batch.detach(),
            'dense_xyz': loss_xyz_batch.detach(),
            'loss': total.detach(),
            'loss_fg': loss_fg_batch.detach(),
            'loss_frag': loss_frag_batch.detach(),
            'loss_xyz': loss_xyz_batch.detach(),
            'sample_count': int(batch),
            'valid_counts': int(valid_counts),
            'fg_counts': int(fg_counts),
            'xyz_valid_counts': int(fg_counts * 3),
            'empty_valid_samples': int(empty_valid_samples),
            'empty_fg_samples': int(empty_fg_samples),
            'batch_all_empty_valid': bool(valid_counts == 0),
            'batch_all_empty_fg': bool(fg_counts == 0),
        }
        return total
