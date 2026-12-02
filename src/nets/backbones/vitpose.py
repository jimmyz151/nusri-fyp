'''
ViT-B/16 backbone for SPNv3-B (ViTPose-style pose head input).

The backbone outputs a single 1/16-resolution feature map.  The heatmap head
(``heads/vitpose.py``) upsamples it twice to 1/4 resolution.

Supported weight backends:
  - ``timm``         : DeiT III / ViT-B/16 checkpoints (paper recipe)
  - ``torchvision``  : vit_b_16 IMAGENET1K_V1
Both can load either a pretrained tag (downloaded at runtime) or a local
checkpoint file.  Local files are preferred so that training does not depend
on network access.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _resolve_path(root, path):
    if not path or not isinstance(path, str):
        return path
    return path if os.path.isabs(path) else os.path.join(root, path)


def _extract_state_dict(obj):
    """Unwrap common checkpoint containers and strip DataParallel prefixes."""
    if isinstance(obj, dict):
        for key in ('model', 'state_dict', 'model_state_dict'):
            value = obj.get(key)
            if isinstance(value, dict):
                obj = value
                break

    state = {}
    for key, value in obj.items():
        if key.startswith('module.'):
            key = key[len('module.'):]
        # Official DeiT III checkpoints use gamma_1/gamma_2; timm's
        # VisionTransformer exposes them as ls1.gamma/ls2.gamma.
        key = key.replace('.gamma_1', '.ls1.gamma') \
                   .replace('.gamma_2', '.ls2.gamma')
        state[key] = value
    return state


def _load_local_weights(model, path, tag='backbone'):
    state = _extract_state_dict(torch.load(path, map_location='cpu',
                                          weights_only=False))
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Classification heads are intentionally absent when num_classes=0.
    missing = [k for k in missing if not k.startswith('head.')]
    unexpected = [k for k in unexpected if not k.startswith('head.')]
    if missing:
        raise RuntimeError(
            f'{tag}: missing keys when loading {path}: {missing[:8]}')
    if unexpected:
        logger.warning(f'   - {tag}: ignored unexpected keys: {unexpected[:8]}')
    logger.info(f'   - {tag} weights loaded from {path}')


class ViTPoseBackbone(nn.Module):
    """ViT-B/16 encoder returning a single 1/16 feature map."""

    def __init__(self, cfg, scaled_parameters):
        super(ViTPoseBackbone, self).__init__()

        backend = cfg.MODEL.BACKBONE.VIT_BACKEND
        pretrained = cfg.MODEL.BACKBONE.PRETRAINED
        pretrained_path = _resolve_path(cfg.ROOT, pretrained) \
            if isinstance(pretrained, str) else pretrained

        if isinstance(pretrained, str) and pretrained and \
                pretrained != 'imagenet' and not os.path.isfile(pretrained_path) and \
                ('/' in pretrained or pretrained.endswith(('.pth', '.pt', '.bin'))):
            raise FileNotFoundError(
                f'ViT pretrained checkpoint not found: {pretrained_path}')

        if backend == 'timm':
            import timm

            model_name = cfg.MODEL.BACKBONE.VIT_MODEL_NAME or \
                'deit3_base_patch16_224'

            if pretrained_path and os.path.isfile(pretrained_path):
                model = timm.create_model(model_name, pretrained=False,
                                          num_classes=0,
                                          dynamic_img_size=True)
                _load_local_weights(model, pretrained_path, tag='ViT-B/16')
            elif pretrained:
                tag = None if pretrained == 'imagenet' else pretrained
                model = timm.create_model(tag or model_name, pretrained=True,
                                          num_classes=0,
                                          dynamic_img_size=True)
                logger.info(f'   - ViT-B/16 timm weights: {tag or model_name}')
            else:
                model = timm.create_model(model_name, pretrained=False,
                                          num_classes=0,
                                          dynamic_img_size=True)

            self.model = model
            self.embed_dim = int(model.embed_dim)

        elif backend == 'torchvision':
            from torchvision.models import vit_b_16

            if pretrained_path and os.path.isfile(pretrained_path):
                model = vit_b_16(weights=None)
                _load_local_weights(model, pretrained_path, tag='ViT-B/16')
            elif pretrained:
                from torchvision.models import ViT_B_16_Weights
                model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
                logger.info('   - ViT-B/16 torchvision IMAGENET1K_V1 weights')
            else:
                model = vit_b_16(weights=None)

            # Keep only the encoder; the SPNv3 head predicts heatmaps.
            model.heads = nn.Identity()
            self.model = model
            self.embed_dim = int(model.hidden_dim)

        else:
            raise ValueError(
                f'Unsupported VIT_BACKEND: {backend} '
                '(expected timm or torchvision)')

        self.grid_size = 224 // 16   # pretrained positional grid
        self.out_channels = [self.embed_dim]
        self.out_strides = [16]
        self.head_in_channels = self.embed_dim

    def _forward_timm(self, x):
        feat = self.model.forward_features(x)
        if feat.ndim == 4:
            return feat

        # forward_features returns [B, N(+1), C]; drop the class token.
        if feat.shape[1] == (x.shape[-2] // 16) * (x.shape[-1] // 16) + 1:
            feat = feat[:, 1:]
        b, n, c = feat.shape
        h = int(round(n ** 0.5))
        w = n // h
        return feat.transpose(1, 2).reshape(b, c, h, w)

    def _forward_torchvision(self, x):
        b, _, h_in, w_in = x.shape
        h, w = h_in // 16, w_in // 16

        tokens = self.model.conv_proj(x).flatten(2).transpose(1, 2)

        pos = self.model.encoder.pos_embedding
        cls_pos, grid_pos = pos[:, :1], pos[:, 1:]
        grid_pos = grid_pos.reshape(1, self.grid_size, self.grid_size, -1)
        grid_pos = grid_pos.permute(0, 3, 1, 2)
        grid_pos = F.interpolate(grid_pos, size=(h, w), mode='bicubic',
                                 align_corners=False)
        pos = torch.cat([cls_pos, grid_pos.flatten(2).transpose(1, 2)], dim=1)
        pos = pos.to(dtype=tokens.dtype)

        tokens = torch.cat(
            [self.model.class_token.expand(b, -1, -1), tokens], dim=1) + pos
        tokens = self.model.encoder.dropout(tokens)
        tokens = self.model.encoder.layers(tokens)
        tokens = self.model.encoder.ln(tokens)
        return tokens[:, 1:].transpose(1, 2).reshape(b, self.embed_dim, h, w)

    def forward(self, x):
        if hasattr(self.model, 'forward_features') and \
                hasattr(self.model, 'patch_embed'):
            feat = self._forward_timm(x)
        else:
            feat = self._forward_torchvision(x)

        return [feat]
