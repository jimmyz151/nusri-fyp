'''
ViT-S/16 and ViT-B/16 backbones for SPNv3.

The backbone outputs a single 1/16-resolution feature map.  The heatmap head
(``heads/vitpose.py``) upsamples it twice to 1/4 resolution.

Supported weight backends:
  - ``timm``         : DeiT III / ViT-S or ViT-B checkpoints
  - ``torchvision``  : vit_b_16 IMAGENET1K_V1
Small training pins one local checkpoint (``.pth`` or ``.safetensors``) and
verifies its SHA-256 before loading. Base also supports pretrained tags.
Evaluation loads a full fine-tuned state dict separately.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import hashlib
import os
import logging
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers.cad_feedback import (
    CAD_FEEDBACK_AFTER_BLOCK,
    CadGeometryFeedback,
)

logger = logging.getLogger(__name__)

# Pinned DeiT III Small 22K->1K sources. Keyed by file extension.
#   .safetensors: timm/deit3_small_patch16_224.fb_in22k_ft_in1k/model.safetensors
#   .pth        : server copy of the same weights, used by the main config.
SMALL_SHA256 = {
    '.safetensors': 'cc3c9d42e1c3ede9731d1c0f3fcc5e3523322e2243e29e2cfe7519673e40c68a',
    '.pth': '7936e7042985f488f71bc6ba469ce740886783ba13ca674fef5013786a14584f',
}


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


def _pos_embed_no_antialias(self, x):
    """timm ``_pos_embed`` with bicubic resize and ``antialias=False``."""
    from timm.layers.pos_embed import resample_abs_pos_embed

    to_cat = []
    if self.cls_token is not None:
        to_cat.append(self.cls_token.expand(x.shape[0], -1, -1))
    if self.reg_token is not None:
        to_cat.append(self.reg_token.expand(x.shape[0], -1, -1))

    if self.pos_embed is None:
        return torch.cat(to_cat + [x.view(x.shape[0], -1, x.shape[-1])], dim=1)

    if self.dynamic_img_size:
        b, h, w, _c = x.shape
        prev_grid_size = self.patch_embed.grid_size
        pos_embed = resample_abs_pos_embed(
            self.pos_embed,
            new_size=(h, w),
            old_size=prev_grid_size,
            num_prefix_tokens=0 if self.no_embed_class else self.num_prefix_tokens,
            antialias=False,
        )
        x = x.view(b, -1, _c)
    else:
        pos_embed = self.pos_embed

    if self.no_embed_class:
        x = x + pos_embed
        if to_cat:
            x = torch.cat(to_cat + [x], dim=1)
    else:
        if to_cat:
            x = torch.cat(to_cat + [x], dim=1)
        x = x + pos_embed

    return self.pos_drop(x)


def _load_local_weights(model, path, tag='backbone', expected_hash=None):
    if expected_hash:
        digest = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected_hash:
            raise ValueError(f'{tag}: unexpected pretrained SHA256 {digest.hexdigest()} for {path}')
        logger.info('   - Pretrained SHA256: %s', expected_hash)
    if path.endswith('.safetensors'):
        from safetensors.torch import load_file
        state = _extract_state_dict(load_file(path, device='cpu'))
    else:
        state = _extract_state_dict(torch.load(path, map_location='cpu',
                                              weights_only=False))
    if expected_hash:
        # 仅去掉 ImageNet 分类器。位置表、LayerScale 等必须逐键匹配。
        state = {k: v for k, v in state.items() if not k.startswith('head.')}
        model.load_state_dict(state, strict=True)
        logger.info('   - %s weights loaded from %s', tag, path)
        return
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


def _verify_small(model):
    # 仅凭输出通道无法区分 DeiT、DeiT III 和自定义 ViT。
    if not (model.embed_dim == 384 and tuple(model.patch_embed.patch_size) == (16, 16)
            and len(model.blocks) == 12 and model.num_prefix_tokens == 1
            and model.no_embed_class and tuple(model.pos_embed.shape) == (1, 196, 384)
            and isinstance(model.norm, nn.LayerNorm)
            and all(b.attn.num_heads == 6 and b.mlp.fc1.out_features == 1536
                    and isinstance(b.mlp.act, nn.GELU)
                    and hasattr(b.ls1, 'gamma') and hasattr(b.ls2, 'gamma')
                    for b in model.blocks)):
        raise ValueError('Expected DeiT III Small/16 with 12 blocks, 6 heads and a 14x14 position grid')


class ViTPoseBackbone(nn.Module):
    """ViT encoder returning a 1/16 feature map (plus optional block outputs)."""

    def __init__(self, cfg, scaled_parameters):
        super(ViTPoseBackbone, self).__init__()

        backend = cfg.MODEL.BACKBONE.VIT_BACKEND
        small = cfg.MODEL.BACKBONE.NAME == 'vitpose_vits16'
        # Research-only generic ViT entry: the timm/torchvision architecture is
        # named by VIT_MODEL_NAME.  Baseline names stay the pinned ViT-S/B.
        generic = cfg.MODEL.BACKBONE.NAME == 'vitpose_vit'
        pretrained = cfg.MODEL.BACKBONE.PRETRAINED
        pretrained_path = _resolve_path(cfg.ROOT, pretrained) \
            if isinstance(pretrained, str) else pretrained

        if small and backend != 'timm':
            raise ValueError('ViT-S/16 requires the timm DeiT III backbone')
        if small and pretrained and not os.path.isfile(pretrained_path):
            raise FileNotFoundError(f'DeiT III Small checkpoint not found: {pretrained_path}')
        if generic and backend == 'timm' and not cfg.MODEL.BACKBONE.VIT_MODEL_NAME:
            raise ValueError('vitpose_vit requires MODEL.BACKBONE.VIT_MODEL_NAME')

        if backend == 'timm':
            import timm

            model_name = cfg.MODEL.BACKBONE.VIT_MODEL_NAME or \
                'deit3_base_patch16_224'

            if pretrained_path and os.path.isfile(pretrained_path):
                model = timm.create_model(model_name, pretrained=False,
                                          num_classes=0,
                                          dynamic_img_size=True)
                expected = SMALL_SHA256.get(os.path.splitext(pretrained_path)[1]) \
                    if small else None
                if small and expected is None:
                    raise ValueError(
                        f'ViT-S/16 needs a pinned .pth or .safetensors checkpoint: {pretrained_path}')
                _load_local_weights(model, pretrained_path, tag=model_name,
                                    expected_hash=expected)
            elif pretrained:
                tag = None if pretrained == 'imagenet' else pretrained
                model = timm.create_model(tag or model_name, pretrained=True,
                                          num_classes=0,
                                          dynamic_img_size=True)
                logger.info(f'   - timm weights: {tag or model_name}')
            else:
                model = timm.create_model(model_name, pretrained=False,
                                          num_classes=0,
                                          dynamic_img_size=True)

            if small:
                _verify_small(model)
            if not cfg.MODEL.BACKBONE.POS_EMBED_ANTIALIAS:
                model._pos_embed = types.MethodType(_pos_embed_no_antialias, model)
            self.model = model
            self.embed_dim = int(model.embed_dim)
            logger.info('   - timm %s, width=%d, depth=%d, heads=%d',
                        model_name, self.embed_dim, len(model.blocks),
                        model.blocks[0].attn.num_heads)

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
        self._captured = {}
        # MiDGeom-CADFeedback: explicit inter-block CAD geometry feedback
        # between Blocks 8 and 9.  Disabled by default so historical paths are
        # untouched; construction uses its own preserved RNG scope.
        self.cad_feedback = None
        cad_cfg = getattr(cfg, 'CAD_FEEDBACK', None)
        if (cfg.MODE == 'research' and cad_cfg is not None
                and bool(getattr(cad_cfg, 'ENABLE', False))):
            if backend != 'timm' or not hasattr(self.model, 'blocks'):
                raise ValueError(
                    'CAD_FEEDBACK requires the timm ViT backbone with blocks')
            keypoints_path = _resolve_path(cfg.ROOT, cfg.DATASET.KEYPOINTS)
            seed = int(cfg.SEED) if cfg.SEED is not None else 0
            self.cad_feedback = CadGeometryFeedback(
                self.embed_dim, int(cfg.DATASET.NUM_KEYPOINTS),
                keypoints_path=keypoints_path, seed=seed,
                decouple_readout=bool(
                    getattr(cad_cfg, 'DECOUPLE_READOUT', False)),
                readout=str(getattr(cad_cfg, 'READOUT', 'fc')),
                readout_grad_scale=float(
                    getattr(cad_cfg, 'READOUT_GRAD_SCALE', 1.0)))
        self._out_indices = [int(i) for i in cfg.MODEL.BACKBONE.OUT_INDICES]
        if self._out_indices:
            blocks = getattr(self.model, 'blocks', None)
            if blocks is None or not hasattr(blocks, '__getitem__'):
                raise ValueError(
                    'MODEL.BACKBONE.OUT_INDICES requires a timm ViT with block outputs')
            if any(i >= len(blocks) for i in self._out_indices):
                raise ValueError(
                    f'MODEL.BACKBONE.OUT_INDICES {self._out_indices} out of range for '
                    f'{len(blocks)} blocks')
            for index in self._out_indices:
                blocks[index].register_forward_hook(self._capture_hook(index))

        # Training-only middle-layer supervision hook.  It is registered only
        # while the module is in training mode; eval/inference has no hook and
        # returns the original single feature map.  Multi-depth modes
        # ('balanced' / 'learnable_fusion') capture the direct outputs of every
        # block listed in MIDDLE_SUPERVISION.BLOCK_INDICES (before the final
        # backbone LayerNorm) and append them in that order.
        self._aux_layer = None
        self._aux_layers = []
        self._aux_handle = None
        self._aux_handles = []
        self._aux_capture = False
        self._aux_output = None
        self._aux_outputs = {}
        middle = getattr(cfg, 'MIDDLE_SUPERVISION', None)
        if cfg.MODE == 'research' and middle is not None and bool(middle.ENABLE):
            blocks = getattr(self.model, 'blocks', None)
            if blocks is None or not hasattr(blocks, '__getitem__'):
                raise ValueError(
                    'MIDDLE_SUPERVISION requires a timm ViT with block outputs')
            mode = str(getattr(middle, 'MODE', 'single'))
            if mode == 'single':
                layer = int(middle.BLOCK_INDEX)
                if layer < 0 or layer >= len(blocks):
                    raise ValueError(
                        f'MIDDLE_SUPERVISION.BLOCK_INDEX {layer} out of range for '
                        f'{len(blocks)} blocks')
                self._aux_layer = layer
            else:
                layers = [int(i) for i in middle.BLOCK_INDICES]
                if not layers:
                    raise ValueError(
                        f'MIDDLE_SUPERVISION.MODE {mode!r} needs BLOCK_INDICES')
                if any(i < 0 or i >= len(blocks) for i in layers):
                    raise ValueError(
                        f'MIDDLE_SUPERVISION.BLOCK_INDICES {layers} out of range '
                        f'for {len(blocks)} blocks')
                self._aux_layers = layers
            self._sync_aux_hook(True)

    def _capture_hook(self, index):
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            self._captured[index] = output
        return hook

    def _aux_capture_hook(self, module, inputs, output):
        if not self._aux_capture:
            return
        if isinstance(output, tuple):
            output = output[0]
        self._aux_output = output

    def _aux_multi_capture_hook(self, index):
        def hook(module, inputs, output):
            if not self._aux_capture:
                return
            if isinstance(output, tuple):
                output = output[0]
            self._aux_outputs[index] = output
        return hook

    def _sync_aux_hook(self, mode):
        if self.cad_feedback is not None:
            # The CAD path captures block outputs explicitly during its
            # inter-block forward; hook order must not define aux semantics.
            self._aux_capture = False
            self._aux_output = None
            self._aux_outputs = {}
            return
        if self._aux_layer is not None:
            if mode and self._aux_handle is None:
                block = self.model.blocks[self._aux_layer]
                self._aux_handle = block.register_forward_hook(self._aux_capture_hook)
            elif not mode and self._aux_handle is not None:
                self._aux_handle.remove()
                self._aux_handle = None
        if self._aux_layers:
            if mode and not self._aux_handles:
                for layer in self._aux_layers:
                    block = self.model.blocks[layer]
                    self._aux_handles.append(
                        block.register_forward_hook(self._aux_multi_capture_hook(layer)))
            elif not mode and self._aux_handles:
                for handle in self._aux_handles:
                    handle.remove()
                self._aux_handles = []
        self._aux_capture = False
        self._aux_output = None
        self._aux_outputs = {}

    def train(self, mode=True):
        mode = bool(mode)
        super(ViTPoseBackbone, self).train(mode)
        self._sync_aux_hook(mode)
        return self

    def _tokens_to_map(self, output, x):
        if output.ndim == 4:
            return output
        h, w = x.shape[-2] // 16, x.shape[-1] // 16
        output = output[:, self.model.num_prefix_tokens:]
        b, n, c = output.shape
        if n != h * w:
            raise ValueError(f'Expected {h}x{w} patch tokens, got {n}')
        return output.transpose(1, 2).reshape(b, c, h, w)

    def _forward_timm(self, x):
        feat = self.model.forward_features(x)
        if feat.ndim == 4:
            return feat

        # forward_features returns [B, N(+1), C]; drop the class token.
        h, w = x.shape[-2] // 16, x.shape[-1] // 16
        feat = feat[:, self.model.num_prefix_tokens:]
        b, n, c = feat.shape
        if n != h * w:
            raise ValueError(f'Expected {h}x{w} patch tokens, got {n}')
        return feat.transpose(1, 2).reshape(b, c, h, w)

    def _forward_timm_cad(self, x, use_aux):
        """Explicit block loop inserting CAD feedback once after Block 8.

        Runs in both train and eval mode.  Block outputs are captured directly
        in block order: Block 8 (index 7) is the pre-injection output used by
        H's 8th auxiliary projection; Blocks 9-12 (indices 8-11) see the
        injected tokens.  With zero injection this path matches timm's
        forward_features.
        """
        model = self.model
        if getattr(model, 'grad_checkpointing', False):
            raise ValueError(
                'CAD_FEEDBACK explicit block path does not support '
                'grad_checkpointing')
        tokens = model.patch_embed(x)
        tokens = model._pos_embed(tokens)
        tokens = model.patch_drop(tokens)
        tokens = model.norm_pre(tokens)

        captured = {}
        aux_outputs = {}
        aux_single = None
        cad_aux = None
        for i, blk in enumerate(model.blocks):
            tokens = blk(tokens)
            if self._out_indices and i in self._out_indices:
                captured[i] = tokens
            if use_aux:
                if self._aux_layers:
                    if i in self._aux_layers:
                        aux_outputs[i] = tokens
                elif self._aux_layer is not None and i == self._aux_layer:
                    aux_single = tokens
            if i == CAD_FEEDBACK_AFTER_BLOCK:
                tokens, step_aux = self.cad_feedback(tokens)
                cad_aux = step_aux

        final_tokens = model.norm(tokens)
        features = [self._tokens_to_map(final_tokens, x)]
        if self._out_indices:
            missing = [i for i in self._out_indices if i not in captured]
            if missing:
                raise RuntimeError(
                    f'OUT_INDICES captured no block output for {missing}')
            features += [self._tokens_to_map(captured[i], x)
                         for i in self._out_indices]
        if use_aux:
            if self._aux_layers:
                missing = [i for i in self._aux_layers
                           if i not in aux_outputs]
                if missing:
                    raise RuntimeError(
                        'MIDDLE_SUPERVISION captured no block output '
                        f'for indices {missing}')
                features += [self._tokens_to_map(aux_outputs[i], x)
                             for i in self._aux_layers]
            else:
                if aux_single is None:
                    raise RuntimeError(
                        'MIDDLE_SUPERVISION captured no block output')
                features.append(self._tokens_to_map(aux_single, x))
        return features, cad_aux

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

    def forward(self, x, return_cad_aux=False):
        if self.cad_feedback is not None:
            if self._out_indices:
                self._captured.clear()
            use_aux = ((self._aux_layer is not None or bool(self._aux_layers))
                       and self.training)
            try:
                features, cad_aux = self._forward_timm_cad(x, use_aux)
            finally:
                if self._out_indices:
                    self._captured.clear()
            if return_cad_aux:
                return features, cad_aux
            return features
        if self._out_indices:
            self._captured.clear()
        use_aux = ((self._aux_layer is not None or bool(self._aux_layers))
                   and self.training)
        if use_aux:
            if self._aux_layer is not None and self._aux_handle is None:
                self._sync_aux_hook(True)
            if self._aux_layers and not self._aux_handles:
                self._sync_aux_hook(True)
            self._aux_output = None
            self._aux_outputs = {}
            self._aux_capture = True
        try:
            if hasattr(self.model, 'forward_features') and \
                    hasattr(self.model, 'patch_embed'):
                feat = self._forward_timm(x)
            else:
                if self._out_indices:
                    raise ValueError(
                        'MODEL.BACKBONE.OUT_INDICES requires the timm ViT backend')
                if use_aux:
                    raise ValueError(
                        'MIDDLE_SUPERVISION requires the timm ViT backend')
                feat = self._forward_torchvision(x)

            features = [feat]
            if self._out_indices:
                extras = [self._tokens_to_map(self._captured[i], x)
                          for i in self._out_indices]
                features += extras
            if use_aux:
                if self._aux_layers:
                    missing = [i for i in self._aux_layers
                               if i not in self._aux_outputs]
                    if missing:
                        raise RuntimeError(
                            'MIDDLE_SUPERVISION hooks captured no block output '
                            f'for indices {missing}')
                    features += [self._tokens_to_map(self._aux_outputs[i], x)
                                 for i in self._aux_layers]
                else:
                    if self._aux_output is None:
                        raise RuntimeError(
                            'MIDDLE_SUPERVISION hook captured no block output')
                    features.append(self._tokens_to_map(self._aux_output, x))
        finally:
            self._aux_capture = False
            self._aux_output = None
            self._aux_outputs = {}
            if self._out_indices:
                self._captured.clear()
        return features
