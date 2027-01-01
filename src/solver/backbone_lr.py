"""Backbone learning-rate grouping, schedule scaling, resume checks, and drift.

Default TRAIN.BACKBONE_LR_MODE is 'off' and keeps the historical single-group
optimizer.  'layer_decay' and 'uniform' share one parameter-group topology and
only change lr_scale.  Every schedule step sets

    group_lr = base_lr * lr_scale

from the unscaled base curve; a previously scaled group lr is never multiplied
again.  Parameter drift is observe-only and does not enter the loss.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import logging
import math
import re

import torch

logger = logging.getLogger(__name__)

BACKBONE_LR_MODES = ('off', 'layer_decay', 'uniform')
N_VIT_S_BLOCKS = 12
DRIFT_EPOCHS = (1, 5, 10, 20, 30)
DRIFT_EPS = 1e-12

_BLOCK_RE = re.compile(r'(?:^|\.)blocks\.(\d+)(?:\.|$)')
_DEPTH_PROJ_RE = re.compile(r'(?:^|\.)depth_projections\.(\d+)(?:\.|$)')


def unwrap_model(model):
    return model.module if hasattr(model, 'module') else model


def strip_module_prefix(name):
    while name.startswith('module.'):
        name = name[len('module.'):]
    return name


def backbone_lr_mode(cfg):
    return str(getattr(cfg.TRAIN, 'BACKBONE_LR_MODE', 'off'))


def grouped_backbone_lr(cfg):
    return backbone_lr_mode(cfg) in ('layer_decay', 'uniform')


def layer_decay_block_scale(block_number, n_blocks, decay):
    """Block 1..n_blocks; Block n_blocks keeps scale 1.0."""
    return float(decay) ** int(n_blocks - block_number)


def layer_decay_stem_scale(n_blocks, decay):
    return float(decay) ** int(n_blocks)


def mean_block_lr_scale(decay, n_blocks=N_VIT_S_BLOCKS):
    """Arithmetic mean of the n_blocks Transformer Block scales."""
    n_blocks = int(n_blocks)
    return sum(float(decay) ** i for i in range(n_blocks)) / float(n_blocks)


def group_lr_scale(param_group):
    if 'lr_scale' not in param_group:
        return 1.0
    return float(param_group['lr_scale'])


def apply_base_lr(optimizer, base_lr, cfg=None, fix_lr_value=None):
    """Set every group from an unscaled base lr.  Never rescales a scaled lr."""
    base_lr = float(base_lr)
    for param_group in optimizer.param_groups:
        if param_group.get('fix_lr'):
            if fix_lr_value is not None:
                param_group['lr'] = float(fix_lr_value)
            continue
        param_group['lr'] = base_lr * group_lr_scale(param_group)
    optimizer._zznet_base_lr = base_lr
    return base_lr


def current_base_lr(optimizer, cfg=None):
    stored = getattr(optimizer, '_zznet_base_lr', None)
    if stored is not None:
        return float(stored)
    groups = optimizer.param_groups
    if not groups:
        if cfg is None:
            raise RuntimeError('optimizer has no parameter groups')
        return float(cfg.TRAIN.LR)
    scale = group_lr_scale(groups[0])
    if scale == 0.0:
        return float(groups[0]['lr'])
    return float(groups[0]['lr']) / scale


def cosine_base_lr(epoch, cfg):
    """Unscaled epoch-level cosine / warmup-hold curve used by H."""
    if cfg.TRAIN.SCHEDULER == 'step':
        lr_step = cfg.TRAIN.LR_STEP
        if not isinstance(lr_step, (list, tuple)):
            lr_step = [lr_step]
        return cfg.TRAIN.LR * (
            cfg.TRAIN.LR_FACTOR ** sum([epoch >= s for s in lr_step]))
    if cfg.TRAIN.SCHEDULER == 'cosine':
        warmup = int(cfg.TRAIN.WARMUP_EPOCHS)
        if epoch < warmup:
            return float(cfg.TRAIN.LR)
        progress = (epoch - warmup) / max(1, cfg.TRAIN.END_EPOCH - warmup)
        return cfg.TRAIN.LR * 0.5 * (1.0 + math.cos(math.pi * progress))
    raise NotImplementedError(
        'Unsupported scheduler: {}'.format(cfg.TRAIN.SCHEDULER))


def _head_index(model, name):
    names = list(getattr(model, 'head_names', []) or [])
    if name in names:
        return names.index(name)
    heads = getattr(model, 'heads', None)
    if heads is None:
        return None
    for i, head in enumerate(heads):
        cls = type(head).__name__.lower()
        if name == 'heatmap' and 'heatmap' in cls:
            return i
        if name == 'geom_dir' and 'geom' in cls:
            return i
    return None


def _assign_params(dst, params, seen, group_name):
    for param in params:
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen:
            raise RuntimeError(
                'parameter assigned twice while building group {}'.format(
                    group_name))
        seen[pid] = group_name
        dst.append(param)


def expected_group_names(n_blocks, n_depth_proj):
    names = ['patch_embed', 'pos_embed', 'cls_token']
    names.extend('block_{:02d}'.format(i) for i in range(1, n_blocks + 1))
    names.extend(['backbone_norm', 'heatmap_head', 'geom_dir_head'])
    names.extend('depth_proj_{:02d}'.format(i)
                 for i in range(1, n_depth_proj + 1))
    return names


def group_scale_for_mode(group_name, mode, decay, backbone_scale, n_blocks):
    if group_name in ('heatmap_head', 'geom_dir_head') or group_name.startswith(
            'depth_proj_'):
        return 1.0
    if mode == 'uniform':
        return float(backbone_scale)
    if mode != 'layer_decay':
        raise ValueError('group scales are only defined for grouped modes')
    if group_name in ('patch_embed', 'pos_embed', 'cls_token'):
        return layer_decay_stem_scale(n_blocks, decay)
    if group_name == 'backbone_norm':
        return 1.0
    if group_name.startswith('block_'):
        block_number = int(group_name.split('_')[1])
        return layer_decay_block_scale(block_number, n_blocks, decay)
    raise RuntimeError('unknown parameter group {}'.format(group_name))


def classify_parameter_name(name):
    """Return (group_name or None, is_backbone).  Used as a name-level check."""
    name = strip_module_prefix(name)
    if name == 'backbone.model.cls_token' or name.endswith('.cls_token'):
        return 'cls_token', True
    if name == 'backbone.model.pos_embed' or name.endswith('.pos_embed'):
        return 'pos_embed', True
    if '.patch_embed.' in ('.' + name) or name.endswith('.patch_embed'):
        return 'patch_embed', True
    block = _BLOCK_RE.search(name)
    if block and 'backbone.' in name:
        return 'block_{:02d}'.format(int(block.group(1)) + 1), True
    if name.startswith('backbone.model.norm.') or name in (
            'backbone.model.norm.weight', 'backbone.model.norm.bias'):
        return 'backbone_norm', True
    if name.startswith('backbone.'):
        return None, True
    depth = _DEPTH_PROJ_RE.search(name)
    if depth:
        return 'depth_proj_{:02d}'.format(int(depth.group(1)) + 1), False
    if name.startswith('heads.0.'):
        return 'heatmap_head', False
    if name.startswith('heads.1.'):
        return 'geom_dir_head', False
    return None, False


def build_backbone_lr_param_groups(cfg, model):
    """Build the shared grouped topology from live module ownership."""
    mode = backbone_lr_mode(cfg)
    if mode not in ('layer_decay', 'uniform'):
        raise ValueError(
            'grouped optimizer requires BACKBONE_LR_MODE layer_decay or uniform')

    base = unwrap_model(model)
    backbone = getattr(base, 'backbone', None)
    vit = getattr(backbone, 'model', None) if backbone is not None else None
    if vit is None:
        raise RuntimeError(
            'BACKBONE_LR_MODE {} needs backbone.model'.format(mode))

    blocks = getattr(vit, 'blocks', None)
    if blocks is None:
        raise RuntimeError('backbone.model has no Transformer blocks')
    n_blocks = len(blocks)
    decay = float(cfg.TRAIN.LAYER_DECAY)
    backbone_scale = float(cfg.TRAIN.BACKBONE_LR_SCALE)
    peak = float(cfg.TRAIN.LR)
    weight_decay = float(cfg.TRAIN.WD)

    heatmap_idx = _head_index(base, 'heatmap')
    geom_idx = _head_index(base, 'geom_dir')
    if heatmap_idx is None or geom_idx is None:
        raise RuntimeError(
            'BACKBONE_LR_MODE {} needs heatmap and geom_dir heads'.format(mode))
    geom_head = base.heads[geom_idx]
    depth_projs = getattr(geom_head, 'depth_projections', None)
    if depth_projs is None:
        raise RuntimeError(
            'BACKBONE_LR_MODE {} needs GeomDirectionHead.depth_projections'
            .format(mode))
    n_depth = len(depth_projs)

    buckets = {name: [] for name in expected_group_names(n_blocks, n_depth)}
    seen = {}

    if not hasattr(vit, 'patch_embed'):
        raise RuntimeError('backbone.model.patch_embed is missing')
    _assign_params(buckets['patch_embed'], vit.patch_embed.parameters(),
                   seen, 'patch_embed')

    pos_embed = getattr(vit, 'pos_embed', None)
    if pos_embed is None:
        raise RuntimeError('backbone.model.pos_embed is missing')
    _assign_params(buckets['pos_embed'], [pos_embed], seen, 'pos_embed')

    cls_token = getattr(vit, 'cls_token', None)
    if cls_token is None:
        raise RuntimeError('backbone.model.cls_token is missing')
    _assign_params(buckets['cls_token'], [cls_token], seen, 'cls_token')

    for i, block in enumerate(blocks):
        name = 'block_{:02d}'.format(i + 1)
        _assign_params(buckets[name], block.parameters(), seen, name)

    if not hasattr(vit, 'norm'):
        raise RuntimeError('backbone.model.norm is missing')
    _assign_params(buckets['backbone_norm'], vit.norm.parameters(),
                   seen, 'backbone_norm')

    heatmap_params = []
    geom_params = []
    depth_ids = set()
    for i, proj in enumerate(depth_projs):
        name = 'depth_proj_{:02d}'.format(i + 1)
        params = list(proj.parameters())
        _assign_params(buckets[name], params, seen, name)
        depth_ids.update(id(p) for p in params)

    for param in base.heads[heatmap_idx].parameters():
        heatmap_params.append(param)
    _assign_params(buckets['heatmap_head'], heatmap_params, seen, 'heatmap_head')

    for param in geom_head.parameters():
        if id(param) in depth_ids:
            continue
        geom_params.append(param)
    _assign_params(buckets['geom_dir_head'], geom_params, seen, 'geom_dir_head')

    missing = []
    unassigned_backbone = []
    name_mismatch = []
    backbone_groups = {
        'patch_embed', 'pos_embed', 'cls_token', 'backbone_norm'}
    for name, param in base.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        parsed, is_backbone = classify_parameter_name(name)
        if pid not in seen:
            if is_backbone or strip_module_prefix(name).startswith('backbone.'):
                unassigned_backbone.append(name)
            else:
                missing.append(name)
            continue
        owned = seen[pid]
        check_name = (
            is_backbone
            or owned in backbone_groups
            or owned.startswith('block_')
            or owned.startswith('depth_proj_'))
        if check_name and parsed != owned:
            name_mismatch.append((name, owned, parsed))

    if unassigned_backbone:
        raise RuntimeError(
            'unassigned backbone parameters: {}'.format(
                unassigned_backbone[:8]))
    if missing:
        raise RuntimeError(
            'unassigned trainable parameters: {}'.format(missing[:8]))
    if name_mismatch:
        raise RuntimeError(
            'parameter name/ownership mismatch: {}'.format(name_mismatch[:8]))

    unused = [p for n, p in base.named_parameters()
              if p.requires_grad and id(p) not in seen]
    if unused:
        raise RuntimeError('trainable parameters missing from optimizer groups')

    param_groups = []
    for name in expected_group_names(n_blocks, n_depth):
        params = buckets[name]
        if not params:
            raise RuntimeError('parameter group {} is empty'.format(name))
        scale = group_scale_for_mode(
            name, mode, decay, backbone_scale, n_blocks)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                'invalid lr_scale {} for group {}'.format(scale, name))
        param_groups.append({
            'params': params,
            'lr': peak * scale,
            'weight_decay': weight_decay,
            'group_name': name,
            'lr_scale': float(scale),
        })
    return param_groups


def log_param_groups(optimizer, cfg):
    mode = backbone_lr_mode(cfg)
    logger.info('Backbone LR mode: %s', mode)
    if not grouped_backbone_lr(cfg):
        n_train = 0
        for group in optimizer.param_groups:
            n_train += sum(p.numel() for p in group['params'])
        logger.info(
            'Optimizer groups: 1  trainable %s  lr %.6e  wd %.6e',
            format(n_train, ',d'),
            float(optimizer.param_groups[0]['lr']),
            float(optimizer.param_groups[0].get('weight_decay', 0.0)))
        return
    logger.info(
        '   - LAYER_DECAY %.4f  BACKBONE_LR_SCALE %.16f  peak base LR %.6e',
        float(cfg.TRAIN.LAYER_DECAY),
        float(cfg.TRAIN.BACKBONE_LR_SCALE),
        float(cfg.TRAIN.LR))
    logger.info(
        '   %-16s %12s %12s %14s %12s',
        'group_name', 'n_trainable', 'lr_scale', 'peak_lr', 'weight_decay')
    for group in optimizer.param_groups:
        n_train = sum(p.numel() for p in group['params'] if p.requires_grad)
        logger.info(
            '   %-16s %12d %12.8f %14.6e %12.6e',
            group.get('group_name', '?'),
            n_train,
            group_lr_scale(group),
            float(cfg.TRAIN.LR) * group_lr_scale(group),
            float(group.get('weight_decay', 0.0)))


def group_lr_map(optimizer):
    out = {}
    for group in optimizer.param_groups:
        name = group.get('group_name')
        if name:
            out[name] = float(group['lr'])
    return out


def log_epoch_group_lrs(optimizer, cfg, epoch, tb_add=None, writer=None):
    base_lr = current_base_lr(optimizer, cfg)
    logger.info('Current epoch base learning rate: %.6e', base_lr)
    if not grouped_backbone_lr(cfg):
        return base_lr
    wanted = (
        ('patch_embed', 'opt/lr_patch_embed'),
        ('block_01', 'opt/lr_block01'),
        ('block_04', 'opt/lr_block04'),
        ('block_08', 'opt/lr_block08'),
        ('block_12', 'opt/lr_block12'),
        ('backbone_norm', 'opt/lr_norm'),
        ('heatmap_head', 'opt/lr_heatmap'),
        ('geom_dir_head', 'opt/lr_geom_dir'),
    )
    lr_map = group_lr_map(optimizer)
    parts = ['base {:.6e}'.format(base_lr)]
    if tb_add is not None:
        tb_add(writer, 'opt/lr_base', base_lr, epoch)
    for name, tag in wanted:
        if name not in lr_map:
            continue
        parts.append('{} {:.6e}'.format(name, lr_map[name]))
        if tb_add is not None:
            tb_add(writer, tag, lr_map[name], epoch)
    logger.info('Group learning rates (epoch %d): %s', epoch, ' | '.join(parts))
    return base_lr


def optimizer_group_signature(optimizer):
    signature = []
    for group in optimizer.param_groups:
        signature.append({
            'group_name': group.get('group_name'),
            'lr_scale': group_lr_scale(group),
            'n_params': int(sum(p.numel() for p in group['params'])),
            'weight_decay': float(group.get('weight_decay', 0.0)),
        })
    return signature


def backbone_lr_checkpoint_metadata(cfg, optimizer):
    return {
        'mode': backbone_lr_mode(cfg),
        'layer_decay': float(getattr(cfg.TRAIN, 'LAYER_DECAY', 0.90)),
        'backbone_lr_scale': float(
            getattr(cfg.TRAIN, 'BACKBONE_LR_SCALE', 1.0)),
        'groups': optimizer_group_signature(optimizer),
    }


def _scales_close(a, b, tol=1e-12):
    return abs(float(a) - float(b)) <= tol


def validate_resume_optimizer(checkpoint, cfg, optimizer):
    """Reject a checkpoint whose LR mode or scales disagree with this run."""
    mode = backbone_lr_mode(cfg)
    meta = checkpoint.get('backbone_lr')
    opt_state = checkpoint.get('optimizer')
    if opt_state is None:
        raise RuntimeError('checkpoint has no optimizer state')
    ckpt_groups = opt_state.get('param_groups', [])
    live_groups = optimizer.param_groups

    if mode == 'off':
        if meta is not None and str(meta.get('mode', 'off')) != 'off':
            raise RuntimeError(
                'resume LR mode mismatch: checkpoint mode {} vs current off'
                .format(meta.get('mode')))
        if len(ckpt_groups) != len(live_groups):
            raise RuntimeError(
                'resume optimizer group count mismatch: checkpoint {} vs '
                'current {}'.format(len(ckpt_groups), len(live_groups)))
        return

    if meta is None:
        raise RuntimeError(
            'resume checkpoint has no backbone_lr metadata; refusing to let '
            'optimizer.load_state_dict silently override BACKBONE_LR_MODE {}'
            .format(mode))
    if str(meta.get('mode')) != mode:
        raise RuntimeError(
            'resume LR mode mismatch: checkpoint {} vs current {}'.format(
                meta.get('mode'), mode))
    if not _scales_close(meta.get('layer_decay', float('nan')),
                         cfg.TRAIN.LAYER_DECAY):
        raise RuntimeError(
            'resume LAYER_DECAY mismatch: checkpoint {} vs current {}'.format(
                meta.get('layer_decay'), cfg.TRAIN.LAYER_DECAY))
    if not _scales_close(meta.get('backbone_lr_scale', float('nan')),
                         cfg.TRAIN.BACKBONE_LR_SCALE):
        raise RuntimeError(
            'resume BACKBONE_LR_SCALE mismatch: checkpoint {} vs current {}'
            .format(meta.get('backbone_lr_scale'), cfg.TRAIN.BACKBONE_LR_SCALE))

    if len(ckpt_groups) != len(live_groups):
        raise RuntimeError(
            'resume optimizer group count mismatch: checkpoint {} vs current {}'
            .format(len(ckpt_groups), len(live_groups)))

    meta_groups = list(meta.get('groups') or [])
    if meta_groups and len(meta_groups) != len(live_groups):
        raise RuntimeError('resume backbone_lr group signature length mismatch')

    for i, (live, saved) in enumerate(zip(live_groups, ckpt_groups)):
        live_name = live.get('group_name')
        saved_name = saved.get('group_name')
        if live_name != saved_name:
            raise RuntimeError(
                'resume group_name mismatch at {}: checkpoint {} vs current {}'
                .format(i, saved_name, live_name))
        live_scale = group_lr_scale(live)
        saved_scale = saved.get('lr_scale', 1.0)
        if not _scales_close(live_scale, saved_scale):
            raise RuntimeError(
                'resume lr_scale mismatch for {}: checkpoint {} vs current {}'
                .format(live_name, saved_scale, live_scale))
        if meta_groups:
            meta_name = meta_groups[i].get('group_name')
            meta_scale = meta_groups[i].get('lr_scale', 1.0)
            if meta_name != live_name or not _scales_close(meta_scale, live_scale):
                raise RuntimeError(
                    'resume metadata group mismatch at {}: {} / {} vs {} / {}'
                    .format(i, meta_name, meta_scale, live_name, live_scale))


def _cpu_clone_params(params):
    return [p.detach().to(device='cpu', dtype=torch.float32).clone()
            for p in params]


def capture_backbone_init_snapshot(model):
    """CPU FP32 snapshot of patch embedding and each Transformer block."""
    base = unwrap_model(model)
    vit = base.backbone.model
    snapshot = {
        'patch_embed': _cpu_clone_params(
            [p for p in vit.patch_embed.parameters() if p.requires_grad]),
        'blocks': [],
        'source': 'pretrained_or_build_init',
    }
    for block in vit.blocks:
        snapshot['blocks'].append(_cpu_clone_params(
            [p for p in block.parameters() if p.requires_grad]))
    return snapshot


def snapshot_to_checkpoint(snapshot):
    if snapshot is None:
        return None
    return {
        'patch_embed': [t.detach().cpu().clone() for t in snapshot['patch_embed']],
        'blocks': [[t.detach().cpu().clone() for t in block]
                   for block in snapshot['blocks']],
        'source': snapshot.get('source', 'pretrained_or_build_init'),
    }


def snapshot_from_checkpoint(payload):
    if not payload:
        return None
    return {
        'patch_embed': [t.detach().cpu().float().clone()
                        for t in payload['patch_embed']],
        'blocks': [[t.detach().cpu().float().clone() for t in block]
                   for block in payload['blocks']],
        'source': payload.get('source', 'checkpoint_init'),
    }


def _relative_l2_drift(current_params, init_tensors, eps=DRIFT_EPS):
    sq_diff = 0.0
    sq_init = 0.0
    if len(current_params) != len(init_tensors):
        raise RuntimeError('drift snapshot parameter count mismatch')
    for param, init in zip(current_params, init_tensors):
        cur = param.detach().to(device='cpu', dtype=torch.float32).reshape(-1)
        ref = init.detach().to(device='cpu', dtype=torch.float32).reshape(-1)
        if cur.numel() != ref.numel():
            raise RuntimeError('drift snapshot parameter size mismatch')
        delta = cur - ref
        sq_diff += float(torch.dot(delta, delta))
        sq_init += float(torch.dot(ref, ref))
    return math.sqrt(sq_diff) / (math.sqrt(sq_init) + float(eps))


def compute_backbone_drift(model, snapshot, eps=DRIFT_EPS):
    base = unwrap_model(model)
    vit = base.backbone.model
    patch_params = [p for p in vit.patch_embed.parameters() if p.requires_grad]
    drifts = {
        'patch_embed': _relative_l2_drift(
            patch_params, snapshot['patch_embed'], eps=eps),
    }
    if len(vit.blocks) != len(snapshot['blocks']):
        raise RuntimeError('drift snapshot block count mismatch')
    for i, block in enumerate(vit.blocks):
        params = [p for p in block.parameters() if p.requires_grad]
        drifts['block_{:02d}'.format(i + 1)] = _relative_l2_drift(
            params, snapshot['blocks'][i], eps=eps)
    return drifts


def log_backbone_drift(drifts, epoch, tb_add=None, writer=None):
    parts = ['patch_embed {:.6e}'.format(drifts['patch_embed'])]
    if tb_add is not None:
        tb_add(writer, 'drift/patch_embed', drifts['patch_embed'], epoch)
    for i in range(1, 13):
        key = 'block_{:02d}'.format(i)
        if key not in drifts:
            continue
        parts.append('{} {:.6e}'.format(key, drifts[key]))
        if tb_add is not None:
            tb_add(writer, 'drift/{}'.format(key), drifts[key], epoch)
    logger.info(
        'Backbone relative L2 drift at epoch %d (observe-only): %s',
        epoch, ' | '.join(parts))
