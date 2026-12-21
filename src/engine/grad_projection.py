"""MiDGeom-N: main-task-guided layer-wise auxiliary gradient projection.

The forward graph, feature inputs, projections and loss stay identical to
MiDGeom-H.  Only the training-time gradient merge on shared Backbone
parameters changes: for each shared parameter group the weighted auxiliary
gradient component opposing the main gradient is removed.

All inner products, squared sums, projection coefficients and gradient merges
are computed in FP32.  The auxiliary term passed here already contains the 0.1
loss weight and is never multiplied again.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch

EPS = 1e-12

_ACC_KEYS = (
    'valid', 'conflict', 'cos_sum', 'cos_count',
    'main_norm_sum', 'aux_norm_sum', 'proj_norm_sum',
    'ratio_sum', 'ratio_count',
)


def build_grad_groups(model):
    """Partition trainable parameters by ownership, without gaps or overlap.

    Shared groups: each Transformer Block 1-12 and the remaining shared input
    parameters (patch embedding, position embedding, CLS token, ...).
    Main-only: Backbone final LayerNorm and the main heatmap head.
    Aux-only: the training-only geom_dir head (including its depth projections).
    """
    timm_model = getattr(getattr(model, 'backbone', None), 'model', None)
    blocks = getattr(timm_model, 'blocks', None)
    if blocks is None or len(blocks) != 12:
        raise ValueError(
            'MiDGeom-N expects a 12-block timm ViT backbone, got '
            f'{0 if blocks is None else len(blocks)} blocks')

    shared = []
    assigned = set()

    block_ids = set()
    for index, block in enumerate(blocks):
        params = [p for p in block.parameters() if p.requires_grad]
        if not params:
            raise ValueError(f'Block {index + 1} has no trainable parameters')
        for p in params:
            pid = id(p)
            if pid in assigned:
                raise ValueError(f'parameter assigned twice: {id(p)}')
            assigned.add(pid)
            block_ids.add(pid)
        shared.append((f'block{index + 1:02d}', params))

    backbone = model.backbone
    backbone_params = [p for p in backbone.parameters() if p.requires_grad]
    norm = getattr(timm_model, 'norm', None)
    norm_params = ([p for p in norm.parameters() if p.requires_grad]
                   if norm is not None else [])
    norm_ids = {id(p) for p in norm_params}
    if assigned & norm_ids:
        raise ValueError('Backbone final LayerNorm overlaps grouped parameters')
    input_params = []
    for p in backbone_params:
        pid = id(p)
        if pid in block_ids or pid in norm_ids:
            continue
        if pid in assigned:
            raise ValueError(f'parameter assigned twice: {pid}')
        assigned.add(pid)
        input_params.append(p)
    if input_params:
        shared.append(('input', input_params))
    for p in norm_params:
        pid = id(p)
        if pid in assigned:
            raise ValueError(f'parameter assigned twice: {pid}')
        assigned.add(pid)

    main_only = list(norm_params)
    aux_only = []
    head_names = list(getattr(model, 'head_names', []))
    heads = list(getattr(model, 'heads', []))
    if len(head_names) != len(heads):
        raise ValueError('model.head_names and model.heads length mismatch')
    for name, head in zip(head_names, heads):
        head_params = [p for p in head.parameters() if p.requires_grad]
        if name == 'heatmap':
            target = main_only
        elif name == 'geom_dir':
            target = aux_only
        else:
            raise ValueError(
                f'MiDGeom-N gradient projection does not classify head {name!r}')
        for p in head_params:
            pid = id(p)
            if pid in assigned:
                raise ValueError(f'parameter assigned twice: {pid}')
            assigned.add(pid)
            target.append(p)

    neck = getattr(model, 'neck', None)
    if neck is not None:
        for p in neck.parameters():
            if p.requires_grad and id(p) not in assigned:
                raise ValueError(
                    'MiDGeom-N gradient projection expects the identity neck '
                    '(unclassified neck parameter)')

    all_trainable = [p for p in model.parameters() if p.requires_grad]
    all_ids = {id(p) for p in all_trainable}
    missing = all_ids - assigned
    if missing:
        raise ValueError(
            f'MiDGeom-N has {len(missing)} unclassified trainable parameters')
    if len(assigned) != len(all_ids):
        raise ValueError('MiDGeom-N parameter grouping has duplicates')

    return {
        'shared': shared,
        'main_only': main_only,
        'aux_only': aux_only,
        'all': all_trainable,
    }


def make_grad_projection_accumulator(groups, device=None):
    """Create per-group FP32 scalar accumulators on the parameter device."""
    if device is None:
        device = groups['all'][0].device if groups['all'] else torch.device('cpu')
    return {
        name: {key: torch.zeros((), dtype=torch.float32, device=device)
               for key in _ACC_KEYS}
        for name, _ in groups['shared']
    }


def project_group(main_grads, aux_grads, eps=EPS):
    """Project the weighted auxiliary gradients of one shared group.

    ``main_grads`` and ``aux_grads`` are parallel lists of non-None tensors.
    Returns (projected_aux_fp32_list, info) where info holds FP32 scalar
    tensors: s, d, a, main_norm, aux_norm, projected_aux_norm, cosine,
    aux_main_ratio, conflict, valid, cosine_valid, ratio_valid.
    """
    if not main_grads or len(main_grads) != len(aux_grads):
        raise ValueError('project_group needs non-empty parallel gradient lists')
    gm_f = [g.float() for g in main_grads]
    ga_f = [g.float() for g in aux_grads]
    device = gm_f[0].device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    s = zero
    d = zero
    a = zero
    for gm, ga in zip(gm_f, ga_f):
        s = s + (gm * ga).sum()
        d = d + (gm * gm).sum()
        a = a + (ga * ga).sum()

    conflict = (s < 0) & (d > eps)
    safe_d = torch.where(conflict, d, torch.ones_like(d))
    coeff = torch.where(conflict, s / safe_d, zero)

    projected = [ga - coeff * gm for ga, gm in zip(ga_f, gm_f)]
    pnorm2 = zero
    for pg in projected:
        pnorm2 = pnorm2 + (pg * pg).sum()

    main_norm = torch.sqrt(d.clamp_min(0.0))
    aux_norm = torch.sqrt(a.clamp_min(0.0))
    proj_norm = torch.sqrt(pnorm2.clamp_min(0.0))
    norm_product = main_norm * aux_norm
    safe_norm = torch.where(norm_product > eps,
                            norm_product, torch.ones_like(norm_product))
    cosine = torch.where(norm_product > eps, s / safe_norm, zero)
    safe_main = torch.where(main_norm > eps, main_norm, torch.ones_like(main_norm))
    ratio = torch.where(main_norm > eps, aux_norm / safe_main, zero)
    finite = (torch.isfinite(s) & torch.isfinite(d) & torch.isfinite(a)
              & torch.isfinite(pnorm2))
    info = {
        's': s.detach(),
        'd': d.detach(),
        'a': a.detach(),
        'main_norm': main_norm.detach(),
        'aux_norm': aux_norm.detach(),
        'projected_aux_norm': proj_norm.detach(),
        'cosine': cosine.detach(),
        'aux_main_ratio': ratio.detach(),
        'conflict': (conflict & finite).detach(),
        'valid': finite.detach(),
        'cosine_valid': ((norm_product > eps) & finite).detach(),
        'ratio_valid': ((main_norm > eps) & finite).detach(),
    }
    return projected, info


def _accumulate_group(acc, info):
    zero = torch.zeros((), dtype=torch.float32, device=info['s'].device)
    valid = info['valid']
    valid_f = valid.float()
    acc['valid'] = acc['valid'] + valid_f
    acc['conflict'] = acc['conflict'] + (info['conflict'] & valid).float()
    cos_valid = info['cosine_valid'] & valid
    acc['cos_count'] = acc['cos_count'] + cos_valid.float()
    acc['cos_sum'] = acc['cos_sum'] + torch.where(cos_valid, info['cosine'], zero)
    acc['main_norm_sum'] = acc['main_norm_sum'] + torch.where(
        valid, info['main_norm'], zero)
    acc['aux_norm_sum'] = acc['aux_norm_sum'] + torch.where(
        valid, info['aux_norm'], zero)
    acc['proj_norm_sum'] = acc['proj_norm_sum'] + torch.where(
        valid, info['projected_aux_norm'], zero)
    ratio_valid = info['ratio_valid'] & valid
    acc['ratio_count'] = acc['ratio_count'] + ratio_valid.float()
    acc['ratio_sum'] = acc['ratio_sum'] + torch.where(
        ratio_valid, info['aux_main_ratio'], zero)


def apply_grad_projection(model, main_term, aux_term, eps=EPS,
                          groups=None, accumulators=None):
    """Merge main and weighted auxiliary gradients into parameter.grad.

    The auxiliary branch is removed from shared groups only along the main
    gradient direction when their group inner product is negative.  Main-only
    and auxiliary-only parameters keep their own side's gradient.  This does
    not call backward(), clip gradients, or step the optimizer.
    """
    if groups is None:
        groups = build_grad_groups(model)
    params = groups['all']
    g_main = torch.autograd.grad(
        main_term, params, retain_graph=True, allow_unused=True,
        create_graph=False)
    g_aux = torch.autograd.grad(
        aux_term, params, retain_graph=False, allow_unused=True,
        create_graph=False)
    main_map = {id(p): g for p, g in zip(params, g_main)}
    aux_map = {id(p): g for p, g in zip(params, g_aux)}

    # Clear stale gradients; both-side-None parameters stay None.
    for p in params:
        p.grad = None

    for name, group_params in groups['shared']:
        paired_params = []
        paired_main = []
        paired_aux = []
        for p in group_params:
            gm = main_map[id(p)]
            ga = aux_map[id(p)]
            if gm is None and ga is None:
                continue
            if gm is None:
                p.grad = ga.detach()
            elif ga is None:
                p.grad = gm.detach()
            else:
                paired_params.append(p)
                paired_main.append(gm)
                paired_aux.append(ga)
        if not paired_params:
            continue
        projected, info = project_group(paired_main, paired_aux, eps=eps)
        for p, gm, pg in zip(paired_params, paired_main, projected):
            final = gm.float() + pg
            p.grad = final.to(dtype=p.dtype).detach()
        if accumulators is not None and name in accumulators:
            _accumulate_group(accumulators[name], info)

    for p in groups['main_only']:
        gm = main_map[id(p)]
        p.grad = gm.detach() if gm is not None else None
    for p in groups['aux_only']:
        ga = aux_map[id(p)]
        p.grad = ga.detach() if ga is not None else None

    return accumulators


def finalize_grad_projection_stats(accumulators):
    """Move per-epoch scalars to CPU once and compute safe averages/counts."""
    stats = {}
    rows = {}
    for name, acc in accumulators.items():
        vals = {key: float(value.detach().cpu()) for key, value in acc.items()}
        valid = int(round(vals['valid']))
        cos_count = int(round(vals['cos_count']))
        ratio_count = int(round(vals['ratio_count']))
        prefix = f'gradproj/{name}'
        stats[f'{prefix}/valid'] = valid
        stats[f'{prefix}/cos_valid'] = cos_count
        stats[f'{prefix}/ratio_valid'] = ratio_count
        row = {
            'valid': valid,
            'cos_valid': cos_count,
            'ratio_valid': ratio_count,
        }
        if valid > 0:
            row['conflict_ratio'] = vals['conflict'] / valid
            row['main_norm'] = vals['main_norm_sum'] / valid
            row['aux_norm'] = vals['aux_norm_sum'] / valid
            row['projected_aux_norm'] = vals['proj_norm_sum'] / valid
            stats[f'{prefix}/conflict_ratio'] = row['conflict_ratio']
            stats[f'{prefix}/main_norm'] = row['main_norm']
            stats[f'{prefix}/aux_norm'] = row['aux_norm']
            stats[f'{prefix}/projected_aux_norm'] = row['projected_aux_norm']
        if cos_count > 0:
            row['cosine'] = vals['cos_sum'] / cos_count
            stats[f'{prefix}/cosine'] = row['cosine']
        if ratio_count > 0:
            row['aux_main_ratio'] = vals['ratio_sum'] / ratio_count
            stats[f'{prefix}/aux_main_ratio'] = row['aux_main_ratio']
        rows[name] = row
    return stats, rows
