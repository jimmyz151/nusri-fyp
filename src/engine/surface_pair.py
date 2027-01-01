"""Surface-pair view grouping, loss aggregation and microbatch packing.

Default SURFACE_PAIR_MODE 'off' never imports this module from the historical
H path. Mean / robust modes share the same packing and original-sample
weighting; only the four-view main-loss reduction differs.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch


VIEW_PP, VIEW_PN, VIEW_NP, VIEW_NN = 0, 1, 2, 3


def pack_group_microbatches(group_sizes, max_views):
    """Pack consecutive original-sample groups without splitting a group.

    ``group_sizes`` is a sequence of 1 or 4. Returns a list of
    ``(sample_start, sample_end, view_start, view_end)``.
    """
    max_views = int(max_views)
    if max_views < 4:
        raise ValueError('max_views must be >= 4')
    batches = []
    sample_start = 0
    view_start = 0
    views = 0
    n = len(group_sizes)
    for index, size in enumerate(group_sizes):
        size = int(size)
        if size not in (1, 4):
            raise ValueError(f'group size must be 1 or 4, got {size}')
        if size > max_views:
            raise ValueError(
                f'group size {size} exceeds SURFACE_PAIR_MAX_VIEWS {max_views}')
        if views > 0 and views + size > max_views:
            batches.append((sample_start, index, view_start, view_start + views))
            sample_start = index
            view_start = view_start + views
            views = 0
        views += size
    if views > 0:
        batches.append((sample_start, n, view_start, view_start + views))
    return batches


def slice_expanded_batch(images, targets, view_start, view_end):
    n_views = int(images.shape[0])
    images_m = images[view_start:view_end]
    sliced = {}
    for key, value in targets.items():
        if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == n_views:
            sliced[key] = value[view_start:view_end]
        elif isinstance(value, (list, tuple)) and len(value) == n_views:
            sliced[key] = value[view_start:view_end]
        else:
            sliced[key] = value
    return images_m, sliced


def aggregate_sample_losses(hmap, geom, group_sizes, mode):
    """Reduce per-view losses to one scalar per original sample.

    Single-view samples keep ``L_main + 0.1 * L_geo``. Four-view samples use
    the mean or robust main loss and always average the four geometry losses.
    ``torch.maximum`` splits the gradient on exact ties.
    """
    mode = str(mode)
    if mode not in ('mean', 'robust'):
        raise ValueError("mode must be 'mean' or 'robust'")
    if hmap.ndim != 1 or geom.ndim != 1 or hmap.shape != geom.shape:
        raise ValueError('per-view losses must be matching 1-D tensors')
    sample_main = []
    sample_geo = []
    sample_total = []
    combo = {
        'loss_pp': [], 'loss_pn': [], 'loss_np': [], 'loss_nn': [],
        'r_same': [], 'r_opposite': [],
        'abs_interaction': [], 'robust_minus_mean': [],
        'same_selected': [], 'opposite_selected': [], 'tie': [],
    }
    cursor = 0
    for size in group_sizes:
        size = int(size)
        if size == 1:
            main = hmap[cursor]
            geo = geom[cursor]
        elif size == 4:
            vals = hmap[cursor:cursor + 4]
            geos = geom[cursor:cursor + 4]
            l_pp, l_pn, l_np, l_nn = vals[0], vals[1], vals[2], vals[3]
            mean_main = 0.25 * (l_pp + l_pn + l_np + l_nn)
            r_same = 0.5 * (l_pp + l_nn)
            r_opp = 0.5 * (l_pn + l_np)
            if mode == 'mean':
                main = mean_main
            else:
                main = torch.maximum(r_same, r_opp)
            geo = 0.25 * (geos[0] + geos[1] + geos[2] + geos[3])
            combo['loss_pp'].append(l_pp.detach())
            combo['loss_pn'].append(l_pn.detach())
            combo['loss_np'].append(l_np.detach())
            combo['loss_nn'].append(l_nn.detach())
            combo['r_same'].append(r_same.detach())
            combo['r_opposite'].append(r_opp.detach())
            combo['abs_interaction'].append(
                (l_pp + l_nn - l_pn - l_np).abs().detach())
            combo['robust_minus_mean'].append(
                (0.5 * (r_same - r_opp).abs()).detach())
            same_gt = bool((r_same > r_opp).detach().item())
            opp_gt = bool((r_opp > r_same).detach().item())
            combo['same_selected'].append(1.0 if same_gt else 0.0)
            combo['opposite_selected'].append(1.0 if opp_gt else 0.0)
            combo['tie'].append(1.0 if (not same_gt and not opp_gt) else 0.0)
        else:
            raise ValueError(f'group size must be 1 or 4, got {size}')
        sample_main.append(main)
        sample_geo.append(geo)
        sample_total.append(main + 0.1 * geo)
        cursor += size
    if cursor != int(hmap.numel()):
        raise ValueError(
            f'group sizes sum to {cursor} views, losses have {int(hmap.numel())}')
    return {
        'sample_main': torch.stack(sample_main),
        'sample_geo': torch.stack(sample_geo),
        'sample_total': torch.stack(sample_total),
        'combo': combo,
    }


def robust_from_views(losses):
    """Convenience: robust / mean / interaction for a length-4 loss vector."""
    l_pp, l_pn, l_np, l_nn = [float(v) for v in losses]
    mean = 0.25 * (l_pp + l_pn + l_np + l_nn)
    r_same = 0.5 * (l_pp + l_nn)
    r_opp = 0.5 * (l_pn + l_np)
    robust = max(r_same, r_opp)
    interaction = mean + 0.25 * abs(l_pp + l_nn - l_pn - l_np)
    return {
        'mean': mean,
        'robust': robust,
        'r_same': r_same,
        'r_opposite': r_opp,
        'interaction_form': interaction,
    }
