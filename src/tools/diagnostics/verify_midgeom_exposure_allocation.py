#!/usr/bin/env python
"""No-data verification for MiDGeom-ExposureAllocation.

Uses artificial tensors, artificial surface masks and fixed seeds. Never
reads /opt/data/private/SPEED+ images, masks, styles or labels and never
starts training or official tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

import _init_paths
from config import cfg, update_config
from dataset.transforms.local_exposure import (
    LocalExposure, allocate_d2_subset_swap, appearance_code,
    apply_local_exposure_once, preview_d2_gate, surface_eligible_for_d2)
from dataset.transforms.randconv import rc_mix_active
from dataset.transforms.build import build_transforms
from utils.style_pipeline import StyleBeforeAugment, _augment_one, _init_worker

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
PARENT_CFG = 'configs/active/zznet-S-midgeom-layer-decay95-randconv75.yaml'
ALLOC_CFG = 'configs/active/zznet-S-midgeom-exposure-allocation.yaml'
OUT_DIR = os.path.join(ROOT, 'results', 'diagnostics',
                       'midgeom_exposure_allocation_verify_270102')


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_cfg(path, opts=()):
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=_abs(path), opts=list(opts)))
    return c


def _record_factory(results):
    def record(name, passed, detail=None):
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        results['ok'] = results['ok'] and bool(passed)
        extra = ''
        if detail is not None:
            extra = ' ' + json.dumps(detail, default=str)
        print('[{}] {}{}'.format('PASS' if passed else 'FAIL', name, extra))
    return record


def _artificial_image(seed=0, size=64):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 256, size=(size, size, 3), dtype=np.uint8)


def _eligible_mask(size=64):
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[8:40, 8:40] = 1
    mask[24:56, 24:56] = 2
    return mask


def _ineligible_mask(size=64):
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[0:2, 0:2] = 1
    return mask


def _flatten_cfg(node, prefix=''):
    items = {}
    if hasattr(node, 'items'):
        for key, value in node.items():
            path = '{}.{}'.format(prefix, key) if prefix else str(key)
            if hasattr(value, 'items'):
                items.update(_flatten_cfg(value, path))
            else:
                items[path] = value
        return items
    items[prefix] = node
    return items


class _DummyAugmentor(object):
    def __init__(self, device='cpu'):
        self.device = torch.device(device)

    def __call__(self, x, normalized=False):
        return x


def check_exhaustive_pairs(record):
    swaps = 0
    count_mismatch = 0
    sq_not_down = 0
    illegal = 0
    ineligible_swap = 0
    total = 0
    for r0 in (0, 1):
        for c0 in (0, 1):
            for s0 in (0, 1):
                for d0 in (0, 1):
                    for e0 in (0, 1):
                        for r1 in (0, 1):
                            for c1 in (0, 1):
                                for s1 in (0, 1):
                                    for d1 in (0, 1):
                                        for e1 in (0, 1):
                                            total += 1
                                            codes = [
                                                appearance_code(r0, c0, s0),
                                                appearance_code(r1, c1, s1)]
                                            d_orig = [bool(d0), bool(d1)]
                                            eligible = [bool(e0), bool(e1)]
                                            d_new, force, n_swap = (
                                                allocate_d2_subset_swap(
                                                    codes, d_orig, eligible))
                                            orig_valid = int(
                                                eligible[0] and d_orig[0]) + int(
                                                eligible[1] and d_orig[1])
                                            new_valid = int(
                                                eligible[0] and d_new[0]) + int(
                                                eligible[1] and d_new[1])
                                            if orig_valid != new_valid:
                                                count_mismatch += 1
                                            should = False
                                            if (eligible[0] and eligible[1]
                                                    and d_orig[0] != d_orig[1]):
                                                on = 0 if d_orig[0] else 1
                                                off = 1 if d_orig[0] else 0
                                                should = (
                                                    codes[on] != codes[off]
                                                    and (codes[on] & codes[off])
                                                    == codes[off])
                                            swapped = bool(n_swap)
                                            if swapped != should:
                                                illegal += 1
                                            if swapped:
                                                swaps += 1
                                                if not (eligible[0] and eligible[1]):
                                                    ineligible_swap += 1
                                                m = (int(r0) + int(c0) + int(s0)
                                                     + int(d0))
                                                n = (int(r1) + int(c1) + int(s1)
                                                     + int(d1))
                                                m2 = (int(r0) + int(c0) + int(s0)
                                                      + int(d_new[0]))
                                                n2 = (int(r1) + int(c1) + int(s1)
                                                      + int(d_new[1]))
                                                if not (m2 * m2 + n2 * n2
                                                        < m * m + n * n):
                                                    sq_not_down += 1
                                                on = 0 if d_orig[0] else 1
                                                off = 1 if d_orig[0] else 0
                                                if not (force[on] is False
                                                        and force[off] is True):
                                                    illegal += 1
                                            else:
                                                if force != [None, None]:
                                                    illegal += 1
                                                if d_new != d_orig:
                                                    illegal += 1
    record('exhaustive_1024', total == 1024, {'total': total})
    record('legal_swaps_38', swaps == 38, {'swaps': swaps})
    record('valid_d2_count_invariant', count_mismatch == 0,
           {'mismatches': count_mismatch})
    record('square_sum_strictly_down', sq_not_down == 0,
           {'failures': sq_not_down})
    record('ineligible_never_swaps', ineligible_swap == 0,
           {'ineligible_swaps': ineligible_swap})
    record('swap_rule_matches_inclusion', illegal == 0, {'illegal': illegal})


def check_eligibility_matches_apply(record, le_cfg):
    image = _artificial_image(1)
    good = _eligible_mask()
    bad = _ineligible_mask()
    record('eligible_mask_true',
           surface_eligible_for_d2(good, le_cfg.MIN_AREA) is True)
    record('ineligible_mask_false',
           surface_eligible_for_d2(bad, le_cfg.MIN_AREA) is False)
    _, stats_good, _ = apply_local_exposure_once(
        image, good, None, le_cfg, 123, force_trigger=True)
    _, stats_bad, _ = apply_local_exposure_once(
        image, bad, None, le_cfg, 123, force_trigger=True)
    record('apply_triggers_on_eligible', bool(stats_good.get('triggered')))
    record('apply_rejects_ineligible',
           (not stats_bad.get('triggered'))
           and stats_bad.get('trigger_reason') == 'no_eligible_surface')


def check_force_trigger_semantics(record, le_cfg):
    image = _artificial_image(2)
    mask = _eligible_mask()
    seed = 2025
    gate = preview_d2_gate(seed, le_cfg.PROB)
    out_none, stats_none, _ = apply_local_exposure_once(
        image, mask, None, le_cfg, seed, force_trigger=None)
    out_replay, stats_replay, _ = apply_local_exposure_once(
        image, mask, None, le_cfg, seed)
    record('none_matches_default_path',
           np.array_equal(out_none, out_replay)
           and bool(stats_none['triggered']) == bool(stats_replay['triggered'])
           and bool(stats_none['triggered']) == bool(gate))
    out_false, stats_false, _ = apply_local_exposure_once(
        image, mask, None, le_cfg, seed, force_trigger=False)
    out_true, stats_true, _ = apply_local_exposure_once(
        image, mask, None, le_cfg, seed, force_trigger=True)
    record('force_false_disables',
           (not stats_false['triggered']) and np.array_equal(out_false, image))
    record('force_true_enables', bool(stats_true['triggered']))
    # Preview RNG must not change the later apply stream.
    _ = preview_d2_gate(seed, le_cfg.PROB)
    out_after, stats_after, _ = apply_local_exposure_once(
        image, mask, None, le_cfg, seed, force_trigger=None)
    record('preview_does_not_consume_apply_rng',
           np.array_equal(out_after, out_none)
           and bool(stats_after['triggered']) == bool(stats_none['triggered']))


def check_unswapped_matches_parent(record, parent_cfg, alloc_cfg):
    image = _artificial_image(3)
    mask = _eligible_mask()
    seed = 77
    parent_out, parent_stats, _ = apply_local_exposure_once(
        image, mask, None, parent_cfg.LOCAL_EXPOSURE, seed)
    alloc_out, alloc_stats, _ = apply_local_exposure_once(
        image, mask, None, alloc_cfg.LOCAL_EXPOSURE, seed, force_trigger=None)
    record('unswapped_matches_parent_pixels',
           np.array_equal(parent_out, alloc_out)
           and bool(parent_stats['triggered']) == bool(alloc_stats['triggered']))


def check_worker_parameter_passing(record, alloc_cfg):
    _init_worker(alloc_cfg)
    image = _artificial_image(4)
    chw = np.ascontiguousarray(image.transpose(2, 0, 1))
    box = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    scale = np.array([64.0, 64.0, 64.0, 64.0], dtype=np.float32)
    mask = _eligible_mask()
    seed = 99
    none_img, _, none_payload = _augment_one(
        chw, box, scale, seed, mask, None, {'style': False, 'deepaug': False,
                                            'rcmix': False}, None)
    false_img, _, false_payload = _augment_one(
        chw, box, scale, seed, mask, None, {'style': False, 'deepaug': False,
                                            'rcmix': False}, False)
    true_img, _, true_payload = _augment_one(
        chw, box, scale, seed, mask, None, {'style': False, 'deepaug': False,
                                            'rcmix': False}, True)
    none_stats = (none_payload or {}).get('d2') or {}
    false_stats = (false_payload or {}).get('d2') or {}
    true_stats = (true_payload or {}).get('d2') or {}
    record('worker_force_false_untriggered',
           not bool(false_stats.get('triggered')))
    record('worker_force_true_triggered', bool(true_stats.get('triggered')))
    replay_gate = preview_d2_gate(seed, alloc_cfg.LOCAL_EXPOSURE.PROB)
    record('worker_none_follows_original_gate',
           bool(none_stats.get('triggered')) == bool(replay_gate)
           or none_stats.get('trigger_reason') == 'no_eligible_surface')
    # Reverse order must not leak force_trigger across images.
    true_again, _, true_again_payload = _augment_one(
        chw, box, scale, seed, mask, None, {'style': True, 'deepaug': True,
                                            'rcmix': True}, True)
    none_again, _, none_again_payload = _augment_one(
        chw, box, scale, seed, mask, None, {'style': False, 'deepaug': False,
                                            'rcmix': False}, None)
    record('worker_order_independent',
           np.array_equal(true_img, true_again)
           and np.array_equal(none_img, none_again)
           and bool(((true_again_payload or {}).get('d2') or {}).get('triggered'))
           == bool(true_stats.get('triggered'))
           and bool(((none_again_payload or {}).get('d2') or {}).get('triggered'))
           == bool(none_stats.get('triggered')))
    record('worker_outputs_are_tensors',
           torch.is_tensor(none_img) and torch.is_tensor(false_img)
           and torch.is_tensor(true_img))


def check_prepare_allocation(record, alloc_cfg):
    dummy = _DummyAugmentor('cpu')
    pipeline = StyleBeforeAugment(
        alloc_cfg, style_augmentor=dummy, deepaugment=dummy,
        workers=1, device='cpu', seed=2025, prefetch=1)
    try:
        batch = 4
        images = torch.randint(0, 256, (batch, 3, 64, 64), dtype=torch.uint8)
        surfaces = torch.zeros((batch, 64, 64), dtype=torch.uint8)
        surfaces[0] = torch.from_numpy(_eligible_mask())
        surfaces[1] = torch.from_numpy(_eligible_mask())
        surfaces[2] = torch.from_numpy(_ineligible_mask())
        surfaces[3] = torch.from_numpy(_eligible_mask())
        targets = {
            'boundingbox': torch.tensor(
                [[0.0, 0.0, 64.0, 64.0]] * batch, dtype=torch.float32),
            'surface_map': surfaces,
            'keypoints': torch.zeros((batch, 11, 2), dtype=torch.float32),
        }
        style_mask = torch.tensor([True, False, True, False])
        deepaug_mask = torch.tensor([True, False, False, True])
        futures, _, _ = pipeline._prepare(
            images, targets, style_mask, deepaug_mask)
        results = [future.result() for future in futures]
        stats = pipeline.stats_since_reset()
        record('prepare_returns_batch', len(results) == batch)
        record('prepare_records_allocation',
               stats.get('allocation') == 'subset_swap'
               and int(stats.get('original_valid_d2', -1))
               == int(stats.get('actual_valid_d2', -2)))
        triggered = sum(
            1 for _, _, payload in results
            if payload and payload.get('d2') and payload['d2'].get('triggered'))
        record('prepare_worker_trigger_matches_plan',
               triggered == int(stats.get('actual_valid_d2', -1)),
               {'worker_triggered': triggered,
                'planned': stats.get('actual_valid_d2')})

        # Reconstruct the same gates _prepare used and require at least one
        # observed swap so force_trigger True/False actually travel to D2.
        found_swap = False
        swap_detail = None
        for trial in range(64):
            pipeline._batch_idx = trial
            rc_seeds = [pipeline._image_seed(trial, i) for i in range(batch)]
            rc_flags = rc_mix_active(
                rc_seeds, prob=float(alloc_cfg.AUGMENT.RANDOM_CONV_PROB))
            codes = [
                appearance_code(rc_flags[i], bool(deepaug_mask[i]),
                                bool(style_mask[i]))
                for i in range(batch)]
            d_orig = [
                preview_d2_gate(pipeline._image_seed(trial, i),
                                alloc_cfg.LOCAL_EXPOSURE.PROB)
                for i in range(batch)]
            eligible = [
                surface_eligible_for_d2(
                    surfaces[i].numpy(), alloc_cfg.LOCAL_EXPOSURE.MIN_AREA)
                for i in range(batch)]
            d_new, force, n_swap = allocate_d2_subset_swap(
                codes, d_orig, eligible)
            if n_swap <= 0:
                continue
            futures_s, _, _ = pipeline._prepare(
                images, targets, style_mask, deepaug_mask)
            results_s = [future.result() for future in futures_s]
            worker_flags = [
                bool(((payload or {}).get('d2') or {}).get('triggered'))
                for _, _, payload in results_s]
            expected = [bool(eligible[i] and d_new[i]) for i in range(batch)]
            found_swap = worker_flags == expected
            swap_detail = {
                'trial': trial, 'swaps': n_swap, 'force': force,
                'd_orig': d_orig, 'd_new': d_new, 'eligible': eligible,
                'worker': worker_flags, 'expected': expected,
            }
            pipeline.stats_since_reset()
            break
        record('prepare_swap_force_trigger_reaches_d2', found_swap, swap_detail)
        # Repeat with the same seed and a fresh pipeline.
        pipeline2 = StyleBeforeAugment(
            alloc_cfg, style_augmentor=dummy, deepaugment=dummy,
            workers=1, device='cpu', seed=2025, prefetch=1)
        try:
            futures2, _, _ = pipeline2._prepare(
                images, targets, style_mask, deepaug_mask)
            results2 = [future.result() for future in futures2]
            same = all(
                torch.equal(a[0], b[0]) for a, b in zip(results, results2))
            record('fixed_seed_reproducible', same)
        finally:
            pipeline2.close()
    finally:
        pipeline.close()


def check_parent_config_runs(record, parent_cfg):
    record('parent_allocation_default_off',
           str(parent_cfg.LOCAL_EXPOSURE.ALLOCATION) == 'off')
    transforms = build_transforms(parent_cfg, is_train=True, defer_online=False)
    record('parent_builds_d2_transform',
           getattr(transforms, '_local_exposure_transform', None) is not None)
    dummy = _DummyAugmentor('cpu')
    pipeline = StyleBeforeAugment(
        parent_cfg, style_augmentor=dummy, deepaugment=dummy,
        workers=1, device='cpu', seed=2025, prefetch=1)
    try:
        record('parent_pipeline_allocation_off',
               pipeline.d2_allocation == 'off')
        images = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
        surfaces = torch.from_numpy(
            np.stack([_eligible_mask(), _eligible_mask()], axis=0))
        targets = {
            'boundingbox': torch.tensor(
                [[0.0, 0.0, 64.0, 64.0]] * 2, dtype=torch.float32),
            'surface_map': surfaces,
            'keypoints': torch.zeros((2, 11, 2), dtype=torch.float32),
        }
        futures, _, _ = pipeline._prepare(
            images, targets,
            torch.tensor([False, True]), torch.tensor([True, False]))
        results = [future.result() for future in futures]
        record('parent_prepare_runs', len(results) == 2)
        stats = pipeline.stats_since_reset()
        record('parent_stats_omit_allocation_fields',
               'original_valid_d2' not in stats)
    finally:
        pipeline.close()


def check_config_diff(record, parent_cfg, alloc_cfg):
    parent_flat = _flatten_cfg(parent_cfg)
    alloc_flat = _flatten_cfg(alloc_cfg)
    keys = sorted(set(parent_flat) | set(alloc_flat))
    diffs = []
    for key in keys:
        if parent_flat.get(key) != alloc_flat.get(key):
            diffs.append(key)
    allowed = {'EXP_NAME', 'LOCAL_EXPOSURE.ALLOCATION'}
    unexpected = [key for key in diffs if key not in allowed]
    record('config_diff_only_allocation_and_exp_name',
           unexpected == [] and 'LOCAL_EXPOSURE.ALLOCATION' in diffs,
           {'diffs': diffs, 'unexpected': unexpected})
    record('alloc_cfg_subset_swap',
           str(alloc_cfg.LOCAL_EXPOSURE.ALLOCATION) == 'subset_swap')
    record('parent_randconv_prob_unchanged',
           float(parent_cfg.AUGMENT.RANDOM_CONV_PROB) == 0.75
           and float(alloc_cfg.AUGMENT.RANDOM_CONV_PROB) == 0.75)
    record('d2_prob_unchanged',
           float(parent_cfg.LOCAL_EXPOSURE.PROB) == 0.3
           and float(alloc_cfg.LOCAL_EXPOSURE.PROB) == 0.3)


def check_illegal_enable_rejected(record):
    rejected = False
    try:
        load_cfg(ALLOC_CFG, opts=['MODE', 'baseline'])
    except Exception:
        rejected = True
    record('subset_swap_requires_research_mode', rejected)


def check_local_exposure_wrapper(record, alloc_cfg):
    transform = LocalExposure(alloc_cfg.LOCAL_EXPOSURE)
    image = _artificial_image(5)
    mask = _eligible_mask()
    out_none = transform.apply(
        image, surface_map=mask, keypoints_px=None, sample_seed=11,
        force_trigger=None)
    stats_none = dict(transform.last_stats)
    out_false = transform.apply(
        image, surface_map=mask, keypoints_px=None, sample_seed=11,
        force_trigger=False)
    stats_false = dict(transform.last_stats)
    out_true = transform.apply(
        image, surface_map=mask, keypoints_px=None, sample_seed=11,
        force_trigger=True)
    stats_true = dict(transform.last_stats)
    record('wrapper_none_vs_false_true',
           bool(stats_false.get('triggered')) is False
           and bool(stats_true.get('triggered')) is True
           and stats_none.get('triggered') in (True, False)
           and out_none.shape == image.shape
           and out_false.shape == image.shape
           and out_true.shape == image.shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=OUT_DIR)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    results = {'ok': True, 'checks': {}}
    record = _record_factory(results)

    parent_cfg = load_cfg(PARENT_CFG)
    alloc_cfg = load_cfg(ALLOC_CFG)
    check_exhaustive_pairs(record)
    check_eligibility_matches_apply(record, alloc_cfg.LOCAL_EXPOSURE)
    check_force_trigger_semantics(record, alloc_cfg.LOCAL_EXPOSURE)
    check_unswapped_matches_parent(record, parent_cfg, alloc_cfg)
    check_local_exposure_wrapper(record, alloc_cfg)
    check_worker_parameter_passing(record, alloc_cfg)
    check_prepare_allocation(record, alloc_cfg)
    check_parent_config_runs(record, parent_cfg)
    check_config_diff(record, parent_cfg, alloc_cfg)
    check_illegal_enable_rejected(record)

    out_path = os.path.join(args.out, 'summary.json')
    with open(out_path, 'w') as handle:
        json.dump(results, handle, indent=2, default=str)
    print('wrote', out_path)
    if not results['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
