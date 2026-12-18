"""Collect the diagnostic JSONs into compact markdown tables.

Read-only: it never changes a result file.  Missing seeds are skipped, so the
same script works while a three-seed sweep is still running.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _init_paths
import diag_lib as D

SEEDS = (2025, 2026, 2027)
GROUPS = ('visible', 'backside', 'attachment')
CONDITIONS = ('clean', 'overexpose', 'shadow', 'blur', 'occlude',
              'box_shift_x10', 'box_scale09', 'overexpose_shadow',
              'blur_box_shift')
OCCLUSIONS = ('clean', 'occ_attachment', 'occ_other_attachment', 'occ_body',
              'occ_background')


def _load(path):
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def _seeds(root, name):
    out = {}
    for seed in SEEDS:
        path = Path(root) / f'seed{seed}' / name
        if path.is_file():
            out[seed] = _load(path) if path.suffix == '.json' else pd.read_csv(path)
    return out


def s1_clean(root):
    path = Path(root) / 'summary.json'
    if not path.is_file():
        return ''
    data = _load(path)
    lines = ['## S1 clean (existing three-seed .mat, 11,994 frames/seed)', '',
             '| group | dark err px | PCK@10 | PCK@0.05 |', '| --- | ---: | ---: | ---: |']
    for group in GROUPS:
        node = data['groups'][group]
        lines.append(f'| {group} | {node["dark_error_mean"]:.3f} | '
                     f'{node["pck_10_mean"]:.4f} | {node["pck_norm_005_mean"]:.4f} |')
    lines.append('')
    lines.append('| paired contrast | mean px |')
    lines.append('| --- | ---: |')
    for name, node in data['paired'].items():
        lines.append(f'| {name} | {node["mean_of_seed_means"]:.3f} |')
    lines.append('')
    return '\n'.join(lines)


def s1_stress(root):
    summaries = _seeds(root, 'summary.json')
    if not summaries:
        return '## S1 stress\n\nmissing\n'
    lines = ['## S1 stress (512 frames x fixed conditions)', '',
             '| condition | group | dark err px | PCK@10 | R@1@10 | R@3@10 |'
             ' confusion | F30 count/frames |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for condition in CONDITIONS:
        f30 = [(s['aggregate']['f30'][condition]['f30_count'],
                s['aggregate']['f30'][condition]['frames'])
               for s in summaries.values() if condition in s['aggregate']['f30']]
        for group in GROUPS:
            values = [s['aggregate']['conditions'][condition][group]
                      for s in summaries.values()
                      if group in s['aggregate']['conditions'].get(condition, {})]
            if not values:
                continue
            def mean(key):
                return float(np.mean([v[key] for v in values]))
            lines.append(
                f'| {condition} | {group} | {mean("dark_error_mean"):.3f} | '
                f'{mean("pck_10"):.4f} | {mean("r1_10"):.4f} | '
                f'{mean("r3_10"):.4f} | {mean("confusion_rate"):.4f} | '
                f'{sum(x[0] for x in f30)}/{sum(x[1] for x in f30)} |')
    lines.append('')
    return '\n'.join(lines)


def s2(root):
    summaries = _seeds(root, 'summary.json')
    frames = _seeds(root, 'per_frame.csv')
    if not summaries or not frames:
        return ''
    stresses = summaries[next(iter(summaries))]['stress']
    lines = ['## S2 attachment identity (occlusion x stress)', '']
    lines.append('| stress | occlusion | frames | target err px | competitor err px |'
                 ' comp ratio (median) | sym ratio (median) | confusion | F30 |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for stress in stresses:
        for occlusion in OCCLUSIONS:
            key = f'{stress}/{occlusion}'
            nodes = [s['aggregate']['conditions'][key] for s in summaries.values()
                     if key in s['aggregate']['conditions']]
            if not nodes:
                continue
            comp_median, sym_median = [], []
            for frame in frames.values():
                subset = frame[(frame['stress'] == stress)
                               & (frame['occlusion'] == occlusion)]
                comp_median.append(float(subset['comp_ratio'].median()))
                sym_median.append(float(subset['sym_ratio'].median()))
            def mean(key_name):
                return float(np.mean([n[key_name] for n in nodes]))
            lines.append(
                f'| {stress} | {occlusion} | {int(mean("frames"))} | '
                f'{mean("dark_error_target_mean"):.3f} | '
                f'{mean("dark_error_competitor_mean"):.3f} | '
                f'{np.mean(comp_median):.4f} | {np.mean(sym_median):.4f} | '
                f'{mean("confused_target_rate"):.4f} | '
                f'{int(mean("f30"))} |')
    lines.append('')
    lines.append('| stress | occlusion | target err delta | comp ratio delta |'
                 ' F30 delta (pp) |')
    lines.append('| --- | --- | --- | --- | --- |')
    for stress in stresses:
        for occlusion in OCCLUSIONS:
            key = f'{stress}/{occlusion}'
            if occlusion == 'clean':
                continue
            nodes = [s['aggregate']['paired'][key] for s in summaries.values()
                     if key in s['aggregate']['paired']]
            if not nodes:
                continue
            def mean(metric, field='mean'):
                return float(np.mean([n[metric][field] for n in nodes]))
            lines.append(
                f'| {stress} | {occlusion} | '
                f'{mean("dark_error_target"):+.2f} '
                f'[{mean("dark_error_target", "low"):+.2f},'
                f'{mean("dark_error_target", "high"):+.2f}] | '
                f'{mean("comp_ratio"):+.4f} | '
                f'{100 * mean("f30"):+.2f} '
                f'[{100 * mean("f30", "low"):+.2f},'
                f'{100 * mean("f30", "high"):+.2f}] |')
    lines.append('')
    lines.append('| stress | attachment - body | attachment - background |')
    lines.append('| --- | --- | --- |')
    for stress in stresses:
        block = {}
        for control in ('occ_body', 'occ_background'):
            nodes = [s['aggregate']['specificity'][stress][control]
                     for s in summaries.values()
                     if control in s['aggregate']['specificity'].get(stress, {})]
            if nodes:
                block[control] = (float(np.mean([n['mean'] for n in nodes])),
                                  float(np.mean([n['low'] for n in nodes])),
                                  float(np.mean([n['high'] for n in nodes])))
        if block:
            cells = [f'{block[c][0]:+.2f} [{block[c][1]:+.2f},{block[c][2]:+.2f}]'
                     if c in block else 'missing'
                     for c in ('occ_body', 'occ_background')]
            lines.append(f'| {stress} | {cells[0]} | {cells[1]} |')
    lines.append('')
    # F30 overlap: are the same frames flipping under every occlusion?
    lines.append('| stress | clean F30 | attachment F30 | body F30 |'
                 ' same frame (clean & attachment) |')
    lines.append('| --- | ---: | ---: | ---: | ---: |')
    for stress in stresses:
        counts, overlap = [], []
        for frame in frames.values():
            subset = frame[frame['stress'] == stress]
            flips = {occ: set(subset[(subset['occlusion'] == occ)
                                     & subset['f30']]['filename'])
                     for occ in ('clean', 'occ_attachment', 'occ_body')}
            counts.append((len(flips['clean']), len(flips['occ_attachment']),
                           len(flips['occ_body'])))
            overlap.append(len(flips['clean'] & flips['occ_attachment']))
        totals = np.sum(counts, axis=0)
        lines.append(f'| {stress} | {totals[0]} | {totals[1]} | {totals[2]} | '
                     f'{sum(overlap)} |')
    lines.append('')
    return '\n'.join(lines)


def alignment(root):
    path = Path(root) / 'audit.json'
    if not path.is_file():
        return ''
    data = _load(path)
    segmentation = data['segmentation']
    return '\n'.join([
        '## Alignment audit', '',
        f'- frames: {data["frames"]}',
        f'- crop roundtrip max: {data["crop"]["crop_roundtrip_px_max"]:.2e} px',
        f'- heatmap roundtrip max: {data["crop"]["heatmap_roundtrip_px_max"]:.2e} px',
        '- harness vs shipped crop max abs diff: '
        f'{data["crop_parity_with_dataset"]["crop_max_abs_diff"]}',
        '- CAE option 8 shift median: '
        f'{data["cae"]["option8_shift_only"]["shift_px_median"]:.2f} px',
        '- CAE random option shift median: '
        f'{data["cae"]["random_options"]["shift_px_median"]:.2f} px',
        f'- part interior mismatch: {segmentation["interior_mismatch_rate"]}',
        f'- part boundary distance: {segmentation["part_boundary_distance_px"]:.2f} px',
        f'- binary boundary distance: {segmentation["binary_boundary_distance_px"]:.2f} px',
        f'- best part shift: {segmentation["part_boundary_best_shift_mode"]}',
        ''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--s1', default='results/diagnostics/s1')
    parser.add_argument('--s1-clean', default='results/diagnostics/s1_clean')
    parser.add_argument('--s2', default='results/diagnostics/s2')
    parser.add_argument('--align', default='results/diagnostics/alignment')
    parser.add_argument('--out', default='results/diagnostics/tables.md')
    args = parser.parse_args()
    parts = [alignment(args.align), s1_clean(args.s1_clean),
             s1_stress(args.s1), s2(args.s2)]
    text = '\n'.join(part for part in parts if part)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
