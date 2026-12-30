"""Experiment taxonomy: where a run's config, records, weights and results live.

2026-12-14 layout. `experiments/`, `configs/` and `results/` are grouped by line so
that a run can be found from its `EXP_NAME` alone:

    experiments/<category>/<EXP_NAME>/{config.yaml,metrics.csv,notes.md}
    experiments/probes/<probe-category>/<NAME>/notes.md
    configs/active/<name>.yaml            (the only configs a new run may use)
    configs/archive/<category>/<name>.yaml
    results/tables/<category>/<EXP_NAME>/<domain>/
    results/tensorboard/<category>/<EXP_NAME>/

Categories:
    baseline_s       zznet-S-baseline, the frozen three-seed control
    baseline_b       the historical ViT-B line (`zznet_baseline`, formerly v4.5)
    legacy_spnv2     SPNv2 experiments, configs kept read-only
    legacy_spnv3     SPNv3 experiments and config snapshots
    line_keypoints   segmentation-assisted keypoint line, merged 2026-12-14
    line_preprocess  foreground-locked augmentation line, merged 2026-12-14
    reference        external or official reference runs (`official_offline`)

Unknown names fall back to `probes` so a scratch run never lands in a main table.
This module is stdlib-only: import it from `src/tools`, `src/train.py` or scripts.
"""
import os

BASELINE_S = 'baseline_s'
BASELINE_B = 'baseline_b'
LEGACY_SPNV2 = 'legacy_spnv2'
LEGACY_SPNV3 = 'legacy_spnv3'
LINE_KEYPOINTS = 'line_keypoints'
LINE_PREPROCESS = 'line_preprocess'
REFERENCE = 'reference'
PROBES = 'probes'

CATEGORIES = (BASELINE_S, BASELINE_B, LEGACY_SPNV2, LEGACY_SPNV3,
              LINE_KEYPOINTS, LINE_PREPROCESS, REFERENCE)

# Ordered: the first matching prefix wins. `zznet_baseline` must stay after the
# narrower `zznet-S_` / `zznet_keypoints_` / `zznet_preprocess_` prefixes.
_PREFIXES = (
    ('zznet-S_', BASELINE_S),
    ('zznet_keypoints_', LINE_KEYPOINTS),
    ('zznet_preprocess_', LINE_PREPROCESS),
    ('zznet_baseline', BASELINE_B),
    ('SPNv3_', LEGACY_SPNV3),
    ('SPNv2_', LEGACY_SPNV2),
)
_EXACT = {'official_offline': REFERENCE}

# Probe names are shorter than run names and carry their own three groups.
_PROBE_PREFIXES = (
    ('zznet_probe_', BASELINE_S),
    ('zznet_keypoints_', LINE_KEYPOINTS),
    ('zznet_preprocess_', LINE_PREPROCESS),
    ('seg_ap_', LINE_KEYPOINTS),
)


def category_of(exp_name):
    """Category for a training/test run such as `zznet-S_baseline_v1_261213_seed2025`."""
    if exp_name in _EXACT:
        return _EXACT[exp_name]
    for prefix, category in _PREFIXES:
        if exp_name.startswith(prefix):
            return category
    return PROBES


def probe_category_of(name):
    """Category under `experiments/probes/` for a probe or pilot run name."""
    for prefix, category in _PROBE_PREFIXES:
        if name.startswith(prefix):
            return category
    return LEGACY_SPNV3


def table_dir(result_dir, exp_name):
    """`results/tables/<category>/<EXP_NAME>`; pass `cfg.RESULT_DIR` as `result_dir`."""
    return os.path.join(result_dir, 'tables', category_of(exp_name), exp_name)


def tensorboard_dir(root, exp_name):
    """`results/tensorboard/<category>/<EXP_NAME>`."""
    return os.path.join(root, 'results', 'tensorboard', category_of(exp_name), exp_name)


def record_dir(root, exp_name):
    """`experiments/<category>/<EXP_NAME>`."""
    return os.path.join(root, 'experiments', category_of(exp_name), exp_name)


def probe_dir(root, name):
    """`experiments/probes/<probe-category>/<NAME>`."""
    return os.path.join(root, 'experiments', 'probes', probe_category_of(name), name)


def config_path(root, name):
    """Config file for `name`: `configs/active/` first, then the category archive."""
    active = os.path.join(root, 'configs', 'active', f'{name}.yaml')
    if os.path.isfile(active):
        return active
    archived = os.path.join(root, 'configs', 'archive', category_of(name), f'{name}.yaml')
    if os.path.isfile(archived):
        return archived
    # S-line YAML stems are not EXP_NAMEs, so they live under archive/baseline_s.
    baseline_s = os.path.join(root, 'configs', 'archive', BASELINE_S, f'{name}.yaml')
    if os.path.isfile(baseline_s):
        return baseline_s
    return archived


def table_dirs(result_dir):
    """Every existing `results/tables/<category>` directory, sorted."""
    base = os.path.join(result_dir, 'tables')
    if not os.path.isdir(base):
        return []
    return [os.path.join(base, c) for c in sorted(os.listdir(base))
            if os.path.isdir(os.path.join(base, c))]
