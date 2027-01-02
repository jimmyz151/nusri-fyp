'''Export existing training logs to TensorBoard event files.

Parses logs/<EXP>/train_*/train_rank0.log (the run with the most validation
lines) and writes scalars + key hyper-parameters to results/tensorboard/<category>/<EXP>.

This is read-only w.r.t. training artifacts. It does not modify train.py.
'''
from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import sys
from typing import Any, Dict, List, Optional

import yaml
from torch.utils.tensorboard import SummaryWriter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from utils.experiment_paths import probe_dir, record_dir, tensorboard_dir  # noqa: E402

OUT_ROOT = os.path.join(ROOT, 'results', 'tensorboard')

NUM = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'

# 与 src/train.py 的 TB_KEY_TAGS 保持一致：只导出关键曲线，避免面板堆积无关指标。
# 旧日志只解析得出其中一部分 tag；集合多出的条目只是放行，不会凭空生成数据。
KEY_TAGS = {
    'train/hmap',
    'train/hmap_gt',
    'train/hmap_kd',
    'train/r_main',
    'train/r_pair',
    'train/r_assign',
    'train/r_pair_weighted',
    'train/r_assign_weighted',
    'train/r_valid_pairs',
    'train/r_empty_pool_ratio',
    'train/r_assign_entropy',
    'train/r_midpoint',
    'train/r_midpoint_weighted',
    'train/r_midpoint_valid_pairs',
    'train/r_transport_delta_rms',
    'train/r_transport_source_rms',
    'train/r_transport_valid_pairs',
    'train/r_complement_positive_gain_rms',
    'train/r_complement_identity_change',
    'train/r_complement_conservation_error',
    'train/pair_main',
    'train/pair_position',
    'train/pair_assignment',
    'train/pair_position_weighted',
    'train/pair_assignment_weighted',
    'train/pair_valid_count',
    'train/pair_assignment_entropy',
    'train/affine_slope_norm',
    'train/s_base_rms',
    'train/s_delta_rms',
    'train/s_delta_over_base',
    'train/q_mse',
    'train/q_joint',
    'train/q_joint_weighted',
    'train/q_active_points',
    'train/q_valid_points',
    'train/q_multi_rate',
    'train/q_joint_over_mse',
    'train/dense',
    'train/dense_fg',
    'train/dense_frag',
    'train/dense_xyz',
    'train/dense_label_ms',
    'train/dense_raycast_ms',
    'train/dense_valid_count',
    'train/dense_fg_valid_count',
    'train/dense_frag_valid_count',
    'train/dense_xyz_valid_count',
    'train/dense_sample_count',
    'train/dense_empty_sample_ratio',
    'train/dense_empty_valid_sample_ratio',
    'train/dense_valid_pixel_ratio',
    'train/detail_feature_rms',
    'train/detail_gate_mean',
    'train/detail_gate_std',
    'train/detail_highpass_rms',
    'train/detail_injection_rms',
    'train/detail_decoder_rms',
    'train/detail_injection_ratio',
    'train/detail_projection_weight_norm',
    'train/geom_dir',
    'train/geom_pos',
    'train/geom_ori',
    'train/geom_weighted',
    'train/geom_over_r',
    'train/geom_global',
    'train/geom_global_weighted',
    'train/geom_ori_mixed',
    'train/geom_net_delta',
    'train/rot_main',
    'train/rot_projection',
    'train/rot_projection_over_main',
    'train/rot_effective_rank',
    'train/cad_readout',
    'train/cad_coord_loss',
    'train/cad_depth_loss',
    'train/cad_read_weighted',
    'train/cad_discrepancy_rms',
    'train/cad_injection_rms',
    'train/cad_feature_rms',
    'train/cad_min_relative_depth',
    'train/pair_direction_loss',
    'train/pair_direction_weighted',
    'train/pair_direction_cosine',
    'train/pair_direction_pred_norm',
    'train/rotation_ce',
    'train/rotation_weighted',
    'train/rotation_top1',
    'train/rotation_gamma_abs',
    'train/match_kl',
    'train/match_weighted',
    'train/match_valid_fraction',
    'train/match_pair_deg',
    'train/distill_eff_grad',
    'train/distill_teacher_share',
    'train/distill_grad_cos',
    'train/distill_grad_norm_gt',
    'train/distill_grad_norm_kd',
    'train/peak_memory_mb',
    'train/peak_memory_reserved_mb',
    'val/final_pose',
    'val/heat_eR',
    'val/heat_eT',
    'val/heat_eT_norm_HIL',
    'val/heat_pose',
    'val/heat_fail30',
    'val/heat_median_eR',
    'val/reject',
    'val/n',
    'val/n_valid',
    'val/coverage',
    'val/invalid_solve',
    'val/fail30_conditional_valid',
    'val/full_failure_rate',
    'val/dense_solver_accept_rate',
    'probe/final_pose',
    'probe/heat_eR',
    'probe/heat_fail30',
    'opt/lr',
    'opt/lr_base',
    'opt/lr_patch_embed',
    'opt/lr_block01',
    'opt/lr_block04',
    'opt/lr_block08',
    'opt/lr_block12',
    'opt/lr_norm',
    'opt/lr_heatmap',
    'opt/lr_geom_dir',
    'drift/patch_embed',
    'drift/block01',
    'drift/block02',
    'drift/block03',
    'drift/block04',
    'drift/block05',
    'drift/block06',
    'drift/block07',
    'drift/block08',
    'drift/block09',
    'drift/block10',
    'drift/block11',
    'drift/block12',
    'train/grad_norm',
    'train/clip_fraction',
    'train/roi_outside',
    'augment/cae_images',
    'augment/cae_option5',
    'augment/d2_trigger_rate',
    'augment/d2_saturation_rate',
    'augment/d2_underexposure_rate',
    'augment/d2_gradient_retention',
    'augment/d2_keypoint_damage',
    'augment/d2_keypoint_original_damage',
    'augment/d2_keypoint_new_damage',
    'augment/d2_keypoint_touched',
    'augment/d2_weighted_area_px',
    'augment/d2_brightness_abs_mean_support',
    'augment/d2_outside_foreground_weight_share',
    'augment/d2_region_area_frac',
    'augment/d2_region_compactness',
    'augment/d2_region_components',
    'augment/d2_stack_style_rate',
    'augment/d2_stack_deepaug_rate',
    'augment/d2_stack_rcmix_rate',
    'augment/d2_stack_any_rate',
    'augment/d2_direction_violation_rate',
    'augment/d2_outside_support_changed_px',
    'augment/d2_highlight_count',
    'augment/d2_reflectance_nonzero_rate',
    'augment/d2_reflectance_rms',
    'augment/d2_reflectance_abs_mean',
    'augment/d2_reflectance_conservation_error',
    'augment/d2_highlight_saturation_rate',
    'augment/d2_reflectance_A_mean',
    'midgeom/sample_count/block01',
    'midgeom/sample_count/block02',
    'midgeom/sample_count/block03',
    'midgeom/sample_count/block04',
    'midgeom/sample_count/block05',
    'midgeom/sample_count/block06',
    'midgeom/sample_count/block07',
    'midgeom/sample_count/block08',
    'midgeom/sample_count/block09',
    'midgeom/sample_count/block10',
    'midgeom/sample_count/block11',
    'midgeom/sample_count/block12',
    'midgeom/weight/block01',
    'midgeom/weight/block02',
    'midgeom/weight/block03',
    'midgeom/weight/block04',
    'midgeom/weight/block05',
    'midgeom/weight/block06',
    'midgeom/weight/block07',
    'midgeom/weight/block08',
    'midgeom/weight/block09',
    'midgeom/weight/block10',
    'midgeom/weight/block11',
    'midgeom/weight/block12',
    'midgeom/weight_entropy',
    'perf/ms_per_batch',
    'perf/epoch_seconds',
    'perf/samples_per_s',
    'perf/data_wait_ms',
    'perf/data_wait_ratio',
    'perf/timing_samples',
    'perf/batch_ms_median',
    'perf/batch_ms_p95',
    'perf/peak_memory_mb',
    'perf/peak_memory_reserved_mb',
}
SUMMARY_RE = re.compile(
    rf'Epoch\s+(\d+)/\d+\s+train summary.*?hmap\s+({NUM})(?:.*?seg\s+({NUM}))?')
VAL_OLD_RE = re.compile(
    rf'\* Time:\s*{NUM}\s*ms heat_eR\s+({NUM})\s*deg'
    rf'(?:.*?effi_eT\s+({NUM})\s*m)?.*?final_pose\s+({NUM})')
VAL_NEW_RE = re.compile(
    rf'Validation\s+(\d+)/\d+\s+summary.*?heat_eR\s+({NUM})\s*deg.*?final_pose\s+({NUM})')
LR_RE = re.compile(rf'Current epoch learning rate:\s*({NUM})')


def _f(x: Optional[str]) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except ValueError:
        return None


def pick_train_log(exp_dir: str) -> Optional[str]:
    best, best_n = None, -1
    for fp in glob.glob(os.path.join(exp_dir, 'train_*', 'train_rank0.log')):
        try:
            txt = open(fp, errors='ignore').read()
        except OSError:
            continue
        n = len(re.findall(r'heat_eR', txt))
        if n > best_n:
            best, best_n = fp, n
    return best


def parse_log(fp: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    pending: Dict[str, Any] = {}
    current_lr: Optional[float] = None
    for raw in open(fp, errors='ignore').read().replace('\r', '\n').split('\n'):
        m = VAL_NEW_RE.search(raw)
        if m:
            row = {'epoch': int(m.group(1)), 'val_heat_eR': _f(m.group(2)),
                   'val_final': _f(m.group(3)), 'lr': current_lr}
            row.update(pending)
            rows.append(row)
            pending = {}
            continue

        m = VAL_OLD_RE.search(raw)
        if m and 'heat_eR' in raw and 'Testing' not in raw:
            row = {'epoch': len(rows) + 1, 'val_heat_eR': _f(m.group(1)),
                   'val_effi_eT': _f(m.group(2)), 'val_final': _f(m.group(3)),
                   'lr': current_lr}
            row.update(pending)
            rows.append(row)
            pending = {}
            continue

        m = SUMMARY_RE.search(raw)
        if m:
            pending.update({'epoch': int(m.group(1)), 'train_hmap': _f(m.group(2))})
            if m.group(3):
                pending['train_seg'] = _f(m.group(3))
            # 逐 epoch 训练损失汇总中的几何辅助项（geom_*）一并解析。
            for key, value in re.findall(
                    rf'\|\s*(geom_[A-Za-z0-9_]+)\s+({NUM})', raw):
                pending['train_' + key] = _f(value)
            # MiDGeom-Detail detached scalar diagnostics (detail_*).
            for key, value in re.findall(
                    rf'\|\s*(detail_[A-Za-z0-9_]+)\s+({NUM})', raw):
                pending['train_' + key] = _f(value)
            # MiDGeom-CADFeedback / CADReadout loss components (cad_*).
            for key, value in re.findall(
                    rf'\|\s*(cad_[A-Za-z0-9_]+)\s+({NUM})', raw):
                pending['train_' + key] = _f(value)
            # R pair head loss/components from the epoch summary line.
            for key, value in re.findall(
                    rf'\|\s*(r_[A-Za-z0-9_]+)\s+({NUM})', raw):
                pending['train_' + key] = _f(value)
            # Pair-S detached shared-position scale diagnostics.
            for key, value in re.findall(
                    rf'\|\s*(s_[A-Za-z0-9_]+)\s+({NUM})', raw):
                pending['train_' + key] = _f(value)
            # Pair-Split / Pair-Affine shared loss components.
            for key, value in re.findall(
                    rf'\|\s*(pair_[A-Za-z0-9_]+)\s+({NUM})', raw):
                pending['train_' + key] = _f(value)
            for key, value in re.findall(
                    rf'\|\s*(affine_[A-Za-z0-9_]+)\s+({NUM})', raw):
                pending['train_' + key] = _f(value)
            # Joint-Q per-epoch components (q_*).
            for key, value in re.findall(
                    rf'\|\s*(q_[A-Za-z0-9_]+)\s+({NUM})', raw):
                pending['train_' + key] = _f(value)
            # Rotation-projection and Pair-Direction diagnostics.
            for key, value in re.findall(
                    rf'\|\s*(rot_[A-Za-z0-9_]+)\s+({NUM})', raw):
                pending['train_' + key] = _f(value)
            for key, value in re.findall(
                    rf'\|\s*(pair_direction_[A-Za-z0-9_]+)\s+({NUM})', raw):
                pending['train_' + key] = _f(value)
            # MiDGeom-CrossMatch retrieval loss diagnostics (match_*).
            for key, value in re.findall(
                    rf'\|\s*(match_[A-Za-z0-9_]+)\s+({NUM})', raw):
                pending['train_' + key] = _f(value)
            # MiDGeom-RotationCompetition detached scalars (rotation_*).
            for key, value in re.findall(
                    rf'\|\s*(rotation_[A-Za-z0-9_]+)\s+({NUM})', raw):
                pending['train_' + key] = _f(value)
            mm = re.search(rf'({NUM})\s*ms/batch', raw)
            if mm:
                pending['train_ms'] = _f(mm.group(1))
            continue

        if '* Time:' in raw and 'hmap' in raw and 'heat_eR' not in raw:
            mm = re.search(rf'\* Time:\s*({NUM})\s*ms', raw)
            if mm:
                pending['train_ms'] = _f(mm.group(1))
                for key, tag in (('hmap', 'train_hmap'), ('cls', 'train_cls'),
                                 ('box', 'train_box'), ('pose', 'train_pose'),
                                 ('seg', 'train_seg')):
                    mk = re.search(rf'(?<![A-Za-z]){key}\s+({NUM})', raw)
                    if mk:
                        pending[tag] = _f(mk.group(1))
                continue

        m = LR_RE.search(raw)
        if m:
            current_lr = _f(m.group(1))
    return rows


def exp_record_dir(exp: str) -> str:
    """Probe runs live under experiments/probes/<category>/<exp>; model runs under experiments/<category>/<exp>."""
    probe = probe_dir(ROOT, exp)
    return probe if os.path.isdir(probe) else record_dir(ROOT, exp)


def load_cfg(exp: str, log_fp: str) -> Dict[str, Any]:
    for p in (os.path.join(exp_record_dir(exp), 'config.yaml'),
              os.path.join(os.path.dirname(log_fp), 'config.txt')):
        if os.path.exists(p):
            try:
                with open(p) as f:
                    return yaml.safe_load(f) or {}
            except Exception:
                pass
    return {}


def _get(d: Dict[str, Any], path: str, default=None):
    cur: Any = d
    for k in path.split('.'):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def build_hparams(cfg: Dict[str, Any]) -> Dict[str, Any]:
    heads = _get(cfg, 'MODEL.HEAD.NAMES', []) or []
    hp = {
        'backbone': str(_get(cfg, 'MODEL.BACKBONE.NAME', '?')),
        'heads': '+'.join(heads) if isinstance(heads, list) else str(heads),
        'neck_norm': 'GN' if _get(cfg, 'MODEL.USE_GROUPNORM_BACKBONE', False) else 'BN',
        'output_ln': bool(_get(cfg, 'MODEL.BACKBONE.USE_OUTPUT_LN', False)),
        'lr': _get(cfg, 'TRAIN.LR', 0.0),
        'scheduler': str(_get(cfg, 'TRAIN.SCHEDULER', '?')),
        'lr_step': str(_get(cfg, 'TRAIN.LR_STEP', [])),
        'epochs': int(_get(cfg, 'TRAIN.END_EPOCH', 0) or 0),
        'batch_per_gpu': int(_get(cfg, 'TRAIN.IMAGES_PER_GPU', 0) or 0),
        'pretrain': str(_get(cfg, 'MODEL.BACKBONE.PRETRAINED', 'none')),
        'offline_texture': bool(_get(cfg, 'AUGMENT.APPLY_TEXTURE_RANDOMIZATION', False)),
        'online_texture': bool(_get(cfg, 'AUGMENT.ONLINE_TEXTURE', False)),
        'syncbn': bool(_get(cfg, 'DIST.SYNCBN', True)),
        'input': str(_get(cfg, 'DATASET.INPUT_SIZE', [])),
    }
    return hp


def read_metrics_csv(exp: str) -> Dict[str, float]:
    fp = os.path.join(exp_record_dir(exp), 'metrics.csv')
    out: Dict[str, float] = {}
    if not os.path.exists(fp):
        return out
    for line in open(fp):
        parts = line.strip().split(',')
        if len(parts) != 4 or parts[0] == 'domain':
            continue
        dom, head, metric, val = parts
        if metric == 'final_pose':
            out[f'{dom}_final'] = float(val)
    return out


def read_ladder(exp: str) -> List[Dict[str, float]]:
    candidates = [
        os.path.join(probe_dir(ROOT, exp), 'epoch_ladder.csv'),
        os.path.join(probe_dir(ROOT, exp), 'online_probe.csv'),
        os.path.join(record_dir(ROOT, exp), 'epoch_ladder.csv'),
    ]
    fp = next((p for p in candidates if os.path.exists(p)), None)
    rows: List[Dict[str, float]] = []
    if fp is None:
        return rows
    keys = None
    for line in open(fp):
        parts = line.strip().split(',')
        if keys is None:
            keys = parts
            continue
        try:
            rows.append({k: float(v) for k, v in zip(keys, parts) if v != ''})
        except ValueError:
            pass
    return rows


def export(exp: str) -> bool:
    log_fp = pick_train_log(os.path.join(ROOT, 'logs', exp))
    if not log_fp:
        return False
    rows = parse_log(log_fp)
    if not rows:
        return False

    cfg = load_cfg(exp, log_fp)
    out_dir = tensorboard_dir(ROOT, exp)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    writer = SummaryWriter(out_dir)
    for r in rows:
        step = r['epoch']
        for k in ('train_hmap', 'train_cls', 'train_box', 'train_pose', 'train_seg',
                  'train_q_mse', 'train_q_joint', 'train_q_joint_weighted',
                  'train_q_active_points', 'train_q_valid_points',
                  'train_q_multi_rate', 'train_q_joint_over_mse',
                  'train_detail_feature_rms', 'train_detail_gate_mean',
                  'train_detail_gate_std', 'train_detail_highpass_rms',
                  'train_detail_injection_rms', 'train_detail_decoder_rms',
                  'train_detail_injection_ratio',
                  'train_detail_projection_weight_norm',
                  'train_cad_readout', 'train_cad_coord_loss',
                  'train_cad_depth_loss', 'train_cad_read_weighted',
                  'train_geom_dir', 'train_geom_pos', 'train_geom_ori',
                  'train_geom_weighted', 'train_geom_over_r',
                  'train_geom_global', 'train_geom_global_weighted',
                  'train_geom_ori_mixed', 'train_geom_net_delta',
                  'train_r_main', 'train_r_pair', 'train_r_assign',
                  'train_r_pair_weighted', 'train_r_assign_weighted',
                  'train_r_valid_pairs', 'train_r_empty_pool_ratio',
                  'train_r_assign_entropy',
                  'train_r_midpoint', 'train_r_midpoint_weighted',
                  'train_r_midpoint_valid_pairs',
                  'train_r_transport_delta_rms',
                  'train_r_transport_source_rms',
                  'train_r_transport_valid_pairs',
                  'train_r_complement_positive_gain_rms',
                  'train_r_complement_identity_change',
                  'train_r_complement_conservation_error',
                  'train_match_kl', 'train_match_weighted',
                  'train_match_valid_fraction', 'train_match_pair_deg',
                  'train_rotation_ce', 'train_rotation_weighted',
                  'train_rotation_top1', 'train_rotation_gamma_abs',
                  'val_heat_eR', 'val_effi_eT', 'val_final', 'lr', 'train_ms'):
            v = r.get(k)
            if isinstance(v, (int, float)):
                tag = {'val_final': 'val/final_pose', 'val_heat_eR': 'val/heat_eR',
                       'val_effi_eT': 'val/effi_eT', 'train_ms': 'perf/ms_per_batch',
                       'lr': 'opt/lr'}.get(k, 'train/' + k.replace('train_', ''))
                if tag in KEY_TAGS:
                    writer.add_scalar(tag, v, step)

    ladder = read_ladder(exp)
    source_map = {
        'probe/eR_HIL': ('eR_HIL', 'heat_eR_HIL'),
        'probe/eT_norm_HIL': ('eT_norm_HIL', 'heat_eT_norm_HIL'),
        'probe/heat_pose': ('heat_pose',),
        'probe/seg_iou': ('seg_iou', 'segm_iou'),
        'probe/final_pose': ('final_pose',),
        'probe/heat_fail30': ('heat_fail30',),
        'probe/heat_median_eR': ('heat_median_eR',),
        'probe/reject': ('reject',),
    }
    for r in ladder:
        step = int(r.get('epoch', 1))
        for tag, keys in source_map.items():
            if tag not in KEY_TAGS:
                continue
            for k in keys:
                if k in r:
                    writer.add_scalar(tag, r[k], step)
                    break

    hp = build_hparams(cfg)
    writer.add_text('config/key_params', '\n'.join(f'{k}: {v}' for k, v in hp.items()))
    writer.add_text('config/yaml', '```yaml\n' + yaml.safe_dump(cfg, allow_unicode=True) + '\n```')
    metrics = read_metrics_csv(exp)
    if metrics:
        writer.add_text('final/full_test',
                        '\n'.join(f'{k}: {v}' for k, v in sorted(metrics.items())))
    writer.close()
    print(f'{exp}: {len(rows)} epochs -> {os.path.join(OUT_ROOT, exp)}')
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', default=None, help='only export this experiment')
    ap.add_argument('--force', action='store_true',
                    help='overwrite a directory that already has live TensorBoard data')
    args = ap.parse_args()
    os.makedirs(OUT_ROOT, exist_ok=True)
    exps = [args.exp] if args.exp else sorted(os.listdir(os.path.join(ROOT, 'logs')))
    n = 0
    for exp in exps:
        if not os.path.isdir(os.path.join(ROOT, 'logs', exp)):
            continue
        if os.path.exists(os.path.join(tensorboard_dir(ROOT, exp), 'LIVE')) and not args.force:
            print(f'{exp}: live TensorBoard exists, skip (use --force to overwrite)')
            continue
        if export(exp):
            n += 1
    print(f'exported {n} runs to {OUT_ROOT}')


if __name__ == '__main__':
    main()
