---
id: KB-10-HIST-PATH-MAP-261214
title: "旧→新路径对照（2026-12-14 深度分类）"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/PATH-MAP_261214.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

# 旧→新路径对照（2026-12-14 深度分类）

本次把 `experiments/`、`configs/`、`results/` 按线路分组，并把 `keypoints` / `preprocess` 两个 worktree 的记录并入。历史 `notes.md` 里的旧路径保持原文，本表是唯一解释来源。分类规则见 [src/utils/experiment_paths.py](../../src/utils/experiment_paths.py)。

## 实验记录

| 旧路径 | 新路径 |
| --- | --- |
| `experiments/zznet-S_baseline_v1_261213/` | `experiments/baseline_s/zznet-S_baseline_v1_261213/` |
| `experiments/zznet_baseline*/` | `experiments/baseline_b/<同名>/` |
| `experiments/SPNv2_*/` | `experiments/legacy_spnv2/<同名>/` |
| `experiments/SPNv3_*/` | `experiments/legacy_spnv3/<同名>/` |
| `experiments/official_offline/` | `experiments/reference/official_offline/` |
| `experiments/probes/zznet_probe_*/` | `experiments/probes/baseline_s/<同名>/` |
| `experiments/probes/<其它 13 个>/` | `experiments/probes/legacy_spnv3/<同名>/` |
| `keypoints/experiments/zznet_keypoints_*/` | `experiments/line_keypoints/<同名>/` |
| `keypoints/experiments/probes/zznet_keypoints_v6_delta_261207/`、`seg_ap_*` 等 8 个 | `experiments/probes/line_keypoints/<同名>/` |
| `preprocess/experiments/zznet_preprocess_v1_fgstyle_261203/` | `experiments/line_preprocess/zznet_preprocess_v1_fgstyle_261203/`（本次新建：原目录缺失，由 `preprocess/results/tables/` 反推指标并补记） |

## 配置

| 旧路径 | 新路径 |
| --- | --- |
| `configs/zznet-S-baseline.yaml` | `configs/active/zznet-S-baseline.yaml` |
| `configs/zznet-S-ens3diag.yaml` | `configs/active/zznet-S-ens3diag.yaml` |
| `configs/zznet-S-shirt-eval.yaml` | `configs/active/zznet-S-shirt-eval.yaml` |
| `configs/SPNv3_S_baseline_v1_261213.yaml` | `configs/archive/legacy_spnv3/SPNv3_S_baseline_v1_261213.yaml` |
| `docs/history/configs/zznet_baseline*.yaml` | `configs/archive/baseline_b/<同名>` |
| `docs/history/configs/SPNv2_*.yaml` | `configs/archive/legacy_spnv2/<同名>` |
| `docs/history/configs/SPNv3_*.yaml` | `configs/archive/legacy_spnv3/<同名>` |
| `docs/history/configs/baseline.yaml`、`odr_*`、`official_*` | `configs/archive/misc/<同名>` |
| `keypoints/configs/zznet_keypoints_*.yaml` | `configs/archive/line_keypoints/<同名>` |
| `preprocess/configs/zznet_preprocess_v1_fgstyle_261203.yaml` | `configs/archive/line_preprocess/<同名>` |

`docs/history/configs/` 已清空并删除；[INDEX.md](INDEX.md) 里的对应说明已同步。

## 结果

| 旧路径 | 新路径 |
| --- | --- |
| `results/tables/zznet-S_*/` | `results/tables/baseline_s/<同名>/` |
| `results/tables/zznet_baseline*/` | `results/tables/baseline_b/<同名>/` |
| `results/tables/SPNv3_*/` | `results/tables/legacy_spnv3/<同名>/` |
| `results/tables/official_offline/` | `results/tables/reference/official_offline/` |
| `results/tables/<其它未分类>/` | 按 `category_of()` 规则落到对应类别 |
| `keypoints/results/tables/zznet_keypoints_*/` | `results/tables/line_keypoints/<同名>/` |
| `preprocess/results/tables/zznet_preprocess_v1_fgstyle_261203/` | `results/tables/line_preprocess/<同名>/` |
| `results/tensorboard/<EXP>/` | `results/tensorboard/<category>/<EXP>/` |
| `keypoints/results/tensorboard/zznet_keypoints_*/` | 未迁移（约 408K，随 worktree 一起删除） |
| `preprocess/logs/zznet_preprocess_v1_fgstyle_261203/` | `logs/zznet_preprocess_v1_fgstyle_261203/` |
| `results/review/<EXP>/` | `results/reference/<EXP>/` |

`legacy_spnv2/` 的 `tables/` 与 `tensorboard/` 从未产出，目录已删除。

## 代码改动

| 文件 | 改动 |
| --- | --- |
| `src/utils/experiment_paths.py` | 新增：`category_of()`、`table_dir()`、`tensorboard_dir()`、`record_dir()`、`probe_dir()`、`config_path()` |
| `src/tools/test.py` | 结果目录改用 `table_dir()` |
| `src/train.py` | 新实验冲突检查与 TensorBoard 目录改用新路径 |
| `src/tools/zznet_s.py` | 主配置指向 `configs/active/`；`folder()` 用 `table_dir()`；`identity()` 把仓库根 `speNet` / `zznet` 归一化成一个占位符再比对配置 |
| `src/tools/audit_spnv3.py`、`plan_spnv3.py`、`export_tensorboard.py`、`reviewer.py`、`shirt_eval.py` | 路径与默认配置改用新布局 |
| `src/tools/probe_feature_mirror.py`、`probe_style_mechanism.py` | 默认 `--perf-mat` 指向 `results/tables/legacy_spnv3/` |

`zznet_s.py` 的 `identity()` 仍对其余每一个键逐字节比对。归一化只消除仓库位置差异（训练记录里是 `/opt/data/private/speNet`），任何真正的配方改动照样失败。修复前 `report` 与 `ensemble` 都会直接报 `mismatched training run`。修复后 `report` 复跑得到 lightbox E_q* 3.08794、sunlamp 4.06161，与冻结值一致。

## 未移动内容

- 数据集 `/opt/data/private/SPEED+` 与 `logs/`（除 preprocess 那一份）保持原样。
- 2026-12-14 后续清理：`checkpoints/` 下 B 线（ViT-B/16）16 个实验目录与 `v4.5_gelu` 软链已删除（26.4G），只留 S 线三 seed 与 `pretrained/`；`src/`、`docs/zznet_s_261213_manifest.txt` 等已锁定的证据文件内容未改。
- `keypoints/`、`preprocess/` 两个 worktree 已于 2026-12-14 删除：记录、配置、结果已并入本仓库，31.7G 权重与 `keypoints/src` 独有源码（分割头、镜像排序、LoRA 等）未保留，重跑需按归档配置重写实现并重训。
- `src/`、`docs/zznet_s_261213_manifest.txt` 等已锁定的证据文件内容未改。
