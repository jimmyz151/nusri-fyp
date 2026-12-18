---
id: KB-05-000
title: 05_Experiments 索引与规则
category: 05_Experiments
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [experiments, ablations, probes, lessons, catalog, SPNv2, SPNv3, zznet-S]
sources:
  - experiments/INDEX.md
  - experiments/AGENTS.md
  - docs/zznet-knowledge/README.md
  - docs/zznet-knowledge/05_Experiments/baseline-s.md
  - docs/zznet-knowledge/05_Experiments/keypoints-line.md
related:
  - 05_Experiments/baseline-s.md
  - 05_Experiments/experiment-catalog.md
  - 05_Experiments/ablations-and-lessons.md
evidence_level: summary
---

# 05_Experiments 索引与规则

原始记录在 `experiments/<category>/<EXP_NAME>/{config.yaml,metrics.csv,notes.md}`（探针在 `experiments/probes/`），本目录只做索引、综述与经验总结，不改写测量数字。

## 文件地图

| 文件 | 内容 |
| --- | --- |
| [baseline-s.md](baseline-s.md) | 冻结基线配方/三 seed 数字、可靠性、`zznet_v1.1`、Stage 3/4 臂总览 |
| [baseline-b.md](baseline-b.md) | 历史 ViT-B/16 B 线：成绩与关闭的单变量方向 |
| [legacy-spnv2.md](legacy-spnv2.md) | SPNv2 方向（EfficientDet/BiFPN/ConvNeXt/UDP/SegROI/GTBBox） |
| [legacy-spnv3.md](legacy-spnv3.md) | SPNv3 复现历程（ViT-B v1–v5、ens、负结果） |
| [keypoints-line.md](keypoints-line.md) | 分割辅助关键点线 v1–v9.2（22 experiments + 8 probes） |
| [preprocess-line.md](preprocess-line.md) | FG_LOCK 前景锁定增强（negative collapse） |
| [probes.md](probes.md) | 28 个 probe 结论索引 |
| [experiment-catalog.md](experiment-catalog.md) | 近百条实验逐条目录（name / 日期 / 指标 / 结论） |
| [ablations-and-lessons.md](ablations-and-lessons.md) | 横向消融与可复用经验 |

## 实验分类（`experiments/`）

| 目录 | `EXP_NAME` 前缀 | 内容 | 目录数 |
| --- | --- | --- | ---: |
| `baseline_s/` | `zznet-S_` | S 线冻结基线、方法臂、三 seed 确认 | 19 |
| `baseline_b/` | `zznet_baseline` | 历史 ViT-B 线（原 v4.5）；14 个历史 controls 见 configs/archive 与历史 review | 1 |
| `legacy_spnv2/` | `SPNv2_` | SPNv2 方向，历史参考 | 9 |
| `legacy_spnv3/` | `SPNv3_` | SPNv3 各版本 | 13 |
| `reference/` | `official_offline` | 官方离线权重参照 | 1 |
| `line_keypoints/` | `zznet_keypoints_` | 分割辅助关键点线（仅记录/配置/结果） | 22 |
| `line_preprocess/` | `zznet_preprocess_` | FG_LOCK 线 | 1 |
| `probes/baseline_s/` | `zznet_probe_` | S 线诊断探针 | 7 |
| `probes/line_keypoints/` | `zznet_keypoints_`, `seg_ap_` | 分割线探针 | 8 |
| `probes/legacy_spnv3/` | 其它 | SPNv2/SPNv3 时期探针 | 13 |

> 目录数会随新增实验变化，以 `experiments/INDEX.md` 与磁盘为准。`line_keypoints` 与 `line_preprocess` 的权重未保留（原 worktree 于 2026-12-14 删除），重评需重写代码/重训。

## 记录规则（摘要）

- 一个 model experiment 目录只保留 `config.yaml`、`metrics.csv`、`notes.md`（可加 `epoch_ladder.csv`）；notes ≤20 行；结论先行；缺失数字写 `missing`。
- `EXP_NAME` 决定类别（`src/utils/experiment_paths.py:category_of()`）；新建实验必须新名字，resume 保留原名；不手工放到别的线路。
- 模型实验记录三域全量指标（lightbox / sunlamp / synthetic），含 `E_q*`、`E_t*`、`E_pose*`、`fail30`、`reject`、`n`；未跑域保留 `missing` 行。
- 方法臂另报 Params、FLOPs、同条件 latency（`cost.json`；缺失 `missing`）；辅助头保留在 forward 则计入推理成本。
- S 线权重固定 `model_final`；B 线历史 `model_best`；主表/历史表不混用。
- 每个 run 完成后由 `independent-reviewer` 在同一轮刷新 `notes.md`、`metrics.csv` 与 `docs/zznet-knowledge/00_Index/current-state.md`。
- 完整规则见 `08_Protocol/research-protocol.md` 与 `experiments/AGENTS.md`。
