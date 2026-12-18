---
id: KB-10-HIST-INDEX
title: "docs/history 索引"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/INDEX.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

# docs/history 索引

2026-12-13 起，baseline 复现主线是 **zznet-S-baseline**（ViT-S/16，表 8 已追平，现冻结为方法研究的固定对照）。本目录保存被主线取代的 B 线与旧 S 复现材料，以及现行 TODO / review 的完整版存档；只读，不作为验收依据。

| 路径 | 内容 | 状态 |
| --- | --- | --- |
| `TODO-SPNv3-S_261213.md` | SPNv3-S 复现阶段的服务器计划与预检记录 | 存档，现行状态见 [review.md](../../docs/review.md) |
| `TODO-SPNv3-B_261213.md` | SPNv3-B 线的服务器计划 | 存档，已结项 |
| `review-SPNv3-B.md` | B 线代码审查与历史指标 | 存档，只作经验参考 |
| `review-zznet-S-full_261213.md` | zznet-S 代码审查的完整版（详细证据与推导） | 存档，精简版见 [review.md](../../review.md) |
| `TODO-zznet-S-full_261213.md` | zznet-S 计划的完整记录（含预检、日志、归因细节） | 存档，精简版见 [review.md](../../docs/review.md) |
| `TODO-zznet-S-repro_261214.md` | zznet-S 复现结项记录：三 seed 结果、可靠性、集成、训练记录、关闭的假设 | 存档，现行状态见 [review.md](../../docs/review.md) |
| `TODO-zznet-S-stage1_261214.md` | 阶段 1 协议登记结项记录：A/B/C 协议、解算条件、终点与记录口径、B0–B3 arm 与种子、预算、失败处理、冻结压力集 | 存档，现行状态见 [review.md](../../docs/review.md) |
| `TODO-zznet-S-stage3_261215.md` | 阶段 3 简单对照结项记录：B0–B3 与 `shift`/`noflip_shift`/`attw`/`attw12` 单模型结果、B3 关闭、`zznet_v1.1` 诊断重跑结论 | 存档，现行状态见 [review.md](../../docs/review.md) |
| `TODO-zznet-S-stage4-consistency_261216.md` | 阶段 4 表面一致性 C1/C2 结项记录（C2 否决关闭） | 存档，现行状态见 [review.md](../../docs/review.md) |
| `TODO-zznet-S-stage4-structure_261216.md` | 阶段 4 N2-A 多深度残差融合结项记录（否决关闭） | 存档，现行状态见 [review.md](../../docs/review.md) |
| `TODO-zznet-S-stage4-n3a_261217.md` | 阶段 4 N3-A 多深度金字塔融合结项记录（否决关闭） | 存档，现行状态见 [review.md](../../docs/review.md) |
| `README-B-line_261213.md` | B 线与 SPNv2 的完整成绩表、结论和历史分支 | 存档，README 已只保留 S 主线 |
| `r2_261213_manifest.txt` | 2026-12-13 r2 归档的代码锁定记录 | 存档 |
| `PATH-MAP_261214.md` | 2026-12-14 深度分类的旧→新路径对照（实验、配置、结果、代码改动） | 现行对照表 |

以下材料不在本目录，但仍属历史记录：

| 路径 | 内容 |
| --- | --- |
| `experiments/<category>/` | 每次运行的 `config.yaml`、`metrics.csv`、`notes.md`，含 B 线、SPNv2/SPNv3 与两条并入线路；分类见 [experiments/INDEX.md](../../experiments/INDEX.md) |
| `experiments/probes/<category>/` | 探针结论与证据数字 |
| `configs/archive/` | 旧实验 YAML，按 `baseline_b` / `legacy_spnv2` / `legacy_spnv3` / `line_keypoints` / `line_preprocess` / `misc` 分组 |
| `docs/knowledge/` | 三条线路的经验归纳，见 [../knowledge/INDEX.md](../knowledge/INDEX.md) |

## configs 归档对照

`configs/archive/<category>/<name>.yaml` 对应原来的 `configs/<name>.yaml`；原先放在本目录 `configs/` 下的旧配置已迁入 `configs/archive/`，本目录不再保留 YAML。逐条对照见 [PATH-MAP_261214.md](PATH-MAP_261214.md)。因此：

- `experiments/baseline_b/zznet_baseline/notes.md` 里的 `configs/zznet_baseline.yaml` 现位于 `configs/archive/baseline_b/zznet_baseline.yaml`。
- `experiments/legacy_spnv3/SPNv3_baseline_*/notes.md` 里的同名路径同样平移。
- 旧配置里的 `MODEL.BACKBONE.NAME`（`efficientdet_d*`、`convnext_bifpn`）和 EfficientPose / segmentation 头在代码清理后不再可运行。B 线权重不再保证重放，分数只保留在上表和历史结果文件里。
- 活跃配置只有 `configs/active/zznet-S-baseline.yaml`（主线）和 `configs/archive/legacy_spnv3/SPNv3_S_baseline_v1_261213.yaml`（旧 S 复现快照，不是主线）。
