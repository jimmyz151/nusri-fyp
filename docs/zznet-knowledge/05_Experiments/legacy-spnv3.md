---
id: KB-05-004
title: SPNv3 复现历程（ViT-B 线 v1–v5、ens 与负结果）
category: 05_Experiments
type: note
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [SPNv3, ViT-B, keypoint-RoI, v3, v4, v5, ens3, historical, negative]
sources:
  - experiments/legacy_spnv3/
  - configs/archive/legacy_spnv3/
  - docs/zznet-knowledge/10_Archive/history/TODO-SPNv3-S_261213.md
  - docs/zznet-knowledge/10_Archive/history/TODO-SPNv3-B_261213.md
  - docs/zznet-knowledge/10_Archive/history/README-B-line_261213.md
  - docs/zznet-knowledge/10_Archive/history/review-SPNv3-B.md
related:
  - 02_Literature/spnv-lineage.md
  - 05_Experiments/baseline-b.md
  - 05_Experiments/baseline-s.md
evidence_level: historical
---

# SPNv3 复现历程（ViT-B 线 v1–v5、ens 与负结果）

这是 2026-11-26 → 12-13 的 ViT-B/16 SPNv3 复现线；12-13 后被 ViT-S `zznet-S-baseline` 取代为固定对照。数字为 `final_pose` / eR（历史口径），只作经验参考。

## 1. 版本阶梯（experiments/legacy_spnv3/）

| Experiment | 主变量 / 说明 | lightbox | sunlamp | synthetic | 判定 |
| --- | --- | ---: | ---: | ---: | --- |
| `SPNv3_baseline_v1_261126` | 严格 spnv3 + keypoint RoI 测试框（训练仍 mask 框） | 0.12890 | 0.13919 | 0.01398 | 旧权对照 |
| `SPNv3_baseline_v2_261127` | 训练 RoI 改 keypoint extent | 0.12011 | 0.14052 | — | RoI 重训对照 |
| `SPNv3_baseline_v3_261128` | keypoint-RoI + σ=2 + per-sample aug | 0.06175 | 0.08483 | 0.01137 | 主 session（seed 2021） |
| `..._v3_261128_seed2026` | same recipe seed 2026 | 0.06863 | 0.08626 | 0.01156 | 正常 seed 波动 |
| `..._v3_261128_seed2027` | same recipe seed 2027 | 0.06716 | 0.08700 | 0.01150 | 正常 seed 波动 |
| `..._v3_261128_ens3` | 3-seed heatmap average | 0.05960 | 0.07876 | 0.01026 | 诊断；未并入默认 |
| `SPNv3_baseline_v4_261128` | batch 级 CAE，seed 2025 | 0.06374 | 0.08614 | — | +3.2% / +1.5% vs v3 |
| `SPNv3_baseline_v4v5_ens2_261129` | v4+v5 heatmap average | 0.06157 | 0.07648 | 0.00992 | 诊断 |
| `SPNv3_baseline_v5_261129` | DeepAugment batch→per-image CAE weight perturbation | 0.06944 | 0.08243 | 0.01020 | 混合结果，未改善弱光尾部 |
| `SPNv3_baseline_v4.1_261130` | 224→384 pretrain@448 | 0.07264 | 0.08549 | 0.01012 | LB +14%，negative |
| `SPNv3_baseline_v4.2_261130` | GELU + eps 1e-8 + CAE p=0.05 bundle | 0.05954 | 0.13024 | 0.01153 | SL +51%，negative |
| `SPNv3_baseline_v4.3_N_261130` | RandAugment-N 筛选 | — | — | — | 未开训，无结果 |
| `SPNv3_baseline_v4.4_eps_261201` | eps 1e-4→1e-8 | — | — | — | 无三域测试，历史记为 negative |
| `official_offline`（reference） | 官方离线权重参照 | — | — | — | 参照配置 |

> 注：以上数字以 `experiments/legacy_spnv3/*/metrics.csv` 为准；历史表中最终默认演化为 `baseline_default` → `zznet_baseline`（v4.5，见 `baseline-b.md`）。

## 2. 关键结论

1. **keypoint-RoI 是最大单步收益**：v1 测试换 keypoint 框后 synthetic eR 1.168°→0.577°；v2 训练也用 keypoint extent 后 LB 降 6.8%，但 v3 组合（RoI 一致 + σ=2 + per-sample aug）才把 LB 0.120→0.062、SL 0.141→0.085（−48.6% / −39.6%）。
2. **σ=2 + per-sample augmentation + RoI 一致必须组合**；单独改一个项（v4.1 pretrain 分辨率、v4.2 bundle、v4.4 eps、v5 per-image CAE）多为 mixed/negative。
3. **Ensemble 稳定诊断收益**（ens3 LB −9.6% / SL −8.4% / SY −11.9% vs single mean），但多前向，只作诊断，不进单模型主表。
4. **迁移到 S 线**：这些结论促成 `zznet-S-baseline` 冻结（ViT-S/16 + ViTPose head + 相同增强/σ/UDP/DARK）；S 线复现 Table 8 后成为当前对照。
5. 历史权重多已删除；配置快照保留在 `configs/archive/legacy_spnv3/`，只读；旧 EfficientDet/ConvNeXt/seg 代码已清理。

## 3. 相关历史文档

- `docs/zznet-knowledge/10_Archive/history/TODO-SPNv3-S_261213.md`（SPNv3-S 服务器计划/预检）
- `docs/zznet-knowledge/10_Archive/history/TODO-SPNv3-B_261213.md`（SPNv3-B 服务器计划）
- `docs/zznet-knowledge/10_Archive/history/review-SPNv3-B.md`（B 线代码审查）
- `docs/zznet-knowledge/10_Archive/history/README-B-line_261213.md`（B 线与 SPNv2 完整成绩表）
- `10_Archive/history/` 保存归档副本/索引。
