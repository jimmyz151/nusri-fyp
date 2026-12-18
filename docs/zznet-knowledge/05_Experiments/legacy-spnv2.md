---
id: KB-05-003
title: SPNv2 方向（已放弃）
category: 05_Experiments
type: note
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [SPNv2, EfficientDet, BiFPN, ConvNeXt, UDP, SegROI, GTBBox, historical]
sources:
  - docs/knowledge/legacy-spnv2.md
  - experiments/legacy_spnv2/
  - configs/archive/legacy_spnv2/
related:
  - 02_Literature/spnv-lineage.md
  - 05_Experiments/legacy-spnv3.md
  - 05_Experiments/ablations-and-lessons.md
evidence_level: historical
---

# SPNv2 方向（已放弃）

2026-11 至 12-初的 SPNv2 分支（EfficientDet / BiFPN / ConvNeXt / UDP / SegROI / GTBBox）。全部关闭或放弃，只作历史经验。记录：`experiments/legacy_spnv2/`；配置：`configs/archive/legacy_spnv2/`；`results/tables/` 无 SPNv2 per-frame 结果，分数仅来自各 notes。

## 实验一览（legacy_spnv2/）

| Experiment | lightbox | sunlamp | synthetic | 状态 / 备注 |
| --- | ---: | ---: | ---: | --- |
| `SPNv2_baseline_v1_261113` | 0.153 | 0.270 | 0.023 | 自训练全帧基线；synthetic 为训练期 10% 验证 best |
| `SPNv2_GTBBox_v1_261118` | 0.069 | 0.158 | 0.007 | GT-box upper bound；无 detector，不 deployable |
| `SPNv2_UDP_v1_261119` | 0.279 | 0.309 | 0.020 | `DIST.SYNCBN=False` 口径不一致，仅留档 |
| `SPNv2_UDP_v2_261121` | — | — | — | 训练发散（hmap 95→NaN，NCCL timeout），void |
| `SPNv2_UDP_v2_261123` | 0.174 | 0.291 | 0.02 | 干净单变量（仅 `DATASET.UDP=True`），无收益，negative |
| `SPNv2_BiFPNConvNeXt_v1_261119` | 0.174 | 0.254 | 0.016 | ConvNeXt-T+BiFPN；不采用 |
| `SPNv2_BiFPNConvNeXt_v2_261122` | 0.183 | 0.386 | 0.024 | LN→GN 颈部三头；退化 |
| `SPNv2_BiFPNConvNeXt_v3_261123` | 0.212 | 0.348 | 0.020 | 去 efficientpose 双头；退化 |
| `SPNv2_SegROI_v1_261124_s1` | — | — | — | 运行中断，无 checkpoint/结果，放弃 |

指标为 `final_pose`（历史口径；与 S 线 `E_q*` 不可直接混表）。

## 可复用教训

1. **GT-box upper bound**（0.069 / 0.158）显著优于 self-trained baseline（0.153 / 0.270）：当时主瓶颈是 detector/box quality，不是 heatmap 精度。这直接支持 S 线先固定 Protocol A（GT RoI）研究 method line。
2. **UDP 重写必须 BN 口径一致**：v1 因 `DIST.SYNCBN=False` 与 baseline 不一致造成 0.279 的错误方向；干净对照 v2（261123）仍无收益（0.174/0.291 vs baseline 0.153/0.270）→ UDP 方向结项为 negative。
3. **换 backbone（EfficientDet→ConvNeXt+BiFPN）无收益**；堆叠 backbone 不 productive。
4. **两阶段 SegROI 从未跑通**；在 448 tight crop 上加 segmentation ROI 的收益不清楚。
5. `DIST.SYNCBN`、batch 定义 etc 属于 recipe confound；任何对比先确认单变量干净。

## 与 SPNv2→SPNv3 的关系

见 [02_Literature/spnv-lineage.md](../02_Literature/spnv-lineage.md)：SPNv2 失败经验促成 SPNv3 转向 ViT + keypoint RoI + 严格 spnv3 协议。
