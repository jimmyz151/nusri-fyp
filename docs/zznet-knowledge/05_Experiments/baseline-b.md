---
id: KB-05-002
title: 历史 B 线（zznet_baseline，ViT-B/16）
category: 05_Experiments
type: note
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [baseline-B, ViT-B/16, zznet_baseline, historical, single-variable-controls]
sources:
  - docs/zznet-knowledge/10_Archive/history/README-B-line_261213.md
  - docs/zznet-knowledge/10_Archive/history/review-SPNv3-B.md
  - experiments/baseline_b/zznet_baseline/
related:
  - 05_Experiments/baseline-s.md
  - 05_Experiments/legacy-spnv3.md
  - 05_Experiments/ablations-and-lessons.md
evidence_level: historical
---

# 历史 B 线（zznet_baseline，ViT-B/16）

B 线于 2026-12-13 被 `zznet-S-baseline`（ViT-S/16）取代。完整成绩表与审查见 `10_Archive/history/README-B-line_261213.md` 与 `review-SPNv3-B.md`；本节保留复用经验，数字只作历史参考，不能进 S 主表。

## 1. 为什么仍重要

- B 线是成熟的 ViT-B/16 recipe；S 线继承其 augmentation sequence、σ=2、per-sample gating 与 UDP/DARK decode。
- B 线做了大量单变量对照；S 线不必重复付出成本。

## 2. 默认配方与成绩

`zznet_baseline` = 原 v4.5，唯一改动是 head activation ReLU → GELU。strict spnv3，`model_best`：

| Domain | final_pose | eR |
| --- | ---: | ---: |
| lightbox | 0.06139 | 2.65389° |
| sunlamp | 0.08228 | 3.64502° |
| synthetic | 0.01062 | 0.43849° |

- 相对 v4：−3.7% / −4.5%，两域小幅收益，落在同 recipe seed 波动带内；真实域均值差 CI 相比 v4 跨 0。
- B 线 ~86M params（ViT-B/16），高于 25M 小模型参考；Params/FLOPs 如实报告，≤25M 只是 subset condition。

## 3. 已关闭单变量方向（历史）

| 方向 | 结果 / 判定 |
| --- | --- |
| 384 pretrain @448（v4.1） | lightbox 0.07264，退化，negative |
| GELU + eps 1e-8 + CAE p=0.05 bundle（v4.2） | sunlamp 0.13024，negative（不可单独归因） |
| eps=1e-8 only（v4.4） | 无三域表；方向结项 |
| Out-of-bounds channel mask（v4.6_mask） | 仅启动日志，无可用指标 |
| Official DeepAugment setting（v4.6_da） | lightbox 0.06616 / 0.06311 vs 0.06139 control；尾部翻转更多 |
| Upstream float RandConv（v4_rcfloat） | negative |
| SPNv2 UDP / ConvNeXt / SegROI / GTBBox | 已关闭/放弃；见 `legacy-spnv2.md` |

其他 B 线单变量记录（来自 `configs/archive/baseline_b/` 与历史）：`align_k2`、`align_k4`、`adameps`、`border0`、`debias`、`jitter02`、`krnj02`、`krnwarp`、`noreflect`、`posaa`、`rcfirst`、`rckernel`、`rcpaper` 等；多数为小效应或未形成两域一致收益，具体数字见 `docs/zznet-knowledge/10_Archive/history/` 与 `experiments/baseline_b/`/旧 review。不要把旧 probe 子集（如 sunlamp_probe400）与全量横向比较。

## 4. 对 S 线的教训

1. **先固定 Protocol A**：SPNv2 GT-box upper bound 显示 box quality 是大瓶颈，B 线继承 ViT/heatmap 配方后先在 keypoint RoI 下研究方法，避免把检测与位姿混在一起。
2. **增强链是经验资产**：B 线的 RC_mix/CAE/style/SomeOf 顺序被 S 线继承；但单独改某一项（GELU、eps、mask 等）效应多数 ≤1σ，说明不要靠微调单键追论文残差。
3. **B 线高容量不等于 S 线更好迁移**：B 线分数不能直接外推到 S；backbone/scale/recipe 不同的 keypoints 线也只能作为机制经验。
4. **历史保留**：B 线权重已删除/无法重放；只保留记录与 config 归档，不要在当前 repo 重训旧架构（EfficientDet/ConvNeXt/分割头已清理）。
