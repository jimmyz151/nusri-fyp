---
id: KB-05-006
title: 前景锁定增强线（preprocess line / FG_LOCK）
category: 05_Experiments
type: note
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [preprocess-line, FG_LOCK, foreground-mask, augmentation, negative, collapse]
sources:
  - docs/knowledge/preprocess-line.md
  - experiments/line_preprocess/zznet_preprocess_v1_fgstyle_261203/
  - configs/archive/line_preprocess/
related:
  - 01_Foundations/augmentation.md
  - 07_Decisions/closed-directions.md
  - 04_Diagnostics/illumination-d2.md
evidence_level: historical
---

# 前景锁定增强线（preprocess line / FG_LOCK）

2026-12-03 → 12-04 从 `preprocess` worktree 并入（branch `preprocess`，commit `d6cc05a`）。一个训练 run：`zznet_preprocess_v1_fgstyle_261203`。记录：`experiments/line_preprocess/`；配置：`configs/archive/line_preprocess/`；结果：`results/tables/line_preprocess/`；log：`logs/zznet_preprocess_v1_fgstyle_261203/`。权重未复制，原 worktree 于 2026-12-14 删除，重评需重训。

## 1. 假设

B-line default 在 448 tight crop 上应用 DeepAugment、stylization、RandConv、RandAugment-5；若这些扰动也改写背景纹理，网络可能学到 spacecraft-irrelevant clues。因此用 binary foreground mask 将增强限制在 silhouette 内（`AUGMENT.FG_LOCK True`）；轮廓外保持同一 RoI crop 原像素：不做 random background swap、不加 seg head、不改推理。其余与 `zznet_baseline`（原 v4.5，ViT-B/16）一致：AdamW 1e-3 / wd 1e-4 / eps 1e-4，30 epochs，batch 32，BF16，strict spnv3，单 seed 2025。

## 2. 结果（仅 Lightbox）

来源：`results/tables/line_preprocess/zznet_preprocess_v1_fgstyle_261203/lightbox/`，n=6740，reject 0。

| Domain | `E_q*` [deg] | `E_t*` | `E_pose*` | `fail30` | n |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightbox | 28.88738 | 0.14863 | 0.65279 | 26.62% | 6740 |
| sunlamp | missing | missing | missing | missing | missing |
| synthetic | missing | missing | missing | missing | missing |

- 对照 B-line default `E_pose` 0.06139 → 本次 0.65279，恶化约 10×；中位 angular error 8.39°；`fail30` 由 `per_sample_performance.mat` raw angular error 重算。
- 训练末轮 synthetic validation `final_pose` 0.02 rad，**没有预警 collapse**。

## 3. 判定与教训

- **negative**：把增强锁在 silhouette 内只保留 interior appearance variation，移除了跨域需要的 texture diversity，导致 lightbox 崩坏。
- 单 seed、单 domain；只作经验，不是对 foreground-aware augmentation 的永久禁令。
- **关键教训**：synthetic validation alone 可以漏掉 real-domain collapse；开发用 synthetic validation，压力集验证机制（辅助诊断），Lightbox/Sunlamp 评价实际跨域效果，SHIRT 只在 freeze 后。

## 4. 与 D2 local exposure 的区别

D2-A/B 保持所有 background/global augmentations，仅添加成对局部曝光（D2-B: 真实表面；D2-A: 面积匹配的随机区域），不是 FG_LOCK 的变体。见 `04_Diagnostics/illumination-d2.md` 与 `07_Decisions/closed-directions.md`。
