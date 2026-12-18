---
id: KB-10-HIST-README-B-line-261213
title: "B 线历史成绩与结论（归档）"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/README-B-line_261213.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

# B 线历史成绩与结论（归档）

2026-12-13 归档。B 线（`zznet_baseline`，ViT-B/16）已被 zznet-S-baseline 主线取代，本文只作经验参考，不再执行。现行状态见 [README.md](../../README.md)，现行状态见 [review.md](../../docs/review.md)。

## 成绩表

synthetic 列是全量独立测试的 `final_pose`；SPNv2 行的 synthetic 来自各次笔记，部分是训练期 10% 验证。探针记录在 `experiments/probes/`，不并入下表。

| 实验 | lightbox | sunlamp | synthetic | 状态 |
| --- | ---: | ---: | ---: | --- |
| `official_offline` | 0.1415 | 0.2267 | 0.0267 | 官方离线权重参照 |
| `SPNv2_baseline_v1` | 0.1528 | 0.2698 | — | SPNv2 自训 baseline |
| SPNv2 GTBBox v1 | 0.069 | 0.158 | 0.007 | GT 框上界，无检测器 |
| SPNv2 UDP v1 | 0.279 | 0.309 | 0.020 | BN 口径不一致，仅留档 |
| SPNv2 UDP v2（261121） | — | — | — | 训练发散，作废 |
| SPNv2 UDP v2（261123） | 0.174 | 0.291 | 0.02 | UDP 干净对照，负结果结项 |
| SPNv2 BiFPNConvNeXt v1 | 0.174 | 0.254 | 0.016 | 骨干替换，不作为候选 |
| SPNv2 BiFPNConvNeXt v2 | 0.183 | 0.386 | 0.024 | 负结果 |
| SPNv2 BiFPNConvNeXt v3 | 0.212 | 0.348 | 0.020 | 负结果 |
| SPNv2 SegROI v1 | — | — | — | 废案，无结果 |
| SPNv3 v1 | 0.12890 | 0.13919 | 0.01398 | ViT 单阶段 baseline |
| SPNv3 v2 | 0.12011 | 0.14052 | — | keypoint RoI 重训 |
| SPNv3 v3 | 0.06175 | 0.08483 | 0.01137 | sigma=2 + 逐样本增强门控 |
| SPNv3 v3 seed2026 | 0.06863 | 0.08626 | 0.01156 | ens3 成员 |
| SPNv3 v3 seed2027 | 0.06716 | 0.08700 | 0.01150 | ens3 成员 |
| SPNv3 v4 | 0.06374 | 0.08614 | — | ens2 成员 |
| SPNv3 v4.1 | 0.07264 | 0.08549 | 0.01012 | 384 预训练，负结果 |
| SPNv3 v4.2 | 0.05954 | 0.13024 | 0.01153 | 打包改动，负结果 |
| SPNv3 v4.3_N | missing | missing | missing | 未开训 |
| SPNv3 v4.4 | missing | missing | missing | 仅 eps=1e-8，无三域表，负结果结项 |
| **zznet_baseline（B 线默认）** | **0.06139** | **0.08228** | **0.01062** | **B 线最佳单 session，仅作历史参考** |
| SPNv3 v5 | 0.06944 | 0.08243 | 0.01020 | ens2 成员 |
| SPNv3 ens2（v4+v5） | 0.06157 | 0.07648 | 0.00992 | 2-session 热图集成 |
| SPNv3 ens3（v3 三 seed） | 0.05960 | 0.07876 | 0.01026 | 3-session 热图集成 |

## 结论

- **zznet_baseline 是 B 线默认配方**（原 v4.5）：相对 v4，lightbox −3.7%、sunlamp −4.5%，是广谱小幅收益而非尾部运气；B 线最好的真实域单 session。它不代表 S 达标。
- **B 线真实域全局最好结果仍是集成**：ens2 `0.06157 / 0.07648`，ens3 `0.05960 / 0.07876`。2 个 session 已拿到大部分集成收益。成员权重已删除，分数留在上表和对应笔记。
- **以下方向为负结果，不并入默认**：v4.1（384 预训练 @448）、v4.2（GELU + eps 1e-8 + CAE p=0.05 打包）、v4.4（仅 eps 1e-8；无三域表）、v4.6_mask（出界通道 mask；训练日志只到启动，无可用指标）、v4.6_da（官方 DeepAugment 口径）、v4_rcfloat（上游 float RandConv）。
- **v4.6_da 没有实验目录和权重**。lightbox 数字只出现在旧 B 模板注释：seed 2025 epoch 30 为 0.06616，seed 2026 epoch 28 为 0.06311，对照 baseline 的 0.06139。sunlamp 与 synthetic 为 missing。
- **SPNv2 的 UDP、ConvNeXt、SegROI 方向均已结项/废案**。SPNv2 结果仅作历史记录。
- **主要剩余问题**：lightbox 近 180° 翻转集中在 heatmap 到 2D keypoint 这一步，正确峰存在，argmax 选到镜像对侧峰。与弱光强相关，因果性尚未验证，事后选峰不可修复。S 线仍保留为待验证假设，对应 [TODO-zznet-S-stage3_261215.md](TODO-zznet-S-stage3_261215.md) 的 `noflip` / `keep` 对照组。

## 历史分支

| 分支 | 用途 |
| --- | --- |
| `ViT` | ViT backbone |
| `ConvNeXt` | ConvNeXt backbone（历史） |
| `seg_train` | 分割训练（历史） |
| `seg_keypoint` | 分割与关键点联合训练（历史） |
