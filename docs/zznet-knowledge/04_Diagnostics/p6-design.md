---
id: KB-04-009
title: P6 逐层关键点可解码性诊断（设计，未执行）
category: 04_Diagnostics
type: report
status: draft
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [P6, decodability, layer-probe, dynamic-depth, design-only]
sources:
  - docs/diagnostics/README.md
  - src/tools/diagnostics/diag_p6_probe.py
related:
  - 04_Diagnostics/p8-p10-p12.md
  - 06_Hypotheses/candidate-innovations.md
  - 09_Paper/missing-evidence.md
evidence_level: hypothesis
---

# P6 逐层关键点可解码性诊断（设计，未执行）

> 状态：仅有设计与入口代码 `src/tools/diagnostics/diag_p6_probe.py`；**未训练、未启动训练、未改网络/损失/配方、无结果产出**。待用户明确授权后再执行。

## 1. 设计要点

- 冻结 `zznet_v1.1` seed 2025 整个 Backbone（`eval()`）；一次冻结前向提取 Block 2/4/6/8/10/12 输出（0-based `[1,3,5,7,9,11]`），统一取各 Transformer Block 直接输出去 CLS，形状 `28×28×384`；Block 12 取最终 Backbone LayerNorm **之前**的原始 block 输出（归一化输入条件一致）。保留原模型 final norm + 原始 Heatmap Head 作参考对照（不与 Probe 同条件比较）。
- 每层独立、结构相同的 lightweight Probe：`Input LayerNorm → 2× stride-2 kernel-4 Deconv(128) → LayerNorm2d + GELU → 1×1 Conv(11 heatmaps) → MSE`；六个 Probe 从同一初始参数副本开始，不共享可训练参数/优化器状态，禁止跨 Probe 特征融合或梯度互传；共享一次冻结 backbone 前向。
- 训练条件：seed 2025、30 epochs、batch 32、AdamW + cosine、BF16、Synthetic train、完全相同 v1.1 增强；六 Probe 使用相同样本与同一次增强结果；固定 epoch 30，不按验证集挑各层 best epoch；报告收敛曲线以排除未收敛误判。
- 指标：PCK@5/10/20；R@1/R@3 候选峰；Unordered PCK；Identity Gap；J6；`E_q*`/`E_t*`/`E_pose*`/fail30；clean 与固定合成扰动性能差（仅辅助诊断、无否决权、无 HIL）；逐层错误重合/互补性；GT 辅助逐点最佳层 Oracle（仅诊断，不作正式模型结果，使用 GT 选每点最优层通道后跑标准解码与 EPnP）。

## 2. 边界

- P6 衡量**固定 Probe 条件下**的可解码性，不等同于该层全部信息量。
- 候选题结构判断表已在计划中预登记（Localization–Identification 解耦 Head、Keypoint-wise Dynamic Depth、几何保持特征通路、自适应逐点路由、或不再优先多深度融合），结果出来后按规则讨论，不自动立项。
- 与 P12 的区别：P12 测稳定性/身份近邻可分性，不测定位可解码性；P12 不构成否决 P6 的依据。

## 3. 当前缺口

- P6 结果 `missing`；任何论文/提案中不得把 P6 写成已执行证据。
- 若要执行：需用户确认（训练类 job），按 `08_Protocol/server-and-tensorboard.md` 与协议登记配置。
