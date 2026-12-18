---
id: KB-04-009
title: P6 逐层关键点可解码性诊断
category: 04_Diagnostics
type: report
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [P6, decodability, layer-probe, dynamic-depth]
sources:
  - results/diagnostics/p6_probe/summary.json
  - results/diagnostics/p6_probe/convergence.csv
  - results/diagnostics/p6_probe/per_frame_clean_full.csv
  - results/diagnostics/p6_probe/per_frame_stress512.csv
  - results/diagnostics/p6_probe/layer_error_overlap_clean_full.csv
  - results/diagnostics/p6_probe/stress_minus_clean.csv
  - src/tools/diagnostics/diag_p6_probe.py
related:
  - 04_Diagnostics/p8-p10-p12.md
  - 06_Hypotheses/candidate-innovations.md
  - 09_Paper/missing-evidence.md
evidence_level: primary
---

# P6 逐层关键点可解码性诊断

对象：冻结 `zznet_v1.1`（seed 2025，arm `noflip_shift`，`model_final.pth.tar`）整个 Backbone；不训练/不改主模型，仅训练 6 个独立轻量 Probe 作诊断。Synthetic train/validation only，不读 HIL/SHIRT。证据：`results/diagnostics/p6_probe/{summary.json, convergence.csv, per_frame_clean_full.csv, per_frame_stress512.csv, layer_error_overlap_*.csv, stress_minus_clean.csv}`；脚本 `src/tools/diagnostics/diag_p6_probe.py`。启动：2026-12-18，30 epochs × 6 probes（单卡 0，约 5.5 h），完成 2026-12-19 00:33。

## 1. 设计要点

- 冻结 Backbone `eval()`；一次前向提取 Block 2/4/6/8/10/12 直接输出（0-based `[1,3,5,7,9,11]`），去 CLS，形状 `28×28×384`；Block 12 取最终 Backbone LayerNorm **之前**的原始输出。
- 每层独立、结构相同的 lightweight Probe（1,051,275 参数）：`Input LayerNorm → 2× stride-2 kernel-4 Deconv(128) → LayerNorm2d + GELU → 1×1 Conv(11 heatmaps) → MSE`；六个 Probe 同一初始副本，不共享参数/优化器/梯度，共享一次冻结 forward。
- 训练条件：seed 2025、30 epochs、batch 32、AdamW + cosine（1 epoch warmup）、BF16、相同 v1.1 增强；固定 epoch 30，不按验证集挑层/挑 epoch。strict spnv3 解码（GT RoI ×1.2、448 输入、11 点、UDP/DARK、plain EPnP、无过滤/RANSAC）。
- 验证：clean 全量 11,994 帧；stress 固定 512 帧 × 9 条件（辅助诊断，无否决权、无 HIL）；收敛曲线用固定 512 帧 clean 子集每 epoch 观测。
- 注意：原模型 final LayerNorm + 原 Heatmap Head 的参考对照未单独落盘；`zznet_v1.1` seed 2025 的 clean synthetic 报告 `E_q*` 0.5787° 可作跨条件参照，不与 Probe 同条件比较。

## 2. 收敛（固定 512 帧 clean，epoch 30）

- 6 层均收敛：epoch 30 相对 epoch 29 的 PCK@10 变化 ≤0.0009，train loss 变化 <0.02（`convergence.csv`）。
- 30 epochs 内可解码性单调随深度上升（PCK@10，%）：

| 层 | epoch 1 | epoch 10 | epoch 20 | epoch 30 | train loss (ep30) |
| --- | ---: | ---: | ---: | ---: | ---: |
| block2 | 1.3 | 34.1 | 38.9 | 40.2 | 11.33 |
| block4 | 13.8 | 54.7 | 58.7 | 59.5 | 10.02 |
| block6 | 32.5 | 73.2 | 75.6 | 76.6 | 7.67 |
| block8 | 57.8 | 85.3 | 87.3 | 87.7 | 5.46 |
| block10 | 87.1 | 96.3 | 97.2 | 97.4 | 3.37 |
| block12 | 99.0 | 99.3 | 99.4 | 99.4 | 2.20 |

## 3. Clean 全量（11,994 帧）

| 层 | PCK@5 | PCK@10 | PCK@20 | Unord@10 | IdentityGap@10 | R@1@10 | R@3@10 | `E_q` [deg] | `E_t` | `E_pose` | fail30 | J6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| block2 | 30.32% | 39.51% | 42.09% | 45.26% | −5.74 pp | 38.59% | 57.31% | 72.935 | 0.7164 | 1.9893 | 10,326 (86.1%) | 9,020 |
| block4 | 49.42% | 59.60% | 62.55% | 59.67% | −0.07 pp | 58.35% | 70.73% | 45.027 | 0.3579 | 1.1438 | 7,369 (61.4%) | 3,036 |
| block6 | 68.32% | 76.50% | 79.14% | 74.91% | +1.59 pp | 75.13% | 79.51% | 22.691 | 0.1511 | 0.5471 | 2,838 (23.7%) | 749 |
| block8 | 80.39% | 87.99% | 92.31% | 87.23% | +0.76 pp | 86.09% | 90.16% | 6.440 | 0.0441 | 0.1565 | 484 (4.04%) | 186 |
| block10 | 91.04% | 97.25% | 99.29% | 97.26% | −0.01 pp | 95.85% | 97.78% | 0.914 | 0.0057 | 0.0216 | 13 (0.108%) | 47 |
| block12 | 96.25% | 99.26% | 99.84% | 99.26% | −0.00 pp | 99.08% | 99.20% | 0.581 | 0.0038 | 0.0140 | 4 (0.033%) | 18 |

- 可解码性随深度单调上升；只剩最后两层（Block 10/12）接近完全可解码；Block 8 是过渡层（PCK@10 88.0%，仍有 20 帧级 J6 484 点、`E_q` 6.44°）。
- Block 12 Probe `E_q` 0.581°、fail30 4/11,994（0.033%）与 v1.1 seed 2025 正式模型 clean synthetic 0.579°、fail30 ~0.031% 量级一致（非严格同条件，仅作 sanity）。
- Identity Gap 在深层 ≈0（−0.01/+0.00 pp），浅层为负（Block 2 −5.74 pp，说明无序匹配优于本通道），即浅层 Probe 连“本通道定位正确”都远未达到，无证据支持把问题归为身份混淆。

## 4. 固定 512 帧压力条件（`E_q` [deg] / PCK@10 / fail30 帧数）

| 条件 | block2 | block4 | block6 | block8 | block10 | block12 |
| --- | --- | --- | --- | --- | --- | --- |
| clean | 73.23/40.2/433 | 46.54/59.5/339 | 24.39/76.6/132 | 6.36/87.7/20 | 0.81/97.4/0 | 0.52/99.4/0 |
| overexpose | 75.31/36.8/450 | 57.73/49.6/382 | 40.12/60.3/270 | 19.22/72.4/98 | 4.27/84.8/11 | 2.39/90.3/3 |
| shadow | 78.20/36.1/449 | 52.53/55.4/358 | 28.40/72.5/178 | 9.17/84.4/36 | 1.33/95.2/1 | 0.84/98.3/0 |
| blur | 91.61/25.9/489 | 72.17/39.8/440 | 35.73/60.7/216 | 14.44/78.6/64 | 1.80/92.0/1 | 1.11/96.9/0 |
| occlude | 72.84/37.9/446 | 50.98/53.5/359 | 31.58/67.6/212 | 12.83/78.5/50 | 2.31/90.4/2 | 1.40/95.2/1 |
| box_shift_x10 | 77.98/36.8/457 | 47.80/57.2/345 | 25.36/74.9/150 | 7.65/87.0/27 | 0.94/97.2/1 | 0.60/99.3/0 |
| box_scale09 | 75.42/37.9/450 | 47.17/58.1/328 | 25.34/75.0/143 | 7.47/86.4/25 | 0.92/96.5/1 | 0.52/99.0/0 |
| overexpose_shadow | 80.69/32.9/465 | 65.67/43.9/405 | 50.06/53.3/326 | 29.49/65.4/174 | 7.60/79.7/26 | 3.96/86.4/6 |
| blur_box_shift | 98.04/22.7/481 | 75.38/36.6/450 | 41.88/57.4/260 | 16.96/75.7/93 | 2.07/90.3/0 | 1.27/96.2/0 |

- 所有 9 个条件下逐层排序不变：Block 12 最优、Block 10 次之、逐层向浅递减；压力下深层性能下降但相对优势扩大（`overexpose_shadow`：block12 3.96° vs block10 7.60° vs block8 29.49°）。
- 退化幅度（Δ`E_q` vs 同 512 clean，`stress_minus_clean.csv`）：`overexpose_shadow` block12 +3.44°、block10 +6.80°；`blur` block12 +0.60°、block10 +1.00°；`overexpose` block12 +1.88°、block10 +3.46°。深层仍是所有条件下最可解码的一层。

## 5. 逐层错误重合 / 互补性（clean 全量 + 固定 512 压力集）

> 2026-12-19 复核更正：初版只看无条件的 bad 集合 Jaccard/嵌套率，把“浅层整体弱 → bad 集合大”误读为“无互补”，结论过悲观。下面以**深层失败点为条件**重算。

- **错误集合总体高度重合**（阈值 10 px）：Block 12 坏点中 80.6% 也被 Block 10 判坏、93.1% 被 Block 8 判坏；Block 10 坏点中 98.1% 被 Block 6 判坏（`layer_error_overlap_clean_full.csv`）。这反映浅层自身 bad 集合很大，不等于没有互补。
- **条件互补（clean 全量，Block 12 坏点 >10 px 共 978 点）**：任一浅层（block2–10）在 ≤10 px 内救回 **237 点（24.2%）**；任一浅层误差严格小于 Block 12 的有 **411 点（42.0%）**。逐层看：block10 救回 190（19.4%）、block8 67（6.9%）、block6 22（2.3%）、block4 13（1.3%）、block2 8（0.8%）。
- 更严阈值（>5 px，4,947 点）：任一浅层 ≤5 px 救回 1,168 点（23.6%）；严格更优 2,075 点（41.9%）。>20 px（214 点）：救回 43 点（20.1%）。
- **压力条件（固定 512 帧，Block 12 坏点 >10 px）**：`overexpose_shadow` 救回 78/764（10.2%）、严格更优 290（38.0%）；`overexpose` 72/548（13.1%）、更优 211（38.5%）；`blur` 36/172（20.9%）、更优 64（37.2%）；stress clean 12/35（34.3%）。
- **但逐帧救援有限**：Block 12 `E_q` >5° 的 43 帧中，仅 5 帧有浅层 `E_q` ≤5°（block10 5、block8 2、block6 1；best 均值 10.45° vs block12 16.48°）；>30° 的 4 帧中仅 1 帧被 block10 救到 ≤30°。逐帧 oracle（整帧选一层）均值 `E_q` 0.503° vs 0.581°，fail30 3 vs 4，使用 block12 70.3% / block10 24.0% / block8 5.2%。
- 判读：**点级互补是真实存在的**（深层坏点约 1/4 可由浅层在 10 px 内补回，约 4 成严格更优），不能写“互补几乎不存在”；但逐帧/姿态级救援有限，大部分深层失败帧所有层都失准。且本 Probe 为固定轻量结构（浅层 train loss 11.3 vs block12 2.2，存在欠拟合/容量混杂），浅层可解码性是被低估的下界。多深度融合仍可讨论，只是不再作为下一步最高优先级。

## 6. GT 辅助逐点最佳层 Oracle（仅诊断，非模型结果）

| 集合 | Oracle `E_q` [deg] | Oracle PCK@10 | Oracle fail30 | 层使用份额 (b2/b4/b6/b8/b10/b12) |
| --- | ---: | ---: | ---: | --- |
| clean 全量（11,994） | 0.444 | 99.44% | 2 | 1.6% / 3.3% / 7.6% / 13.7% / 23.1% / 50.7% |
| stress clean | 0.413 | 99.59% | 0 | 1.5% / 3.5% / 7.1% / 13.5% / 22.9% / 51.5% |
| overexpose | 1.673 | 91.55% | 1 | 1.9% / 4.4% / 7.1% / 11.7% / 21.7% / 53.3% |
| shadow | 0.638 | 98.70% | 0 | 2.0% / 3.6% / 7.2% / 13.4% / 22.4% / 51.5% |
| blur | 0.887 | 97.59% | 0 | 1.7% / 2.8% / 6.0% / 11.6% / 22.5% / 55.4% |
| occlude | 1.112 | 95.90% | 1 | 1.8% / 4.2% / 7.3% / 13.3% / 21.6% / 51.8% |
| box_shift_x10 | 0.504 | 99.49% | 0 | 1.5% / 3.7% / 7.7% / 13.8% / 23.3% / 50.0% |
| box_scale09 | 0.407 | 99.38% | 0 | 1.9% / 3.7% / 6.7% / 13.5% / 24.2% / 50.0% |
| overexpose_shadow | 2.797 | 87.82% | 3 | 2.8% / 4.8% / 7.4% / 11.4% / 21.4% / 52.2% |
| blur_box_shift | 1.016 | 97.03% | 0 | 1.5% / 2.4% / 6.3% / 11.8% / 22.6% / 55.3% |

- GT 逐点选层 Oracle 相对 block12：clean `E_q` 0.581°→0.444°（−0.137°，相对 −23.6%），fail30 4→2，PCK@10 99.26%→99.44%；`overexpose_shadow` 3.96°→2.80°（相对 −29.3%），fail30 6→3；`overexpose` 2.39°→1.67°（相对 −30.1%），fail30 3→1。
- 层使用份额 Block 12 约 50–55%、Block 10 约 22–24%、Block 8 约 11–14%，Block 2–6 合计 <20%。这是 GT 辅助的逐点上界，绝对增益温和但相对改善和 fail30 减半并非可忽略；不能当正式模型结果。

## 7. 判读与边界

- 在固定 lightweight Probe 条件下，关键点可解码性**随 ViT 深度单调增强，Block 10/12 已接近完全可解码**；浅层（Block 2–6）在本 Probe 下定位远不足（但 train loss 仍 10–11，不能排除容量/优化不足）；压力下排序不变。
- 逐层 bad 集合重叠高，但以深层失败为条件时点级互补约 24%（严格更优约 42%），逐点 Oracle 相对 block12 的 `E_q` clean −23.6%、overexpose_shadow −29.3%、fail30 减半 → 不能据此关闭多深度融合/逐点动态选层，只能说明其收益上限温和且需考虑 Probe 容量混杂。
- 该结果只说明“固定 Probe 下某层的可解码性”，不等同于该层全部信息量；浅层 Probe 存在容量/收敛混杂（train loss 仍 10–11），且点级互补约 24% 可救援，不能用它否决多深度融合/几何保持特征通路/表层光照等方向；也不把深层可解码性等同于深层鲁棒性（压力下深层 `E_q` 仍从 0.52° 升到 3.96°）。
- clean 全量 `E_t`/`E_pose` 仅由 Probe 标准解码得到（非正式模型指标）；`fail30` 是 raw angular error >30° 的帧数。
- 未执行：原模型 final LN + 原 Head 的同脚本参考对照未落盘（仅用 v1.1 报告值作跨条件参照）；未读 HIL/SHIRT。
