---
id: KB-04-010
title: K1 蒸馏训练前诊断（precheck / lambda sensitivity）
category: 04_Diagnostics
type: report
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [K1, distillation, teacher-student, lambda, precheck, gradient-probe, paused]
sources:
  - results/diagnostics/k1_precheck/summary.json
  - results/diagnostics/k1_precheck/manifest.json
  - results/diagnostics/k1_lambda_sensitivity/summary.json
  - src/tools/diagnostics/diag_k1_precheck.py
  - src/tools/diagnostics/diag_k1_lambda.py
  - experiments/baseline_s/zznet-S_baseline_v1.6_k1kd_261217_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v1.7_k1kd03_261217_seed2025/
related:
  - 07_Decisions/closed-directions.md
  - 04_Diagnostics/p1-p5.md
  - 05_Experiments/baseline-s.md
evidence_level: primary
---

# K1 蒸馏训练前诊断（precheck / lambda sensitivity）

对象：`zznet_v1.1` 三 seed（2025/2026/2027）teachers，弱增强/强增强视图；512 帧 synthetic train 子集（seed 20261217）；只读合成数据、无训练、无 HIL。脚本：`src/tools/diagnostics/diag_k1_precheck.py`、`diag_k1_lambda.py`。

## 1. 动机

K1（L4）假设：treat v1.1 三 seed ensemble 为 weak teacher、full-augmentation single model 为 strong student，用 heatmap MSE distillation `L = (L_gt + λ L_kd)/(1+λ)` 提升 cross-domain 稳健性。训练前诊断检查 teacher 可靠性与梯度尺度。

## 2. Teacher 性能（512 帧，train subset）

| Model | keypoint error mean px | heatmap MSE mean | `E_q*` | fail30 | J6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| seed2025 | 2.409 | 0.492 | 1.015° | 3 | 0 |
| seed2026 | 2.477 | 0.479 | 1.135° | 5 | 0 |
| seed2027 | 2.454 | 0.484 | 1.071° | 3 | 0 |
| ensemble | 2.241 | 0.395 | 0.966° | 2 | 0 |

- 三 teacher 均值 keypoint error 2.446 px、MSE 0.485；ensemble 更好（2.241 px、0.395、0.966°）。P4 显示强增强视图下 teacher 变差（见 `p1-p5.md`）。

## 3. Gradient probe 与 lambda sensitivity

- 训练前对 initialization 与 converged v1.1 seed 2025 两种 student 做梯度探针（FP32 mini-batch=4，32 帧；正式训练 BF16 batch=32；只用 ratio/cosine 解释）。
- lambda 候选 `[0.05, 0.1, 0.2, 0.3, 0.5, 1.0]`；解析 teacher share `λ||g_KD||/(||g_GT||+λ||g_KD||)`：
  - converged student：λ=0.1 → mean teacher_share 0.083；λ=0.3 → 0.213；λ=0.5 → 0.311；λ=1.0 → 0.474。
  - initialization student：λ=0.1 → 0.091；λ=0.3 → 0.230；λ=0.5 → 0.333；λ=1.0 → 0.499。
- 结论：λ=0.1/0.3 的 teacher 信号占比 <0.25，梯度不会压过 GT；预检通过，进入 K1-A (λ=0.1) / K1-B (λ=0.3) 训练。

## 4. 训练结果（记录于 decisions，不重复全文）

- K1-A（v1.6，λ=0.1）：LB 3.0904° / SL 4.2196° / SY 0.5667°；F30 68/44/3；相对 K0 seed 2025 HIL 两域退化、synthetic 小改善。
- K1-B（v1.7，λ=0.3）：LB 3.0093° / SL 3.8824° / SY 0.5685°；F30 61/39/3；仍 HIL 退化、两域方向不一致。
- 相对 v1.1 三 seed 均值：K1-A +0.148 / +0.252 / −0.011°；K1-B +0.067 / −0.086 / −0.009°。
- 2026-12-17 用户决定暂停 K1 与后续蒸馏变体；保留记录与权重，不补多 seed、不调 λ；固定压力集 `missing`（辅助诊断，非前置门槛）。状态：`paused`。

## 5. 边界

- 预检只证明 teacher 可用与梯度尺度合理，不保证真实域收益；K1 训练后 HIL 退化是实际 negative 信号。
- 该页为历史/归档笔记；重开需用户确认并给出新机制可证伪假设。
