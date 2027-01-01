---
id: KB-04-013
title: MiDGeom-H Counterfactual Crop 机制诊断
category: 04_Diagnostics
type: report
status: active
language: zh
created: 2026-12-31
updated: 2026-12-31
audience: [human, agent]
tags: [MiDGeom-H, counterfactual-crop, synthetic, mechanism, fail30]
sources:
  - results/diagnostics/midgeom_counterfactual_crop_261231/summary.json
  - results/diagnostics/midgeom_counterfactual_crop_261231/report.md
  - src/tools/diagnostics/diag_midgeom_counterfactual_crop.py
related:
  - 04_Diagnostics/p7-patch-phase.md
  - 00_Index/current-state.md
evidence_level: primary
---

# MiDGeom-H Counterfactual Crop 机制诊断

结论：情形 A。冻结 H seed 2025 在 Synthetic validation 上，没有出现朝向竞争姿态的稳定关键点身份偏移，也没有 Toward 相对正交对照的额外 `E_q*` 损失。不建议立即投入新的正式训练。

- 范围：只做机制存在性诊断；五窗口数字不进主表。
- Original 复现：n=11994，`E_q*` 0.596461°（历史 0.596417°），fail30 5，reject 0。
- Primary n=7996。`D_direction` mean -8.03e-5，95% CI [-1.41e-4, -1.97e-5]。
- Primary `D_angle` mean 0.000787°，95% CI [-0.00448, 0.00624]。
- Full 上四个干预窗口 `E_q*` 均高于 Original；Toward 0.6056° 低于 Away 0.6304°。
- 脚本：`src/tools/diagnostics/diag_midgeom_counterfactual_crop.py`。
- 原始输出：`results/diagnostics/midgeom_counterfactual_crop_261231/`。
