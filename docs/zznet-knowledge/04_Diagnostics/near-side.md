---
id: KB-04-004
title: 近侧视（near-side / grazing）严重失效复核
category: 04_Diagnostics
type: report
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [near-side, grazing, depth-gap, edge-angle, fail30, J6, stress, overexpose-shadow]
sources:
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - results/diagnostics/nearside/clean_summary.json
  - results/diagnostics/nearside_stress/stress_summary_overexpose_shadow.json
  - results/diagnostics/nearside_v11/
  - results/diagnostics/nearside_stress_v11/
  - src/tools/diagnostics/diag_nearside.py
related:
  - 04_Diagnostics/s1-visibility.md
  - 04_Diagnostics/illumination-d2.md
  - 05_Experiments/baseline-s.md
evidence_level: primary
---

# 近侧视（near-side / grazing）严重失效复核

对象：冻结 v1 三 seed 与 v1.1 seed 2025；全量干净 synthetic validation（11,994 帧/seed）与固定 2,048 帧 `overexpose_shadow` 压力集（manifest seed 20261215）。脚本：`src/tools/diagnostics/diag_nearside.py`。

## 1. 预注册分层

- 主分层：`depth_gap < 0.02 m`（0–3 与 4–7 两组平均相机系深度差）。
- 敏感性分层：GT 姿态平面法向与相机光轴夹角 `edge_angle = arccos(|n_cam,z|)`：`>=85°`（grazing）、`80–85°`、`<80°`。
- 同一图像重复三个 seed 不算独立样本：同时报告 frame×seed 事件与图像级“任一 seed F30”。

## 2. 全量干净 synthetic（已有 `.mat`，11,994 帧/seed，三 seed）

- 共 9 次 F30（每 seed 3），仅 4 张独立图像；`depth_gap<0.02 m` 的 754 张图（6.29%）**零 F30**；其余 11,240 张有 4 张任一 seed F30（0.036%）。
- 结论：干净条件下近侧视没有 F30 集中。

## 3. 固定 2,048 帧压力复核（`overexpose_shadow`）

### v1 三 seed

- 78 次 F30（27/23/28，事件率 1.27%）；40 张独立图像任一 seed F30（1.95%），其中 16/10/14 张分别翻 1/2/3 个 seed。
- 近侧视 128 张（6.25%）中 10 张任一 seed F30（图像级 7.81%），贡献 18/78 事件（23.08%）与 10/40 失败图（25%）；其余 1,920 张 30 张任一 seed F30（1.56%），风险比 5.0、Fisher p=1.09e-4。
- 连续分层：`0.02–0.10 m` 18/513=3.51%（vs 其余 1.43%，RR 2.45，p=0.0053）；`>=0.10 m` 12/1,407=0.85%（p=6.9e-7）。
- `edge_angle>=85°` 12/176=6.82%（vs 其余 1.50%，RR 4.56，p=7.35e-5）；80–85° 10/160=6.25%，方向一致。
- 失败形态：18 次近侧视 F30 中 16 次同时 J6，另 2 次有 5 个点 DARK >10 px；近侧视 F30 帧三组平均 DARK 误差 121/109/142 px。**是多点共同失败，不是单个附件点**。

### v1.1 seed 2025

- 全量干净 F30 3 次（0.025%）；近侧视 754 帧 1 次（0.13%），其余 2/11,240（0.018%），干净集无强集中。
- 压力集 F30 27/2048=1.32%（与 v1 seed 2025 相同）；近侧视 5/128=3.91% vs 其余 22/1920=1.15%，RR 3.41、p=0.023；`edge_angle>=85°` 9/176=5.11% vs 18/1872=0.96%，RR 5.32、p=2.5e-4；23/27 事件伴随 J6。
- 方向与 v1 三 seed 一致（单 seed 证据，不能逐位等同三 seed 均值）。

## 4. 判读与限制

- 近侧视 F30 集中现象在 2,048 帧同条件压力集稳定复现，且只在复杂光照压力下出现（全量干净几乎为零）；但仍是合成压力集内相关性证据，`depth_gap`/`edge_angle` 与投影面积、遮挡、距离等混杂尚需进一步分层，不能直接声称因果或直接上姿态加权训练。
- 近侧视失败是多点共同失败，不能只归因于附件点；修正 F30 需同时改善多点定位/整体姿态语义。
- 证据边界：v1 为三 seed，v1.1 为 seed 2025 单模型；HIL 未重新推理；压力集自 2026-12-18 起仅辅助诊断、无否决权。
