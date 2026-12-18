---
id: KB-01-002
title: 姿态表示与指标定义
category: 01_Foundations
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [pose, quaternion, rotation-error, translation-error, E_q, E_pose, fail30, HIL]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - src/utils/metrics.py
  - src/engine/inference.py
related:
  - 00_Index/glossary.md
  - 08_Protocol/evaluation-and-statistics.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: primary
---

# 姿态表示与指标定义

## 1. 位姿表示

- 6D pose：rotation `q`（quaternion，标量归一化）+ translation `t`（metre）。
- Quaternion double cover：`q` 与 `-q` 表示同一旋转；角误差先取内积绝对值并 clamp 到 `[0,1]`：

$$e_q = 2\arccos\left(\min(1, |\langle \hat q, q\rangle|)\right)$$

  实现：`src/utils/metrics.py:_error_orientation_quaternion`（输入 `[qvec, qcos]`），deg / rad 由调用方转换。

- 平移误差与归一化平移：

$$e_t = \|\hat t - t\|_2, \qquad \bar e_t = \frac{e_t}{\|t\|_2}$$

  目录：`src/utils/metrics.py:error_translation`；`speed_score` 使用 `ē_t`。

## 2. HIL zeroing（SPEED+ 口径）

在 HIL 域（Lightbox / Sunlamp），按严格小于阈值独立归零：

| 项 | 阈值 | 处理 |
| --- | ---: | --- |
| angular error | `< 0.169°` | `e_q* = 0` |
| normalized translation | `< 0.002173` | `ē_t* = 0` |

实现：`src/engine/inference.py` / `src/utils/metrics.py:speed_score`（`applyThreshold`）；`TEST.SPEED_THRESHOLD_Q=0.169`、`TEST.SPEED_THRESHOLD_T=2.173e-3`。
Synthetic validation 与 SHIRT 使用 raw values（无星号，不套 HIL 阈值）。

## 3. 报告指标

| 指标 | 定义 | 单位 | 证据路径 |
| --- | --- | --- | --- |
| `E_q*` | HIL-zeroed rotation error 的均值（主精度） | degree ↓ | `mean_performance.txt` / `metrics.csv`：`Eq_star_deg` |
| `E_t*` | HIL-zeroed normalized translation 均值 | normalized ↓ | `metrics.csv`：`eT_norm_HIL_star` |
| `E_pose*` | `mean(e_q*[rad] + ē_t*)`（无量纲） | dimensionless ↓ | `metrics.csv`：`pose_star` |
| `fail30` | 原始 angular error `>30°` 的帧数 / 全量 `N` | share（%）↓ | `metrics.csv`：`fail30` / `fail30_count` |
| `reject` | 拒识帧数（strict spnv3 应为 0） | count | `metrics.csv`：`reject` |
| `n` | 全量分母；reject / 解算失败 / 非有限输出仍留在 `n` | count | `metrics.csv`：`n` |

- 主精度指标是 `E_q*`；位姿结论必须同时检查 `E_t*` 与 `E_pose*`。
- `heat_eR` / `heat_eT` / `heat_pose` 是中间量（部分未过 HIL threshold），不能直接与论文 Table 8 比较。
- `fail30` 是预登记的 severe-failure event；`>10°`、`>90°`、`>150°` 是描述量，不替代主终点。
- 失效率报告给出 count、share、percentage-point change、relative drop；rejections/failed solves/non-finite 不得从分母剔除，也不得填 0。

## 4. 统计与 CI

- 同 domain 按 `filename` 对齐；连续指标使用 same-frame paired bootstrap（固定 seed，10,000 resamples；差值 + 95% CI）；先算 per-seed diff 再平均。
- 二元逐帧事件使用 exact McNemar（rescued / newly failed）；重复 seed 不算独立样本。
- 多终点/多域检验用 Holm 校正（family-wise error 0.05）。
- 旧表沿用 `ddof=0`；新统计用 sample std（`n-1`），对比前先重算。完整规则见 `08_Protocol/evaluation-and-statistics.md`。

## 5. 各版本参照数字

| 版本 | lightbox `E_q*` | sunlamp `E_q*` | `fail30`（LB/SL） |
| --- | ---: | ---: | ---: |
| Paper SPNv3-S（Table 8） | 3.044° | 4.371° | missing |
| Frozen baseline（3-seed mean, ddof=0） | 3.088 ± 0.106° | 4.062 ± 0.090° | 0.964% / 1.433% |
| `zznet_v1.1`（3-seed mean, ddof=1） | 2.9423 ± 0.1173° | 3.9679 ± 0.1719° | 0.816% / 1.230% |
| D2-B / v1.9（3-seed mean, ddof=1） | 2.860 ± 0.043° | 3.425 ± 0.040° | 0.791% / 0.896% |

> 数字来源：`docs/zznet-knowledge/00_Index/current-state.md`、`experiments/baseline_s/*/metrics.csv`；详见 `05_Experiments/baseline-s.md` 与 `09_Paper/results-comparison.md`。
