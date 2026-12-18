---
id: KB-04-002
title: S1 可见性/遮挡复核：从“背面点”到实际 ray occlusion
category: 04_Diagnostics
type: report
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [S1, occlusion, ray-casting, visibility, label-bug, recheck, attw]
sources:
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - results/diagnostics/s1_recheck/analysis.json
  - results/diagnostics/s1_recheck_v11/analysis.json
  - results/diagnostics/s1_clean/summary.json
  - src/tools/diagnostics/diag_s1_recheck.py
related:
  - 04_Diagnostics/alignment.md
  - 04_Diagnostics/s2-attachment.md
  - 07_Decisions/closed-directions.md
evidence_level: primary
---

# S1 可见性/遮挡复核：从“背面点”到实际 ray occlusion

对象：v1 三 seed 全量干净 `.mat` + 固定 512 帧压力表；复核脚本 `src/tools/diagnostics/diag_s1_recheck.py`；另以 v1.1 seed 2025 作单模型侧证（`results/diagnostics/s1_recheck_v11/`）。

## 1. 原 S1 的两个问题

1. **“可见/背面”不是可见性**：0–3 / 4–7 按两组四点平均相机系深度排序，近组叫 visible、远组叫 backside；脚本已计算 `ray_visible`（NeuS mesh 射线）却未用于分组。全量干净三 seed：近侧板 ray visible 96.1%、远侧板 60.1%、附件 85.0%（即遮挡 3.9% / 39.9% / 15.0%）。所以“背面点”混入 40% 实际被遮挡点。
2. **压力逐点表 `group` 列有 batch 标签复用 bug**：`diag_s1.py` 在 4 帧 batch 中把 batch 最后一帧 labels 写给所有帧（`labels[kp]` vs `meta['labels'][kp]`）；512 帧中 193 帧的 8 个角点标签整组翻转（附件标签不受影响）。已修复并重算 `results/diagnostics/s1/` 的 `per_point.csv`、`paired.json`、`summary.json`。

## 2. 重算结果（全量干净 v1 三 seed 均值，DARK px）

| 组 | 射线遮挡占比 | 原始均值 | 射线可见均值 | 射线遮挡均值 | 可见 >10 px | 遮挡 >10 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 近侧板（旧“可见”） | 3.9% | 1.473 | 1.382 | 3.703 | 0.44% | 5.43% |
| 远侧板（旧“背面”） | 39.9% | 1.914 | 1.473 | 2.580 | 0.35% | 1.57% |
| 附件 | 15.0% | 1.945 | 1.709 | 3.282 | 0.80% | 3.45% |

- 逐帧配对远−近：原始 `+0.441 px [0.416,0.465]`；射线可见 `+0.083 px`（三 seed 0.073 / 0.080 / 0.095，CI 均不含 0）；射线遮挡 `+0.439 px`。**原始差约 80% 来自遮挡组成**，不是远侧板内在退化。
- 全量干净 20.0% 点被遮挡，却占 `>10 px` 点的 **51.7%**、总 pixel error 的 31.8%；遮挡使各组 `>10 px` 比例升高约 4–12 倍。这是主漏 factor。
- 深度差分层：`<0.02 m` 遮挡率近/远 23.5% / 29.6%，`0.02–0.10 m` 7.2% / 31.2%，`>=0.10 m` 0.9% / 43.9%；层内可见均值近/远为 1.807/1.708、1.721/1.552、1.237/1.411。原“差值随景深分离增长”主要是遮挡率随深度差上升，不是投影尺度。

## 3. 压力集（修正标签后，三 seed raw 均值 / ray-visible 附件−角点）

- clean `1.40 / 1.82 / 1.86`（可见/远/附件），附件−角点 `+0.29 px`（可见点）。
- blur `2.82 / 3.40 / 3.71`，可见附件−角点 `+0.58`；`box_shift_x10` `1.59 / 2.03 / 2.61`（`+0.92`）；`blur_box_shift` `3.02 / 3.72 / 4.43`（`+1.10`）。
- `overexpose_shadow` raw `7.36 / 7.37 / 8.76`，raw 附件−角点 `+1.40`，但其中 ray-occluded 附件均值 21.26 px、可见角点 6.43 px；**控制可见性后附件 `>10 px` 比例 7.9% 低于可见角点 10.9%**。
- 附件差异主要由 10 号点驱动（clean 可见 1.71 vs 角点 1.26–1.52；blur 3.38 vs 2.42–3.16）。

## 4. v1.1 侧证（seed 2025）

- 原始远−近 `+0.418 px`、ray-visible `+0.088 px`；遮挡点占 `>10 px` 的 51.6%、总误差 31.6%；可见附件−角点 `+0.312 px`。
- 方向与 v1 一致；v1.1 为单 seed，数值不逐位等同三 seed 均值。

## 5. 结论与边界

- **撤回“L2 优先转向附件”** 与“背面点结构性退化”解释；`attw` 3.0 退化、`attw12` 1.2 在 lightbox 显著退化且附件无改善，均否决关闭。
- 实际遮挡角点误差显著更高（均值约 2 倍、`>10 px` 高数倍），如果重新定义 L2（从可见面推断被遮挡点），诊断目标应是**射线遮挡点**而不是深度命名的“背面”。
- 修改/使用该诊断时：必须区分 depth grouping 与 ray occlusion；压力点表必须用 per-frame labels（已修复）；v1.1 压力复核见 `docs/zznet-knowledge/10_Archive/diagnostics-full-report.md` §10。
