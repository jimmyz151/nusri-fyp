---
id: KB-01-003
title: EPnP 与标准解算契约
category: 01_Foundations
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [EPnP, PnP, solver, plain-EPnP, RANSAC, failure-handling]
sources:
  - src/utils/postprocess.py
  - src/engine/inference.py
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
related:
  - 01_Foundations/udp-dark-heatmap.md
  - 08_Protocol/evaluation-and-statistics.md
  - 04_Diagnostics/p8-p10-p12.md
evidence_level: summary
---

# EPnP 与标准解算契约

## 1. 标准路径（进入主表）

固定链条（strict spnv3）：

```text
Image (1920x1200)
  → GT RoI: 11 GT keypoints min/max box → square → ×1.2 → 448x448 warp
  → zznet forward (1 pass) → 11×112×112 heatmaps
  → per-channel argmax (all 11 peaks, no confidence filtering)
  → Huang UDP + DARK subpixel refinement
  → heatmap → 448 pixel → original-image pixel
  → cv2.solvePnP EPnP, all 11 points
  → q, t → metrics
```

- 实现：`src/engine/inference.py` 调用 `src/utils/postprocess.py:solve_pose_from_heatmaps`。
- `threshold=None` 表示 spnv3 论文口径：**全部 11 个峰值参与 PnP**；无 confidence threshold、无点筛选、无 RANSAC、无 camera rejection、无 TTA。
- `use_ransac=False`、`camera_check=False` 在 strict spnv3 路径中由协议强制；命令行覆盖 `TEST.HEATMAP_THRESHOLD` / `TEST.PNP_RANSAC` 不能改变 strict 路径。
- 单模型、单次前向；不得用 ensemble / TTA / 目标域 adaptation 冒充单模型主表（只能分列诊断）。

## 2. Solver variants（单列，不进主表）

扩展 solver：multi-candidate、weighted solve、refinement / multi-hypothesis。若做，必须同时报告原解码可比项；不能兼容时单列。当前代码不实现扩展 solver。

## 3. 失败处理与异常

- 非有限 heatmap 或非有限得分：直接报错停止，不发布部分均值。
- PnP 失败 / 拒识 / 非有限输出：按帧留在 `n` 与 `fail30`；禁止填 0 或删除样本。
- 诊断中可记录 `pnp_fail`、`reject`、reprojection error；但它们不修改主表口径。
- 诊断证据：固定压力集上无 PnP 失败、无非有限输出、无 DARK 位移超过 448 对角线；`reprojection > 20 px` 仅在重度过曝+阴影条件出现 `653/16,896` 点（3.9%）。说明主误差在 heatmap 定位，不在 DARK/PnP 本身（见 `04_Diagnostics/`）。

## 4. 与论文口径的关系

- 论文 S 使用 11 点 all-peaks + UDP/DARK + plain EPnP；本项目 strict spnv3 复现同一路径。
- Historical B 线沿用 `model_best` 与 `final_pose`；S 线使用 `model_final` 与 `E_q*`/`E_pose*`/`fail30`，不要混用。
- `cv2.solvePnP` 的实现细节（迭代/epnp flags）以 `src/utils/postprocess.py:pnp` 为准；任何更换 solver 需显式单列并评估可比性。
