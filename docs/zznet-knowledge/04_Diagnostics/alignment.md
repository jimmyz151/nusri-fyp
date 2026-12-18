---
id: KB-04-001
title: 对齐审计（D1）：crop / keypoint / heatmap / CAE / labels
category: 04_Diagnostics
type: report
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [alignment, geometry, crop, keypoint, UDP, heatmap, CAE, segmentation-mask, face-topology]
sources:
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - results/diagnostics/alignment/audit.json
  - results/diagnostics/alignment_v11/audit.json
  - src/tools/diagnostics/diag_align.py
related:
  - 01_Foundations/camera-and-roi.md
  - 01_Foundations/udp-dark-heatmap.md
  - 04_Diagnostics/s1-visibility.md
evidence_level: primary
---

# 对齐审计（D1）：crop / keypoint / heatmap / CAE / labels

对象：冻结 v1 三 seed（v1 seed 2025 为主）与 v1.1 seed 2025 重跑；200 帧固定子集；结果 `results/diagnostics/alignment{,_v11}/audit.json`；脚本 `src/tools/diagnostics/diag_align.py`。

## 1. 几何往返

| 检查 | v1 / v1.1 结果 |
| --- | --- |
| GT keypoint 原图→448→原图往返最大误差 | `2.54e-13 px` |
| UDP 热图 encode→argmax→decode 往返最大误差 | `8.04e-14 px` |
| 诊断裁剪 vs `ROISPEEDPLUSDataset` 裁剪最大绝对差 | `1` uint8 LSB |
| 测试裁剪外点比例（×1.2） | `0` |

**结论**：A 协议 crop、keypoint normalization 与 heatmap target 数值一致；不存在裁剪/关键点错位。

## 2. CAE 增强（DeepAugment）

CAE 在 448 RoI crop **之后**运行；keypoint/heatmap target 不经过 CAE，没有坐标重采样。用 phase correlation 测 CAE 输出相对输入的纹理位移（448 px）：

| CAE option | v1 位移中位数 | v1 说明 | v1.1（noflip+shift） |
| --- | ---: | --- | --- |
| 0–4, 6–7 | 0.04–0.37 px | 基本空间对齐 | 随机 option 中位 0.07 px |
| 5（全局潜变量翻转） | 130.9 px | 翻转不是平移 | 全局翻转实际触发率 0（`SKIP_GLOBAL_FLIP=True`） |
| 8（shift-only，基线开启） | **3.57 px** p95 3.92 | 逐通道 latent shift 移动纹理 | **0.18 px**（`SHIFT_ONLY=False` 后不再走该路径） |

- option 8 的位移随权重重抽变化（另一次抽样 0.34 px），是分布而非常数。基线 `SHIFT_ONLY=True`、`SKIP_GLOBAL_FLIP=False` 时 option 8 在生效图里约占 1/9，CAE 本身 p=0.5，约 5.6% 训练 crop 受影响。
- **这是增强纹理位移，不是标签错位**；其因果影响由 Stage 3 `shift` / `noflip` 单变量对照检验（结果见 `05_Experiments/baseline-s.md`）。
- v1.1 对齐复核确认：`SKIP_GLOBAL_FLIP=True` 与 `SHIFT_ONLY=False` 按预期生效，几何/标签不变。

## 3. 分割标签与部件身份

| 检查 | 结果 |
| --- | --- |
| part mask 与 crop affine 的全局最佳平移 | `(-0.05, -0.15) px`，众数 `(-1, -2)` |
| 最佳平移后 keypoint 到部件边界平均距离 | `6.99 px`（零平移 `7.30 px`） |
| keypoint 到二值前景边界平均距离 | `9.65 px`（最佳平移 `9.41 px`） |
| 单像素部件类别与 mask 窗口多数类一致率 | `73.3%`（内部 74.7%，部件边界 69.2%） |

- keypoint 8/9/10 的部件类别份额：antenna1 88.2% / antenna2 91.3% / antenna3 90.1%；0–3 主要 solar（61–84%），4–7 主要 body（78–88%）；mesh 最近面标签独立确认 0–3=solar、4–7=body、8/9/10=antenna1/2/3。
- **结论**：部件身份映射成立（8→3, 9→4, 10→5）；mask 全局对齐但边界距角点约 7–10 px，单像素类别会频繁翻转；分割监督应使用连通域/邻域而不是 keypoint 单像素标签。

## 4. 面点拓扑

| 组 | 点 | 平面法向 | 平面残差 | 边长（长×宽） | 对角线 |
| --- | --- | --- | ---: | ---: | ---: |
| 上平面 | 0–3 | `+z` | 0 m | 0.77 m × 0.74 m | 1.068 m |
| 下平面 | 4–7 | `-z` | 0 m | 0.74 m × 0.568 m | 0.933 m |
| 平面间距 | — | — | — | — | 0.3221 m |

- `results/diagnostics/alignment*/audit.json` 的旧字段 `side_m` 实际是点集包围盒对角线（即上表“对角线”列），不是边长；`diag_align.py` 已改为输出 `side_lengths_m` 与 `diagonal_m`。
- 0–3 与 4–7 是两组严格共面四点（solar-panel side / body deck），法向相反。S1 旧“可见/背面”按相机系平均深度对两组排序；实际硬遮挡由 mesh ray casting 单独记录（见 `s1-visibility.md`）。

## 5. 边界与后续

- 对齐审计只证明几何/标签一致性，不证明方法收益；CAE 影响由 Stage 3 实验验证。
- 审计使用 200 帧固定子集，不代表所有样本，但几何是确定性的。
- 关键点/热图往返误差与数据集裁剪 1 LSB 差在 v1.1 重跑后保持一致。
