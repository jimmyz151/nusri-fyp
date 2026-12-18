---
id: KB-04-003
title: S2 附件身份/竞争峰诊断（维持关闭）
category: 04_Diagnostics
type: report
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [S2, attachment, occlusion, identity-confusion, competition, mirror-partner, F30]
sources:
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - results/diagnostics/s2/summary.json
  - results/diagnostics/s2_v11/summary.json
  - src/tools/diagnostics/diag_s2.py
related:
  - 04_Diagnostics/s1-visibility.md
  - 07_Decisions/closed-directions.md
  - 05_Experiments/keypoints-line.md
evidence_level: primary
---

# S2 附件身份/竞争峰诊断（维持关闭）

对象：固定 512 帧子集、冻结 v1 三 seed / v1.1 seed 2025；每个 seed 约 483 帧可用（29 帧无合格附件连通域/竞争附件）。脚本：`src/tools/diagnostics/diag_s2.py`；结果 `results/diagnostics/s2{,_v11}/`。

## 1. 设计

- **A · clean**：5 种遮挡 `clean`、目标附件、另一附件、等面积机身、等面积背景。
- **B · pressure**：同一遮挡作用于 `overexpose_shadow` 与 `blur`，压力先作用 448 crop，再叠加遮挡（遮挡块保持清晰）。
- 遮挡面积：目标附件均值 1439 px，等面积机身 1371 px，背景 1438 px；另一附件 968 px（仅对照）。
- 竞争点：最近其他天线；另记录对称伙伴（物体 `x=0` 镜面映射后最近点）。8↔9 镜面距离 5.6 mm（近精确镜像），其余 0.11–0.35 m 无效，因此对称响应比只在 77.4% 帧（目标 8/9）可解释。

## 2. 结果：干净合成（A 段，三 seed 均值）

| 条件 | 目标 DARK 误差 px | 竞争点 DARK px | 竞争响应比中位 | 对称响应比中位 | 身份混淆 | F30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 1.34 | 1.64 | 0.0031 | 0.0036 | 0 | 0/1449 |
| `occ_attachment` | **2.84** | 1.73 | 0.0030 | 0.0037 | 0 | 0/1449 |
| `occ_other_attachment` | 1.35 | **2.80** | 0.0033 | 0.0038 | 0 | 0/1449 |
| `occ_body` | 1.39 | 1.67 | 0.0030 | 0.0036 | 0 | 0/1449 |
| `occ_background` | 1.45 | 1.67 | 0.0031 | 0.0036 | 0 | 0/1449 |

逐帧配对（该条件 − clean，三 seed 均值 [95% CI]）：

- `occ_attachment`：目标误差 `+1.50 [1.33,1.67]`；竞争点 `+0.09 [0.00,0.21]`；竞争响应比 `+0.0001 [−0.0009,0.0011]`。
- 特异性：附件−机身 `+1.45 px [1.28,1.62]`；附件−背景 `+1.39 [1.22,1.57]`；附件−另一附件 `+1.48 [1.31,1.66]`。

**A 段结论**：附件对自身定位有特异性作用（局部地标），对竞争峰没有；竞争响应比恒 ~0.003、身份混淆 0。

## 3. 结果：压力叠加（B 段，三 seed 均值）

| 压力 | 遮挡 | 目标误差 px | 竞争点 px | 身份混淆 | F30 |
| --- | --- | ---: | ---: | ---: | ---: |
| `overexpose_shadow` | clean | 3.53 | 9.15 | 0 | 4/1449 |
| `overexpose_shadow` | `occ_attachment` | 5.19 | 9.95 | 2/1449 | 5/1449 |
| `overexpose_shadow` | `occ_body` | 3.73 | 9.87 | 1/1449 | **7/1449** |
| `overexpose_shadow` | `occ_background` | 3.89 | 8.73 | 0 | 4/1449 |
| `blur` | clean | 2.83 | 3.30 | 0 | 0/1449 |
| `blur` | `occ_attachment` | 3.53 | 3.40 | 0 | 0/1449 |
| `blur` | `occ_body` | 2.98 | 3.37 | 0 | 0/1449 |
| `blur` | `occ_background` | 2.95 | 3.37 | 0 | 0/1449 |

- 压力下附件特异作用消失：`overexpose_shadow` 下目标误差增量与机身/背景不可分（CI 含 0）；F30 增量以机身遮挡最大（+0.69 pp）、附件遮挡仅 +0.28 pp（CI 含 0）。
- F30 帧重叠：clean 遮挡 13 帧、遮挡附件 17、遮挡机身 23；8/13 在 clean 与遮挡附件下都翻 → **多数 F30 与附件是否可见无关**。
- `blur` 下附件−机身特异性仍存在（`+0.55 [0.29,0.81]`、`+0.58 [0.31,0.84]`）；压力下竞争/对称响应比仍 ~0.003、comp_peak_ratio 中位 0。

## 4. v1.1 复核（seed 2025）

- clean `occ_attachment` `+1.55 px [1.39,1.72]` vs 机身 `+0.05`、背景 `+0.10`；竞争响应比 0.0026–0.0030，身份混淆 0；干净集 F30 0。
- `overexpose_shadow` 下 F30 clean/遮挡附件/机身/背景 = 3/3/6/6（overlap 1）；遮挡附件与机身均不解释 F30；blur 附件−机身 `+0.86 [0.62,1.11]`。
- 结论同 v1：附件是自身定位局部地标，不是竞争峰/身份线索；**S2 维持关闭**。

## 5. 限制

- B 段仅两个压力层、F30 事件每条件 4–7/1449，CI 很宽；“附件无特异 F30 作用”是未发现效应而非严格等价检验。
- 遮挡块为统一填 128 的硬区域，与真实阴影/结构遮挡纹理不同；结论限于该区域可见性层。
- 对称伙伴只在目标 8/9 时可解释；10 号天线镜面映射指向机身角点（0.22 m），对称响应比标为无效。
- 若要主张“无效应”，需要更多事件（扩大帧数或更强压力）。
