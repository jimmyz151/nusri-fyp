---
id: KB-04-007
title: P7 Patch-phase / heatmap-phase 空间敏感性诊断
category: 04_Diagnostics
type: report
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [P7, patch-phase, heatmap-phase, DARK, quantization, spatial-sensitivity, H7]
sources:
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - results/diagnostics/p7_patch_phase/
  - results/diagnostics/p7_patch_phase_smoke/smoke_report.json
  - src/tools/diagnostics/diag_p7_patch_phase.py
related:
  - 01_Foundations/udp-dark-heatmap.md
  - 04_Diagnostics/p8-p10-p12.md
  - 06_Hypotheses/candidate-innovations.md
evidence_level: primary
---

# P7 Patch-phase / heatmap-phase 空间敏感性诊断

对象：冻结 `zznet_v1.1`（seed 2025，`noflip_shift`），512 帧 synthetic validation 分层子集（subset_seed 20261218，先冻结 manifest），每帧 41 个唯一平移（水平/垂直 −8..8、±16 轴、±8 对角），共 20,992 次等价前向、230,912 个关键点观测。仅诊断，不训练、不改协议/结构/表格，不读 HIL/SHIRT。

## 1. 方法

- 480×480 上下文按 GT RoI ×1.2 的 448 affine 从原图单次 affine 采样（四周多 16 px，保持像素尺度）；448 窗口起点 `(16−dx, 16−dy)`；预测还原 `p_restore = p_pred - δ`；EPnP 用全部 11 点 plain solvePnP。
- `delta=0` 不取 448 重采样，不用 roll/reflection；Full=512 帧；Interior=480 上下文完全在图内且 GT 距 448 边界 ≥8 px（345 帧）。理想量化对照：用现有 UDP σ=2 /112 热图 + 相同 argmax/DARK 解码，不调用模型。
- 配对 bootstrap 按原图 filename（同帧 41 平移 ×11 点整体保留；先帧级聚合再重采样）；13 项主要比较预登记 + Holm；其余相位比较探索性。

## 2. 结果（核心）

| 子集 | 帧/预测/观测 | DARK E_loc mean/median/P95 | Argmax E_loc mean | DARK E_shift | Argmax E_shift | `E_q*` | fail30 | J6 | reproj px |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 512 / 20,992 / 230,912 | **1.587 / 1.144 / 4.182** | 2.342 | **0.716** | 1.681 | 0.528° | 0/20,992 | 1/20,992 | 2.869 |
| Interior | 345 / 14,145 / 155,595 | 1.343 / 1.040 / 3.418 | 2.143 | 0.657 | 1.635 | 0.420° | 0/14,145 | 0 | 1.514 |

- **H7-A（patch 边界系统性影响精度）：证据不足/幅度很小。** 预登记 primary“最近 patch 边界(≤2 px)−中心(≥6 px)”DARK E_loc 差 `−0.0030 px [−0.0657,0.0568]`（Holm p=1）；x/y 固定 bin 相位差 ~0.08–0.15 px 且无干净 16 px 周期（单谐波 R² 0.06–0.24）；11 个关键点 E_shift 极差 0.118–0.358 px（点 8 最大 0.358）。不据单一相位分箱/FFT 峰值判定 patch embedding 是瓶颈。
- **H7-B（小平移产生超出量化的预测波动）：得到直接支持。** 实际 DARK E_shift 0.716 px vs 理想 DARK 0.000165 px，差 `+0.714 [0.690,0.739]`（Holm p=0.0013）；±1/±4/±8/±16 的 actual−ideal DARK E_shift 均显著；Argmax 本身约 1.04 px E_shift 可由 4.027 px 热图网格量化解释（理想 Argmax E_shift 1.037 vs 实际 1.681），DARK 几乎消去理想量化相位（~1.6e-4 px）。
- **真实定位误差没有随平移系统性显著恶化**：`axis_abs1/4/8` ΔE_loc CI 含 0、Holm 均不显著；`axis_abs16` 未校正 CI 不含 0（+0.0247 px）但 Holm p=0.227；`recovery_abs16−abs8` `+0.0053 [−0.0284,0.0501]`（Holm p=1），无 ±16 恢复。
- **姿态指标几乎不受影响**：`E_q*` 平移差（±8 vs 0）`+0.0189° [−0.0011,0.0400]`、±16 vs 0 `+0.0159° [−0.0006,0.0453]`，Holm p=0.444 不显著；fail30=0、PnP 失败=0、J6 仅 1 次。
- **热图相位**：Argmax 逐 bin 极差 1.049 px（与理想 Argmax 1.189 px 单谐波 R²≈0.97），主要来自热图离散量化；DARK 后同相位极差降到 ~0.06–0.17 px 但显著非零；不能全归因于 backbone 或量化。
- **Full vs Interior**：Full 误差更高但尺度/距离强混杂（Interior 平均 size 491 px / 距离 7.27 m；越界帧 978 px / 3.89 m）；仅描述，不单独归因边界效应。

## 3. 判读与边界

- 落入“定位波动/空间敏感性超出量化对照，但姿态几乎不受影响” → 不自动触发 Overlapping Patch Embedding、Stem 细节保留、平移等变结构、抗混叠采样或条件化空间解码器立项，也不自动否决其他方向或推进阶段。
- 局限：合成验证集、冻结单 seed、整数网格 ±16；理想对照使用现有 UDP Gaussian+argmax+DARK，不代表完美连续定位；相位分箱次要比较未做多重校正；fail30 无事件、低频推断有限；未读 HIL/SHIRT。
- 证据：`results/diagnostics/p7_patch_phase/{manifest,summary,per_shift,per_frame,per_frame_shift,per_keypoint,per_keypoint_summary,phase_statistics,quantization_control,strata_statistics,keypoint_phase_statistics}.csv/json` + 6 张 png；smoke `p7_patch_phase_smoke/smoke_report.json`。
