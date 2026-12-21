---
id: KB-09-003
title: 图表、表格与可视化资产索引
category: 09_Paper
type: note
status: draft
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [figures, tables, visualization, tensorboard, plots, assets]
sources:
  - docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - results/diagnostics/p7_patch_phase/
related:
  - 09_Paper/results-comparison.md
  - 09_Paper/missing-evidence.md
  - 08_Protocol/server-and-tensorboard.md
evidence_level: summary
---

# 图表、表格与可视化资产索引

> 多数图像/逐帧结果在 `results/`（不入库）；本页列可复现来源与已有图表资产，不复制二进制。论文图表需在方法锁定后统一生成。

## 1. 可复用表格（知识库内已整理）

| 表 | 内容 | 位置 |
| --- | --- | --- |
| 冻结基线三 seed 结果 | `E_q*`/`E_t*`/`E_pose*`/`fail30`/median | `05_Experiments/baseline-s.md` §1 |
| v1.1 三 seed 与逐 seed diff | mean ± std, pooled fail30, per-seed | `05_Experiments/baseline-s.md` §3 |
| Stage 4 臂总览 | C1/C2/N2/N3/K1/D2-A/D2-B | `05_Experiments/baseline-s.md` §4 |
| D2-B 三 seed + 逐 seed 配对 CI | LB/SL/SY/F30/E_pose/E_t | `09_Paper/results-comparison.md` §2 |
| 外部 anchors 对照 | SPNv3-S/M/B, Church, PRG-GDRNet | `03_Benchmarks/model-comparison.md` |
| 实验全目录 | 所有 experiments 指标/日期/结论 | `05_Experiments/experiment-catalog.md` |
| 诊断汇总 | alignment/S1/S2/near-side/D2/P7/P8/P10/P12 | `04_Diagnostics/` |

## 2. TensorBoard panels（可重生成）

- `pipeline/stages`：同一样本 原图（GT 点+框+1.2×裁剪+放大窗）→448→11 heatmaps→UDP peaks+EPnP。
- `pipeline/inference/points`：GT/argmax/DARK/EPnP reprojection 四层点。
- `pipeline/inference/heatmaps`：11 heatmap 25×25 patches。
- `pipeline/inference/errors`：per-point 三段误差。
- `viz/augment_stages`：RC_mix→CAE→style→Table-1→normalization。
- `viz/val/sampleNN`：fixed val samples across epochs；`viz/final/sampleNN`：final weight step0（由 `tb_annotate.py` 写）。
- `panel/metrics_guide`、`panel/run_summary`、HPARAMS、`ref/*` annotations。
- 标签/生成命令与限制见 `08_Protocol/server-and-tensorboard.md` §6（不提交 `results/`；不读 HIL 图像做 panel）。

## 3. 诊断图表（`results/diagnostics/`，磁盘资产）

- P7：`results/diagnostics/p7_patch_phase/fig1_eshift_vs_shift.png`、`fig2_argmax_dark_ideal.png`、`fig3_patch_phase_heatmap.png`、`fig4_keypoint_phase_sensitivity.png`、`fig5_pose_and_j6_vs_shift.png`、`fig6_full_vs_interior.png`；及其 CSV/JSON（见 `04_Diagnostics/p7-patch-phase.md`）。
- P8：`results/diagnostics/p8_identity/`（summary、per_frame/per_keypoint CSV、confusion CSV、candidate_channel_map、assignments npz）。
- P10：`results/diagnostics/p10_rigidity/`（刚体误差分解、large_error_frames、per_point 等）。
- P12：`results/diagnostics/p12_layers/`（per_layer/per_frame/per_keypoint、identity_confusion、error_correlation、geometry_alignment_audit）。
- 其他：`p1_rotation_tta`、`p2_ensemble`、`p3_deepaugment`、`p4_distill`、`p5_illumination`、`s1*`、`s2*`、`nearside*`、`d2*` 等（路径见 `04_Diagnostics/README.md`）。

## 4. 论文候选图表（尚未制作，需方法锁定后确认）

| 图/表 | 想回答的问题 | 需要的数据/来源 | 状态 |
| --- | --- | --- | --- |
| Fig. pipeline / contract | 从 image→RoI→ViT/head→heatmap→UDP/DARK→EPnP | `08_Protocol/evaluation-and-statistics.md`、`01_Foundations/` | 可生成 |
| Table main results | baseline / v1.1 / D2-B vs paper & anchors | `09_Paper/results-comparison.md` | 有数据；待 lock |
| Fig. error tail / distribution | mean vs median/P95/fail30 | `results/tables/.../per_sample_performance.mat` | 需重新出图；注意 HIL 开发域披露 |
| Fig. failure mechanism | 遮挡/近侧视/J6/F30/刚体分解 | P8/P10/P12/near-side/S1 诊断 | 诊断版可整理；标注压力集仅辅助 |
| Table ablations/efficiency | Params/FLOPs/latency、rescued/new failure、hard cases | Stage 5 未做；latency missing | 缺 |
| Table SHIRT/external | ROE1/ROE2 transfer | SHIRT sealed | 缺 |
| Table Protocol B/C | box bias / full-image system | B/C 未实现 | 缺 |
| Novelty comparison | 方法 vs closest prior art | citation chain 未做 | 缺 |

## 5. 作图原则

- 不把 `val/*` / `probe/*` / `ref/*` 当 measurement；不把压力集当主表或跨域证据。
- 图中标注失败/拒识留在分母；标注 seed 与 ddof、协议与 weight。
- 颜色/风格遵循现有 pose-repo 约定（GT 实心圆+index，prediction 按误差分级：≤4px 绿、≤12px 琥珀、>12px 红；heatmap 带 colorbar；only synthetic validation for panels）。
- 不在图中隐藏失败样本或使用不同分母造成视觉误导。
