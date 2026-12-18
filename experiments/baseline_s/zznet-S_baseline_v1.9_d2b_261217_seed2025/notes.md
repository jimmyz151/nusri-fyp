# zznet-S_baseline_v1.9_d2b_261217_seed2025

- 配置：`configs/active/zznet-S-d2b-surface-exposure.yaml`（D2-B，`LOCAL_EXPOSURE.REGION surface`）；基于 `zznet_v1.1`，仅训练期加物理表面局部曝光
- 日期：2026-12-17 21:51–2026-12-18 04:07 训练；2026-12-18 测试；seed 2026/2027 同配置补训完成（2026-12-18）
- 权重：`checkpoints/zznet-S_baseline_v1.9_d2b_261217_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子确认（seed 2025/2026/2027）；synthetic 全量 11,994；Params 22,725,003 / FLOPs 48,070,150,144，时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.882204 | 0.01541 | 0.06571 | 0.772% (52) | 0 | 6740 |
| sunlamp | 3.441076 | 0.01803 | 0.07809 | 0.824% (23) | 0 | 2791 |
| synthetic | 0.622636 | 0.00405 | 0.01492 | 0.033% (4) | 0 | 11994 |

## 结论

- 三 seed 确认（seed 2025/2026/2027）：Sunlamp 均值 3.425 ± 0.040°（相对 v1.1 −0.543° [−0.835,−0.285]，逐 seed CI 均不含 0）；Lightbox 2.860 ± 0.043°（−0.082° [−0.196,0.030]，CI 含 0）；synthetic 0.607 ± 0.014°（+5.1% 退化）。
- 两套压力集三 seed 均退化（旧 +0.480°、F30 112 vs 79；新 +0.806°、F30 84 vs 61；仅作辅助诊断，不否决）。
- 结论：Sunlamp 改善在三个 seed 稳定复现，但干净合成与压力集未复现；HIL 为开发域，是否锁定待用户确认，不据此调参。证据：`results/diagnostics/d2b_confirm_261218/summary.json`。
