# zznet-S_baseline_v2_midgeom_structural_261225_seed2025

- 结论：相对直接对照 MiDGeom-H 同 seed，两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差；状态 `negative`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-structural.yaml`（MiDGeom-Structural：H + 多深度局部空间自相似性结构表示 `STRUCTURAL_DIRECTION`；推理仍为 Backbone + 原热图头）
- 日期：2026-12-25 08:56:00–15:33:37 训练 rc=0；15:38–15:46 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_structural_261225_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；lightbox REPORT_COST log latency 4.265 ms median / 5.419 ms P95（batch 1，1500 frames，peak_mem 124.94 MB）；后续 sunlamp/synthetic 覆盖 `cost.json` 为 `latency_measured false`；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.792617 | 0.01737 | 0.06611 | 0.757% (51) | 0 | 6740 |
| sunlamp | 3.420081 | 0.02503 | 0.08472 | 0.752% (21) | 0 | 2791 |
| synthetic | 0.584646 | 0.00398 | 0.01418 | 0.042% (5) | 0 | 11994 |

## 结论

- 相对 H：LB `E_q*` +0.053068°、SL +0.159058°、SY −0.011771°；LB `E_t*` 0.01530→0.01737、`E_pose*` 0.06312→0.06611，SL `E_t*` 0.01791→0.02503、`E_pose*` 0.07482→0.08472，fail30 LB 50→51、SL 19→21、SY 5→5。相对 README 第一阶段：本 seed 点估计 LB `E_q*`/fail30 达线、`E_pose*` 0.06611 未达线；SL 三项均达线。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_structural_261225_seed2025/`。
