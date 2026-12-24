# zznet-S_baseline_v2_midgeom_pair_geometry_261224_seed2025

- 结论：相对直接对照 MiDGeom-H 同 seed，两真实域 `E_q*`/`E_pose*`/fail30 均更高，仅 SL `E_t*` 略低；状态 `mixed`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-pair-geometry.yaml`（H 主头不变，辅助监督改为 28 通道点对几何 `DIRECTION_LOSS pair_geometry`；推理仍为 Backbone + 原热图头）
- 日期：2026-12-24 11:49:51–18:30:46 训练 rc=0（GPU0）；18:31:08–18:42:22 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_pair_geometry_261224_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,925,927（训练专用 1,200,924）；latency `missing`（`cost.json` `latency_measured false`）；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.759057 | 0.02088 | 0.06903 | 0.772% (52) | 0 | 6740 |
| sunlamp | 3.439015 | 0.01737 | 0.07739 | 0.896% (25) | 0 | 2791 |
| synthetic | 0.608909 | 0.00400 | 0.01463 | 0.042% (5) | 0 | 11994 |

## 结论

- 相对 H：LB `E_q*` +0.019508°、SL +0.177992°、SY +0.012492°；两真实域 `E_pose*` 更高，fail30 LB 50→52、SL 19→25；仅 SL `E_t*` 0.01791→0.01737。次对照 B：LB/SY `E_q*` 更高，SL −0.044858°。次对照 D2-B：三域 `E_q*` 略低，但 LB `E_t*`/`E_pose*` 更高。相对 README 第一阶段：LB/SL `E_q*` 点估计达线；LB `E_pose*` 0.06903、fail30 0.772% 未达线。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_pair_geometry_261224_seed2025/`。
