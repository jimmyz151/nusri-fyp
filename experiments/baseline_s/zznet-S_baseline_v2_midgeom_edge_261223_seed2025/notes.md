# zznet-S_baseline_v2_midgeom_edge_261223_seed2025

- 结论：相对直接对照 MiDGeom-H 同 seed，两真实域 `E_q*`/`E_pose*` 均更高，fail30 LB 50→55、SL 19→24；状态 `negative`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-edge.yaml`（H + 边扩展方向空间支持 `DIRECTION_LOSS edge_extended`；推理仍为 Backbone + 原热图头）
- 日期：2026-12-23 21:07:42–2026-12-24 03:40:40 训练 rc=0（GPU0）；03:41:05–03:50:50 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_edge_261223_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991（训练专用 1,202,988）；latency `missing`（`cost.json` `latency_measured false`）；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.873176 | 0.01687 | 0.06701 | 0.816% (55) | 0 | 6740 |
| sunlamp | 3.433747 | 0.01803 | 0.07796 | 0.860% (24) | 0 | 2791 |
| synthetic | 0.617286 | 0.00408 | 0.01485 | 0.042% (5) | 0 | 11994 |

## 结论

- 相对 H：LB `E_q*` +0.133627°、SL +0.172724°、SY +0.020869°；两真实域 `E_t*`/`E_pose*` 更高。次对照 B：LB `E_q*` +0.149899°，SL −0.050126°。相对 README 第一阶段：LB `E_q*` 2.873° 未达 2.80°，LB `E_pose*` 0.06701、fail30 0.816% 未达线；SL 点估计达线。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_edge_261223_seed2025/`。
