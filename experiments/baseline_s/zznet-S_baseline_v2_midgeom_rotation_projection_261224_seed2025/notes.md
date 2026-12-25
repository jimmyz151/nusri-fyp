# zznet-S_baseline_v2_midgeom_rotation_projection_261224_seed2025

- 结论：相对直接对照 MiDGeom-H 同 seed，SL `E_q*` 略低（−0.021859°），但 SL `E_t*`/`E_pose*`/fail30 更差；LB `E_q*`/`E_t*`/`E_pose*` 更差，fail30 50→48。非两域共同改善，状态 `mixed`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-rotation-projection.yaml`（H + 训练期主热图残差旋转投影项 `ROTATION_PROJECTION_ENABLE`；推理仍为 Backbone + 原热图头）
- 日期：2026-12-24 20:06:15–2026-12-25 03:02:16 训练 rc=0（GPU0）；03:03:00–03:12:17 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_rotation_projection_261224_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991（训练专用 1,202,988）；lightbox REPORT_COST latency 4.275 ms median / 4.340 ms P95（batch 1，1500 frames）；后续测试覆盖 `cost.json` 为 `latency_measured false`；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.769201 | 0.01611 | 0.06444 | 0.712% (48) | 0 | 6740 |
| sunlamp | 3.239164 | 0.02168 | 0.07821 | 0.717% (20) | 0 | 2791 |
| synthetic | 0.602275 | 0.00409 | 0.01460 | 0.050% (6) | 0 | 11994 |

## 结论

- 相对 H：LB `E_q*` +0.029652°、SL −0.021859°、SY +0.005858°；LB fail30 50→48、SL 19→20、SY 5→6。次对照 B：LB/SY `E_q*` 更高，SL −0.244709°。相对 README 第一阶段：本 seed 点估计 LB/SL `E_q*`/`E_pose*`/fail30 达线。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_rotation_projection_261224_seed2025/`。
