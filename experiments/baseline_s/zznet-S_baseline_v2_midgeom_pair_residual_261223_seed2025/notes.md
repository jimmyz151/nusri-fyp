# zznet-S_baseline_v2_midgeom_pair_residual_261223_seed2025

- 结论：相对直接对照 MiDGeom-H 同 seed，两真实域 `E_q*`/`E_pose*` 均更高，fail30 LB 50→50、SL 19→24；状态 `negative`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-pair-residual.yaml`（H + 上下文条件成对残差 `PAIR_RESIDUAL True`；推理保留残差头，训练专用几何头剥离）
- 日期：2026-12-23 21:07:36–2026-12-24 03:19:56 训练 rc=0（GPU1）；03:20:21–03:35:15 三域全量测试 rc=0（测试 Device cuda:0）
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_pair_residual_261223_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,845,579 / FLOPs 48,185,985,024；训练 Params 24,048,567；latency 5.1577 / 5.4411 ms median/P95（lightbox REPORT_COST log，1500 frames，batch 1）；后续测试覆盖 `cost.json` 为 `latency_measured false`；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.763739 | 0.01770 | 0.06594 | 0.742% (50) | 0 | 6740 |
| sunlamp | 3.496120 | 0.02028 | 0.08130 | 0.860% (24) | 0 | 2791 |
| synthetic | 0.617487 | 0.00410 | 0.01488 | 0.058% (7) | 0 | 11994 |

## 结论

- 相对 H：LB `E_q*` +0.024190°、SL +0.235097°、SY +0.021070°；两真实域 `E_t*`/`E_pose*` 更高。次对照 B：三域 `E_q*` 均更高。次对照 Pair-R：三域 `E_q*` 均更高。相对 README 第一阶段：LB/SL `E_q*` 点估计达线；LB `E_pose*` 0.06594 未达 0.065。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_pair_residual_261223_seed2025/`。
