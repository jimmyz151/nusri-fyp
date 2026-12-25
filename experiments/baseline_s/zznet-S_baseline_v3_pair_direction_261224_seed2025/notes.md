# zznet-S_baseline_v3_pair_direction_261224_seed2025

- 结论：相对直接对照 Pair-R 同 seed，两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差；状态 `negative`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-pair-direction.yaml`（Pair-R + 训练期身份向量方向监督 `R_DIRECTION_ENABLE`；推理仍为 Backbone + Pair-R 头）
- 日期：2026-12-24 20:06:16–2026-12-25 02:20:26 训练 rc=0（GPU1）；02:21:00–02:35:43 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v3_pair_direction_261224_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域；Pair-R seed 2025 曾 epoch-22 后续训，比较时作历史限制
- 成本：推理 Params 22,845,579 / FLOPs 48,185,985,024；训练 Params 22,845,675（训练专用 96）；lightbox REPORT_COST latency 5.202 ms median / 9.460 ms P95（batch 1，1500 frames）；后续测试覆盖 `cost.json` 为 `latency_measured false`；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.017968 | 0.01863 | 0.07130 | 0.994% (67) | 0 | 6740 |
| sunlamp | 3.601000 | 0.01947 | 0.08232 | 1.003% (28) | 0 | 2791 |
| synthetic | 0.611499 | 0.00410 | 0.01477 | 0.042% (5) | 0 | 11994 |

## 结论

- 相对 Pair-R：LB `E_q*` +0.333347°、SL +0.248301°、SY +0.014199°；两真实域 `E_t*`/`E_pose*` 更高，fail30 LB 51→67、SL 24→28、SY 4→5。次对照 D2-B：LB/SL `E_q*` 更高，SY 略低。次对照 H：三域 `E_q*` 均更高。相对 README 第一阶段：LB `E_q*`/`E_pose*`/fail30 未达线；SL 点估计达线。证据：`results/tables/baseline_s/zznet-S_baseline_v3_pair_direction_261224_seed2025/`。
