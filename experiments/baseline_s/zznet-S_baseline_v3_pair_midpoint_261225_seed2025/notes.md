# zznet-S_baseline_v3_pair_midpoint_261225_seed2025

- 结论：相对直接对照 Pair-R 同 seed，两真实域 `E_q*`/`E_t*`/`E_pose*` 均更差，LB fail30 51→69、SL fail30 24→24，仅 Synthetic `E_q*` 略低（0.597300→0.587458°）；状态 `negative`。相对机制对照 Pair-Transport 两真实域 `E_q*` 也更差（2.705391→2.966231° / 3.263243→3.565984°），Synthetic 也略高（0.580693→0.587458°）。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-pair-midpoint.yaml`（Pair-R + 训练专用无序点对中点 KL 监督 `R_MIDPOINT_ONLY`；仅训练期辅助头，推理为 Backbone + 原 Pair-R 头）
- 日期：2026-12-25 20:31:36–2026-12-26 03:16:30 训练 rc=0（GPU 1）；2026-12-26 03:16–03:29 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v3_pair_midpoint_261225_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域；Pair-R seed 2025 曾 epoch-22 续训，比较时作历史限制
- 成本：训练 Params 22,847,643（推理 Params 22,845,579，训练专用 2,064）；推理 FLOPs 48,185,985,024（= Pair-R）；三域均 REPORT_COST：LB 5.172 / 6.241 ms、SL 5.289 / 5.700 ms、SY 5.302 / 5.573 ms（median / P95，batch 1，1500 frames）；`cost.json` 现为 SY（peak_mem 120.78 MB）；训练峰值显存/耗时日志 `missing`（未写入记录）

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.966231 | 0.02008 | 0.07186 | 1.024% (69) | 0 | 6740 |
| sunlamp | 3.565984 | 0.01749 | 0.07973 | 0.860% (24) | 0 | 2791 |
| synthetic | 0.587458 | 0.00405 | 0.01430 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对 Pair-R：LB `E_q*` +0.281610°、SL +0.213285°、SY −0.009842°；LB `E_t*` 0.01582→0.02008、`E_pose*` 0.06267→0.07186、fail30 51→69；SL `E_t*` 0.01713→0.01749、`E_pose*` 0.07564→0.07973、fail30 24→24；SY `E_t*` 0.00396→0.00405、`E_pose*` 0.01439→0.01430、fail30 4→4。离线配对（vs Pair-R）：LB rescue 19 / new 37 / persist 32，fixed/min body RMSE 7.750/7.408 px（Pair-R 7.164/6.943）；SL rescue 10 / new 10 / persist 14，RMSE 9.679/8.864 px（Pair-R 9.625/9.019）；SY rescue 1 / new 1 / persist 3，RMSE 1.919/1.905 px（Pair-R 2.004/1.998）。J6（peak/dark）：LB 0.04466/0.04570、SL 0.09208/0.08635、SY 0.00225/0.00225。证据：`results/tables/baseline_s/zznet-S_baseline_v3_pair_midpoint_261225_seed2025/`、`results/diagnostics/pair_r_zznet-S_baseline_v3_pair_midpoint_261225_seed2025.json`。
- 相对 README 第一阶段：本 seed 点估计 LB 三项均未达线；SL 三项均达线。不能仅凭 Synthetic 略好或训练 KL 认定跨域收益。
