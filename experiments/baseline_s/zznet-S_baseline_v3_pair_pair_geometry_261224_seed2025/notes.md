# zznet-S_baseline_v3_pair_pair_geometry_261224_seed2025

- 结论：相对直接对照 Pair-T 同 seed，LB 全指标更好，SL `E_q*` 略高但 `E_t*`/`E_pose*`/fail30 更好；相对 Pair-R / H，LB `E_q*` 与 fail30 更好、SL 退化。状态 `mixed`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-pair-pair-geometry.yaml`（Pair-R 主头 + 与实验一相同的 28 通道点对几何辅助监督；推理仍为 Backbone + Pair-R 头）
- 日期：2026-12-24 11:49:51–18:26:15 训练 rc=0（GPU1）；18:26:38–18:39:14 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v3_pair_pair_geometry_261224_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,845,579 / FLOPs 48,185,985,024；训练 Params 24,046,503（训练专用 1,200,924）；latency `missing`（`cost.json` `latency_measured false`）；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.674912 | 0.01671 | 0.06340 | 0.593% (40) | 0 | 6740 |
| sunlamp | 3.512679 | 0.01838 | 0.07969 | 0.967% (27) | 0 | 2791 |
| synthetic | 0.606759 | 0.00404 | 0.01463 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对 Pair-T：LB `E_q*` −0.234281°、fail30 62→40；SL `E_q*` +0.007133°，`E_t*`/`E_pose*`/fail30 更好；SY `E_q*` +0.007520°。相对 Pair-R：LB `E_q*` −0.009709°、fail30 51→40，但 LB `E_t*`/`E_pose*` 更高；SL `E_q*` +0.159980°。相对 H：LB `E_q*` −0.064637°、fail30 50→40，SL `E_q*` +0.251656°。Pair-R seed 2025 曾 epoch-22 后续训，比较时作历史限制。相对 README 第一阶段：LB/SL 点估计达线。证据：`results/tables/baseline_s/zznet-S_baseline_v3_pair_pair_geometry_261224_seed2025/`。
