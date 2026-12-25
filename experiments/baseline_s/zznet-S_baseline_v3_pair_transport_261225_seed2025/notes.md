# zznet-S_baseline_v3_pair_transport_261225_seed2025

- 结论：相对直接对照 Pair-R 同 seed，LB 全指标更差；SL `E_q*`/`E_pose*`/fail30 略好（`E_t*` 0.01713→0.01718 略高）；跨域方向不一致，状态 `mixed`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-pair-transport.yaml`（Pair-Transport：Pair-R + 无序点对中点概率分布与双向空间证据传递 `R_TRANSPORT_ENABLE`；推理保留传输分支）
- 日期：2026-12-25 08:56:00–15:36:09 训练 rc=0；15:40–15:48 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v3_pair_transport_261225_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域；Pair-R seed 2025 曾 epoch-22 续训，比较时作历史限制
- 成本：推理/训练 Params 22,847,643（Pair-R +2,064，传输分支计入推理）；FLOPs 48,237,365,248（工具未计 FFT/PixelShuffle/Softmax 等）；LB/SL/SY 均 REPORT_COST：lightbox log latency 5.592 ms median / 6.828 ms P95，`cost.json` 现为 synthetic 6.393 ms median / 7.469 ms P95（batch 1，1500 frames，peak_mem 120.78 MB）；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.705391 | 0.01824 | 0.06546 | 0.801% (54) | 0 | 6740 |
| sunlamp | 3.263243 | 0.01718 | 0.07413 | 0.824% (23) | 0 | 2791 |
| synthetic | 0.580693 | 0.00384 | 0.01398 | 0.042% (5) | 0 | 11994 |

## 结论

- 相对 Pair-R：LB `E_q*` +0.020770°、SL −0.089456°、SY −0.016607°；LB `E_t*` 0.01582→0.01824、`E_pose*` 0.06267→0.06546、fail30 51→54；SL `E_t*` 0.01713→0.01718、`E_pose*` 0.07564→0.07413、fail30 24→23；SY `E_t*` 0.00396→0.00384、`E_pose*` 0.01439→0.01398、fail30 4→5。相对 README 第一阶段：本 seed 点估计 LB 仅 `E_q*` 达线，`E_pose*` 0.06546 与 fail30 0.801% 未达线；SL 三项均达线。证据：`results/tables/baseline_s/zznet-S_baseline_v3_pair_transport_261225_seed2025/`。
