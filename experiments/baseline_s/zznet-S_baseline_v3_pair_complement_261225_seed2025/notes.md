# zznet-S_baseline_v3_pair_complement_261225_seed2025

- 结论：相对直接对照 Pair-Transport 同 seed，LB `E_t*`/`E_pose*` 略好（fail30 54→54）但 `E_q*` +0.099836°，SL `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（23→26），SY `E_q*` +0.023651° 而 fail30 5→4；相对 Pair-R 同 seed 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差，状态 `negative`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-pair-complement.yaml`（Pair-Transport + 互补身份感知证据传递 `R_COMPLEMENT_ENABLE`；无新增参数，推理保留传输分支）
- 日期：2026-12-25 20:37:48–2026-12-26 03:16:06 训练 rc=0（GPU 0）；2026-12-26 03:16–03:28 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v3_pair_complement_261225_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域；Pair-R seed 2025 曾 epoch-22 续训，比较时作历史限制
- 成本：推理/训练 Params 22,847,643（较 Pair-R +2,064，传输分支计入推理，训练专用 0）；FLOPs 48,237,365,248（工具未计 FFT/PixelShuffle/Softmax 等）；三域均 REPORT_COST：LB 6.049 / 6.143 ms、SL 6.110 / 7.622 ms、SY 6.089 / 6.478 ms（median / P95，batch 1，1500 frames）；`cost.json` 现为 SY（peak_mem 120.87 MB）；训练峰值显存/耗时 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.805227 | 0.01626 | 0.06522 | 0.801% (54) | 0 | 6740 |
| sunlamp | 3.367131 | 0.01819 | 0.07696 | 0.932% (26) | 0 | 2791 |
| synthetic | 0.604344 | 0.00399 | 0.01453 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对 Pair-Transport：LB `E_q*` +0.099836°、SL +0.103888°、SY +0.023651°；LB `E_t*` 0.01824→0.01626、`E_pose*` 0.06546→0.06522、fail30 54→54；SL `E_t*` 0.01718→0.01819、`E_pose*` 0.07413→0.07696、fail30 23→26；SY `E_t*` 0.00384→0.00399、`E_pose*` 0.01398→0.01453、fail30 5→4。相对 Pair-R：LB `E_q*` +0.120606°、SL +0.014432°、SY +0.007044°；两真实域 `E_t*`/`E_pose*`/fail30 均更差（LB 0.01582→0.01626、0.06267→0.06522、51→54；SL 0.01713→0.01819、0.07564→0.07696、24→26）。离线配对（vs Pair-R）：LB rescue 20 / new 23 / persist 31，fixed/min body RMSE 7.394/7.126 px（Pair-R 7.164/6.943）；SL rescue 14 / new 16 / persist 10，RMSE 9.342/8.700 px（Pair-R 9.625/9.019）；SY rescue 2 / new 2 / persist 2，RMSE 1.957/1.948 px（Pair-R 2.004/1.998）。J6（peak/dark）：LB 0.04436/0.04184、SL 0.09817/0.09495、SY 0.00183/0.00183。证据：`results/tables/baseline_s/zznet-S_baseline_v3_pair_complement_261225_seed2025/`、`results/diagnostics/pair_r_zznet-S_baseline_v3_pair_complement_261225_seed2025.json`。
- 相对 README 第一阶段：本 seed 点估计 LB `E_q*` 2.805° 与 `E_pose*` 0.06522 接近但未达线、fail30 0.801% 未达线；SL 三项均达线。HIL 为开发域；不宣称跨域收益。
