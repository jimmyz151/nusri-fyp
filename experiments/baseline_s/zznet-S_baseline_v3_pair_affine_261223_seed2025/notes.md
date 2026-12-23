# zznet-S_baseline_v3_pair_affine_261223_seed2025

- 结论：相对直接对照 Pair-R 同 seed，两真实域 `E_q*`/`E_pose*` 均更高；SL fail30 24→19 且 `E_q*` 几乎不变（+0.009032°）；状态 `negative`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-pair-affine.yaml`（D2-B + 共享位置解码与仿射身份场；`PAIR_VARIANT affine`；`L_main+0.10 L_pair+0.25 L_assign`；推理保留 affine 头）
- 日期：2026-12-23 12:25:01–19:17:36 训练 rc=0（GPU1）；19:17–19:27 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v3_pair_affine_261223_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：Params 23,158,419 / FLOPs 48,060,820,480；latency 5.055 / 5.292 ms median/P95（lightbox REPORT_COST log）；后续测试覆盖 `cost.json` 为 `latency_measured false`；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.003167 | 0.01783 | 0.07024 | 0.964% (65) | 0 | 6740 |
| sunlamp | 3.361731 | 0.01760 | 0.07628 | 0.681% (19) | 0 | 2791 |
| synthetic | 0.614466 | 0.00409 | 0.01482 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对 Pair-R：LB `E_q*` +0.318546°、SL +0.009032°、SY +0.017166°；两真实域 `E_pose*` 更高；fail30 LB 51→65、SL 24→19。次对照 D2-B：LB `E_q*` +0.120963°，SL −0.079345°。次对照 H：三域 `E_q*` 均更高。相对 README 第一阶段：LB `E_q*` 3.003° 未达 2.80°，LB `E_pose*` 0.07024、fail30 0.964% 未达线；SL 点估计达线。证据：`results/tables/baseline_s/zznet-S_baseline_v3_pair_affine_261223_seed2025/`。
