# zznet-S_baseline_v3_pair_split_261223_seed2025

- 结论：相对直接对照 Pair-R 同 seed，两真实域 `E_q*`/`E_pose*` 均更高，fail30 LB 51→57、SL 24→28；状态 `negative`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-pair-split.yaml`（D2-B + 独立位置/身份解码；`PAIR_VARIANT split`；`L_main+0.10 L_pair+0.25 L_assign`；推理保留 split 头）
- 日期：2026-12-23 12:24:51–19:04:53 训练 rc=0（GPU0）；19:05–19:19 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v3_pair_split_261223_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：Params 23,118,091 / FLOPs 48,675,473,408；latency 4.664 / 4.783 ms median/P95（lightbox REPORT_COST log）；后续测试覆盖 `cost.json` 为 `latency_measured false`；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.868655 | 0.01654 | 0.06660 | 0.846% (57) | 0 | 6740 |
| sunlamp | 3.744501 | 0.01683 | 0.08219 | 1.003% (28) | 0 | 2791 |
| synthetic | 0.609213 | 0.00404 | 0.01467 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对 Pair-R：LB `E_q*` +0.184034°、SL +0.391802°、SY +0.011913°；两真实域 `E_pose*` 更高。次对照 D2-B：LB `E_q*` −0.013549°，SL +0.303425°。次对照 H：三域 `E_q*` 均更高。相对 README 第一阶段：LB/SL `E_q*` 2.869°/3.745° 未达 2.80°/3.70°；LB `E_pose*` 0.06660、fail30 0.846% 未达线。证据：`results/tables/baseline_s/zznet-S_baseline_v3_pair_split_261223_seed2025/`。
