# zznet-S_baseline_v3_pair_t_261222_seed2025

- 配置：`configs/active/zznet-S-pair-t.yaml`（Pair-T：Pair-R + 原 MiDGeom-H 训练专用 12 层方向监督；`R_WITH_MIDGEOM_H`；无 Pair-S 动态位置；推理仍为 Backbone + Pair-R 头）
- 日期：2026-12-22 19:23:51 启动，2026-12-23 02:20:18 完成（30 epochs）；02:20–02:30 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v3_pair_t_261222_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,845,579 / FLOPs 48,185,985,024；latency 5.188 ms median / 5.271 ms P95（`cost.json`）；训练 Params 24,048,567（训练专用 1,202,988）；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.909193 | 0.01731 | 0.06809 | 0.920% (62) | 0 | 6740 |
| sunlamp | 3.505546 | 0.01946 | 0.08065 | 1.075% (30) | 0 | 2791 |
| synthetic | 0.599239 | 0.00390 | 0.01436 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对直接 parent Pair-R 同 seed：两真实域 `E_q*`/`E_t*`/`E_pose*` 均更高，fail30 LB 51→62、SL 24→30；SY `E_q*` 0.597300→0.599239。相对同 seed H：LB/SL/SY `E_q*` 均更高。相对同 seed D2-B：LB/SL `E_q*` 更高，SY 更低。
- 相对 README 第一阶段：LB `E_q*` 2.909° 未达 2.80°，LB `E_pose*` 0.06809 未达 0.065，LB fail30 0.920% 未达 0.772%；SL 点估计达线。单 seed 探索，未做配对 bootstrap；不宣称显著。状态：`negative`（两真实域相对 Pair-R 均退化；不锁定、不正式关闭）。证据：`results/tables/baseline_s/zznet-S_baseline_v3_pair_t_261222_seed2025/`。
