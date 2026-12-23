# zznet-S_baseline_v3_pair_s_261222_seed2025

- 配置：`configs/active/zznet-S-pair-s.yaml`（Pair-S：Pair-R + 上下文条件共享位置 `R_DYNAMIC_POSITION`；`S = S0 + delta_S`；损失 `L_main + 0.10 L_pair + 0.25 L_assign`；推理保留分配/动态位置分支）
- 日期：2026-12-22 19:33:10 启动，2026-12-23 02:12:03 完成（30 epochs）；07:03–07:13 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v3_pair_s_261222_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,866,187 / FLOPs 48,291,989,504；latency 5.218 ms median / 5.366 ms P95（`cost.json`，synthetic 最后一次写入）；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.989655 | 0.01716 | 0.06934 | 1.009% (68) | 0 | 6740 |
| sunlamp | 3.482785 | 0.01905 | 0.07983 | 0.932% (26) | 0 | 2791 |
| synthetic | 0.622060 | 0.00413 | 0.01498 | 0.042% (5) | 0 | 11994 |

## 结论

- 相对直接 parent Pair-R 同 seed（LB 2.684621° / 0.01582 / 0.06267 / F30 51；SL 3.352699° / 0.01713 / 0.07564 / F30 24；SY 0.597300° / F30 4）：三域 `E_q*`/`E_t*`/`E_pose*` 均更高，fail30 LB 51→68、SL 24→26、SY 4→5。
- 相对 README 第一阶段：LB `E_q*` 2.990° 未达 2.80°，LB `E_pose*` 0.06934 未达 0.065，LB fail30 1.009% 未达 0.772%；SL 点估计达线。单 seed 探索，未做配对 bootstrap；不宣称显著。状态：`negative`（两真实域相对 parent 均退化；不锁定、不正式关闭）。证据：`results/tables/baseline_s/zznet-S_baseline_v3_pair_s_261222_seed2025/`。
