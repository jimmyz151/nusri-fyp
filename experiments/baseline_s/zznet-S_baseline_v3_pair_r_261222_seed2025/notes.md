# zznet-S_baseline_v3_pair_r_261222_seed2025

- 配置：`configs/active/zznet-S-pair-r.yaml`（pair-R：D2-B + 共享位置图/身份分配热图头；`R_ENABLE`；推理保留分配分支）
- 日期：2026-12-22 10:21:15 启动，中断后 15:21:39 从 epoch-22 续训，16:56:47 完成；16:56–17:11 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v3_pair_r_261222_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,845,579 / FLOPs 48,185,985,024；latency 5.200 ms median / 5.275 ms P95（`cost.json`）；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.684621 | 0.01582 | 0.06267 | 0.757% (51) | 0 | 6740 |
| sunlamp | 3.352699 | 0.01713 | 0.07564 | 0.860% (24) | 0 | 2791 |
| synthetic | 0.597300 | 0.00396 | 0.01439 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对同 seed D2-B（LB 2.882204° / 0.06571 / F30 52；SL 3.441076° / 0.07809 / F30 23；SY 0.622636° / F30 4）：两真实域 `E_q*`/`E_pose*` 更低，LB fail30 52→51、SL fail30 23→24，LB `E_t*` 0.01541→0.01582。
- 单 seed 探索，未做配对 bootstrap；不宣称显著/跨域共同收益。相对 README 第一阶段目标本 seed 点估计更低；进阶 2.60°/3.40° 仅 Sunlamp 点估计更低。状态：探索记录，不锁定、不正式关闭。机制配对诊断 `missing`。证据：`results/tables/baseline_s/zznet-S_baseline_v3_pair_r_261222_seed2025/`。
