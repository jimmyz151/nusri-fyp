# zznet-S_baseline_v3_joint_q_261222_seed2025

- 配置：`configs/active/zznet-S-joint-q.yaml`（Joint-Q：D2-B + 训练损失 `mse_joint_q`；`Q_MARGIN 0.20` / `Q_RADIUS_SIGMA 3.0` / `Q_WEIGHT 1.0`；推理路径不变）
- 日期：2026-12-22 10:21:15 启动，中断后 15:21:39 续训，17:14:37 完成；17:14–17:23 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v3_joint_q_261222_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；latency 4.129 ms median / 4.915 ms P95（`cost.json`；三域测试均 `TEST.REPORT_COST True`，此为最后一次写入）；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.785671 | 0.01712 | 0.06574 | 0.831% (56) | 0 | 6740 |
| sunlamp | 3.558317 | 0.01854 | 0.08064 | 0.860% (24) | 0 | 2791 |
| synthetic | 0.606534 | 0.00398 | 0.01456 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对同 seed D2-B（LB 2.882204° / 0.06571 / F30 52；SL 3.441076° / 0.07809 / F30 23；SY 0.622636° / F30 4）：LB/SY `E_q*` 更低，SL `E_q*`/`E_t*`/`E_pose*` 更高；fail30 LB 52→56、SL 23→24、SY 4→4。横向 pair-R 同 seed 两真实域 `E_q*`/`E_pose*` 更低。
- 单 seed 探索，未做配对 bootstrap；不宣称显著/跨域共同收益/novelty。相对 README 第一阶段 `E_q*` 本 seed 点估计更低；LB `E_pose*` 0.06574 与 fail30 0.831% 未达第一阶段。状态：`negative`（单 seed，不锁定、不正式关闭）。证据：`results/tables/baseline_s/zznet-S_baseline_v3_joint_q_261222_seed2025/`。
