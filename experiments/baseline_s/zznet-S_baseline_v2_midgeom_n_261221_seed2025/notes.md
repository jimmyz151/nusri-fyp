# zznet-S_baseline_v2_midgeom_n_261221_seed2025

- 配置：`configs/active/zznet-S-midgeom-n.yaml`（MiDGeom-N：H 前向/特征/投影/损失不变，训练期对 Block 1–12 及共享输入参数组做主任务引导辅助梯度投影 `GRAD_PROJECTION True`；直接对照 H）
- 日期：2026-12-21 17:08:21 启动训练，23:58:21 完成；2026-12-21 23:58–2026-12-22 00:11 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_n_261221_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2025 单模型探索；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991（同 H）；训练峰值显存 13,401 MiB（reserved 25,016）；训练耗时 6h50m（平均 540.8 ms/batch；与 M 同卡并发时每 epoch 约 +15.2%）；时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.839306 | 0.01606 | 0.06561 | 0.786% (53) | 0 | 6740 |
| sunlamp | 3.456116 | 0.01897 | 0.07929 | 0.967% (27) | 0 | 2791 |
| synthetic | 0.614882 | 0.00421 | 0.01494 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对直接对照 H seed 2025（LB 2.7395°/0.06312/50；SL 3.2610°/0.07482/19；SY 0.5964°/F30 5）：三域 `E_q*` 均退化（LB +0.100°、SL +0.195°、SY +0.019°），两真实域 `E_pose*` 与 `fail30` 均更差（LB 50→53、SL 19→27），`E_t*` 两域也更高。状态：`negative`（单 seed 探索，不正式关闭）。
- 机制观察：梯度冲突仅出现在第 1 个 epoch（冲突批次比例随机组深度升高，block01 3.6%、block10 11.1%、block12 18.0%、input 3.7%，13 组均为 0–18%），第 2–30 epoch 全部为 0；cosine 由 ep1 约 0.15–0.58 升至 ep30 约 0.92–0.99，辅助/主范数比稳定约 0.07–0.10，故训练后段投影几乎不触发。相对 parent B seed 2025 仅 SL `E_q*` 略低（3.4561 vs 3.4839），但 `E_pose*`/`fail30` 更差。未做 paired bootstrap，不自动锁定或关闭方向。
