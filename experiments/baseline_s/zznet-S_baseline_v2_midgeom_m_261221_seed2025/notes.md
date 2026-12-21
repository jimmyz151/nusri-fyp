# zznet-S_baseline_v2_midgeom_m_261221_seed2025

- 配置：`configs/active/zznet-S-midgeom-m.yaml`（MiDGeom-M：12 层直接输出 FP32 分解为 `X_1=F_avg`、`X_2..X_12=F_l-F_(l-1)` 后送入 H 相同的 12 个独立投影；直接对照 H）
- 日期：2026-12-21 17:08:21 启动训练，23:13:26 完成；2026-12-21 23:58–2026-12-22 00:11 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_m_261221_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2025 单模型探索；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991（同 H）；训练峰值显存 12,790 MiB（reserved 24,862）；训练耗时 6h05m（平均 480.0 ms/batch）；时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.784457 | 0.01643 | 0.06502 | 0.757% (51) | 0 | 6740 |
| sunlamp | 3.730191 | 0.01787 | 0.08297 | 1.147% (32) | 0 | 2791 |
| synthetic | 0.619309 | 0.00410 | 0.01491 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对直接对照 H seed 2025（LB 2.7395°/0.06312/50；SL 3.2610°/0.07482/19；SY 0.5964°/F30 5）：三域 `E_q*` 均退化（LB +0.045°、SL +0.469°、SY +0.023°），两真实域 `E_pose*` 更高、`fail30` 更多（LB 50→51、SL 19→32），LB `E_t*` 0.01530→0.01643 变差。状态：`negative`（单 seed 探索，不正式关闭）。
- M 同时改变前向表示与反向路径，该结果不能单独归因于“消除信息冗余”或多深度互补；相对 parent B seed 2025 也仅 SL `E_q*`/`fail30` 更差、LB 略差。未做 paired bootstrap，不自动锁定或关闭方向。
