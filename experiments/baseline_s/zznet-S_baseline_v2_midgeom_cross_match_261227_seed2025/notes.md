# zznet-S_baseline_v2_midgeom_cross_match_261227_seed2025

- 结论：相对直接对照 MiDGeom-H seed 2025，三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 LB/SL 更多（LB 2.909660° / 0.06843 / 63 vs 2.739549° / 0.06312 / 50；SL 3.425466° / 0.08085 / 23 vs 3.261023° / 0.07482 / 19；SY 0.607445° / 0.01459 / 5 vs 0.596417° / 0.01434 / 5），状态 `negative`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-cross-match.yaml`（MiDGeom-H + 训练专用跨视图关键点检索 KL `CROSS_MATCH.ENABLE`，`TEMPERATURE 0.07`、`WEIGHT 0.03`，作用于主热图头第二次 GELU 后特征；无新增可学习参数，推理不变）
- 日期：2026-12-27 13:16:57–19:56:40 训练 rc=0（约 6h39m）；19:56:40–20:07:39 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_cross_match_261227_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988，与 H 相同）；latency 4.366 ms median / 4.469 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.909660 | 0.01765 | 0.06843 | 0.935% (63) | 0 | 6740 |
| sunlamp | 3.425466 | 0.02106 | 0.08085 | 0.824% (23) | 0 | 2791 |
| synthetic | 0.607445 | 0.00398 | 0.01459 | 0.042% (5) | 0 | 11994 |

## 结论

- 相对 H：LB `E_q*` +0.170111°、`E_t*` 0.01530→0.01765、`E_pose*` 0.06312→0.06843、fail30 50→63；SL +0.164443°、`E_t*` 0.01791→0.02106、`E_pose*` 0.07482→0.08085、fail30 19→23；SY +0.011028°、`E_t*` 0.00393→0.00398、`E_pose*` 0.01434→0.01459、fail30 5→5。逐帧配对 fail30：LB 救回 14 / 新增 27 / 持续 36，SL 7 / 11 / 12，SY 1 / 1 / 4。相对同 seed MidGeom-B：LB +0.186383° 且 fail30 52→63，SL −0.058407° 且 fail30 26→23，SY +0.022392°；相对同 seed D2-B：LB +0.027456°、SL −0.015610°、SY −0.015191°。相对 README 第一阶段：本 seed 点估计 LB 三项未达线、SL 三项点估计达线；进阶目标两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_cross_match_261227_seed2025/`、`results/diagnostics/midgeom_cross_match_verify/paired_vs_h.json`。
