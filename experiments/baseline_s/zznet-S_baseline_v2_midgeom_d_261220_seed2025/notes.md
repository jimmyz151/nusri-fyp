# zznet-S_baseline_v2_midgeom_d_261220_seed2025

- 配置：`configs/active/zznet-S-midgeom-d.yaml`（MiDGeom-D：viewpoint-aligned 方向 + 原 Gaussian-modulated MSE；Block 10 44 通道训练专用辅助头；parent = MidGeom-B / `zznet_v2`）
- 日期：2026-12-20 01:33 启动训练，08:03 完成；2026-12-20 三域测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_d_261220_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2025 单模型探索；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,780,535（辅助头 +1,055,532）；时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.866357 | 0.02069 | 0.07071 | 0.890% (60) | 0 | 6740 |
| sunlamp | 3.404437 | 0.01719 | 0.07661 | 0.860% (24) | 0 | 2791 |
| synthetic | 0.585244 | 0.00387 | 0.01408 | 0.025% (3) | 0 | 11994 |

## 结论

- 相对 parent MidGeom-B seed 2025（LB 2.7233°/0.06347/F30 52；SL 3.4839°/0.07842/F30 26；SY 0.5851°/F30 4）：LB E_q* +0.143°、E_pose* +0.0072、F30 52→60 退化；SL E_q* −0.080°、E_pose* 0.07661 vs 0.07842 略好、F30 26→24；SY 0.5852° 基本持平。两域方向不一致，单 seed 探索，不宣称跨域收益；latency missing。
- 相对 v1.9 seed 2025（LB 2.8822°、SL 3.4411°、SY 0.6226°）：LB −0.016°、SL −0.037°、SY −0.037°，但 F30 LB 52→60；未做配对 bootstrap / 多 seed 确认。
