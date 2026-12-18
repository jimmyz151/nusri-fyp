# zznet-S_baseline_v1.8_d2a_261217_seed2025

- 配置：`configs/active/zznet-S-d2a-random-exposure.yaml`（D2-A，`LOCAL_EXPOSURE.REGION random`）；基于 `zznet_v1.1`，仅训练期加随机区域局部曝光
- 日期：2026-12-17 21:51–2026-12-18 04:37 训练；2026-12-18 测试
- 权重：`checkpoints/zznet-S_baseline_v1.8_d2a_261217_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；单模型筛选（seed 2025）；synthetic 全量 11,994；Params 22,725,003 / FLOPs 48,070,150,144，时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.191225 | 0.01760 | 0.07330 | 0.979% (66) | 0 | 6740 |
| sunlamp | 3.385664 | 0.02032 | 0.07941 | 1.218% (34) | 0 | 2791 |
| synthetic | 0.645859 | 0.00419 | 0.01546 | 0.042% (5) | 0 | 11994 |

## 结论

- 两套压力集主筛选通过（相对 v1.1：旧 2048 `E_q*` −0.802°、F30 27→18；新 2048 −1.067°、F30 20→5；逐帧配对方向一致），但 `edge_angle>=85°` F30 8 > 6、期望未全达。
- 干净合成全量退化（`E_q*` +0.067° [0.036,0.106]，F30 3→5）；HIL 两域方向不一致（lightbox +0.376°、F30 50→66；sunlamp −0.412°、F30 29→34）。
- 压力集收益未在干净合成与 lightbox 兑现，真实域仅作一次性报告，不据此调参；是否锁定待用户确认。证据：`results/tables/baseline_s/zznet-S_baseline_v1.8_d2a_261217_seed2025/`、`results/diagnostics/d2_stress_eval/`。
