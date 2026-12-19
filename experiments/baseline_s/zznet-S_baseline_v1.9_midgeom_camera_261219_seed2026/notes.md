# zznet-S_baseline_v1.9_midgeom_camera_261219_seed2026

- 配置：`configs/active/zznet-S-midgeom-camera.yaml`（实验 B camera 核心候选；基于 v1.9 D2-B + Block 10 44 通道训练专用辅助头；推理仅保留原 Backbone + Heatmap Head）
- 日期：2026-12-19 训练（12:33 起）；2026-12-19 测试
- 权重：`checkpoints/zznet-S_baseline_v1.9_midgeom_camera_261219_seed2026/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2026（B 三 seed 之一）；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,780,535（辅助头 +1,055,532）；时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.740704 | 0.01624 | 0.06407 | 0.668% (45) | 0 | 6740 |
| sunlamp | 3.412771 | 0.02038 | 0.07994 | 0.896% (25) | 0 | 2791 |
| synthetic | 0.598446 | 0.00391 | 0.01435 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对同 seed v1.9：Lightbox E_q* -0.1466°（fail30 55→45）；Sunlamp +0.0340°（fail30 25→25）；synthetic -0.0054°（fail30 4→4）。
- B 三 seed 汇总见 `docs/zznet-knowledge/00_Index/current-state.md`；单 seed 记录仅作汇总证据，不单独判读。
