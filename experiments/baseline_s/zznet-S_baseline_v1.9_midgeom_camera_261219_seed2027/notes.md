# zznet-S_baseline_v1.9_midgeom_camera_261219_seed2027

- 配置：`configs/active/zznet-S-midgeom-camera.yaml`（实验 B camera 核心候选；基于 v1.9 D2-B + Block 10 44 通道训练专用辅助头；推理仅保留原 Backbone + Heatmap Head）
- 日期：2026-12-19 训练（12:33 起）；2026-12-19 测试
- 权重：`checkpoints/zznet-S_baseline_v1.9_midgeom_camera_261219_seed2027/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2027（B 三 seed 之一）；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,780,535（辅助头 +1,055,532）；时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.769308 | 0.01728 | 0.06562 | 0.697% (47) | 0 | 6740 |
| sunlamp | 3.313786 | 0.01781 | 0.07565 | 0.824% (23) | 0 | 2791 |
| synthetic | 0.607295 | 0.00398 | 0.01458 | 0.042% (5) | 0 | 11994 |

## 结论

- 相对同 seed v1.9：Lightbox E_q* -0.0419°（fail30 53→47）；Sunlamp -0.1403°（fail30 27→23）；synthetic +0.0130°（fail30 4→5）。
- B 三 seed 汇总见 `docs/zznet-knowledge/00_Index/current-state.md`；单 seed 记录仅作汇总证据，不单独判读。
