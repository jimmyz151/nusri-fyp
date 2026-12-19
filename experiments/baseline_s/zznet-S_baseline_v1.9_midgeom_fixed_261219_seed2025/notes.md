# zznet-S_baseline_v1.9_midgeom_fixed_261219_seed2025

- 配置：`configs/active/zznet-S-midgeom-fixed.yaml`（A（fixed 方向同容量对照）；基于 v1.9 D2-B + Block 10 44 通道训练专用辅助头；推理仅保留原 Backbone + Heatmap Head）
- 日期：2026-12-19 训练（01:33 起）；2026-12-19 测试
- 权重：`checkpoints/zznet-S_baseline_v1.9_midgeom_fixed_261219_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2025 单模型探索；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,780,535（辅助头 +1,055,532）；时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.833615 | 0.01610 | 0.06556 | 0.816% (55) | 0 | 6740 |
| sunlamp | 3.450876 | 0.01693 | 0.07716 | 1.003% (28) | 0 | 2791 |
| synthetic | 0.586388 | 0.00388 | 0.01411 | 0.042% (5) | 0 | 11994 |

## 结论

- 相对 v1.9 seed 2025（LB 2.8822°/0.01541/0.06571/F30 52；SL 3.4411°/0.01803/0.07809/F30 23；SY 0.6226°/0.00405/0.01492/F30 4）：见笔记与 current-state 对比表；单 seed 探索，未做配对 bootstrap/多 seed 确认。
- A vs v1.9：LB E_q* −0.049°（F30 52→55）、SL +0.010°（23→28）、SY −6.0%（0.5864°）；A 未带来跨域收益，F30 两域略增。
