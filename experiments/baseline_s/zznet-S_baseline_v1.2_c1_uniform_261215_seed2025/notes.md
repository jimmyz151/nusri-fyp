# zznet-S_baseline_v1.2_c1_uniform_261215_seed2025

- 配置：`configs/active/zznet-S-consist-uniform.yaml`；基于 v1.1（`noflip_shift`）+ `MODE research`，唯一方法变量 `CONSISTENCY.ENABLE True`（`SAMPLE uniform`、`SURFACE_BALANCED False`、`FEATURE backbone_final`、`NUM_POINTS 64`、`WEIGHT 0.1`、`PATCH_PURITY 0.75`）
- 日期：2026-12-15 21:27 训练至 2026-12-16 03:13；权重：`checkpoints/zznet-S_baseline_v1.2_c1_uniform_261215_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子 2025（单模型探索）；Params 22,725,003 / FLOPs 48,070,150,144（`cost.json`，时延未实测）；训练约 440–466 ms/batch

## 指标（全量：synthetic 11,994）

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.885305 | 0.01694 | 0.06729 | 0.831% (56) | 0 | 6740 |
| sunlamp | 3.849703 | 0.02067 | 0.08786 | 1.111% (31) | 0 | 2791 |
| synthetic | 0.584217 | 0.00388 | 0.01408 | 0.033% (4) | 0 | 11994 |

## 结论

- C1 对照：相对 v1.1（2.8151 / 3.7980 / 0.5787，F30 50/29/3）lightbox +0.070°、sunlamp +0.052°、synthetic +0.006°（配对 bootstrap CI 均含 0），F30 56/31/4 略升；相对 B0（3.0934 / 4.1879）E_q* 仍降约 6.7% / 8.1%。
- 训练期一致性收敛：末轮 `cons_feat_cos` 0.98357、`cons_grad_ratio` 0.0039、梯度方向余弦 +0.293；未提升、也未显著破坏定位，作为 C2 的等成本对照。
- 单模型（seed 2025）方向结果，无多 seed 确认。
