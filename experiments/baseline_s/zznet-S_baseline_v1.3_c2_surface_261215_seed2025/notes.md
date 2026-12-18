# zznet-S_baseline_v1.3_c2_surface_261215_seed2025

- 配置：`configs/active/zznet-S-consist-surface.yaml`；基于 v1.1（`noflip_shift`）+ `MODE research` + `CONSISTENCY.ENABLE True`（`SAMPLE surface`、`SURFACE_BALANCED True`）；其余与 C1 相同（`FEATURE backbone_final`、`NUM_POINTS 64`、`WEIGHT 0.1`、`PATCH_PURITY 0.75`）
- 日期：2026-12-15 21:27 训练至 2026-12-16 03:24；权重：`checkpoints/zznet-S_baseline_v1.3_c2_surface_261215_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子 2025（单模型探索）；Params 22,725,003 / FLOPs 48,070,150,144（`cost.json`，时延未实测）；训练约 415–458 ms/batch

## 指标（全量：synthetic 11,994）

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.899343 | 0.01542 | 0.06602 | 0.905% (61) | 0 | 6740 |
| sunlamp | 3.958395 | 0.02717 | 0.09625 | 1.505% (42) | 0 | 2791 |
| synthetic | 0.584500 | 0.00389 | 0.01409 | 0.033% (4) | 0 | 11994 |

## 结论

- 否决：C2 相对 C1（2.8853 / 3.8497，F30 56/31）两域 E_q* 均略高（lightbox +0.014°，CI [−0.162,+0.196]；sunlamp +0.109°，CI [−0.166,+0.380]），F30 61/42 更差，E_pose* sunlamp +0.0084；相对 v1.1 两域也退化且 CI 均含 0，干净合成无差异。表面均衡未带来独立收益，按预登记否决关闭。
- C2 末轮 `cons_feat_cos` 0.98241、`cons_grad_ratio` 0.0048、梯度方向余弦 +0.078（低于 C1 的 +0.293）；一致性已收敛但未转化为定位/位姿收益，不补 C3，不推进多 seed。
- 单模型（seed 2025）方向结果；理由记录见 `docs/zznet-knowledge/00_Index/current-state.md`。
