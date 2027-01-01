# zznet-S_baseline_v2.2_midgeom_surface_robust_261231_seed2025

- 结论：相对直接对照 MiDGeom-H seed 2025，Lightbox 全指标退化；Sunlamp `E_q*`/`E_pose*` 点估计略好但 `E_t*` 更高、fail30 19→25，状态 `mixed`。单 seed 探索；配对 bootstrap 两真实域 `E_q*` 95% CI 含 0；不宣称显著、不锁定、不正式关闭。当前方法线基线仍为 `zznet_v2.2` MiDGeom-H。
- 配置：`configs/active/zznet-S-midgeom-surface-robust.yaml`（MiDGeom-H + `LOCAL_EXPOSURE.SURFACE_PAIR_MODE robust`；推理仍为 Backbone + 原热图头）。快照：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_surface_robust_261231_seed2025/config.yaml`。
- 日期：2026-12-31 18:51:26–23:31:59 训练 rc=0（GPU 1）；23:31–23:40 三域全量测试；PIPELINE_DONE 23:40:31
- 权重：`checkpoints/zznet-S_baseline_v2.2_midgeom_surface_robust_261231_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 3.764 ms median / 3.972 ms P95（batch 1，1500 frames，console Inference cost，synthetic 最后一次）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.773205 | 0.01719 | 0.06559 | 0.8309% (56) | 0 | 6740 |
| sunlamp | 3.232663 | 0.01822 | 0.07464 | 0.8957% (25) | 0 | 2791 |
| synthetic | 0.587132 | 0.00389 | 0.01414 | 0.0417% (5) | 0 | 11994 |
## 结论

- 相对 H（LB 2.739549° / 0.01530 / 0.06312 / F30 50；SL 3.261023° / 0.01791 / 0.07482 / F30 19；SY 0.596417° / 0.00393 / 0.01434 / F30 5）：LB `E_q*` +0.033656°、SL −0.028360°、SY −0.009285°；fail30 LB 50→56（救回 15 / 新增 21 / 持续 35）、SL 19→25（3 / 9 / 16）、SY 5→5（1 / 1 / 4）。配对 bootstrap（10000，seed 20261231）LB/SL/SY `E_q*` CI 均含 0。训练期 four-view 扩展改变预算，无 equal-cost 对照。
- 相对 README 第一阶段：LB `E_q*` 点估计达线但 `E_pose*` 与 fail30 未达；SL 三项点估计达线但 fail30 差于同 seed H；进阶目标两域均未达。不能写成跨域共同收益。证据：`results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_surface_robust_261231_seed2025/`、`results/diagnostics/midgeom_surface_pair_perframe_261231/paired_summary.json`。
