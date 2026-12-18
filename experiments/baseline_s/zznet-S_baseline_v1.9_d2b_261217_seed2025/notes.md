# zznet-S_baseline_v1.9_d2b_261217_seed2025

- 配置：`configs/active/zznet-S-d2b-surface-exposure.yaml`（D2-B，`LOCAL_EXPOSURE.REGION surface`）；基于 `zznet_v1.1`，仅训练期加物理表面局部曝光
- 日期：2026-12-17 21:51–2026-12-18 04:07 训练；2026-12-18 测试
- 权重：`checkpoints/zznet-S_baseline_v1.9_d2b_261217_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；单模型筛选（seed 2025）；synthetic 全量 11,994；Params 22,725,003 / FLOPs 48,070,150,144，时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.882204 | 0.01541 | 0.06571 | 0.772% (52) | 0 | 6740 |
| sunlamp | 3.441076 | 0.01803 | 0.07809 | 0.824% (23) | 0 | 2791 |
| synthetic | 0.622636 | 0.00405 | 0.01492 | 0.033% (4) | 0 | 11994 |

## 结论

- 两套压力集主筛选均未通过（相对 v1.1：旧 2048 `E_q*` +0.054°、F30 27→39；新 2048 +0.690°、F30 20→25），D2-B 也显著差于 D2-A（旧 +0.856°、新 +1.757°）。
- 干净合成全量退化（`E_q*` +0.044° [0.026,0.069]，F30 3→4）；HIL lightbox +0.067°（CI 含 0，F30 52）、sunlamp −0.357°（F30 23）。
- 真实表面几何在本轮未提供优于随机区域的收益；按预登记否决条件关闭 D2-B 方向，不推进多 seed，不读 HIL 调参。证据：`results/tables/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed2025/`、`results/diagnostics/d2_stress_eval/`。
