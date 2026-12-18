# zznet-S_baseline_v1.9_d2b_261217_seed2026

- 配置：`configs/active/zznet-S-d2b-surface-exposure.yaml`（D2-B，`LOCAL_EXPOSURE.REGION surface`）；基于 `zznet_v1.1`，仅训练期加物理表面局部曝光
- 日期：2026-12-18 09:02–15:57 训练；2026-12-18 15:58–16:16 测试
- 权重：`checkpoints/zznet-S_baseline_v1.9_d2b_261217_seed2026/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子确认（seed 2026），synthetic 全量 11,994；Params 22,725,003 / FLOPs 48,070,150,144，时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.887258 | 0.01844 | 0.06884 | 0.816% (55) | 0 | 6740 |
| sunlamp | 3.378787 | 0.01716 | 0.07613 | 0.896% (25) | 0 | 2791 |
| synthetic | 0.603868 | 0.00404 | 0.01458 | 0.042% (5) | 0 | 11994 |

## 结论

- 同配置种子确认：相对 v1.1 seed 2026，lightbox E_q* −0.159°（CI 含 0）、sunlamp −0.585° [−0.974,−0.232]、synthetic +0.028°（CI 含 0）；三 seed 合并 sunlamp 3.425°、lightbox 2.860°、synthetic 0.607°。
- 两套压力集均差于 v1.1（旧 +0.519° [0.078,0.970]、F30 27→35；新 +0.826° [0.515,1.160]、F30 21→32），预登记主筛选方向不一致。
- 结论：Sunlamp 改善在 seed 2026 复现，但压力集与干净合成未复现收益；HIL 为开发域，是否锁定待用户确认，不据此调参。证据：`results/diagnostics/d2b_confirm_261218/summary.json`。
