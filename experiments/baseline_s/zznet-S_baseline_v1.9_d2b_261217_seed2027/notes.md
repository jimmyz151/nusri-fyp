# zznet-S_baseline_v1.9_d2b_261217_seed2027

- 配置：`configs/active/zznet-S-d2b-surface-exposure.yaml`（D2-B，`LOCAL_EXPOSURE.REGION surface`）；基于 `zznet_v1.1`，仅训练期加物理表面局部曝光
- 日期：2026-12-18 09:02–15:52 训练；2026-12-18 15:58–16:20 测试
- 权重：`checkpoints/zznet-S_baseline_v1.9_d2b_261217_seed2027/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子确认（seed 2027），synthetic 全量 11,994；Params 22,725,003 / FLOPs 48,070,150,144，时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.811236 | 0.01637 | 0.06544 | 0.786% (53) | 0 | 6740 |
| sunlamp | 3.454048 | 0.01711 | 0.07740 | 0.967% (27) | 0 | 2791 |
| synthetic | 0.594307 | 0.00401 | 0.01439 | 0.033% (4) | 0 | 11994 |

## 结论

- 同配置种子确认：相对 v1.1 seed 2027，lightbox E_q* −0.154°（CI 含 0）、sunlamp −0.688° [−1.100,−0.314]、synthetic +0.016°（CI 含 0）；三 seed 合并 sunlamp 3.425°、lightbox 2.860°、synthetic 0.607°。
- 两套压力集均差于 v1.1（旧 +0.865° [0.407,1.359]、F30 25→38；新 +0.902° [0.568,1.257]、F30 20→27），预登记主筛选方向不一致。
- 结论：Sunlamp 改善在 seed 2027 复现，但压力集与干净合成未复现收益；HIL 为开发域，是否锁定待用户确认，不据此调参。证据：`results/diagnostics/d2b_confirm_261218/summary.json`。
