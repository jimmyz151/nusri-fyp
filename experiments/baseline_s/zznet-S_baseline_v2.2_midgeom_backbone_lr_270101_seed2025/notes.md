# zznet-S_baseline_v2.2_midgeom_backbone_lr_270101_seed2025

- 结论：相对直接对照 MiDGeom-H seed 2025，Sunlamp `E_q*`/`E_t*`/`E_pose*` 点估计略好但 fail30 19→22，Lightbox 全指标退化，状态 `mixed`。单 seed 探索；未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线基线仍为 `zznet_v2.2` MiDGeom-H。
- 配置：`configs/active/zznet-S-midgeom-backbone-lr.yaml`（MiDGeom-H + `TRAIN.BACKBONE_LR_MODE uniform`，`BACKBONE_LR_SCALE 0.5979753862658334`；推理仍为 Backbone + 原热图头）。快照：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_backbone_lr_270101_seed2025/config.yaml`。
- 日期：2027-01-01 10:44:07 启动（GPU 1），epoch 8 后续训 14:28:25–17:08:46 rc=0；17:11–17:20 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2.2_midgeom_backbone_lr_270101_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 3.819 ms median / 3.873 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.877305 | 0.01855 | 0.06877 | 0.9050% (61) | 0 | 6740 |
| sunlamp | 3.200961 | 0.01782 | 0.07369 | 0.7882% (22) | 0 | 2791 |
| synthetic | 0.592357 | 0.00411 | 0.01445 | 0.0334% (4) | 0 | 11994 |
## 结论

- 相对 H（LB 2.739549° / 0.01530 / 0.06312 / F30 50；SL 3.261023° / 0.01791 / 0.07482 / F30 19；SY 0.596417° / 0.00393 / 0.01434 / F30 5）：LB `E_q*` +0.137756°、SL −0.060062°、SY −0.004060°；fail30 LB 50→61（救回 18 / 新增 29 / 持续 32）、SL 19→22（9 / 12 / 10）、SY 5→4（1 / 0 / 4）。SY `E_t*`/`E_pose*` 略高。本臂是 LayerDecay 的均值学习率对照，不能把相对 H 的差值单独归因于均匀降低骨干学习率。
- 相对 README 第一阶段：LB `E_q*`/`E_pose*`/fail30 未达线；SL 三项点估计达线但 fail30 差于同 seed H。进阶目标两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_backbone_lr_270101_seed2025/`。
