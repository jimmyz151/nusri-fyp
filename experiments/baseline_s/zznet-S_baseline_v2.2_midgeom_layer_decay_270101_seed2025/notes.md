# zznet-S_baseline_v2.2_midgeom_layer_decay_270101_seed2025

- 结论：相对直接对照 MiDGeom-H seed 2025，Sunlamp/Synthetic 全指标点估计更好，Lightbox 全指标退化，状态 `mixed`。单 seed 探索；未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线基线仍为 `zznet_v2.2` MiDGeom-H。
- 配置：`configs/active/zznet-S-midgeom-layer-decay.yaml`（MiDGeom-H + `TRAIN.BACKBONE_LR_MODE layer_decay`，`LAYER_DECAY 0.90`；推理仍为 Backbone + 原热图头）。快照：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay_270101_seed2025/config.yaml`。
- 日期：2027-01-01 10:44:07 启动（GPU 0），epoch 8 后续训 14:28:25–17:11:28 rc=0；17:11–17:19 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2.2_midgeom_layer_decay_270101_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 3.809 ms median / 3.876 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.846400 | 0.01700 | 0.06667 | 0.8160% (55) | 0 | 6740 |
| sunlamp | 2.975822 | 0.01704 | 0.06898 | 0.6091% (17) | 0 | 2791 |
| synthetic | 0.546850 | 0.00361 | 0.01316 | 0.0334% (4) | 0 | 11994 |
## 结论

- 相对 H（LB 2.739549° / 0.01530 / 0.06312 / F30 50；SL 3.261023° / 0.01791 / 0.07482 / F30 19；SY 0.596417° / 0.00393 / 0.01434 / F30 5）：LB `E_q*` +0.106851°、SL −0.285201°、SY −0.049567°；fail30 LB 50→55（救回 19 / 新增 24 / 持续 31）、SL 19→17（8 / 6 / 11）、SY 5→4（2 / 1 / 3）。相对均值学习率对照 BackboneLR，三域 `E_q*` 点估计更低，但不能单独写成跨域共同收益。
- 相对 README 第一阶段：LB `E_q*`/`E_pose*`/fail30 未达线；SL 三项点估计达线。进阶 `E_q*` 仅 SL 点估计达线，LB 未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay_270101_seed2025/`。
