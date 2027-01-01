# zznet-S_baseline_v2.2_midgeom_layer_decay95_270101_seed2025

- 结论：相对直接对照 MiDGeom-H seed 2025，Lightbox `E_q*`/`E_pose*` 点估计略好、fail30 持平，Sunlamp `E_q*`/fail30 退化，Synthetic `E_q*` 更好但 fail30 5→6，状态 `mixed`。相对 LayerDecay 0.90，Lightbox 退化收窄，但未保留其 Sunlamp/Synthetic 收益。单 seed；未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。
- 配置：`configs/active/zznet-S-midgeom-layer-decay95.yaml`（MiDGeom-H + `LAYER_DECAY 0.95`）。快照：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_270101_seed2025/config.yaml`。
- 日期：2027-01-01 18:38:00 启动（GPU 0），22:42:43 完成 rc=0；22:49–22:57 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2.2_midgeom_layer_decay95_270101_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991；latency 3.822 / 3.896 ms（median / P95，`cost.json`）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`；墙钟 4h 4m 43s；平均 322.2 ms/batch

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.721564 | 0.01560 | 0.06310 | 0.7418% (50) | 0 | 6740 |
| sunlamp | 3.295001 | 0.01636 | 0.07387 | 0.7166% (20) | 0 | 2791 |
| synthetic | 0.566957 | 0.00398 | 0.01388 | 0.0500% (6) | 0 | 11994 |
## 结论

- 相对 H（LB 2.739549° / 0.01530 / 0.06312 / F30 50；SL 3.261023° / 0.01791 / 0.07482 / F30 19；SY 0.596417° / 0.00393 / 0.01434 / F30 5）：LB `E_q*` −0.017985°、SL +0.033978°、SY −0.029460°；fail30 LB 50→50（救回 18 / 新增 18 / 持续 32）、SL 19→20（6 / 7 / 13）、SY 5→6（1 / 2 / 4）。
- 相对 README 第一阶段：LB/SL `E_q*`/`E_pose*`/fail30 点估计达线。进阶 `E_q*` 两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_270101_seed2025/`。
