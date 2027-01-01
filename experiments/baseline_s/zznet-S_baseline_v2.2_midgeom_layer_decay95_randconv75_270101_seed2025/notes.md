# zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_270101_seed2025

- 结论：相对直接对照 MiDGeom-H seed 2025，两真实域 `E_q*`/`E_t*`/`E_pose*` 点估计均更好，LB fail30 50→35，SL fail30 19→19，Synthetic 全指标更好，状态 `mixed`。同 Decay 0.95 下提高 RandConv 概率后 Lightbox 进一步改善。单 seed；未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。
- 配置：`configs/active/zznet-S-midgeom-layer-decay95-randconv75.yaml`（LayerDecay95 + `RANDOM_CONV_PROB 0.75`）。快照：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_270101_seed2025/config.yaml`。
- 日期：2027-01-01 18:38:05 启动（GPU 1），22:27:38 完成 rc=0；22:32–22:41 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_270101_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991；latency 3.732 / 3.795 ms（median / P95，`cost.json`）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`；墙钟 3h 49m 33s；平均 301.9 ms/batch

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.502141 | 0.01492 | 0.05859 | 0.5193% (35) | 0 | 6740 |
| sunlamp | 3.078765 | 0.01609 | 0.06982 | 0.6808% (19) | 0 | 2791 |
| synthetic | 0.584389 | 0.00392 | 0.01412 | 0.0250% (3) | 0 | 11994 |
## 结论

- 相对 H（LB 2.739549° / 0.01530 / 0.06312 / F30 50；SL 3.261023° / 0.01791 / 0.07482 / F30 19；SY 0.596417° / 0.00393 / 0.01434 / F30 5）：LB `E_q*` −0.237408°、SL −0.182258°、SY −0.012028°；fail30 LB 50→35（救回 25 / 新增 10 / 持续 25）、SL 19→19（9 / 9 / 10）、SY 5→3（2 / 0 / 3）。相对同 seed LayerDecay95，LB/SL `E_q*` 更低。
- 相对 README 第一阶段：LB/SL `E_q*`/`E_pose*`/fail30 点估计达线。进阶 `E_q*` 两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_270101_seed2025/`。
