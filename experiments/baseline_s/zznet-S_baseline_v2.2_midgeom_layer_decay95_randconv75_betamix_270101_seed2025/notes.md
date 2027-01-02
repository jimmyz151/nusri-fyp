# zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_betamix_270101_seed2025

- 结论：相对直接 parent LayerDecay95-RandConv75 seed 2025，两真实域 `E_q*` 与 fail30 四项均退化（LB 2.502141°→2.600694°、fail30 35→49；SL 3.078765°→3.354670°、fail30 19→25），状态 `negative`。Synthetic `E_q*` 0.584389°→0.582530° 略低，但 fail30 3→5。单 seed；未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。
- 配置：`configs/active/zznet-S-midgeom-layer-decay95-randconv75-betamix.yaml`（parent + RC_mix α ~ Beta(2,2)）。快照：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_betamix_270101_seed2025/config.yaml`。
- 日期：2027-01-01 23:32:40 启动（GPU 0），2027-01-02 03:11:29 完成 rc=0；03:11:49–03:21:11 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_betamix_270101_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991；latency 4.325 / 4.963 ms（median / P95，`cost.json`）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`；墙钟 3h 38m 49s；平均 287.3 ms/batch

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.600694 | 0.01479 | 0.06018 | 0.7270% (49) | 0 | 6740 |
| sunlamp | 3.354670 | 0.01805 | 0.07660 | 0.8957% (25) | 0 | 2791 |
| synthetic | 0.582530 | 0.00377 | 0.01394 | 0.0417% (5) | 0 | 11994 |
## 结论

- 相对 parent（LB 2.502141° / 0.01492 / 0.05859 / F30 35；SL 3.078765° / 0.01609 / 0.06982 / F30 19；SY 0.584389° / 0.00392 / 0.01412 / F30 3）：LB `E_q*` +0.098553°、SL +0.275905°、SY −0.001859°；fail30 LB 35→49（救回 10 / 新增 24 / 持续 25）、SL 19→25（8 / 14 / 11）、SY 3→5（0 / 2 / 3）。P95/P99 raw：LB 6.5116/20.0533→6.6702/22.0574，SL 6.3437/15.7929→6.7386/26.1390，SY 1.4373/3.0052→1.4153/2.8719。
- 相对 H seed 2025：LB `E_q*` 2.600694° vs 2.739549° 更低、fail30 49 vs 50；SL `E_q*` 3.354670° vs 3.261023° 更高、fail30 25 vs 19。相对 README 第一阶段：LB/SL `E_q*`/`E_pose*`/fail30 点估计达线。进阶 `E_q*` 两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_betamix_270101_seed2025/`。
