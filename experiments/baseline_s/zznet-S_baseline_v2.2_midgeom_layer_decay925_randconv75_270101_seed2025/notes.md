# zznet-S_baseline_v2.2_midgeom_layer_decay925_randconv75_270101_seed2025

- 结论：相对直接 parent LayerDecay95-RandConv75 seed 2025，两真实域 `E_q*` 与 fail30 四项均退化（LB 2.502141°→2.581863°、fail30 35→40；SL 3.078765°→3.298344°、fail30 19→21），状态 `negative`。Synthetic `E_q*` 0.584389°→0.576960° 略低，fail30 3→4；合成均值变化只作诊断。更强衰减同时改变层间 LR 分布与骨干均值 LR，差值不作浅层特征保护的单独归因。单 seed；未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。
- 配置：`configs/active/zznet-S-midgeom-layer-decay925-randconv75.yaml`（parent 仅 `LAYER_DECAY 0.95→0.925`）。快照：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay925_randconv75_270101_seed2025/config.yaml`。
- 日期：2027-01-01 23:33:52 启动（GPU 1），2027-01-02 03:15:53 完成 rc=0；03:16:19–03:25:41 三域全量测试。03:31 重复测试 FileExistsError，沿用首次成功输出。
- 权重：`checkpoints/zznet-S_baseline_v2.2_midgeom_layer_decay925_randconv75_270101_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991；latency 3.710 / 3.788 ms（median / P95，`cost.json`）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`；墙钟 3h 42m 1s；平均 291.4 ms/batch

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.581863 | 0.01548 | 0.06055 | 0.5935% (40) | 0 | 6740 |
| sunlamp | 3.298344 | 0.01763 | 0.07520 | 0.7524% (21) | 0 | 2791 |
| synthetic | 0.576960 | 0.00372 | 0.01379 | 0.0334% (4) | 0 | 11994 |
## 结论

- 相对 parent（LB 2.502141° / 0.01492 / 0.05859 / F30 35；SL 3.078765° / 0.01609 / 0.06982 / F30 19；SY 0.584389° / 0.00392 / 0.01412 / F30 3）：LB `E_q*` +0.079722°、SL +0.219579°、SY −0.007429°；fail30 LB 35→40（救回 12 / 新增 17 / 持续 23）、SL 19→21（9 / 11 / 10）、SY 3→4（0 / 1 / 3）。P95/P99 raw：LB 6.5116/20.0533→6.8678/20.3478，SL 6.3437/15.7929→6.5690/20.8485，SY 1.4373/3.0052→1.4202/2.9880。
- 相对 H seed 2025：LB `E_q*` 2.581863° vs 2.739549° 更低、fail30 40 vs 50；SL `E_q*` 3.298344° vs 3.261023° 更高、fail30 21 vs 19。相对 README 第一阶段：LB/SL `E_q*`/`E_pose*`/fail30 点估计达线。进阶 `E_q*` 两域均未达。epoch-30 drift 仅观察：parent patch/block1/block6/block12 0.527807/0.294230/0.445183/0.209281；本臂 0.370411/0.223822/0.383774/0.196321。证据：`results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay925_randconv75_270101_seed2025/`。
