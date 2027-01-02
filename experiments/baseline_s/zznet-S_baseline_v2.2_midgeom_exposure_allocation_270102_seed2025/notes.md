# zznet-S_baseline_v2.2_midgeom_exposure_allocation_270102_seed2025

- 结论：相对直接 parent LayerDecay95-RandConv75 seed 2025，两真实域 `E_q*` 与 fail30 均退化（LB 2.502141°→2.550065°、fail30 35→42；SL 3.078765°→3.219812°、fail30 19→20），`E_t*` 两域更低、`E_pose*` 两域更高，状态 `negative`。Synthetic `E_q*` 0.584389°→0.582647° 略低，fail30 3→4。单 seed；未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。
- 配置：`configs/active/zznet-S-midgeom-exposure-allocation.yaml`（parent + `LOCAL_EXPOSURE.ALLOCATION subset_swap`）。实验目录无 `config.yaml` 快照。
- 日期：2027-01-02 12:06:44 启动（GPU 0），epoch 25 后中断；15:40 续训未进入训练；15:42:28 AUTO_RESUME，16:22:20 完成；16:22:38–16:31:12 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2.2_midgeom_exposure_allocation_270102_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991；latency 3.853 / 3.907 ms（median / P95，`cost.json`）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`；实际训练段墙钟 4h 5m 7s；平均 322.5 ms/batch

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.550065 | 0.01440 | 0.05891 | 0.6231% (42) | 0 | 6740 |
| sunlamp | 3.219812 | 0.01582 | 0.07202 | 0.7166% (20) | 0 | 2791 |
| synthetic | 0.582647 | 0.00395 | 0.01412 | 0.0334% (4) | 0 | 11994 |
## 结论

- 相对 parent（LB 2.502141° / 0.01492 / 0.05859 / F30 35；SL 3.078765° / 0.01609 / 0.06982 / F30 19；SY 0.584389° / 0.00392 / 0.01412 / F30 3）：LB `E_q*` +0.047924°、SL +0.141047°、SY −0.001742°；fail30 LB 35→42（救回 14 / 新增 21 / 持续 21）、SL 19→20（8 / 9 / 11）、SY 3→4（0 / 1 / 3）。P95/P99 raw：LB 6.5116/20.0533→6.3409/21.6061，SL 6.3437/15.7929→6.5884/17.5259，SY 1.4373/3.0052→1.4327/3.1054。
- 相对 H seed 2025：LB `E_q*` 2.550065° vs 2.739549° 更低、fail30 42 vs 50；SL `E_q*` 3.219812° vs 3.261023° 更低、fail30 20 vs 19。相对 README 第一阶段：LB/SL `E_q*`/`E_pose*`/fail30 点估计达线。进阶 `E_q*` 两域均未达。D2 allocation 30 epoch：original_valid=actual_valid=worker_triggered=430742，swap_pairs 90390，match 全 True；hist_before n4=79897，hist_after n4=34088。续训后 epoch 26–30 的 D2/CAE 计数与 epoch 1–5 相同。证据：`results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_exposure_allocation_270102_seed2025/`。
