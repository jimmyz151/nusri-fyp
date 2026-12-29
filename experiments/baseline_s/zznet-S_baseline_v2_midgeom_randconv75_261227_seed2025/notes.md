# zznet-S_baseline_v2_midgeom_randconv75_261227_seed2025

- 结论：相对直接对照 MiDGeom-H seed 2025，Lightbox `E_q*`/fail30 点估计略好（`E_q*` −0.011342°、F30 50→47）但 `E_t*`/`E_pose*` 略高；Sunlamp 仅 `E_t*` 略低而 `E_q*`/`E_pose*`/fail30 更差；Synthetic 三指标与 fail30 均退化，未显示跨域共同收益，状态 `mixed`。单 seed 探索，不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-randconv75.yaml`（MiDGeom-H，仅 `AUGMENT.RANDOM_CONV_PROB` 0.5→0.75）
- 日期：2026-12-27 21:53 启动训练，2026-12-28 04:33 完成 rc=0；04:34–04:46 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_randconv75_261227_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 4.340 ms median / 4.437 ms P95（batch 1，1500 frames，`cost.json`）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.728207 | 0.01564 | 0.06326 | 0.697% (47) | 0 | 6740 |
| sunlamp | 3.347655 | 0.01749 | 0.07591 | 0.788% (22) | 0 | 2791 |
| synthetic | 0.638672 | 0.00415 | 0.01529 | 0.050% (6) | 0 | 11994 |
## 结论

- 相对 H（LB 2.739549° / 0.01530 / 0.06312 / F30 50；SL 3.261023° / 0.01791 / 0.07482 / F30 19；SY 0.596417° / 0.00393 / 0.01434 / F30 5）：LB `E_q*` −0.011342°、SL +0.086632°、SY +0.042254°；fail30 LB 50→47（救回 19 / 新增 16 / 持续 31）、SL 19→22（9 / 12 / 10）、SY 5→6（1 / 2 / 4）。
- 相对 README 第一阶段：LB 与 SL 三项点估计均达线（LB 2.728°/0.06326/0.697%，SL 3.348°/0.07591/0.788%）但相对 H 无两域共同改善；进阶目标两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_randconv75_261227_seed2025/`。
