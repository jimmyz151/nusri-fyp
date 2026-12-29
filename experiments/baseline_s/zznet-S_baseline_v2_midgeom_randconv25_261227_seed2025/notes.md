# zznet-S_baseline_v2_midgeom_randconv25_261227_seed2025

- 结论：相对直接对照 MiDGeom-H seed 2025，两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，仅 Synthetic `E_q*` 点估计略低但 `E_t*`/`E_pose*` 更高；状态 `negative`。单 seed 探索，不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-randconv25.yaml`（MiDGeom-H，仅 `AUGMENT.RANDOM_CONV_PROB` 0.5→0.25）
- 日期：2026-12-27 21:53 启动训练，2026-12-28 04:36 完成 rc=0；04:37–04:48 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_randconv25_261227_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 4.227 ms median / 4.316 ms P95（batch 1，1500 frames，`cost.json`）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.933358 | 0.01909 | 0.07028 | 0.846% (57) | 0 | 6740 |
| sunlamp | 3.665702 | 0.02012 | 0.08410 | 1.075% (30) | 0 | 2791 |
| synthetic | 0.595282 | 0.00401 | 0.01440 | 0.033% (4) | 0 | 11994 |
## 结论

- 相对 H（LB 2.739549° / 0.01530 / 0.06312 / F30 50；SL 3.261023° / 0.01791 / 0.07482 / F30 19；SY 0.596417° / 0.00393 / 0.01434 / F30 5）：LB `E_q*` +0.193809°、SL +0.404679°、SY −0.001135°；fail30 LB 50→57（救回 18 / 新增 25 / 持续 32）、SL 19→30（4 / 15 / 15）、SY 5→4（2 / 1 / 3）。
- 相对 README 第一阶段：LB 三项未达线；SL 三项点估计达线（`E_q*` 3.666°≤3.70、`E_pose*` 0.08410≤0.085、fail30 1.075%≤1.147%）但差于同 seed H；进阶目标两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_randconv25_261227_seed2025/`。
