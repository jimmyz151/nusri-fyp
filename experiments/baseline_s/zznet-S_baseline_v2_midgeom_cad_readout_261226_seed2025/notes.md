# zznet-S_baseline_v2_midgeom_cad_readout_261226_seed2025

- 结论：相对直接对照 MiDGeom-H 同 seed，三域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 3.096992° / 0.07305 / 69 vs H 2.739549° / 0.06312 / 50；SL 3.554533° / 0.08033 / 28 vs 3.261023° / 0.07482 / 19），状态 `negative`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-cad-readout.yaml`（MiDGeom-H + 独立训练专用 Block 8 `cad_readout` 辅助头；推理剥离，成本与 H 相同）
- 日期：2026-12-26 18:55:25–2026-12-27 01:38:09 训练 rc=0；01:38–01:49 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_cad_readout_261226_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,979,504（训练专用 1,254,501，含 readout 51,513）；latency 4.242 ms median / 4.335 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.096992 | 0.01900 | 0.07305 | 1.024% (69) | 0 | 6740 |
| sunlamp | 3.554533 | 0.01829 | 0.08033 | 1.003% (28) | 0 | 2791 |
| synthetic | 0.605749 | 0.00421 | 0.01478 | 0.050% (6) | 0 | 11994 |

## 结论

- 相对 H：LB `E_q*` +0.357443°、SL +0.293510°、SY +0.009332°；fail30 LB 50→69、SL 19→28、SY 5→6；LB `E_t*` 0.01530→0.01900、SL 0.01791→0.01829。相对同 seed MidGeom-B：LB +0.373715°、SL +0.070660°；相对同 seed D2-B：LB +0.214788°、SL +0.113457°、SY −0.016887°。相对 README 第一阶段：本 seed 点估计 LB 三项未达线、SL 三项点估计达线；进阶目标两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_cad_readout_261226_seed2025/`。
