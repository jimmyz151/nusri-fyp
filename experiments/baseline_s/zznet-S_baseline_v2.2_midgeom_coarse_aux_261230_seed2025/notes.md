# zznet-S_baseline_v2.2_midgeom_coarse_aux_261230_seed2025

- 结论：相对直接对照 MiDGeom-H seed 2025，Sunlamp `E_q*`/`E_t*`/`E_pose*` 略好但 fail30 19→23，Lightbox `E_q*`/`E_t*`/`E_pose*` 更差、fail30 50→49，状态 `mixed`。单 seed 探索，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线基线仍为 `zznet_v2.2` MiDGeom-H。
- 配置：`configs/active/zznet-S-midgeom-coarse-aux.yaml`（MiDGeom-H，仅 `MIDDLE_SUPERVISION.COARSE_AUX True`；推理仍为 Backbone + 原热图头）
- 日期：2026-12-30 16:00:35–2026-12-31 07:54:03 训练 rc=0（GPU 1）；07:54–08:15 三域全量测试；`logs/...autotest.status` = DONE
- 权重：`checkpoints/zznet-S_baseline_v2.2_midgeom_coarse_aux_261230_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 4.382 ms median / 5.076 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.798608 | 0.01697 | 0.06581 | 0.7270% (49) | 0 | 6740 |
| sunlamp | 3.232716 | 0.01741 | 0.07383 | 0.8241% (23) | 0 | 2791 |
| synthetic | 0.634746 | 0.00415 | 0.01523 | 0.0334% (4) | 0 | 11994 |
## 结论

- 相对 H（LB 2.739549° / 0.01530 / 0.06312 / F30 50；SL 3.261023° / 0.01791 / 0.07482 / F30 19；SY 0.596417° / 0.00393 / 0.01434 / F30 5）：LB `E_q*` +0.059059°、SL −0.028307°、SY +0.038329°；fail30 LB 50→49（救回 19 / 新增 18 / 持续 31）、SL 19→23（6 / 10 / 13）、SY 5→4（1 / 0 / 4）。工程验证 `results/diagnostics/midgeom_coarse_aux_verify_261230/summary.json` ok true。
- 相对 README 第一阶段：LB `E_q*` 点估计达线但 `E_pose*` 未达；SL 三项点估计达线；两域 fail30 达 20% 降幅；进阶目标两域均未达。不能写成跨域共同收益。证据：`results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_coarse_aux_261230_seed2025/`。
