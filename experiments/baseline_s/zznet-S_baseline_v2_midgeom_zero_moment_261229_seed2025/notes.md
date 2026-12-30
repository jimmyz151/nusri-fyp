# zznet-S_baseline_v2_midgeom_zero_moment_261229_seed2025

- 结论：相对直接对照 MiDGeom-H seed 2025，两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`。单 seed 探索，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-zero-moment.yaml`（MiDGeom-H，仅 `AUGMENT.RANDCONV_ZERO_MOMENT True`；推理仍为 Backbone + 原热图头）
- 日期：2026-12-29 19:43:31–2026-12-30 12:09:07 训练 rc=0（GPU 0）；12:09–12:19 三域全量测试；`logs/...autotest.status` = DONE
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_zero_moment_261229_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 4.302 ms median / 4.370 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.855011 | 0.01692 | 0.06675 | 0.9199% (62) | 0 | 6740 |
| sunlamp | 3.388987 | 0.01884 | 0.07799 | 0.8599% (24) | 0 | 2791 |
| synthetic | 0.618534 | 0.00400 | 0.01480 | 0.0500% (6) | 0 | 11994 |
## 结论

- 相对 H（LB 2.739549° / 0.01530 / 0.06312 / F30 50；SL 3.261023° / 0.01791 / 0.07482 / F30 19；SY 0.596417° / 0.00393 / 0.01434 / F30 5）：LB `E_q*` +0.115462°、SL +0.127964°、SY +0.022117°；fail30 LB 50→62（救回 14 / 新增 26 / 持续 36）、SL 19→24（6 / 11 / 13）、SY 5→6（1 / 2 / 4）。
- 相对 README 第一阶段：LB 三项未达线；SL 三项点估计达线但差于同 seed H；进阶目标两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_zero_moment_261229_seed2025/`。
