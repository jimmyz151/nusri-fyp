# zznet-S_baseline_v2.2_midgeom_body_rotation_261230_seed2025

- 结论：相对直接对照 MiDGeom-H seed 2025，两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`。单 seed 探索，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线基线仍为 `zznet_v2.2` MiDGeom-H。
- 配置：`configs/active/zznet-S-midgeom-body-rotation.yaml`（MiDGeom-H，仅 `MIDDLE_SUPERVISION.BODY_ROTATION True`；推理仍为 Backbone + 原热图头）
- 日期：2026-12-30 16:00:35–2026-12-31 08:13:02 训练 rc=0（GPU 0）；08:13–08:22 三域全量测试；`logs/...autotest.status` = DONE
- 权重：`checkpoints/zznet-S_baseline_v2.2_midgeom_body_rotation_261230_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 4.302 ms median / 4.371 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.817811 | 0.01643 | 0.06561 | 0.7567% (51) | 0 | 6740 |
| sunlamp | 3.748853 | 0.01848 | 0.08391 | 0.9674% (27) | 0 | 2791 |
| synthetic | 0.617201 | 0.00405 | 0.01482 | 0.0250% (3) | 0 | 11994 |
## 结论

- 相对 H（LB 2.739549° / 0.01530 / 0.06312 / F30 50；SL 3.261023° / 0.01791 / 0.07482 / F30 19；SY 0.596417° / 0.00393 / 0.01434 / F30 5）：LB `E_q*` +0.078262°、SL +0.487830°、SY +0.020784°；fail30 LB 50→51（救回 16 / 新增 17 / 持续 34）、SL 19→27（5 / 13 / 14）、SY 5→3（2 / 0 / 3）。工程验证 `results/diagnostics/midgeom_body_rotation_verify_261230/summary.json` all_passed true。
- 相对 README 第一阶段：LB `E_q*`/`E_pose*` 未达线；SL `E_q*` 未达线；两域 fail30 点估计达 20% 降幅但差于同 seed H；进阶目标两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_body_rotation_261230_seed2025/`。
