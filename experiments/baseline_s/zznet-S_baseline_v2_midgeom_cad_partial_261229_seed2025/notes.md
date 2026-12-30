# zznet-S_baseline_v2_midgeom_cad_partial_261229_seed2025

- 结论：相对直接 parent MiDGeom-CADFeedback seed 2025，Lightbox 全指标更好、Sunlamp 多数退化（仅 `E_t*` 略低），状态 `mixed`。单 seed 探索，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-cad-partial.yaml`（CADFeedback + `CAD_FEEDBACK.READOUT_GRAD_SCALE 0.50`；推理保留反馈分支并计入成本）
- 日期：2026-12-29 19:43:31–2026-12-30 11:41:45 训练 rc=0（GPU 1）；11:41–12:18 三域全量测试；`logs/...autotest.status` = DONE
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_cad_partial_261229_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,780,740 / FLOPs 48,096,119,910（与 CADFeedback 相同）；训练 Params 23,983,728（训练专用 1,202,988）；latency 5.570 ms median / 7.767 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；推理 peak_mem 124.67 MB；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.883903 | 0.01552 | 0.06586 | 0.8012% (54) | 0 | 6740 |
| sunlamp | 3.407791 | 0.01865 | 0.07813 | 0.9316% (26) | 0 | 2791 |
| synthetic | 0.614831 | 0.00394 | 0.01467 | 0.0334% (4) | 0 | 11994 |
## 结论

- 相对 CADFeedback（LB 2.900746° / 0.01792 / 0.06854 / F30 61；SL 3.113557° / 0.01881 / 0.07315 / F30 19；SY 0.610896° / 0.00402 / 0.01468 / F30 5）：LB `E_q*` −0.016843°、SL +0.294234°、SY +0.003935°；fail30 LB 61→54（救回 20 / 新增 13 / 持续 41）、SL 19→26（5 / 12 / 14）、SY 5→4（1 / 0 / 4）。相对 H 两真实域 `E_q*`/`E_pose*`/fail30 均更高；相对 CADDecoupled LB/SL `E_q*` 更高。
- 相对 README 第一阶段：LB 三项未达线；SL 三项点估计达线但差于 parent；进阶目标两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_cad_partial_261229_seed2025/`。
