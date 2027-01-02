---
id: KB-00-003
title: 当前状态与待决策事项（2027-01-02）
category: 00_Index
type: note
status: active
language: zh
created: 2026-12-18
updated: 2027-01-02
audience: [human, agent]
tags: [status, zznet_v1.1, D2-B, zznet_v2.2, MiDGeom-H, BodyRotation, CoarseAux, SurfaceMean, SurfaceRobust, LayerDecay, BackboneLR, LayerDecay95, LayerDecay925, BetaMix, ExposureAllocation, SurfaceReflectance, fail30, E_q, evidence-boundary, training-efficiency]
sources:
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - README.md
  - experiments/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed2025/metrics.csv
  - experiments/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed2026/metrics.csv
  - experiments/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed2027/metrics.csv
  - results/diagnostics/d2b_confirm_261218/summary.json
  - experiments/baseline_s/zznet-S_baseline_v3_dense_p_261222_seed2025/metrics.csv
  - results/diagnostics/dense_p_verify/summary.json
  - experiments/baseline_s/zznet-S_baseline_v3_pair_r_261222_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v3_pair_r_261222_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v3_joint_q_261222_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v3_joint_q_261222_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v3_pair_s_261222_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v3_pair_s_261222_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v3_pair_t_261222_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v3_pair_t_261222_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v3_pair_split_261223_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v3_pair_split_261223_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v3_pair_affine_261223_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v3_pair_affine_261223_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_edge_261223_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_edge_261223_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_pair_residual_261223_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_pair_residual_261223_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_pair_geometry_261224_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_pair_geometry_261224_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v3_pair_pair_geometry_261224_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v3_pair_pair_geometry_261224_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_rotation_projection_261224_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_rotation_projection_261224_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v3_pair_direction_261224_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v3_pair_direction_261224_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_structural_261225_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_structural_261225_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v3_pair_transport_261225_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v3_pair_transport_261225_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v3_pair_midpoint_261225_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v3_pair_midpoint_261225_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v3_pair_complement_261225_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v3_pair_complement_261225_seed2025/
  - results/diagnostics/pair_r_zznet-S_baseline_v3_pair_midpoint_261225_seed2025.json
  - results/diagnostics/pair_r_zznet-S_baseline_v3_pair_complement_261225_seed2025.json
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_detail_261226_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_detail_261226_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_cad_readout_261226_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_cad_readout_261226_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_fourier_mix_261226_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_fourier_mix_261226_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_cad_voting_261227_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_cad_voting_261227_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_rotation_competition_261227_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_rotation_competition_261227_seed2025/
  - results/diagnostics/midgeom_rotation_competition_verify/paired_vs_h.json
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_cross_match_261227_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_cross_match_261227_seed2025/
  - results/diagnostics/midgeom_cross_match_verify/paired_vs_h.json
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_randconv25_261227_seed2025/metrics.csv
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_randconv75_261227_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_randconv25_261227_seed2025/
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_randconv75_261227_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_zero_moment_261229_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_zero_moment_261229_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2_midgeom_cad_partial_261229_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2_midgeom_cad_partial_261229_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_body_rotation_261230_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_body_rotation_261230_seed2025/
  - results/diagnostics/midgeom_body_rotation_verify_261230/summary.json
  - experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_coarse_aux_261230_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_coarse_aux_261230_seed2025/
  - results/diagnostics/midgeom_coarse_aux_verify_261230/summary.json
  - experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_surface_mean_261231_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_surface_mean_261231_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_surface_robust_261231_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_surface_robust_261231_seed2025/
  - results/diagnostics/midgeom_surface_pair_perframe_261231/paired_summary.json
  - experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay_270101_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay_270101_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_backbone_lr_270101_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_backbone_lr_270101_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_270101_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_270101_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_270101_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_270101_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_betamix_270101_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_betamix_270101_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay925_randconv75_270101_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay925_randconv75_270101_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_exposure_allocation_270102_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_exposure_allocation_270102_seed2025/
  - experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_surface_reflectance_270102_seed2025/metrics.csv
  - results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_surface_reflectance_270102_seed2025/
related:
  - 00_Index/project-overview.md
  - 05_Experiments/baseline-s.md
  - 07_Decisions/decision-log.md
  - 09_Paper/missing-evidence.md
evidence_level: primary
---

# 当前状态与待决策事项（2027-01-02）

> 本页是知识库的现行状态记录，由 `independent-reviewer` 在每次训练/测试/评估结束后在同一轮刷新。判定以本页与磁盘 `experiments/<EXP>/metrics.csv` 为准；与原始记录冲突时以磁盘记录为准并同步更新本页。

## 结论

1. **冻结基线已结项**：`zznet-S-baseline` = `zznet-S_baseline_v1_261213`（seeds 2025/2026/2027），`E_q*` 3.088° / 4.062°、`fail30` 0.964% / 1.433%；相对 Paper SPNv3-S，sunlamp 优于论文（−7.1%），lightbox 略高但统计不可分（+1.44%，t=+0.72）。
2. **方法线参考 `zznet_v1.1`** = baseline + `noflip` + `shift`，三 seed 均值 `E_q*` 2.9423 ± 0.1173° / 3.9679 ± 0.1719°、`fail30` 0.816% / 1.230%；相对冻结基线均值 −4.7% / −2.3%，但逐 seed 方向不一致，两域仍高于 Stage-1 目标；保留为对照。
3. **当前方法线基线更新为 `zznet_v2.2`（MiDGeom-H，2026-12-30 用户确认）**：`zznet_v2` MidGeom-B + 12 层独立投影后拼接的训练专用方向监督（`configs/active/zznet-S-midgeom-h.yaml`；推理仍只保留原 Backbone + Heatmap Head，Params 22,725,003 / FLOPs 48,070,150,144，latency `missing`）。三 seed 均值（ddof=1）：`E_q*` **2.759 ± 0.049° / 3.299 ± 0.067°**、`E_t*` 0.01736 / 0.01716、`E_pose*` **0.06552 / 0.07474**、`fail30` **0.762% (154) / 0.764% (64)**、synthetic 0.600 ± 0.007°、fail30 0.039% (14)。相对 parent B：Sunlamp 三 seed 均改善（均值 −0.104°，fail30 74→64）；Lightbox 仅 seed 2026 改善，均值 +0.015°，fail30 144→154。未做 paired bootstrap / 正式 Stage 5 锁定。
4. **对照保留**：冻结基线、`zznet_v1.1`、D2-B（v1.9，`E_q*` 2.860 ± 0.043° / 3.425 ± 0.040°，fail30 0.791% / 0.896%）与 `zznet_v2` MidGeom-B（`E_q*` 2.7444 ± 0.0232° / 3.4035 ± 0.0854°，fail30 0.712% / 0.884%）继续作为历史对照。A（`midgeom_fixed`）仅 seed 2025，不补多 seed。
5. **2026-12-18 用户决定暂缓锁定**：正式锁定/进入 Stage 5 仍待用户确认；把 H 定为 `zznet_v2.2` 基线不等于 Stage 5 锁定。
6. **方向状态**：C1/C2、N2、N3、attw/attw12、FG_LOCK、keypoints 多数路线为 `negative` / `null`；K1 为 `paused`；历史 B 线/SPNv2/SPNv3 为经验参考。
7. **2026-12-22 pair-R / Joint-Q seed 2025 探索完成**：pair-R 相对同 seed D2-B，LB/SL `E_q*` 2.684621° / 3.352699°（−0.198° / −0.088°），`E_pose*` 0.06267 / 0.07564，fail30 51 / 24（D2-B 52 / 23）。Joint-Q LB/SL `E_q*` 2.785671° / 3.558317°，`E_pose*` 0.06574 / 0.08064，fail30 56 / 24；相对同 seed D2-B，LB `E_q*` −0.097° 但 fail30 52→56，SL `E_q*` +0.117°。单 seed，未做配对 bootstrap，不宣称收益、不锁定、不正式关闭。
8. **2026-12-23 pair-S / pair-T seed 2025 探索完成**：相对直接 parent pair-R 同 seed，两臂两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化。pair-S LB/SL `E_q*` 2.989655° / 3.482785°，fail30 68 / 26；pair-T LB/SL `E_q*` 2.909193° / 3.505546°，fail30 62 / 30。单 seed，状态均为 `negative`；不宣称显著、不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。
9. **2026-12-23 用户改定命名**：后续新臂用方法系列名 + 机制描述，停止新造单字母代号。已落盘 `EXP_NAME` / 配置 / 目录保持历史名；对照见 `00_Index/glossary.md`。
10. **2026-12-23 Pair-Split / Pair-Affine seed 2025 探索完成**：相对直接对照 Pair-R 同 seed，两臂两真实域 `E_q*`/`E_pose*` 均更高。Pair-Split LB/SL `E_q*` 2.868655° / 3.744501°，fail30 57 / 28；Pair-Affine LB/SL `E_q*` 3.003167° / 3.361731°，fail30 65 / 19。Affine 仅 SL fail30 24→19 且 `E_q*` 几乎不变。单 seed，状态均为 `negative`；不宣称显著、不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。
11. **2026-12-24 MiDGeom-Edge / MiDGeom-PairResidual seed 2025 探索完成**：相对直接对照 MiDGeom-H 同 seed，两臂两真实域 `E_q*`/`E_pose*` 均更高。Edge LB/SL `E_q*` 2.873176° / 3.433747°，fail30 55 / 24；PairResidual LB/SL `E_q*` 2.763739° / 3.496120°，fail30 50 / 24。单 seed，状态均为 `negative`；不宣称显著、不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。
12. **2026-12-24 MiDGeom-PairGeometry / Pair-PairGeometry seed 2025 探索完成**：PairGeometry 相对直接对照 H，两真实域 `E_q*`/`E_pose*`/fail30 均更高（LB 2.759057° / 0.06903 / 52，SL 3.439015° / 0.07739 / 25），仅 SL `E_t*` 略低，状态 `mixed`。Pair-PairGeometry 相对直接对照 Pair-T：LB 全指标更好（`E_q*` 2.674912°、fail30 40），SL `E_q*` 3.512679° 略高于 3.505546° 但 `E_t*`/`E_pose*`/fail30 更好；相对 Pair-R / H，LB `E_q*` 与 fail30 更好、SL 退化，状态 `mixed`。单 seed，不宣称显著、不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。
13. **2026-12-25 MiDGeom-RotationProjection / Pair-Direction seed 2025 探索完成**：RotationProjection 相对直接对照 H，SL `E_q*` 3.239164° 略低（−0.021859°），但 SL `E_t*`/`E_pose*`/fail30 更差，LB `E_q*`/`E_t*`/`E_pose*` 更差、fail30 50→48，状态 `mixed`。Pair-Direction 相对直接对照 Pair-R，两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 3.017968° / 0.07130 / 67，SL 3.601000° / 0.08232 / 28），状态 `negative`。单 seed，不宣称显著、不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。
14. **2026-12-25 MiDGeom-Structural / Pair-Transport seed 2025 探索完成**：Structural 相对直接对照 H，两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 2.792617° / 0.06611 / 51，SL 3.420081° / 0.08472 / 21），状态 `negative`。Pair-Transport 相对直接对照 Pair-R（Pair-R seed 2025 曾 epoch-22 续训）：LB 全指标更差（`E_q*` 2.705391° / `E_pose*` 0.06546 / fail30 54），SL `E_q*` 3.263243° / `E_pose*` 0.07413 / fail30 23 略好（`E_t*` 0.01713→0.01718 略高），SY `E_q*` 0.580693° 但 fail30 4→5，状态 `mixed`。单 seed，不宣称显著、不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。
15. **2026-12-26 Pair-Midpoint seed 2025 探索完成**：相对直接对照 Pair-R（Pair-R seed 2025 曾 epoch-22 续训），两真实域 `E_q*`/`E_t*`/`E_pose*` 均更差，LB fail30 51→69、SL 24→24，仅 Synthetic `E_q*` 略低（0.597300→0.587458°），状态 `negative`；相对 Pair-Transport 两真实域 `E_q*` 也更差且 Synthetic 略高。单 seed，不宣称显著、不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。
16. **2026-12-26 Pair-Complement seed 2025 探索完成**：相对直接对照 Pair-Transport，LB `E_q*` +0.099836°（`E_t*`/`E_pose*` 略好、fail30 54→54），SL 全指标更差（`E_q*` 3.263243→3.367131°、fail30 23→26），SY `E_q*` +0.023651° 但 fail30 5→4；相对 Pair-R 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差，状态 `negative`。单 seed，不宣称显著、不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。
17. **2026-12-26 用户上调进阶目标**：进阶目标 `E_q*` 由 ≤2.60° / ≤3.40° 改为 **≤2.00° / ≤3.00°**（Lightbox / Sunlamp），其余进阶指标（`E_pose*` 0.060 / 0.078、`fail30` 各域降 35%、时延 ≤5% 等）与第一阶段目标不变；已写入 `README.md` 与 `08_Protocol/research-protocol.md` §6。不锁定方法，不自动推进/进入下一阶段。
18. **2026-12-26 MiDGeom-Detail / MiDGeom-CADFeedback seed 2025 探索完成**：均以 MiDGeom-H seed 2025 为直接对照。Detail 两真实域 `E_q*`/`E_pose*`/fail30 退化（LB 2.892398° / 0.06768 / 58，SL 3.542738° / 0.07967 / 29；SL `E_t*` 仅 0.01791→0.01784 略低），状态 `negative`；CADFeedback Sunlamp `E_q*` 3.113557°（−0.147466°）、`E_pose*` 0.07315、fail30 19 持平但 `E_t*` 略高，LB 全指标退化（2.900746° / 0.06854 / 61），状态 `mixed`。单 seed，未做配对 bootstrap，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线配方仍为 `zznet_v2`。
19. **2026-12-27 MiDGeom-CADReadout / MiDGeom-FourierMix seed 2025 探索完成**：CADReadout（直接对照 MiDGeom-H）三域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 3.096992° / 0.07305 / 69，SL 3.554533° / 0.08033 / 28，SY 0.605749° / 6），状态 `negative`。FourierMix（直接对照 `zznet_v2` MidGeom-B）Lightbox 全指标退化（3.030078° / 0.07257 / 66），Sunlamp 基本持平（3.485128°，`E_t*`/`E_pose*`/fail30 微幅改善，fail30 26→25），Synthetic 更差（0.636878° / fail30 8），状态 `negative`。单 seed，未做配对 bootstrap，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线配方仍为 `zznet_v2`。
20. **2026-12-27 MiDGeom-CADVoting / MiDGeom-CADDecoupled seed 2025 探索完成**：两臂直接 parent 均为 MiDGeom-CADFeedback seed 2025。CADVoting 相对 parent：Lightbox `E_q*` 2.928868°（+0.028122°）但 `E_t*`/`E_pose*`/fail30 更低（0.01599 / 0.06711 / 58 vs 0.01792 / 0.06854 / 61），Sunlamp `E_q*` 3.292217°（+0.178660°）、`E_pose*` 0.07548、fail30 21 更差（仅 `E_t*` 0.01802 vs 0.01881 略低），Synthetic 0.610675° / fail30 4，状态 `mixed`；相对 MiDGeom-H 两真实域全指标退化。CADDecoupled 相对 parent：Lightbox 全指标改善（`E_q*` 2.761537°、−0.139209°；`E_t*` 0.01766、`E_pose*` 0.06586、fail30 49），Sunlamp 多数退化（`E_q*` 3.383277°、+0.269720°；`E_pose*` 0.07757、fail30 25；仅 `E_t*` 0.01852 略低），Synthetic 0.618590° / fail30 4，状态 `mixed`；相对 MiDGeom-H 两真实域 `E_q*`/`E_t*`/`E_pose*` 均更高、仅 LB/SY fail30 49/4 略低。单 seed，未做配对 bootstrap，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线配方仍为 `zznet_v2`。
21. **2026-12-27 MiDGeom-RotationCompetition seed 2025 探索完成**：直接对照 MiDGeom-H seed 2025。LB `E_q*` 2.999053° / `E_t*` 0.01734 / `E_pose*` 0.06968 / fail30 64 (0.9496%)；SL 3.494621° / 0.02281 / 0.08380 / 26 (0.9316%)；SY 0.617380° / 0.00408 / 0.01485 / 6 (0.0500%)，三域 reject 0。相对 H（LB 2.739549° / 0.01530 / 0.06312 / 50；SL 3.261023° / 0.01791 / 0.07482 / 19；SY 0.596417° / 0.00393 / 0.01434 / 5）三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 均更多；逐帧配对 fail30：LB 救回 13 / 新增 27 / 持续 37，SL 5 / 12 / 14，SY 1 / 2 / 4。训练期 `rotation_ce` 3.18→0.207、`rotation_top1` 0.971 仅说明 24 候选判别任务可学，不能推出 EPnP 输出更正确。成本：推理 Params 22,729,620（较 H +4,617）、训练 Params 23,932,608、FLOPs 48,070,159,360（+9,216）、latency 4.707 / 4.846 ms（median / P95，`cost.json`；H seed 2025 latency `missing`）、推理 peak_mem 124.96 MB、训练峰值显存 `missing`。状态 `negative`；单 seed，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线配方仍为 `zznet_v2`。
22. **2026-12-27 MiDGeom-CrossMatch seed 2025 探索完成**：直接对照 MiDGeom-H seed 2025。LB `E_q*` 2.909660° / `E_t*` 0.01765 / `E_pose*` 0.06843 / fail30 63 (0.9347%)；SL 3.425466° / 0.02106 / 0.08085 / 23 (0.8241%)；SY 0.607445° / 0.00398 / 0.01459 / 5 (0.0417%)，三域 reject 0。相对 H（LB 2.739549° / 0.01530 / 0.06312 / 50；SL 3.261023° / 0.01791 / 0.07482 / 19；SY 0.596417° / 0.00393 / 0.01434 / 5）三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 LB/SL 更多（SY 持平 5→5）；逐帧配对 fail30：LB 救回 14 / 新增 27 / 持续 36，SL 7 / 11 / 12，SY 1 / 1 / 4。训练期 `match_kl` 0.521 只说明跨视图检索目标可优化，不代表定位改善。成本：推理 Params 22,725,003、训练 Params 23,927,991、FLOPs 48,070,150,144 均与 H 相同（无新增可学习参数）、latency 4.366 / 4.469 ms（median / P95，`cost.json`；H seed 2025 latency `missing`）、推理 peak_mem 124.94 MB、训练峰值显存 `missing`。状态 `negative`；单 seed，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线配方仍为 `zznet_v2`。
23. **2026-12-28 MiDGeom-RandConv25 / MiDGeom-RandConv75 seed 2025 探索完成**：两臂直接对照均为 MiDGeom-H seed 2025，仅训练期 `AUGMENT.RANDOM_CONV_PROB` 由 0.5 分别改为 0.25 / 0.75。RandConv25：LB `E_q*` 2.933358° / `E_t*` 0.01909 / `E_pose*` 0.07028 / fail30 57 (0.846%)；SL 3.665702° / 0.02012 / 0.08410 / 30 (1.075%)；SY 0.595282° / 0.00401 / 0.01440 / 4 (0.033%)，三域 reject 0。相对 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化（LB +0.193809°、SL +0.404679°；逐帧配对 fail30 LB 救回 18 / 新增 25 / 持续 32，SL 4 / 15 / 15，SY 2 / 1 / 3），SY `E_q*` 略低但 `E_t*`/`E_pose*` 更高，状态 `negative`。RandConv75：LB 2.728207° / 0.01564 / 0.06326 / 47 (0.697%)；SL 3.347655° / 0.01749 / 0.07591 / 22 (0.788%)；SY 0.638672° / 0.00415 / 0.01529 / 6 (0.050%)，三域 reject 0。相对 H 仅 LB `E_q*` −0.011342° 且 fail30 50→47（救回 19 / 新增 16 / 持续 31），但 LB `E_t*`/`E_pose*` 略高；SL `E_t*` 略低而 `E_q*` +0.086632°、`E_pose*` 更高、fail30 19→22（9 / 12 / 10）；SY 三项与 fail30 5→6 均退化（1 / 2 / 4），未显示跨域共同收益，状态 `mixed`。两臂 `cost.json`：推理 Params 22,725,003 / FLOPs 48,070,150,144 与 H 相同，训练 Params 23,927,991，latency 4.227 / 4.316 ms（25）与 4.340 / 4.437 ms（75，median / P95），推理 peak_mem 124.94 MB，H seed 2025 latency `missing`，训练峰值显存 `missing`。单 seed，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线配方仍为 `zznet_v2`。
24. **2026-12-30 用户确认 MiDGeom-H 为 `zznet_v2.2` 基线**：后续方法臂以 H 三 seed 为直接对照。工作树清理后，已测探索臂的实现代码退出当前树，实验记录、metrics 与知识库结论保留。
25. **2026-12-30 训练效率诊断已入库**：12-29 两路约 16 h 几乎全部耗在变慢的 train step；无数据复验 20/20 通过图像路径，双头标签复用因原路径反向不确定保持关闭。计时对照与效率候选训练中断，三域数字 `missing`。详见 `04_Diagnostics/training-efficiency.md`。
26. **2026-12-30 MiDGeom-ZeroMoment / MiDGeom-CADPartial seed 2025 探索完成**：ZeroMoment 直接对照 MiDGeom-H seed 2025。LB `E_q*` 2.855011° / `E_t*` 0.01692 / `E_pose*` 0.06675 / fail30 62 (0.9199%)；SL 3.388987° / 0.01884 / 0.07799 / 24 (0.8599%)；SY 0.618534° / 0.00400 / 0.01480 / 6 (0.0500%)，三域 reject 0。相对 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化（LB +0.115462°、SL +0.127964°；逐帧配对 fail30 LB 救回 14 / 新增 26 / 持续 36，SL 6 / 11 / 13，SY 1 / 2 / 4），状态 `negative`。CADPartial 直接 parent 为 MiDGeom-CADFeedback seed 2025。LB 2.883903° / 0.01552 / 0.06586 / 54 (0.8012%)；SL 3.407791° / 0.01865 / 0.07813 / 26 (0.9316%)；SY 0.614831° / 0.00394 / 0.01467 / 4 (0.0334%)，三域 reject 0。相对 parent：LB 全指标改善（`E_q*` −0.016843°、fail30 61→54，救回 20 / 新增 13 / 持续 41），SL 多数退化（`E_q*` +0.294234°、`E_pose*` 0.07315→0.07813、fail30 19→26，仅 `E_t*` 0.01881→0.01865 略低；救回 5 / 新增 12 / 持续 14），SY `E_q*` +0.003935° 且 fail30 5→4，状态 `mixed`。相对 H 两真实域 `E_q*`/`E_pose*`/fail30 均更高；相对 CADDecoupled LB/SL `E_q*` 更高。两臂 `cost.json`：ZeroMoment 推理 Params 22,725,003 / FLOPs 48,070,150,144 与 H 相同，latency 4.302 / 4.370 ms；CADPartial 推理 Params 22,780,740 / FLOPs 48,096,119,910 与 CADFeedback 相同，latency 5.570 / 7.767 ms（median / P95）；训练峰值显存均为 `missing`。单 seed，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线配方仍为 `zznet_v2`。
27. **2026-12-31 MiDGeom-BodyRotation / MiDGeom-CoarseAux seed 2025 探索完成**：两臂直接对照均为 MiDGeom-H / `zznet_v2.2` seed 2025。BodyRotation：LB `E_q*` 2.817811° / `E_t*` 0.01643 / `E_pose*` 0.06561 / fail30 51 (0.7567%)；SL 3.748853° / 0.01848 / 0.08391 / 27 (0.9674%)；SY 0.617201° / 0.00405 / 0.01482 / 3 (0.0250%)，三域 reject 0。相对 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化（LB +0.078262°、SL +0.487830°；逐帧配对 fail30 LB 救回 16 / 新增 17 / 持续 34，SL 5 / 13 / 14，SY 2 / 0 / 3），SY 三项更高但 fail30 5→3，状态 `negative`。CoarseAux：LB 2.798608° / 0.01697 / 0.06581 / 49 (0.7270%)；SL 3.232716° / 0.01741 / 0.07383 / 23 (0.8241%)；SY 0.634746° / 0.00415 / 0.01523 / 4 (0.0334%)，三域 reject 0。相对 H：SL `E_q*` −0.028307° 且 `E_t*`/`E_pose*` 略低，但 fail30 19→23（救回 6 / 新增 10 / 持续 13）；LB `E_q*` +0.059059° 且 `E_t*`/`E_pose*` 更高，fail30 50→49（19 / 18 / 31）；SY 三项更高、fail30 5→4（1 / 0 / 4），状态 `mixed`。两臂 `cost.json`：推理 Params 22,725,003 / FLOPs 48,070,150,144 与 H 相同，训练 Params 23,927,991；latency BodyRotation 4.302 / 4.371 ms、CoarseAux 4.382 / 5.076 ms（median / P95）；训练峰值显存 `missing`。墙钟与 ms/batch 仅作效率记录，不作方法结果。单 seed，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线基线仍为 `zznet_v2.2`。
28. **2026-12-31 MiDGeom-H Counterfactual Crop 机制诊断完成**：冻结 `zznet-S_baseline_v2_midgeom_h_261220_seed2025`，Synthetic validation 全量 11,994 帧五窗口独立前向。Original `E_q*` 0.596461° / fail30 5 / reject 0，与历史 0.596417° / 5 / 0 聚合一致。Primary n=7996，`D_direction` mean −8.03e-5（95% CI [−1.41e-4, −1.97e-5]），`D_angle` mean 0.000787°（95% CI [−0.00448, 0.00624]）。情形 A：当前证据不足以支持竞争姿态裁剪先验，不建议立即投入新的正式训练。五窗口数字不进主表，不替换 H 基线。证据：`results/diagnostics/midgeom_counterfactual_crop_261231/`。
29. **2026-12-31 / 2027-01-01 MiDGeom-SurfaceMean / MiDGeom-SurfaceRobust seed 2025 探索完成**：两臂直接对照均为 MiDGeom-H / `zznet_v2.2` seed 2025。SurfaceMean：LB `E_q*` 2.761484° / `E_t*` 0.01690 / `E_pose*` 0.06510 / fail30 60 (0.8902%)；SL 3.428295° / 0.02044 / 0.08028 / 28 (1.0032%)；SY 0.577898° / 0.00378 / 0.01387 / 3 (0.0250%)，三域 reject 0。相对 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化（LB +0.021935°、SL +0.167272°；逐帧配对 fail30 LB 救回 17 / 新增 27 / 持续 33，SL 5 / 14 / 14，SY 3 / 1 / 2），SY 三项更低且 fail30 5→3，状态 `negative`。SurfaceRobust：LB 2.773205° / 0.01719 / 0.06559 / 56 (0.8309%)；SL 3.232663° / 0.01822 / 0.07464 / 25 (0.8957%)；SY 0.587132° / 0.00389 / 0.01414 / 5 (0.0417%)，三域 reject 0。相对 H：LB 全指标退化（`E_q*` +0.033656°，fail30 50→56，救回 15 / 新增 21 / 持续 35）；SL `E_q*` −0.028360° 且 `E_pose*` 略低，但 `E_t*` 0.01791→0.01822、fail30 19→25（3 / 9 / 16）；SY 三项略低、fail30 5→5（1 / 1 / 4），状态 `mixed`。配对 bootstrap（10,000，seed 20261231）两臂两真实域 `E_q*` 95% CI 均含 0。推理 Params 22,725,003 / FLOPs 48,070,150,144 与 H 相同；latency 来自 console Inference cost（synthetic 最后一次）：SurfaceMean 3.737 / 3.786 ms、SurfaceRobust 3.764 / 3.972 ms（median / P95）。训练期 four-view 扩展改变预算，无 equal-cost 对照。单 seed，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线基线仍为 `zznet_v2.2`。
30. **2027-01-01 MiDGeom-LayerDecay / MiDGeom-BackboneLR seed 2025 探索完成**：两臂直接对照均为 MiDGeom-H / `zznet_v2.2` seed 2025；BackboneLR 是 LayerDecay 的均值学习率对照。LayerDecay：LB `E_q*` 2.846400° / `E_t*` 0.01700 / `E_pose*` 0.06667 / fail30 55 (0.8160%)；SL 2.975822° / 0.01704 / 0.06898 / 17 (0.6091%)；SY 0.546850° / 0.00361 / 0.01316 / 4 (0.0334%)，三域 reject 0。相对 H：LB 全指标退化（`E_q*` +0.106851°，fail30 50→55，救回 19 / 新增 24 / 持续 31）；SL 全指标更好（`E_q*` −0.285201°，fail30 19→17，8 / 6 / 11）；SY 全指标更好（`E_q*` −0.049567°，fail30 5→4，2 / 1 / 3），状态 `mixed`。BackboneLR：LB 2.877305° / 0.01855 / 0.06877 / 61 (0.9050%)；SL 3.200961° / 0.01782 / 0.07369 / 22 (0.7882%)；SY 0.592357° / 0.00411 / 0.01445 / 4 (0.0334%)，三域 reject 0。相对 H：LB 全指标退化（`E_q*` +0.137756°，fail30 50→61，18 / 29 / 32）；SL `E_q*` −0.060062° 且 `E_t*`/`E_pose*` 略低，但 fail30 19→22（9 / 12 / 10）；SY `E_q*` −0.004060°、fail30 5→4，但 `E_t*`/`E_pose*` 略高，状态 `mixed`。相对 BackboneLR，LayerDecay 三域 `E_q*` 点估计更低（LB −0.030905°、SL −0.225139°、SY −0.045507°）。两臂 `cost.json`：推理 Params 22,725,003 / FLOPs 48,070,150,144 与 H 相同；latency LayerDecay 3.809 / 3.876 ms、BackboneLR 3.819 / 3.873 ms（median / P95，synthetic 最后写入）；H seed 2025 latency `missing`。两臂均在 epoch 8 后续训至 30。单 seed，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线基线仍为 `zznet_v2.2`。
31. **2027-01-01 MiDGeom-LayerDecay95 / MiDGeom-LayerDecay95-RandConv75 seed 2025 探索完成**：两臂直接对照均为 MiDGeom-H / `zznet_v2.2` seed 2025。LayerDecay95：LB `E_q*` 2.721564° / `E_t*` 0.01560 / `E_pose*` 0.06310 / fail30 50 (0.7418%)；SL 3.295001° / 0.01636 / 0.07387 / 20 (0.7166%)；SY 0.566957° / 0.00398 / 0.01388 / 6 (0.0500%)，三域 reject 0。相对 H：LB `E_q*` −0.017985° 且 `E_pose*` 略低，但 `E_t*` 0.01530→0.01560、fail30 50→50（救回 18 / 新增 18 / 持续 32）；SL `E_q*` +0.033978°、fail30 19→20（6 / 7 / 13），仅 `E_t*`/`E_pose*` 略低；SY `E_q*` −0.029460° 但 fail30 5→6（1 / 2 / 4），状态 `mixed`。相对 LayerDecay 0.90，LB `E_q*` 2.846400°→2.721564°、fail30 55→50，但 SL 2.975822°→3.295001°、SY 0.546850°→0.566957°，未保留 0.90 的 Sunlamp/Synthetic 收益。LayerDecay95-RandConv75：LB 2.502141° / 0.01492 / 0.05859 / 35 (0.5193%)；SL 3.078765° / 0.01609 / 0.06982 / 19 (0.6808%)；SY 0.584389° / 0.00392 / 0.01412 / 3 (0.0250%)，三域 reject 0。相对 H：两真实域 `E_q*`/`E_t*`/`E_pose*` 均更好（LB −0.237408°，SL −0.182258°），fail30 LB 50→35（25 / 10 / 25）、SL 19→19（9 / 9 / 10）；SY 全指标更好、fail30 5→3（2 / 0 / 3），状态 `mixed`。相对同 seed LayerDecay95，提高 RandConv 概率后 LB/SL `E_q*` 更低。两臂 `cost.json`：推理 Params 22,725,003 / FLOPs 48,070,150,144 与 H 相同；latency LayerDecay95 3.822 / 3.896 ms、组合臂 3.732 / 3.795 ms（median / P95，synthetic 最后写入）；H seed 2025 latency `missing`。单 seed，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线基线仍为 `zznet_v2.2`。
32. **2027-01-02 MiDGeom-LayerDecay95-RandConv75-BetaMix seed 2025 探索完成**：直接 parent 为 LayerDecay95-RandConv75 seed 2025；仅把 RC_mix 混合系数由 Uniform(0,1) 改为 Beta(2,2)。LB `E_q*` 2.600694° / `E_t*` 0.01479 / `E_pose*` 0.06018 / fail30 49 (0.7270%)；SL 3.354670° / 0.01805 / 0.07660 / 25 (0.8957%)；SY 0.582530° / 0.00377 / 0.01394 / 5 (0.0417%)，三域 reject 0。相对 parent：两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化（LB +0.098553°、SL +0.275905°；逐帧配对 fail30 LB 救回 10 / 新增 24 / 持续 25，SL 8 / 14 / 11，SY 0 / 2 / 3）；SY `E_q*` −0.001859° 但 fail30 3→5，状态 `negative`。相对 H seed 2025：LB `E_q*` 更低、fail30 49 vs 50；SL `E_q*` 更高、fail30 25 vs 19。`cost.json`：推理 Params 22,725,003 / FLOPs 48,070,150,144 与 H 相同；训练 Params 23,927,991；latency 4.325 / 4.963 ms（median / P95，synthetic 最后写入）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`。单 seed，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线基线仍为 `zznet_v2.2`。
33. **2027-01-02 MiDGeom-LayerDecay925-RandConv75 seed 2025 探索完成**：直接 parent 为 LayerDecay95-RandConv75 seed 2025；仅把 `LAYER_DECAY` 由 0.95 改为 0.925。LB `E_q*` 2.581863° / `E_t*` 0.01548 / `E_pose*` 0.06055 / fail30 40 (0.5935%)；SL 3.298344° / 0.01763 / 0.07520 / 21 (0.7524%)；SY 0.576960° / 0.00372 / 0.01379 / 4 (0.0334%)，三域 reject 0。相对 parent：两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化（LB +0.079722°、SL +0.219579°；逐帧配对 fail30 LB 救回 12 / 新增 17 / 持续 23，SL 9 / 11 / 10，SY 0 / 1 / 3）；SY `E_q*` −0.007429° 但 fail30 3→4，状态 `negative`。相对 H seed 2025：LB `E_q*` 更低、fail30 40 vs 50；SL `E_q*` 更高、fail30 21 vs 19。`cost.json`：推理 Params 22,725,003 / FLOPs 48,070,150,144 与 H 相同；训练 Params 23,927,991；latency 3.710 / 3.788 ms（median / P95，synthetic 最后写入）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`。更强衰减同时改变层间 LR 分布与骨干均值 LR。单 seed，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线基线仍为 `zznet_v2.2`。
34. **2027-01-02 MiDGeom-ExposureAllocation seed 2025 探索完成**：直接 parent 为 LayerDecay95-RandConv75 seed 2025；仅把 D2 门控分配改为 `LOCAL_EXPOSURE.ALLOCATION subset_swap`。LB `E_q*` 2.550065° / `E_t*` 0.01440 / `E_pose*` 0.05891 / fail30 42 (0.6231%)；SL 3.219812° / 0.01582 / 0.07202 / 20 (0.7166%)；SY 0.582647° / 0.00395 / 0.01412 / 4 (0.0334%)，三域 reject 0。相对 parent：两真实域 `E_q*`/`E_pose*`/fail30 均退化、`E_t*` 均更好（LB +0.047924°、SL +0.141047°；逐帧配对 fail30 LB 救回 14 / 新增 21 / 持续 21，SL 8 / 9 / 11，SY 0 / 1 / 3）；SY `E_q*` −0.001742° 但 fail30 3→4，状态 `negative`。相对 H seed 2025：LB `E_q*` 更低、fail30 42 vs 50；SL `E_q*` 更低、fail30 20 vs 19。`cost.json`：推理 Params 22,725,003 / FLOPs 48,070,150,144 与 H 相同；训练 Params 23,927,991；latency 3.853 / 3.907 ms（median / P95，synthetic 最后写入）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`。epoch 25 后续训；续训段 D2/CAE 计数与 epoch 1–5 相同。单 seed，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线基线仍为 `zznet_v2.2`。
35. **2027-01-02 MiDGeom-SurfaceReflectance seed 2025 探索完成**：直接 parent 为 LayerDecay95-RandConv75 seed 2025；仅打开 `LOCAL_EXPOSURE.SURFACE_REFLECTANCE True`。LB `E_q*` 2.600192° / `E_t*` 0.01596 / `E_pose*` 0.06134 / fail30 46 (0.6825%)；SL 3.464321° / 0.01693 / 0.07739 / 24 (0.8599%)；SY 0.592362° / 0.00393 / 0.01426 / 5 (0.0417%)，三域 reject 0。相对 parent：两真实域与 Synthetic 的 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化（LB +0.098051°、SL +0.385556°、SY +0.007973°；逐帧配对 fail30 LB 救回 16 / 新增 27 / 持续 19，SL 7 / 12 / 12，SY 0 / 2 / 3），状态 `negative`。相对 H seed 2025：LB `E_q*` 更低、fail30 46 vs 50；SL `E_q*` 更高、fail30 24 vs 19。`cost.json`：推理 Params 22,725,003 / FLOPs 48,070,150,144 与 H 相同；训练 Params 23,927,991；latency 3.762 / 3.814 ms（median / P95，synthetic 最后写入）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`。epoch 23 后续训；续训段 epoch 24–25 的 CAE/D2 reflectance 计数与 epoch 1–2 相同，epoch 26–30 与 epoch 3–5 不同。单 seed，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭；HIL 为开发域；当前方法线基线仍为 `zznet_v2.2`。

## 冻结基线（3-seed reproduction）

来源：`results/tables/baseline_s/zznet-S_baseline_v1_261213_seed{2025,2026,2027}/`（`model_final`，strict spnv3，reject 0）。

- **std 口径**：本表沿用旧表 `ddof=0`（`E_q*` ±0.106/±0.090°；`E_pose*` ±0.0029/±0.0003）。按 `ddof=1` 重算为 `E_q*` ±0.130/±0.110°、`E_pose*` ±0.0035/±0.0004；后续 `zznet_v1.1` / D2-B / `zznet_v2` 表均为 `ddof=1`，跨口径不可直接比较。

| 域 | n | `E_q*` [deg] ↓ | `E_t*` ↓ | `E_pose*` ↓ | `fail30` ↓ | median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 6,740 | **3.088 ± 0.106** | 0.01758 | 0.0715 ± 0.0029 | 0.964% | 1.39° |
| sunlamp | 2,791 | **4.062 ± 0.090** | 0.02070 | 0.0916 ± 0.0003 | 1.433% | 2.06° |
| synthetic（诊断） | 11,994 | 0.601 ± 0.005 | 0.00405 | 0.0145 | — | — |

- Per-seed `E_q*`（2025/2026/2027）：lightbox 3.0934 / 2.9553 / 3.2151；sunlamp 4.1879 / 4.0089 / 3.9881；synthetic 0.6083 / 0.5963 / 0.5985。
- 尾部主导均值：`>10°` 帧 3.86% / 3.75% 却贡献 42.1% / 40.9% 的 `E_q`；`>30°` 严重失效率 0.964% / 1.433%。
- 热图集成仅诊断（不进主表）：lightbox 2.816 / sunlamp 3.725。

## 方法线参考 `zznet_v1.1`（3 seeds）

配置：`noflip`（`AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP=True`）+ `shift`（`AUGMENT.DEEPAUGMENT.SHIFT_ONLY=False`）；记录：`experiments/baseline_s/zznet-S_baseline_v1_noflip_shift_261213_seed{2025,2026,2027}/`。

| 域 | `E_q*` mean ± std (ddof=1) | `E_t*` | `E_pose*` | `fail30` pooled |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.9423 ± 0.1173° | 0.01573 | 0.06709 ± 0.00246 | 0.816% (165/20220) |
| sunlamp | 3.9679 ± 0.1719° | 0.02057 | 0.08982 ± 0.00478 | 1.230% (103/8373) |
| synthetic | 0.5775 ± 0.0015° | 0.00388 | 0.01396 ± 0.00004 | 0.031% (11/35982) |

- 逐 seed 差值 vs 同 seed 基线方向不一致：lightbox −0.2784 / +0.0909 / −0.2495°；sunlamp −0.3899 / −0.0447 / +0.1536°；synthetic 三 seed 均改善。
- Stage-1 目标 2.80° / 3.70°、`E_pose*` 0.065 / 0.085、`fail30` 0.772% / 1.147% 均未达线。

## D2-B / v1.9（3-seed confirmation）

配置：`configs/active/zznet-S-d2b-surface-exposure.yaml`；训练期 Legrand surface mask 对齐 local exposure；其余同 v1.1。记录：`experiments/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed{2025,2026,2027}/`。

| 臂（seed） | lightbox `E_q*` | sunlamp `E_q*` | synthetic `E_q*` | `fail30`（LB/SL/SY） | `E_pose*`（LB/SL） |
| --- | ---: | ---: | ---: | ---: | ---: |
| D2-B 2025 | 2.8822° | 3.4411° | 0.6226° | 52 / 23 / 4 | 0.06571 / 0.07809 |
| D2-B 2026 | 2.8873° | 3.3788° | 0.6039° | 55 / 25 / 5 | 0.06884 / 0.07613 |
| D2-B 2027 | 2.8112° | 3.4540° | 0.5943° | 53 / 27 / 4 | 0.06544 / 0.07740 |
| 3-seed mean ± std | 2.860 ± 0.043° | 3.425 ± 0.040° | 0.607 ± 0.014° | 160 / 75 / 13 pooled | 0.06666 / 0.07721 |

- **Sunlamp**：三 seed 逐 seed 配对差均 <0 且 CI 不含 0（−0.357 [−0.685,−0.040] / −0.585 [−0.974,−0.232] / −0.688 [−1.100,−0.314]）；汇总 −0.543° [−0.835,−0.285]。
- **Lightbox**：汇总 −0.082° [−0.196,+0.030]，逐 seed CI 均含 0；不可称稳定改善。
- **Synthetic**：干净合成退化 +5.1%（+0.030° [0.018,0.041]）。
- **压力集（辅助诊断，不否决）**：旧 2048 `overexpose_shadow` 3.948 ± 0.229° vs v1.1 3.469 ± 0.200°；新独立 2048 sets 3.528 ± 0.198° vs 2.722 ± 0.177°。
- **结论边界**：D2-B 是单域稳健收益 + 其他条件不一致；若锁定，主表必须同时披露 Lightbox 不确定、干净合成退化、压力集退化与 HIL 已作为开发域。

## 诊断补充：P6 逐层可解码性（2026-12-19）

- 对象：冻结 `zznet_v1.1` seed 2025 Backbone；6 个独立 lightweight Probe（1.05M 参数，30 epochs，synthetic v1.1 增强），固定 epoch 30；仅诊断，不改主表/协议。
- clean 全量 11,994：PCK@10 随深度单调上升 block2 39.51% / block4 59.60% / block6 76.50% / block8 87.99% / block10 97.25% / block12 99.26%；Block 12 Probe `E_q` 0.581°、`E_pose` 0.0140、fail30 4（0.033%）。
- 逐层 bad 集合高度重叠（Block 12 坏点 80.6% 也被 Block 10 判坏），但**条件互补复核更正**：以 Block 12 失败点（>10 px，978 点）为条件，约 24.2% 可被任一浅层在 ≤10 px 补回、42.0% 有浅层严格更优；逐帧救援有限（block12>5° 的 43 帧中仅 5 帧被浅层救到 ≤5°；>30° 4 帧中 1 帧）。
- GT 逐点最佳层 Oracle clean `E_q` 0.444°、fail30 2（block12 为 0.581°/4；相对 −23.6%），`overexpose_shadow` 3.96°→2.80°（fail30 6→3）；9 个固定 512 压力条件下逐层排序不变。
- 判读：固定 Probe 下深层可解码性最强；浅层存在容量/收敛混杂，点级互补真实存在，不能写“无互补”。**2026-12-19 用户定调：暂降多深度特征融合优先级，下一步重点转向深层特征如何形成正确的整体几何表征**。详见 `04_Diagnostics/p6-design.md`。

## 2026-12-19 midgeom A/B（v1.9 后缀）

配置：`configs/active/zznet-S-midgeom-fixed.yaml`（A）/ `zznet-S-midgeom-camera.yaml`（B）；基于 v1.9 D2-B + Block 10 44 通道训练专用辅助头，推理不变（Params 22,725,003 / FLOPs 48,070,150,144，latency `missing`）。记录：`experiments/baseline_s/zznet-S_baseline_v1.9_midgeom_{fixed,camera}_261219_seed*/`。

### B（camera）三 seed 确认（seed 2025/2026/2027）

| 臂（seed） | lightbox E_q* | sunlamp E_q* | synthetic E_q* | fail30（LB/SL/SY） | E_pose*（LB/SL） |
| --- | ---: | ---: | ---: | --- | --- |
| B 2025 | 2.7233° | 3.4839° | 0.5851° | 52 / 26 / 4 | 0.06347 / 0.07842 |
| B 2026 | 2.7407° | 3.4128° | 0.5984° | 45 / 25 / 4 | 0.06407 / 0.07994 |
| B 2027 | 2.7693° | 3.3138° | 0.6073° | 47 / 23 / 5 | 0.06562 / 0.07565 |
| 3-seed mean ± std (ddof=1) | **2.744 ± 0.023°** | **3.403 ± 0.085°** | **0.597 ± 0.011°** | 144/74/13 pooled | **0.06439 / 0.07800** |

- 相对 v1.9 三 seed（LB 2.860 ± 0.043°、SL 3.425 ± 0.040°、SY 0.607 ± 0.014°、fail30 160/75/13、E_pose* 0.06666/0.07721）：LB 逐 seed 差 −0.1589/−0.1466/−0.0419°（三 seed 均改善，均值 −0.116°），SL 逐 seed 差 +0.0428/+0.0340/−0.1403°（方向不一致，均值 −0.021°），SY 均值 −0.010°（逐 seed −0.0376/−0.0054/+0.0130）；pooled fail30 LB 0.791%→0.712%、SL 0.896%→0.884%，SL 逐 seed 26/25/23 vs 23/25/27。E_t* 三 seed 均值 LB 0.01649 / SL 0.01860。
- 相对 v1.1 三 seed（LB 2.9423 ± 0.1173°、SL 3.9679 ± 0.1719°、SY 0.5775 ± 0.0015°、fail30 0.816%/1.230%、E_pose* 0.06709/0.08982）：B LB −0.198°、SL −0.565°、E_pose* 两域均降，但 SY 0.5775→0.5969 略退。
- 判读：B 在 Lightbox 三 seed 方向一致改善；Sunlamp 均值略优于 v1.9 但逐 seed 方向不一致（seed 2027 明显更好，2025/2026 略差）且 E_pose* 均值 0.07800 vs 0.07721 略高；尚不能称两域稳定共同改善；单 seed 未做 paired bootstrap，三 seed 均值未做正式显著性/多 seed 扩样。待用户决定是否补统计分析、消融或锁定/暂停该方向。

### A（fixed）单 seed 对照（seed 2025）

| 臂 | lightbox E_q*/E_pose*/F30 | sunlamp E_q*/E_pose*/F30 | synthetic E_q* |
| --- | --- | --- | ---: |
| v1.9 seed 2025 | 2.8822° / 0.06571 / 52 | 3.4411° / 0.07809 / 23 | 0.6226° |
| A fixed | 2.8336° / 0.06556 / 55 | 3.4509° / 0.07716 / 28 | 0.5864° |

- 判读：A 未显示固定方向监督的跨域收益，F30 两域略增；不补多 seed，除非用户要求。

## 2026-12-20 MiDGeom-C / MiDGeom-D（v2，seed 2025 结果）

配置：`configs/active/zznet-S-midgeom-c.yaml`（C：camera 方向 + `DIRECTION_LOSS spatially_weighted`，`L_dir = mean_(b,i) sum_(x,y) G_i^2 ||V_i - d_i||^2`）/ `zznet-S-midgeom-d.yaml`（D：`DIRECTION_FRAME viewpoint`，`d_i = Q R_object_to_camera u_i`，`Q v = e_z`、`v = c/||c||`，`DIRECTION_LOSS gaussian_target`）。两者均基于 MidGeom-B（`zznet_v2`），保持 Block 10 44 通道训练专用辅助头、网络结构与推理路径不变；仅损失形式（C）或方向参考系（D）变化。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_{c,d}_261220_seed2025/`。

| 臂（seed 2025） | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / fail30 | E_q* 相对 B seed 2025（LB / SL / SY） |
| --- | --- | --- | --- | --- |
| v1.9 D2-B (2025) | 2.8822° / 0.01541 / 0.06571 / 52 | 3.4411° / 0.01803 / 0.07809 / 23 | 0.6226° / 4 | +0.159 / −0.043 / +0.038 |
| B camera (`zznet_v2`) | 2.7233° / 0.01594 / 0.06347 / 52 | 3.4839° / 0.01761 / 0.07842 / 26 | 0.5851° / 4 | 参照 |
| **C spatially weighted** | 2.8618° / 0.01797 / 0.06791 / 56 | 3.3773° / 0.01937 / 0.07832 / 21 | 0.6043° / 3 | **+0.139 / −0.107 / +0.019** |
| **D viewpoint-aligned** | 2.8664° / 0.02069 / 0.07071 / 60 | 3.4044° / 0.01719 / 0.07661 / 24 | 0.5852° / 3 | **+0.143 / −0.080 / +0.000** |

- 判读（seed 2025 单模型探索）：C/D 均在 **Sunlamp 均值改善**（相对 B −0.107° / −0.080°；D 的 E_pose* 0.07661 为三者最低）但 **Lightbox 退化**（E_q* +0.139° / +0.143°，E_pose* 与 fail30 同步变差），synthetic C 略退、D 持平；两域方向不一致，**未显示跨域共同改善**。相对 v1.9 seed 2025，C/D 三域 E_q* 均略低但 F30 Lightbox 52→56/60，且 parent 为 B 而非 v1.9，不能据此宣称收益。
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144 不变，训练 Params 23,780,535；时延 `missing`。未做配对 bootstrap / 多 seed 确认；是否补 seed 2026/2027、合并为 E（C+D）或暂停该方向待用户确认。
- 工程验证（2026-12-20）：`src/tools/diagnostics/verify_midgeom_v2.py` 22/22 通过（`results/diagnostics/midgeom_v2_verify/summary.json`）：C/D 配置相对 B/v1.9 仅声明字段变化；`Q v = e_z`、正交/行列式 +1、轴上目标退化为 camera、反向视线仍为 proper rotation；C 零预测方向能量与 B 相等、精确目标损失 0、背景梯度 0、支持区非零；训练前向 `hmap + 0.1*geom_dir`、梯度只到 Block 1–10；推理跳过辅助头、共享权重输出与 v1.9 逐位一致。
- 单 seed 探索判方向；不据单 seed 结果锁定或正式关闭方向。设计/文献见 `06_Hypotheses/middle-geometry-supervision.md` §10。

## 2026-12-20 MiDGeom-F / MiDGeom-G（v2 多深度辅助分支，seed 2025 结果）

配置：`configs/active/zznet-S-midgeom-f.yaml`（F：`MODE balanced`，12 层直接输出共享同一 `GeomDirectionHead`、batch 内均衡深度采样）/ `zznet-S-midgeom-g.yaml`（G：`MODE learnable_fusion`，12 层直接输出无仿射 LayerNorm 后由 12 个可学习 Softmax 标量融合）。两者均以 MidGeom-B（`zznet_v2`）为直接对照，保持 camera 方向、`gaussian_target`、`L_total=L_main+0.1*L_aux`、D2-B 增强/预算/初始化与推理路径不变。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_{f,g}_261220_seed2025/`。

| 臂（seed 2025） | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / fail30 | E_q* 相对 B seed 2025（LB / SL / SY） |
| --- | --- | --- | --- | --- |
| B camera (`zznet_v2`) | 2.7233° / 0.01594 / 0.06347 / 52 | 3.4839° / 0.01761 / 0.07842 / 26 | 0.5851° / 4 | 参照 |
| **F balanced** | 2.7005° / 0.01739 / 0.06453 / 55 | 3.5085° / 0.01780 / 0.07903 / 32 | 0.6117° / 4 | **−0.023 / +0.025 / +0.027** |
| **G learnable fusion** | 2.7960° / 0.01575 / 0.06455 / 55 | 3.4567° / 0.01792 / 0.07825 / 24 | 0.6162° / 5 | **+0.073 / −0.027 / +0.031** |

- 判读（seed 2025 单模型探索）：F 仅 Lightbox `E_q*` 略优（−0.023°）但 `E_t*`/`E_pose*` 略高、`fail30` 52→55，Sunlamp `E_q*` +0.025°、`fail30` 26→32，synthetic +0.027°；G 仅 Sunlamp `E_q*` 略优（−0.027°、`fail30` 26→24），Lightbox +0.073°、`fail30` 52→55，synthetic +0.031° 且 `fail30` 4→5。两者均未显示相对 parent B 的跨域共同收益；单 seed 探索，不宣称收益、不据单 seed 锁定或关闭方向。
- 机制观察：F 采样 30 epoch 每层样本数 3,994–3,995（每 epoch 总和 47,936），均衡覆盖正常；G 的融合权重向深层集中，`midgeom/weight/block12` 0.112→0.939、`block11` 0.013、熵 2.46→0.37，实际接近 Block 12 逐层 LayerNorm 后的单点几何监督。
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144 不变；训练 Params F 23,780,535 / G 23,780,547；latency `missing`。未做配对 bootstrap / 多 seed 确认。

## 2026-12-21 MiDGeom-H / MiDGeom-I（v2 多深度投影分支，seed 2025 结果）

配置：`configs/active/zznet-S-midgeom-h.yaml`（H：`MODE multi_layer_projection`，12 层直接输出各自独立无仿射 LayerNorm + 1×1 Conv 384→32(bias=False) + GELU，通道拼接为 384 后直入原 44 通道 `GeomDirectionHead`）/ `configs/active/zznet-S-midgeom-i.yaml`（I：`MODE deepest_projection`，与 H 完全相同的 12 个独立投影模块与初始化，全部读取 Block 12 直接输出，在辅助头内复用）。两者 parent 均为 MidGeom-B（`zznet_v2`），保持 camera 方向、`gaussian_target`、`L_total=L_main+0.1*L_aux`、D2-B 增强/预算/初始化与推理路径不变；从原始预训练权重训练，不从 B/F/G 续训。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_{h,i}_261220_seed2025/`。

| 臂（seed 2025） | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / fail30 | E_q* 相对 B seed 2025（LB / SL / SY） |
| --- | --- | --- | --- | --- |
| B camera (`zznet_v2`) | 2.7233° / 0.01594 / 0.06347 / 52 | 3.4839° / 0.01761 / 0.07842 / 26 | 0.5851° / 4 | 参照 |
| F balanced | 2.7005° / 0.01739 / 0.06453 / 55 | 3.5085° / 0.01780 / 0.07903 / 32 | 0.6117° / 4 | −0.023 / +0.025 / +0.027 |
| G learnable fusion | 2.7960° / 0.01575 / 0.06455 / 55 | 3.4567° / 0.01792 / 0.07825 / 24 | 0.6162° / 5 | +0.073 / −0.027 / +0.031 |
| **H all-12 projection** | **2.7395° / 0.01530 / 0.06312 / 50** | **3.2610° / 0.01791 / 0.07482 / 19** | 0.5964° / 5 | **+0.016 / −0.223 / +0.011** |
| **I Block-12 same-capacity** | 2.8907° / 0.01674 / 0.06719 / 57 | 3.6129° / 0.01764 / 0.08070 / 24 | 0.6054° / 4 | +0.167 / +0.129 / +0.020 |

- 判读（seed 2025 单模型探索）：**H 三域 E_q* 均优于同容量最深对照 I**（LB −0.151°、SL −0.352°、SY −0.009°），E_pose* 两域更低、LB/SL `fail30` 更少（50/19 vs 57/24），支持多深度输入相对最深层同容量输入的真实几何互补价值。相对 parent B：Sunlamp 显著改善（E_q* −0.223°、fail30 26→19、E_pose* −0.0036），Lightbox E_q* 略高 +0.016° 但 E_pose* 更低、fail30 52→50，synthetic +0.011° 且 fail30 4→5。相对 F/G：H 的 Sunlamp/E_pose*/fail30 均最好；LB E_q* 略差于 F（+0.039°）但 E_pose*/fail30 更好，且优于 G。
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144 不变；训练 Params 23,927,991（辅助头 1,202,988，较 B 多 147,456 投影参数）；训练峰值显存 H 13,832 MiB / I 13,684 MiB，训练耗时 H 约 7h00m / I 约 6h53m；latency `missing`。工程验证：H/I 初始权重一致、单 seed 下投影输出/损失一致；eval 无 aux hook 且与基线逐位一致；BF16 有限；梯度覆盖（H 全 12 层、I Block 12）。
- seed 2025 单模型探索，未做 paired bootstrap；H 已按用户确认补齐 seed 2026/2027（见下节）。I 仍仅 seed 2025。

## 2026-12-21 MiDGeom-H 三 seed 确认（seed 2025/2026/2027）

配置仍为 `configs/active/zznet-S-midgeom-h.yaml`，命令行覆盖 `EXP_NAME` / `SEED`；均从头加载原始 DeiT III 预训练权重，不从 B/F/G/H-2025 续训。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_h_261220_seed{2025,2026,2027}/`。

| 臂（seed） | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / fail30 |
| --- | --- | --- | --- |
| H 2025 | 2.7395° / 0.01530 / 0.06312 / 50 | 3.2610° / 0.01791 / 0.07482 / 19 | 0.5964° / 5 |
| H 2026 | 2.7229° / 0.02085 / 0.06837 / 49 | 3.3761° / 0.01624 / 0.07517 / 24 | 0.5950° / 3 |
| H 2027 | 2.8152° / 0.01594 / 0.06508 / 55 | 3.2608° / 0.01732 / 0.07423 / 21 | 0.6077° / 6 |
| H 3-seed mean ± std (ddof=1) | **2.759 ± 0.049°** / 0.01736 / 0.06552 / 0.762% (154) | **3.299 ± 0.067°** / 0.01716 / **0.07474** / **0.764% (64)** | 0.600 ± 0.007° / 0.039% (14) |
| B 3-seed mean ± std | 2.744 ± 0.023° / 0.01649 / 0.06439 / 0.712% (144) | 3.403 ± 0.085° / 0.01860 / 0.07800 / 0.884% (74) | 0.597 ± 0.011° / 0.036% (13) |

- 相对 parent B 三 seed：Sunlamp `E_q*` 逐 seed 差 −0.223 / −0.037 / −0.053°（三 seed 均改善，均值 −0.104°），`fail30` pooled 74→64，`E_pose*` 0.07800→0.07474，`E_t*` 0.01860→0.01716。Lightbox `E_q*` 逐 seed 差 +0.016 / −0.018 / +0.046°（仅 seed 2026 改善，均值 +0.015°），`fail30` 144→154，`E_pose*` 0.06439→0.06552；seed 2026 Lightbox `E_t*` 0.02085 明显高于同 seed B 的 0.01624。Synthetic 均值 +0.003°，`fail30` 13→14。
- 判读：H 的 Sunlamp 改善在三 seed 上方向一致；Lightbox 未显示稳定改善，且 `fail30` / `E_pose*` 均值略差。H vs I 的同容量对照仍只有 seed 2025。未做 paired bootstrap；不自动锁定或关闭方向。
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991；latency `missing`。

## 2026-12-21/22 MiDGeom-M / MiDGeom-N（v2 多深度单机制，seed 2025 结果）

配置：`configs/active/zznet-S-midgeom-m.yaml`（M：`MODE mean_delta_projection`，12 层直接输出在 FP32 下分解为 `X_1 = F_avg`、`X_2..X_12 = F_l - F_(l-1)` 后送入 H 相同的 12 个独立投影 `GELU(W_i LN(X_i))` 再通道拼接，训练参数 23,927,991 与 H 相同）/ `zznet-S-midgeom-n.yaml`（N：H 前向/特征/投影/损失完全不变 + `MIDDLE_SUPERVISION.GRAD_PROJECTION True`，训练期对 Block 1–12 及共享输入参数组做主任务引导辅助梯度投影，`g_aux` 已含 0.1 权重）。两者均以 H 为直接对照、从原始 DeiT III 预训练权重独立训练（seed 2025，不从 H 续训，本轮禁止 M+N 组合），D2-B 增强/30 epochs/batch 32/AdamW+cosine/BF16/全局裁剪 1.0 与推理路径不变。工程验证 `src/tools/diagnostics/verify_midgeom_mn.py` 13/13 通过（`results/diagnostics/midgeom_mn_verify/summary.json`）。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_{m,n}_261221_seed2025/`。

| 臂（seed 2025） | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / E_t* / E_pose* / fail30 | E_q* 相对 H（LB / SL / SY） |
| --- | --- | --- | --- | --- |
| **H all-12 projection**（对照） | 2.7395° / 0.01530 / 0.06312 / 50 (0.742%) | 3.2610° / 0.01791 / 0.07482 / 19 (0.681%) | 0.5964° / 0.00393 / 0.01434 / 5 (0.042%) | 参照 |
| **M mean+delta** | 2.7845° / 0.01643 / 0.06502 / 51 (0.757%) | 3.7302° / 0.01787 / 0.08297 / 32 (1.147%) | 0.6193° / 0.00410 / 0.01491 / 4 (0.033%) | **+0.045 / +0.469 / +0.023** |
| **N grad projection** | 2.8393° / 0.01606 / 0.06561 / 53 (0.786%) | 3.4561° / 0.01897 / 0.07929 / 27 (0.967%) | 0.6149° / 0.00421 / 0.01494 / 4 (0.033%) | **+0.100 / +0.195 / +0.019** |

- 判读（seed 2025 单模型探索，三域全量，reject 0）：M 与 N 相对直接对照 H **三域 `E_q*` 均退化**，两真实域 `E_pose*` 更高、`fail30` 更多（M LB 50→51、SL 19→32；N LB 50→53、SL 19→27）；M 的 LB `E_t*` 变差（0.01530→0.01643），N 两真实域 `E_t*` 均变差；两者仅在 synthetic `fail30` 各少 1 帧（5→4）。相对 parent B（LB 2.7233°/0.06347/F30 52、SL 3.4839°/0.07842/F30 26、SY 0.5851°/F30 4）也无共同收益：M 三域 `E_q*` 均更高（LB +0.061°、SL +0.246°、SY +0.034°）；N LB `E_q*` +0.116°、`E_pose*` 0.06347→0.06561、fail30 52→53；N 的 SL `E_q*` 3.4561° 仅比 B 低 0.028°，但 `E_pose*` 0.07842→0.07929、`E_t*` 0.01761→0.01897、fail30 26→27 均更差。状态：`negative`（单 seed 探索，不正式关闭）。
- 机制观察（N）：梯度冲突仅出现在第 1 个 epoch，冲突批次比例随机组深度升高（input 3.7%、block01 3.6%、block06 4.5%、block10 11.1%、block12 18.0%），第 2–30 epoch 13 个参数组冲突比例全部为 0；主辅 cosine 由 ep1 约 0.15–0.58 升至 ep30 约 0.92–0.99，辅助/主梯度范数比由约 0.03 升至约 0.07–0.10，投影后范数与加权辅助范数几乎相同（后段投影基本不触发）。该模式说明 H 训练中后段主/辅梯度已在同向一侧，初期投影不足以改变最终轨迹。
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144 不变；训练 Params 23,927,991（M/N 均同 H）；latency `missing`。训练耗时：H 约 7h00m（后台 TB 30 epoch 累计 6.92 h）、M 6h05m（5.99 h，峰值显存 12,790 MiB / reserved 24,862）、N 6h50m（6.75 h，峰值显存 13,401 MiB / reserved 25,016）；同日同机并发对照（ep1–26）M 714 s/epoch vs N 823 s/epoch，N 每 epoch 约 +15.2%（多一次反向梯度计算）；N vs H 墙钟相近但受并发/环境波动影响，不能将相同轮数表述为相同计算成本；N 显存 reserved 较 H +616 MiB。

## 2026-12-22 dense P（单图表面碎片对应基线，v3，seed 2025 结果）

配置：`configs/active/zznet-S-dense-p.yaml`（`MODE=dense`、`TEST.POSE_PROTOCOL=dense_pnp`，独立于 MiDGeom 的求解器扩展行，不进冻结 Protocol A 主表）。记录：`experiments/baseline_s/zznet-S_baseline_v3_dense_p_261222_seed2025/`；30 epochs（01:38:17–08:49:05，约 7h11m），`model_final.pth.tar`，单模型无 TTA/ensemble。前端 DeiT III ViT-S/16 + 两级上采样 257 通道头（1 fg + F=64 碎片 + 64×3 局部偏移）；在线用 GT 位姿对固定 NeuS `mesh20000.obj` 射线求交标签（仅 synthetic train）；解算 top-1 稠密对应 → EPnP RANSAC 256 + LM ≤10。`verify_dense_p.py` 31/31 通过（`results/diagnostics/dense_p_verify/summary.json`）。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H 参考（同 seed） | 2.7395° / 0.01530 / 0.06312 / 0.742% (50) | 3.2610° / 0.01791 / 0.07482 / 0.681% (19) | 0.5964° / 0.00393 / 0.01434 / 0.042% (5) |
| **dense P** | 7.7210° / 0.03519 / 0.16994 / 4.228% (285) | 10.7312° / 0.04368 / 0.23098 / 6.091% (170) | 4.6958° / 0.02986 / 0.11181 / 2.726% (327) |

- 覆盖/失败：reject 18/14/71（coverage 0.99733/0.99498/0.99408），full failure（reject 或 raw >30°）0.04496/0.06593/0.03318；raw `E_q` P95 25.96°/35.42°/15.45°，P99 85.39°/135.55°/81.98°；reject 主因 `insufficient_correspondences`（15/14/61）；候选数多数触顶 1024，内点均值 514/474/626。
- 成本：Params 22,756,737（backbone 21,674,496 + head 1,082,241）；FLOPs 48,860,121,088；网络前向 batch1 延迟 4.269 ms median / 4.373 ms P95（RTX 5090，`cost.json`）；端到端延迟、训练峰值显存 `missing`；训练标签构造约 26–40 ms/sample（raycast 10–16 ms/sample）。
- 判读：相对同 seed H 三域均大幅退化，状态 `negative`（单 seed 探索，不宣称显著、不正式关闭、不补 seed）。同时改变监督形式、输出表示与求解器，总差值不能归因给单一组件；网格与关键点表面距离最大 6.85 mm，不足以解释 4–11° 误差，失败机制待离线逐样本分析。
- 披露：网格重建数据来源（是否接触 Synthetic validation 或 HIL）与网格专属许可未核实，存在潜在信息泄漏风险，不宣称纯合成几何监督；历史 HIL 仍为开发域。

## 2026-12-22 MiDGeom-O（v2 方向损失全局外积项，seed 2025 结果）

配置：`configs/active/zznet-S-midgeom-o.yaml`（H 前向/12 层投影/44 通道辅助头/D2-B/预算/初始化/推理路径完全不变，仅 `MIDDLE_SUPERVISION.DIRECTION_LOSS='gaussian_target_global'` = 0.8 `L_dir` + 0.2 样本内 `s·||C||_F²` 全局方向外积项，FP32、不 detach、混合系数锁定 0.2）；直接对照 H seed 2025。验证 `verify_midgeom_o.py` 9/9（`results/diagnostics/midgeom_o_verify/summary.json`）。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_o_261222_seed2025/`。

| 臂（seed 2025） | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / E_t* / E_pose* / fail30 |
| --- | --- | --- | --- |
| **H all-12 projection（对照）** | 2.7395° / 0.01530 / 0.06312 / 0.742% (50) | 3.2610° / 0.01791 / 0.07482 / 0.681% (19) | 0.5964° / 0.00393 / 0.01434 / 0.042% (5) |
| **O global outer-product** | 2.9917° / 0.01663 / 0.06884 / 0.861% (58) | 3.4752° / 0.02084 / 0.08150 / 0.824% (23) | 0.5916° / 0.00404 / 0.01436 / 0.025% (3) |
| B camera（同 seed 参照） | 2.7233° / 0.01594 / 0.06347 / 0.742% (52) | 3.4839° / 0.01761 / 0.07842 / 0.681% (26) | 0.5851° / 0.00393 / 0.01434 / 0.033% (4) |

- 逐帧配对 vs H（同 filename，fixed seed 10,000 bootstrap，探索性）：LB `E_q` 差 +0.252° [95% CI +0.072,+0.444]，fail30 50→58（救回 15 / 新增 23）；SL +0.215° [−0.010,+0.447]，19→23（救回 5 / 新增 9）；SY −0.005° [−0.022,+0.011]，5→3（救回 3 / 新增 1）。raw 角度/绝对平移：LB 2.9929°/0.10517 m、SL 3.4758°/0.13072 m、SY 0.5916°/0.02118 m；P95/P99/worst5%：LB 7.652/26.119/27.897°、SL 7.215/23.577/25.583°、SY 1.496/3.159/3.029°。coverage 100%，reject 0，无无效解。
- 判读：O 相对直接对照 H 两真实域全指标退化，仅 synthetic 小幅改善且 fail30 5→3；次比 B 同 seed 无共同收益（仅 SL `E_q*` −0.0087°）。**negative**（单 seed 探索，不正式关闭）。O 改变方向总尺度，不能单凭 O 落败断言共同分量机制无效，尺度匹配对照留作后续、未自动启动。成本：推理 Params 22,725,003 / FLOPs 48,070,150,144 / latency `missing`；训练 Params 23,927,991；训练耗时 6.13 h；峰值显存 12,799 MiB（reserved 24,396 MiB）。

## 2026-12-22 pair-R / Joint-Q（v3，seed 2025）

配置：`configs/active/zznet-S-pair-r.yaml`（pair-R：D2-B + 共享位置图/身份分配热图头，`R_ENABLE`，推理保留分配分支）与 `configs/active/zznet-S-joint-q.yaml`（Joint-Q：D2-B + 训练损失 `mse_joint_q`，`Q_MARGIN 0.20` / `Q_RADIUS_SIGMA 3.0` / `Q_WEIGHT 1.0`，推理路径不变）；直接对照均为 `zznet-S_baseline_v1.9_d2b_261217_seed2025`。记录：`experiments/baseline_s/zznet-S_baseline_v3_pair_r_261222_seed2025/`、`experiments/baseline_s/zznet-S_baseline_v3_joint_q_261222_seed2025/`。pair-R 训练 10:21:15 启动，中断后 15:21:39 从 epoch-22 续训，16:56:47 完成；16:56–17:11 三域全量测试。Joint-Q 训练 10:21:15 启动，中断后 15:21:39 续训，17:14:37 完成；lightbox / sunlamp / synthetic 测试 rc=0 于 17:17:39 / 17:18:49 / 17:23:30。两者均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| D2-B（直接对照） | 2.882204° / 0.01541 / 0.06571 / 0.772% (52) | 3.441076° / 0.01803 / 0.07809 / 0.824% (23) | 0.622636° / 0.00405 / 0.01492 / 0.033% (4) |
| **pair-R** | **2.684621° / 0.01582 / 0.06267 / 0.757% (51)** | **3.352699° / 0.01713 / 0.07564 / 0.860% (24)** | **0.597300° / 0.00396 / 0.01439 / 0.033% (4)** |
| **Joint-Q** | **2.785671° / 0.01712 / 0.06574 / 0.831% (56)** | **3.558317° / 0.01854 / 0.08064 / 0.860% (24)** | **0.606534° / 0.00398 / 0.01456 / 0.033% (4)** |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。pair-R raw `E_q` 2.68564° / 3.35305° / 0.59730°；Joint-Q raw `E_q` 2.78635° / 3.55869° / 0.60653°。
- pair-R 相对同 seed D2-B：LB `E_q*` −0.197583°、SL −0.088377°、SY −0.025336°；`E_pose*` 两真实域更低；fail30 LB 52→51、SL 23→24、SY 4→4；LB `E_t*` 0.01541→0.01582 略高，SL/SY `E_t*` 更低。
- Joint-Q 相对同 seed D2-B：LB `E_q*` −0.096533°、SL +0.117241°、SY −0.016102°；`E_pose*` LB 0.06571→0.06574、SL 0.07809→0.08064、SY 0.01492→0.01456；fail30 LB 52→56、SL 23→24、SY 4→4；LB/SL `E_t*` 0.01541→0.01712 / 0.01803→0.01854 更高，SY `E_t*` 0.00405→0.00398 更低。横向 vs pair-R 同 seed：LB/SL/SY `E_q*` 分别高 0.101050° / 0.205618° / 0.009234°。
- 成本（pair-R `cost.json`）：推理 Params 22,845,579（backbone 21,674,496 + head 1,171,083，训练专用参数 0）；FLOPs 48,185,985,024；latency 5.200 ms median / 5.275 ms P95（batch 1，1500 frames）；训练峰值显存 `missing`。
- 成本（Joint-Q `cost.json`）：推理 Params 22,725,003（backbone 21,674,496 + head 1,050,507，训练专用参数 0）；FLOPs 48,070,150,144；latency 4.129 ms median / 4.915 ms P95（batch 1，1500 frames）。三域测试均设 `TEST.REPORT_COST True`，`cost.json` 为最后一次（synthetic）写入；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。pair-R 两真实域 `E_q*`/`E_pose*` 点估计低于同 seed D2-B，但 SL fail30 多 1 帧、LB `E_t*` 略高；机制配对诊断 `missing`（`analyze_pair_r.py` 未跑）。Joint-Q 相对 D2-B 未显示两域共同改善：LB `E_q*` 点估计更低，但 fail30 与 `E_t*`/`E_pose*` 变差，SL 全指标退化；假设中的 fail30 下降未出现。未做配对 bootstrap / 多 seed / 独立点间隔消融。不宣称显著、跨域共同收益或 novelty；不锁定、不正式关闭。HIL 为开发域。Joint-Q 相对 README 第一阶段：`E_q*` 本 seed 点估计更低，LB `E_pose*` 0.06574 与 fail30 0.831% 未达线。当前方法线配方仍为 `zznet_v2`。

## 2026-12-23 pair-S / pair-T（v3，seed 2025）

配置：`configs/active/zznet-S-pair-s.yaml`（pair-S：pair-R + 上下文条件共享位置 `R_DYNAMIC_POSITION`，`S = S0 + delta_S`，推理保留分配/动态位置分支）与 `configs/active/zznet-S-pair-t.yaml`（pair-T：pair-R + 原 MiDGeom-H 训练专用 12 层方向监督，`R_WITH_MIDGEOM_H`，无 pair-S 动态位置；推理仍为 Backbone + pair-R 头）。pair-S 直接 parent 为 pair-R；pair-T 直接 parent 为 pair-R，次对照为同 seed MiDGeom-H 与 D2-B。记录：`experiments/baseline_s/zznet-S_baseline_v3_pair_s_261222_seed2025/`、`experiments/baseline_s/zznet-S_baseline_v3_pair_t_261222_seed2025/`。pair-S 训练 19:33:10–02:12:03，07:03–07:13 三域全量测试。pair-T 训练 19:23:51–02:20:18，02:20–02:30 三域全量测试。两者均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| pair-R（直接 parent） | 2.684621° / 0.01582 / 0.06267 / 0.757% (51) | 3.352699° / 0.01713 / 0.07564 / 0.860% (24) | 0.597300° / 0.00396 / 0.01439 / 0.033% (4) |
| **pair-S** | **2.989655° / 0.01716 / 0.06934 / 1.009% (68)** | **3.482785° / 0.01905 / 0.07983 / 0.932% (26)** | **0.622060° / 0.00413 / 0.01498 / 0.042% (5)** |
| **pair-T** | **2.909193° / 0.01731 / 0.06809 / 0.920% (62)** | **3.505546° / 0.01946 / 0.08065 / 1.075% (30)** | **0.599239° / 0.00390 / 0.01436 / 0.033% (4)** |
| H（同 seed 次对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| D2-B（同 seed 次对照） | 2.882204° / 0.01541 / 0.06571 / 0.772% (52) | 3.441076° / 0.01803 / 0.07809 / 0.824% (23) | 0.622636° / 0.00405 / 0.01492 / 0.033% (4) |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。pair-S raw `E_q` 2.99062° / 3.48323° / 0.62206°；pair-T raw `E_q` 2.91012° / 3.50586° / 0.59924°。
- pair-S 相对同 seed pair-R：LB `E_q*` +0.305034°、SL +0.130086°、SY +0.024760°；两真实域 `E_t*`/`E_pose*` 更高；fail30 LB 51→68、SL 24→26、SY 4→5。
- pair-T 相对同 seed pair-R：LB `E_q*` +0.224572°、SL +0.152847°、SY +0.001939°；两真实域 `E_t*`/`E_pose*` 更高；fail30 LB 51→62、SL 24→30、SY 4→4。相对同 seed H：LB/SL/SY `E_q*` +0.169644° / +0.244523° / +0.002822°。相对同 seed D2-B：LB/SL `E_q*` +0.026989° / +0.064470°，SY −0.023397°。
- 成本（pair-S `cost.json`）：推理 Params 22,866,187（backbone 21,674,496 + head 1,191,691，训练专用参数 0）；FLOPs 48,291,989,504；latency 5.218 ms median / 5.366 ms P95（batch 1，1500 frames；synthetic 最后一次写入）；训练峰值显存 `missing`。
- 成本（pair-T `cost.json`）：推理 Params 22,845,579（backbone 21,674,496 + head 1,171,083，训练专用 1,202,988）；训练 Params 24,048,567；FLOPs 48,185,985,024；latency 5.188 ms median / 5.271 ms P95（batch 1，1500 frames）；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。两臂相对直接 parent pair-R 两真实域均退化，状态 `negative`。未做配对 bootstrap / 多 seed。不宣称显著、跨域共同收益或 novelty；不锁定、不正式关闭。HIL 为开发域。相对 README 第一阶段：两臂 LB `E_q*` / `E_pose*` / fail30 均未达线；SL 点估计达线。当前方法线配方仍为 `zznet_v2`。

## 2026-12-23 Pair-Split / Pair-Affine（v3，seed 2025）

配置：`configs/active/zznet-S-pair-split.yaml`（Pair-Split：D2-B + 独立位置/身份解码，`PAIR_VARIANT split`）与 `configs/active/zznet-S-pair-affine.yaml`（Pair-Affine：D2-B + 共享位置解码与仿射身份场，`PAIR_VARIANT affine`）。直接对照均为 Pair-R seed 2025；次对照为同 seed D2-B 与 MiDGeom-H。记录：`experiments/baseline_s/zznet-S_baseline_v3_pair_split_261223_seed2025/`、`experiments/baseline_s/zznet-S_baseline_v3_pair_affine_261223_seed2025/`。Pair-Split 训练 12:24:51–19:04:53（GPU0），19:05–19:19 三域全量测试。Pair-Affine 训练 12:25:01–19:17:36（GPU1），19:17–19:27 三域全量测试。两者均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| Pair-R（直接对照） | 2.684621° / 0.01582 / 0.06267 / 0.757% (51) | 3.352699° / 0.01713 / 0.07564 / 0.860% (24) | 0.597300° / 0.00396 / 0.01439 / 0.033% (4) |
| **Pair-Split** | **2.868655° / 0.01654 / 0.06660 / 0.846% (57)** | **3.744501° / 0.01683 / 0.08219 / 1.003% (28)** | **0.609213° / 0.00404 / 0.01467 / 0.033% (4)** |
| **Pair-Affine** | **3.003167° / 0.01783 / 0.07024 / 0.964% (65)** | **3.361731° / 0.01760 / 0.07628 / 0.681% (19)** | **0.614466° / 0.00409 / 0.01482 / 0.033% (4)** |
| D2-B（同 seed 次对照） | 2.882204° / 0.01541 / 0.06571 / 0.772% (52) | 3.441076° / 0.01803 / 0.07809 / 0.824% (23) | 0.622636° / 0.00405 / 0.01492 / 0.033% (4) |
| H（同 seed 次对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。Pair-Split raw `E_q` 2.86968° / 3.74498° / 0.60921°；Pair-Affine raw `E_q` 3.00418° / 3.36210° / 0.61447°。
- Pair-Split 相对同 seed Pair-R：LB `E_q*` +0.184034°、SL +0.391802°、SY +0.011913°；两真实域 `E_pose*` 更高；fail30 LB 51→57、SL 24→28、SY 4→4；SL `E_t*` 0.01713→0.01683 略低。相对同 seed D2-B：LB `E_q*` −0.013549°，SL +0.303425°。相对同 seed H：三域 `E_q*` 均更高。
- Pair-Affine 相对同 seed Pair-R：LB `E_q*` +0.318546°、SL +0.009032°、SY +0.017166°；两真实域 `E_pose*` 更高；fail30 LB 51→65、SL 24→19、SY 4→4。相对同 seed D2-B：LB `E_q*` +0.120963°，SL −0.079345°。相对同 seed H：三域 `E_q*` 均更高。
- 成本（Pair-Split）：推理 Params 23,118,091（backbone 21,674,496 + head 1,443,595，训练专用参数 0）；FLOPs 48,675,473,408；lightbox REPORT_COST log latency 4.664 ms median / 4.783 ms P95（batch 1，1500 frames）；后续 sunlamp/synthetic 覆盖 `cost.json` 为 `latency_measured false`；训练峰值显存 `missing`。
- 成本（Pair-Affine）：推理 Params 23,158,419（backbone 21,674,496 + head 1,483,923，训练专用参数 0）；FLOPs 48,060,820,480；lightbox REPORT_COST log latency 5.055 ms median / 5.292 ms P95（batch 1，1500 frames）；后续测试覆盖 `cost.json` 为 `latency_measured false`；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。两臂相对直接对照 Pair-R 两真实域 `E_q*`/`E_pose*` 均退化，状态 `negative`。Pair-Affine 仅 SL fail30 24→19，且 SL `E_q*` 几乎不变。未做配对 bootstrap / 多 seed。不宣称显著、跨域共同收益或 novelty；不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。

## 2026-12-24 MiDGeom-Edge / MiDGeom-PairResidual（v2，seed 2025）

配置：`configs/active/zznet-S-midgeom-edge.yaml`（MiDGeom-Edge：H + 边扩展方向空间支持，`DIRECTION_LOSS edge_extended`；推理仍为 Backbone + 原热图头）与 `configs/active/zznet-S-midgeom-pair-residual.yaml`（MiDGeom-PairResidual：H + 上下文条件成对残差，`PAIR_RESIDUAL True`；推理保留残差头，训练专用几何头剥离）。直接对照均为 MiDGeom-H seed 2025；次对照为同 seed MidGeom-B / `zznet_v2`；PairResidual 另列同 seed Pair-R 为相关残差/配对臂，Pair-R 不是 parent。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_edge_261223_seed2025/`、`experiments/baseline_s/zznet-S_baseline_v2_midgeom_pair_residual_261223_seed2025/`。Edge 训练 21:07:42–03:40:40（GPU0），03:41:05–03:50:50 三域全量测试。PairResidual 训练 21:07:36–03:19:56（GPU1），03:20:21–03:35:15 三域全量测试。两者均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（直接对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| **MiDGeom-Edge** | **2.873176° / 0.01687 / 0.06701 / 0.816% (55)** | **3.433747° / 0.01803 / 0.07796 / 0.860% (24)** | **0.617286° / 0.00408 / 0.01485 / 0.042% (5)** |
| **MiDGeom-PairResidual** | **2.763739° / 0.01770 / 0.06594 / 0.742% (50)** | **3.496120° / 0.02028 / 0.08130 / 0.860% (24)** | **0.617487° / 0.00410 / 0.01488 / 0.058% (7)** |
| B camera（同 seed 次对照） | 2.723277° / 0.01594 / 0.06347 / 0.772% (52) | 3.483873° / 0.01761 / 0.07842 / 0.932% (26) | 0.585053° / 0.00383 / 0.01404 / 0.033% (4) |
| Pair-R（同 seed 相关臂，非 parent） | 2.684621° / 0.01582 / 0.06267 / 0.757% (51) | 3.352699° / 0.01713 / 0.07564 / 0.860% (24) | 0.597300° / 0.00396 / 0.01439 / 0.033% (4) |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。Edge raw `E_q` 2.87418° / 3.43394° / 0.61729°；PairResidual raw `E_q` 2.76455° / 3.49622° / 0.61749°。
- Edge 相对同 seed H：LB `E_q*` +0.133627°、SL +0.172724°、SY +0.020869°；两真实域 `E_t*`/`E_pose*` 更高；fail30 LB 50→55、SL 19→24、SY 5→5。相对同 seed B：LB `E_q*` +0.149899°，SL −0.050126°，SY +0.032233°。
- PairResidual 相对同 seed H：LB `E_q*` +0.024190°、SL +0.235097°、SY +0.021070°；两真实域 `E_t*`/`E_pose*` 更高；fail30 LB 50→50、SL 19→24、SY 5→7。相对同 seed B：LB/SL/SY `E_q*` +0.040462° / +0.012247° / +0.032434°。相对同 seed Pair-R：LB/SL/SY `E_q*` +0.079118° / +0.143421° / +0.020187°。
- 成本（Edge `cost.json`）：推理 Params 22,725,003（backbone 21,674,496 + head 1,050,507，训练专用 1,202,988）；训练 Params 23,927,991；FLOPs 48,070,150,144；latency `missing`（`latency_measured false`）；训练峰值显存 `missing`。
- 成本（PairResidual）：推理 Params 22,845,579（backbone 21,674,496 + head 1,171,083，训练专用 1,202,988）；训练 Params 24,048,567；FLOPs 48,185,985,024；lightbox REPORT_COST log latency 5.1577 ms median / 5.4411 ms P95（batch 1，1500 frames）；后续 sunlamp/synthetic 覆盖 `cost.json` 为 `latency_measured false`；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。两臂相对直接对照 H 两真实域 `E_q*`/`E_pose*` 均退化，状态 `negative`。Edge 仅 SL `E_q*` 低于同 seed B（−0.050126°）。未做配对 bootstrap / 多 seed。不宣称显著、跨域共同收益或 novelty；不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。

## 2026-12-24 MiDGeom-PairGeometry / Pair-PairGeometry（seed 2025）

配置：`configs/active/zznet-S-midgeom-pair-geometry.yaml`（MiDGeom-PairGeometry：H 主头不变，辅助监督改为 28 通道点对几何 `DIRECTION_LOSS pair_geometry`；推理仍为 Backbone + 原热图头）与 `configs/active/zznet-S-pair-pair-geometry.yaml`（Pair-PairGeometry：原始 Pair-R 主头 + 与实验一相同的 28 通道点对几何辅助监督；推理仍为 Backbone + Pair-R 头）。实验一直接对照 MiDGeom-H seed 2025；次对照同 seed MidGeom-B / D2-B。实验二直接对照 Pair-T seed 2025；性能参考同 seed Pair-R 与 MiDGeom-H。Pair-R seed 2025 曾在 epoch 22 中断后续训，比较时作为历史限制，不修改旧记录。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_pair_geometry_261224_seed2025/`、`experiments/baseline_s/zznet-S_baseline_v3_pair_pair_geometry_261224_seed2025/`。PairGeometry 训练 11:49:51–18:30:46（GPU0），18:31:08–18:42:22 三域全量测试。Pair-PairGeometry 训练 11:49:51–18:26:15（GPU1），18:26:38–18:39:14 三域全量测试。两者均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（实验一直接对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| **MiDGeom-PairGeometry** | **2.759057° / 0.02088 / 0.06903 / 0.772% (52)** | **3.439015° / 0.01737 / 0.07739 / 0.896% (25)** | **0.608909° / 0.00400 / 0.01463 / 0.042% (5)** |
| B camera（同 seed 次对照） | 2.723277° / 0.01594 / 0.06347 / 0.772% (52) | 3.483873° / 0.01761 / 0.07842 / 0.932% (26) | 0.585053° / 0.00383 / 0.01404 / 0.033% (4) |
| D2-B（同 seed 次对照） | 2.882204° / 0.01541 / 0.06571 / 0.772% (52) | 3.441076° / 0.01803 / 0.07809 / 0.824% (23) | 0.622636° / 0.00405 / 0.01492 / 0.033% (4) |
| Pair-T（实验二直接对照） | 2.909193° / 0.01731 / 0.06809 / 0.920% (62) | 3.505546° / 0.01946 / 0.08065 / 1.075% (30) | 0.599239° / 0.00390 / 0.01436 / 0.033% (4) |
| **Pair-PairGeometry** | **2.674912° / 0.01671 / 0.06340 / 0.593% (40)** | **3.512679° / 0.01838 / 0.07969 / 0.967% (27)** | **0.606759° / 0.00404 / 0.01463 / 0.033% (4)** |
| Pair-R（同 seed 性能参考） | 2.684621° / 0.01582 / 0.06267 / 0.757% (51) | 3.352699° / 0.01713 / 0.07564 / 0.860% (24) | 0.597300° / 0.00396 / 0.01439 / 0.033% (4) |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。PairGeometry raw `E_q` 2.76012° / 3.43931° / 0.60891°；Pair-PairGeometry raw `E_q` 2.67585° / 3.51314° / 0.60676°。
- PairGeometry 相对同 seed H：LB `E_q*` +0.019508°、SL +0.177992°、SY +0.012492°；两真实域 `E_pose*` 更高；fail30 LB 50→52、SL 19→25、SY 5→5；LB `E_t*` 0.01530→0.02088 更高，SL `E_t*` 0.01791→0.01737 略低。相对同 seed B：LB/SY `E_q*` +0.035780° / +0.023856°，SL −0.044858°。相对同 seed D2-B：三域 `E_q*` −0.123147° / −0.002061° / −0.013727°，但 LB `E_t*`/`E_pose*` 更高。
- Pair-PairGeometry 相对同 seed Pair-T：LB `E_q*` −0.234281°、SL +0.007133°、SY +0.007520°；LB `E_t*`/`E_pose*` 更低，fail30 LB 62→40、SL 30→27、SY 4→4；SL `E_t*`/`E_pose*` 更低。相对同 seed Pair-R：LB `E_q*` −0.009709°、fail30 51→40，但 LB `E_t*` 0.01582→0.01671、`E_pose*` 0.06267→0.06340 更高；SL `E_q*` +0.159980°、fail30 24→27。相对同 seed H：LB `E_q*` −0.064637°、fail30 50→40，但 LB `E_t*`/`E_pose*` 略高；SL `E_q*` +0.251656°、fail30 19→27。
- 成本（PairGeometry `cost.json`）：推理 Params 22,725,003（backbone 21,674,496 + head 1,050,507，训练专用 1,200,924）；训练 Params 23,925,927；FLOPs 48,070,150,144；latency `missing`（`latency_measured false`）；训练峰值显存 `missing`。
- 成本（Pair-PairGeometry `cost.json`）：推理 Params 22,845,579（backbone 21,674,496 + head 1,171,083，训练专用 1,200,924）；训练 Params 24,046,503；FLOPs 48,185,985,024；latency `missing`（`latency_measured false`）；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。实验一相对直接对照 H 两真实域 `E_q*`/`E_pose*`/fail30 均更高，仅 SL `E_t*` 略低，状态 `mixed`。实验二相对 Pair-T / Pair-R / H 跨域与终点方向不一致，状态 `mixed`。未做配对 bootstrap / 多 seed。不宣称显著、跨域共同收益或 novelty；不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。

## 2026-12-25 MiDGeom-RotationProjection / Pair-Direction（seed 2025）

配置：`configs/active/zznet-S-midgeom-rotation-projection.yaml`（MiDGeom-RotationProjection：H + 训练期主热图残差旋转投影项 `ROTATION_PROJECTION_ENABLE`；推理仍为 Backbone + 原热图头）与 `configs/active/zznet-S-pair-direction.yaml`（Pair-Direction：Pair-R + 训练期身份向量方向监督 `R_DIRECTION_ENABLE`；推理仍为 Backbone + Pair-R 头）。实验一直接对照 MiDGeom-H seed 2025；次对照同 seed MidGeom-B / `zznet_v2`。实验二直接对照 Pair-R seed 2025；次对照同 seed D2-B 与 MiDGeom-H。Pair-R seed 2025 曾在 epoch 22 中断后续训，比较时作为历史限制，不修改旧记录。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_rotation_projection_261224_seed2025/`、`experiments/baseline_s/zznet-S_baseline_v3_pair_direction_261224_seed2025/`。RotationProjection 训练 20:06:15–03:02:16（GPU0），03:03:00–03:12:17 三域全量测试。Pair-Direction 训练 20:06:16–02:20:26（GPU1），02:21:00–02:35:43 三域全量测试。两者均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（实验一直接对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| **MiDGeom-RotationProjection** | **2.769201° / 0.01611 / 0.06444 / 0.712% (48)** | **3.239164° / 0.02168 / 0.07821 / 0.717% (20)** | **0.602275° / 0.00409 / 0.01460 / 0.050% (6)** |
| B camera（同 seed 次对照） | 2.723277° / 0.01594 / 0.06347 / 0.772% (52) | 3.483873° / 0.01761 / 0.07842 / 0.932% (26) | 0.585053° / 0.00383 / 0.01404 / 0.033% (4) |
| Pair-R（实验二直接对照） | 2.684621° / 0.01582 / 0.06267 / 0.757% (51) | 3.352699° / 0.01713 / 0.07564 / 0.860% (24) | 0.597300° / 0.00396 / 0.01439 / 0.033% (4) |
| **Pair-Direction** | **3.017968° / 0.01863 / 0.07130 / 0.994% (67)** | **3.601000° / 0.01947 / 0.08232 / 1.003% (28)** | **0.611499° / 0.00410 / 0.01477 / 0.042% (5)** |
| D2-B（同 seed 次对照） | 2.882204° / 0.01541 / 0.06571 / 0.772% (52) | 3.441076° / 0.01803 / 0.07809 / 0.824% (23) | 0.622636° / 0.00405 / 0.01492 / 0.033% (4) |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。RotationProjection raw `E_q` 2.77019° / 3.23925° / 0.60228°；Pair-Direction raw `E_q` 3.01887° / 3.60149° / 0.61150°。
- RotationProjection 相对同 seed H：LB `E_q*` +0.029652°、SL −0.021859°、SY +0.005858°；LB `E_t*`/`E_pose*` 更高，fail30 LB 50→48、SL 19→20、SY 5→6；SL `E_t*` 0.01791→0.02168、`E_pose*` 0.07482→0.07821 更高。相对同 seed B：LB/SY `E_q*` +0.045924° / +0.017222°，SL −0.244709°。
- Pair-Direction 相对同 seed Pair-R：LB `E_q*` +0.333347°、SL +0.248301°、SY +0.014199°；两真实域 `E_t*`/`E_pose*` 更高；fail30 LB 51→67、SL 24→28、SY 4→5。相对同 seed D2-B：LB/SL `E_q*` +0.135764° / +0.159924°，SY −0.011137°。相对同 seed H：三域 `E_q*` +0.278419° / +0.339977° / +0.015082°。
- 成本（RotationProjection）：推理 Params 22,725,003（backbone 21,674,496 + head 1,050,507，训练专用 1,202,988）；训练 Params 23,927,991；FLOPs 48,070,150,144；lightbox REPORT_COST log latency 4.275 ms median / 4.340 ms P95（batch 1，1500 frames）；后续 sunlamp/synthetic 覆盖 `cost.json` 为 `latency_measured false`；训练峰值显存 `missing`。
- 成本（Pair-Direction）：推理 Params 22,845,579（backbone 21,674,496 + head 1,171,083，训练专用 96）；训练 Params 22,845,675；FLOPs 48,185,985,024；lightbox REPORT_COST log latency 5.202 ms median / 9.460 ms P95（batch 1，1500 frames）；后续 sunlamp/synthetic 覆盖 `cost.json` 为 `latency_measured false`；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。实验一相对直接对照 H 跨域与终点方向不一致，状态 `mixed`。实验二相对直接对照 Pair-R 两真实域全指标退化，状态 `negative`。未做配对 bootstrap / 多 seed。不宣称显著、跨域共同收益或 novelty；不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。

## 2026-12-26 Pair-Midpoint / Pair-Complement（seed 2025）

配置：`configs/active/zznet-S-pair-midpoint.yaml`（Pair-Midpoint：Pair-R + 训练专用无序点对中点 KL 监督 `R_MIDPOINT_ONLY`；推理仍为 Backbone + 原 Pair-R 头）与 `configs/active/zznet-S-pair-complement.yaml`（Pair-Complement：Pair-Transport + 互补身份感知证据传递 `R_COMPLEMENT_ENABLE`；推理保留传输分支）。Pair-Midpoint 直接对照 Pair-R seed 2025，机制对照 Pair-Transport seed 2025，次对照 MiDGeom-H seed 2025；Pair-Complement 直接对照 Pair-Transport seed 2025，次对照 Pair-R 与 MiDGeom-H seed 2025。Pair-R seed 2025 曾在 epoch 22 中断后续训，比较时作为历史限制，不修改旧记录。记录：`experiments/baseline_s/zznet-S_baseline_v3_pair_midpoint_261225_seed2025/`、`experiments/baseline_s/zznet-S_baseline_v3_pair_complement_261225_seed2025/`。Pair-Midpoint 训练 2026-12-25 20:31:36–2026-12-26 03:16:30（GPU1），03:16–03:29 三域全量测试；Pair-Complement 训练 2026-12-25 20:37:48–2026-12-26 03:16:06（GPU0），03:16–03:28 三域全量测试。两者均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| Pair-R（Midpoint 直接对照） | 2.684621° / 0.01582 / 0.06267 / 0.757% (51) | 3.352699° / 0.01713 / 0.07564 / 0.860% (24) | 0.597300° / 0.00396 / 0.01439 / 0.033% (4) |
| **Pair-Midpoint** | **2.966231° / 0.02008 / 0.07186 / 1.024% (69)** | **3.565984° / 0.01749 / 0.07973 / 0.860% (24)** | **0.587458° / 0.00405 / 0.01430 / 0.033% (4)** |
| Pair-Transport（Midpoint 机制对照 / Complement 直接对照） | 2.705391° / 0.01824 / 0.06546 / 0.801% (54) | 3.263243° / 0.01718 / 0.07413 / 0.824% (23) | 0.580693° / 0.00384 / 0.01398 / 0.042% (5) |
| **Pair-Complement** | **2.805227° / 0.01626 / 0.06522 / 0.801% (54)** | **3.367131° / 0.01819 / 0.07696 / 0.932% (26)** | **0.604344° / 0.00399 / 0.01453 / 0.033% (4)** |
| H（同 seed 次对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| D2-B（同 seed 次对照） | 2.882204° / 0.01541 / 0.06571 / 0.772% (52) | 3.441076° / 0.01803 / 0.07809 / 0.824% (23) | 0.622636° / 0.00405 / 0.01492 / 0.033% (4) |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。Pair-Midpoint raw `E_q` 2.96718° / 3.56645° / 0.58746°；Pair-Complement raw `E_q` 2.80630° / 3.36775° / 0.60434°。
- Pair-Midpoint 相对同 seed Pair-R：LB `E_q*` +0.281610°、SL +0.213285°、SY −0.009842°；两真实域 `E_t*`/`E_pose*` 更高（LB 0.01582→0.02008、0.06267→0.07186；SL 0.01713→0.01749、0.07564→0.07973）；fail30 LB 51→69、SL 24→24、SY 4→4。相对同 seed Pair-Transport：LB/SL/SY `E_q*` +0.260840° / +0.302741° / +0.006765°。离线配对 vs Pair-R：LB rescue 19 / new 37 / persist 32，fixed/min body RMSE 7.750/7.408 px；SL rescue 10 / new 10 / persist 14，9.679/8.864 px；SY rescue 1 / new 1 / persist 3，1.919/1.905 px。J6（peak/dark）：LB 0.04466/0.04570、SL 0.09208/0.08635、SY 0.00225/0.00225。
- Pair-Complement 相对同 seed Pair-Transport：LB `E_q*` +0.099836°（`E_t*` 0.01824→0.01626、`E_pose*` 0.06546→0.06522 略好，fail30 54→54）、SL +0.103888°（`E_t*` 0.01718→0.01819、`E_pose*` 0.07413→0.07696、fail30 23→26 均更差）、SY +0.023651°（fail30 5→4）。相对同 seed Pair-R：LB/SL/SY `E_q*` +0.120606° / +0.014432° / +0.007044°；两真实域 `E_t*`/`E_pose*`/fail30 均更差。离线配对 vs Pair-R：LB rescue 20 / new 23 / persist 31，fixed/min body RMSE 7.394/7.126 px；SL rescue 14 / new 16 / persist 10，9.342/8.700 px；SY rescue 2 / new 2 / persist 2，1.957/1.948 px。J6（peak/dark）：LB 0.04436/0.04184、SL 0.09817/0.09495、SY 0.00183/0.00183。
- 成本（Pair-Midpoint）：训练 Params 22,847,643（推理 Params 22,845,579，训练专用 2,064）；推理 FLOPs 48,185,985,024（= Pair-R）；三域 REPORT_COST：lightbox 5.172 / 6.241 ms median / P95（synthetic `cost.json` 5.302 / 5.573 ms，batch 1，1500 frames，peak_mem 120.78 MB）；训练峰值显存/耗时 `missing`。
- 成本（Pair-Complement）：推理/训练 Params 22,847,643（训练专用 0，传输分支计入推理）；FLOPs 48,237,365,248（工具未计 FFT/PixelShuffle/Softmax 等）；三域 REPORT_COST：lightbox 6.049 / 6.143 ms median / P95（synthetic `cost.json` 6.089 / 6.478 ms，batch 1，1500 frames，peak_mem 120.87 MB）；训练峰值显存/耗时 `missing`。
- 判读：seed 2025 单模型探索。Pair-Midpoint 相对 Pair-R（及 Pair-Transport）两真实域 `E_q*`/`E_t*`/`E_pose*` 退化；Pair-Complement 相对直接对照 Pair-Transport 仅在 LB `E_t*`/`E_pose*` 略好，SL 全指标更差；两者状态均为 `negative`。未做配对 bootstrap / 多 seed。不宣称显著、跨域共同收益或 novelty；不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。

## 2026-12-26 MiDGeom-Detail / MiDGeom-CADFeedback（v2，seed 2025）

配置：`configs/active/zznet-S-midgeom-detail.yaml`（MiDGeom-Detail：H + 主 Heatmap Head 原图高分辨率细节残差 `MODEL.HEAD.DETAIL_ENABLE`；推理保留 Detail 分支并计入成本）与 `configs/active/zznet-S-midgeom-cad-feedback.yaml`（MiDGeom-CADFeedback：H + Backbone 内部 Block 8→9 CAD 几何反馈 `CAD_FEEDBACK.ENABLE`；推理保留反馈分支并计入成本）。两者直接对照均为 MiDGeom-H seed 2025；次对照为同 seed MidGeom-B / `zznet_v2` 与 D2-B。设计/验证见 `06_Hypotheses/midgeom-detail.md`、`06_Hypotheses/midgeom-cad-feedback.md`。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_detail_261226_seed2025/`、`experiments/baseline_s/zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025/`。Detail 训练 2026-12-26 10:55:42–17:37:17，17:37–17:50 三域全量测试；CADFeedback 训练 10:55:18–17:41:41，17:42–17:53 三域全量测试。两者均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（直接对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| **MiDGeom-Detail** | **2.892398° / 0.01720 / 0.06768 / 0.860% (58)** | **3.542738° / 0.01784 / 0.07967 / 1.039% (29)** | **0.630867° / 0.00421 / 0.01522 / 0.033% (4)** |
| **MiDGeom-CADFeedback** | **2.900746° / 0.01792 / 0.06854 / 0.905% (61)** | **3.113557° / 0.01881 / 0.07315 / 0.681% (19)** | **0.610896° / 0.00402 / 0.01468 / 0.042% (5)** |
| B camera（同 seed 次对照） | 2.723277° / 0.01594 / 0.06347 / 0.772% (52) | 3.483873° / 0.01761 / 0.07842 / 0.932% (26) | 0.585053° / 0.00383 / 0.01404 / 0.033% (4) |
| D2-B（同 seed 次对照） | 2.882204° / 0.01541 / 0.06571 / 0.772% (52) | 3.441076° / 0.01803 / 0.07809 / 0.824% (23) | 0.622636° / 0.00405 / 0.01492 / 0.033% (4) |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。Detail raw `E_q` 2.89316° / 3.54317° / 0.63087°；CADFeedback raw `E_q` 2.90161° / 3.11372° / 0.61090°。
- Detail 相对同 seed H：LB `E_q*` +0.152849°、SL +0.281715°、SY +0.034450°；两真实域 `E_pose*` 更高（LB 0.06312→0.06768、SL 0.07482→0.07967），LB `E_t*` 0.01530→0.01720、SL `E_t*` 0.01791→0.01784 略低；fail30 LB 50→58、SL 19→29、SY 5→4。相对同 seed B：LB/SL/SY `E_q*` +0.169121° / +0.058865° / +0.045814°；相对同 seed D2-B：+0.010194° / +0.101662° / +0.008231°。
- CADFeedback 相对同 seed H：SL `E_q*` −0.147466°、`E_pose*` 0.07482→0.07315、fail30 19→19 持平，`E_t*` 0.01791→0.01881 更高；LB `E_q*` +0.161197°、`E_t*` 0.01530→0.01792、`E_pose*` 0.06312→0.06854、fail30 50→61；SY `E_q*` +0.014479°、`E_pose*` 0.01434→0.01468、fail30 5→5。相对同 seed B：LB `E_q*` +0.177469° 且 fail30 52→61，SL −0.370316°；相对同 seed D2-B：LB +0.018542°、SL −0.327519°、SY −0.011740°。
- 成本（Detail `cost.json`）：推理 Params 22,736,107（backbone 21,674,496 + head 1,061,611，训练专用 1,202,988）；训练 Params 23,939,095；FLOPs 48,358,361,088（较 H +11,104 参数 / +288,210,944 FLOPs）；latency 4.942 ms median / 5.684 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；训练峰值显存 `missing`。
- 成本（CADFeedback `cost.json`）：推理 Params 22,780,740（backbone 21,730,233 + head 1,050,507，训练专用 1,202,988）；训练 Params 23,983,728；FLOPs 48,096,119,910（较 H +55,737 参数 / +25,969,766 FLOPs）；latency 5.620 ms median / 6.688 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。Detail 相对直接对照 H 两真实域 `E_q*`/`E_pose*`/fail30 及 LB `E_t*` 均退化，状态 `negative`；CADFeedback 相对 H 仅 Sunlamp `E_q*`/`E_pose*` 点估计更好且 fail30 持平，Lightbox 全指标退化、Synthetic `E_q*` 更高，跨域方向不一致，状态 `mixed`。未做配对 bootstrap / 多 seed / 消融，不能把差值单独归因于 RGB 细节残差分支或 CAD 反馈模块。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。

## 2026-12-27 MiDGeom-CADReadout / MiDGeom-FourierMix（v2，seed 2025）

配置：`configs/active/zznet-S-midgeom-cad-readout.yaml`（MiDGeom-CADReadout：MiDGeom-H + 独立训练专用 Block 8 `cad_readout` 辅助头，推理剥离，成本与 H 相同）与 `configs/active/zznet-S-midgeom-fourier-mix.yaml`（MiDGeom-FourierMix：`zznet_v2` MidGeom-B + 训练期 Fourier Amplitude Mix，推理路径与结构不变）。CADReadout 直接对照为 MiDGeom-H seed 2025；FourierMix 直接对照为 `zznet_v2` MidGeom-B seed 2025；次对照为同 seed D2-B。设计/验证见 `06_Hypotheses/midgeom-cad-readout.md`、`06_Hypotheses/fourier-amplitude-mix.md`。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_cad_readout_261226_seed2025/`、`experiments/baseline_s/zznet-S_baseline_v2_midgeom_fourier_mix_261226_seed2025/`。两者训练均 2026-12-26 18:55:25 启动，CADReadout 01:38:09 完成、01:38–01:49 三域测试；FourierMix 01:34:54 完成、01:35–01:47 三域测试。均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（CADReadout 直接对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| B camera（FourierMix 直接对照） | 2.723277° / 0.01594 / 0.06347 / 0.772% (52) | 3.483873° / 0.01761 / 0.07842 / 0.932% (26) | 0.585053° / 0.00383 / 0.01404 / 0.033% (4) |
| **MiDGeom-CADReadout** | **3.096992° / 0.01900 / 0.07305 / 1.024% (69)** | **3.554533° / 0.01829 / 0.08033 / 1.003% (28)** | **0.605749° / 0.00421 / 0.01478 / 0.050% (6)** |
| **MiDGeom-FourierMix** | **3.030078° / 0.01968 / 0.07257 / 0.979% (66)** | **3.485128° / 0.01717 / 0.07800 / 0.896% (25)** | **0.636878° / 0.00426 / 0.01537 / 0.067% (8)** |
| D2-B（同 seed 次对照） | 2.882204° / 0.01541 / 0.06571 / 0.772% (52) | 3.441076° / 0.01803 / 0.07809 / 0.824% (23) | 0.622636° / 0.00405 / 0.01492 / 0.033% (4) |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。CADReadout raw `E_q` 3.09792° / 3.55475° / 0.60575°；FourierMix raw `E_q` 3.03009° / 3.48540° / 0.63688°。
- CADReadout 相对同 seed H：LB `E_q*` +0.357443°、SL +0.293510°、SY +0.009332°；LB `E_t*` 0.01530→0.01900、SL `E_t*` 0.01791→0.01829；fail30 LB 50→69、SL 19→28、SY 5→6。相对同 seed B：LB +0.373715°、SL +0.070660°、SY +0.020696°；相对同 seed D2-B：LB +0.214788°、SL +0.113457°、SY −0.016887°。
- FourierMix 相对同 seed B：LB `E_q*` +0.306801°、SL +0.001255°、SY +0.051825°；SL `E_t*` 0.01761→0.01717、`E_pose*` 0.07842→0.07800、fail30 26→25 微幅改善，LB `E_t*` 0.01594→0.01968、`E_pose*` 0.06347→0.07257、fail30 52→66；SY fail30 4→8。相对同 seed D2-B：LB +0.147874°、SL +0.044052°、SY +0.014242°；相对同 seed H：LB +0.290529°、SL +0.223255°、SY +0.040461°。
- 成本（CADReadout `cost.json`）：推理 Params 22,725,003（训练专用 1,254,501，含 readout 51,513）；训练 Params 23,979,504；FLOPs 48,070,150,144（与 H 相同）；latency 4.242 ms median / 4.335 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；训练峰值显存 `missing`。
- 成本（FourierMix `cost.json`）：推理 Params 22,725,003（训练专用 1,055,532）；训练 Params 23,780,535；FLOPs 48,070,150,144（与 `zznet_v2` 相同）；latency 4.370 ms median / 4.457 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。CADReadout 相对直接对照 H 三域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`；FourierMix 相对直接对照 `zznet_v2` Lightbox 全指标退化、Synthetic 更差，Sunlamp 仅 `E_t*`/`E_pose*`/fail30 微幅改善而 `E_q*` 略高，状态 `negative`。未做配对 bootstrap / 多 seed / 消融，不能把差值单独归因于 Block 8 独立读出监督或训练期傅里叶幅度混合。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。

## 2026-12-27 MiDGeom-CADVoting / MiDGeom-CADDecoupled（v2，seed 2025）

配置：`configs/active/zznet-S-midgeom-cad-voting.yaml`（MiDGeom-CADFeedback + `CAD_FEEDBACK.READOUT 'voting'`，q 由全连接回归改为 28×28 token 网格二维空间投票；推理保留反馈/投票分支并计入成本）与 `configs/active/zznet-S-midgeom-cad-decoupled.yaml`（MiDGeom-CADFeedback + `CAD_FEEDBACK.DECOUPLE_READOUT True`，训练期 `L_read` 只经 `R(F8.detach())` 监督共享读出器，原始 `R(F8)` 反馈路径全梯度；推理路径/结构/损失同 CADFeedback）。两者直接 parent 均为 MiDGeom-CADFeedback seed 2025，次对照为同 seed MiDGeom-H、`zznet_v2`（MidGeom-B）与 D2-B。设计/验证见 `06_Hypotheses/midgeom-cad-voting.md`、`06_Hypotheses/midgeom-cad-decoupled.md`。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_cad_voting_261227_seed2025/`、`experiments/baseline_s/zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025/`。两者训练均 2026-12-27 02:57 启动，CADVoting 09:33:16 完成（约 6h36m）、09:33–09:46 三域全量测试；CADDecoupled 09:40:41 完成（约 6h43m）、09:40–09:51 三域全量测试。均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| CADFeedback（直接 parent） | 2.900746° / 0.01792 / 0.06854 / 0.905% (61) | 3.113557° / 0.01881 / 0.07315 / 0.681% (19) | 0.610896° / 0.00402 / 0.01468 / 0.042% (5) |
| H（同 seed 次对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| B camera（同 seed 次对照） | 2.723277° / 0.01594 / 0.06347 / 0.772% (52) | 3.483873° / 0.01761 / 0.07842 / 0.932% (26) | 0.585053° / 0.00383 / 0.01404 / 0.033% (4) |
| D2-B（同 seed 次对照） | 2.882204° / 0.01541 / 0.06571 / 0.772% (52) | 3.441076° / 0.01803 / 0.07809 / 0.824% (23) | 0.622636° / 0.00405 / 0.01492 / 0.033% (4) |
| **MiDGeom-CADVoting** | **2.928868° / 0.01599 / 0.06711 / 0.861% (58)** | **3.292217° / 0.01802 / 0.07548 / 0.752% (21)** | **0.610675° / 0.00405 / 0.01471 / 0.033% (4)** |
| **MiDGeom-CADDecoupled** | **2.761537° / 0.01766 / 0.06586 / 0.727% (49)** | **3.383277° / 0.01852 / 0.07757 / 0.896% (25)** | **0.618590° / 0.00416 / 0.01496 / 0.033% (4)** |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。CADVoting raw `E_q` 2.92988° / 3.29271° / 0.61068°；CADDecoupled raw `E_q` 2.76248° / 3.38354° / 0.61859°。
- CADVoting 相对同 seed CADFeedback：LB `E_q*` +0.028122°、`E_t*` 0.01792→0.01599、`E_pose*` 0.06854→0.06711、fail30 61→58；SL `E_q*` +0.178660°、`E_t*` 0.01881→0.01802、`E_pose*` 0.07315→0.07548、fail30 19→21；SY `E_q*` −0.000221°、`E_t*` 0.00402→0.00405、`E_pose*` 0.01468→0.01471、fail30 5→4。相对同 seed H：LB `E_q*` +0.189319°、`E_pose*` 0.06312→0.06711、fail30 50→58；SL `E_q*` +0.031194°、fail30 19→21；SY `E_q*` +0.014258°、fail30 5→4。相对同 seed B：LB `E_q*` +0.205591° 且 fail30 52→58，SL −0.191656° 且 fail30 26→21，SY +0.025622°。相对同 seed D2-B：LB +0.046664°、SL −0.148859°。
- CADDecoupled 相对同 seed CADFeedback：LB `E_q*` −0.139209°、`E_t*` 0.01792→0.01766、`E_pose*` 0.06854→0.06586、fail30 61→49；SL `E_q*` +0.269720°、`E_t*` 0.01881→0.01852、`E_pose*` 0.07315→0.07757、fail30 19→25；SY `E_q*` +0.007694°、`E_t*` 0.00402→0.00416、`E_pose*` 0.01468→0.01496、fail30 5→4。相对同 seed H：LB `E_q*` +0.021988°、fail30 50→49，但 `E_t*` 0.01530→0.01766、`E_pose*` 0.06312→0.06586；SL `E_q*` +0.122254°、fail30 19→25；SY `E_q*` +0.022173°、fail30 5→4。相对同 seed B：LB `E_q*` +0.038260° 且 fail30 52→49，SL −0.100596° 且 fail30 26→25，SY +0.033537°。相对同 seed D2-B：LB −0.120667°、SL −0.057799°。
- 成本（CADVoting `cost.json`）：推理 Params 22,747,278（backbone 21,696,771 + head 1,050,507，训练专用 1,202,988）；训练 Params 23,950,266；FLOPs 48,097,706,726（较 H +22,275 / +27,556,582）；latency 5.734 ms median / 6.419 ms P95（batch 1，1500 frames，`cost.json`，synthetic 测试阶段写入）；推理 peak_mem 124.54 MB；parent CADFeedback 5.620 / 6.688 ms，H 与 MidGeom-B seed 2025 `cost.json` latency `missing`；训练峰值显存 `missing`。
- 成本（CADDecoupled `cost.json`）：推理 Params 22,780,740（backbone 21,730,233 + head 1,050,507，训练专用 1,202,988）；训练 Params 23,983,728；FLOPs 48,096,119,910（与 CADFeedback 相同，较 H +55,737 / +25,969,766）；latency 5.590 ms median / 5.674 ms P95（batch 1，1500 frames，`cost.json`，synthetic 测试阶段写入）；推理 peak_mem 124.67 MB；H 与 MidGeom-B seed 2025 `cost.json` latency `missing`；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。CADVoting 相对直接 parent CADFeedback 跨域与终点方向不一致（LB `E_q*` 略高但 `E_t*`/`E_pose*`/fail30 更低；SL 多数退化；SY 基本持平且 fail30 5→4），相对 H 两真实域全指标退化，状态 `mixed`。CADDecoupled 相对直接 parent Lightbox 全指标改善、Sunlamp 多数退化（仅 `E_t*` 略低）、Synthetic `E_q*` 略高且 fail30 5→4，相对 H 两真实域 `E_q*`/`E_t*`/`E_pose*` 均更高（仅 LB/SY fail30 49/4 略低），状态 `mixed`。未做配对 bootstrap / 多 seed / 消融，不能把差值单独归因于空间投票读出或 `L_read` 梯度隔离（CADVoting 同时改变读出容量与优化动态；CADDecoupled 两路径共享 `R` 参数，`L_read` 仍经参数更新间接影响反馈）。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。

## 2026-12-27 MiDGeom-RotationCompetition（v2，seed 2025）

配置：`configs/active/zznet-S-midgeom-rotation-competition.yaml`（MiDGeom-H + `ROTATION_COMPETITION.ENABLE True`，`TEMPERATURE 0.15`、`WEIGHT 0.05`：读取 `features[0]` 全局平均池化 `x[384]` → `orient(384→9)` 有界 3×3 方向偏好 A 对 24 个固定 SO(3) 候选姿态（`R=rotationmatrix.T`，`Q_k=R S_k`，固定标签 0）做 CE，零初始化 `gate(9→128)` 产生 `gamma=tanh(...)` 在第二次激活后、最终 1×1 卷积前对 128 通道乘性调制；无空间偏移/第二热图；推理保留两层并计入成本）。直接对照 MiDGeom-H seed 2025；次对照同 seed `zznet_v2`（MidGeom-B）与 D2-B。设计/验证见 `06_Hypotheses/midgeom-rotation-competition.md`、`src/tools/diagnostics/verify_midgeom_rotation_competition.py`（27/27）。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_rotation_competition_261227_seed2025/`。训练 2026-12-27 13:21:15–19:49:40（GPU 1，约 6h28m，rc=0）；19:49:40–20:03:06 三域全量测试 rc=0。权重 `model_final.pth.tar`（第 30 轮），Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（直接对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| **MiDGeom-RotationCompetition** | **2.999053° / 0.01734 / 0.06968 / 0.950% (64)** | **3.494621° / 0.02281 / 0.08380 / 0.932% (26)** | **0.617380° / 0.00408 / 0.01485 / 0.050% (6)** |
| B camera（同 seed 次对照） | 2.723277° / 0.01594 / 0.06347 / 0.772% (52) | 3.483873° / 0.01761 / 0.07842 / 0.932% (26) | 0.585053° / 0.00383 / 0.01404 / 0.033% (4) |
| D2-B（同 seed 次对照） | 2.882204° / 0.01541 / 0.06571 / 0.772% (52) | 3.441076° / 0.01803 / 0.07809 / 0.824% (23) | 0.622636° / 0.00405 / 0.01492 / 0.033% (4) |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0；raw `E_q` 2.99996° / 3.49502° / 0.61738°；median 1.349° / 1.986° / 0.412°；P95 7.688° / 7.109° / 1.512°；P99 28.000° / 26.347° / 3.286°。
- 相对同 seed H：LB `E_q*` +0.259504°、`E_t*` 0.01530→0.01734、`E_pose*` 0.06312→0.06968、fail30 50→64；SL `E_q*` +0.233598°、`E_t*` 0.01791→0.02281、`E_pose*` 0.07482→0.08380、fail30 19→26；SY `E_q*` +0.020963°、`E_t*` 0.00393→0.00408、`E_pose*` 0.01434→0.01485、fail30 5→6。逐帧配对 fail30：LB 救回 13 / 新增 27 / 持续 37，SL 5 / 12 / 14，SY 1 / 2 / 4；raw >90°/>150°：LB 30/11（H 23/12）、SL 13/6（H 7/5）、SY 2/0（H 1/0）；J6（peak/dark）：LB 0.0521/0.0463（H 0.0448/0.0421）、SL 0.0906/0.0910（H 0.0953/0.0942）、SY 0.00217/0.00200（H 0.00250/0.00250）。同口径重投影残差（`per_sample_performance.mat` 的 `reprojection_px`，单位 px，按帧内所有点均值统计）：三域全量均值 3.929 / 4.593 / 1.316 vs H 3.561 / 4.413 / 1.276；按逐帧配对组（救回/持续/新增）当前模型均值 LB 29.33 / 57.68 / 60.30 px、SL 37.49 / 53.45 / 63.80 px、SY 20.12 / 95.11 / 72.55 px，H 对应 LB 62.39 / 56.44 / 16.39 px、SL 68.87 / 64.20 / 31.67 px、SY 49.84 / 75.95 / 56.14 px（不调阈值）。
- 训练监控：第 30 轮 `hmap 2.09`、`geom_dir 2.22`、`rotation_ce 0.207`、`rotation_top1 0.971`、`rotation_gamma_abs 9.55e-3`；10% synthetic 验证切片 `heat_eR 0.47°`（监看口径）。CE/top-1 改善只支持候选判别任务。
- 成本（`cost.json`，synthetic 最后写入）：推理 Params 22,729,620（backbone 21,674,496 + head 1,055,124，训练专用 1,202,988）；训练 Params 23,932,608（较 H +4,617）；FLOPs 48,070,159,360（较 H +9,216）；latency 4.707 ms median / 4.846 ms P95（batch 1，1500 frames）；推理 peak_mem 124.96 MB；H seed 2025 latency `missing`；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。相对直接对照 H 三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 均更多，状态 `negative`。相对 README 第一阶段目标：LB 三项未达线；SL 三项点估计达线但差于 H；进阶目标两域均未达。未做配对 bootstrap / 多 seed / 消融；不宣称显著、不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。

## 2026-12-27 MiDGeom-CrossMatch（v2，seed 2025）

配置：`configs/active/zznet-S-midgeom-cross-match.yaml`（MiDGeom-H + 训练专用跨视图关键点检索 KL `CROSS_MATCH.ENABLE True`，`TEMPERATURE 0.07`、`WEIGHT 0.03`：主热图头第二次 GELU 后特征 `z[128,112,112]` 上，对每张源图按其观测方向 `v=normalize(-R t)` 在 batch 内取最相近的另一张有效图像为供体，将源关键点位置的双线性采样特征与供体所有像素位置做温度缩放 cosine softmax，目标为供体同一关键点归一化 GT 高斯热图，`L_match = KL(T_b || P_{a→b})`；无可学习参数，`L_total = L_main + 0.1*L_geo + 0.03*L_match`，推理不计算匹配、路径与 H 相同）。直接对照 MiDGeom-H seed 2025；次对照同 seed `zznet_v2`（MidGeom-B）与 D2-B。验证见 `src/tools/diagnostics/verify_midgeom_cross_match.py`（26/26）。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_cross_match_261227_seed2025/`、`results/diagnostics/midgeom_cross_match_verify/paired_vs_h.json`。训练 2026-12-27 13:16:57–19:56:40（约 6h39m，rc=0）；19:56:40–20:07:39 三域全量测试 rc=0。权重 `model_final.pth.tar`（第 30 轮），Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（直接对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| **MiDGeom-CrossMatch** | **2.909660° / 0.01765 / 0.06843 / 0.935% (63)** | **3.425466° / 0.02106 / 0.08085 / 0.824% (23)** | **0.607445° / 0.00398 / 0.01459 / 0.042% (5)** |
| B camera（同 seed 次对照） | 2.723277° / 0.01594 / 0.06347 / 0.772% (52) | 3.483873° / 0.01761 / 0.07842 / 0.932% (26) | 0.585053° / 0.00383 / 0.01404 / 0.033% (4) |
| D2-B（同 seed 次对照） | 2.882204° / 0.01541 / 0.06571 / 0.772% (52) | 3.441076° / 0.01803 / 0.07809 / 0.824% (23) | 0.622636° / 0.00405 / 0.01492 / 0.033% (4) |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0；raw `E_q` 2.91078° / 3.42579° / 0.60744°；median 1.335° / 2.020° / 0.412°；P95 7.619° / 6.857° / 1.509°；P99 27.455° / 20.345° / 3.170°。
- 相对同 seed H：LB `E_q*` +0.170111°、`E_t*` 0.01530→0.01765、`E_pose*` 0.06312→0.06843、fail30 50→63；SL `E_q*` +0.164443°、`E_t*` 0.01791→0.02106、`E_pose*` 0.07482→0.08085、fail30 19→23；SY `E_q*` +0.011028°、`E_t*` 0.00393→0.00398、`E_pose*` 0.01434→0.01459、fail30 5→5。逐帧配对 fail30：LB 救回 14 / 新增 27 / 持续 36，SL 7 / 11 / 12，SY 1 / 1 / 4；raw >90°/>150°：LB 23/7（H 23/12）、SL 11/6（H 7/5）、SY 2/0（H 1/0）；J6（peak/dark）：LB 0.0494/0.0487（H 0.0448/0.0421）、SL 0.0960/0.0903（H 0.0953/0.0942）、SY 0.00242/0.00200（H 0.00250/0.00250）。同口径重投影残差（`per_sample_performance.mat` 的 `reprojection_px`，单位 px，按帧内所有点均值统计）：三域全量均值 3.816 / 4.476 / 1.302 vs H 3.561 / 4.413 / 1.276；按逐帧配对组（救回/持续/新增）当前模型均值 LB 37.33 / 62.17 / 64.90 px、SL 16.22 / 52.92 / 81.48 px、SY 36.52 / 95.25 / 46.74 px，H 对应 LB 72.21 / 52.45 / 25.32 px、SL 78.71 / 57.69 / 32.84 px、SY 50.29 / 75.84 / 37.49 px（不调阈值）。
- 相对同 seed MidGeom-B：LB `E_q*` +0.186383° 且 fail30 52→63，SL −0.058407° 且 fail30 26→23（`E_t*` 0.01761→0.02106、`E_pose*` 0.07842→0.08085 更差），SY +0.022392° 且 fail30 4→5；相对同 seed D2-B：LB +0.027456° 且 fail30 52→63、`E_pose*` 0.06571→0.06843，SL −0.015610° 但 `E_t*` 0.01803→0.02106、`E_pose*` 0.07809→0.08085 更差且 fail30 23→23，SY −0.015191° 但 fail30 4→5。
- 训练监控：第 30 轮 `hmap 2.07`、`geom_dir 2.19`、`match_kl 0.521`、`match_weighted 1.56e-2`、`match_valid_fraction 0.945`、`match_pair_deg 18.2°`；10% synthetic 验证切片 `heat_eR 0.47°`（监看口径）。
- 成本（`cost.json`，synthetic 最后写入）：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同；训练 Params 23,927,991、训练专用 1,202,988 均与 H 相同，无新增可学习参数）；latency 4.366 ms median / 4.469 ms P95（batch 1，1500 frames）；推理 peak_mem 124.94 MB；H seed 2025 latency `missing`；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。相对直接对照 H 三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 LB/SL 更多（SY 持平 5→5），状态 `negative`。相对 README 第一阶段目标：LB 三项未达线；SL 三项点估计达线但差于 H；进阶目标两域均未达。未做配对 bootstrap / 多 seed / 消融；不宣称显著、不锁定、不正式关闭。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。

## 2026-12-28 MiDGeom-RandConv25 / MiDGeom-RandConv75（v2，seed 2025）

配置：`configs/active/zznet-S-midgeom-randconv25.yaml` / `zznet-S-midgeom-randconv75.yaml`（MiDGeom-H，仅训练期 `AUGMENT.RANDOM_CONV_PROB` 由 0.5 改为 0.25 / 0.75；推理仍为 Backbone + 原热图头）。直接对照均为 MiDGeom-H seed 2025。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_randconv{25,75}_261227_seed2025/`。两者均 2026-12-27 21:53 启动，RandConv75 2026-12-28 04:33 完成、04:34–04:46 三域全量测试；RandConv25 04:36 完成、04:37–04:48 三域全量测试；均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（直接对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| **MiDGeom-RandConv25** | **2.933358° / 0.01909 / 0.07028 / 0.846% (57)** | **3.665702° / 0.02012 / 0.08410 / 1.075% (30)** | **0.595282° / 0.00401 / 0.01440 / 0.033% (4)** |
| **MiDGeom-RandConv75** | **2.728207° / 0.01564 / 0.06326 / 0.697% (47)** | **3.347655° / 0.01749 / 0.07591 / 0.788% (22)** | **0.638672° / 0.00415 / 0.01529 / 0.050% (6)** |
| B camera（同 seed 次对照） | 2.723277° / 0.01594 / 0.06347 / 0.772% (52) | 3.483873° / 0.01761 / 0.07842 / 0.932% (26) | 0.585053° / 0.00383 / 0.01404 / 0.033% (4) |
| D2-B（同 seed 次对照） | 2.882204° / 0.01541 / 0.06571 / 0.772% (52) | 3.441076° / 0.01803 / 0.07809 / 0.824% (23) | 0.622636° / 0.00405 / 0.01492 / 0.033% (4) |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。RandConv25 raw `E_q` 2.93422° / 3.66610° / 0.595282°；RandConv75 raw `E_q` 2.72904° / 3.34803° / 0.63867°。
- RandConv25 相对同 seed H：LB `E_q*` +0.193809°、SL +0.404679°、SY −0.001135°；两真实域 `E_t*`/`E_pose*`/fail30 均更差；逐帧配对 fail30 LB 救回 18 / 新增 25 / 持续 32，SL 4 / 15 / 15，SY 2 / 1 / 3。
- RandConv75 相对同 seed H：LB `E_q*` −0.011342°、fail30 50→47（救回 19 / 新增 16 / 持续 31），但 `E_t*` 0.01530→0.01564、`E_pose*` 0.06312→0.06326 略高；SL `E_q*` +0.086632°、`E_pose*` 0.07482→0.07591、fail30 19→22（9 / 12 / 10），仅 `E_t*` 0.01791→0.01749 略低；SY `E_q*` +0.042254° 且 `E_t*`/`E_pose*`/fail30 5→6 更差（1 / 2 / 4）。
- 成本（RandConv25 `cost.json`）：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 4.227 ms median / 4.316 ms P95（batch 1，1500 frames）；推理 peak_mem 124.94 MB；H seed 2025 latency `missing`；训练峰值显存 `missing`。
- 成本（RandConv75 `cost.json`）：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 4.340 ms median / 4.437 ms P95（batch 1，1500 frames）；推理 peak_mem 124.94 MB；H seed 2025 latency `missing`；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。RandConv25 相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`；RandConv75 相对 H 仅 LB `E_q*`/fail30 点估计略好、SL 混合（仅 `E_t*` 略低）、SY 退化，未显示跨域共同收益，状态 `mixed`。相对 README 第一阶段目标：RandConv25 LB 三项未达线、SL 三项点估计达线但差于 H；RandConv75 两真实域三项点估计均达线但相对 H 无两域共同改善；进阶目标两域均未达。未做配对 bootstrap / 多 seed / 消融，不能把差值单独归因于 RandConv 触发概率；HIL 为开发域。当前方法线配方仍为 `zznet_v2`。

## 2026-12-30 MiDGeom-ZeroMoment / MiDGeom-CADPartial（v2，seed 2025）

配置：`configs/active/zznet-S-midgeom-zero-moment.yaml`（MiDGeom-ZeroMoment：MiDGeom-H，仅 `AUGMENT.RANDCONV_ZERO_MOMENT True`，训练期去掉触发 RC_mix 核的 x/y 一阶空间矩；推理仍为 Backbone + 原热图头）与 `configs/active/zznet-S-midgeom-cad-partial.yaml`（MiDGeom-CADPartial：MiDGeom-CADFeedback，仅 `CAD_FEEDBACK.READOUT_GRAD_SCALE 0.50`，训练期 `L_read→F8` 直接梯度按 0.50 缩放；推理保留反馈分支并计入成本）。ZeroMoment 直接对照 MiDGeom-H seed 2025；CADPartial 直接 parent 为 MiDGeom-CADFeedback seed 2025，次对照为同 seed MiDGeom-H 与 CADDecoupled。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_zero_moment_261229_seed2025/`、`experiments/baseline_s/zznet-S_baseline_v2_midgeom_cad_partial_261229_seed2025/`。两者训练均 2026-12-29 19:43:31 启动，ZeroMoment 2026-12-30 12:09:07 完成（GPU 0，rc=0）、12:09–12:19 三域全量测试；CADPartial 11:41:45 完成（GPU 1，rc=0）、11:41–12:18 三域全量测试。均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。两臂 `experiments/<EXP>/config.yaml` 磁盘缺失，协议核对用训练/测试日志 `config.txt`。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（ZeroMoment 直接对照 / CADPartial 次对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| **MiDGeom-ZeroMoment** | **2.855011° / 0.01692 / 0.06675 / 0.9199% (62)** | **3.388987° / 0.01884 / 0.07799 / 0.8599% (24)** | **0.618534° / 0.00400 / 0.01480 / 0.0500% (6)** |
| CADFeedback（CADPartial 直接 parent） | 2.900746° / 0.01792 / 0.06854 / 0.905% (61) | 3.113557° / 0.01881 / 0.07315 / 0.681% (19) | 0.610896° / 0.00402 / 0.01468 / 0.042% (5) |
| **MiDGeom-CADPartial** | **2.883903° / 0.01552 / 0.06586 / 0.8012% (54)** | **3.407791° / 0.01865 / 0.07813 / 0.9316% (26)** | **0.614831° / 0.00394 / 0.01467 / 0.0334% (4)** |
| CADDecoupled（CADPartial 次对照） | 2.761537° / 0.01766 / 0.06586 / 0.727% (49) | 3.383277° / 0.01852 / 0.07757 / 0.896% (25) | 0.618590° / 0.00416 / 0.01496 / 0.033% (4) |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。ZeroMoment raw `E_q` 2.85593° / 3.38913° / 0.61853°；CADPartial raw `E_q` 2.88487° / 3.40806° / 0.61483°。
- ZeroMoment 相对同 seed H：LB `E_q*` +0.115462°、SL +0.127964°、SY +0.022117°；两真实域 `E_t*`/`E_pose*` 更高（LB 0.01530→0.01692 / 0.06312→0.06675；SL 0.01791→0.01884 / 0.07482→0.07799）；fail30 LB 50→62、SL 19→24、SY 5→6。逐帧配对 fail30（同 filename）：LB 救回 14 / 新增 26 / 持续 36，SL 6 / 11 / 13，SY 1 / 2 / 4。
- CADPartial 相对同 seed CADFeedback：LB `E_q*` −0.016843°、`E_t*` 0.01792→0.01552、`E_pose*` 0.06854→0.06586、fail30 61→54；SL `E_q*` +0.294234°、`E_t*` 0.01881→0.01865、`E_pose*` 0.07315→0.07813、fail30 19→26；SY `E_q*` +0.003935°、`E_t*` 0.00402→0.00394、`E_pose*` 0.01468→0.01467、fail30 5→4。逐帧配对 fail30 vs parent：LB 救回 20 / 新增 13 / 持续 41，SL 5 / 12 / 14，SY 1 / 0 / 4。相对同 seed H：LB `E_q*` +0.144354°、fail30 50→54；SL `E_q*` +0.146768°、fail30 19→26；SY `E_q*` +0.018414°、fail30 5→4。相对同 seed CADDecoupled：LB `E_q*` +0.122366°、fail30 49→54；SL `E_q*` +0.024514°、fail30 25→26；SY `E_q*` −0.003759°、fail30 4→4。
- 成本（ZeroMoment `cost.json`，synthetic 最后写入）：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 4.302 ms median / 4.370 ms P95（batch 1，1500 frames）；推理 peak_mem 124.94 MB；H seed 2025 latency `missing`；训练峰值显存 `missing`。
- 成本（CADPartial `cost.json`，synthetic 最后写入）：推理 Params 22,780,740 / FLOPs 48,096,119,910（与 CADFeedback 相同）；训练 Params 23,983,728（训练专用 1,202,988）；latency 5.570 ms median / 7.767 ms P95（batch 1，1500 frames）；推理 peak_mem 124.67 MB；parent CADFeedback 5.620 / 6.688 ms；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。ZeroMoment 相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`。CADPartial 相对直接 parent CADFeedback Lightbox 全指标改善、Sunlamp 多数退化（仅 `E_t*` 略低），状态 `mixed`。相对 README 第一阶段目标：两臂 LB 三项均未达线；SL 三项点估计达线但分别差于 H / CADFeedback；进阶目标两域均未达。未做配对 bootstrap / 多 seed / 消融，不能把差值单独归因于 RC_mix 零一阶矩或 `L_read` 梯度缩放。HIL 为开发域。当前方法线配方仍为 `zznet_v2`。

## 2026-12-31 MiDGeom-BodyRotation / MiDGeom-CoarseAux（v2.2，seed 2025）

配置：`configs/active/zznet-S-midgeom-body-rotation.yaml`（MiDGeom-BodyRotation：MiDGeom-H，仅训练期 `MIDDLE_SUPERVISION.BODY_ROTATION True`，方向目标由相机系径向 `d_i = R @ u_i` 改为 `d_i = R @ C @ u_i`，C 为绕物体 +Z 的固定 +90°；推理仍为 Backbone + 原热图头）与 `configs/active/zznet-S-midgeom-coarse-aux.yaml`（MiDGeom-CoarseAux：MiDGeom-H，仅训练期 `MIDDLE_SUPERVISION.COARSE_AUX True`，辅助 geom_dir 热图改为 energy-matched σ=4；主热图、DARK 解码与推理仍 σ=2）。两臂直接对照均为 MiDGeom-H / `zznet_v2.2` seed 2025。记录：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_body_rotation_261230_seed2025/`、`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_coarse_aux_261230_seed2025/`。两者训练均 2026-12-30 16:00:35 启动；BodyRotation 2026-12-31 08:13:02 完成（GPU 0）、08:13–08:22 三域全量测试；CoarseAux 07:54:03 完成（GPU 1）、07:54–08:15 三域全量测试。均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。两臂 `experiments/<EXP>/config.yaml` 磁盘缺失，协议核对用训练/测试日志 `config.txt`。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（直接对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| **MiDGeom-BodyRotation** | **2.817811° / 0.01643 / 0.06561 / 0.7567% (51)** | **3.748853° / 0.01848 / 0.08391 / 0.9674% (27)** | **0.617201° / 0.00405 / 0.01482 / 0.0250% (3)** |
| **MiDGeom-CoarseAux** | **2.798608° / 0.01697 / 0.06581 / 0.7270% (49)** | **3.232716° / 0.01741 / 0.07383 / 0.8241% (23)** | **0.634746° / 0.00415 / 0.01523 / 0.0334% (4)** |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。BodyRotation raw `E_q` 2.81883° / 3.74914° / 0.61720°；CoarseAux raw `E_q` 2.79951° / 3.23320° / 0.63475°。
- BodyRotation 相对同 seed H：LB `E_q*` +0.078262°、SL +0.487830°、SY +0.020784°；两真实域 `E_t*`/`E_pose*` 更高（LB 0.01530→0.01643 / 0.06312→0.06561；SL 0.01791→0.01848 / 0.07482→0.08391）；fail30 LB 50→51、SL 19→27、SY 5→3。逐帧配对 fail30（同 filename，`heat_eR>30`）：LB 救回 16 / 新增 17 / 持续 34，SL 5 / 13 / 14，SY 2 / 0 / 3。
- CoarseAux 相对同 seed H：LB `E_q*` +0.059059°、`E_t*` 0.01530→0.01697、`E_pose*` 0.06312→0.06581、fail30 50→49；SL `E_q*` −0.028307°、`E_t*` 0.01791→0.01741、`E_pose*` 0.07482→0.07383、fail30 19→23；SY `E_q*` +0.038329°、`E_t*` 0.00393→0.00415、`E_pose*` 0.01434→0.01523、fail30 5→4。逐帧配对 fail30（同 filename，`heat_eR>30`）：LB 救回 19 / 新增 18 / 持续 31，SL 6 / 10 / 13，SY 1 / 0 / 4。
- 成本（BodyRotation `cost.json`，synthetic 最后写入）：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 4.302 ms median / 4.371 ms P95（batch 1，1500 frames）；推理 peak_mem 124.94 MB；H seed 2025 latency `missing`；训练峰值显存 `missing`。
- 成本（CoarseAux `cost.json`，synthetic 最后写入）：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency 4.382 ms median / 5.076 ms P95（batch 1，1500 frames）；推理 peak_mem 124.94 MB；H seed 2025 latency `missing`；训练峰值显存 `missing`。
- 效率（非方法结果，来自 `train_rank0.log`）：BodyRotation 墙钟 16:00:35–08:13:02，30 epoch train summary 均值 1284.8 ms/batch；CoarseAux 墙钟 16:00:35–07:54:03，均值 1256.1 ms/batch。
- 判读：seed 2025 单模型探索。BodyRotation 相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`。CoarseAux 相对 H 跨域与终点方向不一致（SL 三项点估计更好但 fail30 更多；LB 三项更高但 fail30 略少；SY 三项更高），状态 `mixed`。相对 README 第一阶段目标：BodyRotation LB `E_q*`/`E_pose*` 与 SL `E_q*` 未达线；CoarseAux LB `E_pose*` 未达线，SL 三项点估计达线但 fail30 差于 H；进阶目标两域均未达。未做配对 bootstrap / 多 seed / 消融，不能把差值单独归因于物体坐标系方向目标或辅助 σ=4 热图。HIL 为开发域。当前方法线基线仍为 `zznet_v2.2`。

## 2026-12-31 / 2027-01-01 MiDGeom-SurfaceMean / MiDGeom-SurfaceRobust（v2.2，seed 2025）

配置：`configs/active/zznet-S-midgeom-surface-mean.yaml`（MiDGeom-SurfaceMean：MiDGeom-H，仅训练期 `LOCAL_EXPOSURE.SURFACE_PAIR_MODE mean`，原 D2 选中两物理表面的样本扩成四视图并对主热图/几何损失取均值）与 `configs/active/zznet-S-midgeom-surface-robust.yaml`（MiDGeom-SurfaceRobust：同四视图，主热图损失用 `max(R_same, R_opposite)`，几何仍四视图均值）。两臂直接对照均为 MiDGeom-H / `zznet_v2.2` seed 2025。记录：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_surface_{mean,robust}_261231_seed2025/`。两者训练均 2026-12-31 18:51:26 启动；SurfaceMean 23:29:21 完成（GPU 0）、23:29–23:38 三域全量测试；SurfaceRobust 23:31:59 完成（GPU 1）、23:31–23:40 三域全量测试。均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。配置快照已补入两臂 `experiments/<EXP>/config.yaml`。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（直接对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| **MiDGeom-SurfaceMean** | **2.761484° / 0.01690 / 0.06510 / 0.8902% (60)** | **3.428295° / 0.02044 / 0.08028 / 1.0032% (28)** | **0.577898° / 0.00378 / 0.01387 / 0.0250% (3)** |
| **MiDGeom-SurfaceRobust** | **2.773205° / 0.01719 / 0.06559 / 0.8309% (56)** | **3.232663° / 0.01822 / 0.07464 / 0.8957% (25)** | **0.587132° / 0.00389 / 0.01414 / 0.0417% (5)** |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。SurfaceMean raw `E_q` 2.76268° / 3.42874° / 0.57790°；SurfaceRobust raw `E_q` 2.77405° / 3.23293° / 0.58713°。
- SurfaceMean 相对同 seed H：LB `E_q*` +0.021935°、SL +0.167272°、SY −0.018519°；两真实域 `E_t*`/`E_pose*` 更高（LB 0.01530→0.01690 / 0.06312→0.06510；SL 0.01791→0.02044 / 0.07482→0.08028）；fail30 LB 50→60、SL 19→28、SY 5→3。逐帧配对 fail30：LB 救回 17 / 新增 27 / 持续 33，SL 5 / 14 / 14，SY 3 / 1 / 2。
- SurfaceRobust 相对同 seed H：LB `E_q*` +0.033656°、`E_t*` 0.01530→0.01719、`E_pose*` 0.06312→0.06559、fail30 50→56；SL `E_q*` −0.028360°、`E_t*` 0.01791→0.01822、`E_pose*` 0.07482→0.07464、fail30 19→25；SY `E_q*` −0.009285°、`E_t*` 0.00393→0.00389、`E_pose*` 0.01434→0.01414、fail30 5→5。逐帧配对 fail30：LB 救回 15 / 新增 21 / 持续 35，SL 3 / 9 / 16，SY 1 / 1 / 4。
- 配对 bootstrap（`paired_summary.json`，10,000 次，seed 20261231）：SurfaceMean vs H 的 LB `E_q*` +0.021935° [−0.1594, +0.1988]、SL +0.167272° [−0.0846, +0.4398]，CI 均含 0；SY −0.018519° [−0.0331, −0.0063] 不含 0，仅合成诊断。SurfaceRobust vs H 的 LB +0.033656° [−0.1452, +0.2042]、SL −0.028360° [−0.2833, +0.2374]、SY −0.009285° [−0.0226, +0.0036]，CI 均含 0。fail30 exact McNemar（两真实域）：Mean vs H LB p=0.174 / SL p=0.064；Robust vs H LB p=0.405 / SL p=0.146；Robust vs Mean LB p=0.652 / SL p=0.607。未做 Holm。
- 成本（console Inference cost，synthetic 最后一次）：两臂推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency SurfaceMean 3.737 ms median / 3.786 ms P95、SurfaceRobust 3.764 / 3.972 ms（batch 1，1500 frames）；推理 peak_mem 124.94 MB；H seed 2025 latency `missing`；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。SurfaceMean 相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`。SurfaceRobust 相对 H 跨域与终点方向不一致（SL `E_q*`/`E_pose*` 点估计更好但 `E_t*` 更高、fail30 更多；LB 全指标退化），状态 `mixed`。相对 README 第一阶段目标：两臂 LB `E_q*` 点估计达线但 `E_pose*` 与 fail30 未达；SL 三项点估计达线但 fail30 差于同 seed H；进阶目标两域均未达。训练期 four-view 扩展改变预算，无 equal-cost 对照，不能把差值单独归因于 mean / robust 表面配对监督。HIL 为开发域。当前方法线基线仍为 `zznet_v2.2`。

## 2027-01-01 MiDGeom-LayerDecay / MiDGeom-BackboneLR（v2.2，seed 2025）

配置：`configs/active/zznet-S-midgeom-layer-decay.yaml`（MiDGeom-LayerDecay：MiDGeom-H，仅 `TRAIN.BACKBONE_LR_MODE layer_decay`，`LAYER_DECAY 0.90`；patch/pos/cls 用 `0.90^12`，Block `l` 用 `0.90^(12-l)`，final norm 与新初始化头保持 1.0）与 `configs/active/zznet-S-midgeom-backbone-lr.yaml`（MiDGeom-BackboneLR：同 H，仅 `TRAIN.BACKBONE_LR_MODE uniform`，骨干统一 `BACKBONE_LR_SCALE 0.5979753862658334`，即 12 个 LayerDecay block scale 的算术平均；热图头、GeomDirectionHead 与 12 个 DepthProjection 保持 1.0）。两臂直接对照均为 MiDGeom-H / `zznet_v2.2` seed 2025；BackboneLR 是 LayerDecay 的均值学习率对照，只匹配名义 block LR 均值，不匹配 AdamW 更新范数。记录：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_{layer_decay,backbone_lr}_270101_seed2025/`。两者训练均 2027-01-01 10:44:07 启动；epoch 8 后 14:28:25 续训；LayerDecay 17:11:28 完成（GPU 0）、17:11–17:19 三域全量测试；BackboneLR 17:08:46 完成（GPU 1）、17:11–17:20 三域全量测试。均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。配置快照已补入两臂 `experiments/<EXP>/config.yaml`。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（直接对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| **MiDGeom-LayerDecay** | **2.846400° / 0.01700 / 0.06667 / 0.8160% (55)** | **2.975822° / 0.01704 / 0.06898 / 0.6091% (17)** | **0.546850° / 0.00361 / 0.01316 / 0.0334% (4)** |
| **MiDGeom-BackboneLR** | **2.877305° / 0.01855 / 0.06877 / 0.9050% (61)** | **3.200961° / 0.01782 / 0.07369 / 0.7882% (22)** | **0.592357° / 0.00411 / 0.01445 / 0.0334% (4)** |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。LayerDecay raw `E_q` 2.84727° / 2.97607° / 0.54685°；BackboneLR raw `E_q` 2.87830° / 3.20138° / 0.59236°。
- LayerDecay 相对同 seed H：LB `E_q*` +0.106851°、`E_t*` 0.01530→0.01700、`E_pose*` 0.06312→0.06667、fail30 50→55；SL `E_q*` −0.285201°、`E_t*` 0.01791→0.01704、`E_pose*` 0.07482→0.06898、fail30 19→17；SY `E_q*` −0.049567°、`E_t*` 0.00393→0.00361、`E_pose*` 0.01434→0.01316、fail30 5→4。逐帧配对 fail30：LB 救回 19 / 新增 24 / 持续 31，SL 8 / 6 / 11，SY 2 / 1 / 3。
- BackboneLR 相对同 seed H：LB `E_q*` +0.137756°、`E_t*` 0.01530→0.01855、`E_pose*` 0.06312→0.06877、fail30 50→61；SL `E_q*` −0.060062°、`E_t*` 0.01791→0.01782、`E_pose*` 0.07482→0.07369、fail30 19→22；SY `E_q*` −0.004060°、`E_t*` 0.00393→0.00411、`E_pose*` 0.01434→0.01445、fail30 5→4。逐帧配对 fail30：LB 救回 18 / 新增 29 / 持续 32，SL 9 / 12 / 10，SY 1 / 0 / 4。
- LayerDecay 相对 BackboneLR：LB `E_q*` −0.030905°、SL −0.225139°、SY −0.045507°；fail30 LB 61→55、SL 22→17、SY 4→4。该对照只支持“层衰减相对均匀降 LR”的单 seed 点估计，不能写成跨域共同收益或显著。
- 成本（`cost.json`，synthetic 最后写入）：两臂推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991（训练专用 1,202,988）；latency LayerDecay 3.809 ms median / 3.876 ms P95、BackboneLR 3.819 / 3.873 ms（batch 1，1500 frames）；推理 peak_mem 124.94 MB；H seed 2025 latency `missing`；训练峰值显存 `missing`。
- 判读：seed 2025 单模型探索。LayerDecay 相对直接对照 H 跨域方向不一致（SL/SY 全指标点估计更好，LB 全指标退化），状态 `mixed`。BackboneLR 相对 H 跨域与终点方向不一致（SL `E_q*`/`E_t*`/`E_pose*` 点估计略好但 fail30 更多；LB 全指标退化；SY `E_q*` 略低但 `E_t*`/`E_pose*` 略高），状态 `mixed`。相对 README 第一阶段目标：两臂 LB `E_q*`/`E_pose*`/fail30 未达线；LayerDecay SL 三项点估计达线；BackboneLR SL 三项点估计达线但 fail30 差于同 seed H。进阶 `E_q*`：LayerDecay 仅 SL 点估计达线，BackboneLR 两域均未达。未做配对 bootstrap / 多 seed / 消融，不能把差值单独归因于层衰减或均匀降低骨干学习率。HIL 为开发域。当前方法线基线仍为 `zznet_v2.2`。

## 2027-01-01 MiDGeom-LayerDecay95 / MiDGeom-LayerDecay95-RandConv75（v2.2，seed 2025）

配置：`configs/active/zznet-S-midgeom-layer-decay95.yaml`（MiDGeom-H，仅 `LAYER_DECAY 0.95`）与 `configs/active/zznet-S-midgeom-layer-decay95-randconv75.yaml`（LayerDecay95，仅 `AUGMENT.RANDOM_CONV_PROB 0.75`）。两臂直接对照均为 MiDGeom-H / `zznet_v2.2` seed 2025。记录：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_270101_seed2025/` 与 `..._layer_decay95_randconv75_270101_seed2025/`。LayerDecay95 2027-01-01 18:38:00 启动（GPU 0），22:42:43 完成，22:49–22:57 三域全量测试；组合臂 18:38:05 启动（GPU 1），22:27:38 完成，22:32–22:41 三域全量测试。均为 `model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（直接对照） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| LayerDecay 0.90 | 2.846400° / 0.01700 / 0.06667 / 0.8160% (55) | 2.975822° / 0.01704 / 0.06898 / 0.6091% (17) | 0.546850° / 0.00361 / 0.01316 / 0.0334% (4) |
| RandConv75 | 2.728207° / 0.01564 / 0.06326 / 0.697% (47) | 3.347655° / 0.01749 / 0.07591 / 0.788% (22) | 0.638672° / 0.00415 / 0.01529 / 0.050% (6) |
| **MiDGeom-LayerDecay95** | **2.721564° / 0.01560 / 0.06310 / 0.7418% (50)** | **3.295001° / 0.01636 / 0.07387 / 0.7166% (20)** | **0.566957° / 0.00398 / 0.01388 / 0.0500% (6)** |
| **MiDGeom-LayerDecay95-RandConv75** | **2.502141° / 0.01492 / 0.05859 / 0.5193% (35)** | **3.078765° / 0.01609 / 0.06982 / 0.6808% (19)** | **0.584389° / 0.00392 / 0.01412 / 0.0250% (3)** |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。LayerDecay95 raw `E_q` 2.72264° / 3.29548° / 0.56696°；组合臂 2.50321° / 3.07911° / 0.58439°。
- LayerDecay95 相对同 seed H：LB `E_q*` −0.017985°、`E_t*` 0.01530→0.01560、`E_pose*` 0.06312→0.06310、fail30 50→50；SL `E_q*` +0.033978°、`E_t*` 0.01791→0.01636、`E_pose*` 0.07482→0.07387、fail30 19→20；SY `E_q*` −0.029460°、fail30 5→6。逐帧配对 fail30：LB 救回 18 / 新增 18 / 持续 32，SL 6 / 7 / 13，SY 1 / 2 / 4。
- 组合臂相对同 seed H：LB `E_q*` −0.237408°、`E_t*` 0.01530→0.01492、`E_pose*` 0.06312→0.05859、fail30 50→35；SL `E_q*` −0.182258°、`E_t*` 0.01791→0.01609、`E_pose*` 0.07482→0.06982、fail30 19→19；SY `E_q*` −0.012028°、fail30 5→3。逐帧配对 fail30：LB 救回 25 / 新增 10 / 持续 25，SL 9 / 9 / 10，SY 2 / 0 / 3。
- 相对 LayerDecay 0.90：Decay 0.95 收窄了 LB 退化，但 SL/SY 不再保持 0.90 的收益。同 Decay 0.95 下把 RandConv 概率提到 0.75 后，LB/SL `E_q*` 均低于 LayerDecay95。
- 成本（`cost.json`，synthetic 最后写入）：两臂推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991；latency LayerDecay95 3.822 / 3.896 ms、组合臂 3.732 / 3.795 ms（median / P95）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`。墙钟 LayerDecay95 4h 4m 43s、组合臂 3h 49m 33s；平均 ms/batch 322.2 / 301.9。
- 判读：seed 2025 单模型探索。LayerDecay95 相对 H 跨域方向不一致，状态 `mixed`。组合臂相对 H 两真实域 `E_q*`/`E_t*`/`E_pose*` 点估计均更好，但 SL fail30 持平，状态 `mixed`。探索期望 LB `E_q*` < 2.70°、SL `E_q*` < 3.10°、LB fail30 < 50、SL fail30 < 19：LayerDecay95 四项均未达；组合臂前三项点估计达到，SL fail30 持平 19。相对 README 第一阶段：两臂 LB/SL `E_q*`/`E_pose*`/fail30 点估计均达线；进阶 `E_q*` 两域均未达。未做配对 bootstrap / 多 seed / 消融。HIL 为开发域。当前方法线基线仍为 `zznet_v2.2`。

## 2027-01-02 MiDGeom-LayerDecay95-RandConv75-BetaMix（v2.2，seed 2025）

配置：`configs/active/zznet-S-midgeom-layer-decay95-randconv75-betamix.yaml`（LayerDecay95-RandConv75，仅 RC_mix 混合系数由 Uniform(0,1) 改为 Beta(2,2)）。直接 parent：`zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_270101_seed2025`。历史参考：MiDGeom-H seed 2025。记录：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_betamix_270101_seed2025/`。2027-01-01 23:32:40 启动（GPU 0），2027-01-02 03:11:29 完成 rc=0；03:11:49–03:21:11 三域全量测试。`model_final.pth.tar`，Protocol A + strict spnv3，AUTO_RESUME False，连续 30 epoch，无续训，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（历史参考） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| LayerDecay95-RandConv75（直接 parent） | 2.502141° / 0.01492 / 0.05859 / 0.5193% (35) | 3.078765° / 0.01609 / 0.06982 / 0.6808% (19) | 0.584389° / 0.00392 / 0.01412 / 0.0250% (3) |
| **MiDGeom-LayerDecay95-RandConv75-BetaMix** | **2.600694° / 0.01479 / 0.06018 / 0.7270% (49)** | **3.354670° / 0.01805 / 0.07660 / 0.8957% (25)** | **0.582530° / 0.00377 / 0.01394 / 0.0417% (5)** |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。raw `E_q` 2.60173° / 3.35510° / 0.58253°。
- 相对直接 parent：LB `E_q*` +0.098553°、`E_t*` 0.01492→0.01479、`E_pose*` 0.05859→0.06018、fail30 35→49；SL `E_q*` +0.275905°、`E_t*` 0.01609→0.01805、`E_pose*` 0.06982→0.07660、fail30 19→25；SY `E_q*` −0.001859°、`E_t*` 0.00392→0.00377、`E_pose*` 0.01412→0.01394、fail30 3→5。逐帧配对 fail30：LB 救回 10 / 新增 24 / 持续 25，SL 8 / 14 / 11，SY 0 / 2 / 3。P95/P99 raw：LB 6.5116/20.0533→6.6702/22.0574，SL 6.3437/15.7929→6.7386/26.1390，SY 1.4373/3.0052→1.4153/2.8719。
- 相对 H seed 2025：LB `E_q*` −0.138855°、fail30 50→49；SL `E_q*` +0.093647°、fail30 19→25；SY `E_q*` −0.013887°、fail30 5→5。
- 成本（`cost.json`，synthetic 最后写入）：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991；latency 4.325 / 4.963 ms（median / P95）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`。墙钟 3h 38m 49s；平均 287.3 ms/batch。
- 判读：seed 2025 单模型探索。相对直接 parent，Lightbox 与 Sunlamp 的 `E_q*` 与 fail30 四项均退化，状态 `negative`。相对 README 第一阶段：LB/SL `E_q*`/`E_pose*`/fail30 点估计达线；进阶 `E_q*` 两域均未达。未做配对 bootstrap / 多 seed / 消融。HIL 为开发域。当前方法线基线仍为 `zznet_v2.2`。

## 2027-01-02 MiDGeom-LayerDecay925-RandConv75（v2.2，seed 2025）

配置：`configs/active/zznet-S-midgeom-layer-decay925-randconv75.yaml`（LayerDecay95-RandConv75，仅 `LAYER_DECAY 0.95→0.925`）。直接 parent：`zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_270101_seed2025`。历史参考：MiDGeom-H seed 2025、LayerDecay90、LayerDecay95、RandConv75。记录：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_layer_decay925_randconv75_270101_seed2025/`。2027-01-01 23:33:52 启动（GPU 1），2027-01-02 03:15:53 完成 rc=0；03:16:19–03:25:41 三域全量测试。03:31 重复测试 FileExistsError，沿用首次成功输出。`model_final.pth.tar`，Protocol A + strict spnv3，AUTO_RESUME False，连续 30 epoch，无续训，reject 0。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（历史参考） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| LayerDecay95-RandConv75（直接 parent） | 2.502141° / 0.01492 / 0.05859 / 0.5193% (35) | 3.078765° / 0.01609 / 0.06982 / 0.6808% (19) | 0.584389° / 0.00392 / 0.01412 / 0.0250% (3) |
| **MiDGeom-LayerDecay925-RandConv75** | **2.581863° / 0.01548 / 0.06055 / 0.5935% (40)** | **3.298344° / 0.01763 / 0.07520 / 0.7524% (21)** | **0.576960° / 0.00372 / 0.01379 / 0.0334% (4)** |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。raw `E_q` 2.58296° / 3.29857° / 0.57696°。
- 相对直接 parent：LB `E_q*` +0.079722°、`E_t*` 0.01492→0.01548、`E_pose*` 0.05859→0.06055、fail30 35→40；SL `E_q*` +0.219579°、`E_t*` 0.01609→0.01763、`E_pose*` 0.06982→0.07520、fail30 19→21；SY `E_q*` −0.007429°、`E_t*` 0.00392→0.00372、`E_pose*` 0.01412→0.01379、fail30 3→4。逐帧配对 fail30：LB 救回 12 / 新增 17 / 持续 23，SL 9 / 11 / 10，SY 0 / 1 / 3。P95/P99 raw：LB 6.5116/20.0533→6.8678/20.3478，SL 6.3437/15.7929→6.5690/20.8485，SY 1.4373/3.0052→1.4202/2.9880。
- 相对 H seed 2025：LB `E_q*` −0.157686°、fail30 50→40；SL `E_q*` +0.037321°、fail30 19→21；SY `E_q*` −0.019457°、fail30 5→4。
- 成本（`cost.json`，synthetic 最后写入）：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991；latency 3.710 / 3.788 ms（median / P95）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`。墙钟 3h 42m 1s；平均 291.4 ms/batch。
- epoch-30 drift 仅观察：parent patch/block1/block6/block12 0.527807 / 0.294230 / 0.445183 / 0.209281；本臂 0.370411 / 0.223822 / 0.383774 / 0.196321。drift 不作选模或选 epoch 依据。
- 判读：seed 2025 单模型探索。相对直接 parent，Lightbox 与 Sunlamp 的 `E_q*` 与 fail30 四项均退化，状态 `negative`。SY `E_q*` 略低只作合成诊断。更强衰减同时改变层间 LR 分布与骨干均值 LR，差值不作浅层特征保护的单独归因。相对 README 第一阶段：LB/SL `E_q*`/`E_pose*`/fail30 点估计达线；进阶 `E_q*` 两域均未达。未做配对 bootstrap / 多 seed / 消融。HIL 为开发域。当前方法线基线仍为 `zznet_v2.2`。

## 2027-01-02 MiDGeom-ExposureAllocation（v2.2，seed 2025）

配置：`configs/active/zznet-S-midgeom-exposure-allocation.yaml`（LayerDecay95-RandConv75，仅 `LOCAL_EXPOSURE.ALLOCATION subset_swap`）。直接 parent：`zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_270101_seed2025`。历史参考：MiDGeom-H seed 2025。记录：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_exposure_allocation_270102_seed2025/`。2027-01-02 12:06:44 启动（GPU 0），epoch 25 后中断；15:40 续训未进入训练；15:42:28 AUTO_RESUME，16:22:20 完成；16:22:38–16:31:12 三域全量测试。`model_final.pth.tar`，Protocol A + strict spnv3，reject 0。实验目录无 `config.yaml` 快照。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（历史参考） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| LayerDecay95-RandConv75（直接 parent） | 2.502141° / 0.01492 / 0.05859 / 0.5193% (35) | 3.078765° / 0.01609 / 0.06982 / 0.6808% (19) | 0.584389° / 0.00392 / 0.01412 / 0.0250% (3) |
| **MiDGeom-ExposureAllocation** | **2.550065° / 0.01440 / 0.05891 / 0.6231% (42)** | **3.219812° / 0.01582 / 0.07202 / 0.7166% (20)** | **0.582647° / 0.00395 / 0.01412 / 0.0334% (4)** |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。raw `E_q` 2.55111° / 3.22009° / 0.58265°。
- 相对直接 parent：LB `E_q*` +0.047924°、`E_t*` 0.01492→0.01440、`E_pose*` 0.05859→0.05891、fail30 35→42；SL `E_q*` +0.141047°、`E_t*` 0.01609→0.01582、`E_pose*` 0.06982→0.07202、fail30 19→20；SY `E_q*` −0.001742°、`E_t*` 0.00392→0.00395、`E_pose*` 0.01412→0.01412、fail30 3→4。逐帧配对 fail30：LB 救回 14 / 新增 21 / 持续 21，SL 8 / 9 / 11，SY 0 / 1 / 3。P95/P99 raw：LB 6.5116/20.0533→6.3409/21.6061，SL 6.3437/15.7929→6.5884/17.5259，SY 1.4373/3.0052→1.4327/3.1054。
- 相对 H seed 2025：LB `E_q*` −0.189484°、fail30 50→42；SL `E_q*` −0.041211°、fail30 19→20；SY `E_q*` −0.013770°、fail30 5→4。
- 机制计数（训练日志 30 epoch）：original_valid=actual_valid=worker_triggered=430742，swap_pairs 90390，match 全 True；hist_before n4=79897，hist_after n4=34088。计数守恒只说明分配实现按设计改写触发位置，不代表跨域位姿改善。
- 成本（`cost.json`，synthetic 最后写入）：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991；latency 3.853 / 3.907 ms（median / P95）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`。实际训练段墙钟 4h 5m 7s；平均 322.5 ms/batch。
- 续训：epoch 26–30 的 D2 trigger / CAE latent / allocation 计数与 epoch 1–5 相同；该续训 RNG 现象在既往 LayerDecay 续训日志中也出现，不作本臂单独机制结论。
- 判读：seed 2025 单模型探索。相对直接 parent，Lightbox 与 Sunlamp 的 `E_q*` 与 fail30 均退化，`E_t*` 更好、`E_pose*` 更差，主终点未改善，状态 `negative`。SY `E_q*` 略低只作合成诊断。相对 README 第一阶段：LB/SL `E_q*`/`E_pose*`/fail30 点估计达线；进阶 `E_q*` 两域均未达。未做配对 bootstrap / 多 seed / 消融。HIL 为开发域。当前方法线基线仍为 `zznet_v2.2`。

## 2027-01-02 MiDGeom-SurfaceReflectance（v2.2，seed 2025）

配置：`configs/active/zznet-S-midgeom-surface-reflectance.yaml`（LayerDecay95-RandConv75，仅 `LOCAL_EXPOSURE.SURFACE_REFLECTANCE True`）。直接 parent：`zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_270101_seed2025`。历史参考：MiDGeom-H seed 2025。记录：`experiments/baseline_s/zznet-S_baseline_v2.2_midgeom_surface_reflectance_270102_seed2025/`。2027-01-02 12:19:25 启动（GPU 1），epoch 23 后 15:32:08 中断；15:44:50 AUTO_RESUME，16:39:16 完成；16:39:38–16:48:02 三域全量测试。`model_final.pth.tar`，Protocol A + strict spnv3，reject 0。实验目录无 `config.yaml` 快照。

| 臂（seed 2025） | lightbox `E_q*` / `E_t*` / `E_pose*` / fail30 | sunlamp `E_q*` / `E_t*` / `E_pose*` / fail30 | synthetic `E_q*` / `E_t*` / `E_pose*` / fail30 |
| --- | --- | --- | --- |
| H（历史参考） | 2.739549° / 0.01530 / 0.06312 / 0.742% (50) | 3.261023° / 0.01791 / 0.07482 / 0.681% (19) | 0.596417° / 0.00393 / 0.01434 / 0.042% (5) |
| LayerDecay95-RandConv75（直接 parent） | 2.502141° / 0.01492 / 0.05859 / 0.5193% (35) | 3.078765° / 0.01609 / 0.06982 / 0.6808% (19) | 0.584389° / 0.00392 / 0.01412 / 0.0250% (3) |
| **MiDGeom-SurfaceReflectance** | **2.600192° / 0.01596 / 0.06134 / 0.6825% (46)** | **3.464321° / 0.01693 / 0.07739 / 0.8599% (24)** | **0.592362° / 0.00393 / 0.01426 / 0.0417% (5)** |

- 覆盖：三域 n=6740 / 2791 / 11994，reject 0。raw `E_q` 2.60096° / 3.46453° / 0.59236°。
- 相对直接 parent：LB `E_q*` +0.098051°、`E_t*` 0.01492→0.01596、`E_pose*` 0.05859→0.06134、fail30 35→46；SL `E_q*` +0.385556°、`E_t*` 0.01609→0.01693、`E_pose*` 0.06982→0.07739、fail30 19→24；SY `E_q*` +0.007973°、`E_t*` 0.00392→0.00393、`E_pose*` 0.01412→0.01426、fail30 3→5。逐帧配对 fail30：LB 救回 16 / 新增 27 / 持续 19，SL 7 / 12 / 12，SY 0 / 2 / 3。P95/P99 raw：LB 6.5116/20.0533→6.4286/23.4770，SL 6.3437/15.7929→7.0960/23.3272，SY 1.4373/3.0052→1.4729/3.0212。DARK RMSE：LB 7.334→7.596，SL 9.215→9.988，SY 2.075→2.097。
- 相对 H seed 2025：LB `E_q*` −0.139357°、fail30 50→46；SL `E_q*` +0.203298°、fail30 19→24；SY `E_q*` −0.004055°、fail30 5→5。
- 成本（`cost.json`，synthetic 最后写入）：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 H 相同）；训练 Params 23,927,991；latency 3.762 / 3.814 ms（median / P95）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`。实际训练段墙钟 4h 7m 9s；平均 324.8 ms/batch。
- 续训：epoch 24–25 的 CAE latent / D2 surface-reflectance highlight/nonzero 计数与 epoch 1–2 相同；epoch 26–30 与 epoch 3–5 不同。该续训 RNG 现象不作本臂单独机制结论。
- 判读：seed 2025 单模型探索。相对直接 parent，Lightbox、Sunlamp 与 Synthetic 的 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`。相对 README 第一阶段：LB/SL `E_q*`/`E_pose*`/fail30 点估计达线；进阶 `E_q*` 两域均未达。未做配对 bootstrap / 多 seed / 消融。HIL 为开发域。当前方法线基线仍为 `zznet_v2.2`。

## 关键风险与证据边界

0. **`zznet_v2`（MidGeom-B）证据边界**：Lightbox 三 seed 均改善；Sunlamp 相对 v1.9 均值仅 −0.021°、逐 seed 方向不一致（+0.043/+0.034/−0.140°）、`E_pose*` 均值 0.07800 vs 0.07721 略高；synthetic 0.5969° vs v1.9 0.6069° 逐 seed 混合（−0.038/−0.005/+0.013）；未做 paired bootstrap / 5-seed 扩展；不宣称两域稳定共同改善。
0b. **dense P（v3）边界**：seed 2025 单模型三域均大幅退化（`E_q*` 7.72°/10.73°/4.70°，fail30 4.23%/6.09%/2.73%），coverage 0.994–0.997；为独立 `dense_pnp` 求解器扩展行，不能与 spnv3 主表混列，也不得据此正式关闭“稠密对应”方向；网格重建数据的合成验证/HIL 接触与许可未核实，存在潜在泄漏风险。
0c. **pair-R / Joint-Q（v3）边界**：仅 seed 2025。pair-R 相对同 seed D2-B 两真实域 `E_q*`/`E_pose*` 更低，但 SL fail30 23→24、LB `E_t*` 略高；无配对 bootstrap、无消融，不能把差值归因于近似对称配对或附件消歧。Joint-Q 相对同 seed D2-B：LB `E_q*` 更低但 fail30 52→56、`E_t*`/`E_pose*` 略高，SL 全指标退化；假设中的 fail30 下降未出现；无配对 bootstrap、无独立点间隔消融，不能把差值归因于联合跨通道惩罚。HIL 为开发域。
0d. **pair-S / pair-T（v3）边界**：仅 seed 2025。两臂相对直接 parent pair-R 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化；pair-T 相对同 seed H 三域 `E_q*` 均更高。无配对 bootstrap、无消融，不能把差值单独归因于动态位置或 pair-R+H 组合。HIL 为开发域。单 seed `negative`，不正式关闭。
0e. **Pair-Split / Pair-Affine（v3）边界**：仅 seed 2025。两臂相对直接对照 Pair-R 两真实域 `E_q*`/`E_pose*` 均更高；Pair-Affine 仅 SL fail30 24→19 且 SL `E_q*` 几乎不变。lightbox REPORT_COST 测到 latency，但后续测试覆盖 `cost.json` 为 `latency_measured false`。无配对 bootstrap、无消融，不能把差值单独归因于独立身份解码或仿射身份场。HIL 为开发域。单 seed `negative`，不正式关闭。
0f. **MiDGeom-Edge / MiDGeom-PairResidual（v2）边界**：仅 seed 2025。两臂相对直接对照 H 两真实域 `E_q*`/`E_pose*` 均更高；Edge 仅 SL `E_q*` 低于同 seed B。Edge latency `missing`；PairResidual lightbox REPORT_COST 测到 latency，但后续测试覆盖 `cost.json` 为 `latency_measured false`。无配对 bootstrap、无消融，不能把差值单独归因于边扩展方向支持或成对残差头。HIL 为开发域。单 seed `negative`，不正式关闭。
0g. **MiDGeom-PairGeometry / Pair-PairGeometry 边界**：仅 seed 2025。PairGeometry 相对直接对照 H 两真实域 `E_q*`/`E_pose*`/fail30 均更高，仅 SL `E_t*` 略低。Pair-PairGeometry 相对 Pair-T 的 LB 改善不能单独写成跨域收益：SL `E_q*` 略高；相对 Pair-R / H 则 LB `E_q*`/fail30 更好、SL 退化。两臂 `cost.json` 均为 `latency_measured false`。Pair-R seed 2025 续训限制仍在。无配对 bootstrap、无消融，不能把差值单独归因于 28 通道点对几何监督。HIL 为开发域。单 seed `mixed`，不正式关闭。
0h. **MiDGeom-RotationProjection / Pair-Direction 边界**：仅 seed 2025。RotationProjection 相对直接对照 H：SL `E_q*` 略低，但 SL `E_t*`/`E_pose*`/fail30 更差，LB `E_q*`/`E_t*`/`E_pose*` 更差、fail30 50→48；不能写成两域共同改善。Pair-Direction 相对直接对照 Pair-R 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差。两臂 lightbox REPORT_COST 测到 latency，但后续测试覆盖 `cost.json` 为 `latency_measured false`。Pair-R seed 2025 续训限制仍在。无配对 bootstrap、无消融，不能把差值单独归因于旋转投影项或身份向量方向监督。HIL 为开发域。单 seed `mixed` / `negative`，不正式关闭。
0i. **Pair-Midpoint / Pair-Complement 边界**：仅 seed 2025。Pair-Midpoint 相对直接对照 Pair-R 两真实域 `E_q*`/`E_t*`/`E_pose*` 均更差、LB fail30 51→69，仅 Synthetic `E_q*` 略低；相对 Pair-Transport 两真实域 `E_q*` 也更差。Pair-Complement 相对直接对照 Pair-Transport LB `E_t*`/`E_pose*` 略好但 `E_q*` 更差，SL 全指标更差；相对 Pair-R 两真实域全指标更差。两臂均不只能凭单点估计或训练 KL 宣称跨域收益；无配对 bootstrap / 多 seed / 消融，不能单独归因于中点监督或互补身份传递。Pair-R seed 2025 续训限制仍在。HIL 为开发域。单 seed `negative`，不正式关闭。
0j. **MiDGeom-Detail / MiDGeom-CADFeedback 边界**：仅 seed 2025。Detail 相对直接对照 H 两真实域 `E_q*`/`E_pose*`/fail30 与 LB `E_t*` 均退化（SL `E_t*` 仅 0.01791→0.01784 略低），不能写成两域共同收益。CADFeedback 相对 H Sunlamp `E_q*` 3.113557° vs 3.261023°、`E_pose*` 0.07315 vs 0.07482 更低、fail30 19→19 持平但 `E_t*` 0.01881 vs 0.01791 更高，Lightbox 全指标退化、Synthetic `E_q*` 更高，不能写成跨域共同收益。两臂 `cost.json` 测得 latency（synthetic 最后写入）；H seed 2025 官方 `cost.json` latency `missing`，不能直接计算相对 H 的时延增幅。训练峰值显存 `missing`。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于 RGB 细节残差分支或 CAD 反馈模块。HIL 为开发域。单 seed `negative` / `mixed`，不正式关闭。
0k. **MiDGeom-CADReadout / MiDGeom-FourierMix 边界**：仅 seed 2025。CADReadout 相对直接对照 H 三域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化（LB 3.096992° vs 2.739549°、fail30 69 vs 50；SL 3.554533° vs 3.261023°、fail30 28 vs 19），不能写成读出监督带来收益。FourierMix 相对直接对照 `zznet_v2` Lightbox 全指标退化（3.030078° vs 2.723277°、fail30 66 vs 52）、Synthetic `E_q*` 0.636878° vs 0.585053° 且 fail30 8 vs 4，Sunlamp 仅 `E_t*`/`E_pose*`/fail30 微幅改善而 `E_q*` 3.485128° vs 3.483873° 略高，不能写成两域共同收益。两臂 `cost.json` 均测得 latency（synthetic 最后写入）；对应的 H / `zznet_v2` seed 2025 官方 `cost.json` latency `missing`，不能直接计算相对直接对照的时延增幅。训练峰值显存 `missing`。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于独立 Block 8 读出监督或训练期傅里叶幅度混合。HIL 为开发域。单 seed `negative`，不正式关闭。
0l. **MiDGeom-CADVoting / MiDGeom-CADDecoupled 边界**：仅 seed 2025。CADVoting 相对直接 parent CADFeedback：LB `E_q*` 2.928868° vs 2.900746° 略高但 `E_t*`/`E_pose*`/fail30 更低（0.01599 / 0.06711 / 58 vs 0.01792 / 0.06854 / 61），SL `E_q*` 3.292217° vs 3.113557°、`E_pose*` 0.07548 vs 0.07315、fail30 21 vs 19 更差（仅 `E_t*` 略低），相对 H 两真实域全指标退化，不能写成跨域共同收益。CADDecoupled 相对直接 parent：LB 全指标更好（`E_q*` 2.761537° vs 2.900746°、fail30 49 vs 61），但 SL 多数退化（`E_q*` 3.383277° vs 3.113557°、`E_pose*` 0.07757 vs 0.07315、fail30 25 vs 19），相对 H 两真实域 `E_q*`/`E_t*`/`E_pose*` 均更高，仅 LB/SY fail30 49/4 略低（50/5），不能写成两域共同收益。两臂 `cost.json` 均测得 latency（synthetic 测试阶段写入）；对应的 H 与 MidGeom-B seed 2025 官方 `cost.json` latency `missing`，不能计算相对 H / `zznet_v2` 的时延增幅（可对照 parent CADFeedback 5.620/6.688 ms）。训练峰值显存 `missing`。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于空间投票读出或 `L_read` 梯度隔离（CADVoting 同时改变读出容量与优化动态；CADDecoupled 两路径共享 `R` 参数）。HIL 为开发域。单 seed `mixed`，不正式关闭。
0m. **MiDGeom-RotationCompetition 边界**：仅 seed 2025。相对直接对照 H 三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 均更多（LB 2.999053° vs 2.739549°、fail30 64 vs 50；SL 3.494621° vs 3.261023°、fail30 26 vs 19；SY 0.617380° vs 0.596417°、fail30 6 vs 5）；逐帧配对 fail30 LB 救回 13 / 新增 27 / 持续 37，SL 5 / 12 / 14，SY 1 / 2 / 4，说明少量救回被更多新增抵消。训练期 `rotation_ce` 0.207、`rotation_top1` 0.971 只支持 24 个固定候选姿态的判别任务，不能说明实际 EPnP 输出更正确，也不能断言已识别所有几何自洽的错误姿态。`cost.json` 测得 latency（synthetic 最后写入）；H seed 2025 latency `missing`，不能算相对 H 的时延增幅。训练峰值显存 `missing`。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于方向竞争或通道调制。HIL 为开发域。单 seed `negative`，不正式关闭。
0n. **MiDGeom-CrossMatch 边界**：仅 seed 2025。相对直接对照 H 三域 `E_q*`/`E_t*`/`E_pose*` 均更高，fail30 LB 50→63、SL 19→23、SY 5→5（LB 2.909660° vs 2.739549°、`E_pose*` 0.06843 vs 0.06312；SL 3.425466° vs 3.261023°、`E_pose*` 0.08085 vs 0.07482；SY 0.607445° vs 0.596417°、`E_pose*` 0.01459 vs 0.01434）；逐帧配对 fail30 LB 救回 14 / 新增 27 / 持续 36，SL 7 / 11 / 12，SY 1 / 1 / 4，少量救回被更多新增抵消。训练期 `match_kl` 0.521 仅说明跨视图检索目标可优化，不代表主任务定位改善。`cost.json` 测得 latency（synthetic 最后写入）；H seed 2025 latency `missing`，不能算相对 H 的时延增幅。训练峰值显存 `missing`。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于跨视图匹配损失或供体选择。HIL 为开发域。单 seed `negative`，不正式关闭。
0o. **MiDGeom-RandConv25 / MiDGeom-RandConv75 边界**：仅 seed 2025。RandConv25 相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 2.933358° / 0.01909 / 0.07028 / 57 vs 2.739549° / 0.01530 / 0.06312 / 50；SL 3.665702° / 0.02012 / 0.08410 / 30 vs 3.261023° / 0.01791 / 0.07482 / 19），仅 SY `E_q*` 0.595282° vs 0.596417° 略低但 `E_t*`/`E_pose*` 更高。RandConv75 相对 H 仅 LB `E_q*` 2.728207° vs 2.739549° 略低且 fail30 50→47（救回 19 / 新增 16 / 持续 31），但 LB `E_t*`/`E_pose*` 略高；SL `E_q*` 3.347655° vs 3.261023°、`E_pose*` 0.07591 vs 0.07482、fail30 22 vs 19 更差（仅 `E_t*` 0.01749 vs 0.01791 略低）；SY `E_q*` 0.638672° vs 0.596417°、fail30 6 vs 5 更差。两臂 `cost.json` 均测得 latency（synthetic 最后写入）；H seed 2025 latency `missing`，不能算相对 H 的时延增幅。训练峰值显存 `missing`。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于 RandConv 触发概率。HIL 为开发域。单 seed `negative` / `mixed`，不正式关闭。
0p. **MiDGeom-ZeroMoment / MiDGeom-CADPartial 边界**：仅 seed 2025。ZeroMoment 相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 2.855011° / 0.01692 / 0.06675 / 62 vs 2.739549° / 0.01530 / 0.06312 / 50；SL 3.388987° / 0.01884 / 0.07799 / 24 vs 3.261023° / 0.01791 / 0.07482 / 19）；逐帧配对 fail30 LB 救回 14 / 新增 26 / 持续 36，SL 6 / 11 / 13，SY 1 / 2 / 4。CADPartial 相对直接 parent CADFeedback：LB 全指标更好（`E_q*` 2.883903° vs 2.900746°、fail30 54 vs 61），但 SL 多数退化（`E_q*` 3.407791° vs 3.113557°、`E_pose*` 0.07813 vs 0.07315、fail30 26 vs 19，仅 `E_t*` 0.01865 vs 0.01881 略低）；相对 H 两真实域 `E_q*`/`E_pose*`/fail30 均更高；相对 CADDecoupled LB/SL `E_q*` 更高。两臂 `cost.json` 均测得 latency（synthetic 最后写入）；H seed 2025 latency `missing`，不能算相对 H 的时延增幅。训练峰值显存 `missing`。两臂 `experiments/<EXP>/config.yaml` 缺失。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于 RC_mix 零一阶矩或 `L_read` 梯度缩放。HIL 为开发域。单 seed `negative` / `mixed`，不正式关闭。
0q. **MiDGeom-BodyRotation / MiDGeom-CoarseAux 边界**：仅 seed 2025。BodyRotation 相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 2.817811° / 0.01643 / 0.06561 / 51 vs 2.739549° / 0.01530 / 0.06312 / 50；SL 3.748853° / 0.01848 / 0.08391 / 27 vs 3.261023° / 0.01791 / 0.07482 / 19）；SY 三项更高但 fail30 5→3。逐帧配对 fail30 LB 救回 16 / 新增 17 / 持续 34，SL 5 / 13 / 14，SY 2 / 0 / 3。CoarseAux 相对 H：SL `E_q*` 3.232716° vs 3.261023°、`E_t*`/`E_pose*` 略低，但 fail30 19→23；LB `E_q*` 2.798608° vs 2.739549°、`E_t*`/`E_pose*` 更高，fail30 50→49；SY 三项更高、fail30 5→4。逐帧配对 fail30 LB 救回 19 / 新增 18 / 持续 31，SL 6 / 10 / 13，SY 1 / 0 / 4。不能把 CoarseAux 的 SL 均值点估计写成跨域共同收益。两臂 `cost.json` 均测得 latency（synthetic 最后写入）；H seed 2025 latency `missing`，不能算相对 H 的时延增幅。训练峰值显存 `missing`。两臂 `experiments/<EXP>/config.yaml` 缺失。墙钟/ms/batch 只记录训练效率，不作方法结果。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于物体坐标系方向目标或辅助 σ=4 热图。HIL 为开发域。单 seed `negative` / `mixed`，不正式关闭。
0r. **MiDGeom-SurfaceMean / MiDGeom-SurfaceRobust 边界**：仅 seed 2025。SurfaceMean 相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 2.761484° / 0.01690 / 0.06510 / 60 vs 2.739549° / 0.01530 / 0.06312 / 50；SL 3.428295° / 0.02044 / 0.08028 / 28 vs 3.261023° / 0.01791 / 0.07482 / 19）；SY 三项更低且 fail30 5→3，不能把合成改善写成跨域收益。逐帧配对 fail30 LB 救回 17 / 新增 27 / 持续 33，SL 5 / 14 / 14，SY 3 / 1 / 2。SurfaceRobust 相对 H：LB 全指标更差（2.773205° / 0.01719 / 0.06559 / 56）；SL `E_q*` 3.232663° vs 3.261023°、`E_pose*` 0.07464 vs 0.07482 略低，但 `E_t*` 0.01822 vs 0.01791 更高、fail30 19→25；SY 三项略低、fail30 5→5。逐帧配对 fail30 LB 救回 15 / 新增 21 / 持续 35，SL 3 / 9 / 16，SY 1 / 1 / 4。不能把 SurfaceRobust 的 SL `E_q*` 点估计写成跨域共同收益。配对 bootstrap 两臂两真实域 `E_q*` CI 均含 0。latency 取自 console Inference cost（synthetic 最后一次）；H seed 2025 latency `missing`，不能算相对 H 的时延增幅。训练峰值显存 `missing`。训练期 four-view 扩展改变预算，无 equal-cost 对照，不能把差值单独归因于 mean / robust 表面配对。HIL 为开发域。单 seed `negative` / `mixed`，不正式关闭。
0s. **MiDGeom-LayerDecay / MiDGeom-BackboneLR 边界**：仅 seed 2025。LayerDecay 相对直接对照 H：SL/SY 全指标点估计更好（SL `E_q*` 2.975822° vs 3.261023°、fail30 19→17；SY 0.546850° vs 0.596417°、fail30 5→4），但 LB 全指标更差（2.846400° / 0.01700 / 0.06667 / 55 vs 2.739549° / 0.01530 / 0.06312 / 50），不能写成跨域共同收益。逐帧配对 fail30 LB 救回 19 / 新增 24 / 持续 31，SL 8 / 6 / 11，SY 2 / 1 / 3。BackboneLR 相对 H：LB 全指标更差（2.877305° / 0.01855 / 0.06877 / 61）；SL `E_q*` 3.200961° vs 3.261023°、`E_t*`/`E_pose*` 略低，但 fail30 19→22；SY `E_q*` 略低、fail30 5→4，但 `E_t*`/`E_pose*` 略高。逐帧配对 fail30 LB 救回 18 / 新增 29 / 持续 32，SL 9 / 12 / 10，SY 1 / 0 / 4。相对 BackboneLR，LayerDecay 三域 `E_q*` 点估计更低，仍不能把 LayerDecay 的 SL 改善单独归因于层衰减，因为 LB 相对 H 退化，且未做配对 bootstrap。两臂 `cost.json` 测得 latency（synthetic 最后写入）；H seed 2025 latency `missing`，不能算相对 H 的时延增幅。训练峰值显存 `missing`。两臂均在 epoch 8 后续训。HIL 为开发域。单 seed `mixed`，不正式关闭。
0t. **MiDGeom-LayerDecay95 / LayerDecay95-RandConv75 边界**：仅 seed 2025。LayerDecay95 相对 H：LB `E_q*` 2.721564° vs 2.739549°、fail30 50→50，但 SL `E_q*` 3.295001° vs 3.261023°、fail30 19→20；SY `E_q*` 更好但 fail30 5→6。相对 LayerDecay 0.90，LB 退化收窄，但未保留 SL/SY 收益。组合臂相对 H：两真实域 `E_q*`/`E_t*`/`E_pose*` 点估计更好（LB 2.502141° / 0.01492 / 0.05859 / 35；SL 3.078765° / 0.01609 / 0.06982 / 19），SY 全指标更好；SL fail30 持平 19。不能写成已确认的跨域共同收益。单 seed，未做配对 bootstrap。HIL 为开发域。不正式关闭。
0u. **MiDGeom-LayerDecay95-RandConv75-BetaMix 边界**：仅 seed 2025。相对直接 parent LayerDecay95-RandConv75，两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 2.600694° / 0.01479 / 0.06018 / 49 vs 2.502141° / 0.01492 / 0.05859 / 35；SL 3.354670° / 0.01805 / 0.07660 / 25 vs 3.078765° / 0.01609 / 0.06982 / 19）；LB `E_t*` 0.01492→0.01479 略低。逐帧配对 fail30 LB 救回 10 / 新增 24 / 持续 25，SL 8 / 14 / 11，SY 0 / 2 / 3。SY `E_q*` 0.582530° vs 0.584389° 略低但 fail30 3→5。相对 H，LB `E_q*` 更低、SL `E_q*`/fail30 更差。不能把合成均值微降写成跨域收益。`cost.json` 测得 latency（synthetic 最后写入）；训练峰值显存 `missing`。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于 Beta(2,2) 混合系数。HIL 为开发域。单 seed `negative`，不正式关闭。
0v. **MiDGeom-LayerDecay925-RandConv75 边界**：仅 seed 2025。相对直接 parent LayerDecay95-RandConv75，两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 2.581863° / 0.01548 / 0.06055 / 40 vs 2.502141° / 0.01492 / 0.05859 / 35；SL 3.298344° / 0.01763 / 0.07520 / 21 vs 3.078765° / 0.01609 / 0.06982 / 19）。逐帧配对 fail30 LB 救回 12 / 新增 17 / 持续 23，SL 9 / 11 / 10，SY 0 / 1 / 3。SY `E_q*` 0.576960° vs 0.584389° 略低但 fail30 3→4；合成均值变化只作诊断。相对 H，LB `E_q*` 更低、SL `E_q*`/fail30 更差。`cost.json` 测得 latency（synthetic 最后写入）；训练峰值显存 `missing`。更强衰减同时改变层间 LR 分布与骨干均值 LR；epoch-30 drift 仅观察。无配对 bootstrap / 多 seed / 消融，差值不作浅层特征保护的单独归因。HIL 为开发域。单 seed `negative`，不正式关闭。
0w. **MiDGeom-ExposureAllocation 边界**：仅 seed 2025。相对直接 parent LayerDecay95-RandConv75，两真实域 `E_q*`/`E_pose*`/fail30 均更差、`E_t*` 均更好（LB 2.550065° / 0.01440 / 0.05891 / 42 vs 2.502141° / 0.01492 / 0.05859 / 35；SL 3.219812° / 0.01582 / 0.07202 / 20 vs 3.078765° / 0.01609 / 0.06982 / 19）。逐帧配对 fail30 LB 救回 14 / 新增 21 / 持续 21，SL 8 / 9 / 11，SY 0 / 1 / 3。SY `E_q*` 0.582647° vs 0.584389° 略低但 fail30 3→4；合成均值变化只作诊断。相对 H，LB `E_q*`/fail30 更好，SL `E_q*` 更好但 fail30 19→20。不能把两真实域 `E_t*` 下降写成跨域主终点改善。`cost.json` 测得 latency（synthetic 最后写入）；训练峰值显存 `missing`。30 epoch 分配计数守恒，只说明实现按设计改写触发位置。epoch 25 后续训，续训段增强计数与 epoch 1–5 相同。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于 subset_swap。HIL 为开发域。单 seed `negative`，不正式关闭。
0x. **MiDGeom-SurfaceReflectance 边界**：仅 seed 2025。相对直接 parent LayerDecay95-RandConv75，两真实域与 Synthetic 的 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 2.600192° / 0.01596 / 0.06134 / 46 vs 2.502141° / 0.01492 / 0.05859 / 35；SL 3.464321° / 0.01693 / 0.07739 / 24 vs 3.078765° / 0.01609 / 0.06982 / 19；SY 0.592362° / 0.00393 / 0.01426 / 5 vs 0.584389° / 0.00392 / 0.01412 / 3）。逐帧配对 fail30 LB 救回 16 / 新增 27 / 持续 19，SL 7 / 12 / 12，SY 0 / 2 / 3。相对 H，LB `E_q*`/fail30 更好，SL `E_q*`/fail30 更差。不能把相对 H 的 Lightbox 点估计写成跨域共同收益。`cost.json` 测得 latency（synthetic 最后写入）；训练峰值显存 `missing`。epoch 23 后续训；epoch 24–25 增强计数与 epoch 1–2 相同，epoch 26–30 与 epoch 3–5 不同。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于 highlight microsurface residual。HIL 为开发域。单 seed `negative`，不正式关闭。
1. **HIL 不是盲测**：Lightbox / Sunlamp 已被用于探针与 D2-B 触发确认，任何 HIL-informed 选择均属 target-domain development；HIL labels/images/statistics 从未进入训练。
2. **GT RoI 不是全图评测**：`E_t*` 由 EPnP 从定位点解出，不是 crop 常数，但不是独立 full-image translation 指标；全图平移只在 Protocol C 评价。
3. **均值由尾部撑起**：不能用去掉失败帧的方式倒推目标；`fail30` 是预登记严重失效事件。
4. **单 seed 探索 vs 多 seed 确认**：方法探索用 seed 2025 判方向；正式确认才统一多 seed；`ddof=1` 用于新统计，旧表 `ddof=0` 在对比前需重算。
5. **SHIRT 仍 sealed**：方法冻结前不推理；其结果仅支持 same-target trajectory transfer。
6. **当前未做**：Protocol B / C、expanded solver、SHIRT 外部评测、SPEED-UE-Cube 第二目标、D2-A 多 seed、方法锁定后正式多 seed 确认（按协议统一）。

## 待用户确认

- 2026-12-19 新增 Stage 4 模型候选 v1.9 `midgeom_fixed` / `midgeom_camera`（三维几何感知中间层深监督，Block 10 44 通道训练专用辅助头；A=fixed 同容量对照，B=camera 核心候选）已完成代码、两份配置与 25 项工程验证；**已按用户确认于 2026-12-19 01:33 启动 A/B 训练**（GPU 0/1，EXP_NAME 后缀 `..._v1.9_midgeom_fixed_261219_seed2025` / `..._v1.9_midgeom_camera_261219_seed2025`）；A/B 三域测试已完成，结果见 current-state 对比表与 `experiments/baseline_s/zznet-S_baseline_v1.9_midgeom_{fixed,camera}_261219_seed2025/`。方案见 `06_Hypotheses/middle-geometry-supervision.md`。
- `zznet_v2`（MidGeom-B）已更新为当前方法线配方；是否正式锁定为最终方法、进入 Stage 5，或继续 Stage 4 迭代 / 切换主假设，待用户确认；
- 2026-12-20 MiDGeom-C / MiDGeom-D seed 2025 已训练完成并完成三域测试（见上节）：Sunlamp 均值改善、Lightbox 退化且 F30 变差；是否补 seed 2026/2027 确认或暂停待用户确认。
- 2026-12-20 MiDGeom-F / MiDGeom-G seed 2025 已完成训练（15:21 启动，F 21:50 / G 22:01 完成）与三域全量测试（22:01–22:21）：F 仅 LB `E_q*` −0.023°、G 仅 SL `E_q*` −0.027°，两者 `fail30` 与另一域均未优于 parent B；是否补 seed 2026/2027、做消融或暂停待用户确认。设计/验证见 `src/tools/diagnostics/verify_midgeom_fg.py`（20/20，`results/diagnostics/midgeom_fg_verify/summary.json`）与 `06_Hypotheses/middle-geometry-supervision.md` §11。
- 2026-12-21 MiDGeom-H / MiDGeom-I seed 2025 已完成训练与三域测试：H 三域 E_q* 均优于同容量最深对照 I。H 已补齐 seed 2026/2027（08:08 启动，14:45 / 14:53 完成，14:54–15:06 三域测试）：Sunlamp 三 seed 均优于同 seed B（均值 3.299° vs 3.403°，fail30 64 vs 74），Lightbox 仅 seed 2026 的 E_q* 改善、三 seed 均值 2.759° vs 2.744° 且 fail30 154 vs 144。是否做 paired bootstrap、补 I 的多 seed、继续多深度方向或锁定待用户确认。
- 2026-12-22 MiDGeom-O seed 2025 已完成训练（01:28 启动、07:41 完成，6.13 h）与三域全量测试（07:41–07:55）：相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化（LB 2.9917° vs 2.7395°、fail30 58 vs 50；SL 3.4752° vs 3.2610°、23 vs 19），仅 synthetic 略好（0.5916° vs 0.5964°、fail30 3 vs 5）；负结果，单 seed 探索，不自动关闭方向；是否补 seed、做尺度匹配对照或暂停待用户确认。
- 2026-12-21/22 MiDGeom-M / MiDGeom-N seed 2025 已完成训练（M 17:08 启动、23:13 完成；N 17:08 启动、23:58 完成）与三域全量测试（23:58–00:11）：两者相对直接对照 H 三域 E_q* 均退化、两真实域 E_pose*/fail30 更差；N 的梯度冲突仅第 1 epoch 出现（block12 18.0%），第 2–30 epoch 全为 0。是否补 M/N 其他 seed、做 M+N 组合、暂停该方向或锁定待用户确认；本轮不自动补 seed、不运行 M+N 组合、不关闭方向。
- 2026-12-22 dense P（`zznet-S_baseline_v3_dense_p_261222_seed2025`，seed 2025）训练与三域全量测试完成：`E_q*` 7.7210°/10.7312°/4.6958°、fail30 4.228%/6.091%/2.726%，coverage 0.99733/0.99498/0.99408；相对同 seed H 三域均大幅退化，状态 `negative`。是否暂停/正式关闭该方向、或仅保留为失败基线待用户确认；本轮不补 seed、不补 Probe/子集测试、不改求解器复跑。
- 2026-12-22 pair-R（`zznet-S_baseline_v3_pair_r_261222_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.684621° / 3.352699°、`E_pose*` 0.06267 / 0.07564、fail30 51 / 24，reject 0。相对同 seed D2-B 两真实域 `E_q*`/`E_pose*` 更低，SL fail30 23→24。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否补机制诊断、消融或后续 seed 待用户确认。
- 2026-12-22 Joint-Q（`zznet-S_baseline_v3_joint_q_261222_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.785671° / 3.558317°、`E_pose*` 0.06574 / 0.08064、fail30 56 / 24，reject 0。相对同 seed D2-B，LB `E_q*` 更低但 fail30 52→56，SL `E_q*`/`E_pose*`/fail30 均更差。单 seed 探索，状态 `negative`，不自动补 seed、不做消融、不锁定、不关闭。是否补独立点间隔对照、机制诊断或后续 seed 待用户确认。
- 2026-12-23 pair-S（`zznet-S_baseline_v3_pair_s_261222_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.989655° / 3.482785°、`E_pose*` 0.06934 / 0.07983、fail30 68 / 26，reject 0。相对直接 parent pair-R 两真实域全指标退化，状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-23 pair-T（`zznet-S_baseline_v3_pair_t_261222_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.909193° / 3.505546°、`E_pose*` 0.06809 / 0.08065、fail30 62 / 30，reject 0。相对直接 parent pair-R 两真实域全指标退化；相对同 seed H 三域 `E_q*` 均更高。状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-23 Pair-Split（`zznet-S_baseline_v3_pair_split_261223_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.868655° / 3.744501°、`E_pose*` 0.06660 / 0.08219、fail30 57 / 28，reject 0。相对直接对照 Pair-R 两真实域 `E_q*`/`E_pose*` 均更高，状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-23 Pair-Affine（`zznet-S_baseline_v3_pair_affine_261223_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 3.003167° / 3.361731°、`E_pose*` 0.07024 / 0.07628、fail30 65 / 19，reject 0。相对直接对照 Pair-R 两真实域 `E_q*`/`E_pose*` 均更高；仅 SL fail30 24→19 且 SL `E_q*` 几乎不变。状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-24 MiDGeom-Edge（`zznet-S_baseline_v2_midgeom_edge_261223_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.873176° / 3.433747°、`E_pose*` 0.06701 / 0.07796、fail30 55 / 24，reject 0。相对直接对照 H 两真实域 `E_q*`/`E_pose*` 均更高，状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-24 MiDGeom-PairResidual（`zznet-S_baseline_v2_midgeom_pair_residual_261223_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.763739° / 3.496120°、`E_pose*` 0.06594 / 0.08130、fail30 50 / 24，reject 0。相对直接对照 H 两真实域 `E_q*`/`E_pose*` 均更高，状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-24 MiDGeom-PairGeometry（`zznet-S_baseline_v2_midgeom_pair_geometry_261224_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.759057° / 3.439015°、`E_pose*` 0.06903 / 0.07739、fail30 52 / 25，reject 0。相对直接对照 H 两真实域 `E_q*`/`E_pose*`/fail30 均更高，仅 SL `E_t*` 略低，状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-24 Pair-PairGeometry（`zznet-S_baseline_v3_pair_pair_geometry_261224_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.674912° / 3.512679°、`E_pose*` 0.06340 / 0.07969、fail30 40 / 27，reject 0。相对直接对照 Pair-T，LB 全指标更好，SL `E_q*` 略高但 `E_t*`/`E_pose*`/fail30 更好；相对 Pair-R / H，LB `E_q*` 与 fail30 更好、SL 退化。状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-25 MiDGeom-RotationProjection（`zznet-S_baseline_v2_midgeom_rotation_projection_261224_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.769201° / 3.239164°、`E_pose*` 0.06444 / 0.07821、fail30 48 / 20，reject 0。相对直接对照 H，SL `E_q*` 略低，但 SL `E_t*`/`E_pose*`/fail30 更差，LB `E_q*`/`E_t*`/`E_pose*` 更差、fail30 50→48。状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-25 Pair-Direction（`zznet-S_baseline_v3_pair_direction_261224_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 3.017968° / 3.601000°、`E_pose*` 0.07130 / 0.08232、fail30 67 / 28，reject 0。相对直接对照 Pair-R 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差，状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-26 Pair-Midpoint（`zznet-S_baseline_v3_pair_midpoint_261225_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.966231° / 3.565984°、`E_pose*` 0.07186 / 0.07973、fail30 69 / 24，reject 0。相对直接对照 Pair-R 两真实域 `E_q*`/`E_t*`/`E_pose*` 均更差、LB fail30 51→69，仅 Synthetic `E_q*` 略好（0.597300→0.587458°）；相对 Pair-Transport 两真实域 `E_q*` 也更差。状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-26 Pair-Complement（`zznet-S_baseline_v3_pair_complement_261225_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.805227° / 3.367131°、`E_pose*` 0.06522 / 0.07696、fail30 54 / 26，reject 0。相对直接对照 Pair-Transport，LB `E_q*` +0.099836°、`E_t*`/`E_pose*` 略好、fail30 54→54；SL 全指标更差（fail30 23→26）；SY `E_q*` +0.023651°、fail30 5→4。相对 Pair-R 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差。状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-26 MiDGeom-Detail（`zznet-S_baseline_v2_midgeom_detail_261226_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.892398° / 3.542738°、`E_pose*` 0.06768 / 0.07967、fail30 58 / 29，reject 0。相对直接对照 H 两真实域 `E_q*`/`E_pose*`/fail30 与 LB `E_t*` 均退化（SL `E_t*` 略低），状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-26 MiDGeom-CADFeedback（`zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.900746° / 3.113557°、`E_pose*` 0.06854 / 0.07315、fail30 61 / 19，reject 0。相对直接对照 H，Sunlamp `E_q*` −0.147466°、`E_pose*` 0.07482→0.07315、fail30 19→19 持平但 `E_t*` 略高；Lightbox 全指标退化、Synthetic `E_q*` 更高；状态 `mixed`。相对同 seed MidGeom-B，LB `E_q*` +0.177469° 且 fail30 52→61，SL `E_q*` −0.370316°。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-27 MiDGeom-CADReadout（`zznet-S_baseline_v2_midgeom_cad_readout_261226_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 3.096992° / 3.554533°、`E_pose*` 0.07305 / 0.08033、fail30 69 / 28，reject 0。相对直接对照 H 三域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差，状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-27 MiDGeom-FourierMix（`zznet-S_baseline_v2_midgeom_fourier_mix_261226_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 3.030078° / 3.485128°、`E_pose*` 0.07257 / 0.07800、fail30 66 / 25，reject 0。相对直接对照 `zznet_v2`（MidGeom-B），Lightbox 全指标退化、Synthetic 更差（`E_q*` 0.636878° vs 0.585053°、fail30 8 vs 4），Sunlamp 基本持平（`E_q*` +0.001255°，`E_t*`/`E_pose*`/fail30 微幅改善）；状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-27 MiDGeom-CADVoting（`zznet-S_baseline_v2_midgeom_cad_voting_261227_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.928868° / 3.292217°、`E_t*` 0.01599 / 0.01802、`E_pose*` 0.06711 / 0.07548、fail30 58 / 21，SY 0.610675° / fail30 4，reject 0。相对直接 parent CADFeedback（2.900746° / 3.113557°、fail30 61 / 19），LB `E_q*` 略高但 `E_t*`/`E_pose*`/fail30 更低，SL 多数退化，SY 基本持平且 fail30 5→4；相对 H 两真实域全指标退化；状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-27 MiDGeom-CADDecoupled（`zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.761537° / 3.383277°、`E_t*` 0.01766 / 0.01852、`E_pose*` 0.06586 / 0.07757、fail30 49 / 25，SY 0.618590° / fail30 4，reject 0。相对直接 parent CADFeedback，Lightbox 全指标改善（`E_q*` −0.139209°、fail30 61→49），Sunlamp 多数退化（`E_q*` +0.269720°、fail30 19→25），Synthetic `E_q*` 略高且 fail30 5→4；相对 H 两真实域 `E_q*`/`E_t*`/`E_pose*` 均更高、仅 LB/SY fail30 略低；状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-27 MiDGeom-RotationCompetition（`zznet-S_baseline_v2_midgeom_rotation_competition_261227_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.999053° / 3.494621°、`E_t*` 0.01734 / 0.02281、`E_pose*` 0.06968 / 0.08380、fail30 64 / 26，SY 0.617380° / fail30 6，reject 0。相对直接对照 H 三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 均更多，状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-27 MiDGeom-CrossMatch（`zznet-S_baseline_v2_midgeom_cross_match_261227_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.909660° / 3.425466°、`E_t*` 0.01765 / 0.02106、`E_pose*` 0.06843 / 0.08085、fail30 63 / 23，SY 0.607445° / fail30 5，reject 0。相对直接对照 H 三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 LB/SL 更多（SY 持平 5→5），状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-28 MiDGeom-RandConv25（`zznet-S_baseline_v2_midgeom_randconv25_261227_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.933358° / 3.665702°、`E_t*` 0.01909 / 0.02012、`E_pose*` 0.07028 / 0.08410、fail30 57 / 30，SY 0.595282° / fail30 4，reject 0。相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-28 MiDGeom-RandConv75（`zznet-S_baseline_v2_midgeom_randconv75_261227_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.728207° / 3.347655°、`E_t*` 0.01564 / 0.01749、`E_pose*` 0.06326 / 0.07591、fail30 47 / 22，SY 0.638672° / fail30 6，reject 0。相对直接对照 H 仅 LB `E_q*`/fail30 点估计略好、SL 混合（仅 `E_t*` 略低）、SY 退化，未显示跨域共同收益，状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-30 MiDGeom-ZeroMoment（`zznet-S_baseline_v2_midgeom_zero_moment_261229_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.855011° / 3.388987°、`E_t*` 0.01692 / 0.01884、`E_pose*` 0.06675 / 0.07799、fail30 62 / 24，SY 0.618534° / fail30 6，reject 0。相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-30 MiDGeom-CADPartial（`zznet-S_baseline_v2_midgeom_cad_partial_261229_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.883903° / 3.407791°、`E_t*` 0.01552 / 0.01865、`E_pose*` 0.06586 / 0.07813、fail30 54 / 26，SY 0.614831° / fail30 4，reject 0。相对直接 parent CADFeedback，Lightbox 全指标改善（`E_q*` −0.016843°、fail30 61→54），Sunlamp 多数退化（`E_q*` +0.294234°、fail30 19→26，仅 `E_t*` 略低）；相对 H 两真实域 `E_q*`/`E_pose*`/fail30 均更高。状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-31 MiDGeom-BodyRotation（`zznet-S_baseline_v2.2_midgeom_body_rotation_261230_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.817811° / 3.748853°、`E_t*` 0.01643 / 0.01848、`E_pose*` 0.06561 / 0.08391、fail30 51 / 27，SY 0.617201° / fail30 3，reject 0。相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-31 MiDGeom-CoarseAux（`zznet-S_baseline_v2.2_midgeom_coarse_aux_261230_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.798608° / 3.232716°、`E_t*` 0.01697 / 0.01741、`E_pose*` 0.06581 / 0.07383、fail30 49 / 23，SY 0.634746° / fail30 4，reject 0。相对直接对照 H，Sunlamp `E_q*`/`E_t*`/`E_pose*` 点估计更好但 fail30 19→23；Lightbox `E_q*`/`E_t*`/`E_pose*` 更高、fail30 50→49；Synthetic 三项更高、fail30 5→4。状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-31 MiDGeom-H Counterfactual Crop 诊断已完成：情形 A，不建议立即进入训练侧裁剪干预。是否继续该机制方向待用户确认。证据：`results/diagnostics/midgeom_counterfactual_crop_261231/`。
- 2026-12-31 / 2027-01-01 MiDGeom-SurfaceMean（`zznet-S_baseline_v2.2_midgeom_surface_mean_261231_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.761484° / 3.428295°、`E_t*` 0.01690 / 0.02044、`E_pose*` 0.06510 / 0.08028、fail30 60 / 28，SY 0.577898° / fail30 3，reject 0。相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2026-12-31 / 2027-01-01 MiDGeom-SurfaceRobust（`zznet-S_baseline_v2.2_midgeom_surface_robust_261231_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.773205° / 3.232663°、`E_t*` 0.01719 / 0.01822、`E_pose*` 0.06559 / 0.07464、fail30 56 / 25，SY 0.587132° / fail30 5，reject 0。相对直接对照 H，Lightbox 全指标退化；Sunlamp `E_q*`/`E_pose*` 点估计略好但 `E_t*` 更高、fail30 19→25。状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2027-01-01 MiDGeom-LayerDecay（`zznet-S_baseline_v2.2_midgeom_layer_decay_270101_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.846400° / 2.975822°、`E_t*` 0.01700 / 0.01704、`E_pose*` 0.06667 / 0.06898、fail30 55 / 17，SY 0.546850° / fail30 4，reject 0。相对直接对照 H，Sunlamp/Synthetic 全指标点估计更好，Lightbox 全指标退化。状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2027-01-01 MiDGeom-BackboneLR（`zznet-S_baseline_v2.2_midgeom_backbone_lr_270101_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.877305° / 3.200961°、`E_t*` 0.01855 / 0.01782、`E_pose*` 0.06877 / 0.07369、fail30 61 / 22，SY 0.592357° / fail30 4，reject 0。相对直接对照 H，Lightbox 全指标退化；Sunlamp `E_q*`/`E_t*`/`E_pose*` 点估计略好但 fail30 19→22。状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2027-01-01 MiDGeom-LayerDecay95（`zznet-S_baseline_v2.2_midgeom_layer_decay95_270101_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.721564° / 3.295001°、`E_t*` 0.01560 / 0.01636、`E_pose*` 0.06310 / 0.07387、fail30 50 / 20，SY 0.566957° / fail30 6，reject 0。相对直接对照 H，Lightbox `E_q*` 略低、Sunlamp `E_q*` 略高。状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2027-01-01 MiDGeom-LayerDecay95-RandConv75（`zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_270101_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.502141° / 3.078765°、`E_t*` 0.01492 / 0.01609、`E_pose*` 0.05859 / 0.06982、fail30 35 / 19，SY 0.584389° / fail30 3，reject 0。相对直接对照 H，两真实域 `E_q*`/`E_t*`/`E_pose*` 点估计均更好，SL fail30 持平。状态 `mixed`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否继续该方向待用户确认。
- 2027-01-02 MiDGeom-LayerDecay95-RandConv75-BetaMix（`zznet-S_baseline_v2.2_midgeom_layer_decay95_randconv75_betamix_270101_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.600694° / 3.354670°、`E_t*` 0.01479 / 0.01805、`E_pose*` 0.06018 / 0.07660、fail30 49 / 25，SY 0.582530° / fail30 5，reject 0。相对直接 parent LayerDecay95-RandConv75，两真实域 `E_q*` 与 fail30 四项均退化。状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2027-01-02 MiDGeom-LayerDecay925-RandConv75（`zznet-S_baseline_v2.2_midgeom_layer_decay925_randconv75_270101_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.581863° / 3.298344°、`E_t*` 0.01548 / 0.01763、`E_pose*` 0.06055 / 0.07520、fail30 40 / 21，SY 0.576960° / fail30 4，reject 0。相对直接 parent LayerDecay95-RandConv75，两真实域 `E_q*` 与 fail30 四项均退化。状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2027-01-02 MiDGeom-ExposureAllocation（`zznet-S_baseline_v2.2_midgeom_exposure_allocation_270102_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.550065° / 3.219812°、`E_t*` 0.01440 / 0.01582、`E_pose*` 0.05891 / 0.07202、fail30 42 / 20，SY 0.582647° / fail30 4，reject 0。相对直接 parent LayerDecay95-RandConv75，两真实域 `E_q*` 与 fail30 均退化，`E_t*` 更好、`E_pose*` 更差。状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 2027-01-02 MiDGeom-SurfaceReflectance（`zznet-S_baseline_v2.2_midgeom_surface_reflectance_270102_seed2025`，seed 2025）训练与三域全量测试完成：LB/SL `E_q*` 2.600192° / 3.464321°、`E_t*` 0.01596 / 0.01693、`E_pose*` 0.06134 / 0.07739、fail30 46 / 24，SY 0.592362° / fail30 5，reject 0。相对直接 parent LayerDecay95-RandConv75，两真实域与 Synthetic 的 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化。状态 `negative`。单 seed 探索，不自动补 seed、不做消融、不锁定、不关闭。是否暂停该方向待用户确认。
- 若锁定，是否按协议进入 Stage 5（主表、ablation、efficiency、rescued/new failure、hard cases、negative results）；
- 是否正式关闭/重开某些 `negative` / `paused` 方向（C1/C2、N2、N3、K1、attw、FG_LOCK、keypoints 路线等）；
- Stage 6（Protocol B/C、SHIRT、第二目标）与论文投稿路线选择。

## 相关文件

- 完整审查快照（2026-12-18）：[10_Archive/review-zznet-S_261218.md](../10_Archive/review-zznet-S_261218.md)
- 实验记录：[05_Experiments/baseline-s.md](../05_Experiments/baseline-s.md)、[05_Experiments/experiment-catalog.md](../05_Experiments/experiment-catalog.md)
- 方向状态：[07_Decisions/closed-directions.md](../07_Decisions/closed-directions.md)
- 证据边界：[08_Protocol/evidence-boundaries.md](../08_Protocol/evidence-boundaries.md)
- 尚缺证据：[09_Paper/missing-evidence.md](../09_Paper/missing-evidence.md)
