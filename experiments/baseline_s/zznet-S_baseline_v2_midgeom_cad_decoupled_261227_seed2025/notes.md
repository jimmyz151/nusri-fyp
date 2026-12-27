# zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025

- 结论：相对直接 parent MiDGeom-CADFeedback 同 seed，跨域方向不一致：Lightbox 全指标改善（`E_q*` 2.761537° vs 2.900746°，−0.139209°；`E_t*` 0.01792→0.01766、`E_pose*` 0.06854→0.06586、fail30 61→49）；Sunlamp 多数退化（`E_q*` 3.383277° vs 3.113557°，+0.269720°；`E_pose*` 0.07315→0.07757、fail30 19→25；仅 `E_t*` 0.01881→0.01852 略低）；Synthetic `E_q*` 0.618590°、fail30 5→4；状态 `mixed`。相对 MiDGeom-H 同 seed 两真实域 `E_q*`/`E_t*`/`E_pose*` 均更高，仅 LB/SY fail30 略低（50→49、5→4）。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-cad-decoupled.yaml`（MiDGeom-CADFeedback + `CAD_FEEDBACK.DECOUPLE_READOUT True`，训练期 `L_read` 只经 `R(F8.detach())` 监督共享读出器，原始 `R(F8)` 反馈路径全梯度；推理路径/结构/损失同 CADFeedback）
- 日期：2026-12-27 02:57:57–09:40:41 训练 rc=0（约 6h43m）；09:40–09:51 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,780,740（backbone 21,730,233 + head 1,050,507，训练专用 1,202,988）；训练 Params 23,983,728；FLOPs 48,096,119,910（与 CADFeedback 相同，较 H +55,737 / +25,969,766）；latency 5.590 ms median / 5.674 ms P95（batch 1，1500 frames，`cost.json`；parent CADFeedback 5.620 / 6.688 ms，H 与 MidGeom-B seed 2025 latency `missing`）；推理 peak_mem 124.67 MB；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.761537 | 0.01766 | 0.06586 | 0.7270% (49) | 0 | 6740 |
| sunlamp | 3.383277 | 0.01852 | 0.07757 | 0.8957% (25) | 0 | 2791 |
| synthetic | 0.618590 | 0.00416 | 0.01496 | 0.0334% (4) | 0 | 11994 |

## 结论

- 相对 MiDGeom-H：LB `E_q*` +0.021988°、`E_t*` 0.01530→0.01766、`E_pose*` 0.06312→0.06586、fail30 50→49；SL `E_q*` +0.122254°、`E_t*` 0.01791→0.01852、`E_pose*` 0.07482→0.07757、fail30 19→25；SY `E_q*` +0.022173°、fail30 5→4。相对同 seed MidGeom-B：LB +0.038260° 且 fail30 52→49，SL −0.100596° 且 fail30 26→25，SY +0.033537°；相对同 seed D2-B：LB −0.120667°、SL −0.057799°。相对 README 第一阶段：LB `E_q*` 与 fail30 点估计达线、`E_pose*` 0.06586 未达 0.065；SL 三项点估计达线；进阶目标 LB 均未达、SL `E_q*` 未达 3.00°（`E_pose*`/fail30 点估计达线）。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025/`。
