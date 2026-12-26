# zznet-S_baseline_v2_midgeom_fourier_mix_261226_seed2025

- 结论：相对直接对照 `zznet_v2`（MidGeom-B）同 seed，Lightbox 全指标退化（`E_q*` 3.030078° vs 2.723277°，fail30 66 vs 52），Sunlamp 基本持平（`E_q*` +0.001255°；`E_t*` 0.01761→0.01717、`E_pose*` 0.07842→0.07800、fail30 26→25 微幅改善），Synthetic `E_q*` 0.636878° vs 0.585053°、fail30 8 vs 4；状态 `negative`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-fourier-mix.yaml`（`zznet_v2` + 训练期 Fourier Amplitude Mix，抽帧概率 0.5，λ∈[0,0.5]；推理路径、结构与损失不变）
- 日期：2026-12-26 18:55:25–2026-12-27 01:34:54 训练 rc=0；01:35–01:47 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_fourier_mix_261226_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144（与 `zznet_v2` 相同）；训练 Params 23,780,535（训练专用 1,055,532）；latency 4.370 ms median / 4.457 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.030078 | 0.01968 | 0.07257 | 0.979% (66) | 0 | 6740 |
| sunlamp | 3.485128 | 0.01717 | 0.07800 | 0.896% (25) | 0 | 2791 |
| synthetic | 0.636878 | 0.00426 | 0.01537 | 0.067% (8) | 0 | 11994 |

## 结论

- 相对 MidGeom-B：LB `E_q*` +0.306801°、SL +0.001255°、SY +0.051825°；fail30 LB 52→66、SL 26→25、SY 4→8。相对同 seed D2-B：LB +0.147874°、SL +0.044052°、SY +0.014242°。相对同 seed H：LB +0.290529°、SL +0.223255°、SY +0.040461°。相对 README 第一阶段：本 seed 点估计 LB 三项未达线、SL 三项点估计达线；进阶目标两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_fourier_mix_261226_seed2025/`。
