# zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025

- 结论：相对直接对照 MiDGeom-H 同 seed，Sunlamp `E_q*` −0.147466°、`E_pose*` 0.07482→0.07315、fail30 19→19 持平（`E_t*` 略高），Lightbox 全指标更差（`E_q*` +0.161197°、`E_pose*` 0.06312→0.06854、fail30 50→61），Synthetic `E_q*` +0.014479°；状态 `mixed`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-cad-feedback.yaml`（MiDGeom-H + Backbone 内部 CAD 几何反馈 `CAD_FEEDBACK.ENABLE`，Block 8→9；推理保留反馈分支并计入成本）
- 日期：2026-12-26 10:55:18–17:41:41 训练 rc=0；17:42:11–17:53:51 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,780,740 / FLOPs 48,096,119,910（较 H +55,737 / +25,969,766）；训练 Params 23,983,728（训练专用 1,202,988）；latency 5.620 ms median / 6.688 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.900746 | 0.01792 | 0.06854 | 0.9050% (61) | 0 | 6740 |
| sunlamp | 3.113557 | 0.01881 | 0.07315 | 0.6808% (19) | 0 | 2791 |
| synthetic | 0.610896 | 0.00402 | 0.01468 | 0.0417% (5) | 0 | 11994 |

## 结论

- 相对 H：LB `E_t*` 0.01530→0.01792、SL 0.01791→0.01881；SY `E_pose*` 0.01434→0.01468、fail30 5→5。相对同 seed MidGeom-B：LB `E_q*` +0.177469° 且 fail30 52→61，SL `E_q*` −0.370316°；相对同 seed D2-B：SL `E_q*` −0.327519°、LB +0.018542°。相对 README 第一阶段 LB 三项未达线、SL 三项点估计达线；进阶目标 LB 均未达，SL `E_q*` 未达 3.00°（`E_pose*`/fail30 点估计达线）。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025/`。
