# zznet-S_baseline_v2_midgeom_detail_261226_seed2025

- 结论：相对直接对照 MiDGeom-H 同 seed，两真实域 `E_pose*` 与 fail30 更高、LB `E_q*` +0.152849°、SL +0.281715°、SY +0.034450°；状态 `negative`。单 seed，未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-detail.yaml`（MiDGeom-H + 原图高分辨率细节残差 `MODEL.HEAD.DETAIL_ENABLE`；推理保留 Detail 分支并计入成本）
- 日期：2026-12-26 10:55:42–17:37:17 训练 rc=0；17:37:29–17:50:38 三域全量测试 rc=0
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_detail_261226_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,736,107 / FLOPs 48,358,361,088（较 H +11,104 / +288,210,944）；训练 Params 23,939,095（训练专用 1,202,988）；latency 4.942 ms median / 5.684 ms P95（batch 1，1500 frames，`cost.json`，synthetic 最后写入）；训练峰值显存 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.892398 | 0.01720 | 0.06768 | 0.8605% (58) | 0 | 6740 |
| sunlamp | 3.542738 | 0.01784 | 0.07967 | 1.0391% (29) | 0 | 2791 |
| synthetic | 0.630867 | 0.00421 | 0.01522 | 0.0334% (4) | 0 | 11994 |

## 结论

- 相对 H：LB `E_pose*` 0.06312→0.06768、fail30 50→58，SL 0.07482→0.07967、19→29；LB `E_t*` 0.01530→0.01720，SL `E_t*` 0.01791→0.01784 略低；SY `E_pose*` 0.01434→0.01522、fail30 5→4。相对同 seed MidGeom-B / D2-B 三域 `E_q*` 均更高；相对 README 第一阶段 LB 三项未达线、SL 三项点估计达线，进阶目标两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_detail_261226_seed2025/`。
