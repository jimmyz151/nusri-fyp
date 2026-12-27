# zznet-S_baseline_v2_midgeom_rotation_competition_261227_seed2025

- 结论：相对直接对照 MiDGeom-H seed 2025，三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 均更多：LB `E_q*` 2.999053°（+0.259504°）、`E_t*` 0.01530→0.01734、`E_pose*` 0.06312→0.06968、fail30 50→64；SL `E_q*` 3.494621°（+0.233598°）、`E_t*` 0.01791→0.02281、`E_pose*` 0.07482→0.08380、fail30 19→26；SY `E_q*` 0.596417→0.617380°、`E_pose*` 0.01434→0.01485、fail30 5→6。状态 `negative`（单 seed 探索，不宣称显著、不锁定、不正式关闭）。训练 top-1 0.971 / CE 0.207 仅说明 24 候选判别任务可学，不代表 EPnP 输出正确。当前方法线配方仍为 `zznet_v2`。
- 配置：`configs/active/zznet-S-midgeom-rotation-competition.yaml`（MiDGeom-H + `ROTATION_COMPETITION.ENABLE True`，`TEMPERATURE 0.15`、`WEIGHT 0.05`：全局池化 `x[384]`→`orient(384→9)` 有界 3×3 方向偏好 A 对 24 个固定 SO(3) 候选姿态做零标签 CE，`gate(9→128)` 零初始化乘性调制第二激活后 128 通道；无空间偏移/第二热图）
- 日期/权重/协议：2026-12-27 13:21:15–19:49:40 训练 rc=0（约 6h28m，GPU 1；19:49:40–20:03:06 三域测试 rc=0）；权重 `checkpoints/zznet-S_baseline_v2_midgeom_rotation_competition_261227_seed2025/model_final.pth.tar`（第 30 轮）；Protocol A + strict spnv3，seed 2025 单模型探索，synthetic 全量 11,994，HIL 为开发域
- 成本：推理 Params 22,729,620（backbone 21,674,496 + head 1,055,124，训练专用 1,202,988）；训练 Params 23,932,608（较 H +4,617）；FLOPs 48,070,159,360（较 H +9,216）；latency 4.707 ms median / 4.846 ms P95（batch 1，1500 frames，`cost.json`；H seed 2025 latency `missing`）；推理 peak_mem 124.96 MB；训练峰值显存 `missing`；第 30 轮训练 `hmap 2.09`、`geom_dir 2.22`、`rotation_ce 0.207`、`rotation_top1 0.971`、`rotation_gamma_abs 9.55e-3`（10% synthetic 验证切片 `heat_eR 0.47°`，监看口径）

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.999053 | 0.01734 | 0.06968 | 0.9496% (64) | 0 | 6740 |
| sunlamp | 3.494621 | 0.02281 | 0.08380 | 0.9316% (26) | 0 | 2791 |
| synthetic | 0.617380 | 0.00408 | 0.01485 | 0.0500% (6) | 0 | 11994 |

## 结论

- 同 seed H 对照：LB 2.739549°/0.01530/0.06312/50、SL 3.261023°/0.01791/0.07482/19、SY 0.596417°/0.00393/0.01434/5。逐帧配对 fail30：LB 救回 13 / 新增 27 / 持续 37，SL 5 / 12 / 14，SY 1 / 2 / 4；raw >90°/>150°：LB 30/11（H 23/12）、SL 13/6（H 7/5）、SY 2/0（H 1/0）；J6（peak/dark）：LB 0.0521/0.0463（H 0.0448/0.0421）、SL 0.0906/0.0910（H 0.0953/0.0942）、SY 0.00217/0.00200（H 0.00250/0.00250）。
- 相对 README 第一阶段目标（LB ≤2.80°/0.065/≤0.772%、SL ≤3.70°/0.085/≤1.147%）：LB 三项均未达线；SL 三项点估计达线但均差于 H。进阶目标两域均未达。证据：`results/tables/baseline_s/zznet-S_baseline_v2_midgeom_rotation_competition_261227_seed2025/`、`results/diagnostics/midgeom_rotation_competition_verify/paired_vs_h.json`。
