---
id: KB-10-HIST-TODO-zznet-S-stage4-structure-261216
title: "阶段 4 · N2-A 多深度残差融合结项记录（2026-12-16）"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/TODO-zznet-S-stage4-structure_261216.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

# 阶段 4 · N2-A 多深度残差融合结项记录（2026-12-16）

2026-12-16 登记、同日训练并测完归档。假设：在冻结热图头上以零初始化标量残差把 Block 4/8 特征并入 112/56 两级，可补充中间层局部线索。当前方法线仍为 `zznet_v1.1`。记录以 `experiments/baseline_s/zznet-S_baseline_v1.4_n2a_mdfuse_261216_seed2025/{metrics.csv,notes.md}` 与 `results/tables/baseline_s/<EXP>/<domain>/mean_performance.txt` 为准；协议 A + 标准解算，单模型 seed 2025，第 30 轮 `model_final`。

## 1 · 配置与成本

- 配置：`configs/active/zznet-S-n2a-mdfuse.yaml`；相对 v1.1 唯一主变量：`MODE research` + `MODEL.HEAD.HEATMAP_FUSE mdfuse` + `MODEL.BACKBONE.OUT_INDICES [3, 7]`；Block 4/8 经 1×1 384→128（无 bias，std=0.001）+ 双线性上采样 + 零初始化标量残差 α 并入 112/56 两级；最终 1×1 热图头与其余配方不变。
- 成本：Params 22,725,003 → 22,823,309（+98,306），FLOPs 48.070G → 48.224G（+0.32%），时延 `missing`（`cost.json` 未开启 latency）。

## 2 · 结果

| 域 | 指标 | v1.1 seed 2025（对照） | N2-A seed 2025 | 差值 |
| --- | --- | ---: | ---: | ---: |
| lightbox | E_q* [deg] | 2.815082 | 2.960827 | +0.145745 |
| lightbox | E_t* | 0.01527 | 0.01543 | +0.00016 |
| lightbox | E_pose* | 0.06441 | 0.06711 | +0.00270 |
| lightbox | fail30 | 50 (0.742%) | 56 (0.831%) | +6 |
| sunlamp | E_q* [deg] | 3.797974 | 3.997765 | +0.199791 |
| sunlamp | E_t* | 0.01882 | 0.02074 | +0.00192 |
| sunlamp | E_pose* | 0.08511 | 0.09051 | +0.00540 |
| sunlamp | fail30 | 29 (1.039%) | 36 (1.290%) | +7 |
| synthetic | E_q* [deg] | 0.578686 | 0.593995 | +0.015309 |
| synthetic | E_t* | 0.00389 | 0.00398 | +0.00009 |
| synthetic | E_pose* | 0.01399 | 0.01434 | +0.00035 |
| synthetic | fail30 | 3 (0.025%) | 4 (0.033%) | +1 |

- 三域 `E_q*`、`fail30`、`E_pose*` 全部变差；无任何主指标改善。
- 干净合成验证集已退化（`E_q*` +0.015°，`fail30` 3→4），固定压力集未跑；两域 HIL 为方向筛选结果，不按 HIL 选结构。

## 3 · 结论与下一步

- **N2-A 否决关闭**：预登记否决条件“干净合成验证集与固定合成压力集 `E_q*`、`fail30` 均无改善”成立（干净合成即无改善且 HIL 两域均退化）；不补 N2-C（8+12）/N2-D（4+12），不推进多 seed，不调整初始化或 α 重试。
- 方向关闭：在 v1.1 配方与冻结 ViTPose 头下，多深度零初始化残差并入未能改善定位/位姿；与历史 keypoints 线 v7_conv 等局部残差负结果一致。
- N3-A（`msfuse2`，修订版）仍为阶段 4 唯一在训结构臂；当前版本保持 `zznet_v1.1`。
