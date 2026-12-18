---
id: KB-10-HIST-TODO-zznet-S-stage4-n3a-261217
title: "阶段 4 · N3-A 多深度金字塔融合结项记录（2026-12-17）"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/TODO-zznet-S-stage4-n3a_261217.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

# 阶段 4 · N3-A 多深度金字塔融合结项记录（2026-12-17）

2026-12-16 登记、同日修订实现、2026-12-17 测完归档。假设：用 Block 3/6/9/12 的深层残差主路径 + 浅层局部修正金字塔替换原两层反卷积头，可改善定位与尾部失效。当前方法线仍为 `zznet_v1.1`。记录以 `experiments/baseline_s/zznet-S_baseline_v1.5_n3a_msfuse_261216_seed2025/{metrics.csv,notes.md}` 与 `results/tables/baseline_s/<EXP>/<domain>/mean_performance.txt` 为准；协议 A + 标准解算，单模型 seed 2025，第 30 轮 `model_final`。

## 1 · 配置与成本

- 配置：`configs/active/zznet-S-n3a-msfuse.yaml`；相对 v1.1 唯一主变量：`MODE research` + `MODEL.HEAD.HEATMAP_FUSE msfuse2` + `MODEL.BACKBONE.OUT_INDICES [2, 5, 8]`；28/56/112 三级，Block 12 经预训练 final norm 作深层残差主路径，Block 3/6/9 原始输出经独立 LayerNorm2d 后作局部修正，深层两级上采样为 PixelShuffle，内部卷积 Xavier/Kaiming，最终 1×1 64→11 保留 ViTPose std=0.001。
- 成本：Params 22,725,003 → 21,971,467（−753,536），FLOPs 48.070G → 46.172G（−3.95%），时延 `missing`（`cost.json` 未开启 latency）。

## 2 · 结果

| 域 | 指标 | v1.1 seed 2025（对照） | N3-A seed 2025 | 差值 |
| --- | --- | ---: | ---: | ---: |
| lightbox | E_q* [deg] | 2.815082 | 3.121162 | +0.306080 |
| lightbox | E_t* | 0.01527 | 0.01806 | +0.00279 |
| lightbox | E_pose* | 0.06441 | 0.07253 | +0.00812 |
| lightbox | fail30 | 50 (0.742%) | 68 (1.009%) | +18 |
| sunlamp | E_q* [deg] | 3.797974 | 3.729590 | −0.068384 |
| sunlamp | E_t* | 0.01882 | 0.02167 | +0.00285 |
| sunlamp | E_pose* | 0.08511 | 0.08676 | +0.00165 |
| sunlamp | fail30 | 29 (1.039%) | 31 (1.111%) | +2 |
| synthetic | E_q* [deg] | 0.578686 | 0.604747 | +0.026061 |
| synthetic | E_t* | 0.00389 | 0.00396 | +0.00007 |
| synthetic | E_pose* | 0.01399 | 0.01452 | +0.00053 |
| synthetic | fail30 | 3 (0.025%) | 3 (0.025%) | 0 |

- 两域方向不一致（lightbox 明显退化，sunlamp 略好），`E_pose*` 与 `E_t*` 两域均变差；干净合成 `E_q*` +0.026°（超过 v1.1 三 seed std 0.0015），`fail30` 持平。
- 相对 v1.1 三 seed 均值（2.9423 / 3.9679 / 0.5775）：lightbox +0.179°、sunlamp −0.238°、synthetic +0.027°。

## 3 · 结论与下一步

- **N3-A 否决关闭**：预登记否决条件“干净合成验证集与固定合成压力集 `E_q*`、`fail30` 均无改善”成立（干净合成 `E_q*` 退化、`fail30` 持平）；不补 N3-B/C/D/E，不推进多 seed，不追加消融扫描。
- 方向关闭：在 v1.1 配方与 30 轮预算下，替换原热图头为多深度金字塔未带来稳定收益；与 N2-A（已否决）、历史 keypoints 线多深度/局部残差负结果一致。
- 阶段 4 结构融合方向（N2/N3）已全部测负；当前版本保持 `zznet_v1.1`，下一主假设待从诊断与监督方向另行选择。
