---
id: KB-09-002
title: 结果对照表与可比性说明
category: 09_Paper
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-22
audience: [human, agent]
tags: [results, comparison, SPNv3-S, D2-B, zznet_v1.1, baseline, external-anchors]
sources:
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - experiments/baseline_s/
  - results/diagnostics/d2b_confirm_261218/summary.json
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
related:
  - 03_Benchmarks/model-comparison.md
  - 05_Experiments/baseline-s.md
  - 09_Paper/contributions-and-claims.md
evidence_level: primary
---

# 结果对照表与可比性说明

> 所有本仓库数字来自 `experiments/**/metrics.csv` 与 `results/tables/...`；外部数字来自已打开论文的指定表。不同协议/scale 只作 descriptive，不 ranking。

## 1. 主表候选（Protocol A，strict spnv3，3 seeds，`model_final`）

| Arm | Params | Lightbox `E_q*` ↓ | Sunlamp `E_q*` ↓ | Lightbox `E_pose*` ↓ | Sunlamp `E_pose*` ↓ | `fail30` LB / SL ↓ | 状态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SPNv3-S paper Table 8 | 22.7M | 3.044° | 4.371° | 0.069 | 0.097 | missing | 公开参照 |
| zznet-S-baseline（3 seeds, ddof=0；ddof=1 见注） | 22.725M | 3.088 ± 0.106° | 4.062 ± 0.090° | 0.0715 ± 0.0029 | 0.0916 ± 0.0003 | 0.964% / 1.433% | frozen control |
| `zznet_v1.1`（3 seeds, ddof=1） | 22.725M | 2.9423 ± 0.1173° | 3.9679 ± 0.1719° | 0.06709 ± 0.00246 | 0.08982 ± 0.00478 | 0.816% / 1.230% | reference（逐 seed 不一致） |
| D2-B / v1.9（3 seeds, ddof=1） | 22.725M | 2.860 ± 0.043° | 3.425 ± 0.040° | 0.06666 | 0.07721 | 0.791% / 0.896% | 3-seed confirmed；pending lock |
| **`zznet_v2` / MidGeom-B**（3 seeds, ddof=1） | 22.725M | **2.7444 ± 0.0232°** | **3.4035 ± 0.0854°** | **0.06439** | 0.07800 | **0.712% / 0.884%** | 当前方法线配方（2026-12-19 更新；未正式 lock） |

注：frozen baseline 行 std 为旧口径 `ddof=0`；`ddof=1` 重算为 `E_q*` ±0.130° / ±0.110°、`E_pose*` ±0.0035 / ±0.0004，不与其余 `ddof=1` 行直接比较。补充：`zznet_v1.1` `E_t*` LB/SL = 0.01573 / 0.02057；D2-B `E_t*` = 0.01674 / 0.01743；`zznet_v2`（MidGeom-B）`E_t*` = 0.01649 / 0.01860、`E_pose*` = 0.06439 / 0.07800、synthetic `E_q*` 0.5969 ± 0.0112°。`zznet_v2` 相对 D2-B 三 seed：LB `E_q*` −0.116°（三 seed 均改善）、SL −0.021°（逐 seed 方向不一致 +0.043/+0.034/−0.140°，`E_pose*` 均值略高）、synthetic −0.010°（逐 seed 混合）；未做 paired bootstrap。D2-B 相对 v1.1 三 seed：LB −2.8%（汇总 −0.082° [−0.196,+0.030]，CI 含 0）；SL −13.7%（−0.543° [−0.835,−0.285]，CI 不含 0）；clean synthetic +5.1%（+0.030° [0.018,0.041]）。

## 2. D2-B 逐 seed 细节

| Seed | LB `E_q*` | SL `E_q*` | SY `E_q*` | F30 LB/SL/SY | `E_pose*` LB/SL |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 | 2.8822° | 3.4411° | 0.6226° | 52 / 23 / 4 | 0.06571 / 0.07809 |
| 2026 | 2.8873° | 3.3788° | 0.6039° | 55 / 25 / 5 | 0.06884 / 0.07613 |
| 2027 | 2.8112° | 3.4540° | 0.5943° | 53 / 27 / 4 | 0.06544 / 0.07740 |

逐 seed 配对差（D2-B − v1.1 same seed，10,000 bootstrap）：
- Sunlamp：−0.357° [−0.685,−0.040] / −0.585° [−0.974,−0.232] / −0.688° [−1.100,−0.314]（均 <0、CI 不含 0）。
- Lightbox：+0.067° [−0.128,0.262] / −0.159° [−0.341,0.016] / −0.154° [−0.350,0.042]（CI 均含 0）。
- synthetic：+0.044° [0.026,0.069] / +0.028° [−0.007,0.053] / +0.016° [−0.001,0.031]。
- F30 per-seed Sunlamp：29→23（p=0.31）、38→25（p=0.029）、36→27（p=0.14）；合并 LB 160/20220=0.791%（v1.1 0.816%）、SL 75/8373=0.896%（v1.1 1.230%）、SY 13/35982=0.036%（v1.1 0.031%）。

## 3. 压力集结果（辅助诊断，不作为主表/否决）

| Set | v1.1 3-seed mean `E_q*` | D2-A seed 2025 | D2-B 3-seed mean `E_q*` | 备注 |
| --- | ---: | ---: | ---: | --- |
| core 512 / overexpose_shadow（旧诊断） | see `d2_stress_eval` | — | — | 详见 `04_Diagnostics/illumination-d2.md` |
| 2048 overexpose_shadow | 3.469 ± 0.200°（F30 79 pooled） | 2.830°（F30 18） | 3.948 ± 0.229°（F30 112） | D2-A 好、D2-B 退化 |
| 2048 independent polygon/ellipse | 2.722 ± 0.177°（F30 61 pooled） | 1.600°（F30 5） | 3.528 ± 0.198°（F30 84） | 同上；2026-12-18 起无否决权 |
| 2048 surface-aligned recheck | 0.643/0.668/0.649°（3 seeds） | 0.643° | 0.639° | 差异不显著；不能解释 Sunlamp |
| 2048 random-aligned recheck | 0.795/0.787/0.772° | 0.648° | 0.846° | 复现 D2-A 好、D2-B 差 |

## 4. 外部 anchors（descriptive only）

| Source | 设置 | LB | SL | 可比性 |
| --- | --- | ---: | ---: | --- |
| SPNv3-M | 39.6M | 2.595° | 4.158° | 同论文 scale 不同 |
| SPNv3-B | 86.3M | 2.183° | 3.612° | same |
| Church & Nikolian DeiT3 22M | 22M | 3.60° | 5.19° | 不同 recipe；single/descriptive |
| Church & Nikolian DINOv3-H+ LoRA r64 840M | 840M | 1.37° | 1.82° | three seeds；scale 840M；HIL setup disclosure |
| PRG-GDRNet GT box / FCOS | dense / different solver | 18.62° / 25.20° | 26.65° / 27.05° | 仅协议设计参考 |

## 5. 基线可靠性/尾部

- Baseline `>10°` 帧 3.86%/3.75% 却贡献 42.1%/40.9% `E_q`；median 仅 1.39°/2.06°；`fail30` 0.964%/1.433%；`>150°` counts 10/15/12 与 11/10/7。
- 88.72%/91.67% 的 fail30 帧同时 ≥6 点 >10px；但多点多错帧只有 17.60%/12.87% 变成 fail30。
- 1,184-frame validation 比全量乐观 19–23%；不要用其作验收。
- 30 epochs 未收敛（ep25→30 synthetic 仍降 12.6%）。

## 6. 证据路径

- Baseline：`experiments/baseline_s/zznet-S_baseline_v1_261213/notes.md`、`results/tables/baseline_s/zznet-S_baseline_v1_261213_seed*/`。
- v1.1：`experiments/baseline_s/zznet-S_baseline_v1_noflip_shift_261213_seed{2025,2026,2027}/`。
- D2-B：`experiments/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed{2025,2026,2027}/`、`results/diagnostics/d2b_confirm_261218/summary.json`。
- 压力集：`results/diagnostics/d2_stress_eval*/summary.json`、`d2_surface_stress/`、`d2_independent_stress/manifest.json`。
