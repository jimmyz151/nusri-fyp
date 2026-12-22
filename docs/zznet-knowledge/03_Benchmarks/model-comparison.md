---
id: KB-03-003
title: 模型对照与公开锚点
category: 03_Benchmarks
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-22
audience: [human, agent]
tags: [model-comparison, SPNv3-S, SPNv3-M, SPNv3-B, Church-Nikolian, PRG-GDRNet, comparable-protocol]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - experiments/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed2025/metrics.csv
  - experiments/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed2026/metrics.csv
  - experiments/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed2027/metrics.csv
related:
  - 02_Literature/related-work.md
  - 05_Experiments/baseline-s.md
  - 09_Paper/results-comparison.md
evidence_level: primary
---

# 模型对照与公开锚点

> 本表只做对照与边界说明；不同 backbone/scale/protocol 的数字不可直接排名或混成同一主表。表中角度均为 degree（lightbox / sunlamp），`E_pose*` 为 dimensionless。

## 1. SPNv3 论文 Table 8 与复现基线

| 模型 / 来源 | Params | Lightbox `E_q*` ↓ | Sunlamp `E_q*` ↓ | Lightbox `E_pose*` | Sunlamp `E_pose*` | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SPNv3-S (paper Table 8) | 22.7M | 3.044° | 4.371° | 0.069 | 0.097 | GT RoI star values；三次 single-model training mean |
| SPNv3-M (paper Table 8) | 39.6M | 2.595° | 4.158° | missing | missing | 不同 scale |
| SPNv3-B (paper Table 8) | 86.3M | 2.183° | 3.612° | missing | missing | 不同 scale |
| **zznet-S-baseline（3-seed, ddof=0）** | **22.725M** | **3.088 ± 0.106°** | **4.062 ± 0.090°** | 0.0715 ± 0.0029 | 0.0916 ± 0.0003 | frozen control；vs paper +1.44% / −7.1%（`ddof=1`：`E_q*` ±0.130° / ±0.110°） |
| zznet_baseline（B 线, ViT-B/16） | ~86M | 2.654°（eR） | 3.645°（eR） | 0.06139（final_pose） | 0.08228（final_pose） | historical；`model_best`；不与 S 线混表 |
| **zznet_v1.1（3-seed mean）** | 22.725M | **2.9423 ± 0.1173°** | **3.9679 ± 0.1719°** | 0.06709 ± 0.00246 | 0.08982 ± 0.00478 | frozen baseline + noflip + shift |
| **D2-B / v1.9（3-seed mean）** | 22.725M | **2.860 ± 0.043°** | **3.425 ± 0.040°** | 0.06666 | 0.07721 | surface local exposure；待 lock；Sunlamp 稳健、Lightbox CI 含 0 |

## 2. 同 benchmark 外部锚点（descriptive only）

| 来源 | 模型 / 设置 | Lightbox | Sunlamp | 可比性 / 披露 |
| --- | --- | ---: | ---: | --- |
| Church & Nikolian Table II/III | DeiT3 22M | 3.60° | 5.19° | single/descriptive；不同 recipe |
| Church & Nikolian | EUPE-S + LoRA 22M | 7.99° | 8.93° | single seed |
| Church & Nikolian | DINOv3-H+ LoRA r64 840M | 1.37° | 1.82° | three seeds；scale 840M；HIL used for inference setup comparison (authors disclose) |
| PRG-GDRNet Table 5 | GT box | 18.62° | 26.65° | dense representation / solver 不同，仅协议参考 |
| PRG-GDRNet Table 5 | FCOS | 25.20° | 27.05° | seed 42 |

## 3. 本仓库其他历史模型（经验值，不混主表）

| 模型 | 协议 / 权重 | Lightbox | Sunlamp | 备注 |
| --- | --- | ---: | ---: | --- |
| SPNv3 baseline v3（seed 2021） | strict spnv3, model_best | 2.67884° eR | 3.67318° eR | historical；final_pose 0.06175 / 0.08483 |
| SPNv3 ens3 | 3-seed heatmap average | 2.58973° eR | 3.34626° eR | diagnostic only |
| zznet_baseline | ViT-B/16, model_best | 0.06139 final_pose | 0.08228 final_pose | historical B line |
| keypoints v9_dinosurf（e29） | ViT-B DINOv3 | 0.05902 final_pose | 0.08254 final_pose | 单 seed；epoch 选择违规，不报 |
| FG_LOCK（preprocess v1） | ViT-B, lightbox only | 28.88738° `E_q*` | missing | negative / collapse |

## 4. 如何判断“可比较”

1. **同协议**：GT RoI ×1.2、448 input、11-point decode、UDP/DARK、plain EPnP；head/metric 口径一致。
2. **同数据使用**：训练仅 synthetic pose；HIL 是否被用作开发/选择需披露；SHIRT 仅 freeze 后。
3. **同指标**：`E_q*` 是 star-metric（HIL zeroing）；不要拿 `heat_eR` / raw `eR` / `final_pose` 直接跨表。
4. **同权重规则**：S 线 `model_final`；B 线 `model_best`；不挑 best seed/epoch。
5. **统计**：多 seed 报告 mean ± std 与 ddof；外部论文若未报 std，不把 paper std 当 tolerance。
6. **架构差异**：≤25M 只是 small-model subgroup 条件，不是主方法门槛；Params/FLOPs/latency 如实报告。
