---
id: KB-02-003
title: 方法分类（Method Taxonomy）
category: 02_Literature
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [taxonomy, spacecraft-pose, heatmap, dense-pose, keypoint, domain-generalization, solver, system]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - docs/zznet-knowledge/05_Experiments/keypoints-line.md
  - docs/zznet-knowledge/05_Experiments/legacy-spnv2.md
related:
  - 02_Literature/related-work.md
  - 06_Hypotheses/README.md
  - 08_Protocol/research-protocol.md
evidence_level: summary
---

# 方法分类（Method Taxonomy）

## 1. 按位姿表示 / 输出

| 类别 | 代表 | 优点 | 代价 / 本项目态度 |
| --- | --- | --- | --- |
| Heatmap / keypoint regression | SPNv3、ViTPose、SPNv2 UDP | 可复用 2D 检测/pose 结构，11 点可解释，EPnP 闭式 | 出框/遮挡/近侧视会有缺峰；本项目主线 |
| Dense pose / 11D pose vector | 早期 SPNet/直接回归 | 端到端简单 | 对旋转非线性不友好；PRG-GDRNet 等属不同配置 |
| Segmentation-aided / part-level | keypoints 线 v1–v9.2 | 语义/结构辅助 | ViT-B 线下未超过 baseline；部分只在 sunlamp 单项好；见 `05_Experiments/keypoints-line.md` |
| Geometry / surface consistency | C1/C2、P10 线索 | 利用物理表面/多视图 | C1/C2 在 v1.1 + 30 epochs 下 negative；P10 只是诊断线索 |
| Multi-view / test-time adaptation | DINOv3 consistency、ensemble/TTA | 可能改善尾部 | 与 single-forward contract 冲突；只能单列诊断，不进主表 |
| Solver / system line | EPnP、Perturbed RoI、Predicted RoI | 检验系统鲁棒性 | Protocol B/C 仅登记未实现；主表固定 A + plain EPnP |

## 2. 按研究目标（Claims）

| 目标 | 定义 | 证据要求 | 当前状态 |
| --- | --- | --- | --- |
| 精度（accuracy） | `E_q*`、`E_t*`、`E_pose*` | 两域全量 + 配对种子 + 置信区间 | baseline / v1.1 / D2-B 有 3-seed；D2-B 待 lock |
| 可靠性（reliability） | `fail30`、`>10°`/`>150°`、rescued/new failure | 二元事件 exact McNemar；全量分母 | baseline/v1.1/D2-B 已报；D2-B fail30 改善但单域稳健 |
| 定位机制（localization） | PCK、per-frame RMSE、J6、候选峰 | 同 crop/decode；不能只看 pose | P8/P7/P12 已做诊断；主表不混入 |
| 域泛化（cross-domain） | Lightbox/Sunlamp 与 synthetic stress | 两域同时改善；合成压力集仅辅助 | v1.1 逐 seed 不一致；D2-B Sunlamp 稳健、Lightbox 不确定 |
| 外部迁移（transfer） | SHIRT ROE1/ROE2 | frozen weights、无 finetune、按轨迹/时间块 | sealed；仅支持 same-target trajectory transfer |
| 效率（cost） | Params / FLOPs / latency | 同设备、同 measurement boundary；P95；含同预算替代 | baseline/v1.1 22.725M / 48.070G，latency missing |

## 3. 项目内三条研究线（scope）

| 线 | 允许改动 | 固定边界 | 本线状态 |
| --- | --- | --- | --- |
| Reproduction line | 只做审计/对齐复现 | 冻结 baseline；只出 audit 证据 | 已结项（`baseline-s.md`） |
| Method line（S） | backbone、neck、head、辅助 head、seg/geometry supervision、custom loss、inference-internal predicted region features | 448 input、11-point decode、GT box、strict spnv3、单模型单次前向；Params/FLOPs/latency 如实报；≤25M 只是 small-model subgroup 条件 | Stage 4；`zznet_v1.1` 参考，D2-B pending |
| System line | detector、predicted box、robust solver、multi-hypothesis | Protocol C / expanded solver 必须单列；失败处理严格 | 尚未开始（B/C 保留） |

## 4. 假设来源与证据分级

1. **Published mechanism**：来自论文已验证机制（如 UDP/DARK、surface consistency）。
2. **Project anomaly**：本项目反复观察到的未解释现象（如 tail-driven mean、near-side F30）。
3. **Physics / geometry derived**：由成像物理、几何约束或优化原理推导（如 D2 局部曝光、occlusion geometry）。

证据支持分三层：theoretical reason / opened-paper external experiment / repo recorded result。任何新 proposal 在 `06_Hypotheses/` 记录这三层状态，避免把 diagnostics correlation 写成 causal claim。
