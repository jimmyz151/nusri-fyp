---
id: KB-02-004
title: Prior-art 检索与引用链记录
category: 02_Literature
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [prior-art, citation-chain, novelty-assessment, search-cutoff, literature-gaps]
sources:
  - docs/knowledge/research-protocol.md
  - docs/knowledge/closed-directions.md
  - docs/zznet-knowledge/06_Hypotheses/novelty-review.md
related:
  - 02_Literature/related-work.md
  - 06_Hypotheses/README.md
  - 09_Paper/missing-evidence.md
evidence_level: hypothesis
---

# Prior-art 检索与引用链记录

> 本页是检索日志与缺口，不是“已完整检索”的证明。任何方向在投稿前需更新 cutoff date、paper version、搜索渠道与失败渠道。当前多数方向的 novelty 状态是 `insufficient-search`，不得写成 `first`。

## 1. 检索协议（必须遵循）

1. **Mechanism decomposition before query**：写清 setting/inference contract、failure mode + measurable signature、causal mechanism primitive、proposed intervention、competing mechanisms。
2. **Expand query**：每个 primitive 扩展 synonyms、notation variants、adjacent fields（spacecraft pose estimation、6D pose、keypoint/heatmap localization、domain generalization、illumination robustness、part visibility），包含 inverse formulations（“why X fails”、“X is unnecessary”）。
3. **Citation chain**：每个 primitive 取 2–4 个 closest seed papers；backward references（默认 2 hops）、forward cited-by、lateral co-citation/author/benchmark lineage；记录 `seed -> direction and hop depth -> candidate -> include/exclude reason -> mechanism primitive`。
4. **Saturation**：连续两轮无新增可停止；记录饱和、open chains、cutoff date、paper versions、unavailable channels；cutoff 后 work 是 concurrent work，不算 prior art。
5. **Closest-neighbor novelty**：对 3–5 篇最近 paper 比较 setting/input、supervision & data、mechanism primitive、architecture/operation、inference contract、evaluation protocol、relation to claim；给出分类与 borrowed vs new parts。

## 2. 已打开/已引用来源（截至 2026-12-18）

| Source | 用途 | 打开状态 / 备注 |
| --- | --- | --- |
| SPNv3 (arXiv 2409.11661v2) | 主复现目标，Table 8 S/M/B | 已读 Table 8；架构细节部分反推 |
| SPNv2 | 历史方向 | 通过历史 docs 记录，未重新 open paper |
| Church & Nikolian (arXiv 2609.26561v1) | 同期 22M/840M 对照、HIL disclosure | 已读 Table II/III（协议中引用） |
| PRG-GDRNet (arXiv 2612.07141v1) | GT-box / FCOS 对照 | 已读 Table 5，协议设计参考 |
| arXiv 2602.04699 | 零样本分割/YOLOv11 Oracle 参照 | 通过 keypoints probe notes 引用 Table I/III |
| Huang et al. UDP/DARK | heatmap encoding & decoding | 通过实现/文档引用，未在本库存原文 |
| ViTPose | head 结构/初始化来源 | 通过源码与复现记录 |
| DeepAugment / style augmentation / RandConv | 增强链来源 | 通过 B 线 recipe 与代码 |

## 3. 按方向的检索状态

| Direction / hypothesis | 已做检索 | 最近邻 / 关键概念 | Novelty 分类 | 缺口 / 下一步 |
| --- | --- | --- | --- | --- |
| D2 surface-aligned local exposure（training-time） | 未系统 citation chain；仅基准/背景 | local exposure、illusion/surface masks、weak/strong augmentation | `insufficient-search` | 需 backward/forward search：surface-aware photometric aug、illumination consistency、spacecraft surface masks |
| D2 与 K1/ consistency 关系 | 局部 | surface consistency、teacher-student weak/strong | `insufficient-search` | 需区分 perturbation distribution vs feature invariance |
| P7 patch-phase / spatial sensitivity | 局部 | ViT patch boundary, positional encoding, anti-aliasing | `insufficient-search` | 只说明现象，不足以 claim 新机制 |
| P8 identity vs localization | 局部 | keypoint assignment/Hungarian, part identity | `insufficient-search` | 身份错配非主瓶颈；需要与 keypoint disentanglement literature 对照 |
| P10 rigidity/geometry consistency | 局部 | rigid PnP, geometric reprojection consistency | `insufficient-search` | 刚体误差分解可作为动机，尚非新方法 |
| P12 layer feature drift | 局部 | representation stability under corruptions | `insufficient-search` | 漂移相关性非因果；需 layer intervention |
| P6 per-layer decodability / dynamic depth | 未执行 | adaptive depth, layer-wise probes | `insufficient-search` | 先执行 P6 或明确放弃，不写 priority claim |
| Solver/system robustness（Protocol B/C） | 仅登记 | PnP robustness, detection box bias | `insufficient-search` | 尚无实现/数据 |

## 4. 当前缺口与规则

- 本表不是饱和声明；多数方向缺少系统的 backward/forward citation chain 记录。
- 任何投稿级 novelty claim 前，必须补 `seed -> direction -> hop -> candidate -> reason` 日志并记录 cutoff。
- 不要把本仓库的内部 negative 结果当作外部 prior-art；它只是 repo evidence。
- 与外部论文比较时，遵守 `03_Benchmarks/model-comparison.md` 的可比性边界；不做跨数据集/跨协议排名。
