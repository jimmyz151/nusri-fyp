---
id: KB-02-004
title: Prior-art 检索与引用链记录
category: 02_Literature
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [prior-art, citation-chain, novelty-assessment, search-cutoff, literature-gaps]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - docs/zznet-knowledge/07_Decisions/closed-directions.md
  - docs/zznet-knowledge/06_Hypotheses/novelty-review.md
related:
  - 02_Literature/paper-index.md
  - 02_Literature/mechanism-index.md
  - 02_Literature/keypoint-voting.md
  - 02_Literature/geometry-supervision.md
  - 02_Literature/illumination-generalization.md
  - 02_Literature/representation-learning.md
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

## 2. 已打开/已引用来源（截至 2026-12-19）

> 完整统一索引见 [paper-index.md](paper-index.md)（P01–P54）；机制反向索引见 [mechanism-index.md](mechanism-index.md)。本节只列本轮恢复/核验后最关键的来源。

| Source | 用途 | 打开状态 / 备注 |
| --- | --- | --- |
| SPNv3 (arXiv 2409.11661v2) | 主复现目标，Table 4–8 S/M/B 消融 | 已打开正文核对 Table 4–8；架构反推项见 `05_Experiments/baseline-s.md` |
| SPNv2 (Advances in Space Research 2024) | 历史方向；multi-task + ODR | 历史 docs / Legrand 2025 引用，未重新打开 SPNv2 原文 |
| SPEED+ (arXiv 2110.03101v2) | 数据集、Lightbox/Sunlamp、阈值、post-processing | 已打开正文核对 Table I / §III-IV / V-C |
| Church & Nikolian (arXiv 2609.26561v1) | 同期 22M/840M 对照、HIL disclosure | 已读 Table II/III（协议中引用） |
| PRG-GDRNet (arXiv 2612.07141v1) | GT-box / FCOS 对照 | 已读 Table 5，协议设计参考 |
| arXiv 2602.04699 | 零样本分割/YOLOv11 Oracle 参照 | 通过 keypoints probe notes 引用 Table I/III |
| PVNet (arXiv 1812.11788) | pixel-wise voting / Occlusion LINEMOD | 本轮核对摘要/正文片段；Table 细节待复核 |
| Hu et al. (CVPR 2019, arXiv 1812.02541) | segmentation-driven 6D pose (cell offsets/conf) | 本轮核对 Table 1 / Table 5 |
| Gerard (Kelvins Day 2019) | 航天器 keypoint voting / Darknet-53 / RANSAC EPnP | 本轮核对 slide 内容（非同行评审论文） |
| Legrand 2023 (ECCV 2022 Workshops) | KDN(Hu) + Pose Inference Network；SPEED 4.69°/1.59%/31 fps | 本轮核对摘要/检索信息；表格细节待复核 |
| Legrand 2025 (arXiv 2406.11743v2) | SPEED+ domain generalization；face seg / exposure / Table 2–6 | 已打开正文核对 Table 1–6 |
| EagerNet (IROS 2023, arXiv 2303.13241) | dense 2D-3D correspondence + error map + multi-hypothesis | 本轮核对摘要/正文片段 |
| PAID-ViT (arXiv 2606.11619) | illumination-disentangled ViT / foreground mask / uncertainty attention | 本轮核对摘要/正文片段；最终发表状态待查 |
| BPnP (CVPR 2020) / DSAC (CVPR 2017) / blind PnP (arXiv 2007.14628) | 可微 PnP / RANSAC / 几何优化 | 本轮核对摘要；用于 geometry-supervision 参考 |
| PostLamp (SKIMA 2019) / Hide&Seek (arXiv 1811.02545) | exposure / patch erasing augmentation | 本轮核对元数据/摘要（Legrand 2025 引用） |
| Huang et al. UDP/DARK | heatmap encoding & decoding | 通过实现/文档引用，未在本库存原文 |
| ViTPose | head 结构/初始化来源 | 通过源码与复现记录；外部表待打开 |
| DeepAugment / style augmentation / RandConv | 增强链来源 | 通过 B 线 recipe 与代码；外部原文待复核 |
| 历史 IDEAS 引用（P15–P54 中标注“既有引用”） | geometry/relation/voting/illumination/representation | 从 git `b1b4d85:docs/IDEAS.md` 等恢复；未在本轮重新打开全文，数字需复核 |

## 3. 按方向的检索状态

| Direction / hypothesis | 已做检索 | 最近邻 / 关键概念 | Novelty 分类 | 缺口 / 下一步 |
| --- | --- | --- | --- | --- |
| D2 surface-aligned local exposure（training-time） | 已恢复并核对 Legrand 2025、PostLamp、Hide&Seek、PAID-ViT、DAI-Net；未做完整 backward/forward chain | surface-aware photometric aug、illumination consistency、spacecraft surface masks、exposure randomization | `insufficient-search` | 需补 Legrand 2025 的 backward/forward、PostLamp/Fourier 系列与航天器 surface-mask 工作；记录 cutoff/version |
| N6 keypoint voting（重建） | 已恢复并核对 PVNet、Hu、Gerard、Legrand 2023/2025；未做完整 citation chain | pixel-wise voting、segmentation-driven keypoints、occlusion/truncation、face masks | `insufficient-search` | 需补 PVNet 的 forward cited-by（航天器/遮挡）、GKNet/Hu2021、Wide-depth 等；确认 N6 原文 |
| H1 刚体几何 / 可微 PnP | 已打开 BPnP/DSAC/blind-PnP 摘要；恢复 Linear-Covariance/self-consistency 引用 | rigid body PnP、reprojection consistency、differentiable PnP、keypoint error propagation | `insufficient-search` | 需补 BPnP/DSAC 的 forward/backward、LM-O/SPEED+ 几何监督、GDR-Net/EagerNet 关系；区分训练 loss vs solver |
| H2 主峰/遮挡定位 | 已恢复 PVNet/Hu/Legrand/topological-projection 引用 | occlusion-aware keypoints、visibility、part segmentation、multi-peak | `insufficient-search` | 需补 occlusion/visibility literature；与 keypoints 线 negative 对照 |
| H3 表征稳定性 / 光照解耦 | 已打开 PAID-ViT 摘要/正文片段；恢复 P12/P8/P10 诊断与 SPNv3 消融 | ViT layer stability、illumination disentanglement、corruption robustness | `insufficient-search` | 需补 PAID-ViT/DAI-Net/robustness 引用链；P6 已执行（深层可解码性最强） |
| P7 patch-phase / spatial sensitivity | 仅 repo 诊断；未打开 ViT patch/padding/antialias 文献 | ViT patch boundary、positional encoding、anti-aliasing | `insufficient-search` | 只说明现象，不足以 claim 新机制 |
| P8 identity vs localization | 已恢复 keypoint assignment/Hungarian、GKNet/TokenPose/METRO 引用 | keypoint identity、assignment、part identity | `insufficient-search` | 身份错配非主瓶颈；需与 keypoint disentanglement literature 对照 |
| P10 rigidity/geometry consistency | 同 H1 | rigid PnP, geometric reprojection consistency | `insufficient-search` | 刚体误差分解可作为动机，尚非新方法 |
| P12 layer feature drift | 同 H3 | representation stability under corruptions | `insufficient-search` | 漂移相关性非因果；需 layer intervention |
| P6 per-layer decodability / dynamic depth | 已执行（2026-12-19）：深层单调可解码、浅层无互补、逐点选层 Oracle 增益小 | adaptive depth, layer-wise probes | `insufficient-search` | 需补 citation chain；不写 priority claim |
| Solver/system robustness（Protocol B/C） | 仅登记；恢复 Ferraz/MAGSAC++/DSAC/EagerNet 作为参考 | PnP robustness, detection box bias, multi-hypothesis | `insufficient-search` | 尚无实现/数据；系统线需单列 |

## 4. 当前缺口与规则

- 本表不是饱和声明；多数方向缺少系统的 backward/forward citation chain 记录。
- 任何投稿级 novelty claim 前，必须补 `seed -> direction -> hop -> candidate -> reason` 日志并记录 cutoff。
- 不要把本仓库的内部 negative 结果当作外部 prior-art；它只是 repo evidence。
- 与外部论文比较时，遵守 `03_Benchmarks/model-comparison.md` 的可比性边界；不做跨数据集/跨协议排名。
- 2026-12-19 恢复的文献资产保存在 [paper-index.md](paper-index.md) 与四个专题页；不得再次删除或遗漏迁移。
