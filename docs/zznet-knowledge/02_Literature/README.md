---
id: KB-02-000
title: 02_Literature 文献与 prior-art 索引
category: 02_Literature
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [literature, prior-art, SPNv3, SPNv2, citation, novelty, paper-index, mechanism-index]
sources:
  - docs/knowledge/research-protocol.md
  - docs/zznet-knowledge/02_Literature/paper-index.md
  - docs/zznet-knowledge/02_Literature/mechanism-index.md
  - "docs/IDEAS.md (git b1b4d85 / 2ee357b)"
related:
  - 02_Literature/paper-index.md
  - 02_Literature/mechanism-index.md
  - 02_Literature/keypoint-voting.md
  - 02_Literature/geometry-supervision.md
  - 02_Literature/illumination-generalization.md
  - 02_Literature/representation-learning.md
  - 02_Literature/spnv-lineage.md
  - 02_Literature/related-work.md
  - 02_Literature/method-taxonomy.md
  - 02_Literature/citation-tracker.md
evidence_level: summary
---

# 02_Literature 文献与 prior-art 索引

> **2026-12-19 恢复更新**：此前清理 `docs/IDEAS.md` 时遗漏了其中长期积累的文献引用。现已从 git 历史恢复全部引用，并新增统一索引、机制反向索引与四个专题页；详见下方文件地图。

## 文件地图

| 文件 | 内容 |
| --- | --- |
| [paper-index.md](paper-index.md) | **所有已收集论文的统一索引**：P01–P60、出处、链接、主题、核验状态（P55–P60 标四级状态）、可比性 |
| [mechanism-index.md](mechanism-index.md) | **技术机制到论文的反向索引**：keypoint voting、几何监督、光照、表征、增强、失败检测等 → 论文 → 仓库状态 |
| [keypoint-voting.md](keypoint-voting.md) | **Oberweger、PVNet、Hu、Gerard、Legrand 与 N6**：voting/patch heatmap aggregation/segmentation-driven 方法 card、对比、N6 原始提案修正记录 |
| [geometry-supervision.md](geometry-supervision.md) | **几何监督、刚体约束、可微 PnP**：BPnP、DSAC、Linear-Covariance、self-consistency、GDR-Net、EagerNet、GMA、robust PnP |
| [illumination-generalization.md](illumination-generalization.md) | **光照建模、曝光增强、D2 相关研究**：SPEED+、Legrand 2025、PostLamp、Hide&Seek、PAID-ViT、DAI-Net、D2 对照 |
| [representation-learning.md](representation-learning.md) | **ViT 中间层、特征稳定性、关键点表征**：SPNv3 消融、TokenPose、METRO、GKNet、MonSter、PEM、OCRNet、Mask2Former、Linear Classifier Probes、DPT、P6/P8/P10/P12 |
| [spnv-lineage.md](spnv-lineage.md) | SPNv2 → SPNv3 技术演进、论文 S/M/B 架构与 Table 8 锚点 |
| [related-work.md](related-work.md) | SPNv3 之外的相关工作：Church & Nikolian、PRG-GDRNet、EagerNet、分割辅助、可见面增强、图结构、DINOv3 等 |
| [method-taxonomy.md](method-taxonomy.md) | 方法分类：heatmap vs dense vs keypoint，domain generalization、几何/语义监督、solver 与 system 线 |
| [citation-tracker.md](citation-tracker.md) | 已打开来源、引用链、搜索缺口与 novelty 评估状态 |

## 文献恢复说明

- **恢复来源**：`git show b1b4d85:docs/IDEAS.md`（2026-12-18 版本，含全部论文引用与消融数字）、`git show 2ee357b:docs/IDEAS.md`、`git show 0bf44d9:IDEAS.md`；旧版方向池已归档到 `10_Archive/IDEAS-pool_261218.md`。
- **本轮核实**：通过 WebSearch/WebFetch 核对了 PVNet、Hu 2019、Gerard 2019、Legrand 2023/2025、SPEED+、SPNv3、EagerNet、PAID-ViT、BPnP/DSAC/blind-PnP 等；未重新打开全文的条目在 `paper-index.md` 标为“既有引用”，数字不得升级为已核对。
- **N6 修正说明（2026-12-19）**：N6 原始名称为 **Cross-Surface Keypoint Voting**（原始流程与已有工作见 [keypoint-voting.md](keypoint-voting.md) §7）；此前“重建为 surface-constrained keypoint voting”的记录作废。核心机制与 Oberweger 2018（P58）、PVNet 2019（P04）、Hu 2019（P05）、Gerard 2019（P06）、Legrand 2022（P07）高度重叠，**已撤回原五星推荐**；剩余创新空间（物理表面分层、光照可靠性感知、投票热图融合）仍需查证；状态为原始提案记录、未立项、未关闭方向。
- **P55–P60 补充（2026-12-19）**：OCRNet（P55）、Mask2Former（P56）、GMA（P57）、Oberweger 2018（P58）、Linear Classifier Probes（P59）、DPT（P60）；每篇按论文发现 / 摘要核验 / 方法核验 / 实验结果核验四级状态登记，跨任务实验只作机制参考。

## 论文阅读原则

1. 使用外部主张时打开 primary source，引用数字带 table/section，并说明是否 comparable。当前 `paper-index.md` 区分“已核对 / 既有引用 / 背景”，并对 P55–P60 标注四级状态（论文发现 / 摘要核验 / 方法核验 / 实验结果核验）；跨任务实验只作机制参考。
2. 搜索方法：先做 mechanism decomposition（setting/contract、failure mode、causal primitive、intervention、competing mechanisms），再做 2–4 个 seed papers 的 backward（默认 2 hops）、forward cited-by、lateral co-citation / author / benchmark lineage 追踪，并记录 cutoff date、paper versions、无法访问的渠道。
3. 新颖性分类：`direct-prior-art` / `same-mechanism-elsewhere` / `new-combination` / `new-mechanism` / `evidence-only` / `insufficient-search`；禁止 bare “first” 或仅凭关键词未命中自称新颖。
4. 新 idea 不需要正向外部实验才能提出；但要分清 theoretical reason、opened-paper external experiment、repo 已有结果三类支持。
5. 当前外部锚点与链接见 [03_Benchmarks/model-comparison.md](../03_Benchmarks/model-comparison.md)；最新搜索状态必须显式标注 `insufficient-search` 而不是补全推测。
6. **文献资产不得再次丢失**：新增/删除文档前先查 `git status` 与历史；已归档文献/旧 IDEAS 不允许删除；每条论文至少保留 paper-index 条目 + 专题 card/反向索引之一。
