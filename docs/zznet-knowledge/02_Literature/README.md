---
id: KB-02-000
title: 02_Literature 文献与 prior-art 索引
category: 02_Literature
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [literature, prior-art, SPNv3, SPNv2, citation, novelty]
sources:
  - docs/knowledge/research-protocol.md
  - docs/knowledge/legacy-spnv2.md
  - docs/history/README-B-line_261213.md
related:
  - 02_Literature/spnv-lineage.md
  - 02_Literature/related-work.md
  - 02_Literature/method-taxonomy.md
  - 02_Literature/citation-tracker.md
evidence_level: summary
---

# 02_Literature 文献与 prior-art 索引

本目录保存论文阅读笔记、方法分类与引用关系。数字必须注明论文/表号与可比性；不可把不同数据集、不同 backbone 或不同评测协议的数字直接混表。

| 文件 | 内容 |
| --- | --- |
| [spnv-lineage.md](spnv-lineage.md) | SPNv2 → SPNv3 技术演进、论文 S/M/B 架构与 Table 8 锚点 |
| [related-work.md](related-work.md) | SPNv3 之外的相关工作：Church & Nikolian、PRG-GDRNet、EagerNet、分割辅助、可见面增强、图结构、DINOv3 等 |
| [method-taxonomy.md](method-taxonomy.md) | 方法分类：heatmap vs dense vs keypoint，domain generalization、几何/语义监督、solver 与 system 线 |
| [citation-tracker.md](citation-tracker.md) | 已打开来源、引用链、搜索缺口与 novelty 评估状态 |

## 论文阅读原则

1. 使用外部主张时打开 primary source，引用数字带 table/section，并说明是否 comparable。
2. 搜索方法：先做 mechanism decomposition（setting/contract、failure mode、causal primitive、intervention、competing mechanisms），再做 2–4 个 seed papers 的 backward（默认 2 hops）、forward cited-by、lateral co-citation / author / benchmark lineage 追踪，并记录 cutoff date、paper versions、无法访问的渠道。
3. 新颖性分类：`direct-prior-art` / `same-mechanism-elsewhere` / `new-combination` / `new-mechanism` / `evidence-only` / `insufficient-search`；禁止 bare “first” 或仅凭关键词未命中自称新颖。
4. 新 idea 不需要正向外部实验才能提出；但要分清 theoretical reason、opened-paper external experiment、repo 已有结果三类支持。
5. 当前外部锚点与链接见 [03_Benchmarks/model-comparison.md](../03_Benchmarks/model-comparison.md)；最新搜索状态可能未饱和，必须显式标注 `insufficient-search` 而不是补全推测。
