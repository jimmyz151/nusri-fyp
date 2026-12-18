---
id: KB-06-003
title: Novelty review：检索协议、状态与缺口
category: 06_Hypotheses
type: note
status: draft
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [novelty, prior-art, citation-chain, search-cutoff, literature-gaps]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - 02_Literature/citation-tracker.md
  - 06_Hypotheses/motivation-and-novelty.md
related:
  - 02_Literature/citation-tracker.md
  - 06_Hypotheses/motivation-and-novelty.md
  - 09_Paper/contributions-and-claims.md
evidence_level: hypothesis
---

# Novelty review：检索协议、状态与缺口

> 本页是 novelty 审查工作台；与 `02_Literature/citation-tracker.md` 互为索引。当前没有完成任何方向的系统 citation-chain 检索，因此所有候选 novelty 分类为 `insufficient-search`。

## 1. 检索日志模板

每个方向按以下记录（不要只写“搜过”）：

```yaml
direction: <candidate>
cutoff_date: YYYY-MM-DD
seed_papers:
  - paper: <title / version / link>
    primitive: <mechanism primitive>
    backward_hops: 2
    forward_cited_by: true
    lateral: [co-citation, author, benchmark]
log:
  - seed -> direction/hop -> candidate -> include/exclude reason -> primitive
saturation: false
open_chains: []
unavailable_channels: []
closest_neighbors: []   # 3–5 papers
novelty_class: insufficient-search
borrowed_parts: []
new_parts: []
scoped_claim: ""
```

## 2. 当前最近邻与分类表

| 候选 | closest neighbors（已打开） | 状态 | 缺口与下一步 |
| --- | --- | --- | --- |
| H1 刚体几何/全局姿态一致性 | 仅 SPNv3 / EPnP / P10 内部；尚未打开 geometric consistency 论文 | `insufficient-search` | 需查 differentiable geometry/PnP、rigidity prior、keypoint consistency；区分 solver 线 vs training loss 线 |
| H2 主峰/遮挡定位 | 仅 keypoints 线内部与 S1/P8 诊断；未打开 occlusion-aware keypoint/visibility 论文 | `insufficient-search` | 需查 occlusion/visibility supervision、part segmentation、multi-peak keypoint literature；注意 keypoints 线 negative（ViT-B）只是 repo evidence |
| H3 末段 Backbone 表征稳定性 | 仅 P12 内部；未打开 corruption robustness / feature stability 论文 | `insufficient-search` | 需查 ViT layer stability/corruption、feature consistency literature；区分与 C1/C2 的差异 |
| H4 Patch sensitivity | 未打开 ViT padding/anti-alias/patch embedding 文献 | `insufficient-search` | 先补 literature，否则不立项 |
| H5 D2 surface-aligned exposure | 仅 SPNv3 / local exposure 内部；未打开 surface-aware aug / illumination robustness 文献 | `insufficient-search` | 需查 surface-aware photometric aug、spacecraft surface masks、highlight/shadow synthesis；当前不可写 first/SOTA |
| H6 遮挡感知几何监督 | 仅 S1/P10/P8 与旧 keypoints 线 | `insufficient-search` | 需查 visible-surface/knowledge transfer / geometry supervision；与旧 attw/keypoints negative 比较 |
| Solver/Protocol B/C | 仅 PRG-GDRNet Table 5 作为协议参考 | `insufficient-search` | 未实现 Protocol B/C；若做系统线需重新检索 detector+pose 组合 |

## 3. 当前不能声称的内容

- 不能写 “first”、“novel”、“SOTA” 或 “outperforms prior work” 的任何方向（除非完成检索并写明 cutoff/version/可比性）。
- 不能把 repo 内 negative 当成外部 prior-art，也不能把外部论文数字混到本仓库主表。
- 不得用关键词未命中替代 novelty assessment；若只做了关键词搜索，分类保持 `insufficient-search`。

## 4. 下次更新需补齐

1. 每个候选的 2–4 seed papers 全文/表号、backward/forward/lateral 日志；
2. cutoff date / paper version / unavailable channels；
3. 3–5 closest neighbors 的 7 维比较表；
4. 分类 + borrowed/new parts + scoped claim wording；
5. 与 `09_Paper/contributions-and-claims.md` 的 claim 边界同步。
