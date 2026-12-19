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

> 本页是 novelty 审查工作台；与 `02_Literature/citation-tracker.md` 互为索引。当前多数方向尚未完成系统 citation-chain 检索，仍为 `insufficient-search`。本轮补充 N6 原始提案 **Cross-Surface Keypoint Voting** 的最近邻后，确认其核心机制已有直接先例（Oberweger 2018 P58；PVNet/Hu/Gerard/Legrand P04–P07），分类为 `same-mechanism-elsewhere`，**已撤回原五星推荐**；其剩余子机制（物理表面分层、光照可靠性感知、投票热图融合）仍为 `insufficient-search`。文献的四级核验状态（论文发现 / 摘要核验 / 方法核验 / 实验结果核验）见 `02_Literature/paper-index.md` §2.6；跨任务实验只作机制参考。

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
| H1-geom-mid 三维方向中间层深监督（v1.9 `midgeom_fixed` / `midgeom_camera`） | VNect 2017（location maps）、Monocular Total Capture 2019（Part Orientation Fields）、Li et al. CVPR 2017（DISCO intermediate concepts）、Lee et al. 2015（DSN）、Evangelisti et al. 2024（spacecraft MTL）、SPNv3 2025、GAP-GDRNet 2026（spacecraft dense geometric supervision） | **机制先例明确**（location maps / POF / intermediate deep supervision 均已有）；本方案为已有机制在 spacecraft + ViT-S/16 Block 10 的新组合/新应用；**对外暂记 `insufficient-search`**（未完成完整 citation chain），不写 novelty/first | 需补 VNect/POF/DISCO/DSN 的 backward/forward 2-hop 链、GAP-GDRNet 与 SPNv3 引用链，并检查 3D direction heatmap 在中间层辅助监督的最近邻；详见 `middle-geometry-supervision.md` §7 与 `02_Literature/citation-tracker.md` §5 |
| H2 主峰/遮挡定位 | P58 Oberweger 2018（patch 热图 + 平均聚合）、P57 GMA（自相似全局聚合/遮挡推理）、P55 OCRNet、P56 Mask2Former（表面区域/掩码注意力）、PVNet/Hu；均为跨任务机制先例 | `insufficient-search`（相关跨任务机制存在直接先例，zznet 侧具体机制未定） | 需查 occlusion/visibility supervision、part segmentation、multi-peak keypoint literature 的完整 chain；注意 keypoints 线 negative（ViT-B）只是 repo evidence；P58/P57 只作机制参考 |
| H3 末段 Backbone 表征稳定性 | P12 内部；P59 Linear Classifier Probes（逐层探针理论依据）、P60 DPT（多深度 token 重组/逐级融合）；未打开完整 corruption robustness / feature stability 文献 | `insufficient-search` | 需查 ViT layer stability/corruption、feature consistency literature；区分与 C1/C2 的差异；P59 线性探针 vs zznet 非线性反卷积热图探针测量能力不同；P60 说明 P6 不否定联合多层特征互补性 |
| H4 Patch sensitivity | 未打开 ViT padding/anti-alias/patch embedding 文献 | `insufficient-search` | 先补 literature，否则不立项 |
| H5 D2 surface-aligned exposure | 仅 SPNv3 / local exposure 内部；未打开 surface-aware aug / illumination robustness 文献 | `insufficient-search` | 需查 surface-aware photometric aug、spacecraft surface masks、highlight/shadow synthesis；当前不可写 first/SOTA |
| H6 遮挡感知几何监督 | S1/P10/P8 与旧 keypoints 线；P55 OCRNet（区域特征聚合）、P56 Mask2Former（masked cross-attention）、P57 GMA（可见→不可见特征传播）、P58 Oberweger（patch 热图聚合） | `insufficient-search` | 需查 visible-surface/knowledge transfer / geometry supervision 的完整 chain；P55–P58 为跨任务机制证据，不能直接声称 zznet 侧收益；与旧 attw/keypoints negative 比较 |
| N6 Cross-Surface Keypoint Voting（原始提案） | P58 Oberweger 2018、P04 PVNet、P05 Hu、P06 Gerard、P07 Legrand 2022；P57 GMA 为邻近机制 | 核心机制：`same-mechanism-elsewhere`（与直接先例高度重叠，**原五星推荐已撤回**）；剩余子机制（物理表面分层、光照可靠性感知、投票热图融合）：`insufficient-search` | 原流程：ViT 共享特征 → 预测物理表面区域 → 预测 11 点二维位移场 → 区域置信度加权投票 → 构建几何投票热图 → 与原热图自适应融合 → 输出 11 热图（DARK + EPnP）；需补系统 citation chain 与 7 维最近邻比较后再谈立项；不自动关闭方向 |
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
