---
id: KB-02-002
title: 相关论文与公开基线笔记
category: 02_Literature
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [related-work, public-anchors, Church-Nikolian, PRG-GDRNet, EagerNet, DINOv3, zero-shot-segmentation]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - experiments/probes/line_keypoints/seg_ap_paper_261208/notes.md
  - experiments/probes/line_keypoints/seg_ap_fullframe_261208/notes.md
related:
  - 03_Benchmarks/model-comparison.md
  - 02_Literature/method-taxonomy.md
  - 02_Literature/citation-tracker.md
evidence_level: summary
---

# 相关论文与公开基线笔记

> 数字来自 `docs/zznet-knowledge/08_Protocol/research-protocol.md` §1 与已打开的论文；不同 backbone、数据使用与评测协议的数字只作 descriptive diff，禁止混成 ranking。

## 1. 直接对照：SPNv3 家族

- **SPNv3-S/M/B**（Park & D'Amico），Table 8，GT RoI，star-metric，三次 single-model training mean：
  - S 22.7M：lightbox 3.044° / sunlamp 4.371°；E_pose* 0.069 / 0.097；E_t* 0.016 / 0.020。
  - M 39.6M：2.595° / 4.158°；B 86.3M：2.183° / 3.612°。
- 论文 link：<https://arxiv.org/html/2409.11661v2>；本项目 SPNv3-S 复现见 `05_Experiments/baseline-s.md`。
- **SPNv2**：前身方向（见 `spnv-lineage.md`、`05_Experiments/legacy-spnv2.md`）；EagerNet 等早期 SPN 系列仅作为背景，不混指标。

## 2. 同 benchmark 的相关工作（研究协议锚点）

| 来源 | 设置 / 结果 | 可比性备注 | 链接 |
| --- | --- | --- | --- |
| Church & Nikolian, Tables II/III | DeiT3 22M 3.60 / 5.19；EUPE-S + LoRA 22M 7.99 / 8.93（single seed）；DINOv3-H+ LoRA r64 840M 1.37 / 1.82（three seeds） | 不同 backbone/scale；HIL 用于 inference setup comparison，authors disclose | <https://arxiv.org/html/2609.26561v1> |
| PRG-GDRNet, Table 5 | GT box 18.62 / 26.65；FCOS 25.20 / 27.05（seed 42） | 协议设计参考；dense representation 与 solver 不同，不可直接与 keypoint/EPnP 混表 | <https://arxiv.org/html/2612.07141v1> |
| 论文 arXiv:2602.04699（分割辅助/零样本分割参考） | Table I GSAM-2 zero-shot：66.2 / 72.5；Table III YOLOv11 Oracle：82.3 / 81.5 等 | 全图检测/随机抽走 500 张，与 keypoint-RoI 裁剪口径不同 | 见 `experiments/probes/line_keypoints/seg_ap_*` notes |

## 3. 技术主题文献（与本项目假设的关系）

| 主题 | 代表论文/工作 | 与本项目的关系 |
| --- | --- | --- |
| Spacecraft pose 基础 | SPNv1/v2/v3、EagerNet | 架构与 GT RoI / keypoint / heatmap 协议来源；历史对照 |
| Domain generalization | 风格增强、DeepAugment、RandConv/FG_LOCK | 增强链路来自 B 线；FG_LOCK 负结果见 `05_Experiments/preprocess-line.md` |
| Illumination / highlight robustness | local exposure、surfaces / shading、style augmentation | D2-A/B、P5 诊断；见 `04_Diagnostics/illumination-d2.md` |
| Segmentation auxiliary / geometry | fine-grained segmentation、visible-face augmentation、part-level masks | keypoints 线 v1–v9.2 全部 negative/flat（ViT-B）；seg head 在 GT crop 下 AP 87.84/84.29，但 full-frame 降到 30.47/19.81 |
| Multi-view / consistency | surface cross-illumination consistency（C1/C2） | 在本项目 under v1.1 为 negative；见 `07_Decisions/closed-directions.md` |
| Distillation | teacher-student weak/strong（K1） | v1.6/v1.7 paused；HIL 退化，synthetic 仅微幅；见 `07_Decisions/closed-directions.md` |
| Geometric / solver | EPnP、PnP refinement、multi-candidate | 本项目 strict plain EPnP；P10 rigidity 显示误差有刚体结构但有非刚体残差 |
| Backbone scaling | DeiT III、DINOv3、ConvNeXt | B 线/ keypoints 线 backbone 更换未带来 drop-in gain；DINOv3 best 0.05902 仅 B-line level |
| Representation/stability | patch phase、layer feature drift（P7/P12） | P7 空间波动超量化但姿态不显著；P12 末段 Block 10–12 扰动下退化；均未自动立项 |

## 4. 阅读/检索注意

- 引用数字必须带 Table/Section；不要用 paper std 当 tolerance；不要用 median 对比别人 mean。
- HIL 已被用于本项目 probes 与 D2-B 触发确认，所有 HIL-informed 选择披露为 target-domain development；比较外部论文时注意 authors 是否披露同类接触。
- 当前 prior-art 搜索记录见 [citation-tracker.md](citation-tracker.md)；`insufficient-search` 的方向不得写 novelty claim。
