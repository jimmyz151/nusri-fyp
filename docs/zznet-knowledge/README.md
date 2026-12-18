---
id: KB-ROOT-000
title: zznet-knowledge 知识库入口
category: 00_Index
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [knowledge-base, index, entry]
sources:
  - AGENTS.md
  - README.md
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
related:
  - 00_Index/README.md
  - 00_Index/project-overview.md
  - 00_Index/current-state.md
evidence_level: summary
---

# zznet-knowledge 知识库入口

本目录是 zznet 的长期科研知识库（Markdown-only，中文正文 + YAML metadata + English technical terms）。从这里开始：

- **知识导航与 metadata 规范**：[00_Index/README.md](00_Index/README.md)
- **项目全貌**：[00_Index/project-overview.md](00_Index/project-overview.md)
- **当前状态（2026-12-18）**：[00_Index/current-state.md](00_Index/current-state.md)
- **术语/单位**：[00_Index/glossary.md](00_Index/glossary.md)

## 目录

| 目录 | 内容 |
| --- | --- |
| `00_Index/` | 导航、项目全貌、当前状态、术语 |
| `01_Foundations/` | 相机模型与 RoI、姿态/指标、EPnP、UDP/DARK、ViT/ViTPose、增强 |
| `02_Literature/` | SPNv2→SPNv3 演进、相关论文、方法分类、citation tracker |
| `03_Benchmarks/` | SPEED+、SHIRT、其他数据集、模型对照/公开锚点 |
| `04_Diagnostics/` | 对齐、S1/S2、near-side、D2 光照、P1–P5、P7、P8/P10/P12、P6、K1 诊断 |
| `05_Experiments/` | baseline S/B、SPNv2/SPNv3、keypoints/preprocess、probes、实验全目录、消融与经验 |
| `06_Hypotheses/` | 候选创新、研究动机、novelty review、开放问题 |
| `07_Decisions/` | 方向状态（negative/null/paused/closed）、决策时间线 |
| `08_Protocol/` | 研究协议、评测/统计、证据边界、服务器/TensorBoard |
| `09_Paper/` | 贡献与主张、结果对照、图表资产、尚缺证据 |
| `10_Archive/` | 原始历史文档、旧计划、完整诊断报告归档 |

## 与现行文档的关系

- `docs/zznet-knowledge/` 是唯一的长期科研知识库；`docs/` 下的旧 `knowledge/`、`history/`、`diagnostics/`、`review.md` 与 manifest txt 已删除，历史原文集中在 `10_Archive/`。
- 现行运行规则以 `AGENTS.md` 为准；现行状态与数字看 `00_Index/current-state.md` 与磁盘 `experiments/**/metrics.csv`；原始事实以 `experiments/` 与 `results/` 为准。发现冲突以原始记录为准并同步更新本知识库。
- 原始诊断脚本统一在 `src/tools/diagnostics/`；完整诊断报告归档在 `10_Archive/diagnostics-full-report.md`。
