---
id: KB-00-001
title: zznet-knowledge 知识库导航
category: 00_Index
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [knowledge-base, navigation, metadata, markdown]
sources:
  - AGENTS.md
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - experiments/INDEX.md
  - docs/zznet-knowledge/README.md
related:
  - 00_Index/project-overview.md
  - 00_Index/current-state.md
  - 00_Index/glossary.md
evidence_level: summary
---

# zznet-knowledge 知识库导航

`docs/zznet-knowledge/` 是 zznet 的长期科研知识库：只使用 Markdown，正文用中文，保留英文专业术语，并在每篇文件顶部放结构化 YAML metadata。原始实验数据仍以 `experiments/`、`results/`、`configs/` 为准；知识库负责解释、索引和沉淀结论，不改写测量数字。根入口见 [../README.md](../README.md)。

## 目录总览

| 目录 | 内容 | 入口 |
| --- | --- | --- |
| `00_Index/` | 知识导航、项目全貌、当前状态、术语 | [README.md](README.md)、[project-overview.md](project-overview.md)、[current-state.md](current-state.md)、[glossary.md](glossary.md) |
| `01_Foundations/` | 相机模型、姿态表示、EPnP、UDP/DARK、ViT/ViTPose、数据增强 | [01_Foundations/README.md](../01_Foundations/README.md) |
| `02_Literature/` | 论文阅读笔记、方法分类、引用关系、prior-art 追踪 | [02_Literature/README.md](../02_Literature/README.md) |
| `03_Benchmarks/` | SPEED+、SHIRT、其他数据集、模型对照与公开锚点 | [03_Benchmarks/README.md](../03_Benchmarks/README.md) |
| `04_Diagnostics/` | 失效分析、特征分析、光照诊断、统计研究、诊断代码地图 | [04_Diagnostics/README.md](../04_Diagnostics/README.md) |
| `05_Experiments/` | 实验结论、消融分析、版本演进、经验总结、实验/探针目录 | [05_Experiments/README.md](../05_Experiments/README.md) |
| `06_Hypotheses/` | 候选创新、研究动机、创新性审查、开放问题 | [06_Hypotheses/README.md](../06_Hypotheses/README.md) |
| `07_Decisions/` | 技术路线选择、暂停与关闭理由、决策日志 | [07_Decisions/README.md](../07_Decisions/README.md) |
| `08_Protocol/` | 评测标准、统计规范、证据边界、服务器与 TensorBoard | [08_Protocol/README.md](../08_Protocol/README.md) |
| `09_Paper/` | 论文贡献、主张-证据矩阵、对照实验、图表、尚缺证据 | [09_Paper/README.md](../09_Paper/README.md) |
| `10_Archive/` | 原始历史文档、已被取代的计划、旧版文档快照 | [10_Archive/README.md](../10_Archive/README.md) |

## 推荐阅读路径

- **先看全局**：`00_Index/project-overview.md` → `00_Index/current-state.md` → `09_Paper/contributions-and-claims.md`。
- **准备提案（Agent / research-scientist）**：`06_Hypotheses/README.md` → `05_Experiments/ablations-and-lessons.md` → `07_Decisions/closed-directions.md` → `08_Protocol/research-protocol.md` → `02_Literature/citation-tracker.md`。
- **准备实验 / 复现（research-engineer）**：`05_Experiments/baseline-s.md` → `05_Experiments/experiment-catalog.md` → `08_Protocol/evaluation-and-statistics.md` → `08_Protocol/server-and-tensorboard.md`。
- **解释失效机制**：`04_Diagnostics/README.md` → `04_Diagnostics/s1-visibility.md` → `04_Diagnostics/p8-p10-p12.md` → `04_Diagnostics/near-side.md` → `04_Diagnostics/illumination-d2.md`。
- **写论文 / 检查边界**：`08_Protocol/evidence-boundaries.md` → `09_Paper/contributions-and-claims.md` → `09_Paper/missing-evidence.md`。
- **读历史**：`07_Decisions/decision-log.md` → `10_Archive/README.md` → 原始 `experiments/` 与 `results/`。

## Metadata 规范

每篇知识库 Markdown 文件以 YAML frontmatter 开头；字段含义如下：

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `id` | 是 | 稳定编号，格式 `KB-<目录号>-<序号>` |
| `title` | 是 | 中文标题，保留英文术语 |
| `category` | 是 | `00_Index` … `10_Archive` |
| `type` | 是 | `index` / `note` / `report` / `protocol` / `catalog` / `archive` |
| `status` | 是 | `active` / `draft` / `superseded` / `archived` / `paused` |
| `language` | 是 | 正文语言，默认 `zh` |
| `created` / `updated` | 是 | ISO 日期 |
| `audience` | 是 | `human`、`agent` 或两者 |
| `tags` | 是 | 检索用标签；英文术语优先 |
| `sources` | 是 | 证据或原始记录路径；没有写 `missing` |
| `related` | 否 | 相关知识库文件相对路径 |
| `evidence_level` | 是 | `primary` / `summary` / `hypothesis` / `historical` |

元数据只描述文档，不替代实验记录。任何数字必须能回溯到 `experiments/<category>/<EXP_NAME>/metrics.csv`、`results/tables/.../mean_performance.txt` 或历史文档；没有落盘的数字写 `missing`，不能估算或补造。

## 维护规则

1. **单一事实源**：当前判定看 [current-state.md](current-state.md) 与磁盘 `experiments/**/metrics.csv`；协议规则看 [08_Protocol/research-protocol.md](../08_Protocol/research-protocol.md)；方向状态看 [07_Decisions/closed-directions.md](../07_Decisions/closed-directions.md)；实验数字看 `experiments/`。
2. **结论先行**：每篇先写结论/用途，再写证据；一条事实一行，优先短表格。大段推导放 `10_Archive/` 或原始 `experiments/`。
3. **中文正文 + 英文术语**：概念首现写英文并保留原文，例如 `E_q*`（mean rotation error, degrees）、`fail30`（raw angular error >30° share）。
4. **不改变证据边界**：不得把单 seed 写成多 seed 确认，不得把合成压力集写成真实域证据，不得把 HIL 写成盲测；详见 [08_Protocol/evidence-boundaries.md](../08_Protocol/evidence-boundaries.md)。
5. **代码与知识分离**：可复现诊断脚本统一在 `src/tools/diagnostics/`，映射见 [04_Diagnostics/README.md](../04_Diagnostics/README.md)；知识库不存放运行产物。
6. **旧文档已归档**：旧 `docs/knowledge/`、`docs/diagnostics/`、`docs/history/`、`docs/review.md` 与 manifest txt 已删除；原始历史文档、完整诊断报告、manifest 与旧 review 快照集中在本知识库的 `10_Archive/`（只读）。

## 与其他目录的关系

```text
docs/zznet-knowledge/   长期知识（中文正文 + metadata + English terms）
docs/zznet-knowledge/00_Index/current-state.md  当前状态、数字、风险与证据边界（现行记录）
docs/zznet-knowledge/10_Archive/  旧计划、审查、清单、路径对照与完整诊断报告（归档，只读）
experiments/            每次运行的 config.yaml / metrics.csv / notes.md（事实源）
results/                逐帧结果与诊断 JSON（不入库，磁盘事实源）
src/tools/diagnostics/  统一诊断/探针/审计代码
```
