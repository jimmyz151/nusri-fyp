---
id: KB-07-000
title: 07_Decisions 技术路线决策索引
category: 07_Decisions
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [decisions, direction-status, paused, closed, negative, decision-log]
sources:
  - docs/zznet-knowledge/07_Decisions/closed-directions.md
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - docs/zznet-knowledge/10_Archive/history/
related:
  - 07_Decisions/closed-directions.md
  - 07_Decisions/decision-log.md
  - 06_Hypotheses/README.md
evidence_level: summary
---

# 07_Decisions 技术路线决策索引

| 文件 | 内容 |
| --- | --- |
| [closed-directions.md](closed-directions.md) | 方向状态记录（negative / null / falsified / paused / closed）、证据、教训与重开要求 |
| [decision-log.md](decision-log.md) | 时间线：baseline 冻结、v1.1、Stage 3/4 各臂、用户关键决定 |

## 权限与状态

- 方向状态定义与证据边界见 [closed-directions.md](closed-directions.md)。旧规则曾把 negative 自动记为 “closed”；按现行权限规则，**formal closing / method lock / stage advance / launching job 均需用户确认**。
- 一个 negative result 是有边界的记录，不是永久禁令；重开需要有新机制或不同可证伪前提，并记录原因。
- 2026-12-18 起 synthetic stress sets 仅辅助诊断，无否决权；不得为优化人工高亮/阴影分布而开发。
- 所有方向状态与决策应在同一轮更新到 `00_Index/current-state.md`、`decision-log.md`、`closed-directions.md` 与实验记录。
