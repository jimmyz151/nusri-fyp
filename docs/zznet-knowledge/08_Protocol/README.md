---
id: KB-08-000
title: 08_Protocol 评测标准、统计规范与证据边界索引
category: 08_Protocol
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [protocol, evaluation, statistics, evidence-boundary, server, tensorboard]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md
  - src/AGENTS.md
related:
  - 08_Protocol/research-protocol.md
  - 08_Protocol/evaluation-and-statistics.md
  - 08_Protocol/evidence-boundaries.md
  - 08_Protocol/server-and-tensorboard.md
evidence_level: summary
---

# 08_Protocol 评测标准、统计规范与证据边界索引

| 文件 | 内容 |
| --- | --- |
| [research-protocol.md](research-protocol.md) | 完整研究协议（中文版）：冻结对照、假设/claims、prior-art/novelty、数据职责、协议 A/B/C、指标/统计、目标/成本、阶段路线、规则同步 |
| [evaluation-and-statistics.md](evaluation-and-statistics.md) | 评测口径、指标、失败处理、种子/配对 bootstrap/McNemar/Holm 速查 |
| [evidence-boundaries.md](evidence-boundaries.md) | 证据边界：HIL 非盲、GT RoI、压力集、外部验证、披露与 provenance |
| [server-and-tensorboard.md](server-and-tensorboard.md) | 服务器环境、训练/测试命令、TensorBoard 标签/面板/回填与日志路径 |

## 优先级

当前用户消息 > `AGENTS.md` 四条安全不变量 > 目录 `AGENTS.md` > 角色 `.cursor/agents/` > `README.md` quick start。
本知识库用于解释和检索；现行状态以 `00_Index/current-state.md` 为准，若与 `experiments/` 数字或 `README.md` 冲突，按协议与原始记录执行并同步更新。

## 四条安全不变量（提醒）

1. 不覆盖已有 `experiments/<category>/<EXP_NAME>/` 或 `checkpoints/<EXP_NAME>/`。
2. 不提交 dataset、`checkpoints/`、`logs/`、`results/`、`.vscode/`。
3. 启动训练/test 前需用户确认；同一轮不要“问完就启动”；说明 EXP_NAME、config、GPU、exact command。
4. Agent 不读取/列出 `/opt/data/private/SPEED+` 下 image/mask/style/label 文件；只有已确认训练/test 进程可加载。

## 权限速查

| 动作 | 权限 |
| --- | --- |
| 读代码、查历史、重分析已落盘结果、查论文提假设、质疑结论、在已授权方法内完善实现 | Autonomous |
| 启动训练/test（含 1 epoch/subset/resume/full test）、改评测协议、正式关闭方向、锁定最终方法、进入下一阶段 | User confirmation |

本知识库/诊断脚本均属 no-training 分析；运行诊断脚本前同样不得读 raw dataset 文件（除非 job 已确认且符合诊断只读范围）。
