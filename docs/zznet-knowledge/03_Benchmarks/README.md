---
id: KB-03-000
title: 03_Benchmarks 数据集与模型对照索引
category: 03_Benchmarks
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [benchmark, SPEED+, SHIRT, SPEED-UE-Cube, model-comparison]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - src/AGENTS.md
  - experiments/INDEX.md
related:
  - 03_Benchmarks/speed-plus.md
  - 03_Benchmarks/shirt-and-other-datasets.md
  - 03_Benchmarks/model-comparison.md
evidence_level: summary
---

# 03_Benchmarks 数据集与模型对照索引

| 文件 | 内容 |
| --- | --- |
| [speed-plus.md](speed-plus.md) | SPEED+ 结构、split 数量、mask 集合、HIL 阈值、压力集与协议 |
| [shirt-and-other-datasets.md](shirt-and-other-datasets.md) | SHIRT ROE1/ROE2（sealed external validation）、SPEED-UE-Cube、SPE3R、PRISMA25 |
| [model-comparison.md](model-comparison.md) | Paper SPNv3-S/M/B、Church & Nikolian、PRG-GDRNet、本仓库 baseline/v1.1/D2-B 对照与可比性说明 |

## 使用边界

- **Lightbox / Sunlamp**：评价实际 cross-domain effect，两个 HIL 域已用于 probes，不是 blind test。
- **Synthetic Validation**：方法开发、收敛与合成机制诊断；训练期 10% 切片（1,184 帧）只用于曲线，不能充当全量验收。
- **Synthetic stress sets**：验证特定失效机制、解释模型行为；自 2026-12-18 起仅辅助诊断、无否决权；不得为拟合人工 highlight/shadow 分布而开发。
- **SHIRT**：方法冻结后的独立外部验证；仅支持 same-target trajectory transfer，不能称 cross-target 或 on-orbit。
- **原始数据访问**：`/opt/data/private/SPEED+` 的 image/mask/style/label 文件只能由已确认的训练/测试进程加载；Agent 不直接读取，清单/类别信息见 `src/AGENTS.md` §7–§8。
