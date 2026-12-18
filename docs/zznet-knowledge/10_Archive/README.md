---
id: KB-10-000
title: 10_Archive 原始历史文档与旧快照索引
category: 10_Archive
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [archive, history, legacy-plans, superseded, diagnostics-full-report]
sources:
  - docs/history/
  - docs/diagnostics/README.md
  - docs/knowledge/
related:
  - 07_Decisions/decision-log.md
  - 05_Experiments/baseline-b.md
  - 05_Experiments/legacy-spnv3.md
evidence_level: historical
---

# 10_Archive 原始历史文档与旧快照索引

本目录保存原始历史文档、已被取代的计划与旧快照，均带 YAML metadata；正文保持原文（中文为主，保留英文术语），不做数字改写。归档正文中的相对链接沿用原文件布局（`docs/history/`、`docs/diagnostics/`），如需跳转请以原始路径或本知识库主题页为准。旧路径 `docs/history/`、`docs/diagnostics/`、`docs/knowledge/` 仍保留以兼容 README/AGENTS/实验笔记中的链接；**新知识以 `docs/zznet-knowledge/` 为准**，原始实验事实以 `experiments/` 与 `results/` 为准。

## 1. 已归档文档

### `10_Archive/history/`（原始历史文档副本）

| 文件 | 内容 |
| --- | --- |
| [history/INDEX.md](history/INDEX.md) | docs/history 原始索引 |
| [history/PATH-MAP_261214.md](history/PATH-MAP_261214.md) | 2026-12-14 分类后的旧→新路径对照（实验/配置/结果/代码） |
| [history/README-B-line_261213.md](history/README-B-line_261213.md) | B 线与 SPNv2 完整成绩表、结论、历史分支 |
| [history/TODO-SPNv3-S_261213.md](history/TODO-SPNv3-S_261213.md) | SPNv3-S 复现阶段服务器计划与预检记录 |
| [history/TODO-SPNv3-B_261213.md](history/TODO-SPNv3-B_261213.md) | SPNv3-B 服务器计划 |
| [history/review-SPNv3-B.md](history/review-SPNv3-B.md) | B 线代码审查与历史指标 |
| [history/review-zznet-S-full_261213.md](history/review-zznet-S-full_261213.md) | zznet-S 代码审查完整版（详细证据/推导） |
| [history/TODO-zznet-S-full_261213.md](history/TODO-zznet-S-full_261213.md) | zznet-S 计划完整记录（含预检、日志、归因） |
| [history/TODO-zznet-S-repro_261214.md](history/TODO-zznet-S-repro_261214.md) | 复现结项记录：三 seed、可靠性、集成、训练记录、关闭假设 |
| [history/TODO-zznet-S-stage1_261214.md](history/TODO-zznet-S-stage1_261214.md) | Stage 1 协议登记结项：A/B/C、solver、终点、arm、预算、失败处理、固定压力集 |
| [history/TODO-zznet-S-stage3_261215.md](history/TODO-zznet-S-stage3_261215.md) | Stage 3 简单对照结项：B0–B3、shift/noflip_shift/attw/attw12、v1.1 诊断 |
| [history/TODO-zznet-S-stage4-consistency_261216.md](history/TODO-zznet-S-stage4-consistency_261216.md) | Stage 4 表面一致性 C1/C2 结项（negative） |
| [history/TODO-zznet-S-stage4-structure_261216.md](history/TODO-zznet-S-stage4-structure_261216.md) | Stage 4 N2-A 多深度残差融合结项（negative） |
| [history/TODO-zznet-S-stage4-n3a_261217.md](history/TODO-zznet-S-stage4-n3a_261217.md) | Stage 4 N3-A 多深度金字塔融合结项（negative） |

### `10_Archive/diagnostics-full-report.md`

- 原 `docs/diagnostics/README.md` 原文（§0–§14，491 行，含所有诊断表格、数字、复现命令与限制）的归档副本；正文按原始版本保留，脚本路径是迁移前路径（见 `04_Diagnostics/README.md` 新路径映射）。

### 仍保留在旧路径的原始材料

| 路径 | 内容 | 说明 |
| --- | --- | --- |
| `docs/history/r2_261213_manifest.txt` | 2026-12-13 r2 归档代码锁定记录 | 非 Markdown 原始证据，留在旧路径；不在 KB 内以保持 Markdown-only |
| `docs/zznet_s_261213_manifest.txt` | zznet-S manifest（non-md） | 同上 |
| `docs/knowledge/` | 旧版 agent-facing English knowledge（INDEX、baseline-s/b、keypoints-line、preprocess-line、closed-directions、legacy-spnv2、research-protocol、server、tensorboard） | 作为历史/兼容入口保留；中文整理版已在 `00_Index`–`09_Paper` |
| `docs/diagnostics/README.md` | 完整诊断报告原文（现行入口） | 本目录有归档副本；主题摘要见 `04_Diagnostics/` |
| `docs/review.md` | 当前审查/数字/证据边界（现行） | 不属于历史归档；`00_Index/current-state.md` 为摘要 |
| `experiments/`、`configs/archive/`、`results/` | 每次实验原始记录、配置快照、逐帧结果 | 事实源；不在知识库复制 |

## 2. 历史中的关键决策（速查）

- SPNv2 方向放弃（UDP clean negative、ConvNeXt negative、SegROI 放弃、GTBBox 是 upper bound）。
- SPNv3 ViT-B v1→v3 找到 keypoint-RoI + σ=2 + per-sample aug 组合；v4/v5 及单变量多 negative；B 线 `zznet_baseline` 为历史默认。
- 两条并入支线（keypoints v1–v9.2、preprocess FG_LOCK）全部 negative/flat；原 worktree 2026-12-14 删除。
- S 线 `zznet-S-baseline` 冻结；Stage 1 协议登记；Stage 2 诊断与 S1 复核；Stage 3 `zznet_v1.1`；Stage 4 C1/C2/N2/N3 negative、K1 paused、D2-B 3-seed confirmed pending lock（2026-12-18 用户暂缓）。
- 详细时间线见 [07_Decisions/decision-log.md](../07_Decisions/decision-log.md)；方向状态见 [07_Decisions/closed-directions.md](../07_Decisions/closed-directions.md)。

## 3. 归档维护

- 归档文件只读，不回写；新版本通过知识库主题笔记/当前 doc 更新。
- 旧文档路径被 README/AGENTS/notes 引用时保持可用；若要清理旧副本，需先同步所有链接（包括 `experiments/**/notes.md` 与 `docs/review.md`）。
- 不在 KB 中存放 txt/json/png 等非 Markdown 基础格式；二进制/原始数据路径记录在对应主题笔记。
