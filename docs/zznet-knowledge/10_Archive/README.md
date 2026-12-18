---
id: KB-10-000
title: 10_Archive 原始历史文档与旧快照索引
category: 10_Archive
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [archive, history, legacy-plans, superseded, diagnostics-full-report, manifest, review]
sources:
  - docs/zznet-knowledge/10_Archive/history/
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - docs/zznet-knowledge/10_Archive/r2_261213_manifest.md
  - docs/zznet-knowledge/10_Archive/zznet_s_261213_manifest.md
related:
  - 07_Decisions/decision-log.md
  - 05_Experiments/baseline-b.md
  - 05_Experiments/legacy-spnv3.md
evidence_level: historical
---

# 10_Archive 原始历史文档与旧快照索引

本目录保存原始历史文档、已被取代的计划与旧快照，均带 YAML metadata；正文保持原文（中文为主，保留英文术语），不做数字改写。旧路径 `docs/history/`、`docs/diagnostics/`、`docs/knowledge/`、`docs/review.md` 及两个 manifest txt 已删除，历史材料集中在本目录；归档正文中的相对链接沿用原文件布局，可能指向已退役路径，如需跳转请以原始路径（`docs/zznet-knowledge/10_Archive/...`）或本知识库主题页为准。**现行知识以 `docs/zznet-knowledge/` 为准**（现行状态见 `00_Index/current-state.md`），原始实验事实以 `experiments/` 与 `results/` 为准。

## 1. 已归档文档

### `10_Archive/history/`（原始历史文档副本）

| 文件 | 内容 |
| --- | --- |
| [history/INDEX.md](history/INDEX.md) | 原 `docs/history` 索引 |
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

### `10_Archive/IDEAS-pool_261218.md`

- 原 `docs/IDEAS.md`（2026-12-18 版本，git `b1b4d85`）原文归档；该文件是此前文献积累的恢复来源（PVNet、GDR-Net、MonSter、GKNet、TokenPose、METRO、PAID-ViT、PostLamp 等引用原在此处）。2026-12-19 已将文献整理到 `02_Literature/paper-index.md`、`mechanism-index.md` 及四个专题页；本副本只读保留，防止再次丢失。

### 清单与审查快照

| 文件 | 内容 |
| --- | --- |
| [r2_261213_manifest.md](r2_261213_manifest.md) | 原 `docs/history/r2_261213_manifest.txt`：2026-12-13 r2 归档代码锁定记录（哈希、环境、标签审计） |
| [zznet_s_261213_manifest.md](zznet_s_261213_manifest.md) | 原 `docs/zznet_s_261213_manifest.txt`：zznet-S-baseline 工作区代码/权重锁定与漂移记录 |
| [review-zznet-S_261218.md](review-zznet-S_261218.md) | 原 `docs/review.md` 在删除前的最终快照（2026-12-18）；现行状态见 `00_Index/current-state.md` |

### 不在知识库复制的原始材料

| 路径 | 内容 | 说明 |
| --- | --- | --- |
| `experiments/`、`configs/archive/`、`results/` | 每次实验原始记录、配置快照、逐帧结果 | 事实源；不在知识库复制 |
| `src/tools/diagnostics/` | 可复现诊断/探针/审计脚本 | 统一位置（旧 `src/tools/<name>.py` 路径已失效） |

## 2. 历史中的关键决策（速查）

- SPNv2 方向放弃（UDP clean negative、ConvNeXt negative、SegROI 放弃、GTBBox 是 upper bound）。
- SPNv3 ViT-B v1→v3 找到 keypoint-RoI + σ=2 + per-sample aug 组合；v4/v5 及单变量多 negative；B 线 `zznet_baseline` 为历史默认。
- 两条并入支线（keypoints v1–v9.2、preprocess FG_LOCK）全部 negative/flat；原 worktree 2026-12-14 删除。
- S 线 `zznet-S-baseline` 冻结；Stage 1 协议登记；Stage 2 诊断与 S1 复核；Stage 3 `zznet_v1.1`；Stage 4 C1/C2/N2/N3 negative、K1 paused、D2-B 3-seed confirmed pending lock（2026-12-18 用户暂缓）。
- 详细时间线见 [07_Decisions/decision-log.md](../07_Decisions/decision-log.md)；方向状态见 [07_Decisions/closed-directions.md](../07_Decisions/closed-directions.md)。

## 3. 归档维护

- 归档文件只读，不回写；新版本通过知识库主题笔记与 `00_Index/current-state.md` 更新。
- 旧路径已全部删除；新增/更新引用统一写 `docs/zznet-knowledge/` 下的现行路径，历史归档用 `docs/zznet-knowledge/10_Archive/` 下的路径。
- 不在 KB 中新增 txt/json/png 等非 Markdown 基础格式；原始证据清单已转为 Markdown 代码块归档。
