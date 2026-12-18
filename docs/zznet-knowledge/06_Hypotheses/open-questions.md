---
id: KB-06-004
title: 开放问题与待确认事项
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [open-questions, decisions, stage4, protocol, evidence]
sources:
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - README.md
  - 07_Decisions/closed-directions.md
related:
  - 00_Index/current-state.md
  - 07_Decisions/decision-log.md
  - 09_Paper/missing-evidence.md
evidence_level: summary
---

# 开放问题与待确认事项

## A. 方法线与阶段决策（需用户确认）

1. **是否锁定 D2-B 为最终方法？** 证据：3-seed confirmed，Sunlamp 稳健（−13.7%，CI 不含 0），Lightbox CI 含 0，clean synthetic +5.1%，stress sets 退化（辅助诊断，无否决权），HIL 为开发域。若锁定：进入 Stage 5 的正式主表/ablation/efficiency/rescued-new failure/hard cases/negative results。
2. **若继续 Stage 4，选哪个主假设？** 候选：H1 刚体几何（P10）、H2 主峰/遮挡定位（P8/S1）、H3 末段表征稳定性（P12）；均需先补 novelty 检索与最小可证伪 pre-diagnosis。H4 当前不支持立项；K1 已 paused；C1/C2、N2、N3 已 negative。
3. **P6 逐层 decodability 已执行（2026-12-19）**：固定 Probe 可解码性随深度单调上升，Block 10/12 近完全可解码，逐层错误嵌套且 GT 逐点选层 Oracle 增益很小（`04_Diagnostics/p6-design.md`）。是否据此调整 H3 / 关闭多深度融合类方向，待用户确认。
4. **是否正式关闭/重开某些方向？** C1/C2→negative，N2/N3→negative，K1→paused；正式 closed 需用户确认；重开需新机制。
5. **D2-A 是否需要多 seed？** 目前只单 seed + 压力集改善；clean/HIL 未兑现，暂不推进；需用户明确。

## B. 诊断/机制问题

- **近侧视 F30 的因果**：2,048 帧压力集相关性强，但与投影面积、遮挡、距离混杂；需分层/干预实验才能声称因果。
- **刚体 vs 非刚体残差**：P10 刚体结构强，但非刚体 35–50% 仍存在；哪些非刚体来自关键点定义/part/遮挡，哪些来自网络定位误差？
- **遮挡点定位**：ray occlusion 占 >10px 51.7%，但如何在 strict inference contract 下利用？old keypoints seg supervision negative 给出警示。
- **P12 特征漂移因果**：漂移与误差相关但层接近输出单调上升；是否 Block 10–12 是原因还是结果？需要干预/消融。
- **D2-B 与 stress sets 不一致**：surface-aligned 压力集不能预测 Sunlamp；为什么压力集与真实域方向不一致？是分布 gap 还是光照统计差异？
- **D2-B 为什么 clean synthetic 退化却 Sunlamp 改善？** 目前无机制解释；不能把压力集退化当否决，也不能把 Sunlamp 改善当整体收益。

## C. 协议与论文缺口

- **Protocol B / C**：未实现；`E_t*` 不是 full-image translation 指标；系统级 claim 需 C 组。
- **SHIRT**：sealed，未推理；external validation 缺口。
- **第二目标**：SPEED-UE-Cube 未开始；SPE3R/PRISMA25 可选。
- **成本**：latency `missing`（同条件未测）；FLOPs 48.070G、Params 22.725M 已有；Stage-1 目标中 latency ≤15% 还需实测。
- **Novelty**：所有候选 `insufficient-search`；投稿前需补齐 citation chain。
- **Failed case / hard cases**：主表目前缺正式 Stage 5 的 rescued/newly failed、worst-5%、P95/P99、参数/延迟表（部分诊断有）。

## D. 记录/工程问题

- 部分历史 experiment 缺 `single_model.json`（如 noflip/keep/shift、attw/attw12）或 notes/metrics 格式旧；引用时以 `mean_performance.txt` / metrics.csv 为准并注明。
- 旧 `docs/knowledge/`、`docs/history/`、`docs/diagnostics/`、`docs/review.md` 已删除；历史原文归档在 `docs/zznet-knowledge/10_Archive/`，新工作以 `docs/zznet-knowledge/` 为准。
- 诊断代码已统一到 `src/tools/diagnostics/`；旧脚本路径需按 `04_Diagnostics/README.md` 更新。
- HIL 已接触与披露：任何后续开发必须继续记录 HIL-informed choice；HIL labels/images/statistics 不入训练。
