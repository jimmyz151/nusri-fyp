---
id: KB-08-002
title: 评测口径、失败处理与统计速查
category: 08_Protocol
type: protocol
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [evaluation, protocol-A, statistics, bootstrap, McNemar, Holm, fail30, coverage]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - src/AGENTS.md
  - src/utils/metrics.py
  - src/engine/inference.py
related:
  - 08_Protocol/research-protocol.md
  - 01_Foundations/pose-and-metrics.md
  - 03_Benchmarks/speed-plus.md
evidence_level: primary
---

# 评测口径、失败处理与统计速查

## 1. 主表口径（Protocol A + standard solver）

- Input：GT RoI（11 GT keypoints min/max box → square → ×1.2 → 448）；`DATASET.ROI.BOX_SOURCE='keypoints'`；test `VAL_K=1.2` 硬锁。
- Model：single forward、single model、`TEST.HEAD=['heatmap']`；`POSE_PROTOCOL='spnv3'`；`HEATMAP_THRESHOLD=None`、`PNP_RANSAC=False`、camera rejection off；不受 CLI override 改变。
- Decode：all 11 peaks → UDP/DARK（sigma 2）→ 448 pixel → original pixel → plain EPnP；不筛点、不拒识、不 RANSAC、不 TTA。
- Weight：zznet-S 固定 `model_final.pth.tar`；历史 B 线 `model_best.pth.tar`。
- Domains：lightbox 6,740 / sunlamp 2,791 / synthetic 11,994，全部全量；不分域合并抵消。
- HIL thresholds：`<0.169°` zero angular、`<0.002173` zero normalized translation；synthetic raw values；`E_pose* = mean(e_q*[rad] + ē_t*)`。
- `fail30`：raw angular error strictly `>30°` share（count / full N）；旧文档中的 >10°/>90°/>150° 是描述量。

## 2. 失败/异常处理

- Rejections、PnP failures、non-finite outputs **count as failures**，留在 `n` 与 `fail30`；禁止填 0 或删除。
- 非有限 heatmap/score：strict spnv3 直接报错停止，不发布部分均值。
- Main table 要求 100% validity；invalid samples 单列；若覆盖不足，另报 valid-frame conditional mean、conditional F30、full-sample task failure rate（invalid 或 >30° / N）。
- Missing 数据写 `missing`；未跑 domain 保留行，不能省略。
- Protocol C 额外要求：detection recall、valid-pose coverage、valid-frame error、full-sample failure rate；misses/solve failures/non-finite 计 failures。

## 3. 统计规则

### 探索 vs 确认
- 方法探索：每 arm 单模型（seed 2025）判方向，不要求每 arm 多 seed；记录注明 single-model exploratory。
- 方法锁定后的正式确认：相同 3 seeds（2025/2026/2027）；核心 claim 预排 5 seeds。
- 不挑 best seed / epoch / weight；ensemble / TTA / target-domain adaptation 单列。

### 描述统计
- Per-seed raw values + diff；mean ± sample std（`ddof=1`）；旧表 `ddof=0` 对比前重算。
- 除 mean/median 外，重要结论看 tail：P95/P99、mean worst 5%、`>10°`/`>90°`/`>150°` counts、`fail30`。
- `fail30` 报 count、share、percentage-point change、relative drop。
- Localization/机制附加：PCK@0.05/@0.02/@5/10/20 px、per-frame RMSE、J6、J6×F30 2×2、candidate-peak spacing；segmentation 报告 per-class IoU / foreground mIoU / valid fraction；这些不替代主终点。

### 推断
- Per-domain 按 filename 对齐；连续指标 same-frame paired bootstrap：fixed seed、10,000 resamples、diff + 95% interval；先 per-seed diff 再平均；method/seed/same-image perturbation 一起采样。
- Binary events：per-seed rescued/newly-failed counts；exact McNemar（discordant pairs）；重复 seeds 不是独立样本。
- 多域/多终点：paired permutation test 按图像同步 swap 标签；Holm correction（family-wise error 0.05），4 endpoints = domain × primary endpoint。
- Common improvement：四个 domain × primary-endpoint diffs **全为负**才可称。
- External papers：只做 descriptive diff；不混协议/不 rank；不把 paper std 当 tolerance。

### 样本量/分层
- 极端 event（fail30 等低频）不能只凭 CI 宣称无效应；report power/事件数；必要时扩大帧数或压力强度。
- 分层（near-side、grazing、遮挡）报告 overlap/conditional rates；相关不等于因果。
- SHIRT：按 trajectory + continuous time blocks，报告 block length；不把帧当独立样本跨时间堆叠。

## 4. 成本与规模报告

- 区分 total/trainable/inference params；frozen weights、teachers/removed heads、retained auxiliary segmentation 都按规则计。
- 同设备（RTX 5090）/CPU/precision/software/batch=1；warmup 后 ≥500 frames、3 repeats；median/P95/peak memory/forward+solve counts/MACs/GPU·h。
- 分报 network forward 与 image-to-pose total latency；C 加 detection；cached-box 不能代替 system latency。
- `cost.json` 无 latency 时写 `missing`；不要用 Params 少代替 efficiency claim。

## 5. 常见错误清单

- ❌ 用 `heat_eR` / raw `eR` / `final_pose` 直接对 `E_q*` 比较。
- ❌ 把 synthetic validation（1,184 帧）当全量 11,994。
- ❌ reject 或 PnP 失败从分母删除、fill zero。
- ❌ 用 HIL 选权/选种子/调阈值后仍称 blind。
- ❌ 用压力集主门槛/否决或为人工 highlight/shadow 调参。
- ❌ 用单 seed 结果宣称跨 seed 稳健；把 D2-B Lightbox CI 含 0 写成“两域改善”。
- ❌ 把 `E_t*` 当独立 full-image translation 或 crop 常数。
- ❌ 混用 B 线 `final_pose`/`model_best` 与 S 线 `E_q*`/`model_final`。
