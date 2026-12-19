---
id: KB-09-001
title: 论文贡献、主张与证据边界
category: 09_Paper
type: note
status: draft
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [paper, contributions, claims, claim-evidence, evidence-boundary]
sources:
  - README.md
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - docs/zznet-knowledge/00_Index/current-state.md
related:
  - 09_Paper/results-comparison.md
  - 09_Paper/missing-evidence.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: summary
---

# 论文贡献、主张与证据边界

## 1. 当前可主张的贡献候选

| # | 贡献候选 | 证据 | 状态 / 边界 |
| --- | --- | --- | --- |
| 1 | 冻结对照下复现 SPNv3-S，并给出跨域误差分解 | baseline 3-seed：3.088/4.062°，与论文 LB 不可分、SL 优于论文；诊断 S1/S2/P8/P10/P12 | 已达成；属 reproduction/analysis，不是方法创新 |
| 2 | 在 strict single-forward contract 下，训练增强控制 `zznet_v1.1`（noflip+shift）改善两域均值但逐 seed 不一致 | 3-seed 2.9423/3.9679°；逐 seed diff 方向不一致；与论文比均低于 | bounded claim；不能写稳定共同改善 |
| 3 | 诊断指出强度/可靠性失效机制：遮挡/近侧视多点失效、身份非主瓶颈、刚体结构、末段特征退化、DARK/PnP 非主因 | 04_Diagnostics 各报告（v1/v1.1） | 分析贡献；相关性非因果；需标明版本/seed/压力集边界 |
| 4 | D2-B surface-aligned local exposure 在 Sunlamp 三 seed 稳健改善，推理零改动 | 3-seed 2.860/3.425°；Sunlamp −13.7%（CI 不含 0）；Params/FLOPs 同 baseline；latency missing | **pending lock**；Lightbox CI 含 0、clean synthetic +5.1%、stress 退化、HIL 为 dev；不能写 overall |
| 4b | `zznet_v2`（MidGeom-B）在 D2-B 上增加训练期 Block 10 3D 方向中间层监督：Lightbox 三 seed 均改善、推理零改动 | 3-seed 2.7444±0.0232° / 3.4035±0.0854°；E_pose* 0.06439/0.07800；fail30 0.712%/0.884%；Params/FLOPs 同 baseline；latency missing | 当前方法线配方（2026-12-19 更新，未正式 lock）；Sunlamp 逐 seed 方向不一致且 E_pose* 均值略高，未做 paired bootstrap；不能写两域稳定共同改善 |
| 5 | 系统性的 negative results / 协议与统计规范 | B/S 线、SPNv2/SPNv3、keypoints/preprocess、C1/C2/N2/N3/K1/D2-A | 经验贡献；需注意旧 negative 的 recipe/backbone 边界 |

> 以上不是最终 paper claim；按 `08_Protocol/research-protocol.md` 每条 claim 需独立证据、对应比较与控制。H1/H2/H3 等候选创新尚未验证，不能列为贡献。

## 2. Claim-to-evidence 矩阵（操作化）

| 想说什么 | 必须比较什么 | 当前是否满足 | 证据不足时收缩 |
| --- | --- | --- | --- |
| 多点失误与严重失效相关 | full-domain cross table、conditional rates、重复 seeds/独立扰动、距离/投影大小分层 | 部分：S1/P8/near-side 诊断（v1 三 seed + v1.1 seed 2025）；因果未证 | 只写 co-occurrence |
| 关键点定位改善 | 同 crop、同 11 点、同解码；PCK/per-frame RMSE/point-group | 未系统做方法前后 PCK；P8/P7 是诊断 | 只报 pose gain（若 D2-B 有） |
| 语义/几何监督提供额外信息 | 同 backbone、supervision scope、view budget；binary/plain seg/structure transfer/broken correspondence | keypoints 线（ViT-B）negative；S 线无新 seg 方法 | 只 claim auxiliary 或归 capacity |
| 跨域精度与可靠性同时改善 | A 组、paired seeds、两域全量、两主终点、per-domain diff+uncertainty | v1.1 逐 seed 不一致；D2-B 仅 SL 稳健（LB CI 含 0；F30 汇总改善但 per-seed p 混合） | 指明单域/单终点；披露退化 |
| 对框偏差更鲁棒 | 同权重 Protocol B degradation curve + same-frame diff | 未实现 Protocol B | 不写 |
| 可迁移另一 trajectory | frozen weights SHIRT ROE1/ROE2 vs baseline | SHIRT sealed，未推理 | 不写 / 只写计划 |
| 效率/成本 | 同设备/边界；error、fail30、P95 latency、memory；同预算替代 | Params/FLOPs 有；latency missing；无完整 cost 表 | 只报 Params/FLOPs，无 efficiency claim |
| Full-image system 领先 | Protocol C 全图、detector、all samples | 未实现 | 不写 |

## 3. 当前可写 / 不可写措辞

### 可写（带条件）
- “Under Protocol A (GT RoI ×1.2) and strict spnv3, our reproduction of SPNv3-S yields lightbox 3.088° (not statistically separable from the reported 3.044°, t=+0.72) and sunlamp 4.062° (−7.1% vs reported 4.371°, t=−6.0).”
- “Relative to the frozen control, `zznet_v1.1` reduces three-seed mean `E_q*` by 4.7%/2.3%, but per-seed signs disagree on both HIL domains; synthetic improves on all three seeds.”
- “D2-B (surface-aligned training-time local exposure) improves Sunlamp `E_q*` by 13.7% across three seeds with pooled paired CI excluding 0; Lightbox CI includes 0, clean synthetic degrades by 5.1%, and both synthetic stress sets degrade. HIL was used to trigger confirmation, so it is a development domain.”
- “Diagnostics indicate that identity mismatch is not the dominant bottleneck; actual ray occlusion accounts for 51.7% of >10 px keypoint errors; near-side severe failures are multi-point failures under stress; DARK and EPnP are not the main error sources.”

### 不可写（直到证据补齐）
- “beats both domains” / “outperforms the paper on both lightbox and sunlamp” (did not hold)。
- “stable/common improvement on both domains” for `zznet_v1.1` (per-seed signs disagree)。
- “D2-B yields overall cross-domain gains” (only Sunlamp; LB CI includes 0; synthetic/stress degrade)。
- “blind evaluation” / “never touched target domain” (HIL used in probes/confirmation)。
- “identity disentanglement is the key” / “attachment is the competition cue” (S2/P8 contradict)。
- “backside points degrade structurally / prioritize attachments” (S1 recheck retracted)。
- “first / novel / SOTA” (novelty search insufficient)。
- “full-image / on-orbit / cross-target” (Protocol C/SHIRT/second target not done)。
- “`E_t*` measures full-image translation independently” (GT RoI caveat)。

## 4. 证据边界与披露

- HIL contact disclosure 见 `08_Protocol/evidence-boundaries.md` §4；论文方法/实验节需写明 Lightbox/Sunlamp 用于 probes 与 D2-B 触发确认。
- 缺失数字写 `missing`；不要用 estimates。
- 单 seed 探索 vs 3-seed 确认明确标注；ddof 说明（旧 ddof=0、新 ddof=1）。
- 领域不合并；`fail30` 与 `E_q*` 都报；tails（>10/>150、median/P95）作为分布证据。

## 5. 方法未锁定时的写作状态

- `zznet_v2`（MidGeom-B）已更新为当前方法线配方，但正式 lock / 进入 Stage 5 尚未确认；论文不能未经用户确认把它写成 final method，且须披露 Sunlamp 逐 seed 不一致及 `E_pose*` 均值略高等边界。
- Stage 5 未做：正式 confirmation 的 ablation、efficiency、rescued/newly failed、hard cases、negative results 尚未完整产出。
- Stage 6 未做：Protocol B/C、SHIRT、第二目标未执行。
