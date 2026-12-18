---
id: KB-06-002
title: 研究动机与创新性评估
category: 06_Hypotheses
type: note
status: draft
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [research-motivation, novelty-assessment, prior-art, claims]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - 06_Hypotheses/candidate-innovations.md
  - 02_Literature/citation-tracker.md
related:
  - 06_Hypotheses/candidate-innovations.md
  - 06_Hypotheses/novelty-review.md
  - 09_Paper/contributions-and-claims.md
evidence_level: hypothesis
---

# 研究动机与创新性评估

## 1. 动机从哪里来

| 候选 | 直接动机 | 机制证据 | 证据层级 |
| --- | --- | --- | --- |
| H1 刚体几何 | P10 误差分解显示非刚体残差大，大误差更刚体 | 分解/相关性，非因果 | repo diagnostics |
| H2 主峰/遮挡定位 | P8 身份错配 <0.1%；S1 遮挡点占 >10 px 51.7% | 关联+条件统计 | repo diagnostics |
| H3 末段表征稳定性 | P12 Block 10–12 在压力下准确率下降/漂移相关 | 相关性 | repo diagnostics |
| H4 Patch sensitivity | P7 DARK E_shift 超量化对照 | 对照实验，但姿态影响不显著 | repo diagnostics |
| H5 D2-B | 由局部曝光物理/成像扰动动机 + 训练结果 | 3-seed HIL 单域稳健收益 | repo experiment |
| H6 遮挡监督 | S1 ray occlusion；旧 L2 撤回后的重构 | 诊断线索 | repo diagnostics |
| H7 已关闭方向 | 见 decisions | negative/null/paused | repo experiments |

## 2. 新颖性评估要求（来自 research protocol §2.1）

投稿/外部 claim 前必须完成：
1. **Mechanism decomposition**：setting/contract、failure mode + measurable signature、causal primitive、intervention、competing mechanisms。
2. **Systematic citation chain**：对每个 primitive 取 2–4 seed papers；backward（默认 2 hops）、forward cited-by、lateral co-citation/author/benchmark lineage；记录 seed→direction→hop→candidate→include/exclude→primitive；连续两轮无新增加可停止并记录饱和、cutoff、paper versions、unavailable channels。
3. **Closest-neighbor 比较**：3–5 篇最近 paper 比较 setting/input、supervision/data、mechanism、architecture/operation、inference contract、evaluation protocol、relation；给出分类 `direct-prior-art` / `same-mechanism-elsewhere` / `new-combination` / `new-mechanism` / `evidence-only` / `insufficient-search`。
4. 不得以 bare “first” 或“关键词没搜到”作为 novelty；cutoff 后工作算 concurrent work。

## 3. 当前 novelty 状态（诚实记录）

| 候选 | 分类 | 已做 | 缺口 |
| --- | --- | --- | --- |
| H1 刚体几何一致性 | `insufficient-search` | 仅 repo diagnostics；未做 citation chain | 需查 geometric consistency / differentiable PnP / pose refinement / keypoint rigidity 文献 |
| H2 主峰/遮挡定位 | `insufficient-search` | 仅 repo diagnostics + keypoints 线内部负结果 | 需查 occlusion-aware keypoint / visibility / part segmentation / multi-peak 文献 |
| H3 末段表征稳定性 | `insufficient-search` | 仅 P12 内部诊断 | 需查 corruption robustness / layer-wise probing / feature stability 文献 |
| H4 Patch sensitivity | `insufficient-search` | 仅 P7 内部诊断 | 与 ViT positional/anti-alias/patch embedding literature 对照；当前证据不支持立项 |
| H5 D2 surface-aligned exposure | `insufficient-search` | 仅 repo 实验与 D2/P5 诊断 | 需查 surface-aware photometric augmentation / illumination robustness / spacecraft masks 文献；不能宣称 first |
| H6 遮挡感知几何监督 | `insufficient-search` | S1/P10 线索；旧 keypoints 线 negative | 需查 visibility/occlusion foreground supervision、structure-from-visible 文献 |
| Solver/Protocol B/C | `insufficient-search` | 仅协议登记 | 未实现、未检索 |

## 4. 可写的 claim 边界（当前）

- **可以写（有 repo evidence，需限定）**：
  - 在 GT RoI + 11-point + strict spnv3 下，冻结 SPNv3-S 复现达成（lightbox 略高、sunlamp 优于论文）。
  - `zznet_v1.1` 相对冻结基线两域均值改善，但逐 seed 方向不一致（不可称稳定共同改善）。
  - D2-B 在 Sunlamp 三 seed 稳健改善，但 Lightbox 改善不确定、clean synthetic 退化、压力集退化（不可称整体收益）。
  - 诊断事实：身份错配不是主瓶颈；实际遮挡主导尾部；近侧视压力下多点共同失败；DARK/PnP 非主误差源。
- **不能写（证据不足/被撤回）**：
  - 两域同时优于论文（未成立）；
  - D2-B 是 overall cross-domain gain（仅 Sunlamp 稳健）；
  - 附件是竞争峰/身份线索（S2 关闭）；
  - “背面点退化/优先附件”旧 S1 结论（已撤回）；
  - 任何 novelty / first / SOTA claim（未系统检索）；
  - 全图/系统领先（Protocol C 未实现）；SHIRT/on-orbit（未执行/sealed）。

## 5. 证据边界与披露

- HIL 已用于 probes 与 D2-B 触发确认 → 所有 HIL-informed 决策披露为 development，不得称 blind。
- Synthetic stress sets 仅辅助诊断，不否决、不用于选权重/种子/阈值。
- 任何新假设/实验进入 06/05/07 记录前，需用户确认；不得自动推进阶段/锁定方法/关闭方向。
