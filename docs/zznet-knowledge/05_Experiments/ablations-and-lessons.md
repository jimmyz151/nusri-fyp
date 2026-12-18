---
id: KB-05-009
title: 横向消融、对照与可复用经验
category: 05_Experiments
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [ablations, controls, lessons, negative-results, reproduction-experience]
sources:
  - docs/zznet-knowledge/07_Decisions/closed-directions.md
  - docs/zznet-knowledge/05_Experiments/keypoints-line.md
  - docs/zznet-knowledge/05_Experiments/baseline-s.md
  - docs/zznet-knowledge/05_Experiments/baseline-b.md
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
related:
  - 05_Experiments/baseline-s.md
  - 07_Decisions/closed-directions.md
  - 06_Hypotheses/README.md
evidence_level: summary
---

# 横向消融、对照与可复用经验

## 1. 单变量对照纵向汇总（基线与 v1.1）

| 实验/对照组 | 变量 | 相对对照结果 | 结论 |
| --- | --- | --- | --- |
| B0 `base` | frozen baseline seed 2025 | — | control |
| B1 `noflip` | CAE `SKIP_GLOBAL_FLIP=True` | LB −2.6%、SL −8.8%（vs B0） | 两域改善，并入 v1.1 |
| B2 `keep` | `KEEP_KEYPOINTS=True` | LB +3.0% / SL −5.0% | 方向相反，不推进；B3 未训练 |
| A1 `shift` | CAE `SHIFT_ONLY=False` | LB −4.3% / SL −5.5% | 两域改善，并入 v1.1 |
| `noflip_shift` | B1+A1 | LB −9.0% / SL −9.3% / SY −4.9% | `zznet_v1.1`；交互不稳健（sunlamp 差于加性预期） |
| `attw` / `attw12` | attachment loss weight 3.0 / 1.2 | 3.0 三域退化；1.2 LB 显著退化（+0.295° CI>0） | negative；不追加 1.05/1.1 |
| D2-A | random-region local exposure | 压力集改善，干净合成/HIL LB 退化 | 仅辅助诊断优势，无多 seed |
| D2-B | surface-aligned local exposure | 3-seed Sunlamp −13.7%（稳健）、LB −2.8%（CI 含 0）、SY +5.1%、压力集退化 | 待 lock 决定 |
| C1/C2 | surface cross-illumination consistency | C2/C1 两域无改善、SN E_pose 变差 | negative |
| N2 | multi-depth residual fusion | 三域全退化（+0.146/+0.200/+0.015°） | negative |
| N3 | multi-depth pyramid head | LB +0.306°、SL −0.068°、SY +0.026°；E_pose/E_t 两域变差 | negative |
| K1-A/B | weak-teacher KD λ=0.1/0.3 | HIL 两域退化、SY 仅 −0.01° | paused |

## 2. 跨线 negative / null 结果（不是永久禁令）

| 方向 | 证据 | 教训 |
| --- | --- | --- |
| 语义/部件辅助监督（keypoints v1–v5.2） | ViT-B 下无一路线超过 B-line default；最好仅 SL 单项好 | plain multi-task regularization 不足以改善 cross-domain |
| Surface feature fusion / local refinement | v2.1/v2.2/v7/v7.1/v91_resid 退化或 flat | 轻量局部残差不符合当前 recipe；需要新机制而非改权重 |
| Structure/layout prior | v6_dist/v6_layout/v8 layprior 全退化 | 需要新的可证伪形式；不能只调权重 |
| Mirror-peak rerank / single-point voting | hilcf: failure frames ~6 点同时无 8 px 候选；GT 选峰仍剩 35/19 帧 >30° | 前提“正确峰存在”不成立 |
| Backbone swap | DINOv3 best 仅 B-line level；LoRA/frozen base 崩坏；低 backbone LR 崩坏 | 不是 drop-in gain；scale/recipe 不同不可混表 |
| FG_LOCK | lightbox `E_q*` 28.89°（collapse） | synthetic validation 不能预警 real collapse |
| SPNv2 UDP / ConvNeXt / SegROI | UDP clean 对照无收益；换 backbone 无收益；SegROI 未跑通 | BN 口径/单变量干净是前提 |
| SPNv3 v4.1/v4.2/v4.4/v5 | 单变量或 bundle 多为 mixed/negative | 不要靠微调单键追论文残差 |
| 解码/求解修复 | DARK 差异 <0.02°；PnP 失败 0；reprojection 仅重度过曝+阴影 3.9% | 主误差在 heatmap 定位而非 decode/solver |
| 身份错配 / 镜像竞争（S 线 P8/P10/P12） | 身份错配 <0.1%；重分配无 fail30 救回；误差有强刚体结构 | 不优先做 identity disentangling；考虑刚体几何/表征 |
| 近侧视/压力集优化 | 近侧视 F30 是压力下多点共同失败；压力集与真实收益不一致（D2-B） | 不要拟合人工高光/阴影；HIL 用于实际跨域效果 |

## 3. 复现经验（B / S 线）

1. **先锁定协议再谈方法**：S 线冻结 baseline（GT RoI + strict spnv3 + 11 点 + UDP/DARK + plain EPnP）后，所有方法臂可比；不要把检测、solver、TTA、ensemble 混入主表。
2. **单变量对照有用但不要迷信单键**：B 线大量单变量效应多 ≤1σ；真正收益来自增强组合（v1.1 noflip+shift）或数据分布改变（D2-B Surface），且需多 seed 确认。
3. **均值由尾部撑起**：`>10°` 3.9% 帧贡献 ~42% `E_q`；必须同时看 `fail30`、median、P95；不能去掉失败帧。
4. **Synthetic validation 不是 real-domain 保证**：训练期 1,184 帧比全量乐观 19–23%；FG_LOCK 训练末轮 0.02 rad 仍导致 lightbox collapse。
5. **HIL 不是盲测**：一旦用 HIL 观察触发确认（如 D2-B），必须披露为 development domain，不得再声称未接触目标域。
6. **多 seed 与统计规则**：探索用单 seed 2025 判方向；正式确认统一相同 3 seeds；连续指标 paired bootstrap，二元 exact McNemar，多终点 Holm；旧 ddof=0 与新 ddof=1 不混。
7. **诊断归因先于结构**：S1 原“背面点退化”被 ray occlusion 复核撤回；任何机制归因先检查混杂（遮挡、batch 标签、subsample）。
8. **成本/协议透明**：Params / FLOPs / latency 如实报；latency missing 写 missing；≤25M 仅 small-model subgroup；扩展 solver 单列。
9. **记录可追溯**：每个实验保留 config/metrics/notes；缺失数字 `missing`；不要覆盖旧实验或编造数字。

## 4. 何时该重开/切换假设

- 旧的 negative 是 status（带 seed/domain/protocol/budget 边界），不是永久禁令；重开需要**新机制或可证伪形式**，并记录为何旧 negative 不适用。
- 正式关闭方向需用户确认；阶段推进、锁定方法、启动 training/test 也需用户确认。
- 当前最值得优先验证的线索（未授权，仅候选）：
  - P10 刚体几何一致性（非刚体残差 35–50%）；
  - P8 主峰缺失/定位错误（不是身份）；
  - P12 末段 Backbone 在光照压力下的表征稳定性；
  - D2-B 的 Sunlamp 稳健收益是否能在不退化干净合成/压力集的形式下保留（需用户决定锁定/继续）。
