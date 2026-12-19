---
id: KB-06-001
title: 候选创新清单（未立项）
category: 06_Hypotheses
type: note
status: draft
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [candidate-innovations, rigid-geometry, main-peak, feature-stability, occlusion, D2, status]
sources:
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - results/diagnostics/p8_identity/summary.json
  - results/diagnostics/p10_rigidity/summary.json
  - results/diagnostics/p12_layers/summary.json
  - results/diagnostics/p7_patch_phase/summary.json
  - docs/zznet-knowledge/07_Decisions/closed-directions.md
related:
  - 06_Hypotheses/motivation-and-novelty.md
  - 06_Hypotheses/open-questions.md
  - 07_Decisions/closed-directions.md
evidence_level: hypothesis
---

# 候选创新清单（未立项）

> 以下均**未获立项/未授权训练**。状态含义：`clue` = 只有诊断线索；`candidate` = 形式化候选；`evaluated` = 已通过实验（并注明状态）；`parked` = 暂停/不优先。所有候选需通过 `08_Protocol/research-protocol.md` 的假设/对照/novelty 要求。
>
> **2026-12-19 用户定调**：暂降多深度特征融合优先级；下一步研究重点为**深层特征如何形成正确的整体几何表征**（归入 H1，结合 P10/P6/P12 线索）。

## H1 · 刚体几何/全局姿态一致性（P10 线索）

- **Status**：**当前主线（用户 2026-12-19 定为下一步研究重点）**；v1.9 `midgeom_fixed` / `midgeom_camera` 已训练并完成三域测试（B 三 seed，`zznet_v2`）；2026-12-20 新增 v2 候选 MiDGeom-C（spatially weighted direction loss）与 MiDGeom-D（viewpoint-aligned direction），已通过 22 项工程验证并启动 seed 2025 训练（训练中，尚无结果）；完整方案见 [middle-geometry-supervision.md](middle-geometry-supervision.md)。
- **Evidence**：P10 clean 全量非刚体能量份额 38.2%（逐帧比例均值 50.8%）；`>30°` 3 帧更刚体（31.9%）；`overexpose_shadow` fail30 5 帧中 4 帧非刚体 0.18–0.33；GT 与 EPnP 初始化收敛同一解（分歧 1/16,599）。见 `04_Diagnostics/p8-p10-p12.md`。
- **Mechanism primitive**：网络输出的 11 个点应存在一个全局刚体位姿解释；非刚体残差和局部定位噪声导致整体姿态错误，尤其 severe failure。
- **Possible intervention**（仅示例，未设计）：
  - 研究深层特征（Block 10–12）如何形成整体几何表征：全局/刚体姿态信息在哪层、以什么形式出现、光照压力下为何整体位姿崩溃；
  - 训练期 differentiable geometry consistency / rigidity-aware loss（在现有 loss 内，不换 solver）；
  - 内部特征/坐标的全局姿态聚合或 consistency regularizer；
  - 推理仍 strict spnv3、11 heatmaps 到 plain EPnP；若需改 decode/solver，须单列扩展协议。
- **Expected signature**：`E_q*` / `fail30` 下降，尤其 near-side/stress；非刚体能量份额下降；不是仅 clean synthetic。
- **Competing mechanisms**：容量增加、额外参数正则、数据增强；必须同容量对照 / 随机结构 / broken correspondence。
- **Risks**：P10 仅相关/分解，非因果；几何 loss 可能压平定位细节；需确认不违反 strict inference contract。

## H2 · 主峰缺失/遮挡点定位（P8 + S1 线索）

- **Status**：clue。
- **Evidence**：P8 身份错配 <0.1%（clean u10 81 点/0.061%），Hungarian 重分配 PCK@10 提升 <0.01 pp，GT 重分配 `overexpose_shadow` fail30 5→5（0 救回）；S1 全量干净 20.0% 点被 ray occlusion，却占 >10 px 点 51.7%；附件是自身定位地标但非身份线索。
- **Mechanism primitive**：失败是主峰缺失/定位偏差，尤其遮挡与 near-side 多点共同失败；不是把通道分错 keypoint。
- **Possible intervention**：visible/occlusion-aware supervision、几何/可见面推断、局部/多峰可定位性（若用多峰须单列扩展）；不能只做 identity disentangling。
- **Expected signature**：PCK@10 / J6 / 主峰召回改善，继而 `E_q*`/`fail30`；注意 PCK 与 pose 的一致性。
- **Competing mechanisms**：容量、附加 mask label 信息、训练预算增加；必须与 plain seg / binary mask / structure broken 对照（见 research protocol）。
- **Risks**：旧 keypoints 线语义/部件监督（ViT-B）全 negative；`attw`/`attw12` negative；重新定义 L2 需要新可证伪假设。

## H3 · 末段 Backbone 表征稳定性（P12 线索）

- **Status**：clue。
- **Evidence**：P6（固定 Probe 可解码性随深度单调上升，block12 PCK@10 99.26%、block2 39.51%；深层失败点约 24% 可被浅层 ≤10 px 补回、约 42% 严格更优；Oracle clean `E_q` 0.444° vs block12 0.581°）；P12 `overexpose_shadow` 下 Block 10 身份准确率 91.5→81.1%（−10.4 pp，残差化 −8.9）；Block 12 −6.7、final_ln −4.4；`kp_rel` 与定位误差 Spearman 随层升高（deconv2 0.95），但相关性非因果。
- **Mechanism primitive**：光照压力使 Backbone 末段任务相关特征退化，局部性/方向性信息不稳定，导致多点错误。
- **Possible intervention**：稳定性正则、扰动鲁棒特征、层间 consistency；需证明因果，而非只增加正则。
- **Expected signature**：压力/真实域表征漂移下降且定位/pose 改善；clean 不退。
- **Risks**：P12 只测稳定性/身份近邻；P6 已执行，显示固定 Probe 下深层可解码性单调最强、点级互补约 24% 但逐帧救援有限、逐点选层 Oracle 增益温和（`04_Diagnostics/p6-design.md`）；特征漂移相关可能是结果而非原因；C1/C2（surface consistency）已 negative。

## H4 · Patch/空间敏感性（P7 H7-B）

- **Status**：parked / low priority。
- **Evidence**：实际 DARK `E_shift` 0.716 px vs 理想 0.000165 px；但 `E_loc` 平移增量小且不显著，`E_q*` 差 CI 含 0（Holm 不显著），fail30/PnP 失败 0；H7-A patch 边界效应不显著。
- **Mechanism primitive**：模型对微小空间位移的预测波动超出量化；但目前不放大为姿态失败。
- **Possible intervention**：Overlapping Patch Embedding、Stem 细节、平移等变、抗混叠/条件化空间解码器（均未立项）。
- **Decision**：按预登记规则**不自动触发**结构立项；除非新证据显示其影响姿态/域泛化。

## H5 · D2 surface-aligned local exposure

- **Status**：evaluated，3-seed confirmed，**pending user lock decision**。
- **Evidence**：`E_q*` 2.860 ± 0.043 / 3.425 ± 0.040（3 seeds）；Sunlamp −13.7% 三 seed CI 不含 0；Lightbox −2.8% CI 含 0；clean synthetic +5.1%；两套 stress sets 退化（辅助诊断，不否决）；surface-aligned recheck 不能解释 Sunlamp。
- **Mechanism primitive**：训练期物理表面 mask 对齐的局部曝光增强，模拟 surface-level illumination variation；非 test-time adaptation，推理零改动。
- **Risks / open**：证据只在 Sunlamp 稳健；Lightbox/合成/压力集不一致；HIL 为开发域；novelty 检索未系统完成（`insufficient-search`）；若锁定需披露单域效应和证据边界。

## H6 · 遮挡感知几何监督（重新定义 L2）

- **Status**：clue（旧 L2 定义被 S1 复核撤回）。
- **Evidence**：ray occlusion 点占 >10px 51.7%；旧“背面点”分组含 40% 遮挡；附件重加权 attw negative。
- **Possible intervention**：在 synthetic 训练中使用 ray/mesh visibility 或 surface mask 构造遮挡点目标/几何监督（需有同容量/复杂度对照）。
- **Risks**：keypoints 线语义监督 negative；必须确认不是简单 difficulty weighting；需要明确 mask/label provenance 与 inference 零改动。

## H7 · 其他已关闭/暂停方向（不重新立项）

| 方向 | 状态 | 原因 / 文档 |
| --- | --- | --- |
| C1/C2 surface cross-illumination consistency | negative | `07_Decisions/closed-directions.md` |
| N2 multi-depth residual fusion / N3 pyramid head | negative | 同上 |
| K1 weak-teacher distillation | paused | 同上；`04_Diagnostics/k1-diagnostics.md` |
| attw / attw12 | negative | 同上 |
| FG_LOCK / keypoints 多数路线 | negative / null | `05_Experiments/preprocess-line.md`、`keypoints-line.md` |

## 优先级判断（建议）

1. 先由用户决定 D2-B 是否锁定 / 进入 Stage 5（已有 3-seed 确认）。
2. **用户 2026-12-19 指定下一步重点**：深层特征如何形成正确的整体几何表征（H1 主线）；多深度特征融合暂降优先级（非关闭）。需先补 novelty 检索与最小可证伪 pre-diagnosis；H2 保留讨论，H3 需设计因果干预。
3. H4 当前证据不支持立项；H6 在旧 L2 与 keypoints 负结果下需非常谨慎。
