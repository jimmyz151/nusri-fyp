---
id: KB-02-008
title: 几何监督、刚体约束与可微 PnP
category: 02_Literature
type: note
status: active
language: zh
created: 2026-12-19
updated: 2026-12-19
audience: [human, agent]
tags: [geometry-supervision, rigid-constraints, differentiable-PnP, BPnP, DSAC, reprojection, rigidity]
sources:
  - docs/IDEAS.md (git b1b4d85 / 2ee357b)
  - https://openaccess.thecvf.com/content/CVPR_2020/html/Chen_End-to-End_Learnable_Geometric_Vision_by_Backpropagating_PnP_Optimization_CVPR_2020_paper.html
  - https://openaccess.thecvf.com/content/CVPR_2020/papers/Brachmann_DSAC_-_Differentiable_CVPR_2017_paper.html
  - https://arxiv.org/abs/2007.14628
  - https://arxiv.org/abs/1812.11788
  - https://arxiv.org/abs/2104.02409
  - docs/zznet-knowledge/04_Diagnostics/p8-p10-p12.md
related:
  - 02_Literature/paper-index.md
  - 02_Literature/mechanism-index.md
  - 06_Hypotheses/candidate-innovations.md
  - 04_Diagnostics/p8-p10-p12.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: summary
---

# 几何监督、刚体约束与可微 PnP

> 本页聚焦“把几何/刚体/重投影信息用于训练或推理内部”的文献与机制，以及它们与 zznet strict inference contract 的关系。**任何 differentiable PnP / RANSAC 若进入推理路径，属于 solver 变更，必须单列扩展表，不能进主表**；仅作为训练 loss 时也必须证明推理仍是 plain EPnP + 全 11 点。

## 0. 结论先行

- **P10 诊断**（仓库内部）：冻结 v1.1 clean 全量中，刚体分量占误差能量约 61.8%（逐帧非刚体比例均值 50.8%），`>30°` 大误差更“刚体”（非刚体份额 31.9%）；非线性刚体拟合将 non-rigid 残差从 166,466→137,597 px²。**支持“整体刚体位姿/几何一致性”方向**，但仍有 35–50% 非刚体残差，需要局部关键点建模空间；这是相关/分解线索，不是因果证明。
- **外部机制支持**：keypoint→pose 误差传播损失（Linear-Covariance Loss）、重投影/几何自一致性（Keypoint Self-Consistency、BPnP）、可微 RANSAC（DSAC）、blind PnP 端到端（arXiv 2007.14628）、surface region attention（GDR-Net）、dense 2D-3D + refinement（EagerNet）、可见区域向不可见区域传播特征（GMA, P57）。
- **风险**：外部方法多在自然图像/不同 solver/不同 backbone 上检验；BPnP/DSAC 改变训练计算图或 solver；可微 PnP 若不改推理，必须保证 plain EPnP 路径不变；仓库 P8 显示“身份错配不是主瓶颈”，P10 显示误差有刚体结构，但尚无训练实验证明几何 loss 能降低 `E_q*`/`fail30`。

## 1. 论文 card：Keypoint→Pose 几何传播与重投影

### 1.1 Linear-Covariance Loss for End-to-End Learning of 6D Pose Estimation（ICCV 2023）

- **Link**：<https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_Linear-Covariance_Loss_for_End-to-End_Learning_of_6D_Pose_Estimation_ICCV_2023_paper.pdf>（IDEAS 既有引用；本轮未重新打开全文）
- **Idea**：从关键点误差如何传播到 PnP 位姿误差构造几何感知 loss；对关键点误差协方差/线性化传播建模，使 keypoint 回归按对 pose 的敏感度优化。
- **Reported numbers**（IDEAS 记录）：LM-O ADD(-S)：GDR-Net **62.20→66.48**、ZebraPose **76.90→78.06**。
- **Relevance**：与 P10 的刚体/局部残差分解呼应；可用于“哪些关键点联合错误对 EPnP 最敏感”的分析。
- **Not comparable**：LM-O、不同 backbone/solver/指标（ADD-S），不是 SPEED+ `E_q*`/`fail30`。

### 1.2 Detecting Pose Estimation Failures via Keypoint Self-Consistency（arXiv:2608.03516, 2026 preprint）

- **Link**：<https://arxiv.org/abs/2608.03516>（IDEAS 既有引用；preprint，需谨慎）
- **Idea**：用点间距离与重投影一致性识别位姿失败/错误；无需外部真值。
- **Reported numbers**（IDEAS 记录）：失败检测 AUROC 由置信度对照 **71.18→83.04**。
- **Relevance**：P8/P10 显示失败是主峰缺失/整体错误刚体位姿而非身份；自一致性可作为诊断或辅助 loss 线索，但检测 ≠ 定位改善。
- **Caveat**：preprint + 非 SPEED+ 协议；不可作为方法收益承诺。

### 1.3 Topological-Projection-Consistent Keypoint Extraction（Sensors 2026, 26(19):6079）

- **Link**：<https://www.mdpi.com/1424-8220/26/19/6079>（IDEAS 既有引用）
- **Setting**：极端光照空间目标；拓扑约束 + 3D 模板重投影监督。
- **Reported numbers**（IDEAS 记录）：旋转 RMSE：移除全局结构传播 **2.59°**、移除结构蒸馏 **2.34°**、完整模型 **2.05°**。
- **Relevance**：与 N6/L2（拓扑+重投影监督）及 D2/光照相关；但协议/指标不同，不能与 zznet `E_q*` 直接比。

## 2. 论文 card：可微 PnP 与可微几何优化

### 2.1 BPnP（Chen et al., CVPR 2020）

- **Citation**：Bo Chen, Alvaro Parra, Jiewei Cao, Nan Li, Tat-Jun Chin. *End-to-End Learnable Geometric Vision by Backpropagating PnP Optimization*. CVPR 2020. <https://openaccess.thecvf.com/content_CVPR_2020/html/Chen_End-to-End_Learnable_Geometric_Vision_by_Backpropagating_PnP_Optimization_CVPR_2020_paper.html>（本轮已核对摘要）
- **Mechanism**：基于隐函数微分（implicit differentiation），对一个“self-contained” PnP solver 精确、高效地反传梯度，像可微函数一样训练网络；可学习 camera intrinsics/extrinsics/3D structure；在 object pose 中结合 heatmap loss + 2D-3D reprojection errors 提升精度。代码 <https://github.com/BoChenYS/BPnP>。
- **与 zznet 的接口**：若把 BPnP 只作为训练期 loss（对网络预测的热图峰值坐标做可微 EPnP + 重投影误差），推理仍可保持 plain `cv2.solvePnP` all 11 points，**不违反 strict spnv3 inference contract**；但需确认梯度稳定性、数值与实现依赖。若把可微 solver 放入推理/替换解码，则属系统线单列。
- **未验证**：BPnP 在 SPEED+ / Tango / zznet 上没有已测证据；属于候选方法，不是已授权实验。

### 2.2 DSAC（Brachmann et al., CVPR 2017）

- **Citation**：Eric Brachmann, Alexander Krull, Sebastian Nowozin, Jamie Shotton, Frank Michel, Stefan Gumhold, Carsten Rother. *DSAC - Differentiable RANSAC for Camera Localization*. CVPR 2017. <https://openaccess.thecvf.com/content_cvpr_2017/html/Brachmann_DSAC_-_Differentiable_CVPR_2017_paper.html>（本轮已核对摘要）
- **Mechanism**：RANSAC 的 hypothesis selection 不可微；DSAC 用概率化 hypothesis selection 求 expected loss 梯度；直接最小化 RANSAC 输出 pose 的 loss。
- **与 zznet 的关系**：DSAC 改变 solver 训练/推理的鲁棒估计逻辑，属于 **system line / expanded solver**，不能进主表 plain EPnP；只作机制参考（若未来做鲁棒 solver 扩展表）。

### 2.3 Solving the Blind PnP Problem End-to-End with Robust Differentiable Geometric Optimization（arXiv:2007.14628）

- **Link**：<https://arxiv.org/abs/2007.14628>（本轮已核对摘要）
- **Mechanism**：无对应关系先验的 blind PnP；结合 Sinkhorn、top-k RANSAC、可微 PnP 做端到端全局优化。
- **Relevance**：展示可微几何优化与鲁棒 outlier 处理的结合；与 zznet 的固定 11 点对应/plain EPnP 相差较远，系统线参考。

### 2.4 DSNT / 可微坐标回归（Nibali et al., arXiv:1801.07372）

- **Link**：<https://arxiv.org/abs/1801.07372>（IDEAS 既有引用；Legrand 2025 使用）
- **Mechanism**：对 normalized heatmap 做 soft-argmax（期望坐标），得到可微 2D 坐标；Legrand 2025 KPN 用它连接 heatmap 与 keypoint loss。
- **与 zznet 的区别**：zznet 主表仍 argmax + DARK 解码（不可训练）；DSNT 若只用于训练 loss，需注意与推理 argmax 的 train-test mismatch；若改测试解码则属协议/解码变更（单列诊断），不能混主表。

## 3. 论文 card：几何引导、刚体/表面结构、dense correspondence

### 3.1 GDR-Net（CVPR 2021, arXiv:2102.12145）

- **Idea**：Geometry-Guided Direct Regression Network；预测 surface region attention / dense 2D-3D correspondences，几何引导回归。
- **Reported**（IDEAS 记录）：surface region attention 消融改善位姿；约 64 regions 后趋于饱和。
- **Relevance**：与 PAID-ViT / Legrand face segmentation / N1 的“推理内部保留预测表面区域”同源；仓库 v2.1/v2.2 surface fusion negative 是重要反证，但 N1 的“预测区域特征参与定位”尚未完整实现。
- **Not comparable**：dense correspondence / 不同 solver/数据集。

### 3.2 EagerNet（Ulmer et al., IROS 2023, arXiv:2303.13241）

- **Citation**：Maximilian Ulmer, Maximilian Durner, Martin Sundermeyer, Manuel Stoiber, Rudolph Triebel. *6D Object Pose Estimation from Approximate 3D Models for Orbital Robotics*. IROS 2023. <https://arxiv.org/abs/2303.13241>；代码 <https://github.com/DLR-RM/eagernet-speedplus>（本轮已核对摘要/正文）
- **Mechanism**：检测器给 RoI → asymmetric encoder-decoder 预测每像素 2D-3D correspondences（normalized object coordinates）+ pixel-wise coordinate error 以剔除坏 correspondences → 生成 multiple 6D pose hypotheses → probabilistic refinement 选最优；附加 surface region segmentation 辅助任务处理对称。
- **Numbers**：SPEED+ SOTA；SPEC2021 post-mortem winner；具体表值本轮未逐表提取。
- **Relevance**：SPEED+ 强基线；说明 dense correspondence + error map + 多假设可以处理 overexposure/high contrast/low SNR；其 pipeline 与 zznet 11-point heatmap + plain EPnP 不同，不能直接作为主表对照；对 N6 的“置信度/误差图”有启发。

### 3.3 EPnP（Lepetit et al., IJCV 2009）

- **Role**：标准 PnP solver；zznet strict spnv3 使用 plain EPnP + 全 11 点；不可筛点/拒识/RANSAC。
- **Boundary**：任何 solver 修改（multi-hypothesis、weighted、refinement、RANSAC）都必须作为扩展表单列，且需给原解码可比项。

### 3.4 Bechini et al. 2024（Tango 对称/多假设）

- **Link**：<https://www.paololunghi.com/uploads/bechini-robust-2024.pdf>（IDEAS 既有引用）
- **Idea**：分析 Tango 沿物体 ±Y 外观相似导致方向相反位姿解；用主要附件与多候选姿态缓解歧义，但 Figure 11 仍有对称性导致离群值。
- **Relevance**：S2/M2 失败形态背景；与 P8/P10 诊断一致（整体错误位姿/mirror ambiguity）；但 S2 附件身份已关闭，不可据此重启。

### 3.5 GMA（Shihao Jiang et al., ICCV 2021, P57）

| 项 | 内容 |
| --- | --- |
| Citation / 链接 | Shihao Jiang et al. *Learning to Estimate Hidden Motions with Global Motion Aggregation*. ICCV 2021. <https://arxiv.org/abs/2104.02409> |
| 发表年份 / 出处 | 2021，ICCV |
| 机制 | Self-Similarity、Global Feature Aggregation、Occlusion Reasoning |
| 核对位置 | 实验结果核验：Table 2；方法核验：Self-Similarity / Global Feature Aggregation / Occlusion Reasoning 机制 |
| 四级核验状态 | 论文发现 ✓；摘要核验 ✓；方法核验 ✓；实验结果核验 ✓（Table 2） |
| 实验依据 | 相对 RAFT：Sintel Clean AEPE **1.61→1.39**，Final **2.86→2.47**。光流跨任务数字，仅作机制参考。 |
| 核心思想 | 用自相似性在全局聚合可见区域的特征，向被遮挡/不可见区域传播运动信息，缓解遮挡下局部匹配缺失。 |
| 与 zznet 关联 | L2、N6、H2、H6；借鉴可见区域向不可见区域传播特征信息的机制。 |
| 证据边界 / 创新性边界 | 光流估计与 spacecraft pose 协议、输入、输出均不同，不能进入 zznet 主表；说明“可见→遮挡传播”已有机制先例，zznet 侧不能裸称 first；原 N6 五星推荐已撤回，剩余创新空间仍需查证。 |
| 与 N6 的关系 | P57 与 P58 Oberweger 一起构成“可见局部信息聚合/传播到遮挡处”的直接邻近机制；N6 原提案的核心机制存在高度重叠。 |

## 4. 论文 card：关系/协方差监督与鲁棒 PnP

| Paper | Mechanism | Reported / IDEAS evidence | Relevance to zznet |
| --- | --- | --- | --- |
| AAF（ECCV 2018, arXiv:1803.10335） | 像素间语义关系作训练监督、推理零开销 | Cityscapes→GTA5 相对 PSPNet mIoU +1.46%、平均像素准确率 +9.5% | 点对/面-点关系监督的机制来源；旧 L1-C/L2 参考 |
| Structured Knowledge Distillation（CVPR 2019, arXiv:1903.04197） | pixel-wise / pair-wise / holistic 三层监督 | 来自 IDEAS 既有引用（未复核表） | 把热图监督扩展为点对关系与整星结构；需合成真值构造 |
| Few-Shot Keypoint Detection with Uncertainty Learning（CVPR 2022） | 显式学习多个关联关键点的联合协方差 | IDEAS 记录；未复核表 | 对应多点联合风险 L1-B / 不确定性建模；与 P10 刚体误差关联 |
| Ferraz et al.（CVPR 2014） | PnP 内代数 outlier rejection | 测试条件下最高约 50% outlier correspondences | 系统线鲁棒 solver 参考；侵犯 plain EPnP 主表，须单列 |
| MAGSAC++（CVPR 2020） | 噪声尺度边缘化、IRLS、鲁棒核、多假设质量评估 | IDEAS 既有引用 | 系统线扩展 solver；主表不采用 |
| Bechini et al. 2024 | 多候选姿态与筛选 | 见 §3.4 | 系统线/S2 背景 |

## 5. 与仓库 P10 / P8 / P12 的关系

- **P10（刚体误差分解）**：`04_Diagnostics/p8-p10-p12.md` §P10。clean 全量：总误差能量 225.63 px²（2D RMSE 2.055 px），刚体 139.40 px²，非刚体 86.23 px²；总能量非刚体 38.2%（逐帧比例均值 50.8%）。`>30°` 3 帧更刚体（非刚体 31.9%）；`overexpose_shadow` total 8238 px²、刚性 5827 px²、非刚体份额 29.3%，fail30 5 帧中 4 帧非刚体 0.18–0.33。=> **严重失效更像整体错误刚体位姿**。
- **P8（身份 vs 定位）**：clean PCK@10 99.24%；Hungarian/匹配重分配提升 `<0.01 pp`；GT 重分配 `overexpose_shadow` `E_q*` 4.012→3.595（−0.417° [−0.879,−0.061]）但 fail30 5→5（0 救回）。=> **不是身份错配，是主峰缺失/定位错误**。
- **P12（层稳定性）**：`overexpose_shadow` Block 10 身份准确率 91.5→81.1%（−10.4 pp，CI [−11.6,−9.2]），Block 12 −6.7、final_ln −4.4；`kp_rel` 与误差 Spearman 随层升高（deconv2 0.95），但相关非因果。=> **末段特征退化是线索**；P6（已执行）显示固定 Probe 可解码性随深度单调上升、Block 12 失败点约 24% 可被浅层补回但逐帧救援有限。

## 6. 可证伪方法候选（未立项）

> 仅作为 `06_Hypotheses/candidate-innovations.md` 的文献补充，不授权训练。

| 候选 | 具体形式（示例） | 关键对照 / 否决条件 |
| --- | --- | --- |
| H1-A 重投影几何一致性训练 loss | 在训练中对预测热图（或可微 DSNT/peak 坐标）做可微 EPnP（如 BPnP/可微 solver），加入 2D-3D reprojection residual 或 Linear-Covariance 权重的 keypoint loss；推理仍 plain EPnP + all 11 points | 必须对比：普通 MSE、关键点加权 MSE、等参数容量对照；若只在自然合成改善、HIL 不退或 `E_q*`/fail30 无改善则否决；不得改变测试 solver/解码；需验证梯度稳定与成本 |
| H1-B 刚体/结构一致性正则 | 预测 11 点做全局刚体拟合，惩罚非刚体残差/重投影残差；只训练期 | 对照 random structure / broken correspondence / 同容量普通正则；若只降 non-rigid 但不降 `E_q*`/fail30 或 PcK 变差则否决 |
| 系统线 S2 鲁棒 PnP 扩展 | 用 robust PnP / multi-hypothesis / error map（Ferraz/MAGSAC/DSAC/Bechini/EagerNet 思想）回收离群点 | 单列扩展表，与 plain EPnP 原解码对比；不进主表；不能筛点/拒识堆指标 |
| 几何自一致性诊断 | 参考 Keypoint Self-Consistency，在合成 stress 上做失败检测/校准；仅诊断 | 不当作方法收益；只验证是否补充现有 P8/P10 指标 |

## 7. 缺口与待办

- **已核验**：BPnP/DSAC/blind-PnP/EagerNet 摘要与机制；P10/P8/P12 内部数据；P57 GMA 实验结果（Table 2：RAFT 1.61→1.39 / 2.86→2.47）与自相似性 + 全局特征聚合 + 遮挡推理机制（跨任务只作机制参考）。
- **既有引用待复核**：Linear-Covariance Loss、Keypoint Self-Consistency、Topological-Projection-Consistent、GDR-Net、AAF、Structured KD、Few-shot uncertainty、Ferraz、MAGSAC++、Bechini 的完整表号/数字。
- **novelty 检索**：`06_Hypotheses/novelty-review.md` 中 H1 仍为 `insufficient-search`；以上只是最近邻池，不是完整 citation chain。
- **权限**：任何 H1 方法训练/测试、或 solver 改动需用户确认；当前无实现、无结果、无授权。

## 8. 2026-12-19 补充：3D 方向热图、location maps 与中间层深监督

> 对应 Stage 4 v1.9 `midgeom_fixed` / `midgeom_camera`（`06_Hypotheses/middle-geometry-supervision.md`）；检索 cutoff 2026-12-19，完整 citation chain 仍待补，暂记 `insufficient-search`。以下为机制先例，不是同协议可比结果。

| 论文 | 机制 | 与 zznet 方案的关系 | 证据边界 |
| --- | --- | --- | --- |
| VNect（SIGGRAPH 2017, arXiv 1705.01583） | 2D 热图外每关键点预测 3 个 location maps（X/Y/Z），在 2D 峰值处读取 root-relative 3D 位置 | **Location Maps 已有先例**；本方案只把 3D 单位方向作为训练期中间层辅助监督，推理不读取、不增加输出通道 | 人体姿态/全卷积 CNN；不同数据集/协议/指标 |
| Monocular Total Capture（CVPR 2019, arXiv 1812.01598） | Part Orientation Fields：骨段单位方向写入 3 通道空间热图 | **3D orientation field 已有先例**；本方案为 keypoint-wise 方向通道 `G_i*d_i`，监督在 ViT Block 10，使用 GT 相机旋转 | 人体/骨段与拟合 pipeline；不同目标与协议 |
| Deep Supervision with Shape Concepts（DISCO, CVPR 2017） | 隐藏层依次监督 viewpoint/visibility/3D/2D keypoint 中间概念，加权反传作为正则 | **intermediate deep supervision 已有先例**；本方案是单一“关键点 3D 方向”概念 + 固定方向同容量对照 | VGG-like CNN + GAP/FC 侧输出；KITTI-3D 等 |
| Deeply-Supervised Nets（AISTATS 2015） | 每隐藏层 companion loss 直接塑造隐藏层特征 | 深监督一般机制来源 | 分类任务，非几何回归 |
| Optimizing Multi-Task Learning for Accurate Spacecraft Pose Estimation（arXiv 2410.12679, 2024） | spacecraft 多任务：direct pose/heatmap/bbox/seg；仅 heatmap 有正贡献，seg 退化 | 支持辅助任务需与目标几何一致；不支持普通分割辅助 | 自建合成数据、EfficientNet-B0、不同指标 |
| GAP-GDRNet（arXiv 2607.02360v4, 2026） | spacecraft 上 GDR-Net 风格 dense 2D-3D coordinate/mask/region 监督 + AFR/PGSA；无真实域 sim2real 声明 | 最接近 spacecraft 几何监督；监督在 dense coordinate/mask 输出端，ConvNeXt/GDR-Net/Patch-PnP，不同数据集/协议 | 自建 Blender 合成集 + T-LESS/LM-O；不能与 SPEED+ strict spnv3 混表 |

**分类**：location maps（VNect）、3D direction heatmap（POF）、intermediate deep supervision（DISCO/DSN）均为已有机制；本方案是这些机制在 spacecraft 11 点热图 + ViT-S/16 Block 10 上的新应用/组合；正式 novelty 分类仍为 `insufficient-search`，不提前宣称原创性。

## 9. 2026-12-20 补充：MiDGeom-C / MiDGeom-D 的机制先例

> 对应用户 2026-12-20 提供的两个 v2 候选方案；文献信息由用户提供，本地未重开全文，具体表号/数字待复核；均仅作机制参考，不是同协议可比结果。

| 论文 | 机制 | 与 zznet 候选的关系 | 证据边界 |
| --- | --- | --- | --- |
| VNect（SIGGRAPH 2017，P61）Eq.(1) | 使用 GT 热图对 3D 位置回归误差做空间加权 | **MiDGeom-C**（`G_i^2 ||V_i - d_i||^2`）的损失分解先例：把热图从“目标幅值”改为“空间权值”；本方案用于单位方向中间层监督而非 3D 坐标回归 | 人体 3D 姿态、全图 CNN；不同任务/指标；C 是否有效需本仓库 seed 2025 实验判定 |
| GDR-Net（CVPR 2021，P67） | allocentric rotation 表达处理放大后的 RoI 输入，讨论局部图像与旋转参考系的关系 | **MiDGeom-D** 的方向参考系动机先例；本方案把 viewpoint-aligned frame 用于关键点级 3D 方向训练期辅助监督（推理仍 EPnP） | 直接姿态回归、不同数据集/协议；不迁移收益幅度 |
| FastPose-ViT（WACV 2026，P68） | Apparent Rotation（Eq.8–12）构造视线修正旋转；Table 6 SPEED：Full absolute 7.2880° / Full relative 7.3396° / Cropped absolute 2.3778° / Cropped relative 0.4469° | 最接近的航天器“裁剪输入 + 视线相对旋转表达”先例；本方案将 `Q R u_i` 用于训练期方向监督，推理仍 11 点热图 + plain EPnP | 直接姿态回归；该表为 SPEED 上不同协议消融，不能直接外推到 strict spnv3 + EPnP；组合到关键点级中间层监督的原创性仍待完整 citation chain |

**Novelty 边界**：C 的 spatially weighted loss 与 D 的视线修正旋转均已有先例；本轮贡献候选是把它们用于 ViT-S/16 中间层关键点 3D 方向辅助监督的受控消融（C vs B 损失形式；D vs B 方向参考系；后续 E 为 C+D 组合），当前保持 `insufficient-search`，不写 first/novel。
