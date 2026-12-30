---
id: KB-06-000
title: 06_Hypotheses 候选创新与研究动机索引
category: 06_Hypotheses
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-29
audience: [human, agent]
tags: [hypotheses, ideas, motivation, novelty, open-questions]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - docs/zznet-knowledge/07_Decisions/closed-directions.md
related:
  - 06_Hypotheses/candidate-innovations.md
  - 06_Hypotheses/novelty-review.md
  - 06_Hypotheses/open-questions.md
evidence_level: hypothesis
---

# 06_Hypotheses 候选创新与研究动机索引

> 本目录只记录候选、动机与审查状态；**不是立项、不是启动训练授权**。任何新实验/训练需用户确认，并遵守 `08_Protocol/research-protocol.md`（先登记假设、对照/消融计划、证据边界）与 `AGENTS.md` 安全不变量。

| 文件 | 内容 |
| --- | --- |
| [candidate-innovations.md](candidate-innovations.md) | 当前候选创新（含 evidence、falsifiable form、状态、风险） |
| [middle-geometry-supervision.md](middle-geometry-supervision.md) | **2026-12-19 Stage 4 v1.9 `midgeom_fixed` / `midgeom_camera`（B = `zznet_v2`）与 2026-12-20 v2 MiDGeom-C/D 方案**：Block 10 三维方向中间层深监督、spatially weighted loss、viewpoint-aligned 方向；假设、标签/旋转约定、损失、验证、风险与文献边界 |
| [midgeom-edge.md](midgeom-edge.md) | **2026-12-23 Stage 4 MiDGeom-Edge**：MiDGeom-H + 边扩展几何监督（`DIRECTION_LOSS edge_extended`）；假设、公式、配置隔离、自检与拟执行命令（仅实现，未训练） |
| [joint-q-failure-suppression.md](joint-q-failure-suppression.md) | **2026-12-22 Stage 4 v3 Joint-Q**：D2-B + 训练专用联合关键点失效抑制损失（`mse_joint_q`）；假设、公式、与历史负结果区别、消融/证伪、验证与拟执行命令（仅实现，未训练） |
| [approximate-symmetry-pair-r.md](approximate-symmetry-pair-r.md) | **2026-12-22 Stage 4 v3 pair-R**：D2-B + 近似对称点共享位置图与身份分配头（`R_ENABLE`）；假设、公式、通道/上下文、损失、证伪/消融、自检与拟执行命令（仅实现，未训练） |
| [pair-t-r-plus-midgeom-h.md](pair-t-r-plus-midgeom-h.md) | **2026-12-22 Stage 4 v3 Pair-T**：原始 Pair-R + 原始 MiDGeom-H 联合训练（`R_WITH_MIDGEOM_H`）；二因素设计、损失组合、配置隔离、自检与拟执行命令（仅实现，未训练） |
| [pair-s-context-conditioned-position.md](pair-s-context-conditioned-position.md) | **2026-12-22 Stage 4 v3 Pair-S**：Pair-R + 上下文条件化共享位置预测（`R_DYNAMIC_POSITION`）；假设、公式、初始化、配置隔离、自检与拟执行命令（仅实现，未训练） |
| [pair-split-affine.md](pair-split-affine.md) | **2026-12-23 Stage 4 Pair-Split / Pair-Affine**：共享位置解码器 + 独立空间身份解码或仿射身份场（`PAIR_VARIANT`）；假设、公式、配置隔离、自检与拟执行命令（仅实现，未训练） |
| [midgeom-pair-residual.md](midgeom-pair-residual.md) | **2026-12-23 Stage 4 MiDGeom-PairResidual**：原始 MiDGeom-H + 上下文条件成对残差修正（`PAIR_RESIDUAL`）；假设、公式、初始化、配置隔离、自检与拟执行命令（仅实现，未训练） |
| [midgeom-pair-geometry.md](midgeom-pair-geometry.md) | **2026-12-24 Stage 4 MiDGeom-PairGeometry / Pair-PairGeometry**：将 MiDGeom 辅助监督重组为 28 通道点对几何（`DIRECTION_LOSS pair_geometry`）；假设、公式、初始化、配置隔离、自检与拟执行命令（仅实现，未训练） |
| [midgeom-rotation-projection.md](midgeom-rotation-projection.md) | **2026-12-24 Stage 4 MiDGeom-RotationProjection**：MiDGeom-H + 主热图残差旋转投影监督（`ROTATION_PROJECTION_ENABLE`）；假设、公式、配置隔离、自检与拟执行命令（仅实现，未训练） |
| [midgeom-structural.md](midgeom-structural.md) | **2026-12-25 Stage 4 MiDGeom-Structural**：MiDGeom-H + 多深度局部自相似性结构方向监督（`STRUCTURAL_DIRECTION`）；假设、结构变换、配置隔离、自检与拟执行命令（仅实现，未训练） |
| [midgeom-cad-feedback.md](midgeom-cad-feedback.md) | **2026-12-26 Stage 4 MiDGeom-CADFeedback**：MiDGeom-H + Backbone Block 8/9 之间显式 CAD 留一几何反馈与相对深度修正（`CAD_FEEDBACK.ENABLE`）；假设、数学、配置隔离、自检（22/22）与拟执行命令（仅实现，未训练） |
| [midgeom-detail.md](midgeom-detail.md) | **2026-12-26 Stage 4 MiDGeom-Detail**：MiDGeom-H + 原图高分辨率 RGB 细节残差（`MODEL.HEAD.DETAIL_ENABLE`）：Decoder 语义门控 + 重叠可分离高通 + 零初始化投影；假设、设计、DARK 数学自检、成本与自检（23/23）、拟执行命令（仅实现，未训练） |
| [midgeom-cad-readout.md](midgeom-cad-readout.md) | **2026-12-26 Stage 4 MiDGeom-CADReadout**：MiDGeom-H + 独立 training-only Block 8 CAD 几何读出辅助头（`CAD_READOUT.ENABLE`，复用 CADFeedback 读出/坐标/深度/初始化/SmoothL1，无重建/差异热图/反馈注入）；假设、设计、配置隔离、自检（16/16）与拟执行命令（仅实现，未训练） |
| [midgeom-cad-decoupled.md](midgeom-cad-decoupled.md) | **2026-12-27 Stage 4 MiDGeom-CADDecoupled**：完整 MiDGeom-CADFeedback + 仅隔离 `L_read` 对 Backbone 直接梯度（`CAD_FEEDBACK.DECOUPLE_READOUT`，训练期同一 R 执行 `R(F8)` 几何反馈与 `R(F8.detach())` 独立读出监督，推理只走原反馈路径）；假设、公式、配置隔离、自检（13/13，含同权前向/梯度隔离/读出器梯度一致/反馈梯度连通）与拟执行命令（仅实现，未训练） |
| [midgeom-cad-voting.md](midgeom-cad-voting.md) | **2026-12-27 Stage 4 MiDGeom-CADVoting**：完整 MiDGeom-CADFeedback 仅替换粗坐标 q 全连接回归为 Z 上 32→33 空间投票（每关键点 score/offset_x/offset_y，784 位置 Softmax，无界 offset，token 坐标 [-13.5,13.5]）；深度支路保持原初始化；无额外监督/门控/热图融合，不叠加 CADDecoupled；自检（18/18）与拟执行命令（仅实现，未训练） |
| [midgeom-cad-partial.md](midgeom-cad-partial.md) | **2026-12-29 Stage 4 MiDGeom-CADPartial**：完整 MiDGeom-CADFeedback，仅将 `0.1 * L_read` 直接回到注入前 Block 8 `F8` 的梯度乘以 `READOUT_GRAD_SCALE=0.50`（同一读出器 R，`F_loss = detach(F8)+0.5*(F8-detach(F8))`，训练期 λ<1 读两次、推理一次）；无可学习参数/结构/损失改动；假设、文献边界、配置隔离、自检（16/16）与待确认命令（仅实现及无数据自检） |
| [midgeom-rotation-competition.md](midgeom-rotation-competition.md) | **2026-12-27 Stage 4 MiDGeom-RotationCompetition**：MiDGeom-H + 图像方向竞争与主热图头通道乘性调制（`ROTATION_COMPETITION.ENABLE`）：全局池化 `x[384]` → 有界 3×3 方向偏好 A 对 24 个固定 SO(3) 候选（`R=rotationmatrix.T`，`Q_k=R S_k`）做固定零标签 CE，零初始化 `gate(9→128)` 映射到 `1+gamma` 调制第二激活后 128 通道；无空间偏移/第二热图；新增 4,617 参数计入推理路径；自检（27/27）与拟执行命令（仅实现，未训练） |
| [midgeom-cross-match.md](midgeom-cross-match.md) | **2026-12-27 Stage 4 MiDGeom-CrossMatch**：MiDGeom-H + 训练专用跨视图关键点检索 KL（`CROSS_MATCH.ENABLE`，`TEMPERATURE 0.07`、`WEIGHT 0.03`）：主热图头第二次 GELU 后特征上按观测方向取 batch 内最近供体，源关键点双线性采样特征对供体全位置做温度缩放 cosine softmax，目标为供体归一化 GT 高斯热图；无可学习参数、推理不变；自检（26/26）、seed 2025 训练与三域测试已完成（negative），判读见 current-state |
| [fourier-amplitude-mix.md](fourier-amplitude-mix.md) | **2026-12-26 Stage 4 MiDGeom-FourierMix**：`zznet_v2`（MidGeom-B）+ 训练期 Fourier Amplitude Mix（RoI 裁剪后、RC_mix 前同 batch 供体幅度混合，保留源相位与标签，独立 RNG 流）；假设、公式、配置隔离、自检（16/16）、拟执行命令（仅实现，未训练） |
| [midgeom-zero-moment.md](midgeom-zero-moment.md) | **2026-12-29 Stage 4 MiDGeom-ZeroMoment**：MiDGeom-H + 训练增强 RC_mix 保持触发概率 0.50，仅触发且 k>1 时逐 [out,in] 空间核消除 x/y 一阶矩（保持核和与平方和/直流，投影不取随机数）；模型/损失/评测不变；假设、公式、配置隔离、文献边界、自检（13/13）与待确认命令（仅实现及无数据自检） |
| [pair-direction.md](pair-direction.md) | **2026-12-24 Stage 4 Pair-Direction**：原始 Pair-R + 动态身份向量点对方向监督（`R_DIRECTION_ENABLE`）；假设、公式、配置隔离、自检与拟执行命令（仅实现，未训练） |
| [pair-transport.md](pair-transport.md) | **2026-12-25 Stage 4 Pair-Transport**：Pair-R + 无序点对中点概率分布与双向空间证据传递（`R_TRANSPORT_ENABLE`）；假设、公式、配置隔离、自检与拟执行命令（仅实现，未训练） |
| [pair-complement.md](pair-complement.md) | **2026-12-25 Stage 4 Pair-Complement**：Pair-Transport + 互补身份感知证据传递（`R_COMPLEMENT_ENABLE`）；假设、公式、守恒/交换性质、配置隔离、自检与拟执行命令（仅实现，未训练） |
| [pair-midpoint.md](pair-midpoint.md) | **2026-12-25 Stage 4 Pair-Midpoint**：Pair-R + 训练专用无序点对中点 KL 监督（`R_MIDPOINT_ONLY`）；假设、公式、配置隔离、自检与拟执行命令（仅实现，未训练） |
| [motivation-and-novelty.md](motivation-and-novelty.md) | 各候选的研究动机、prior-art 检索与 novelty 评估状态 |
| [novelty-review.md](novelty-review.md) | Prior-art 检索协议、当前搜索记录与缺口（Citation tracker 对应页） |
| [open-questions.md](open-questions.md) | 尚未解决的诊断/方法/协议问题 |

## 假设来源与准入

1. **Published mechanism**：已打开论文验证的机制（如 UDP/DARK、surface consistency）。
2. **Project anomaly**：项目内反复出现、尚未解释的现象（如 tail-driven mean、near-side F30、D2-B Sunlamp vs 压力集不一致）。
3. **Physics / geometry / optimization**：由成像物理、几何或优化原理推导（如局部曝光、刚体几何约束）。

2026-12-23 起，新候选的稳定名称用方法系列名 + 机制描述，不再新造单字母代号；历史文件名与代号保留。对照见 `00_Index/glossary.md`。

每个候选需写清：
- **Setting & inference contract**：是否仍遵守 448 input / 11 points / UDP/DARK / plain EPnP / single-forward？
- **Failure mode / measurable signature**：预期改善哪个指标/哪些帧（`E_q*`、`fail30`、J6、PCK 等）。
- **Mechanism primitive & intervention**：具体改什么，为什么能影响 signature。
- **Competing mechanisms**：哪些其他机制可能产生同效（capacity、data augmentation、test-time adaptation 等）。
- **Falsifiable controls**：同容量对照、broken correspondence、random structure、普通 difficulty weighting 等。
- **Evidence level**：theory only / opened-paper external / repo recorded。
- **Novelty 分类**：`insufficient-search` 必须先补 citation chain，不能写 first。

## 当前候选总览（摘要）

| 候选 | 动机来源 | 机制线索 | 当前状态 | 优先级（建议，需用户定） |
| --- | --- | --- | --- | --- |
| 刚体几何 / 全局姿态一致性约束 → **深层特征形成正确整体几何表征** | P10 非刚体残差 35–50%、大误差刚体结构；P6 深层近完全可解码、浅层仅局部补点 | Block 10 关键点 3D 方向训练期辅助监督（A 固定方向同容量对照 / B GT 相机方向 / C spatially weighted / D viewpoint-aligned） | 用户 2026-12-19 定为**下一步研究重点**；B 三 seed 完成（`zznet_v2`）；C/D 已实现、验证 22/22，seed 2025 训练中（2026-12-20）；novelty `insufficient-search` | **高（当前主线）** |
| 关键点定位/主峰缺失而非身份 | P8 身份错配 <0.1%、失败帧 J6 | 改善主峰可定位性/遮挡点定位，不做 identity disentangling | P6 已执行（深层失败点约 24% 可被浅层补回，无法归因身份）；P12 线索；novelty insufficient | 待讨论 |
| 末段 Backbone 表征稳定性 | P12 Block 10–12 在压力下退化 | 特征稳定性/抗扰动，不改变 decode | 仅相关；未验证因果 | 待讨论 |
| Patch/spatial sensitivity（H7-B） | P7 actual DARK E_shift 0.716 px | 抗混叠/位置编码/解码器平滑等 | 现象确认；姿态影响小 | 低（当前证据不支持立项） |
| D2 surface-aligned exposure 的保留/改进 | D2-B Sunlamp 稳健但 LB/SY/压力集不一致 | 物理表面局部曝光分布 | 3-seed confirmed；待 lock 决定；novelty search 不足 | 由用户决定 |
| 遮挡感知监督 / 可见面推断遮挡点 | S1 ray occlusion 占 >10px 51.7% | 遮挡点定位/几何监督 | L2 旧定义被撤回；需新可证伪形式 | 待讨论 |
| 多深度头融合（N2/N3） | 中间层局部线索；P6 点级互补约 24%（逐帧救援有限）、Oracle 增益温和 | 多深度融合 | N2/N3 negative；**用户 2026-12-19 暂降优先级（非关闭）** | 低（暂降） |
| 弱教师蒸馏（K1） | P4 teacher under full aug 变差 | 弱教师/强学生 | paused by user | 暂停 |

## 规则提醒

- 历史 negative 只是 status，不是永久禁令；但重开需新机制或可证伪形式，正式关闭需用户确认。
- 合成压力集自 2026-12-18 起仅辅助诊断、无否决权；不得为优化 artificial highlight/shadow 而开发。
- SHIRT 在 method freeze 前 sealed；不得用它选方法/权重/阈值。
- 任何候选进入实验前，必须写明与当前 `zznet_v1.1` / D2-B 的状态关系，以及是否触发 HIL development 披露。
