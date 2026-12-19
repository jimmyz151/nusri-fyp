---
id: KB-02-005
title: 已收集论文统一索引（Paper Index）
category: 02_Literature
type: catalog
status: active
language: zh
created: 2026-12-19
updated: 2026-12-19
audience: [human, agent]
tags: [paper-index, literature, prior-art, citations, bibliography]
sources:
  - "docs/IDEAS.md (git b1b4d85 / 2ee357b, recovered 2026-12-19)"
  - https://arxiv.org/abs/2409.11661
  - https://arxiv.org/abs/2110.03101
  - https://arxiv.org/abs/1812.11788
  - https://arxiv.org/abs/1812.02541
  - https://arxiv.org/abs/2406.11743
  - https://arxiv.org/abs/2303.13241
  - https://arxiv.org/abs/2606.11619
  - https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123510171.pdf
  - https://arxiv.org/abs/2112.01527
  - https://arxiv.org/abs/2104.02409
  - https://openaccess.thecvf.com/content_ECCV_2018/papers/Markus_Oberweger_Making_Deep_Heatmaps_ECCV_2018_paper.pdf
  - https://arxiv.org/abs/1610.01644
  - https://openaccess.thecvf.com/content/ICCV2021/papers/Ranftl_Vision_Transformers_for_Dense_Prediction_ICCV_2021_paper.pdf
related:
  - 02_Literature/mechanism-index.md
  - 02_Literature/keypoint-voting.md
  - 02_Literature/geometry-supervision.md
  - 02_Literature/illumination-generalization.md
  - 02_Literature/representation-learning.md
  - 02_Literature/citation-tracker.md
evidence_level: summary
---

# 已收集论文统一索引（Paper Index）

> **恢复说明（2026-12-19）**：上一轮清理根目录 `docs/IDEAS.md` 时，其中积累的文献引用未迁入知识库，造成文献资产丢失。本页与同目录专题页从 git 历史（`b1b4d85:docs/IDEAS.md`、`2ee357b:docs/IDEAS.md`、`0bf44d9:IDEAS.md`）恢复全部已收集引用，并在本轮用 WebSearch / WebFetch 核实了 PVNet、Hu、Gerard、Legrand、SPEED+、SPNv3、EagerNet、PAID-ViT、BPnP 等关键条目；未重新打开全文的条目明确标注“仓库既有引用”。
>
> **使用规则**：本索引只做统一登记与定位；论文 card、方法和数字必须在 [keypoint-voting.md](keypoint-voting.md)、[geometry-supervision.md](geometry-supervision.md)、[illumination-generalization.md](illumination-generalization.md)、[representation-learning.md](representation-learning.md) 中核对后再引用。数字必须带 Table/Section，并说明与 strict spnv3 / SPEED+ 是否 comparable；不可把不同协议的数字直接排名。
>
> **四级核验状态（自 P55 起明确标注）**：① **论文发现** = 已确认题目、作者、年份、出处与原始链接；② **摘要核验** = 已核对摘要级核心主张；③ **方法核验** = 已核对机制所在 Figure/Section/Architecture；④ **实验结果核验** = 已核对具体 Table 数字与设置。P01–P54 的旧 `核验` 列（已核对 / 既有引用 / 背景）保留原义。跨任务实验只作机制参考，不能进入 zznet 主表或当作同协议证据。

## 1. 主题图例

| 代码 | 主题 | 主要阅读页 |
| --- | --- | --- |
| KV | Keypoint voting / segmentation-driven keypoint | [keypoint-voting.md](keypoint-voting.md) |
| GS | Geometry supervision / rigidity / differentiable PnP | [geometry-supervision.md](geometry-supervision.md) |
| IL | Illumination / exposure / domain generalization | [illumination-generalization.md](illumination-generalization.md) |
| RL | Representation / ViT layers / keypoint representation | [representation-learning.md](representation-learning.md) |
| BM | Benchmark / anchor / baseline | [03_Benchmarks/model-comparison.md](../03_Benchmarks/model-comparison.md) |

## 2. 统一索引

> `核验` 列：`已核对` = 本轮打开摘要/正文/表格；`既有引用` = 仅来自 git 历史中的 IDEAS.md 引用，未在本轮重新打开全文；`背景` = 数据集/协议/背景锚点。`可比性` 列仅针对与 zznet strict spnv3 主表的关系。

### 2.1 基准、主复现目标与公开锚点

| ID | 论文 / 资源 | 年份 / 出处 | 链接 | 主题 | 核验 | 可比性与用途 |
| --- | --- | --- | --- | --- | --- | --- |
| P01 | SPNv3：Bridging the Domain Gap for Flight-Ready Spaceborne Vision | arXiv:2409.11661v2 (2025) | <https://arxiv.org/abs/2409.11661> | BM / RL | 已核对 | 主复现目标；Table 8 SPNv3-S/M/B；GT RoI + star metrics；与 zznet-S 直接可比 |
| P02 | SPNv2：Robust multi-task learning and online refinement for spacecraft pose estimation across domain gap | Advances in Space Research 73(11), 2024 | DOI 10.1016/j.asr.2023.03.036 | BM / IL / RL | 既有引用 | 前身方向；SPNv2 多任务 + ODR；历史 B 线背景 |
| P03 | SPEED+：Next-Generation Dataset for Spacecraft Pose Estimation across Domain Gap | IEEE Aerospace 2022, arXiv:2110.03101v2 | <https://arxiv.org/abs/2110.03101> | BM / IL | 已核对 | 数据集/协议来源；lightbox / sunlamp 定义、HIL 阈值、post-processing |
| P04 | PVNet：Pixel-Wise Voting Network for 6DoF Pose Estimation | CVPR 2019, arXiv:1812.11788 | <https://arxiv.org/abs/1812.11788> | KV / GS | 已核对 | 机制证据（Occlusion LINEMOD，RANSAC voting）；不与 SPEED+ 主表直接可比 |
| P05 | Segmentation-driven 6D Object Pose Estimation（Hu et al.） | CVPR 2019, arXiv:1812.02541 | <https://arxiv.org/abs/1812.02541> | KV / RL | 已核对 | 机制证据（segmentation + cell offset + confidence + PnP）；非 SPEED+ |
| P06 | Segmentation-driven Satellite Pose Estimation（Kyle Gerard, EPFL CVLAB） | Kelvins Day 2019 presentation | <https://indico.esa.int/event/319/attachments/3561/4754/pose_gerard_segmentation.pdf> | KV | 已核对 | 航天器 keypoint voting 早期工程实践；SPEED/SPEC2019；非严格可比 |
| P07 | End-to-end Neural Estimation of Spacecraft Pose with Intermediate Detection of Keypoints（Legrand et al.） | ECCV 2022 Workshops (2023), DOI 10.1007/978-3-031-25056-9_11 | DOI 10.1007/978-3-031-25056-9_11 | KV / RL | 已核对 | KDN(Hu)+PEM；SPEED 4.69° / 1.59% / 31 fps；非 SPEED+ 主表口径 |
| P08 | Domain Generalization for In-Orbit 6D Pose Estimation（Legrand et al.） | arXiv:2406.11743v2 (2025); JAIS 2025 | <https://arxiv.org/abs/2406.11743> | IL / KV / RL | 已核对 | SPEED+ 直接相关：face seg MTL、exposure/domain randomization、Table 3/4/5；HRNet+PEM，非 strict spnv3 |
| P09 | EagerNet：6D Object Pose Estimation from Approximate 3D Models for Orbital Robotics | IROS 2023, arXiv:2303.13241 | <https://arxiv.org/abs/2303.13241> | GS / IL / RL | 已核对 | SPEED+ 强基线（dense 2D-3D、误差图、多假设+PK refinement）；不同 architecture/solver |
| P10 | PAID-ViT：Precision-Aware Illumination-Disentangled Vision Transformer for Spacecraft 6D Pose Estimation | arXiv:2606.11619 (2026) | <https://arxiv.org/abs/2606.11619> | IL / RL | 已核对 | ViT patch 解耦 structure/illumination + foreground mask + uncertainty attention；不同 pipeline，不作主表数字 |
| P11 | A Survey on Deep Learning-Based Monocular Spacecraft Pose Estimation | arXiv:2305.07348 (2023) | <https://arxiv.org/abs/2305.07348> | BM | 已核对 | 背景综述；用于查同领域方法分类 |
| P12 | Church & Nikolian | arXiv:2609.26561v1 | <https://arxiv.org/html/2609.26561v1> | BM | 既有引用 | Table II/III 外部锚点；DeiT3 22M、DINOv3 840M；HIL disclosure |
| P13 | PRG-GDRNet | arXiv:2612.07141v1 | <https://arxiv.org/html/2612.07141v1> | BM | 既有引用 | Table 5 GT box / FCOS 对照；dense representation，协议参考 |
| P14 | arXiv:2602.04699（细粒度分割/零样本分割参照） | 2026 | <https://arxiv.org/abs/2602.04699> | BM / KV | 既有引用 | 仅来自 keypoints-line probe notes 的 Table I/III 对照；全图检测口径不可直接比 |

### 2.2 Keypoint voting 与 segmentation-driven pose

| ID | 论文 / 资源 | 年份 / 出处 | 链接 | 主题 | 核验 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| P15 | Wide-Depth-Range 6D Object Pose Estimation in Space（Hu et al.） | CVPR 2021 | DOI 10.1109/CVPR46437.2021.01561 | KV | 既有引用 | 由 Legrand 2025 参考文献 [32] 引出；广深度范围 keypoint 方法 |
| P16 | GKNet（航天器关键点图网络） | IFAC 2025, arXiv:2507.11077 | <https://arxiv.org/abs/2507.11077> | KV / RL | 既有引用 | Fig table III：去 GCN 后 RMSE 变差；Satellite02 改善最大；代码 github.com/Dongzhou-1996/GKNet |
| P17 | TokenPose | ICCV 2021, arXiv:2104.03516 | <https://arxiv.org/abs/2104.03516> | RL / KV | 既有引用 | 关键点 token 化 + 注意力点间关系 |
| P18 | METRO | CVPR 2021, arXiv:2012.09760 | <https://arxiv.org/abs/2012.09760> | RL | 既有引用 | Masked Vertex Modeling；Human3.6M MPJPE 61.0→54.0、PA-MPJPE 39.1→36.7 |
| P19 | Topological-Projection-Consistent Keypoint Extraction | Sensors 2026, 26(19):6079 | <https://www.mdpi.com/1424-8220/26/19/6079> | KV / GS | 既有引用 | 极端光照空间目标；拓扑 + 3D 模板重投影监督；旋转 RMSE 2.05° vs 无全局结构传播 2.59° / 无结构蒸馏 2.34° |
| P20 | SuperGlue | CVPR 2020, arXiv:1911.11763 | <https://arxiv.org/abs/1911.11763> | KV / RL | 既有引用 | 图匹配 + 自/交叉注意力 + dustbin；用于候选峰联合匹配思路 |
| P21 | PVSAR（可见面增强） | MDPI Aerospace 11(11):948 | <https://www.mdpi.com/2226-4310/11/11/948> | KV / IL | 既有引用 | 可见面增强相关工作；仅机制背景 |
| P22 | Wang et al.（细粒度分割 + 目标域自训练） | arXiv:2212.12103 | <https://arxiv.org/abs/2212.12103> | KV | 既有引用 | 在 IDEAS S2 中作为邻近工作；目标域自训练，与纯合成协议不同 |

### 2.3 Geometry supervision、rigid constraints、differentiable PnP

| ID | 论文 / 资源 | 年份 / 出处 | 链接 | 主题 | 核验 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| P23 | Linear-Covariance Loss for End-to-End Learning of 6D Pose Estimation | ICCV 2023 | <https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_Linear-Covariance_Loss_for_End-to-End_Learning_of_6D_Pose_Estimation_ICCV_2023_paper.pdf> | GS | 既有引用 | 从 keypoint 误差传播到位姿误差；LM-O ADD(-S)：GDR-Net 62.20→66.48、ZebraPose 76.90→78.06 |
| P24 | Detecting Pose Estimation Failures via Keypoint Self-Consistency | arXiv:2608.03516 (2026 preprint) | <https://arxiv.org/abs/2608.03516> | GS | 既有引用 | 点间距离 + 重投影一致性；失败检测 AUROC 71.18→83.04；preprint，需谨慎 |
| P25 | GDR-Net | CVPR 2021, arXiv:2102.12145 | <https://arxiv.org/abs/2102.12145> | GS / RL | 既有引用 | 表面区域注意力（surface region attention）；~64 regions 饱和；dense pose |
| P26 | BPnP：End-to-End Learnable Geometric Vision by Backpropagating PnP Optimization | CVPR 2020 | <https://openaccess.thecvf.com/content_CVPR_2020/html/Chen_End-to-End_Learnable_Geometric_Vision_by_Backpropagating_PnP_Optimization_CVPR_2020_paper.html> | GS | 已核对 | 隐函数微分反传 PnP；heatmap loss + 2D-3D reprojection loss；代码 github.com/BoChenYS/BPnP |
| P27 | DSAC：Differentiable RANSAC for Camera Localization | CVPR 2017 | <https://openaccess.thecvf.com/content_cvpr_2017/html/Brachmann_DSAC_-_Differentiable_CVPR_2017_paper.html> | GS | 已核对 | 概率化 hypothesis selection；RANSAC 可微；系统线参考 |
| P28 | Solving the Blind Perspective-n-Point Problem End-To-End With Robust Differentiable Geometric Optimization | arXiv:2007.14628 (2020) | <https://arxiv.org/abs/2007.14628> | GS | 已核对 | Sinkhorn + RANSAC + PnP；blind PnP；仅系统线/机制参考 |
| P29 | DSNT：Numerical Coordinate Regression with Convolutional Neural Networks | arXiv:1801.07372 | <https://arxiv.org/abs/1801.07372> | GS / RL | 既有引用 | 可微 soft-argmax coordinate transform；Legrand 2025 KPN 使用 |
| P30 | EPnP：An Accurate O(n) Solution to the PnP Problem | IJCV 2009 | DOI 10.1007/s11263-008-0152-6 | GS | 既有引用 | zznet 标准 solver；plain EPnP + all 11 points |
| P31 | Ferraz et al.：Very Fast Solution to the PnP Problem with Algebraic Outlier Rejection | CVPR 2014 | <https://openaccess.thecvf.com/content_cvpr_2014/papers/Ferraz_Very_Fast_Solution_2014_CVPR_paper.pdf> | GS | 既有引用 | PnP 内代数离群剔除，测试条件最高约 50% outlier；系统线 |
| P32 | MAGSAC++ | CVPR 2020 | <https://openaccess.thecvf.com/content_CVPR_2020/papers/Barath_MAGSAC_a_Fast_Reliable_and_Accurate_Robust_Estimator_CVPR_2020_paper.pdf> | GS | 既有引用 | 噪声尺度边缘化、IRLS、鲁棒核、多假设质量评估；系统线 |
| P33 | AAF：Adaptive Affinity Fields | ECCV 2018, arXiv:1803.10335 | <https://arxiv.org/abs/1803.10335> | GS | 既有引用 | 像素关系作训练监督；Cityscapes→GTA5 相对 PSPNet mIoU +1.46%、平均像素准确率 +9.5% |
| P34 | Structured Knowledge Distillation | CVPR 2019, arXiv:1903.04197 | <https://arxiv.org/abs/1903.04197> | GS | 既有引用 | pixel-wise / pair-wise / holistic 三层监督 |
| P35 | Few-Shot Keypoint Detection with Uncertainty Learning | CVPR 2022 | <https://openaccess.thecvf.com/content/CVPR2022/papers/Lu_Few-Shot_Keypoint_Detection_With_Uncertainty_Learning_for_Unseen_Species_CVPR_2022_paper.pdf> | GS / RL | 既有引用 | 关联关键点联合协方差 |
| P36 | Bechini et al.（Tango 对称/多假设鲁棒位姿） | 2024 | <https://www.paololunghi.com/uploads/bechini-robust-2024.pdf> | GS | 既有引用 | Tango ±Y 方向歧义、多候选姿态与附件；Figure 11 离群值 |
| P37 | Telling Left from Right：Geometry-Aware Semantic Correspondence | CVPR 2024 | <https://openaccess.thecvf.com/content/CVPR2024/papers/Zhang_Telling_Left_from_Right_Identifying_Geometry-Aware_Semantic_Correspondence_CVPR_2024_paper.pdf> | GS / RL | 既有引用 | 几何歧义子集 zero-shot 差约 20%、有监督仍差约 10% |
| P38 | Multi-task ablation（分割辅助收益有限/有害） | arXiv:2410.12679 | <https://arxiv.org/abs/2410.12679> | KV / GS | 既有引用 | 来自 IDEAS 反向论据；具体表格待重开核对 |

### 2.4 Illumination、exposure、domain generalization 与增强

| ID | 论文 / 资源 | 年份 / 出处 | 链接 | 主题 | 核验 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| P39 | Hide-and-Seek: A Data Augmentation Technique for Weakly-Supervised Localization and Beyond | arXiv:1811.02545 | <https://arxiv.org/abs/1811.02545> | IL | 已核对 | 随机擦除图像块，处理 under-exposed parts；Legrand 2025 使用 |
| P40 | PostLamp：Illumination-based data augmentation for robust background subtraction | SKIMA 2019 | DOI 10.1109/SKIMA47702.2019.8982527 | IL | 已核对 | 曝光增强来源（Legrand 2025 的 Exposure 启发于此） |
| P41 | DAI-Net：Boosting Object Detection with Zero-Shot Day-Night Domain Adaptation | CVPR 2024 | <https://openaccess.thecvf.com/content/CVPR2024/papers/Du_Boosting_Object_Detection_with_Zero-Shot_Day-Night_Domain_Adaptation_CVPR_2024_paper.pdf> | IL | 既有引用 | Retinex 分解 + reflectance 辅助分支；DARK FACE 原始 15.2%、直接合成低光 11.6%、+反射率分支 20.5% |
| P42 | Style augmentation（Jackson et al.） | CVPRW 2019 | arXiv:1809.05375 | IL / RL | 既有引用 | zznet `style-augmentation-master` 来源；legacy B/S 线增强链 |
| P43 | DeepAugment / The Many Faces of Robustness | ICCV 2021, arXiv:2006.16241 | <https://arxiv.org/abs/2006.16241> | IL / RL | 已核对 | CAE/EDSR 内部表征扰动；zznet DeepAugment 实现来源（Hendrycks et al.） |
| P44 | RandConv：Robust and Generalizable Visual Representation Learning via Random Convolutions | ICLR 2021, arXiv:2007.13003 | <https://arxiv.org/abs/2007.13003> | IL / RL | 既有引用 | 随机卷积纹理扰动；zznet RC_mix/RC 来源 |
| P45 | An Empirical Study of the Collapsing Problem in Semi-Supervised 2D Human Pose Estimation | ICCV 2021 | <https://openaccess.thecvf.com/content/ICCV2021/papers/Xie_An_Empirical_Study_of_the_Collapsing_Problem_in_Semi-Supervised_2D_ICCV_2021_paper.pdf> | IL / RL | 既有引用 | 弱/强增强视图热图对齐；COCO 1K 31.5→38.5 AP；对应 D1 一致性 |
| P46 | Improving Equivariance in State-of-the-Art Supervised Depth and Normal Predictors | ICCV 2023 | <https://openaccess.thecvf.com/content/ICCV2023/papers/Zhong_Improving_Equivariance_in_State-of-the-Art_Supervised_Depth_and_Normal_Predictors_ICCV_2023_paper.pdf> | IL / RL | 既有引用 | 显式 Equivariance Loss；边缘 8.14→6.35、法向 6.72°→6.47°、深度错误率 27.8%→25.0% |
| P47 | MonSter | CVPR 2025 Highlight, arXiv:2501.08643 | <https://arxiv.org/abs/2501.08643> | RL / IL | 既有引用 | DINOv2 Block 3/6/9/12 + DPT + Feature Transfer；N3-A 结构动机来源（已 negative） |
| P48 | Measuring Robustness to Natural Distribution Shifts | NeurIPS 2020, arXiv:2007.00644 | <https://arxiv.org/abs/2007.00644> | IL / RL | 既有引用 | 204 个 ImageNet 模型 × 213 种测试条件；合成扰动鲁棒性不必然迁移；审视 D2 压力集与真实域不一致 |

### 2.5 Representation learning、失败分析与统计

| ID | 论文 / 资源 | 年份 / 出处 | 链接 | 主题 | 核验 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| P49 | ViTPose：Simple Vision Transformer Baselines for Human Pose Estimation | NeurIPS 2022 | arXiv:2204.12484 | RL | 既有引用 | zznet-S heatmap head 来源；2 deconv + LayerNorm2d + GELU + 1×1 |
| P50 | R2D2：Repeatable and Reliable Detector and Descriptor | NeurIPS 2019, arXiv:1906.06195 | <https://arxiv.org/abs/1906.06195> | RL / IL | 既有引用 | 区分 repeatability 与 reliability；用于失败稳定性和歧义分析 |
| P51 | An Empirical Study of Example Forgetting during Deep Neural Network Learning | ICLR 2019, arXiv:1812.05159 | <https://arxiv.org/abs/1812.05159> | RL / IL | 既有引用 | 随机种子间困难样本稳定性；单 seed 平均 Pearson 0.892；5-seed 累计遗忘相关 0.976 |
| P52 | DeepAugment / style / RandConv 在 SPNv3 中的消融 | SPNv3 P01 Table 7 | <https://arxiv.org/abs/2409.11661> | RL / IL | 已核对 | SA/DA/RC 组合；Table 5 pretraining；Table 6 448/σ=2；Table 4 norm |
| P53 | Histogram Equalization（Legrand 2025 P08 Table 3） | arXiv:2406.11743v2 | <https://arxiv.org/abs/2406.11743> | IL / RL | 已核对 | KPN 输入直方图均衡：LB 6.20→4.32°、SL 8.55→6.94° |
| P54 | 5-class part mask / Legrand surface mask 数据集说明 | `src/AGENTS.md` / SPEED+ mask collections | `docs/zznet-knowledge/03_Benchmarks/speed-plus.md` | BM / IL | 内部记录 | part-level mask 与 Legrand surface mask 的类别、路径与用途 |

### 2.6 补充文献（P55–P60，2026-12-19）

| ID | 论文 / 资源 | 年份 / 出处 | 链接 | 主题 | 四级核验状态 | 关联 / 可比性与创新性边界 |
| --- | --- | --- | --- | --- | --- | --- |
| P55 | OCRNet：Object-Contextual Representations for Semantic Segmentation | ECCV 2020 | <https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123510171.pdf> | RL | 论文发现 / 摘要核验 / 方法核验（Fig. 3、§3.2–3.4）；实验结果核验：未登记 | N1、N6、H6；表面区域特征聚合与像素–区域注意力机制参考；语义分割跨任务，不可直接进主表，只能作机制证据 |
| P56 | Mask2Former：Masked-attention Mask Transformer for Universal Image Segmentation | CVPR 2022 | <https://arxiv.org/abs/2112.01527> | RL | 论文发现 / 摘要核验 / 方法核验 / 实验结果核验（Table 4c） | N1、N6、H6；预测表面掩码限制关键点查询注意力范围；COCO/ADE20K 跨任务，仅机制参考 |
| P57 | GMA：Learning to Estimate Hidden Motions with Global Motion Aggregation | ICCV 2021 | <https://arxiv.org/abs/2104.02409> | GS | 论文发现 / 摘要核验 / 方法核验 / 实验结果核验（Table 2） | L2、N6、H2、H6；自相似性 + 全局特征聚合 + 遮挡推理；光流跨任务，仅机制参考 |
| P58 | Oberweger et al.：Making Deep Heatmaps Robust to Partial Occlusions for 3D Object Pose Estimation | ECCV 2018 | <https://openaccess.thecvf.com/content_ECCV_2018/papers/Markus_Oberweger_Making_Deep_Heatmaps_ECCV_2018_paper.pdf> | KV | 论文发现 / 摘要核验 / 方法核验（Patch-based Heatmap + Heatmap Aggregation）；实验结果核验：未登记 | N6、L2、H2、H6；**N6 直接先例**：局部可见信息预测关键点并聚合热图；仅机制参考，非 SPEED+ |
| P59 | Linear Classifier Probes：Understanding Intermediate Layers Using Linear Classifier Probes | arXiv:1610.01644 (2016) | <https://arxiv.org/abs/1610.01644> | RL | 论文发现 / 摘要核验 / 方法核验（Layer-wise Probing / Linear Separability）；实验结果核验：未登记 | P6、P12、H3；为逐层可解码性探针提供理论依据；zznet 用非线性反卷积热图探针，测量能力不同，不能等同 |
| P60 | DPT：Vision Transformers for Dense Prediction | ICCV 2021 | <https://openaccess.thecvf.com/content/ICCV2021/papers/Ranftl_Vision_Transformers_for_Dense_Prediction_ICCV_2021_paper.pdf> | RL | 论文发现 / 摘要核验 / 方法核验（Fig. 1、Architecture、Reassemble）；实验结果核验：未登记 | N2、N3、P6、P12、MonSter；多深度 token 重组与逐级融合；P6 逐层可解码性不能否定联合多层特征互补性 |

> 说明：P22/P38/P15 等仅由历史 IDEAS 引用；如果投稿需要引用其具体数字，须重新打开 primary source 核对并记录 cutoff date。当前 `paper-index` 不替代 citation chain（见 [citation-tracker.md](citation-tracker.md)）。

### 2.7 补充文献（P61–P66，2026-12-19：方向热图与中间层深监督）

| ID | 论文 / 资源 | 年份 / 出处 | 链接 | 主题 | 四级核验状态 | 关联 / 可比性与创新性边界 |
| --- | --- | --- | --- | --- | --- | --- |
| P61 | VNect：Real-time 3D Human Pose Estimation with a Single RGB Camera | SIGGRAPH 2017, arXiv:1705.01583 | <https://arxiv.org/abs/1705.01583> | GS / RL | 论文发现 / 摘要核验 / 方法核验（§4.1 location maps）；实验结果核验：摘要级 | Location Maps 直接先例；本方案仅训练期 3D 方向辅助监督、推理不改；人体/CNN，不可比主表 |
| P62 | Monocular Total Capture：Posing Face, Body, and Hands in the Wild | CVPR 2019, arXiv:1812.01598 | <https://arxiv.org/abs/1812.01598> | GS / RL | 论文发现 / 摘要核验 / 方法核验（§4/Fig.2 Part Orientation Fields）；实验结果核验：摘要级 | 3D direction heatmap / POF 先例；本方案为 keypoint-wise 方向通道 + ViT Block 10 辅助监督；人体协议，不可比 |
| P63 | Deep Supervision With Shape Concepts for Occlusion-Aware 3D Object Parsing（DISCO） | CVPR 2017, arXiv:1612.02699 | <https://arxiv.org/abs/1612.02699> | GS | 论文发现 / 摘要核验 / 方法核验（§3.1 Eq.2）；实验结果核验：摘要级 | intermediate deep supervision 先例；本方案为单一几何概念 + fixed/camera 对照；KITTI-3D 等，不可比 |
| P64 | Deeply-Supervised Nets（DSN） | AISTATS 2015 | <https://proceedings.mlr.press/v38/lee15a> | GS | 论文发现 / 摘要核验 / 方法核验（§2.2 Formulation）；实验结果核验：未登记 | 隐藏层 companion loss 一般先例；分类任务，非几何监督 |
| P65 | Optimizing Multi-Task Learning for Accurate Spacecraft Pose Estimation | arXiv:2410.12679 (2024) | <https://arxiv.org/abs/2410.12679> | GS / KV | 论文发现 / 摘要核验 / 方法核验（§2.2/§3）；实验结果核验：Table 3/§4（仅 heatmap 正贡献，seg 退化） | spacecraft MTL 辅助任务选择证据；EfficientNet-B0/不同指标，不可比主表 |
| P66 | GAP-GDRNet：Geometry-aware monocular 6D pose estimation for spacecraft using synthetic geometric supervision | arXiv:2607.02360v4 (2026) | <https://arxiv.org/abs/2607.02360> | GS | 论文发现 / 摘要核验 / 方法核验（§3）；实验结果核验：Table 1–5（自建数据集） | 最接近 spacecraft 几何监督；dense coordinate/mask/region + Patch-PnP；不同 pipeline/数据集，无真实域 sim2real 声明；不可与 SPEED+ 混表 |

### 2.8 补充文献（P67–P68，2026-12-20：MiDGeom-C/D 先例）

| ID | 论文 / 资源 | 年份 / 出处 | 链接 | 主题 | 四级核验状态 | 关联 / 可比性与创新性边界 |
| --- | --- | --- | --- | --- | --- | --- |
| P67 | GDR-Net：Geometry-Guided Direct Regression Network for Monocular 6D Object Pose Estimation | CVPR 2021 | <https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_GDR-Net_Geometry-Guided_Direct_Regression_Network_for_Monocular_6D_Object_Pose_CVPR_2021_paper.pdf> | GS | 用户 2026-12-20 提供（allocentric rotation 处理放大 RoI）；本地未重开全文/数字待复核 | MiDGeom-D 的 viewpoint/allocentric 参考系先例；直接姿态回归，非关键点级中间层方向监督；不可直接比较 |
| P68 | FastPose-ViT：A Vision Transformer for Real-Time Spacecraft Pose Estimation | WACV 2026 | <https://openaccess.thecvf.com/content/WACV2026/papers/Ancey_FastPose-ViT_A_Vision_Transformer_for_Real-Time_Spacecraft_Pose_Estimation_WACV_2026_paper.pdf> | GS / spacecraft | 用户 2026-12-20 提供：Apparent Rotation Eq.(8)–(12)；Table 6 SPEED 消融 Full absolute 7.2880°、Full relative 7.3396°、Cropped absolute 2.3778°、Cropped relative 0.4469°；本地未重开全文，待复核 | 裁剪输入 + 视线相对旋转表达的直接航天器先例；直接姿态回归、不同 pipeline/协议；本方案用于训练期关键点级方向辅助监督 + EPnP，收益幅度不可直接迁移 |

## 3. 数字引用纪律（来自 research-protocol）

1. 外部数字必须带 **论文版本 + Table/Section**，并说明与 strict spnv3 / SPEED+ 是否可比。
2. 只从摘要/搜索 synthesis 得到的数字，入库时标注“检索摘要/待复核”，不得升级为已核对全文。
3. 外部非可比数字只能作为 **mechanism evidence**，不能进入本仓库主表。
4. 本仓库结果与外部结果分开陈述，禁止用不同数据集/不同指标排名。
5. `insufficient-search` 的方向不能写 novelty / first；见 [citation-tracker.md](citation-tracker.md)。

## 4. 恢复与维护

- 恢复来源：`git show b1b4d85:docs/IDEAS.md`、`git show 2ee357b:docs/IDEAS.md`、`git show 0bf44d9:IDEAS.md`；旧版 pool 已归档到 `10_Archive/IDEAS-pool_261218.md`。
- 新增论文：在本页登记 ID（顺延 P 编号），并在对应专题页写 card；mechanism 反向索引同步到 [mechanism-index.md](mechanism-index.md)。P55–P60 于 2026-12-19 补充：P55/P56/P59/P60 → `representation-learning.md`；P57 → `geometry-supervision.md`；P58 → `keypoint-voting.md`；四级核验状态按 §2 说明标注，跨任务实验只作机制参考。P61–P66 同日补充至 §2.7，动机与 card 汇总在 `geometry-supervision.md` §8（H1-geom-mid / v1.9 `midgeom_fixed` / `midgeom_camera`）。
- 删除政策：不得删除本页条目；过时/被撤回的结论在 card 中标记，不删除引用。
