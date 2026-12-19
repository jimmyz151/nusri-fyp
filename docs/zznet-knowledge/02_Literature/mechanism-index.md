---
id: KB-02-006
title: 技术机制到论文的反向索引（Mechanism Index）
category: 02_Literature
type: catalog
status: active
language: zh
created: 2026-12-19
updated: 2026-12-19
audience: [human, agent]
tags: [mechanism-index, reverse-index, hypothesis, literature, prior-art]
sources:
  - docs/zznet-knowledge/02_Literature/paper-index.md
  - docs/IDEAS.md (git b1b4d85 / 2ee357b)
  - docs/zznet-knowledge/07_Decisions/closed-directions.md
related:
  - 02_Literature/paper-index.md
  - 02_Literature/keypoint-voting.md
  - 02_Literature/geometry-supervision.md
  - 02_Literature/illumination-generalization.md
  - 02_Literature/representation-learning.md
  - 06_Hypotheses/candidate-innovations.md
evidence_level: summary
---

# 技术机制到论文的反向索引（Mechanism Index）

> 用法：从“想解决什么机制问题”反查论文（P 编号见 [paper-index.md](paper-index.md)），再看本仓库对应的假设、诊断和已测状态。`仓库状态` 只引用已有记录，不表示授权新实验；正式立项/训练需用户确认。

## 1. 机制速查表

| 机制（英文 / 中文） | 相关论文（P 编号） | 仓库对应假设 / 诊断 | 仓库已测状态 / 边界 |
| --- | --- | --- | --- |
| Pixel-wise / cell-wise keypoint voting（像素/网格方向投票） | P04 PVNet、P05 Hu、P06 Gerard、P07 Legrand2023、P15 Hu2021、P58 Oberweger2018 | N6（原始提案 Cross-Surface Keypoint Voting，见 `keypoint-voting.md`）；旧 IDEAS S1/L2 | 原 N6 五星推荐已撤回（核心机制与 P58/P04–P07 高度重叠）；未实现；旧 keypoints 线局部残差/表面融合 negative；S1 复核后遮挡点成主要目标 |
| Patch-based heatmap prediction + heatmap aggregation（局部块热图预测与聚合） | P58 Oberweger2018 | N6、L2、H2、H6 | **N6 直接先例**；只作跨任务机制参考；未实现；不能据此写 novelty |
| Segmentation-driven keypoint regression（分割驱动关键点回归） | P05 Hu、P06 Gerard、P07 Legrand2023、P08 Legrand2025 | N6 / L2 / S3；P8/P12 | 旧 keypoints 线普通分割 v1–v5.2 全 negative（ViT-B）；Legrand 2025 在 HRNet+400 epochs 上 face seg 有收益，不能直接外推到 zznet-S |
| Surface / face-level auxiliary segmentation（面级语义监督） | P08 Legrand2025（Table 4）、P25 GDR-Net、P10 PAID-ViT | N1 / N6 / 旧 L1-C；C1/C2 | C1/C2 negative；keypoints v2 surfaces negative；Legrand 的 face seg 仅外部机制证据 |
| Part-level segmentation / identity（部件身份与对称） | P06 Gerard、P08 Legrand2025、P25 GDR-Net、P09 EagerNet、P36 Bechini | S2（已关闭） | S2 诊断关闭：附件不是竞争峰/身份线索；`attw` negative |
| Geometry-guided / surface region attention（几何引导表面区域注意力） | P25 GDR-Net、P10 PAID-ViT、P08 Legrand2025 | N1、旧 IDEAS S3 | keypoints v2.1/v2.2 surface fusion negative；N1 未实现 |
| Surface region feature aggregation / pixel-region attention（表面区域特征聚合与像素–区域注意力） | P55 OCRNet、P56 Mask2Former | N1、N6、H6 | 未实现；语义分割跨任务机制证据；不能直接推出 SPEED+ 收益 |
| Masked / mask-constrained cross-attention（预测表面掩码限制注意力范围） | P56 Mask2Former | N1、N6、H6 | 未实现；COCO/ADE20K Table 4c 只作机制参考；掩码质量与注意力范围限制未在 zznet 验证 |
| Visible-to-occluded / self-similarity global aggregation（可见区域向不可见/遮挡区域传播） | P57 GMA、P58 Oberweger2018、P04 PVNet、P05 Hu | L2、N6、H2、H6 | 未实现；GMA 光流跨任务、Oberweger 3D pose 局部块热图聚合；S1 实际遮挡点占 >10 px 的 51.7% |
| Reprojection / keypoint-to-pose geometry loss（重投影/几何传播） | P23 Linear-Covariance、P24 Keypoint Self-Consistency、P26 BPnP、P19 Topological-Projection | H1 刚体几何、P10 诊断 | 仅诊断线索（P10 非刚体残差 38–51%）；未实现训练方法 |
| Differentiable PnP（可微 PnP） | P26 BPnP、P27 DSAC、P28 Blind-PnP-Diff、P29 DSNT | H1 / 系统线 | 未实现；若用于训练 loss 需保持推理 plain EPnP；若改 solver 属系统线单列 |
| Rigid-body / pose consistency（刚体约束与姿态一致性） | P23、P24、P30 EPnP、P36 Bechini | H1 / P10 | P10：clean 非刚体能量 38.2%，大误差更刚体；尚未做因果/方法 |
| Dense 2D-3D correspondence + error map（密集对应与误差图） | P09 EagerNet、P10 PAID-ViT、P25 GDR-Net | 系统线 / N6 参照 | EagerNet 为 SPEED+ 强基线但 architecture/solver 不同；zznet 主表固定 11 热图 |
| Robust PnP / RANSAC / multi-hypothesis（鲁棒解算/多假设） | P27 DSAC、P31 Ferraz、P32 MAGSAC++、P36 Bechini、P09 EagerNet | 系统线 S1（旧）/ Protocol C | 标准协议固定 plain EPnP；扩展 solver 单列，不进主表 |
| Exposure augmentation（曝光增强，局部/全局） | P08 Legrand2025（Exposure/PostLamp）、P40 PostLamp、P39 Hide&Seek、P10 PAID-ViT、P41 DAI-Net | D2-A / D2-B、P5、D1-A | D2-B 3-seed Sunlamp 稳健但 LB CI 含 0、clean synthetic 退化、stress 退化；D2-A 仅压力集好 |
| Illumination-invariant / disentangled representation（光照解耦/不变表征） | P10 PAID-ViT、P41 DAI-Net、P08 Legrand2025（hist equalization）、P48 Measuring Robustness | H3 表征稳定性、D1 | C1/C2 surface consistency negative；PAID-ViT/DAI-Net 为外部机制证据，未实现 |
| Texture / style / random convolution augmentation（纹理/风格/随机卷积） | P42 StyleAug、P43 DeepAugment、P44 RandConv、P01 SPNv3 Table 7、P02 SPNv2 | baseline 增强链、Stage 3 noflip/shift | 已纳入 baseline；v1.1 = noflip + shift；FG_LOCK negative |
| Multi-task / auxiliary supervision（多任务辅助监督） | P08 Legrand2025（Table 4）、P38 multi-task ablation、P02 SPNv2、P10 PAID-ViT | C1/C2、keypoints line、N1 | keypoints 线普通分割/表面监督 negative；C1/C2 negative；Legrand 的 face seg 不同 recipe 有收益 |
| Cross-view / photometric consistency（跨视图/跨光照一致性） | P08 Legrand2025（implicit via DR）、P45 Semi-supervised pose collapsing、P46 Equivariance、P02 SPNv2 ODR | C1/C2、D1、D2 | C1/C2 negative；D1 尚未实现；D2-B 有局部曝光增益但不一致 |
| Equivariance / augmentation consistency（等变性与增强一致性） | P46 Equivariance、P45 Collapsing、P01 SPNv3 | D1-A/D1-B、H4 | Noflip/shift 已并入 v1.1；D1 余项未实现；P7 现象确认但姿态不显著 |
| Keypoint token / graph relation（关键点 token / 图关系） | P17 TokenPose、P18 METRO、P16 GKNet、P20 SuperGlue、P47 MonSter | N4（旧）、N3-A（已 negative）、H3 | N3-A/N2 negative；旧 v8_layprior、v91_resid negative；P8 身份非主瓶颈 |
| Masked token / part occlusion modeling（掩码 token / 遮挡建模） | P18 METRO、P05 Hu、P06 Gerard、P04 PVNet、P56 Mask2Former、P58 Oberweger2018 | N6、L2、H6 | 未实现；S1 复核显示实际遮挡点占 >10 px 的 51.7% |
| Layer-wise probing / representation analysis（逐层探针与表征分析） | P59 Linear Classifier Probes | P6、P12、H3 | 为 P6/P12/H3 提供理论依据；**线性分类探针 vs zznet 非线性反卷积热图探针测量能力不同**，不可等同 |
| ViT intermediate features / multi-depth fusion（ViT 中间层与多深度融合） | P01 SPNv3、P47 MonSter、P49 ViTPose、P10 PAID-ViT、P60 DPT | N2（negative）、N3（negative）、P6（已执行：深层单调可解码、点级互补约 24%）、P12 | N2/N3 三域退化或方向不一致（多深度融合 2026-12-19 暂降优先级）；P6 点级互补约 24% 但逐帧救援有限；P12 末段 Block 10–12 有稳定性线索但非因果；DPT 仅跨任务机制证据，P6 不否定联合多层特征互补性 |
| Failure detection / uncertainty（失败检测/不确定性） | P24 Keypoint Self-Consistency、P35 Few-Shot Uncertainty、P50 R2D2、P51 Example Forgetting | P8/P10/P12、M1/M2（旧） | 诊断显示身份非主瓶颈、误差有刚体结构；未实现不确定性方法 |
| Boundary / shape supervision（边界与形状监督） | P08 Legrand2025（face seg）、P05 Hu、P10 PAID-ViT（coarse mask） | keypoints v5_boundary（negative）、D2-B mask | keypoints v5 仅 Sunlamp 单项好、Lightbox 差；不直接支持 |
| Domain randomization / dataset anchor（域随机化/数据集锚点） | P03 SPEED+、P08 Legrand2025、P09 EagerNet、P12 Church、P13 PRG-GDRNet、P48 Measuring Robustness | D2、stress sets、HIL 披露 | SPEED+ 解释 lightbox/sunlamp 与阈值；压力集 2026-12-18 起无否决权；HIL 非盲测 |
| Relation supervision / structured loss（点关系与结构化监督） | P33 AAF、P34 Structured KD、P35 Few-shot covariance、P24 self-consistency | 旧 L1-A/B/C、M1、P10 | 旧 IDEAS 方向池候选；未实现；与 keypoints 线 negative 区分 |
| Location maps / 3D direction heatmaps / intermediate deep supervision（位置/方向热图与中间层深监督） | P61 VNect、P62 Monocular Total Capture（POF）、P63 DISCO、P64 DSN、P65 Evangelisti 2024、P66 GAP-GDRNet、P67 GDR-Net、P68 FastPose-ViT、P01 SPNv3 | H1-geom-mid / v1.9 `midgeom_fixed` / `midgeom_camera`；v2 MiDGeom-C（spatially weighted loss）/ MiDGeom-D（viewpoint-aligned direction）（`06_Hypotheses/middle-geometry-supervision.md`） | B 三 seed 完成（2026-12-19）；C/D seed 2025 于 2026-12-20 启动训练；C/D 工程验证 22/22 通过；推理零改动；novelty `insufficient-search` |

## 2. 按“仓库当前问题”反查

| 当前问题 | 先读机制 | 论文入口 | 仓库证据入口 |
| --- | --- | --- | --- |
| 遮挡/近侧视下多点同时失效，如何从可见部分补回？ | keypoint voting、patch heatmap aggregation、visible-to-occluded propagation、masked attention、part/face semantics、topology/reprojection | P04、P05、P06、P07、P08、P18、P19、P55、P56、P57、P58 | `04_Diagnostics/s1-visibility.md`、`near-side.md`、`p8-p10-p12.md` |
| 为什么 P10 说大误差更像整体错误刚体位姿？ | rigid geometry、reprojection loss、differentiable PnP | P23、P24、P26、P27、P28、P30 | `04_Diagnostics/p8-p10-p12.md`（P10） |
| D2-B Sunlamp 改善但 clean/stress 不一致，文献怎么看？ | exposure augmentation、illumination disentanglement、distribution shift robustness | P08（Table 3/4/5）、P10、P40、P41、P48 | `04_Diagnostics/illumination-d2.md`、`07_Decisions/closed-directions.md` |
| 为什么 C1/C2 一致性 negative 但 Legrand face seg 有效？ | multi-task vs consistency、backbone/epochs/labels 差异 | P08（Table 4）、P38、P02 | `07_Decisions/closed-directions.md` C1/C2；`04_Diagnostics/illumination-d2.md` |
| 为什么 N2/N3 多深度融合 negative？ | ViT intermediate token reassembly、progressive fusion、representation | P01、P47、P49、P10、P60 DPT | `04_Diagnostics/p8-p10-p12.md`（P12）、`07_Decisions/closed-directions.md` N2/N3 |
| P6 逐层可解码性如何解释，能否否定多层融合？ | layer-wise probing、linear separability、multi-depth token reassembly | P59、P60、P47 | `04_Diagnostics/p6-design.md`、`p8-p10-p12.md` |
| 关键点身份 vs 定位，哪个是瓶颈？ | keypoint token/graph、identity/part supervision、failure detection | P16、P17、P20、P24、P35 | `04_Diagnostics/p8-p10-p12.md`（P8） |
| 是否有可用的文献动机做局部/表面曝光增强？ | PostLamp、Hide&Seek、face seg、domain randomization | P08、P39、P40、P10 | `04_Diagnostics/illumination-d2.md`、`05_Experiments/baseline-s.md`（D2） |
| 中间层几何监督/3D 方向热图有哪些先例，novelty 边界？ | location maps、Part Orientation Fields、intermediate deep supervision、spacecraft geometry supervision | P61、P62、P63、P64、P65、P66、P01 | `06_Hypotheses/middle-geometry-supervision.md` §7、`02_Literature/citation-tracker.md` §3.1 |
| 下一步如果做几何监督/可微 PnP，风险在哪里？ | BPnP/DSAC/blind PnP、reprojection overfit、solver 线边界 | P26、P27、P28、P23、P24 | `08_Protocol/evidence-boundaries.md`、`06_Hypotheses/candidate-innovations.md`（H1） |

## 3. 使用纪律

- 机制索引不是 novelty 结论；“有相关论文”不等于“已被证明有效”或“已排除”。
- 引用外部论文必须回到 [paper-index.md](paper-index.md) 的 P 编号与 card 核对版本/表号；检索摘要级数字标“待复核”。
- 旧 IDEAS 的 L2/S1/N6 与当前方法线 H1–H6 是不同层级：H 编号为当前候选，N/L/D/M/S 为已归档方向池编号；不要混用。N6 原始名称为 **Cross-Surface Keypoint Voting**（原五星推荐已撤回，见 `keypoint-voting.md`），不再使用“重建”名称。
- P55–P60 的论文发现 / 摘要核验 / 方法核验 / 实验结果核验状态见 [paper-index.md](paper-index.md) §2.6；跨任务实验只作机制参考。
