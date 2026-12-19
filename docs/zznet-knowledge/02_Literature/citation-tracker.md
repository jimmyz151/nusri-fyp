---
id: KB-02-004
title: Prior-art 检索与引用链记录
category: 02_Literature
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [prior-art, citation-chain, novelty-assessment, search-cutoff, literature-gaps]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - docs/zznet-knowledge/07_Decisions/closed-directions.md
  - docs/zznet-knowledge/06_Hypotheses/novelty-review.md
related:
  - 02_Literature/paper-index.md
  - 02_Literature/mechanism-index.md
  - 02_Literature/keypoint-voting.md
  - 02_Literature/geometry-supervision.md
  - 02_Literature/illumination-generalization.md
  - 02_Literature/representation-learning.md
  - 02_Literature/related-work.md
  - 06_Hypotheses/README.md
  - 09_Paper/missing-evidence.md
evidence_level: hypothesis
---

# Prior-art 检索与引用链记录

> 本页是检索日志与缺口，不是“已完整检索”的证明。任何方向在投稿前需更新 cutoff date、paper version、搜索渠道与失败渠道。当前多数方向的 novelty 状态是 `insufficient-search`，不得写成 `first`。

## 1. 检索协议（必须遵循）

1. **Mechanism decomposition before query**：写清 setting/inference contract、failure mode + measurable signature、causal mechanism primitive、proposed intervention、competing mechanisms。
2. **Expand query**：每个 primitive 扩展 synonyms、notation variants、adjacent fields（spacecraft pose estimation、6D pose、keypoint/heatmap localization、domain generalization、illumination robustness、part visibility），包含 inverse formulations（“why X fails”、“X is unnecessary”）。
3. **Citation chain**：每个 primitive 取 2–4 个 closest seed papers；backward references（默认 2 hops）、forward cited-by、lateral co-citation/author/benchmark lineage；记录 `seed -> direction and hop depth -> candidate -> include/exclude reason -> mechanism primitive`。
4. **Saturation**：连续两轮无新增可停止；记录饱和、open chains、cutoff date、paper versions、unavailable channels；cutoff 后 work 是 concurrent work，不算 prior art。
5. **Closest-neighbor novelty**：对 3–5 篇最近 paper 比较 setting/input、supervision & data、mechanism primitive、architecture/operation、inference contract、evaluation protocol、relation to claim；给出分类与 borrowed vs new parts。

## 2. 已打开/已引用来源（截至 2026-12-19）

> 完整统一索引见 [paper-index.md](paper-index.md)（P01–P60）；机制反向索引见 [mechanism-index.md](mechanism-index.md)。本节只列本轮恢复/核验后最关键的来源。四级核验状态（论文发现 / 摘要核验 / 方法核验 / 实验结果核验）逐条登记在 `paper-index.md` §2.6；跨任务实验只作机制参考。

| Source | 用途 | 打开状态 / 备注 |
| --- | --- | --- |
| SPNv3 (arXiv 2409.11661v2) | 主复现目标，Table 4–8 S/M/B 消融 | 已打开正文核对 Table 4–8；架构反推项见 `05_Experiments/baseline-s.md` |
| SPNv2 (Advances in Space Research 2024) | 历史方向；multi-task + ODR | 历史 docs / Legrand 2025 引用，未重新打开 SPNv2 原文 |
| SPEED+ (arXiv 2110.03101v2) | 数据集、Lightbox/Sunlamp、阈值、post-processing | 已打开正文核对 Table I / §III-IV / V-C |
| Church & Nikolian (arXiv 2609.26561v1) | 同期 22M/840M 对照、HIL disclosure | 已读 Table II/III（协议中引用） |
| PRG-GDRNet (arXiv 2612.07141v1) | GT-box / FCOS 对照 | 已读 Table 5，协议设计参考 |
| arXiv 2602.04699 | 零样本分割/YOLOv11 Oracle 参照 | 通过 keypoints probe notes 引用 Table I/III |
| PVNet (arXiv 1812.11788) | pixel-wise voting / Occlusion LINEMOD | 本轮核对摘要/正文片段；Table 细节待复核 |
| Hu et al. (CVPR 2019, arXiv 1812.02541) | segmentation-driven 6D pose (cell offsets/conf) | 本轮核对 Table 1 / Table 5 |
| Gerard (Kelvins Day 2019) | 航天器 keypoint voting / Darknet-53 / RANSAC EPnP | 本轮核对 slide 内容（非同行评审论文） |
| Legrand 2023 (ECCV 2022 Workshops) | KDN(Hu) + Pose Inference Network；SPEED 4.69°/1.59%/31 fps | 本轮核对摘要/检索信息；表格细节待复核 |
| Legrand 2025 (arXiv 2406.11743v2) | SPEED+ domain generalization；face seg / exposure / Table 2–6 | 已打开正文核对 Table 1–6 |
| EagerNet (IROS 2023, arXiv 2303.13241) | dense 2D-3D correspondence + error map + multi-hypothesis | 本轮核对摘要/正文片段 |
| PAID-ViT (arXiv 2606.11619) | illumination-disentangled ViT / foreground mask / uncertainty attention | 本轮核对摘要/正文片段；最终发表状态待查 |
| BPnP (CVPR 2020) / DSAC (CVPR 2017) / blind PnP (arXiv 2007.14628) | 可微 PnP / RANSAC / 几何优化 | 本轮核对摘要；用于 geometry-supervision 参考 |
| PostLamp (SKIMA 2019) / Hide&Seek (arXiv 1811.02545) | exposure / patch erasing augmentation | 本轮核对元数据/摘要（Legrand 2025 引用） |
| Huang et al. UDP/DARK | heatmap encoding & decoding | 通过实现/文档引用，未在本库存原文 |
| ViTPose | head 结构/初始化来源 | 通过源码与复现记录；外部表待打开 |
| DeepAugment / style augmentation / RandConv | 增强链来源 | 通过 B 线 recipe 与代码；外部原文待复核 |
| P55 OCRNet (ECCV 2020) | 表面区域特征聚合 / 像素–区域注意力（N1/N6/H6） | 方法核验 Fig. 3、§3.2–3.4；实验表格数字本轮未登记；跨任务机制参考 |
| P56 Mask2Former (CVPR 2022) | Masked Cross-Attention / Multi-scale Feature（N1/N6/H6） | 方法核验 + 实验结果核验 Table 4c（COCO AP 37.8→43.7、PQ 47.1→51.9；ADE20K mIoU 45.5→47.2）；跨任务机制参考 |
| P57 GMA (ICCV 2021) | Self-Similarity + Global Feature Aggregation + Occlusion Reasoning（L2/N6/H2/H6） | 方法核验 + 实验结果核验 Table 2（RAFT→GMA：Sintel Clean AEPE 1.61→1.39、Final 2.86→2.47）；光流跨任务机制参考 |
| P58 Oberweger et al. (ECCV 2018) | Patch-based Heatmap Prediction + Heatmap Aggregation + Occlusion Robustness（N6/L2/H2/H6） | 论文发现 / 摘要核验 / 方法核验；实验表格数字本轮未登记；**N6 直接先例**，原五星推荐已撤回 |
| P59 Linear Classifier Probes (arXiv 2016) | Layer-wise Probing / Representation Analysis / Linear Separability（P6/P12/H3） | 方法核验（线性探针）；实验数字本轮未登记；与 zznet 非线性反卷积热图探针测量能力不同 |
| P60 DPT (ICCV 2021) | Multi-depth Feature Extraction / Token Reassembly / Progressive Feature Fusion（N2/N3/P6/P12/MonSter） | 方法核验 Fig. 1、Architecture、Reassemble；实验数字本轮未登记；P6 不否定联合多层特征互补性 |
| P61 VNect (SIGGRAPH 2017) | 2D heatmap + 3 个 location maps（X/Y/Z）编码 root-relative 3D joint 位置 | 已打开 ACM/arXiv/VNect PDF 正文；机制核验 §4.1；**Location Maps 直接先例** |
| P62 Monocular Total Capture (CVPR 2019) | Part Orientation Fields：单位骨段方向写入 3 通道空间热图 | 已打开 CVPR/arXiv 正文；机制核验 §4/Fig.2；**3D orientation heatmap 先例** |
| P63 Deep Supervision with Shape Concepts（DISCO, CVPR 2017） | 隐藏层依次监督 viewpoint/visibility/3D/2D keypoint 中间概念，加权反传正则化 | 已打开 CVPR/arXiv 正文；机制核验 §3.1；**intermediate deep supervision 先例** |
| P64 Deeply-Supervised Nets (AISTATS 2015) | 每个隐藏层加 companion loss，直接塑造隐藏层判别特征 | 已打开 PMLR 页面/摘要；机制核验 §2.2；一般深监督先例 |
| P65 Optimizing Multi-Task Learning for Accurate Spacecraft Pose Estimation (arXiv 2410.12679, 2024) | spacecraft 多任务 direct pose/heatmap/bbox/seg；仅 heatmap 有正贡献，seg 退化 | 已打开 arXiv 正文；Table 3/§3/§4；非严格可比，仅机制证据 |
| P66 GAP-GDRNet (arXiv 2607.02360v4, 2026) | spacecraft 上 GDR-Net 风格 dense 2D-3D coordinate/mask/region 监督 + AFR/PGSA | 已打开 arXiv 正文；§3/§4；不同 pipeline/数据集、无真实域 sim2real 声明，仅机制/边界参考 |

## 3.1 2026-12-19 新增方向：三维方向中间层深监督（H1-geom-mid / v1.9 `midgeom_fixed` / `midgeom_camera`）

**Cutoff / 渠道**：2026-12-19；WebSearch + WebFetch 打开 arXiv abstract/HTML 与会议页面。未访问付费数据库 cited-by 索引，未完成连续两轮 saturation 检查。

**Mechanism card**：

- Setting / inference contract：SPEED+ Protocol A（GT RoI ×1.2，448×448，11 点热图，UDP/DARK，plain EPnP，单模型单次前向，不筛点/不拒识/无 RANSAC）；训练期可加辅助监督，推理仍只有 Backbone + ViTPose Heatmap Head。
- Failure mode / signature：Lightbox / Sunlamp `E_q*`、`fail30` 偏高；尾部为整体刚体位姿错误（P10）与多点共同失败（S1）；局部光照/遮挡下中间层任务相关表征退化（P12）。
- Causal primitive：在 ViT 中间层（Block 10）显式要求特征可预测关键点 3D 单位方向（相机坐标随姿态变化），约束整体几何朝向；固定本体方向 A 为同容量对照。
- Intervention：Block 10 输出 → P6 probe 辅助头 → 44 通道 `[G_i, G_i*d_ix, G_i*d_iy, G_i*d_iz]`；`L_aux = 0.5*(L_pos+L_dir)`；`L_total = L_main + 0.1*L_aux`；推理跳过/移除辅助头。
- Competing mechanisms：额外训练容量/正则、关键点热图重复监督、标注信息携带、固定方向通道本身也提供可学习恒等映射；A 对照吸收容量/正则部分，B vs A 检查随姿态变化方向信息。

**Seed papers / primitive facets**：`location maps`（VNect）、`part orientation fields / 3D direction heatmaps`（Monocular Total Capture）、`intermediate deep supervision / intermediate concepts`（DISCO、DSN）、`spacecraft multi-task/geometry supervision`（Evangelisti 2024、SPNv3、GAP-GDRNet）；另检索 `3D direction vector heatmap auxiliary supervision object pose`（命中 PAF/vector-field 工作，属像素到关键点投票，与 keypoint-wise 方向热图不同但为机制邻近）。

**Citation-chain log（初步，非完整）**：

- VNect (2017) → lateral: 3D heatmap/location-map 与 2D-to-3D lifting 文献 → 候选：location maps / 3D heatmap regression → include（location maps 直接先例）→ primitive: 在 2D 峰值读取额外 3 通道 3D 位置。
- Monocular Total Capture (2019) → lateral/backward: Part Affinity Fields / 3D pose heatmap → 候选：POF（3 通道单位方向热图）→ include（3D direction heatmap 直接先例）→ primitive: 单位方向向量写入空间热图。
- DISCO (2017) → backward: DSN (2015) → forward/lateral: deep supervision / intermediate concepts → include（隐藏层中间概念监督先例）→ primitive: 把已知必要概念作为中间层辅助 loss。
- Evangelisti 2024 → backward: SPNv2 (2024) → lateral: Legrand 2025 face segmentation → include（spacecraft 辅助任务经验：仅 heatmap 有正贡献、seg 退化）→ primitive: 辅助任务选择与权重。
- SPNv3 (2025) → backward: SPNv2 / ViTPose / 增强文献 → GAP-GDRNet (2026) → include（spacecraft 几何监督最近邻）→ primitive: dense coordinate/mask/region 监督（不同输出端与 pipeline）。
- **未完成**：各 seed 的 2-hop backward references、cited-by 列表、作者/benchmark lineage；当前无 saturation 结论。

**Closest-neighbor matrix（暂定）**：

| 最近邻 | Setting / 输入 | 监督与数据 | 机制 primitive | Architecture / operation | Inference contract | Evaluation | Relation to claim |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VNect (P61) | 单 RGB 人体 3D 姿态，全图/无紧裁剪 | 2D+3D 合成/真实关键点 | location maps 3 通道 3D 位置 | ResNet-50 全卷积 + 运动学拟合 | 参考位置图参与推理 | MPI-INF-3DHP 等 | 已有 Location Maps；本方案为关键点方向辅助监督且推理不用 |
| Monocular Total Capture (P62) | 单 RGB 人体多部位 | 骨段方向单位向量 | Part Orientation Fields（3 通道方向热图） | CNN + 拟合 | POF 参与推理 | CMU 等 | 已有 3D orientation heatmap；本方案在特征中间层做训练期辅助监督 |
| DISCO (P63) | 单目 3D 物体 parsing | viewpoint/visibility/3D/2D keypoint 概念 | 隐藏层中间概念深监督 | VGG-like CNN + 侧输出 | 侧输出通常不用于推理 | KITTI-3D 等 | 已有 intermediate deep supervision；本方案为 ViT Block 10 + 3D 方向概念 |
| DSN (P64) | 图像分类 | 类标签 companion loss | 隐藏层 companion loss | CNN | 推理主路径 | CIFAR/SVHN | 一般深监督先例；非几何连续回归 |
| Evangelisti 2024 (P65) | 卫星 6D pose（自建合成集） | 18 keypoint/heatmap/bbox/seg | 多任务辅助监督 | EfficientNet-B0+BiFPN | 保留/可移除辅助头 | SPEED score 等 | 支持选择几何一致辅助任务；普通 seg 负面，非中间层方向 |
| SPNv3 (P01) | SPEED+ 合成训练 / HIL 测试 | 11 keypoint 热图 | ViTPose heatmap | ViT-S/16 + ViTPose head | strict spnv3 | `E_q*`/`E_t*`/`E_pose*` | 当前主干/协议基线；未使用中间层几何辅助 |
| GAP-GDRNet (P66) | 单目标合成 spacecraft + T-LESS/LM-O | Blender dense coordinate/mask/region | GDR-Net geometry-guided dense regression | ConvNeXt+AFR+PGSA | Patch-PnP；无真实域 sim2real 声明 | ADD@0.02/FPS | 最接近 spacecraft 几何监督，但输出端/pipeline/协议不同 |

**判读**：borrowed parts = location maps / POF / intermediate deep supervision / spacecraft 辅助监督风险；new-in-application parts = ViT-S/16 Block 10 上的 keypoint-wise 3D 方向热图辅助监督 + 固定方向同容量对照 + 推理零改动边界。**Novelty 状态：`insufficient-search`**；在补全 citation chain 前不得写 first/novel/SOTA。相关实现/验证见 [06_Hypotheses/middle-geometry-supervision.md](../06_Hypotheses/middle-geometry-supervision.md)。
| 历史 IDEAS 引用（P15–P54 中标注“既有引用”） | geometry/relation/voting/illumination/representation | 从 git `b1b4d85:docs/IDEAS.md` 等恢复；未在本轮重新打开全文，数字需复核 |

## 3. 按方向的检索状态

| Direction / hypothesis | 已做检索 | 最近邻 / 关键概念 | Novelty 分类 | 缺口 / 下一步 |
| --- | --- | --- | --- | --- |
| D2 surface-aligned local exposure（training-time） | 已恢复并核对 Legrand 2025、PostLamp、Hide&Seek、PAID-ViT、DAI-Net；未做完整 backward/forward chain | surface-aware photometric aug、illumination consistency、spacecraft surface masks、exposure randomization | `insufficient-search` | 需补 Legrand 2025 的 backward/forward、PostLamp/Fourier 系列与航天器 surface-mask 工作；记录 cutoff/version |
| N6 keypoint voting（原始提案：Cross-Surface Keypoint Voting） | 已核对/恢复 PVNet、Hu、Gerard、Legrand 2023/2025、Oberweger 2018；未做完整 citation chain | pixel-wise voting、patch-based heatmap aggregation、segmentation-driven keypoints、occlusion/truncation、face masks | 原核心机制：`same-mechanism-elsewhere`（与 P58/P04–P07 高度重叠，原五星推荐已撤回）；剩余子机制（物理表面分层、光照可靠性感知、投票热图融合）：`insufficient-search` | 需补 P58 的 backward/forward cited-by、PVNet forward cited-by（航天器/遮挡）、GKNet/Hu2021、Wide-depth 等；剩余子机制需独立检索与最近邻比较；不自动关闭方向 |
| H1 刚体几何 / 可微 PnP | 已打开 BPnP/DSAC/blind-PnP 摘要；恢复 Linear-Covariance/self-consistency 引用 | rigid body PnP、reprojection consistency、differentiable PnP、keypoint error propagation | `insufficient-search` | 需补 BPnP/DSAC 的 forward/backward、LM-O/SPEED+ 几何监督、GDR-Net/EagerNet 关系；区分训练 loss vs solver |
| H2 主峰/遮挡定位 | 已恢复 PVNet/Hu/Legrand/topological-projection 引用；补充 P57 GMA、P58 Oberweger、P55 OCRNet、P56 Mask2Former | occlusion-aware keypoints、patch heatmap aggregation、visible-to-occluded propagation、visibility、part segmentation、multi-peak | `insufficient-search` | 需补 occlusion/visibility literature 的完整 chain；P58/P57 为跨任务直接机制先例；与 keypoints 线 negative 对照 |
| H3 表征稳定性 / 光照解耦 | 已打开 PAID-ViT 摘要/正文片段；恢复 P12/P8/P10 诊断与 SPNv3 消融；补充 P59 Linear Classifier Probes、P60 DPT | ViT layer stability、layer-wise probing、illumination disentanglement、corruption robustness | `insufficient-search` | 需补 PAID-ViT/DAI-Net/robustness 引用链；P6 已执行（深层可解码性最强）；P59 线性探针 vs zznet 非线性探针边界需明确 |
| P7 patch-phase / spatial sensitivity | 仅 repo 诊断；未打开 ViT patch/padding/antialias 文献 | ViT patch boundary、positional encoding、anti-aliasing | `insufficient-search` | 只说明现象，不足以 claim 新机制 |
| P8 identity vs localization | 已恢复 keypoint assignment/Hungarian、GKNet/TokenPose/METRO 引用 | keypoint identity、assignment、part identity | `insufficient-search` | 身份错配非主瓶颈；需与 keypoint disentanglement literature 对照 |
| P10 rigidity/geometry consistency | 同 H1 | rigid PnP, geometric reprojection consistency | `insufficient-search` | 刚体误差分解可作为动机，尚非新方法 |
| P12 layer feature drift | 同 H3 | representation stability under corruptions | `insufficient-search` | 漂移相关性非因果；需 layer intervention |
| P6 per-layer decodability / dynamic depth | 已执行（2026-12-19）：深层单调可解码；Block 12 失败点约 24% 可被浅层 ≤10 px 补回、42% 严格更优；逐帧救援有限、Oracle 增益温和；补充 P59 线性分类探针与 P60 DPT 边界 | adaptive depth、layer-wise probing、multi-depth token reassembly、progressive fusion | `insufficient-search` | 多深度融合暂降优先级（2026-12-19）；需补 citation chain；不写 priority claim；P59/P60 说明独立层可解码性 ≠ 联合多层特征互补性 |
| H1-geom-mid 三维方向中间层深监督（v1.9 `midgeom_fixed` / `midgeom_camera`） | 2026-12-19 核对 VNect、Monocular Total Capture、DISCO、DSN、Evangelisti 2024、SPNv3、GAP-GDRNet；未完成完整 backward/forward citation chain 与饱和度检查 | location maps、Part Orientation Fields、3D direction heatmaps、intermediate deep supervision、spacecraft geometry supervision | 机制先例明确；本方案为已有机制的新应用/组合；对外暂记 **`insufficient-search`**，不写 novelty/first | 需补 VNect/POF/DISCO/DSN 的 2-hop backward/forward、GAP-GDRNet/SPNv3 引用链、以及“中间层 3D 方向热图监督”最近邻；详见 §5 |
| H6 遮挡感知几何监督 | 仅 S1/P10/P8 与旧 keypoints 线；补充 P55 OCRNet、P56 Mask2Former、P57 GMA、P58 Oberweger | visible-surface/knowledge transfer、surface region aggregation、mask-constrained attention、patch heatmap aggregation、geometry supervision | `insufficient-search` | 需查 visible-surface/knowledge transfer / geometry supervision 的完整 chain；P55–P58 仅跨任务机制证据；与旧 attw/keypoints negative 比较 |
| Solver/system robustness（Protocol B/C） | 仅登记；恢复 Ferraz/MAGSAC++/DSAC/EagerNet 作为参考 | PnP robustness, detection box bias, multi-hypothesis | `insufficient-search` | 尚无实现/数据；系统线需单列 |

## 4. 当前缺口与规则

- 本表不是饱和声明；多数方向缺少系统的 backward/forward citation chain 记录。
- 任何投稿级 novelty claim 前，必须补 `seed -> direction -> hop -> candidate -> reason` 日志并记录 cutoff。
- 不要把本仓库的内部 negative 结果当作外部 prior-art；它只是 repo evidence。
- 与外部论文比较时，遵守 `03_Benchmarks/model-comparison.md` 的可比性边界；不做跨数据集/跨协议排名。
- 2026-12-19 恢复的文献资产保存在 [paper-index.md](paper-index.md) 与四个专题页；不得再次删除或遗漏迁移。同日补充 P55–P60（OCRNet、Mask2Former、GMA、Oberweger 2018、Linear Classifier Probes、DPT），并将 N6 原始提案修正为 **Cross-Surface Keypoint Voting**（原五星推荐已撤回，核心机制 `same-mechanism-elsewhere`，剩余子机制 `insufficient-search`）。
- 2026-12-19 追加 P61–P66（VNect、Monocular Total Capture、DISCO、DSN、Evangelisti 2024、GAP-GDRNet）与 §3.1 三维方向中间层深监督检索记录；该方向 novelty 暂记 `insufficient-search`。
- 2026-12-20 追加 MiDGeom-C/D 先例记录：VNect Eq.(1) 热图空间加权（C）、GDR-Net allocentric rotation 与 FastPose-ViT Apparent Rotation / Table 6（D，P67/P68）；信息由用户提供，本地未重开全文、表号数字待复核，完整 citation chain 仍未完成，novelty 仍 `insufficient-search`。
