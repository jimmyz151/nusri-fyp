---
id: KB-02-007
title: Keypoint Voting 文献：Oberweger、PVNet、Hu、Gerard、Legrand 与 N6
category: 02_Literature
type: note
status: active
language: zh
created: 2026-12-19
updated: 2026-12-19
audience: [human, agent]
tags: [keypoint-voting, PVNet, Hu, Gerard, Legrand, N6, Oberweger, Cross-Surface-Keypoint-Voting, segmentation-driven, occlusion]
sources:
  - https://openaccess.thecvf.com/content_ECCV_2018/papers/Markus_Oberweger_Making_Deep_Heatmaps_ECCV_2018_paper.pdf
  - https://arxiv.org/abs/1812.11788
  - https://arxiv.org/abs/1812.02541
  - https://indico.esa.int/event/319/attachments/3561/4754/pose_gerard_segmentation.pdf
  - https://arxiv.org/abs/2406.11743
  - "DOI 10.1007/978-3-031-25056-9_11"
  - "docs/IDEAS.md (git b1b4d85 / 2ee357b / 0bf44d9)"
related:
  - 02_Literature/paper-index.md
  - 02_Literature/geometry-supervision.md
  - 04_Diagnostics/s1-visibility.md
  - 04_Diagnostics/p8-p10-p12.md
  - 06_Hypotheses/candidate-innovations.md
evidence_level: hypothesis
---

# Keypoint Voting 文献：Oberweger、PVNet、Hu、Gerard、Legrand 与 N6

## 0. 结论先行

- **Oberweger et al. ECCV 2018（P58）** 用多个局部图像块独立预测关键点热图并做热图平均聚合，以消除局部观测歧义、恢复遮挡关键点；是 N6 的**直接先例**（局部可见信息预测关键点并聚合热图）。
- **PVNet** 用逐像素指向关键点的方向向量 + RANSAC 投票定位被遮挡/截断关键点，是 keypoint voting 的机制源头（自然图像/6D pose，非航天器协议）。
- **Hu et al. CVPR 2019** 把思路改为 **segmentation-driven**：网格单元同时预测前景/语义和每个关键点的相对位置、置信度；**Gerard（EPFL CVLAB）** 将其用于 SPEED 卫星（Darknet-53 + two-stream + confidence + RANSAC EPnP）；**Legrand et al.** 将 Hu 的 KDN 与 Pose Inference Network 端到端结合（SPEED 4.69°/1.59%/31 fps），随后在 **SPEED+** 上改为 HRNet/BiFPN + DSNT + Transformer PEM，并加入 face segmentation、exposure 等 domain randomization（**Domain Generalization for In-Orbit 6D Pose Estimation**, arXiv:2406.11743）。
- 这些方法共同点：**用空间局部预测（offset/vote/heatmap）+ 置信度/遮挡线索**，而不是只依赖单点全局回归；区别在于是否 per-pixel、是否用 segmentation、是否 RANSAC / 端到端 PEM / heatmap。
- **N6（原始提案记录已修正）**：原始名称为 **Cross-Surface Keypoint Voting**；原始流程为 ViT 共享特征 → 预测物理表面区域 → 预测 11 关键点二维位移场 → 区域置信度加权投票 → 构建几何投票热图 → 与原始关键点热图自适应融合 → 输出 11 张热图（保持 DARK + EPnP）。已有工作包括 Oberweger 2018（P58）、PVNet 2019（P04）、Hu 2019（P05）、Gerard 2019（P06）、Legrand 2022（P07）。**原始方案核心机制存在高度重叠，已撤回原五星推荐**；剩余创新空间（物理表面分层、光照可靠性感知、投票热图融合）仍需查证。状态：原始提案已记录、未立项、未授权训练；不自动关闭方向。

---

## 1. Oberweger et al.（ECCV 2018, P58）

**Citation**：Markus Oberweger, Mahdi Rad, Vincent Lepetit. *Making Deep Heatmaps Robust to Partial Occlusions for 3D Object Pose Estimation*. ECCV 2018. <https://openaccess.thecvf.com/content_ECCV_2018/papers/Markus_Oberweger_Making_Deep_Heatmaps_ECCV_2018_paper.pdf>

### Card

| 项 | 内容 |
| --- | --- |
| 发表年份 / 出处 | 2018，ECCV |
| 四级核验状态 | 论文发现 ✓；摘要核验 ✓；方法核验 ✓（Patch-based Heatmap Prediction、Heatmap Aggregation、Occlusion Robustness）；实验结果核验：本轮未登记具体表格数字（表号待补） |
| 机制 | Patch-based Heatmap Prediction、Heatmap Aggregation、Occlusion Robustness |
| 核心思想 | 利用多个局部图像块独立预测关键点热图，通过热图平均聚合消除局部观测歧义，恢复遮挡关键点。 |
| 实验依据 | 本轮未登记具体数值；核心定性结论为局部图像块热图 + 平均聚合提升部分遮挡下的关键点恢复（引用具体表号/数字前需复核原文）。 |
| 与 zznet 关联 | N6、L2、H2、H6；对应“局部可见信息预测关键点 → 聚合热图 → 恢复遮挡点”的机制。 |
| 创新性判断 | **局部可见信息预测关键点并聚合热图的机制已有直接先例**，需要纳入 N6 的最近邻比较；原 N6 核心机制与其高度重叠。 |
| 可比性 / 边界 | 3D 物体姿态估计（非 SPEED+ / 非航天器协议），使用 local patch + heatmap averaging，与 zznet 单 forward 全图 11×112×112 heatmap + plain EPnP 不同；只能作机制证据，不能进入主表。 |

### 对 N6 的启示

- N6 原方案的“表面区域/局部预测 → 关键点热图/投票 → 融合输出热图”链路并非全新；P58 已直接覆盖“局部可见信息预测关键点并聚合热图”的核心思想。
- zznet 侧若继续探索，必须把差异明确放在尚未核实的剩余空间（物理表面分层、光照可靠性感知、投票热图融合）上，并做 strict 协议、等容量/拓扑破坏对照；当前不构成 novelty claim。

---

## 2. PVNet（Peng et al., CVPR 2019）

**Citation**：Sida Peng, Yuan Liu, Qixing Huang, Xiaowei Zhou, Hujun Bao. *PVNet: Pixel-Wise Voting Network for 6DoF Pose Estimation*. CVPR 2019. arXiv:1812.11788.

### Card

| 项 | 内容 |
| --- | --- |
| Setting | 单张 RGB 图像 6DoF object pose，重点严重遮挡（severe occlusion）与截断（truncation） |
| Datasets | LINEMOD、Occlusion LINEMOD、YCB-Video；并构造 Truncation LINEMOD |
| Backbone / output | 每像素预测 semantic label（foreground/object）和指向每个关键点的方向向量；有 segmentation + vector-field 两个任务 |
| Key mechanism | 单位方向向量 `v_k(p) = (x_k - p) / ||x_k - p||_2`；对 object pixels 用 RANSAC-based voting 生成 hypotheses，估计 2D keypoint 的均值与协方差；协方差可进一步给 PnP |
| Inference | 投票产生 2D keypoints → PnP（论文含 uncertainty-aware PnP 讨论）；**非** 11-point heatmap + plain EPnP |
| Reported numbers | Occlusion LINEMOD ADD(-S) **40.77%**（IDEAS 记录；同期对照 30.4%）；摘要称在 4 个数据集上大幅优于 SOTA（本轮未逐表复核全部列） |
| 与 zznet 可比性 | **不可比**：自然物体、不同协议/指标、RANSAC voting，不是 SPEED+ strict spnv3；只能作为 mechanism evidence |

### 对 zznet 的启示

- **被遮挡点的信息可以从可见像素的方向场中聚合出来**：这是 N6/L2 “可见表面→被遮挡角点”的直接理论支持。
- PVNet 的全图 per-pixel 向量场 + RANSAC 与 zznet 的 11×112×112 heatmap + plain EPnP 不同；若借用机制，zznet 侧只能作为**训练辅助监督/蒸馏到热图**或推理内部预测区域特征，不能把 RANSAC 带入主表。
- PVNet 的 **uncertainty（协方差）** 对应失败/置信度建模；zznet 诊断 P10/P8 显示尾部多为整体错误刚体位姿，是否直接适用需实证。

---

## 3. Hu et al.：Segmentation-driven 6D Object Pose Estimation（CVPR 2019）

**Citation**：Yinlin Hu, Joachim Hugonot, Pascal Fua, Mathieu Salzmann. *Segmentation-driven 6D Object Pose Estimation*. CVPR 2019. arXiv:1812.02541.

### Card

| 项 | 内容 |
| --- | --- |
| Setting | 单张 RGB 6D object pose；多目标场景；Occluded LINEMOD、YCB-Video |
| Method | 将图像划分 S×S 网格；每个 cell 同时预测：① 语义分割（focal loss，segmentation stream）；② 到各关键点的相对 2D 位置（regression stream，L1）；③ 每个预测的 confidence（sigmoid）；cell 的预测/投票送入 PnP（RANSAC/iterative） |
| Key difference vs PVNet | 不是逐像素单位方向场；是 **grid-cell 多任务**（seg + keypoint offset + confidence），用 confidence 选择 n 个最佳 2D keypoint predictions |
| Reported numbers | Occluded-LINEMOD Table 1：ADD-0.1d 27.0%（PoseCNN 24.9%、Heatmaps 25.8%）；REP-5px 44.9%；YCB-Video Table 5：ADD-0.1d 39.0%（PoseCNN 21.3%、Heatmaps 33.6%）；~22 FPS（检索摘要，速度待复核） |
| 与 zznet 可比性 | **不可比**：自然物体、非 Tango/SPEED+、RANSAC PnP、无 star metrics；机制参考 |

### 为什么重要

- **Gerard 与 Legrand 2023 的 KDN 都直接来自 Hu et al.**：先做前景/面分割，再预测关键点 offset/置信度，再交给 PnP 或 Pose Inference Network。
- 对 N6 的直接启发：**segmentation supervision 可能是投票机制的必要条件**；不是“无脑再加热图残差”。

---

## 4. Gerard：Segmentation-driven Satellite Pose Estimation（Kelvins Day 2019）

**Citation / source**：Kyle Gerard (EPFL CVLAB; with Mathieu Salzmann, Yinlin Hu). *Segmentation-driven Satellite Pose Estimation*. Kelvins Day presentation, 2019. <https://indico.esa.int/event/319/attachments/3561/4754/pose_gerard_segmentation.pdf>（非同行评审论文；Legrand 2025 参考文献 [28] 也引用此报告）。

### Card

| 项 | 内容 |
| --- | --- |
| Setting | ESA Kelvins Satellite Pose Estimation Challenge（SPEED，非 SPEED+）；Tango 卫星 |
| Method | 基于 Hu et al.；Darknet-53 (YOLOv3 encoder)；S×S grid；two-stream：segmentation stream（focal loss）+ regression stream（cell 预测 relative 2D keypoints，L1；sigmoid confidence）；选择 n 个最高置信度 2D keypoint predictions；iterative PnP；RANSAC 版 EPnP（CVLAB） |
| Data / aug | 3D Tango model（含/不含天线两种）；augmentation: rotation、random noise、zoom/cropping |
| Reported results | slide 汇报：with antennas best test score **0.064** / without antennas **0.054**；full image test score 0.161；zoom test score below 0.05；competition optimizations（5 labelled real images as ~10% training）competition score **0.02**、test score **0.10**；约 **12 FPS on TITAN X** |
| Failure handling | PnP bad predictions 会产生 absurd poses；用 confidence + distance range（satellite 3–50 m）检测/过滤 |
| 与 zznet 可比性 | **不可比**：竞赛 score 不是 `E_q*`/`fail30`；SPEED 与 SPEED+ 不同；含 RANSAC 与真实图像插入训练；仅机制/工程证据 |

### 启示

- 航天器上的 segmentation-driven keypoint voting 在 2019 年已能用于 Tango 姿态估计，但依赖 **Darknet-53 + confidence filtering + RANSAC EPnP + 距离约束**；与 zznet strict spnv3（全 11 点、无拒绝、无 RANSAC）是不同契约。
- 它提示：**confidence 与 outlier 处理** 是 voting 系统的重要组成；若 N6 想保留 strict plain EPnP，只能把不确定性放在训练/特征侧，不能在测试筛点。

---

## 5. Legrand 2023：End-to-end Neural Estimation of Spacecraft Pose with Intermediate Detection of Keypoints

**Citation**：Antoine Legrand, Renaud Detry, Christophe De Vleeschouwer. *End-to-end Neural Estimation of Spacecraft Pose with Intermediate Detection of Keypoints*. ECCV 2022 Workshops, published 2023. DOI 10.1007/978-3-031-25056-9_11.

### Card

| 项 | 内容 |
| --- | --- |
| Setting | 单张 RGB 航天器 6D pose；SPEED（非 SPEED+）与合成数据；目标是端到端 + 更快的 keypoint-based pipeline |
| Architecture | **Keypoint Detection Network (KDN)**：沿用 Hu et al.（segmentation + offsets + confidence 三任务；L_seg/L_kpts/L_conf 加权）→ **Pose Inference Network (PEM)**：把前景 cell 的 2D-3D candidates 采样 m 个/cluster，通过 MLP 与 cluster pooling 预测 6D pose |
| Difference | 不是把 2D 关键点交给几何 PnP 求解，而是第二个网络从 2D keypoint candidates 直接回归 6D pose；可端到端训练；需针对特定 target/camera 训练 |
| Reported numbers | SPEED：mean rotation **4.69°**、mean translation **1.59%**、throughput **31 fps**（检索摘要/论文摘要；本轮未逐表复核细节） |
| 与 zznet 可比性 | **不可比**：SPEED（非 SPEED+）、不同协议/指标、KDN + 神经 PEM；只有机制参考（keypoint voting + cluster pooling） |

### 启示

- Legrand 2023 把 Hu 的 KDN 用于航天器，说明 **segmentation + keypoint offset + confidence** 的 voting 表征迁移到空间域可行。
- 但其测试输出不是 11 点热图 + plain EPnP；后续 Legrand 2025（见下节）又转向 SPEED+ + HRNet/BiFPN + DSNT + Transformer PEM。

---

## 6. Legrand 2024/2025：Domain Generalization for In-Orbit 6D Pose Estimation

**Citation**：Antoine Legrand, Renaud Detry, Christophe De Vleeschouwer. *Domain Generalization for In-Orbit 6D Pose Estimation*. arXiv:2406.11743v2 (2025-09-18); Journal of Aerospace Information Systems (2025), DOI 10.2514/1.I011498. 本轮已打开 arXiv 正文核对 Table 2–6。

### Card（与 D2、surface mask 强相关）

| 项 | 内容 |
| --- | --- |
| Setting | SPEED+ synthetic train；Lightbox 6,740 + Sunlamp 2,791 HIL test；GT keypoint ROI crop（256×256）；11 keypoints（Tango 8 corners + 3 antenna tips） |
| Architecture | KPN（HRNet 多尺度 + 4-layer BiFPN → K 个 heatmap → DSNT 可微坐标）；PEM（Transformer encoder 6 layers / 64 features / 256 hidden + positional embedding + MLP；输出 normalized translation + 6D rotation） |
| Supervision | keypoint smooth L1/Euclidean loss + 两个辅助分割：spacecraft binary seg 与 **6-face seg**（BCE）；face masks 由已知 pose 的 4 角点四边形近似（遮挡处理），不需要真实 mask；推理无辅助头开销 |
| Illumination / DR | 输入 histogram equalization；Domain Randomization：Gaussian noise、Brightness & Contrast、Hide&Seek、**Exposure（PostLamp）**、Texture（Neural Style Transfer / Fourier amplitude noise with phase preserved）+ no aug；类似 RandAugment 每图选 3 种策略串联 |
| Reported numbers | Table 2：HRNet LB **E_R=4.32°/E_T=0.09 m/S*P=0.09**，Sunlamp **E_R=6.94°/E_T=0.14 m/S*P=0.14**；Ours Lite-HRNet 7.42°/15.12°；EagerNet 1.75°/2.66°；SPNv2 w/o ODR 7.99°/10.37°；SPNv2 w/ ODR 5.58°/9.79°；TangoUnchained 3.19°/4.30° |
| Ablations | Table 3 直方图均衡：LB E_R 6.20→4.32°，SL 8.55→6.94°；Table 4 多任务：无辅助 7.40/12.87°，spacecraft 5.22/9.47°，faces 4.77/9.67°，both 4.32/6.94°；Table 5 最后一列 full aug 4.32/6.94°，去掉 Exposure 的列 LB 4.75°/SL 12.03°（即加 Exposure 相对误差降约 9.1% / 42.3%）；Table 6 PEM 消融：MLP 4.60/7.38° → +EMB 4.55/7.32 → +ENC 4.37/7.08 → +PE 4.32/6.94；6D rotation 4.32/6.94 vs 4D quaternion 7.65/10.10 |
| 与 zznet 可比性 | **部分相关但不可直接混表**：同 SPEED+ HIL、GT crop、11 keypoints、HIL thresholds，但 HRNet+BiFPN+DSNT+PEM、256 crop、6.3 GFlops、400 epochs KPN / 50 epochs PEM、不同训练预算与 solver（无 plain EPnP）。只能作为机制/消融证据 |

### 对 D2 / N6 的启示与边界

- **Exposure augmentation 在 SPEED+ Sunlamp 上贡献最大之一**（Table 5 去掉后 6.94→12.03°），但在 Lightbox 上增益较小（4.32→4.75°，相对约 9%）。这支持“光照/曝光增强对 Sunlamp 特别重要”，**但不能直接证明 zznet D2-B 的 surface mask 局部曝光会稳定改善**；zznet D2-B 的 3-seed 结果只有 Sunlamp 稳健，Lightbox/clean synthetic 不一致，必须如实保留。
- **Face segmentation 多任务贡献很大**（Table 4），但其为 6-face + spacecraft、HRNet 特征、400 epochs、与 zznet 的 ViT-S 30 epochs + C1/C2/C2/旧 keypoints 线负结果环境不同；不能据此直接重开普通分割路线。
- **Legrand 的 surface mask 来源于 pose 近似，不是现成标注**：zznet 的 `legrand_surface_mask` 用于 D2-B/C1/C2；注意标注 provenance 与“近似 mask”性质（见 `03_Benchmarks/speed-plus.md`）。
- **D2 与 Legrand 差异**：Legrand 的 Exposure 是全局/多随机点曝光（PostLamp 风格）+ 强 DR 组合；zznet D2-B 是训练期在真实对齐表面 mask 上的局部成对 shadow/highlight，推理零改动。两者机制相关但 intervention 不同，不可直接套用其收益幅度。

---

## 7. N6：Cross-Surface Keypoint Voting（原始提案修正记录）

> **修正声明（2026-12-19）**：N6 原始名称为 **Cross-Surface Keypoint Voting（跨表面关键点投票）**。此前“N6 原文缺失、按主题重建为 surface-constrained keypoint voting”的记录已作废，改以本节的原始提案记录为准。**原五星推荐已撤回**；核心机制存在高度重叠，剩余创新空间仍需查证。状态：原始提案记录；未立项、未授权训练；不自动关闭研究方向。

### 原始提案记录

| 字段 | 内容 |
| --- | --- |
| Name / ID | **N6 · Cross-Surface Keypoint Voting（跨表面关键点投票）** |
| 原始技术流程 | 1. ViT 共享特征；2. 预测物理表面区域；3. 预测 11 个关键点的二维位移场；4. 区域置信度加权投票；5. 构建几何投票热图；6. 与原始关键点热图自适应融合；7. 输出 11 张热图，保持 DARK + EPnP。 |
| 已有工作 | Oberweger 2018（P58）、PVNet 2019（P04）、Hu 2019（P05）、Gerard 2019（P06）、Legrand 2022（P07，ECCV 2022 Workshops / 2023 出版） |
| 核心思想（原提案） | 用预测的表面区域及其置信度组织关键点二维位移场投票，构造几何投票热图，再与原始关键点热图自适应融合，输出仍为 11 张热图并走 DARK + EPnP。 |
| 创新性判断 | 原方案核心机制（局部/区域可见信息预测关键点或位移 → 投票/聚合热图 → 与原始热图融合）已有直接先例（尤其 P58 Oberweger 2018 的局部 patch 热图预测与平均聚合）；与 PVNet/Hu/Gerard/Legrand 的投票/分割驱动思路亦高度重叠。**原五星推荐已撤回。** |
| 剩余创新空间（待查证） | ① 物理表面分层；② 光照可靠性感知；③ 投票热图融合。三者是否构成足够差异化机制、是否已有直接 prior art，均仍需 system citation chain 查证；当前不得写 novelty / first / SOTA。 |
| 约束 / 已有风险 | 推理目标仍须是 strict spnv3（448 input、11×112×112 heatmap、UDP/DARK、plain EPnP、单次前向、全 11 点、不筛点/不拒识/不 RANSAC）；旧 keypoints 线普通分割/表面融合/局部残差/布局先验与 C1/C2、`attw`/`attw12` 均 negative；S1 复核显示实际遮挡点占 >10 px 的 51.7%，旧“背面”按深度分组混入 40% 遮挡点；P10 显示误差有强刚体结构，局部投票未必解决整体位姿错误。 |
| 当前状态 | **原始提案已修正记录；已撤回原五星推荐；未立项、无代码、无训练、无结果；不自动关闭方向。** |

### 与已有关闭方向的关系

- 旧 keypoints `v2.1_segfeat`、`v2.2_pair`、`v8_layprior`、`v91_resid` 与 C1/C2、`attw` negative 仍是既有 repo 证据，不能被本轮文献更新覆盖或当成已解决。
- 本轮仅修正 N6 原始提案记录与最近邻（新增 P58；P57 见 `geometry-supervision.md`）；不改变研究协议、不立项、不启动训练/测试。
- 相关归档阅读：`10_Archive/IDEAS-pool_261218.md`（L2/S1 原文）；相关诊断：`04_Diagnostics/s1-visibility.md`、`04_Diagnostics/p8-p10-p12.md`、`04_Diagnostics/near-side.md`。

---

## 8. 对比表

| 方法 | 表示 | 是否 segmentation | 聚合/求解 | 数据集 | 报告数字（摘要级） | 与 zznet strict spnv3 可比性 |
| --- | --- | --- | --- | --- | --- | --- |
| **Oberweger 2018 (P58)** | patch-based keypoint heatmaps | 无（局部 patch） | 热图平均聚合恢复遮挡点 | 3D object pose（ECCV 2018） | 本轮未登记具体数值（表号待补） | 不可比；**N6 直接先例**；机制证据 |
| PVNet (2019) | per-pixel unit direction vector | 有（semantic label） | RANSAC voting → PnP | LINEMOD/Occlusion LINEMOD/YCB-Video | Occlusion LINEMOD ADD(-S) 40.77% | 不可比；机制证据 |
| Hu et al. (2019) | cell offset + confidence | 有（focal seg） | cell votes → PnP/RANSAC | Occluded LINEMOD/YCB-Video | ADD(-S) 27.0% / 39.0% | 不可比；机制证据 |
| Gerard (2019) | cell relative keypoints + confidence | 有（two-stream） | n-best + RANSAC EPnP | SPEED (Kelvins) | test score 0.064；competition 0.02 | 不可比；工程证据 |
| Legrand 2023 | KDN (Hu) + cluster MLP | 有（KDN seg） | Pose Inference Network 回归 6D | SPEED | 4.69° / 1.59% / 31 fps | 不可比；机制证据 |
| Legrand 2025 | heatmap (HRNet+BiFPN) + DSNT | 有（spacecraft + 6-face） | Transformer PEM 回归 6D | SPEED+ | LB 4.32° / SL 6.94° | 部分相关；HRNet/PEM/256/400 epochs，不可混表 |
| **N6（原始提案：Cross-Surface Keypoint Voting）** | 表面区域 + 11 点二维位移场 → 区域置信度加权投票热图 | 预测物理表面区域 | 几何投票热图 + 原热图自适应融合；输出 11 热图，DARK + EPnP | 目标 SPEED+ | 未实现/无结果；原五星推荐已撤回 | 设计目标为 strict spnv3；未验证；核心机制与 P58/P04/P05/P06/P07 高度重叠，剩余创新空间待查证 |

## 9. 参考文献缺口（需补）

- **P58 Oberweger 2018**：已核对论文发现、摘要与方法机制（patch-based heatmap prediction + heatmap aggregation）；本轮未登记具体实验数字，引用前需补 Table/Section。
- PVNet/Hu/Gerard 的表号与完整列为**摘要/幻灯片级**；投稿前需打开 PDF 逐表核对并补 Table/Section（当前不达到 `evidence_level=primary`）。
- Legrand 2023 数字来自检索摘要/摘要级，需打开 ECCV Workshop paper 核对 Table；Legrand 2025 Table 2–6 已从 arXiv 正文核对。
- “Gerard et al. [28]” 在 Legrand 2025 中为 Kelvins Day report；不要把搜索合成中误写的 “Gerard Hu” 当作作者。
- N6 原始提案已按本轮修正记录恢复（Cross-Surface Keypoint Voting）；原五星推荐已撤回，剩余创新空间（物理表面分层、光照可靠性感知、投票热图融合）仍需查证，不能对外称既定假设或 novelty claim。
