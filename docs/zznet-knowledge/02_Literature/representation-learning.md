---
id: KB-02-010
title: ViT 中间层、特征稳定性与关键点表征
category: 02_Literature
type: note
status: active
language: zh
created: 2026-12-19
updated: 2026-12-19
audience: [human, agent]
tags: [representation-learning, ViT, intermediate-layers, feature-stability, keypoint-representation, P6, P12, SPNv3, ViTPose]
sources:
  - https://arxiv.org/abs/2409.11661
  - https://arxiv.org/abs/2406.11743
  - https://arxiv.org/abs/2606.11619
  - https://arxiv.org/abs/2012.09760
  - https://arxiv.org/abs/2104.03516
  - https://arxiv.org/abs/2507.11077
  - https://arxiv.org/abs/2501.08643
  - docs/zznet-knowledge/04_Diagnostics/p8-p10-p12.md
related:
  - 02_Literature/paper-index.md
  - 02_Literature/mechanism-index.md
  - 04_Diagnostics/p8-p10-p12.md
  - 04_Diagnostics/p6-design.md
  - 01_Foundations/vit-vitpose.md
evidence_level: summary
---

# ViT 中间层、特征稳定性与关键点表征

## 0. 结论先行

- **SPNv3** 的消融给出 zznet-S 架构的直接文献背景：DeiT III IN-22K→IN-1K ViT-S/16 + ViTPose head + 448×448 + σ=2 是 Table 6/8 的最优/默认组合；Table 5 显示预训练方式（DeiT III vs DeiT、IN-1K vs IN-22K）显著影响跨域鲁棒性；Table 7 显示 SA/DA/RC 三种增强各自/组合贡献；ViT 的优势是 latency/无 BatchNorm（batch-agnostic），不是天然比 CNN 更鲁棒。
- **Legrand 2025** 的 KPN 用 HRNet+BiFPN+DSNT，PEM 用 Transformer encoder + positional embedding + 6D rotation 表达；Table 6 显示 encoder/PE/6D rotation 各自带来增益；其 PEM 在测试阶段仅接收 11 个 2D 关键点坐标，不依赖局部图像特征（keypoint representation 另一种用途：keypoint 序列→pose 的 transformer 聚合）。
- **TokenPose / METRO / GKNet / MonSter / PAID-ViT** 提供关键点 token 化、masked token modeling、图关系、多深度/多尺度特征与 illumination-disentangled ViT token 的机制；但 zznet 已有 negative：N2（mdfuse）、N3（msfuse2）、keypoints v7/v9 backbone/LoRA、v8/v91 局部残差等，不能直接套用。
- **仓库诊断（内部）**：P8 身份错配非主瓶颈；P10 误差有强刚体结构（非刚体残差 38–51%），大误差更像整体错误刚体位姿；P12 `overexpose_shadow` 下 Block 10 身份准确率 91.5→81.1%（−10.4 pp），Block 12 −6.7、final_ln −4.4；特征漂移 `kp_rel` 与误差 Spearman 随层升高（deconv2 0.95），但只是相关线索，不能反推因果；P6 逐层 decodability（2026-12-19 已执行）：固定 Probe 下 clean 全量 PCK@10 block2 39.5%→block12 99.3% 单调上升，逐层错误嵌套、GT 逐点选层 Oracle 增益很小。
- **风险**：层稳定性 ≠ 定位可解码性（P6 已测固定 Probe 可解码性）；中间层融合/多尺度头在 S 线 30 epochs 已 negative；Masked token/图关系增加推理成本且可能传播错误；PAID-ViT 改 ViT token 分解，可能改变 strict inference contract 或需单列成本。

---

## 1. 论文 card：SPNv3 的架构/预训练/分辨率/增强消融

**Citation**：Tae Ha Park, Simone D'Amico. *Bridging the Domain Gap for Flight-Ready Spaceborne Vision*. arXiv:2409.11661v2. <https://arxiv.org/abs/2409.11661>（本轮已打开全文，核对 Table 4–8）

| 消融 | 设置 | 结论 / 关键数字 |
| --- | --- | --- |
| Table 4 NORM | EfficientNet-B0 BN→GN；IN-1K BN/BN 基线 7.34/13.90°（3-seed mean） | 仅替换预训练后 BN 为 GN 会大幅退化；若从头用 GN 预训练（350 epochs）可改善 OOD（6.67/12.20°）但成本高；因此 ViT（无 BN）适合 batch-agnostic/onboard training |
| Table 5 pretraining | ViT-T/S/M；none/DeiT/DeiT III；IN-1K vs IN-22K | 无预训练极差；DeiT III 优于 DeiT；ViT-S/16 DeiT III IN-1K E_q* 4.98(0.14)/8.81(0.29)（LB/SL），IN-22K 4.84(0.01)/8.29(0.15)，改善但幅度有限；ViT-M 39.6M IN-22K 4.20/7.73 |
| Table 6 resolution | ViT-S/16 224→448；σ=1/2 | 448×448 σ=2 最好：synthetic 0.47(0.01)、LB 3.16(0.13)、SL 4.53(0.16)、prisma25 1.78(0.11)；224×224 σ=1 为 0.74/4.84/8.29/2.24 |
| Table 7 augmentation | SA / DA / RC 组合（3-seed mean） | baseline（无 SA/DA/RC）LB 6.49°/SL 13.18°；+SA 6.16/9.80；+SA+DA 5.66/10.30；DA+RC（无 SA）4.84/9.22；+SA+DA+RC 4.68/8.50°；SA 对 Sunlamp 提升最大，DA/RC 对 Lightbox 有帮助 |
| Table 8 final | SPNv3-S 22.7M | LB E_q* 3.044(0.234)、SL 4.371(0.314)；E_pose* 0.069/0.097；E_t* 0.016/0.020；与 zznet-S 主表直接可比 |

**对 zznet 的意义**：zznet-S 冻结配置（DeiT III ViT-S/16 IN-22K→IN-1K、448、σ=2、SA/DA/RC 增强）与 SPNv3-S 默认一致；Table 5–7 是“为什么 baseline 这样配”的文献依据，也提示任何改 backbone/分辨率/预训练的候选要面对更高证据门槛（Table 2/5/6 已系统性看过这些维度）。

---

## 2. 论文 card：关键点 token / 图关系 / masked modeling

### 2.1 ViTPose（Xu et al., NeurIPS 2022, arXiv:2204.12484）

- **Role**：SPNv3 / zznet-S 的 head 来源；简单 ViT baseline：ViT backbone + 2 transposed conv（stride 2）+ 1×1 heatmap；512×? / Lightweight deconv head；ViT pose 的表达在 zznet 具体为 k4/stride2/pad1/128 mid/LayerNorm2d/GELU。
- **Relevance**：`01_Foundations/vit-vitpose.md`；head 的 LayerNorm2d 与 batch-agnostic 设计与 SPNv3 一致；ViTPose 本身不是跨域/光照解决方案，只是架构基础。

### 2.2 TokenPose（ICCV 2021, arXiv:2104.03516）

- **Mechanism**：每个关键点对应一个 learnable token，经 Transformer attention 学点间结构关系，再解码回热图（human pose）。
- **Relevance**：N4（关键点结构恢复）的架构参考；zznet 当前无 keypoint token 交互；N3/N2 和旧 keypoints 局部残差 negative 是风险；若引入需计新增参数/FLOPs/时延。

### 2.3 METRO（CVPR 2021, arXiv:2012.09760）

- **Mechanism**：Masked Vertex Modeling（MVM）：训练时随机遮挡部分 joint/vertex token，用其余 token + 图像上下文恢复缺失表示；Human3.6M MPJPE **61.0→54.0**、PA-MPJPE **39.1→36.7**。
- **Relevance**：对应“多点同时缺峰”的历史诊断（hilcf：失败帧约 6 点无 8 px 内候选）；可想象按物理表面成组遮挡关键点 token，训练结构恢复；但这是推理时仍单 forward 仍需 token 交互/额外参数；是否有足够可见点恢复缺峰未验证；P8/P10 提示失败是整体刚体错位而非随机缺失，需谨慎。

### 2.4 GKNet（IFAC 2025, arXiv:2507.11077）

- **Mechanism**：航天器关键点图神经网络，用几何连接关系处理遮挡与对称；Table III 去 GCN 后 RMSE 变差：Satellite01 5.9207→5.3830、Satellite02 37.3007→29.1077、Satellite03 27.0278→24.5821（去 GCN vs 完整? IDEAS 记录；高对称/频繁遮挡的 Satellite02 改善最大）。
- **Relevance**：点间图结构/物理拓扑的航天器证据；但 GKNet 的输入/协议不是 SPEED+ 11-point heatmap + plain EPnP；不能直接作为主表收益；N4/旧 L1-C 的邻近工作。
- **代码**：<https://github.com/Dongzhou-1996/GKNet>。

### 2.5 MonSter（CVPR 2025 Highlight, arXiv:2501.08643）

- **Mechanism**：DINOv2 的 Block 3/6/9/12 特征 + DPT 重组 + Feature Transfer（concat + conv + residual）做多尺度；用于密集匹配/深度。
- **Relevance**：N3-A（msfuse2）的直接结构动机；N3-A 在 zznet-S 上 LB +0.306°、SL −0.068°、SY +0.026°、E_pose/E_t 两域变差（negative）；说明 ViT-S 所有 block 都是 28×28 native，所谓 multi-scale head 只是 resampled pyramid，不能恢复 patch-embedding detail。

### 2.6 PAID-ViT（arXiv:2606.11619, 2026）

- **Mechanism**（已核对摘要/正文片段）：ViT patch tokens 分解为 structure/illumination；illumination head 预测增强参数相关属性；orthogonality regularization；PAUP uncertainty-adjusted attention；raw patch token coarse mask branch（BCE+Dice）；Structured Patch Masking。
- **Relevance**：H3（末段表征/光照解耦）机制参考；与 `04_Diagnostics/p8-p10-p12.md` P12 的“Block 10–12 在 overexpose_shadow 下退化”呼应，但架构改动大、非 strict 11 heatmap + plain EPnP；不能直接立项/声称收益；需要新可证伪机制与对照。

---

## 3. 论文 card：PEM / 关键点序列表示

### Legrand 2025 的 PEM（arXiv:2406.11743v2, Table 6）

- **Input**：11 个预测 2D keypoint 坐标 `(x_k, y_k)`，经 MLP embedding + learnable positional embedding `p^k` → Transformer encoder（6 layers, 64 dim, 256 hidden）→ concat → MLP 3 hidden 256 → normalized translation + 6D rotation。
- **Result**：Table 6 显示 **MLP→+EMB→+ENC→+PE** 逐级改善：LB E_R 4.60→4.55→4.37→4.32°，SL 7.38→7.32→7.08→6.94°；使用 quaternion/4D 表示 7.65/10.10° 明显差于 6D 表示 4.32/6.94°。
- **Relevance**：关键点坐标本身可作为 token 序列学 outlier-resilient pose aggregation（作者称 self-attention 识别一致模式、提供 outliers-resilience）；但 zznet 主表使用 plain EPnP，不采用神经 PEM；若引入 PEM 属 solver/pose-head 变更，必须单列扩展表，与 plain EPnP 对比。

### DSNT（Nibali et al. 2018, arXiv:1801.07372）

- **Mechanism**：对 normalized heatmap 做可微 soft-argmax 得 2D 坐标；Legrand 2025 KPN 用 DSNT + smooth L1。
- **Relevance**：与 zznet argmax+DARK 不同；作为训练 loss 可微桥梁（见 `geometry-supervision.md` §2.4），不可无登记替换测试解码。

---

## 4. 仓库诊断（内部，不是外部论文）

| 诊断 | 关键发现 | 对表征学习的含义 | 边界 |
| --- | --- | --- | --- |
| P8（identity vs localization） | clean PCK@10 99.24%；Hungarian/匹配提升 <0.01 pp；身份错配 81 点（0.061%）；GT 重分配 `overexpose_shadow` fail30 5→5（0 救回） | 失败是主峰缺失/定位错误，不是身份混淆；定位–身份解耦网络缺乏依据 | 冻结 v1.1 seed 2025；合成数据 |
| P10（rigid decomposition） | clean 非刚体能量份额 38.2%（逐帧均值 50.8%）；>30° 3 帧更刚体（31.9%）；非线性刚体拟合 166,466→137,597 px² | 误差有强刚体结构；大误差更像整体错误刚体位姿；支持几何一致性方向但非因果 | 冻结 v1.1；合成 |
| P12（layer stability） | `overexpose_shadow` Block 10 身份准确率 91.5→81.1%（−10.4 pp，CI [−11.6,−9.2]），Block 12 −6.7、final_ln −4.4；`kp_rel` vs error Spearman deconv2 0.95 | 末段 Backbone 是扰动下任务相关表征明显退化阶段；Final LN/Deconv 未完全恢复 | 只测稳定性/身份近邻，不测 decodability；相关非因果 |
| P7（patch/heatmap phase） | 实际 DARK E_shift 0.716 px vs 理想 0.000165 px（+0.714）；但 `E_q*` 平移差 CI 含 0，fail30=0、PnP失败=0、J6 1/20,992 | 空间波动超量化但姿态几乎不受影响；不足以支持 patch embedding 是瓶颈 | 冻结 v1.1；合成验证；整数平移 ±16 |
| P6（逐层 decodability） | 已执行（2026-12-19，v1.1 seed 2025，`results/diagnostics/p6_probe/`）：可解码性随深度单调上升，浅层无互补、Oracle 增益小 | 只能回答固定 Probe 下各层可解码性上界，不等于该层全部信息量 | 已执行；结果见 `04_Diagnostics/p6-design.md` |
| keypoints 线（历史） | DINOv3 ViT-B `v9_dinosurf_e30` LB 0.06035/SL 0.08152 final_pose（与 B 线 default 0.06139/0.08228 相当）；`v9.2_dinos16` 无结果 | backbone swap 没有 drop-in gain；低 backbone LR/LoRA 崩坏 | ViT-B/单 seed/不同 recipe；不能进 S 主表 |

---

## 5. 机制对比与候选假设

| 机制 | 论文/来源 | 仓库对应 | 已有结论/风险 |
| --- | --- | --- | --- |
| ViT 预训练/分辨率/增强 | P01 SPNv3 Table 4–7 | baseline 冻结配置 | 已系统消融；改这些属于高门槛方向；v1.1 来自增强控制 |
| 多深度/多尺度特征融合 | P47 MonSter、P01 SPNv3、P49 ViTPose | N2-A（mdfuse）、N3-A（msfuse2） | 两者均 negative（S 线 30 epochs）；N3 Params 21.97M、FLOPs 46.17G；latency missing |
| Keypoint token / graph interaction | P17 TokenPose、P16 GKNet、P18 METRO | N4（旧 IDEAS）、H3 候选 | 未实现；推理成本；多点错误可能传播；P8 身份非主瓶颈 |
| Masked token / structure recovery | P18 METRO、P04 PVNet、P05 Hu | N6/L2 重建 | 未实现；多个点同时缺峰（hilcf ~6 点）才可能有价值；需确认主峰存在性 |
| Illumination-disentangled ViT tokens | P10 PAID-ViT | H3 候选；P12 线索 | 未实现；改变 ViT token 结构与损失；需新协议/成本与对照；与 C1/C2 negative 区分 |
| Layer-wise decodability probe | P01/P12/P6（内部） | P6 已执行 | 深层单调最强、浅层无互补；“中间层更好”不支持 |
| Keypoint sequence → pose aggregation | P08 Legrand PEM | 系统线/扩展表 | 需改 solver/pose head；主表固定 plain EPnP，不采用；可单列比较 |
| 失败重复性/稳健性 | P50 R2D2、P51 Example Forgetting、P48 Measuring Robustness | M1 旧 IDEAS、P12 线索 | 高重复性不等于高可靠性；跨分布鲁棒性不自动迁移；需实际检验 |

## 6. 可证伪的下一步问题（不授权）

1. **P6 已执行（2026-12-19）**：回答固定 Probe 下逐层可解码性；结果见 `04_Diagnostics/p6-design.md`。
2. **H3（末段表征稳定性）是否因果？** 需设计对 Block 10–12 的干预/正则/特征一致性对照，并证明降 `E_q*`/fail30 而非只降特征漂移；C1/C2 negative 是前车之鉴。
3. **N4/GKNet 点间结构恢复是否解决主峰缺失？** 需要先证明失败帧有其他可靠点可提供结构信息；P8/P10 提示当前误差更像整体刚体错位，若初始 11 点已有系统偏差，token attention 可能传播错误。
4. **PAID-ViT 的 illumination-disentangled 机制是否能在 zznet-S 11 heatmap + plain EPnP 内实现？** 若需改 token/head，必须 report Params/FLOPs/latency 并决定是否作为方法线还是新协议；当前未立项。

## 7. 引用缺口

- P01 SPNv3、P08 Legrand、P10 PAID-ViT 已核对正文/表格片段；P17 TokenPose、P18 METRO、P16 GKNet、P47 MonSter、P49 ViTPose、P50/P51/P48 为 IDEAS 既有引用，未在本轮重新打开全文；引用具体数字前需复核表号。
- DINOv3 论文未在仓库旧 IDEAS 中留存引用（仅有 keypoints 线实验）；若要引用 DINOv3 需另行打开 primary source。
- P6 仅为固定 lightweight Probe 下的可解码性（单 seed、合成数据）；P12 外推受限于单 seed 合成验证集。
