---
id: KB-02-009
title: 光照建模、曝光增强与 D2 相关研究
category: 02_Literature
type: note
status: active
language: zh
created: 2026-12-19
updated: 2026-12-19
audience: [human, agent]
tags: [illumination-generalization, exposure-augmentation, PostLamp, HideAndSeek, domain-randomization, D2, PAID-ViT, DAI-Net]
sources:
  - https://arxiv.org/abs/2406.11743
  - https://arxiv.org/abs/2110.03101
  - https://arxiv.org/abs/2409.11661
  - https://arxiv.org/abs/2606.11619
  - https://arxiv.org/abs/1811.02545
  - "DOI 10.1109/SKIMA47702.2019.8982527"
  - docs/zznet-knowledge/04_Diagnostics/illumination-d2.md
related:
  - 02_Literature/paper-index.md
  - 02_Literature/mechanism-index.md
  - 04_Diagnostics/illumination-d2.md
  - 01_Foundations/augmentation.md
  - 07_Decisions/closed-directions.md
evidence_level: summary
---

# 光照建模、曝光增强与 D2 相关研究

## 0. 结论先行

- **SPEED+ 的光照域差**：Lightbox 是漫射光箱模拟地球反照（albedo），Sunlamp 是直接强光（金属卤素灯）造成过曝、镜面高光、patterned flare 和局部结构被 glow 遮挡；HIL 阈值来自 TRON 标定（`0.169°`、`2.173e-3`）。见 SPEED+ (P03)。
- **Legrand et al. 2025（arXiv:2406.11743）是当前最直接的 SPEED+ 光照/曝光对照**：Table 5 显示在 Brightness+Hide&Seek+Texture+Noise 基础上加 Exposure 使 LB `E_R` 4.75→4.32°、Sunlamp 12.03→6.94°（相对误差约 −9.1% / −42.3%）；同时 Table 4 显示 face segmentation 辅助任务把 `E_R` 从 7.40/12.87° 降到 4.32/6.94°；Table 3 直方图均衡 6.20/8.55°→4.32/6.94°。**这些是不同 backbone/epochs/协议的机制证据，不可直接套成 zznet-S 的收益预测**。
- **与 D2 的关系**：Legrand 的 Exposure 是 PostLamp 风格随机点曝光 + 强 domain randomization 组合；zznet D2-B 是训练期在 Legrand 表面 mask 上施加成对 local shadow/highlight（推理零改动）。二者同属 illumination augmentation，但 intervention、标签来源、训练预算与评测协议不同。
- **仓库证据**：D2-A（random regions）两套压力集改善，但 clean synthetic/Lightbox 退化；D2-B（surface）三 seed Sunlamp 稳健改善（−13.7%，CI 不含 0），但 Lightbox CI 含 0、clean synthetic +5.1%、stress sets 退化（辅助诊断，不否决）；`surface_aligned` 压力集不能解释 Sunlamp。2026-12-18 用户暂缓 lock。FG_LOCK（前景内限制全部增强）导致 lightbox collapse（`E_q*` 28.89°）；C1/C2 surface consistency negative。详见 `04_Diagnostics/illumination-d2.md` 与 `07_Decisions/closed-directions.md`。
- **研究边界**：HIL 已用于 probes 与 D2-B 确认，是 development domain；不得按 HIL 选配方/阈值；不得为优化人工 highlight/shadow 分布而开发；stress sets 自 2026-12-18 起仅辅助诊断、无否决权。

---

## 1. 论文 card：SPEED+ 与光照域差

### 1.1 SPEED+: Next-Generation Dataset for Spacecraft Pose Estimation across Domain Gap

- **Citation**：Tae Ha Park, Marcus Märtens, Gurvan Lecuyer, Dario Izzo, Simone D'Amico. IEEE Aerospace 2022. arXiv:2110.03101v2. <https://arxiv.org/abs/2110.03101>
- **Key facts**（本轮已打开）：
  - Synthetic：59,960 images（80:20 train/val：47,966 / 11,994）；Lightbox 6,740；Sunlamp 2,791（Table I）。
  - Lightbox：light boxes 模拟地球反照；Sunlamp：metal halide arc lamp 模拟 1.0 solar constant 直接光，产生过曝/glow/flare。
  - Post-processing：lightbox 用 binary mask 换背景 + blur/noise；sunlamp 因为强 glow 不能直接用 binary mask（否则泄露 silhouette），改用 `regionfill` 模糊掉设施组件但保留 target 周围 glow；人工剔除后得到 6,740 / 2,791。
  - Thresholds：SPEC2021 定义 `θ_q=0.169°`、`θ_t=2.173 mm/m`；`E_pose* = E_q*[rad] + Ē_t*`。
- **Relevance**：所有光照/曝光文献与 D2 压力集必须放在这个数据形成机制下理解；Sunlamp 的 glow/flare/过曝不是简单亮度变化。

---

## 2. 论文 card：Legrand et al. 2025（Domain Generalization for In-Orbit 6D Pose Estimation）

- **Citation**：Antoine Legrand, Renaud Detry, Christophe De Vleeschouwer. arXiv:2406.11743v2 (2025); JAIS 2025, DOI 10.2514/1.I011498. 本轮已打开 arXiv 正文核对 Table 2–6 与 §3.3/4.3。
- **Setting**：SPEED+ synthetic train；GT keypoint crop 256×256；11 Tango keypoints；PEM 预测 6D pose（不是 plain EPnP）。
- **Key mechanism**：
  1. KPN：HRNet + 4-layer BiFPN → 11 heatmaps → DSNT 坐标；
  2. 输入 histogram equalization；
  3. 多任务：spacecraft seg + 6-face seg（由 pose 4 corners 近似 face mask，遮挡处理；推理移除辅助头）；
  4. Domain Randomization：Gaussian noise、Brightness & Contrast、Hide&Seek、**Exposure（PostLamp 启发）**、Texture（NST 或 Fourier amplitude noise 保相位）、no aug；RandAugment-like 每图选 3 种串联。
- **Key numbers（Table 2–6）**：

| 实验 | 设置 | Lightbox E_R / E_T / S*P | Sunlamp E_R / E_T / S*P | 备注 |
| --- | --- | --- | --- | --- |
| Table 2 | Ours (HRNet) | 4.32° / 0.09 m / 0.09 | 6.94° / 0.14 m / 0.14 | 6.3 GFlops |
| Table 2 | Ours (Lite-HRNet) | 7.42° / 0.14 m / 0.15 | 15.12° / 0.20 m / 0.30 | 1.2 GFlops |
| Table 2 | EagerNet | 1.75° / 0.09 m / 0.04 | 2.66° / 0.013 m / 0.06 | 外部强基线（>19 GFlops） |
| Table 2 | SPNv2 w/o ODR | 7.99° / 0.22 m / 0.17 | 10.37° / 0.23 m / 0.22 | 20.8 GFlops |
| Table 3 | Hist equalization ✕→✓ | 6.20→4.32° | 8.55→6.94° | 直方图均衡 |
| Table 4 | Aux seg none→spacecraft→faces→both | 7.40→5.22→4.77→4.32° | 12.87→9.47→9.67→6.94° | both 最好 |
| Table 5 | full aug vs remove Exposure | 4.32 vs 4.75° | 6.94 vs 12.03° | 加 Exposure 相对降低 9.1% / 42.3%（IDEAS 口径） |
| Table 5 | no aug | 40.71° | 106.33° | 说明域随机化必要 |
| Table 6 | PEM MLP→+EMB→+ENC→+PE（6D） | 4.60→4.55→4.37→4.32° | 7.38→7.32→7.08→6.94° | +PE 最好；4D quaternion 7.65/10.10° |
| Table 1 / §4.1 | HIL counts | 6,740 | 2,791 | 与 zznet 相同 |

- **与 zznet 可比性**：同 SPEED+ HIL、GT keypoint crop、11 keypoints、HIL star score，但使用 HRNet/BiFPN/DSNT/Transformer PEM、256 输入、6.3 GFlops、400 epochs KPN + 50 epochs PEM、无 plain EPnP；**不可直接混表**。
- **对 zznet 的启示**：
  - Exposure 是 Sunlamp 最大增益之一；但 Legrand 是全局/随机点曝光 + 强 DR 组合，不是局部 surface mask；zznet D2-B 只改善 Sunlamp 稳健、Lightbox 不确定，机制上仍需区分。
  - Face segmentation 在该 recipe 下收益大；但 zznet C1/C2、keypoints v1–v5.2 均 negative，不能直接照搬；需解释 backbone/epochs/labels/architecture 差异。
  - Histogram equalization 是测试/输入侧简单技术（会改变 HIL 图像统计），在 zznet 中若使用属于 inference/protocol 变更，不在当前主表，需单列且需用户确认。
  - 该文使用的 surface/face mask 由 pose 近似而来，这与 zznet 的 `legrand_surface_mask` 标注来源相关，需在 provenance 中说明。

---

## 3. 论文 card：曝光增强、遮挡/擦除与纹理增强

### 3.1 PostLamp / Illumination-based data augmentation（Sakkos et al., SKIMA 2019）

- **Citation**：Dimitrios Sakkos, Hubert P. H. Shum, Edmond S. L. Ho. *Illumination-based data augmentation for robust background subtraction*. SKIMA 2019, DOI 10.1109/SKIMA47702.2019.8982527.
- **Mechanism**：对图像施加合成光照变化/曝光扰动以提升对光照变化的鲁棒性；Legrand 2025 引用 [58] 作为 Exposure augmentation 的灵感来源（多随机点过曝模拟）。
- **Relevance**：D2 的“局部曝光”与 PostLamp 的“随机点曝光”相似，但 D2-B 做 shadow/highlight 成对方向与 surface mask 支撑；D2-A 用随机低频区域；这是对 PostLamp 的 geometric-aware 变体。
- **Caveat**：非航天器/非 SPEED+；仅增强机制参考。

### 3.2 Hide-and-Seek（Singh et al., 2018, arXiv:1811.02545）

- **Link**：<https://arxiv.org/abs/1811.02545>（Legrand 2025 引用 [57]，本轮已核对摘要/正文）
- **Mechanism**：随机隐藏图像 patch（patch-based erasing），迫使模型不依赖单一局部线索；用于弱监督定位及鲁棒性。
- **Relevance**：Legrand 2025 用 Hide&Seek 处理 under-exposed parts；与 D2 signal 互补（D2 不是遮挡擦除，而是阴影/高光）；在 zznet 中若引入属于训练增强变更，需作为 D2 之外的新机制验证。

### 3.3 Texture augmentation：Neural Style Transfer / Fourier amplitude noise

- **Legrand 2025 使用**：Texture augmentation（NST 或 FFT magnitude noise 保 phase）；Table 5 显示 texture 是 Sunlamp 重要贡献之一（去掉后 12.37°/12.03° 级别退化）。
- **zznet 对应**：`style-augmentation`（Jackson et al. CVPRW 2019）已在 baseline 增强链；zznet 最近邻实验 `style_mechanism` probe（历史 B 线）样本太少；D2/C1-C2 研究的是几何/光照，不是 texture。
- **Note**：Fourier 纹理增强不在 zznet 当前增强链；若作为新假设需重新立项，不可与 D2 混成“已验证组合”。

### 3.4 DAI-Net（CVPR 2024）

- **Citation**：Du et al. *Boosting Object Detection with Zero-Shot Day-Night Domain Adaptation*. CVPR 2024. <https://openaccess.thecvf.com/content/CVPR2024/papers/Du_Boosting_Object_Detection_with_Zero-Shot_Day-Night_Domain_Adaptation_CVPR_2024_paper.pdf>（IDEAS 既有引用；未复核全文）
- **Mechanism**：Retinex 分解 `I = R ⊙ L`，辅助 reflectance learning；DARK FACE 原始 15.2%、直接合成低光训练 11.6%、加 reflectance decoder 20.5%。
- **Relevance**：光照解耦/不变表征的机制参考（与 PAID-ViT 的 structure/illumination 分离同方向）；zznet 的 D1-A（明暗交换一致性）曾引用；未实现、非航天器协议。

### 3.5 PAID-ViT（arXiv:2606.11619, 2026）

- **Citation**：*Precision-Aware Illumination-Disentangled Vision Transformer for Spacecraft 6D Pose Estimation*. arXiv:2606.11619 (2026). <https://arxiv.org/abs/2606.11619>（本轮已打开摘要/正文片段）
- **Mechanism**（已核对正文片段）：
  - ViT patch tokens 经 IDTD 分解为 structure tokens `S` 与 illumination tokens `l`；structure stream 预测 patch-level reliability；
  - illumination head 预测 augmentation-derived illumination attributes；orthogonality regularization 减少两流信息泄漏；
  - PAUP：用预测 patch uncertainty（`log σ²`）调整 attention（不确定性越大权重越小）；
  - coarse mask branch 接在 raw patch tokens 上做前景监督（BCE+Dice），鼓励日照鲁棒的边界特征；
  - Structured Patch Masking（SPM）训练时扰动 uncertainty；
  - 目标仍是 6D pose regression（非 11-point heatmap + plain EPnP）。
- **Relevance**：对 `06_Hypotheses` 的 H3（表征稳定性）与光照解耦有直接文献支持；但其 architecture/损失与 zznet strict 接口不同，只能作为机制证据；注意 2026 arXiv 为较新 preprint/论文，引用前需核对版本与表号。

---

## 4. zznet / 仓库自身的光照与曝光证据（内部，非外部论文）

| 项目 | 结果 / 状态 | 证据 |
| --- | --- | --- |
| Baseline 增强链 | RC_mix → DeepAugment CAE → style → Table-1 ops；D2 附加在 Table-1 后、normalize 前 | `01_Foundations/augmentation.md`、`configs/active/zznet-S-baseline.yaml` |
| `noflip` + `shift` | v1.1 = baseline + `SKIP_GLOBAL_FLIP=True` + `SHIFT_ONLY=False`；D1 对齐审计 v1.1 CAE option8 位移 0.18 px，全局翻转 0 | `04_Diagnostics/alignment.md`、`05_Experiments/baseline-s.md` |
| FG_LOCK | 前景内限制全部增强 → Lightbox collapse（`E_q*` 28.89°，fail30 26.62%） | `05_Experiments/preprocess-line.md` |
| C1/C2 surface consistency | C1/C2 两域退化；一致性收敛但无定位/位姿收益 | `07_Decisions/closed-directions.md` |
| D2-A / D2-B audit | 触发 29.49%；A/B 面积/光度逐像素匹配；B 区域更紧致/单连通 | `04_Diagnostics/illumination-d2.md` |
| P5 | 冻结 v1.1 clean 0.514°，clean+D2-B 0.631°，clean+D2-A 0.983°；train_aug 5.613°，train_aug+D2-A 14.514°，train_aug+D2-B 10.080° | `04_Diagnostics/illumination-d2.md` §2 |
| 压力集 | core 512（9 条件）、near-side 2048（overexpose_shadow）、D2 independent 2048（polygon/ellipse）、surface/random-aligned 2048 | `03_Benchmarks/speed-plus.md`、`04_Diagnostics/illumination-d2.md` |
| D2-B 3-seed | `E_q*` LB 2.860±0.043°/SL 3.425±0.040°；LB CI 含 0、SL 稳健 −13.7%、clean synthetic +5.1%、stress 退化；2026-12-18 暂缓 lock | `00_Index/current-state.md`、`09_Paper/results-comparison.md` |
| 边界 | HIL 已为 development domain；stress 无否决权；不得优化人工 highlight/shadow | `08_Protocol/evidence-boundaries.md` |

---

## 5. 机制对比与未解决问题

| 机制 | 代表来源 | 在 zznet 的状态 | 关键差异 / 风险 |
| --- | --- | --- | --- |
| 全局/随机点曝光增强（PostLamp） | P08 Legrand 2025 Table 5；P40 Sakkos | 未直接使用；D2-A 用随机低频区域 | 随机点 vs 表面局部；Legrand 是强 DR 组合，不能单独归因 exposure |
| Surface-mask local exposure（D2-B） | 本项目 D2-B / P08 surface mask | 3-seed confirmed；pending user lock | 仅 Sunlamp 稳健；clean synthetic/stress 退化；机制未完全解释 |
| Random-region local exposure（D2-A） | 本项目 D2-A | 单 seed；压力集好、clean/HIL LB 差 | 作为 D2-B 对照；不能宣布 positive |
| Face/spacecraft segmentation MTL | P08 Table 4；P10 coarse mask；P05 Hu | 旧 keypoints 线 v1–v5.2 negative；C1/C2 negative | 不同 backbone/epochs/头部；不能直接重启普通分割 |
| Illumination disentanglement（PAID-ViT / DAI-Net） | P10 / P41 | 未实现 | 需要改 ViT/pose head；可能超出 single-forward 11-heatmap 接口或需单列成本；需新协议/立项 |
| Histogram equalization | P08 Table 3 | 未实现；测试输入变换 | 改变 HIL/合成输入统计，属 inference/protocol 变更，不能无登记混入 |
| Texture/Fourier augmentation | P08 / P42 / P43 / P44 | style/DeepAug/RC 已在 baseline；Fourier 未用 | 与 D2 正交；可作后续研究但需新对照 |
| D1 cross-view consistency / equivariance | P45 / P46 | noflip/shift 已并入 v1.1；D1 余项未做 | 需排除普通多视图正则/随机区域解释 |

### 开放问题

1. **D2-B 为什么 Sunlamp 稳健而 clean synthetic/stress 退化？** surface-aligned stress 不能解释；是真实域光照统计与 mask 对齐的交互，还是训练分布改变了样本权重？目前 missing 机制解释，不能用压力集否决。
2. **Legrand 的 face segmentation 为何与其结果正相关，而 zznet keypoints 线普通分割 negative？** 差异可能来自 HRNet/400 epochs/DSIM/face mask 近似、类别平衡、backbone 与损失配比；需要新可证伪实验，不能直接照搬。
3. **D2-B 的 Lightbox 不显著是否因效应量太小/种子不足？** 3 seeds 汇总 CI 含 0；若用户决定锁定需在 main table 披露，或扩展 seeds（需用户确认）。
4. **是否需要在 Stage 5 补 latency/efficiency？** 当前 D2-B 推理同 v1.1（22,725,003 / 48,070,150,144，latency `missing`）；效率 claim 尚缺。

## 6. 引用缺口

- P08 的完整作者/期刊信息已核对；Table 2–6 已核对。P40/P39 仅核对元数据/摘要；P41/P42/P43/P44/P45/P46 为 IDEAS 既有引用，未在本轮重新打开全文。
- PAID-ViT 为 2026 arXiv；需确认最终发表状态与表号。
- PostLamp 的具体增强公式没有在 Legrand 正文展开；若要在 zznet 复现需读原文/实现，不能凭记忆。
