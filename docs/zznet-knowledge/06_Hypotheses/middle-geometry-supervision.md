---
id: KB-06-005
title: 三维几何感知的中间层深监督（v1.9 后缀 `midgeom_fixed` / `midgeom_camera` 方案）
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-19
updated: 2026-12-24
audience: [human, agent]
tags: [stage4, middle-supervision, geometry-supervision, 3D-direction, ViT, Block10, deep-supervision, D2-B]
sources:
  - configs/active/zznet-S-midgeom-fixed.yaml
  - configs/active/zznet-S-midgeom-camera.yaml
  - configs/active/zznet-S-midgeom-f.yaml
  - configs/active/zznet-S-midgeom-g.yaml
  - src/tools/diagnostics/verify_middle_geometry.py
  - src/tools/diagnostics/verify_midgeom_fg.py
  - results/diagnostics/middle_geometry_verify/summary.json
  - results/diagnostics/midgeom_fg_verify/summary.json
  - docs/zznet-knowledge/04_Diagnostics/p6-design.md
  - docs/zznet-knowledge/04_Diagnostics/README.md
related:
  - 06_Hypotheses/candidate-innovations.md
  - 06_Hypotheses/novelty-review.md
  - 00_Index/current-state.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: primary
---

# 三维几何感知的中间层深监督（v1.9 后缀 `midgeom_fixed` / `midgeom_camera` 方案）

## 0. 状态与结论先行

- **状态**：**2026-12-19 用户确认将 MidGeom-B（camera）更新为当前方法线配方 `zznet_v2`**（配置 `configs/active/zznet-S-midgeom-camera.yaml`；A=fixed 保留为同容量对照）；A 仅 seed 2025，B 已补齐 seed 2025/2026/2027 三域测试，结果见 §9 与 `experiments/baseline_s/zznet-S_baseline_v1.9_midgeom_{fixed,camera}_261219_seed*/`。未正式进入 Stage 5 / 锁定最终论文方法。
- Working Baseline = `zznet_v1.9`（D2-B，`configs/active/zznet-S-d2b-surface-exposure.yaml`）；保留冻结基线 `zznet-S-baseline` 与 `zznet_v1.1` 对照，不锁定最终方法，继续 Stage 4。
- 两组实验共用同一 D2-B 配方（noflip、shift、预训练权重、增强顺序、D2-B surface local exposure、AdamW/cosine、30 epochs、batch 32、seed 2025、`model_final`），均从原始 DeiT III 预训练权重初始化，不从 v1.9 权重续训。
- 工程验证 25 项全部通过（`src/tools/diagnostics/verify_middle_geometry.py`，输出 `results/diagnostics/middle_geometry_verify/summary.json`）：旋转方向、单位方向范数、A/B 目标能量一致性、恒等/90°/180° 旋转标签、44×112×112 输出与负值保留、损失口径、Block 1–10 梯度路径、推理跳过辅助头与回退输出逐位一致、训练/推理参数与 FLOPs 均已核对。
- 文献定位：**location maps、Part Orientation Fields、intermediate deep supervision 均为已有机制**；本方案属于这些机制在 spacecraft pose + ViT-S/16 中间层上的新应用/组合，未完成系统 citation chain，**不写 novelty/first，暂按 `insufficient-search` 披露**（详见 §7 与 `02_Literature/citation-tracker.md`）。

## 1. 研究假设（H1-geom-mid）

> 当局部视觉信息因光照、遮挡或域差异而退化时，仅依赖二维关键点热图监督的网络可能形成错误但具有刚体一致性的整体姿态表征；在 Backbone 中间层显式监督关键点的三维空间方向，有望增强模型对整体几何朝向的辨别能力。

- **假说来源**：项目诊断（P6/P8/P10/P12/S1）+ 几何约束推导；外部机制先例见 §7。
- **机制分解**：
  - Setting / inference contract：SPEED+ Protocol A（GT RoI ×1.2，448 输入，11 点热图，UDP/DARK，plain EPnP，单次前向，单模型）；模型线开放训练侧辅助头与损失，推理仍只保留原 Backbone + ViTPose Heatmap Head。
  - Failure mode / signature：Lightbox / Sunlamp `E_q*` 与 `fail30`（raw angular error >30° share）偏高，尾部由整体刚体位姿错误/多点共同失败主导；预期现象是 `E_q*`/`fail30` 下降、PCK@5/10/20 与 J6 改善，而非只降 clean synthetic。
  - Primitive：ViT 中间层（Block 10）特征需要同时编码**关键点 2D 位置**与**随姿态变化的 3D 单位方向**，使整体几何朝向在进入末段 Block 11–12 之前就被约束；对比 A（固定本体方向）剥离“姿态相关 3D 信息”的贡献。
  - Intervention：Block 10（0-based index 9）输出 384×28×28 → training-only P6 probe 辅助头 → 44×112×112（11 位置 + 33 方向），线性输出；辅助损失 `0.1 * L_aux`。
  - Competing mechanisms：额外容量/正则、更长有效监督、标注信息泄露、仅关键点热图重复监督（A 对照可吸收大部分）；固定/随机方向 broken-correspondence 对照留待后续归因。

## 2. 两组实验与配方

| 配置 | 实验 A：固定方向对照 | 实验 B：三维方向核心候选 |
| --- | --- | --- |
| 定位 | 同容量对照 | 核心方法候选 |
| 配置路径 | `configs/active/zznet-S-midgeom-fixed.yaml` | `configs/active/zznet-S-midgeom-camera.yaml`（`zznet_v2` 当前配方） |
| `EXP_NAME` | `zznet-S_baseline_v1.9_midgeom_fixed_261219_seed2025` | `zznet-S_baseline_v1.9_midgeom_camera_261219_seed2025` |
| Parent recipe | v1.9 D2-B | v1.9 D2-B |
| `MODE` | `research` | `research` |
| Backbone | ViT-S/16（DeiT III IN-22K→IN-1K 原始预训练） | 同左 |
| 辅助层 | Block 10（0-based 9）直接输出，去 CLS，384×28×28 | 同左 |
| 辅助输出 | 44×112×112 | 同左 |
| 方向标签 | `d_i = u_i`（固定本体方向） | `d_i = R_object_to_camera @ u_i` |
| `DIRECTION_FRAME` | `'fixed'` | `'camera'` |
| 辅助损失权重 | `MODEL.HEAD.LOSS_FACTORS [1.0, 0.1]` | 同左 |
| Epoch / batch / seed | 30 / 32 / 2025 | 同左 |
| 正式权重 | `model_final.pth.tar` | 同左 |

- 两份配置除 `EXP_NAME` 与 `MIDDLE_SUPERVISION.DIRECTION_FRAME` 外逐字段一致（验证脚本自动比对）；相对 v1.9 仅增 `MODE`、`geom_dir` 辅助头/损失因子与 `MIDDLE_SUPERVISION` 条目，增强/优化器/调度器/预算/评测协议不变。
- 辅助头结构沿用 P6 ProbeHead：`Input LayerNorm(384)` → `ConvTranspose2d(384→128, k=4, s=2, p=1, bias=False)` → `LayerNorm2d + GELU` → `ConvTranspose2d(128→128, k=4, s=2, p=1, bias=False)` → `LayerNorm2d + GELU` → `Conv2d(128→44, 1)`；参数 1,055,532。仅最后 1×1 Conv 使用 ViTPose 主头同款初始化（normal std=0.001、bias=0），其余层保持 PyTorch 默认初始化；构造该辅助头时保存并恢复 CPU RNG 状态，不改变相对 v1.9 的 DataLoader 随机序列。
- 推理主路径保持：RGB 448 → ViT Block 1–12 → Backbone Final LayerNorm → 原始 ViTPose Heatmap Head → 11×112×112 → UDP/DARK → plain EPnP。辅助头在 `eval()` 时显式跳过；Backbone 的中层 hook 仅在 `train()` 注册，`eval()` 时移除并只返回原始单特征。

## 3. 三维方向标签与旋转约定

- 3D 关键点来源：`src/utils/models/tangoPoints.mat`（11 个 `P_i`）。
- `P_center = mean(P_i)`；`u_i = (P_i - P_center) / ||P_i - P_center||`（实测范数 0.99999994–1.0）。
- 2D 高斯热图 `G_i` 直接复用现有 `HeatmapGenerator`（sigma=2、UDP、裁剪/坐标映射/出框逻辑，`REFLECT_KEYPOINTS=False`）。
- **旋转约定**：数据集 `_load_annotations` 存 `rotationmatrix = quat2dcm(q_gt)`；`src/utils/postprocess.py:project_keypoints` 实际使用 `transpose(quat2dcm(q))` 做 object→camera 变换，因此**本体到相机旋转是 `rotationmatrix.T`**。实验 B 取
  `d_i = rotationmatrix.T @ u_i`（实现中等价行向量形式 `U @ rotationmatrix`）。
- 实验 A：`Y_i = [G_i, G_i*u_ix, G_i*u_iy, G_i*u_iz]`；实验 B：`Y_i = [G_i, G_i*d_ix, G_i*d_iy, G_i*d_iz]`。
- 固定通道排列：`[0:11]` 位置通道，`[11:22]` x 方向，`[22:33]` y 方向，`[33:44]` z 方向。方向分量允许负值；最终输出为线性 1×1 Conv，无 ReLU/Sigmoid/空间 Softmax。
- 数据适配：`src/dataset/target_generators/direction_generator.py` 按配置构造 `[11,3]` 方向目标；`dataset/build.py` 与 `ROISPEEDPLUSDataset.py` 复用已有 2D heatmap 与 `rotationmatrix`，不新增磁盘标签；`nets/build.py` 的 research target whitelist 已加入 `direction`。

## 4. 损失函数

- 主热图仍为原始 MSE `L_main`。
- 辅助损失（`src/nets/loss/middle_geometry_loss.py: LossGeomDirectionMSE`）：
  - `L_pos = mean_(b,i) sum_(x,y) (H_pred - G)^2`
  - `L_dir = mean_(b,i) sum_(x,y) sum_(c=x,y,z) (V_pred_c - G*d_c)^2`
  - `L_aux = 0.5 * (L_pos + L_dir)`
  - `L_total = L_main + 0.1 * L_aux`
- 严格沿用现有热图口径：spatial-sum → keypoint-mean → batch-mean；**不对 44 通道做无差别 mean**。验证脚本用“只扰动 x 方向通道”检验 delta loss 精确等于 `0.5 * delta^2 * 8 * 8`（实测 0.02880 vs 期望 0.02880）。
- 权重来自 `MODEL.HEAD.LOSS_FACTORS [1.0, 0.1]`，`loss_items` 额外记录 `geom_dir`（`L_aux` 未乘 0.1）、`geom_pos`、`geom_ori`；TensorBoard key tags 已同步加入 `train/geom_dir`、`train/geom_pos`、`train/geom_ori`。未开展 λ 扫描；初始权重梯度量级核对见 §5。

## 5. 工程验证摘要（无训练/无正式测试/无原始数据）

脚本：`src/tools/diagnostics/verify_middle_geometry.py`；结果：`results/diagnostics/middle_geometry_verify/summary.json`（25/25 pass）。

| 验证 | 结果 |
| --- | --- |
| 配置 A/B 公平性 | 仅 `EXP_NAME`、`DIRECTION_FRAME` 不同；B 相对 v1.9 仅声明字段变化；非法组合被拒绝 |
| 单位方向与旋转方向 | `||u_i||∈[0.99999994,1]`；随机旋转 `d` 与 `rotationmatrix.T @ u` 最大误差 4.8e-8；与 `project_keypoints` 投影差 0.0、方向差 7.6e-8 |
| 已知 90°/180° | 方向与投影均符合预期，最大误差 0.0 |
| 恒等旋转 A/B | 方向逐位一致（max abs 0.0） |
| 目标能量 | `dir energy_A=138.2301`、`_B=138.2301` 与 `pos=138.2301`；总能量 A/B 相同 276.4601（float32 舍入内） |
| 输出维度/负值 | 输出 `[1,44,112,112]`；强制负 bias 后输出全为 −1.0，确认线性无截断 |
| 损失公式/通道 | 精确目标 loss=0；手动公式一致；单通道 delta 精确匹配；无 44 通道 mean |
| 梯度路径 | 仅 aux loss 反传：Block 1–10（index 0–9）梯度有限非零，Block 11–12（index 10–11）与主 head 为 `None`；辅助头梯度有限 |
| 训练前向 | `loss_items` 含 `hmap/geom_dir/geom_pos/geom_ori`；`total_loss = hmap + 0.1*geom_dir` 精确一致 |
| 推理路径 | 推理时辅助头调用 0 次、Backbone 只返回 1 个特征、aux hook 在 eval 为 `None`；相同主干权重下 A 与 v1.9 baseline 输出 max abs = 0.0 |
| 部署剥离 | `strip_training_only_heads()` 后 state_dict keys 与 baseline 完全相同、输出逐位一致；推理参数 22,725,003；训练参数 23,780,535（+1,055,532） |
| FLOPs | baseline v1.9 与 A 均为 48,070,150,144（一致，无推理旁路） |
| 辅助头初始化 | 仅最终 1×1 Conv 为 ViTPose 初始化：weight std 0.00101、bias max 0；deconv1 仍为 PyTorch 默认 init（std 0.0128） |
| 随机序列 | 构造辅助头前后 CPU RNG 状态不变；同 seed 下 v1.9 与 A/B 构造后的 RNG state 逐位相同；共享 backbone/heatmap 权重逐位相同 |
| 初始梯度量级（448×448 合成张量、共享 Backbone 单独统计） | 随机 init 主头：main 0.792 vs weighted aux 0.063，比值 0.080；实际 DeiT III 预训练初始化 + ViTPose 主头：`L_main=12.94`、`L_aux=13.75`、`0.1*L_aux=1.38`，共享 Backbone 梯度范数 main=7.641 / weighted aux=0.376，比值 0.049、cos 0.283；未见辅助项主导；未调权重 |

## 6. 风险、边界与后续评测

- **待确认/未完成**：本轮未训练、未正式测试；`latency` 仍为 `missing`（未用训练权重测同条件时延，不宣称实测零开销）；预计显存增量来自训练期 Block 10 特征副本与辅助头反传（参数 +1.06M，448 输入下辅助分支输出 44×112×112，batch 32 约数 GB 级训练激活增量，需训练时用 `peak_memory_mb` 实测）。
- **局限**：单 seed（2025）探索、30 epochs 未收敛；A 只控制“固定方向同容量/同监督位置”，无法完全排除额外正则；B 的相机方向依赖合成真值旋转（仅训练用，推理不输入）；压力集仅辅助诊断、无否决权；HIL 已是开发域，不盲测；不得用去帧/挑 epoch 得收益。
- **预期评价**（首轮与 v1.9 seed 2025 同条件对比；基线 `E_q*` 2.8822° / 3.4411°、`E_t*` 0.01541 / 0.01803、`E_pose*` 0.06571 / 0.07809、`fail30` 52/6740 与 23/2791）：
  - 主表：`E_q*`、`E_t*`、`E_pose*`、`fail30`；Median/P95/P99；PCK@5/10/20、J6。
  - 救援分析：原始失败帧救回数、原始正常帧新增失败数、原始旋转误差 ≤5° 样本是否整体退化。
  - 成本：Params（训练/推理分开）、FLOPs、同条件 latency；机制：synthetic clean/stress。
  - 判读：A vs v1.9 = 固定方向编码的中间层深监督效果；B vs A = 随姿态变化三维方向信息额外收益；B vs v1.9 = 完整方法跨域价值。
- **历史负结果的处理**：不复用 N2/N3 多深度特征融合（不在推理融合多深度特征）；不复用 C1/C2 跨光照一致性；不复用旧 keypoints 线分割/表面特征/布局先验（v2.1/v2.2/v8_layprior 均不重开）；本方案只新增训练期中间层方向辅助监督，推理完全不改。

## 7. 文献依据、先例与 novelty 边界

> 检索 cutoff：2026-12-19；渠道：WebSearch/WebFetch 打开 arXiv/会议页摘要与正文；**未完成完整 backward/forward citation chain 与多轮饱和度检查**，因此对外不作 novelty/first 声明。完整记录见 `02_Literature/citation-tracker.md` §5 与 `02_Literature/geometry-supervision.md` §8。

| 已有工作 | 已有机制 | 与本方案关系 / 区别 |
| --- | --- | --- |
| VNect（SIGGRAPH 2017） | 2D heatmap 外增加每关键点 3 个 location maps `X_j,Y_j,Z_j`，在 2D 峰值处读取 3D 坐标 | **已有 Location Maps 机制**；本方案把 3 个方向分量作为**训练期中间层辅助监督**，不进入推理/不读取坐标，且监督的是单位方向而非绝对 3D 位置 |
| Monocular Total Capture（CVPR 2019） | Part Orientation Fields：单位向量（骨段方向）写入 3 通道空间热图 | **已有 3D orientation heatmap 机制**；本方案在 ViT Block 10 的特征图坐标上预测 keypoint-wise 方向通道 `G_i*d_i`，使用 GT 相机旋转而非人体骨段，且推理不使用辅助输出 |
| Deep Supervision with Shape Concepts（DISCO, CVPR 2017） | 在隐藏层依次监督中间概念（viewpoint/visibility/3D/2D keypoint），加权反传正则化合成→真实泛化 | **已有 intermediate deep supervision 机制**；本方案把“关键点 3D 方向”作为 ViT-S/16 Block 10 的单一辅助概念，并配同容量固定方向对照 |
| Deeply-Supervised Nets（AISTATS 2015） | 中间层 companion loss 直接监督隐藏层特征判别性 | 中间层深监督的一般先例；本方案不是分类 companion classifier，而是几何方向热图回归 |
| Optimizing Multi-Task Learning for Accurate Spacecraft Pose Estimation（arXiv 2410.12679, 2024） | spacecraft 上多任务：direct pose/heatmap/bbox/seg；只有 heatmap 有正贡献，bbox 无显著影响、seg 退化 | 支持“辅助任务需与目标几何一致”，并提示普通 segmentation 辅助风险；不是中间层方向监督 |
| SPNv3（arXiv 2409.11661v2 / JSR 2025） | ViTPose + 11 关键点热图 + 合成训练 + 增强；22.7M SPNv3-S | 当前 zznet-S 主干/协议来源；未使用中间层几何辅助监督 |
| GAP-GDRNet（arXiv 2607.02360, 2026） | spacecraft 上 GDR-Net 风格 dense 2D-3D coordinate/mask/region 监督 + AFR/PGSA；无真实域 sim2real 声明 | 最接近的 spacecraft 几何监督先例，但监督在 dense coordinate/mask 输出端、ConvNeXt/GDR-Net/Patch-PnP pipeline、不同数据集/协议；与“11 点热图 + Block 10 方向深监督 + plain EPnP”不同型，仅作机制/边界参考 |

- **已有方法/机制**：Location Maps、POF、intermediate deep supervision 均已有明确先例。
- **已有机制的新应用**：将 keypoint-wise 3D 单位方向热图作为 ViT 中间层的 training-only 辅助监督，用于 SPEED+ spacecraft 11 点热图位姿估计，并设计 fixed-direction 同容量对照分离姿态相关方向信息。
- **潜在方法创新（待查证）**：与推理零开销的边界、fixed-vs-camera 方向对照、以及 Block 10 选择（基于 P6）组合的实验设计；在完成系统 citation chain（backward/forward/lateral、2-hop、cutoff/version 记录）前，分类保持 `insufficient-search`，不称 first/novel/SOTA。

## 8. 训练运行记录（2026-12-19 01:33 启动）

- 用户确认后在两卡分别启动；均从头加载 DeiT III 预训练权重（SHA256 `7936e704…584f`），启动日志确认 `Head #1 heatmap 1,050,507` / `Head #2 geom_dir 1,055,532` / `Total parameters 23,780,535`。
- 实验 A（fixed）：GPU 0，`EXP_NAME=zznet-S_baseline_v1.9_midgeom_fixed_261219_seed2025`，配置 `configs/active/zznet-S-midgeom-fixed.yaml`，日志 `logs/zznet-S_baseline_v1.9_midgeom_fixed_261219_seed2025.console.log`。
- 实验 B（camera）：GPU 1，`EXP_NAME=zznet-S_baseline_v1.9_midgeom_camera_261219_seed2025`，配置 `configs/active/zznet-S-midgeom-camera.yaml`，日志 `logs/zznet-S_baseline_v1.9_midgeom_camera_261219_seed2025.console.log`。
- 启动后前 29 个 batch 正常推进：`hmap≈12.4–12.7`、`geom_dir≈13.2–13.5`，GPU 占用约 17.2 GiB/卡；未出现 NaN/报错。结果待训练完成后按实验记录原则刷新。

## 9. 结果（2026-12-19，seed 2025 单模型 + B 三 seed）

### B（camera）三 seed（2025/2026/2027）

| seed | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / fail30 |
| --- | --- | --- | --- |
| 2025 | 2.7233° / 0.01594 / 0.06347 / 52 | 3.4839° / 0.01761 / 0.07842 / 26 | 0.5851° / 4 |
| 2026 | 2.7407° / 0.01624 / 0.06407 / 45 | 3.4128° / 0.02038 / 0.07994 / 25 | 0.5984° / 4 |
| 2027 | 2.7693° / 0.01728 / 0.06562 / 47 | 3.3138° / 0.01781 / 0.07565 / 23 | 0.6073° / 5 |
| mean ± std | 2.744 ± 0.023° / 0.01649 / 0.06439 / 0.712% (144) | 3.403 ± 0.085° / 0.01860 / 0.07800 / 0.884% (74) | 0.597 ± 0.011° / 0.036% (13) |

### A（fixed）seed 2025 对照

| 臂 | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / fail30 |
| --- | --- | --- | --- |
| v1.9 D2-B seed 2025 | 2.8822° / 0.01541 / 0.06571 / 52 | 3.4411° / 0.01803 / 0.07809 / 23 | 0.6226° / 4 |
| A fixed | 2.8336° / 0.01610 / 0.06556 / 55 | 3.4509° / 0.01693 / 0.07716 / 28 | 0.5864° / 5 |

- 记录：`experiments/baseline_s/zznet-S_baseline_v1.9_midgeom_{fixed,camera}_261219_seed{2025,2026,2027}/`（A 仅 seed 2025）；推理 Params 22,725,003、FLOPs 48,070,150,144，latency `missing`。
- 判读：A 无明显跨域收益。B 相对 v1.9 三 seed：Lightbox E_q* 逐 seed 均改善（均值 −0.116°，fail30 pooled 0.791%→0.712%）；Sunlamp 均值略降 −0.021° 但逐 seed 方向不一致，E_pose* 均值 0.07800 vs 0.07721 略高；synthetic 均值略好（0.5969° vs 0.6069°），逐 seed 方向混合（−0.038/−0.005/+0.013）。未做 paired bootstrap / 正式多 seed 确认，不宣称稳定跨域收益；待用户决定是否补统计/消融或暂停。

## 10. 2026-12-20 MiDGeom-C / MiDGeom-D（v2 候选）

> 均由 MidGeom-B（`zznet_v2`）出发，保持 Block 10 44 通道训练专用辅助头、DeiT III-S/16、增强/预算与推理路径（448 input → ViT → 11×112×112 → UDP/DARK → plain EPnP）不变。原各向同性校正提案搁置，MiDGeom-D 重新定义为 viewpoint-aligned geometry supervision。

| 方法 | 配置 | 方向标签 | 方向损失 | 核心假设 |
| --- | --- | --- | --- | --- |
| B（parent，`zznet_v2`） | `configs/active/zznet-S-midgeom-camera.yaml` | `d_i = R u_i`（camera） | `L_dir = mean sum (V - G d)^2` | 已有参考 |
| **C** | `configs/active/zznet-S-midgeom-c.yaml` | `d_i = R u_i`（camera） | `L_dir = mean sum G^2 ||V - d||^2` | 位置作为空间权重，减少位置与方向监督耦合 |
| **D** | `configs/active/zznet-S-midgeom-d.yaml` | `d_i = Q R u_i`（viewpoint） | `L_dir = mean sum (V - G d)^2` | 缓解 RoI 裁剪图像与 camera 方向标签的表达不匹配 |

- `R = R_object_to_camera = rotationmatrix.T`（仓库 `project_keypoints` 约定），`u_i = (P_i - P_center)/||P_i - P_center||`；`P_center = mean(P_i)`。
- **C 损失**：`L_pos` 不变；`L_dir^C = (1/K) sum_{i,p} G_i(p)^2 ||V_i(p) - d_i||_2^2`；`L_aux = 0.5*(L_pos + L_dir^C)`，`L_total = L_main + 0.1*L_aux`。零预测时与 B 方向目标能量相等（`sum G^2`），背景 `G=0` 无方向约束/零梯度，不显式归一化预测向量、不新增可调超参。
- **D 标签**：`c = R P_center + t`（camera 系目标中心），`v = c/||c||`，`Q` 为最小 proper rotation（`det Q = +1`）满足 `Q v = e_z = [0,0,1]^T`；`d_i^D = Q R u_i`，单位长度与 B 目标能量相同；仅训练使用 GT translation，推理不输入 translation，解码/EPnP 不变。
- **独立几何验证（用户提供，2026-12-19）**：Tango 3D 关键点 1,000 随机姿态、理想针孔、距离 20×外接半径、相对观察方向一致、×1.2 正方形裁剪→448；camera 系姿态差 5°/10°/15° 时裁剪后关键点平均位移中位数 0.53/1.51/3.16 px、P95 0.75/2.23/4.55 px（仅投影几何，不含纹理/光照，不代表 HIL 出现频率）。
- **工程验证**：`src/tools/diagnostics/verify_midgeom_v2.py` 22/22 通过（`results/diagnostics/midgeom_v2_verify/summary.json`）；现有 A/B 脚本 `verify_middle_geometry.py` 仍 25/25 通过。C/D 相对 B 仅 `EXP_NAME` + 对应声明字段不同；相对 v1.9 仅声明字段变化；C 零预测能量等于 B、精确目标损失 0、背景梯度 0；D `Q v = e_z`、正交、det=+1、轴上目标 Q=I、反向视线 proper rotation；推理跳过辅助头、共享权重输出与 v1.9 逐位一致；推理 Params 22,725,003 / FLOPs 48,070,150,144、训练 Params 23,780,535。
- **启动记录（2026-12-20 01:33）**：
  - C：GPU 0，`EXP_NAME=zznet-S_baseline_v2_midgeom_c_261220_seed2025`，配置 `configs/active/zznet-S-midgeom-c.yaml`，seed 2025，30 epochs。
  - D：GPU 1，`EXP_NAME=zznet-S_baseline_v2_midgeom_d_261220_seed2025`，配置 `configs/active/zznet-S-midgeom-d.yaml`，seed 2025，30 epochs。
  - 均从头加载 DeiT III IN-22K→IN-1K 预训练权重，训练中；三域测试尚未执行。记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_{c,d}_261220_seed2025/`。
- **潜在风险**：C 取消背景方向约束可能损失 B 的空间正则；D 在目标近光轴时 `Q≈I` 修正幅度小，普通 RoI 裁剪/缩放不能完全消除透视差异，方向表达收益未必传递到最终关键点；后续按 seed 2025 对照判定，不根据训练曲线改设计。
- **结果（2026-12-20，seed 2025 单模型探索，三域全量）**：

| 臂（seed 2025） | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / fail30 |
| --- | --- | --- | --- |
| v1.9 D2-B | 2.8822° / 0.01541 / 0.06571 / 52 | 3.4411° / 0.01803 / 0.07809 / 23 | 0.6226° / 4 |
| B camera (`zznet_v2`) | 2.7233° / 0.01594 / 0.06347 / 52 | 3.4839° / 0.01761 / 0.07842 / 26 | 0.5851° / 4 |
| C spatially weighted | 2.8618° / 0.01797 / 0.06791 / 56 | 3.3773° / 0.01937 / 0.07832 / 21 | 0.6043° / 3 |
| D viewpoint-aligned | 2.8664° / 0.02069 / 0.07071 / 60 | 3.4044° / 0.01719 / 0.07661 / 24 | 0.5852° / 3 |

  - C vs parent B：LB E_q* +0.139°、F30 52→56、E_pose* +0.0044；SL −0.107°、F30 26→21、E_pose* 0.07832 vs 0.07842；SY +0.019°。D vs parent B：LB +0.143°、F30 52→60、E_pose* +0.0072；SL −0.080°、F30 26→24、E_pose* 0.07661 vs 0.07842；SY 持平。
  - 判读：两者均只在 Sunlamp 均值改善、Lightbox 明显退化且 fail30 变差，两域方向不一致；未显示跨域共同改善，单 seed 探索，未做 paired bootstrap / 多 seed 确认；是否补 seed 2026/2027、组合为 E（C+D）或暂停待用户确认。推理 Params/FLOPs 未变，latency `missing`。
- **文献先例（用户提供，2026-12-19）**：VNect（SIGGRAPH 2017）Eq.(1) 使用 GT 热图对三维位置回归误差空间加权；GDR-Net（CVPR 2021）使用 allocentric rotation 处理放大 RoI；FastPose-ViT（WACV 2026）Apparent Rotation（Eq. 8–12）与 Table 6 SPEED cropped + relative 0.4469° vs cropped + absolute 2.3778°（直接姿态回归、不同 pipeline，不能直接迁移收益）。仅作机制参考；完整 citation chain 仍待补，novelty 暂记 `insufficient-search`。

## 11. 2026-12-20 MiDGeom-F / MiDGeom-G（v2 多深度辅助分支）

> 均以 MidGeom-B（`zznet_v2`）为直接对照，保持相同几何监督形式（camera 方向 `d_i = R u_i`、`gaussian_target`、`L_total = L_main + 0.1 * L_aux`）、D2-B 增强、优化器/预算/初始化与推理路径不变，仅改变辅助分支获取 Backbone 特征的方式。配置 `configs/active/zznet-S-midgeom-f.yaml` / `zznet-S-midgeom-g.yaml`，`EXP_NAME` 为 `zznet-S_baseline_v2_midgeom_{f,g}_261220_seed2025`；本轮只完成代码/配置/工程验证，**未启动训练或测试**。

| 方法 | `MIDDLE_SUPERVISION.MODE` | 辅助特征获取 | 共享 Head / 融合参数 |
| --- | --- | --- | --- |
| **F** | `balanced` | `BLOCK_INDICES [0..11]` 直接输出（Final LayerNorm 前，去 CLS，384×28×28）；每 batch 每样本只采样一层、各层样本数差 ≤1；batch 32 每连续 3 个 batch 每层累计 8 个样本；独立 local generator + 持久化 `sampling_step` buffer，恢复可复现，不动全局 RNG | 12 层共享同一个 `GeomDirectionHead`，每 batch 仅调用一次；辅助特征经 `_tokens_to_map()` 保持顺序与梯度 |
| **G** | `learnable_fusion` | 同时取 12 层直接输出；每层逐位置通道维（384）无仿射 LayerNorm 后，用全局 12 个标量 `depth_logits`（零初始化）Softmax 权重（初值 1/12，和为 1）加权求和，再进同一 `GeomDirectionHead` | 12 个可学习标量注册在 training-only head 内（+12 params），由原有 AdamW 管理，无温度/熵正则/MLP/Attention/额外卷积 |

- **工程验证**：`src/tools/diagnostics/verify_midgeom_fg.py` 20/20 通过（`results/diagnostics/midgeom_fg_verify/summary.json`）；现有 `verify_middle_geometry.py` 25/25、`verify_midgeom_v2.py` 22/22 仍通过。
- **关键核对**：F/G 相对 B 仅 `EXP_NAME`、`MIDDLE_SUPERVISION.MODE`、`BLOCK_INDICES` 不同；Block 12 取 Final LayerNorm 前直接输出；F 强制 Block 10 与 B 输出/损失逐位一致（max abs 0）；G 初值 1/12、one-hot Block 10 与 B 最大差 <1e-7；F 完整周期平均损失/梯度与均匀多层监督一致；G `depth_logits` 在 optimizer 中且梯度有限非零；训练前向均只调用一次 `GeomDirectionHead`；eval 移除 12 个 hook、辅助 head 0 次调用；共享权重推理与 B/v1.9 逐位一致；训练 Params B/F 23,780,535、G 23,780,547，推理 22,725,003、FLOPs 48,070,150,144；BF16 前向/反传有限；F 采样不改变全局 RNG。
- **TensorBoard**：保留 `train/hmap|geom_dir|geom_pos|geom_ori`；F 每 epoch 记录 `midgeom/sample_count/block01..block12`；G 每 epoch 记录 `midgeom/weight/block01..block12` 与 `midgeom/weight_entropy`（仅观察，不参与损失）；`src/train.py:TB_KEY_TAGS` 与 `src/tools/export_tensorboard.py:KEY_TAGS` 同步。
- **风险/边界**：训练期需同时缓存 12 个 Block 输出（训练显存/耗时上升，推理不变）；F 的采样层分配不使用特征内容/损失/指标/难度；G 的融合仅作用于 training-only 几何辅助头，不进主热图头；未运行训练，尚无准确率/延迟结果，latency `missing`。
- **启动记录（2026-12-20 15:21）**：
  - F：GPU 0，`EXP_NAME=zznet-S_baseline_v2_midgeom_f_261220_seed2025`，配置 `configs/active/zznet-S-midgeom-f.yaml`，seed 2025，30 epochs，日志 `logs/zznet-S_baseline_v2_midgeom_f_261220_seed2025.console.log`。
  - G：GPU 1，`EXP_NAME=zznet-S_baseline_v2_midgeom_g_261220_seed2025`，配置 `configs/active/zznet-S-midgeom-g.yaml`，seed 2025，30 epochs，日志 `logs/zznet-S_baseline_v2_midgeom_g_261220_seed2025.console.log`。
  - 均从头加载 DeiT III IN-22K→IN-1K 预训练权重（SHA256 `7936e704…584f`），Total parameters 23,780,535（F）/ 23,780,547（G）；启动后前 75 个 batch 正常推进，无 NaN/报错，GPU 占用约 16.6/17.1 GiB。
- **结果（2026-12-20，seed 2025 单模型探索，三域全量）**：F 训练 21:50 完成、三域测试 22:01–22:21；G 训练 22:01 完成、三域测试 22:01–22:21；记录 `experiments/baseline_s/zznet-S_baseline_v2_midgeom_{f,g}_261220_seed2025/`。

| 臂（seed 2025） | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / fail30 |
| --- | --- | --- | --- |
| v1.9 D2-B | 2.8822° / 0.01541 / 0.06571 / 52 | 3.4411° / 0.01803 / 0.07809 / 23 | 0.6226° / 4 |
| B camera (`zznet_v2`) | 2.7233° / 0.01594 / 0.06347 / 52 | 3.4839° / 0.01761 / 0.07842 / 26 | 0.5851° / 4 |
| **F balanced** | 2.7005° / 0.01739 / 0.06453 / 55 | 3.5085° / 0.01780 / 0.07903 / 32 | 0.6117° / 4 |
| **G learnable fusion** | 2.7960° / 0.01575 / 0.06455 / 55 | 3.4567° / 0.01792 / 0.07825 / 24 | 0.6162° / 5 |

- 判读：F 相对 parent B 仅 LB E_q* −0.023° 略优，但 E_t*/E_pose* 略高、F30 52→55，SL +0.025° 且 F30 26→32，SY +0.027°；G 仅 SL E_q* −0.027°（F30 26→24），LB +0.073°、F30 52→55，SY +0.031°、F30 4→5。两者均未显示相对 B 的跨域共同收益；单 seed 探索，不据此锁定或关闭方向。
- 机制观察：F 30 epoch 每层样本数 3,994–3,995（每 epoch 总和 47,936）；G 融合权重向深层集中（`block12` 0.112→0.939、`block11` 0.013、熵 2.46→0.37），实际接近 Block 12 归一化特征的单点监督。成本：推理 Params 22,725,003 / FLOPs 48,070,150,144 不变，训练 Params F 23,780,535 / G 23,780,547，latency `missing`。

## 12. 2026-12-20/21 MiDGeom-H / MiDGeom-I（v2 多深度独立投影）

> 均以 MidGeom-B（`zznet_v2`）为直接对照，保持同一几何监督形式（camera 方向 `d_i = R u_i`、`gaussian_target`、`L_total = L_main + 0.1 * L_aux`）、D2-B 增强、优化器/预算/初始化与推理路径不变，从原始 DeiT III 预训练权重训练（不从 B/F/G 续训）；目标是验证不同深度 Transformer 特征是否具有真实几何互补价值。配置 `configs/active/zznet-S-midgeom-h.yaml` / `zznet-S-midgeom-i.yaml`，`EXP_NAME` 为 `zznet-S_baseline_v2_midgeom_{h,i}_261220_seed2025`。

| 方法 | `MIDDLE_SUPERVISION.MODE` | 辅助特征获取 | 投影模块 |
| --- | --- | --- | --- |
| **H** | `multi_layer_projection` | `BLOCK_INDICES [0..11]`：Block 1–12 直接输出（Final LayerNorm 前，去 CLS，384×28×28） | 每层独立：无仿射通道 LayerNorm → `1×1 Conv 384→32 (bias=False)` → GELU；`Z = Concat(Z_1..Z_12)` 为 `[B,384,28,28]` 直入原 44 通道 `GeomDirectionHead`；不共享参数、无额外融合卷积/softmax/attention/层权重/熵正则/stop-gradient/随机屏蔽 |
| **I** | `deepest_projection` | `BLOCK_INDICES [11]`：只捕获 Block 12 直接输出一次 | 与 H 完全相同的 12 个独立投影模块、初始化与拼接；全部输入 Block 12 特征（`Z_l = GELU(W_l LN(F_12))`），在辅助头内部复用同一特征，不通过重复索引实现 |

- 理论新增训练参数：`12 × 384 × 32 = 147,456`（H 与 I 相同）；实测训练参数均为 23,927,991（辅助头 1,202,988 = 原 B 1,055,532 + 147,456），推理参数 22,725,003、FLOPs 48,070,150,144 不变。
- 工程检查（无训练）：H/I 配置相对 F 仅声明字段变化，H vs I 仅 `EXP_NAME` / `MODE` / `BLOCK_INDICES` 不同；同 seed 下 H/I 公共模块与对应投影模块初始权重逐位一致；H 辅助输出/损失梯度覆盖 Block 1–12，I 仅覆盖 Block 12；eval 移除 12/1 个 hook 且与基线逐位一致；BF16 前向/反传有限；非法长度/重复索引配置被拒绝。
- 运行记录：H（GPU 0）与 I（GPU 1）于 2026-12-20 23:35:56 启动，分别于 2026-12-21 06:36:14 / 06:29:03 完成 30 epochs（每 epoch 约 450–545 ms/batch，H 约 7h00m / I 约 6h53m，峰值显存 13,832 / 13,684 MiB）；06:36–06:51 三域全量测试；记录 `experiments/baseline_s/zznet-S_baseline_v2_midgeom_{h,i}_261220_seed2025/`。
- 结果（seed 2025 单模型探索，三域全量）：

| 臂（seed 2025） | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / fail30 |
| --- | --- | --- | --- |
| v1.9 D2-B | 2.8822° / 0.01541 / 0.06571 / 52 | 3.4411° / 0.01803 / 0.07809 / 23 | 0.6226° / 4 |
| B camera (`zznet_v2`) | 2.7233° / 0.01594 / 0.06347 / 52 | 3.4839° / 0.01761 / 0.07842 / 26 | 0.5851° / 4 |
| F balanced | 2.7005° / 0.01739 / 0.06453 / 55 | 3.5085° / 0.01780 / 0.07903 / 32 | 0.6117° / 4 |
| G learnable fusion | 2.7960° / 0.01575 / 0.06455 / 55 | 3.4567° / 0.01792 / 0.07825 / 24 | 0.6162° / 5 |
| **H all-12 projection** | **2.7395° / 0.01530 / 0.06312 / 50** | **3.2610° / 0.01791 / 0.07482 / 19** | 0.5964° / 5 |
| **I Block-12 same-capacity** | 2.8907° / 0.01674 / 0.06719 / 57 | 3.6129° / 0.01764 / 0.08070 / 24 | 0.6054° / 4 |

- 判读：（1）**H 三域 E_q* 均优于同容量最深对照 I**（LB −0.151°、SL −0.352°、SY −0.009°），E_pose* 两域更低、LB/SL fail30 更少，支持多深度输入优于最深层同容量输入；（2）相对 parent B，H 的 Sunlamp 明显改善（E_q* −0.223°、E_pose* −0.0036、fail30 26→19），但 Lightbox E_q* 略高 +0.016°（E_pose* −0.0004、fail30 52→50）、synthetic +0.011° 且 fail30 4→5，未同时降低两域平均旋转误差；（3）相对 F/G，H 的 Sunlamp、E_pose*、fail30 最好，LB E_q* 略差于 F（+0.039°）但 E_pose*/fail30 更好，优于 G；（4）多深度方向存在可继续验证的互补价值（H 为 B/F/G/H/I 中唯一在 SL 与 fail30 同时明显改善的臂），latency `missing`；单 seed 仅作方向判断，不宣称统计显著性，不自动锁定/关闭。
- **H 三 seed 确认（2026-12-21，用户确认补 seed 2026/2027）**：同一 `configs/active/zznet-S-midgeom-h.yaml`，命令行覆盖 `EXP_NAME`/`SEED`；seed 2026/2027 于 08:08 启动，分别于 14:44:53 / 14:53:13 完成，14:54–15:06 三域全量测试；记录 `experiments/baseline_s/zznet-S_baseline_v2_midgeom_h_261220_seed{2026,2027}/`。

| 臂（seed） | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / fail30 |
| --- | --- | --- | --- |
| H 2025 | 2.7395° / 0.01530 / 0.06312 / 50 | 3.2610° / 0.01791 / 0.07482 / 19 | 0.5964° / 5 |
| H 2026 | 2.7229° / 0.02085 / 0.06837 / 49 | 3.3761° / 0.01624 / 0.07517 / 24 | 0.5950° / 3 |
| H 2027 | 2.8152° / 0.01594 / 0.06508 / 55 | 3.2608° / 0.01732 / 0.07423 / 21 | 0.6077° / 6 |
| H mean ± std (ddof=1) | 2.759 ± 0.049° / 0.01736 / 0.06552 / 154 pooled | 3.299 ± 0.067° / 0.01716 / 0.07474 / 64 pooled | 0.600 ± 0.007° / 14 pooled |
| B mean ± std | 2.744 ± 0.023° / 0.01649 / 0.06439 / 144 pooled | 3.403 ± 0.085° / 0.01860 / 0.07800 / 74 pooled | 0.597 ± 0.011° / 13 pooled |

- 三 seed 判读：相对 B，H 的 Sunlamp `E_q*` 逐 seed 均改善（−0.223/−0.037/−0.053°），`fail30` 74→64，`E_pose*` 与 `E_t*` 均值均下降；Lightbox 仅 seed 2026 的 `E_q*` 改善，三 seed 均值 +0.015°，`fail30` 144→154，seed 2026 Lightbox `E_t*` 0.02085 偏高。H vs I 同容量对照仍只有 seed 2025。未做 paired bootstrap，不自动锁定/关闭。

## 13. 2026-12-21 MiDGeom-M / MiDGeom-N（v2：多深度特征冗余 vs 辅助梯度冲突）

> 均以 MiDGeom-H 为直接对照，只各改一个机制，本轮禁止 M+N 组合；均从原始 DeiT III IN-22K→IN-1K 预训练权重独立训练，保持 D2-B 增强、30 epochs / batch 32 / AdamW+cosine / 原始 warmup、BF16 autocast（无 GradScaler）、全局梯度裁剪 1.0、12 层直接输出 `[B,384,28,28]`、12 个独立投影、camera 方向、`gaussian_target`、44 通道 `GeomDirectionHead`、`L_total = L_main + 0.1*L_geo`（`L_geo = 0.5*(L_pos+L_dir)`）与推理路径完全一致；不补其他 seed，不运行 Probe/诊断/子集测试，不改 README。

| 方法 | `MIDDLE_SUPERVISION` | 机制 | 相对 H 的改动 |
| --- | --- | --- | --- |
| **M** | `MODE: mean_delta_projection` | 12 层直接输出在 FP32 下分解为 `X_1 = F_avg = (F_1+...+F_12)/12` 与 `X_2..X_12 = F_l - F_(l-1)`；按 `[avg, Δ_2, ..., Δ_12]` 固定顺序送入 H 相同的 12 个独立投影 `GELU(W_i LN(X_i))` 后通道拼接 | 仅输入特征构造；无 detach、无额外归一化/尺度补偿/加权、无新增参数（训练参数仍 23,927,991，投影 147,456） |
| **N** | `MODE: multi_layer_projection` + `GRAD_PROJECTION: True` | 前向、特征、投影、损失与 H 完全一致；训练期对 Block 1–12 及共享输入参数组（patch embed / pos embed / CLS）按 FP32 计算 `s_l = <g_main, g_aux>`、`d_l = ||g_main||²`，当 `s_l < 0` 且 `d_l > 1e-12` 时 `g_aux_proj = g_aux - (s_l/d_l) g_main`，最终 `g_final = g_main + g_aux_proj`；主任务专属（final LN、heatmap 头）与辅助专属（geom_dir 头及投影）分别只用本侧梯度 | 仅训练期共享 Backbone 梯度合并；`g_aux` 已含 0.1，不再乘 0.1；每 epoch 记录按 Block 的 cosine、冲突比例、主/加权辅/投影后辅梯度范数、辅助/主范数比及有效统计数 |

- 设计边界（来自用户方案）：M 的分解在 LayerNorm/投影前线性可逆，但不保证投影后无损或增量独立；M 同时改变前向表示与反向路径，收益不能全归因于消除冗余。N 的投影只约束原始梯度空间方向关系，不保证 AdamW 更新后主任务下降，也不直接证明真实域泛化改善来自梯度冲突消除；单 seed 仅作方向判断。
- 工程验证（无训练/无原始数据）：`src/tools/diagnostics/verify_midgeom_mn.py` 13/13 通过（`results/diagnostics/midgeom_mn_verify/summary.json`）；既有 `verify_middle_geometry.py` 25/25、`verify_midgeom_v2.py` 22/22、`verify_midgeom_fg.py` 20/20 仍通过。覆盖：M 平均/差分维度与公式、BF16 输入仍以 FP32 计算、由分解重建 12 层原始特征、12 层两端梯度与 12 投影参数独立、无新增参数；N 冲突投影与主梯度内积≈0（5.96e-7）、非冲突不变、零/极小主梯度安全、手动参考梯度逐参数一致、主/辅专属梯度精确、单次 projection/clip/step 无额外 backward、关闭时历史路径不变；eval 移除 hook 且跳过辅助头与投影，共享权重推理与 baseline/v1.9 逐位一致。
- TensorBoard：`src/train.py` `TB_KEY_TAGS` 暂未加入 N 的 `gradproj/*` 逐 Block 曲线（日志已按 epoch 输出；`export_tensorboard.py:KEY_TAGS` 仍与 `TB_KEY_TAGS` 一致），如后续需要再同步 key 集合。
- 启动记录（2026-12-21 17:08）：M 配置 `configs/active/zznet-S-midgeom-m.yaml`，`EXP_NAME=zznet-S_baseline_v2_midgeom_m_261221_seed2025`，GPU 0；N 配置 `configs/active/zznet-S-midgeom-n.yaml`，`EXP_NAME=zznet-S_baseline_v2_midgeom_n_261221_seed2025`，GPU 1；均从头加载 DeiT III 预训练权重（SHA256 `7936e704…584f`），Total parameters 23,927,991。M 于 23:13:26 完成、N 于 23:58:21 完成 30 epochs；三域全量测试 2026-12-21 23:58–2026-12-22 00:11（reject 0，n=6740/2791/11994）。
- **结果（seed 2025 单模型探索，三域全量）**：记录 `experiments/baseline_s/zznet-S_baseline_v2_midgeom_{m,n}_261221_seed2025/`。

| 臂（seed 2025） | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / E_t* / E_pose* / fail30 |
| --- | --- | --- | --- |
| **H all-12 projection（直接对照）** | 2.7395° / 0.01530 / 0.06312 / 50 | 3.2610° / 0.01791 / 0.07482 / 19 | 0.5964° / 0.00393 / 0.01434 / 5 |
| **M mean+delta** | 2.7845° / 0.01643 / 0.06502 / 51 | 3.7302° / 0.01787 / 0.08297 / 32 | 0.6193° / 0.00410 / 0.01491 / 4 |
| **N grad projection** | 2.8393° / 0.01606 / 0.06561 / 53 | 3.4561° / 0.01897 / 0.07929 / 27 | 0.6149° / 0.00421 / 0.01494 / 4 |

- 判读：（1）M 相对 H 三域 `E_q*` 均退化（LB +0.045°、SL +0.469°、SY +0.023°），两真实域 `E_pose*` 更高、fail30 更差（LB 50→51、SL 19→32），LB `E_t*` 变差；（2）N 相对 H 三域 `E_q*` 均退化（LB +0.100°、SL +0.195°、SY +0.019°），两真实域 `E_pose*` 与 fail30 均更差（LB 50→53、SL 19→27），两域 `E_t*` 均变差；（3）两者仅 synthetic fail30 5→4；相对 parent B 也无共同收益（M 三域 `E_q*` 均更高；N 仅 SL `E_q*` 略低 0.028° 但 `E_pose*`/`E_t*`/fail30 更差）。单 seed 探索，不宣称统计显著性，不自动锁定或关闭。
- N 机制观察：梯度冲突仅出现在第 1 个 epoch（冲突批次比例 input 3.7%、block01 3.6%、block06 4.5%、block10 11.1%、block12 18.0%，随深度升高），第 2–30 epoch 13 组全部为 0；主辅 cosine 由 ep1 约 0.15–0.58 升至 ep30 约 0.92–0.99，辅助/主范数比由约 0.03 升至约 0.07–0.10；投影后范数与加权辅助范数几乎相同（后段投影基本不触发）。即 H 训练中后段主/辅梯度方向已一致，冲突投影只在初期起作用且不足以改变最终轨迹；这不证明梯度冲突在其他设置下不重要，也不等价于 AdamW 更新后主任务一定下降。
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144 / latency `missing` 不变；训练 Params 23,927,991（M/N 均同 H）。训练耗时：H 约 7h00m（TB 累计 6.92 h、峰值显存 13,832 MiB / reserved 24,400）、M 6h05m（5.99 h、峰值显存 12,790 MiB / reserved 24,862）、N 6h50m（6.75 h、峰值显存 13,401 MiB / reserved 25,016）；同日同机并发（ep1–26）M 714 s/epoch vs N 823 s/epoch，N 每 epoch 约 +15.2%（两次 autograd.grad 反向），reserved 显存较 H +616 MiB；不能用相同 30 epochs 表述相同计算成本。

## 14. 2026-12-22 MiDGeom-O（方向损失全局外积项，seed 2025 结果）

> 直接对照为 MiDGeom-H seed 2025（配置 `configs/active/zznet-S-midgeom-h.yaml`，记录 `experiments/baseline_s/zznet-S_baseline_v2_midgeom_h_261220_seed2025/`；其 `config.yaml` 与当前仓库 H 配置逐字段一致）。2026-12-22 01:28 用户确认后启动 seed 2025 训练（GPU 0），07:41 完成并自动完成三域全量测试。

- **假设**：H 的逐像素方向损失 `L_dir = ||V - G*d||^2` 之外，样本内预测方向均值 `p_i` 与 GT 方向 `d_i` 的共同变化（跨关键点外积均值）可能值得额外建模；验证该分量是否带来跨域收益，不引入 P 的稠密分支/额外解算器/新训练任务。
- **配置**：`configs/active/zznet-S-midgeom-o.yaml`，相对 H 只改 `EXP_NAME=zznet-S_baseline_v2_midgeom_o_261222_seed2025` 与 `MIDDLE_SUPERVISION.DIRECTION_LOSS='gaussian_target_global'`。单卡、seed 2025、30 epochs、batch 32、448×448、DeiT III ViT-S/16 原始 IN-22K→IN-1K、`AUTO_RESUME=False`；D2-B/noflip/shift/增强顺序/AdamW/LR 1e-3/WD 1e-4/Adam eps 1e-4/cosine/1 epoch warmup/clip 1.0/BF16/训练内验证节奏与 H 相同；仅 Synthetic 训练位姿，从头预训练权重训练。前向保持 H：`multi_layer_projection`、`BLOCK_INDICES=[0..11]`、12 层 pre-final-LN 去 CLS、独立无仿射 LN→1×1 Conv 384→32(bias=False)→GELU 拼接→44 通道 `GeomDirectionHead`，camera 方向 `d_i=R^T u_i`；关闭分支屏蔽/梯度投影；初始化、优化器分组、随机流、恢复与 checkpoint 结构不变。
- **损失唯一改动**：新增独立注册名 `gaussian_target_global`（限制 camera + multi_layer_projection；`gaussian_target`/`spatially_weighted` 行为与默认值不变），映射到 `geom_dir_global_mse` / `LossGeomDirectionGlobalMSE`。原 `L_pos`、`L_dir` 与 reduction 不变；新项在关闭 autocast 的 FP32 下逐样本计算：`E_i=sum_xy G_i^2`、`m_i=1[E_i>eps]`、`n=max(sum_i m_i,1)`、`p_i=sum_xy(G_i V_i)/max(E_i,eps)`、`C=sum_i m_i(p_i-d_i)d_i^T/n`、`s=sum_i m_i E_i/n`、`L_global_scaled=mean_batch(s*sum C^2)`；`L_dir_new=0.8 L_dir+0.2 L_global_scaled`，`L_geo=0.5(L_pos+L_dir_new)`，`L_total=L_main+0.1 L_geo`（0.1 只在 LOSS_FACTORS 乘一次）。`V` 不 detach、不单位化 `p_i`、不 reshape 44→11×4；k=0 样本贡献 0 仍计入 batch 分母；混合系数锁定 0.2 不做搜索。辅助头仅返回 `L_geo`；新增日志 `geom_global`、`geom_global_weighted=0.01 L_global_scaled`、`geom_ori_mixed=L_dir_new`、`geom_net_delta=0.01(L_global_scaled-L_dir)`（`geom_pos`/`geom_ori`/`geom_dir` 保留），`train.py:TB_KEY_TAGS` 与 `export_tensorboard.py:KEY_TAGS` 和逐 epoch 日志解析同步；训练器按 batch/epoch 均值聚合，非仅最后 batch。
- **无数据验证**：`src/tools/diagnostics/verify_midgeom_o.py` 9/9 通过，结果 `results/diagnostics/midgeom_o_verify/summary.json`（无训练、无正式测试、未读取 SPEED+ 数据）。覆盖：配置 diff 仅两项且非法组合被拒；registry/head 映射与全部 `last_components` 转发；`V=Gd` 时原损失与新项≈0，部分出界/全零支持/混合有效数 `[3,0,11]` 下损失与梯度有限；已知单点单轴外积手算/逐样本循环/向量化一致（max abs err 3.25e-10，单有效点 1.85e-8）且通道布局无交错；构造 `C=0` 而 `L_dir>0`（0.727）确认新项不等价于完整刚体旋转/SO(3)/测地角约束；仅人工单测将 mix 置 0 时损失与梯度精确退回 H（差值 0）；BF16 autocast 下新项仍 FP32、预测梯度有限非零；训练器跨 batch/epoch 均值与日志汇总包含全部新分量（非仅最后 batch）；无新增参数（训练 23,927,991 / 推理 22,725,003，state_dict 形状与 H 相同），eval 静态路径移除 aux hook 并跳过 training-only 头（未做相同权重 eval 热图等价比较）；strict spnv3、GT RoI ×1.2、11 点 UDP/DARK、plain EPnP 无 RANSAC 保持。
- **评价与归因边界**：首比 H seed 2025（metrics.csv：LB `E_q*` 2.7395°/`E_t*` 0.01530/`E_pose*` 0.06312/fail30 50；SL 3.2610°/0.01791/0.07482/19；SY 0.5964°/fail30 5），次比 B 同 seed；O 也会改变方向总尺度，不能单凭 O 胜出断言共同分量机制获证实，尺度匹配对照留作后续且不自动启动。历史 HIL 接触须披露；单 seed 只判断方向、不宣称显著；SHIRT 保持封存。用户确认后已按授权范围执行：仅第 30 轮 `model_final.pth.tar`、单模型无 TTA/无 ensemble、全量 LB 6740/SL 2791/SY validation 11994。

### 14.1 结果（2026-12-22，seed 2025 单模型探索，三域全量）

记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_o_261222_seed2025/`（训练 01:28:19–07:41:33，6.13 h；三域测试 07:41–07:55；reject 0，n=6740/2791/11994；coverage 100%，无无效解）。成本：推理 Params 22,725,003 / FLOPs 48,070,150,144 / latency `missing`；训练 Params 23,927,991；训练峰值显存 12,799 MiB（reserved 24,396 MiB）。训练日志 `TB_KEY_TAGS` 与逐 epoch 汇总均记录 `geom_global`/`geom_global_weighted`/`geom_ori_mixed`/`geom_net_delta`（30 个 epoch 全覆盖），`geom_global` 5.26→0.485、`geom_ori` 12.1→2.29、`geom_net_delta` −0.069→−0.018。

| 臂（seed 2025） | lightbox E_q* / E_t* / E_pose* / fail30 | sunlamp E_q* / E_t* / E_pose* / fail30 | synthetic E_q* / E_t* / E_pose* / fail30 |
| --- | --- | --- | --- |
| **H all-12 projection（直接对照）** | 2.7395° / 0.01530 / 0.06312 / 0.742% (50) | 3.2610° / 0.01791 / 0.07482 / 0.681% (19) | 0.5964° / 0.00393 / 0.01434 / 0.042% (5) |
| **O global outer-product** | 2.9917° / 0.01663 / 0.06884 / 0.861% (58) | 3.4752° / 0.02084 / 0.08150 / 0.824% (23) | 0.5916° / 0.00404 / 0.01436 / 0.025% (3) |
| B camera（parent，同 seed） | 2.7233° / 0.01594 / 0.06347 / 0.742% (52) | 3.4839° / 0.01761 / 0.07842 / 0.681% (26) | 0.5851° / 0.00393 / 0.01434 / 0.033% (4) |

- 逐域差值 vs H：LB `E_q*` +0.2522°、`E_t*` +0.00133、`E_pose*` +0.00572、fail30 50→58；SL `E_q*` +0.2141°、`E_t*` +0.00293、`E_pose*` +0.00668、fail30 19→23；SY `E_q*` −0.0048°、`E_t*` +0.00011、`E_pose*` +0.00002、fail30 5→3。
- 逐帧配对 vs H（同 filename 全样本，fixed seed 10,000 bootstrap，仅探索性描述）：LB 差值 +0.2523° [95% CI +0.0722,+0.4435]，纠错/误改 fail30 救回 15 / 新增 23；SL +0.2145° [−0.0103,+0.4466]，救回 5 / 新增 9；SY −0.0048° [−0.0215,+0.0112]，救回 3 / 新增 1。raw：LB 2.9929°/0.10517 m、SL 3.4758°/0.13072 m、SY 0.5916°/0.02118 m；P95/P99/worst5%：LB 7.652/26.119/27.897°、SL 7.215/23.577/25.583°、SY 1.496/3.159/3.029°；median LB 1.334°、SL 2.045°、SY 0.407°。
- 次比 B 同 seed：O 仅 SL `E_q*` 略低 0.0087°（3.4752 vs 3.4839）但 `E_pose*` 0.08150 vs 0.07842、fail30 23 vs 26、LB/SY 均退化；未见共同收益。严格按原始角误差 >30° 统计 fail30；未按 HIL 选配置/权重/阈值；HIL 历史接触披露；单 seed 仅判断方向、不宣称显著；SHIRT 仍封存；未锁定方法、未推进阶段。
- 判读：**negative**（相对直接对照 H 两真实域全指标退化，仅 synthetic 小幅改善）；O 的方向总尺度本身会变化，不能单凭 O 落败断言“与 GT 方向共同变化的分量”机制无效，尺度匹配对照留作后续且未自动启动。记录状态 `negative`（单 seed 探索，不正式关闭）。

## 15. 2026-12-23 MiDGeom-Edge（边扩展几何监督，仅实现）

> 直接对照 MiDGeom-H。只改变机身关键点方向监督的空间支持，不改 12 层投影、44 通道头、camera 径向方向、损失权重或推理路径。详见 [midgeom-edge.md](midgeom-edge.md)。

- 配置：`configs/active/zznet-S-midgeom-edge.yaml`，相对 H 仅 `EXP_NAME` 与 `MIDDLE_SUPERVISION.DIRECTION_LOSS='edge_extended'`。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_edge_261223_seed2025`。当前无同名实验/权重目录。
- 工程自检：`src/tools/diagnostics/verify_midgeom_edge.py` 25/25 通过（`results/diagnostics/midgeom_edge_verify/summary.json`）。
- 实测 Params：训练 23,927,991 / 推理 22,725,003；推理 FLOPs 48,070,150,144，与 H 相同。训练目标构造增加计算，训练成本不宣称不变。
- 未启动训练或测试；三域指标 `missing`。不标记为已验证或正式闭环。

## 16. 2026-12-24 MiDGeom-PairGeometry / Pair-PairGeometry（仅实现）

> 将 H 的 44 通道单点几何辅助监督重组为 28 通道点对几何监督。实验一保持原始 ViTPose 主头；实验二保持原始 Pair-R 主头。详见 [midgeom-pair-geometry.md](midgeom-pair-geometry.md)。

- 配置：`configs/active/zznet-S-midgeom-pair-geometry.yaml`、`configs/active/zznet-S-pair-pair-geometry.yaml`。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_pair_geometry_261224_seed2025`、`zznet-S_baseline_v3_pair_pair_geometry_261224_seed2025`。
- 工程自检：`src/tools/diagnostics/verify_pair_geometry.py` 31/31 通过（`results/diagnostics/pair_geometry_verify/summary.json`）。
- 未启动训练或测试；三域指标 `missing`。novelty `insufficient-search`。

## 17. 2026-12-24 MiDGeom-RotationProjection（仅实现）

> 直接对照 MiDGeom-H。保持 H 结构与 `L_geo`，只在主热图损失上增加 GT 投影 Jacobian 的旋转残差项。详见 [midgeom-rotation-projection.md](midgeom-rotation-projection.md)。

- 配置：`configs/active/zznet-S-midgeom-rotation-projection.yaml`。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_rotation_projection_261224_seed2025`。
- 工程自检：`src/tools/diagnostics/verify_midgeom_rotation_projection.py` 23/23 通过。
- 未启动训练或测试；三域指标 `missing`。novelty `insufficient-search`。

## 18. 2026-12-25 MiDGeom-Structural（仅实现）

> 直接对照 MiDGeom-H。保留 H 全部 12 层独立投影与共享 44 通道解码器；位置路径只解码原始 `Z`，方向路径只解码无参数多深度局部自相似性 `R(Z)`。详见 [midgeom-structural.md](midgeom-structural.md)。

- 配置：`configs/active/zznet-S-midgeom-structural.yaml`，相对 H 仅 `EXP_NAME` 与 `MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION=True`。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_structural_261225_seed2025`。当前无同名实验/权重目录。
- 结构变换：`[B,384,28,28] → [B,12,2,16,28,28]`；逐样本/深度/组/通道空间中心化，组内 16 通道 L2 归一化，半径 1/2 × 8 偏移反射填充局部余弦相似性，输出 `[B,384,28,28]`，顺序 `depth → group → radius → direction`；FP32、显式关闭 autocast、保留梯度。
- 工程自检：`src/tools/diagnostics/verify_midgeom_structural.py` 20/20 通过（`results/diagnostics/midgeom_structural_verify/summary.json`）。
- 实测 Params：训练 23,927,991 / 推理 22,725,003；推理 FLOPs 48,070,150,144，与 H 相同；latency、训练峰值显存 `missing`。
- 未启动训练或测试；三域指标 `missing`。novelty `insufficient-search`；自相似性不等同完全光照不变。
