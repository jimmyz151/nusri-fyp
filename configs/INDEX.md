# configs 目录分类

2026-12-14 起分 `active/` 与 `archive/`。

## active/

新实验只能从这里取配置。命令行覆盖 `EXP_NAME` 和 `SEED`。2026-12-23 起新配置用 `zznet-S-{series}-{mechanism}.yaml`；下表现有文件保持历史名。

| 配置 | 用途 |
| --- | --- |
| `zznet-S-baseline.yaml` | S 主线配方，方法实验的模板 |
| `zznet-S-ens3diag.yaml` | 三 seed 热图集成，仅诊断，不进 `report` |
| `zznet-S-shirt-eval.yaml` | SHIRT 外部验证，封存至方法冻结 |
| `zznet-S-attw.yaml` | 附件点 8–10 损失重加权简单对照（`MODE research`，`ATTACHMENT_LOSS_WEIGHT 3.0`） |
| `zznet-S-attw12.yaml` | 轻量附件重加权消融（`MODE research`，`ATTACHMENT_LOSS_WEIGHT 1.2`；其余同 baseline） |
| `zznet-S-consist-uniform.yaml` | 阶段 4 C1 / v1.2 对照：训练期跨光照特征一致性，均匀采样（`SAMPLE uniform`，`SURFACE_BALANCED False`） |
| `zznet-S-consist-surface.yaml` | 阶段 4 C2 / v1.3 主方法：同一一致性损失，按 Legrand 表面等权采样与聚合（`SAMPLE surface`，`SURFACE_BALANCED True`） |
| `zznet-S-n2a-mdfuse.yaml` | 阶段 4 N2-A / v1.4：多深度特征融合残差（`HEATMAP_FUSE mdfuse`，Block 4/8→112/56，α 初值 0） |
| `zznet-S-n3a-msfuse.yaml` | 阶段 4 N3-A / v1.5（2026-12-16 实现审查后修订）：深层残差主路径 + 浅层局部修正，28/56/112 三级，浅层独立 LayerNorm，Block 12 预训练 final norm，PixelShuffle 可学习上采样（`HEATMAP_FUSE msfuse2`，Block 3/6/9 + final Block 12） |
| `zznet-S-k1-kd.yaml` | 阶段 4 L4 / v1.6 K1：弱增强三教师集成普通热图蒸馏（`MODE research`，`DISTILL.ENABLE True`，`LAMBDA 0.1`，三份 v1.1 seed 教师；推理协议不变；已暂停） |
| `zznet-S-k1-kd03.yaml` | 阶段 4 L4 / v1.7 K1-B 主实验：同 K1-A，仅 `LAMBDA 0.3` 与实验标识不同（K1-A 为 λ=0.1 强度对照；已暂停） |
| `zznet-S-d2a-random-exposure.yaml` | 阶段 4 D2-A / v1.8：`zznet_v1.1` + 训练期 `LOCAL_EXPOSURE`，`REGION random`（可见机身内低频随机场、面积/强度/区域数与 D2-B 配对；`MODE baseline`，推理不变） |
| `zznet-S-d2b-surface-exposure.yaml` | 阶段 4 D2-B / v1.9 主实验：同 D2-A，仅 `REGION surface`（对齐 Legrand 物理表面掩码）与实验标识不同 |
| `zznet-S-midgeom-fixed.yaml` | 阶段 4 v1.9 `midgeom_fixed`（A，同容量对照）：基于 v1.9 D2-B + `MODE research` + Block 10（index 9）44 通道辅助头（11 位置 + 33 固定本体方向 `u_i`），`L_total=L_main+0.1*L_aux`；训练专用，推理不变，训练与三域测试已完成（2026-12-19，结果见 current-state / experiments 记录） |
| `zznet-S-midgeom-camera.yaml` | **`zznet_v2` 当前方法线配方（MidGeom-B）** = v1.9 D2-B + Block 10 44 通道训练专用辅助头（`DIRECTION_FRAME camera`，GT 相机方向 `rotationmatrix.T @ u_i`）；推理不变；三 seed（2025/2026/2027）训练与三域测试已完成 |
| `zznet-S-midgeom-c.yaml` | 阶段 4 **MiDGeom-C（v2）**：MidGeom-B（`zznet_v2`）+ camera 方向 + `DIRECTION_LOSS spatially_weighted`（`G_i^2 * ||V_i - d_i||^2`）；训练专用辅助头、推理不变；seed 2025 训练已启动（2026-12-20，训练中） |
| `zznet-S-midgeom-d.yaml` | 阶段 4 **MiDGeom-D（v2）**：MidGeom-B（`zznet_v2`）+ `DIRECTION_FRAME viewpoint`（`d_i = Q R u_i`，`Q v = e_z`，`v = c/||c||`），`DIRECTION_LOSS gaussian_target`；训练专用辅助头、推理不变；seed 2025 训练已启动（2026-12-20，训练中） |
| `zznet-S-midgeom-f.yaml` | 阶段 4 **MiDGeom-F（v2）**：MidGeom-B（`zznet_v2`）+ `MIDDLE_SUPERVISION.MODE balanced`，12 个 Block 直接输出共享同一 `GeomDirectionHead`，batch 内均衡深度采样（每样本一层）；训练专用、推理不变；配置与 `verify_midgeom_fg.py` 20/20 验证完成（2026-12-20），未启动训练 |
| `zznet-S-midgeom-g.yaml` | 阶段 4 **MiDGeom-G（v2）**：MidGeom-B（`zznet_v2`）+ `MIDDLE_SUPERVISION.MODE learnable_fusion`，12 个 Block 直接输出无仿射 LayerNorm 后由 12 个可学习标量 Softmax 融合（初值 1/12）再进同一 `GeomDirectionHead`；训练专用、推理不变；配置与 `verify_midgeom_fg.py` 20/20 验证完成（2026-12-20），未启动训练 |
| `zznet-S-midgeom-h.yaml` | 阶段 4 **MiDGeom-H（v2）**：MidGeom-B + `MODE multi_layer_projection`，12 层独立 384→32 投影后通道拼接，原 44 通道方向头；直接对照后续 Edge 臂 |
| `zznet-S-midgeom-h-train-efficiency.yaml` | MiDGeom-H 训练效率候选：配方与 H 相同，打开计时、worker 线程限制与 RC 留 GPU；双头标签复用保持关闭（梯度精确一致未验证）；原始 H YAML 不变 |
| `zznet-S-midgeom-edge.yaml` | 阶段 4 **MiDGeom-Edge**：MiDGeom-H + `DIRECTION_LOSS edge_extended`（机身关键点方向空间支持沿相邻结构边扩展并能量匹配）；仅实现与无数据自检，未启动训练 |
| `zznet-S-pair-t.yaml` | 阶段 4 **Pair-T（v3）**：原始 Pair-R + 原始 MiDGeom-H（`R_ENABLE` + `R_WITH_MIDGEOM_H`）；训练期 12 层几何辅助 + R 热图头，推理仍为 Backbone + Pair-R；仅实现与无数据自检，未启动训练 |
| `zznet-S-pair-s.yaml` | 阶段 4 **Pair-S（v3）**：Pair-R + 上下文条件化共享位置预测（`R_ENABLE` + `R_DYNAMIC_POSITION`）；相对 R 只增加 `S = S0 + delta_S`；仅实现与无数据自检，未启动训练 |
| `zznet-S-pair-split.yaml` | 阶段 4 **Pair-Split**：共享位置解码器 + 独立空间身份解码器（`PAIR_VARIANT='split'`）；仅实现与无数据自检，未启动训练 |
| `zznet-S-pair-affine.yaml` | 阶段 4 **Pair-Affine**：共享位置解码器 + 等方差 Gaussian 仿射身份分配（`PAIR_VARIANT='affine'`）；仅实现与无数据自检，未启动训练 |
| `zznet-S-midgeom-pair-residual.yaml` | 阶段 4 **MiDGeom-PairResidual**：原始 MiDGeom-H + 上下文条件成对残差修正（`PAIR_RESIDUAL=True`）；保留独立 11 通道热图，推理保留残差分支；仅实现与无数据自检，未启动训练 |
| `zznet-S-midgeom-pair-geometry.yaml` | 阶段 4 **MiDGeom-PairGeometry**：MiDGeom-H 主头不变，辅助监督改为 28 通道点对几何（`DIRECTION_LOSS pair_geometry`）；仅实现与无数据自检，未启动训练 |
| `zznet-S-pair-pair-geometry.yaml` | 阶段 4 **Pair-PairGeometry**：原始 Pair-R + 与实验一相同的 28 通道点对几何辅助监督；仅实现与无数据自检，未启动训练 |
| `zznet-S-midgeom-rotation-projection.yaml` | 阶段 4 **MiDGeom-RotationProjection**：MiDGeom-H + 主热图残差旋转投影损失（`ROTATION_PROJECTION_ENABLE`）；仅实现与无数据自检，未启动训练 |
| `zznet-S-pair-direction.yaml` | 阶段 4 **Pair-Direction**：原始 Pair-R + 动态身份向量点对方向监督（`R_DIRECTION_ENABLE`）；仅实现与无数据自检，未启动训练 |
| `zznet-S-pair-transport.yaml` | 阶段 4 **Pair-Transport**：原始 Pair-R + 无序点对中点概率分布与双向空间证据传递（`R_TRANSPORT_ENABLE`）；新分支 2,064 参数保留在推理路径；仅实现与无数据自检，未启动训练 |
| `zznet-S-pair-complement.yaml` | 阶段 4 **Pair-Complement**：Pair-Transport + 互补身份感知证据传递（`R_COMPLEMENT_ENABLE`，需 `R_TRANSPORT_ENABLE`）；保持总位置响应守恒，仅按互换来源身份重分配新增正证据；无新增参数；仅实现与无数据自检（26/26），未启动训练 |
| `zznet-S-pair-midpoint.yaml` | 阶段 4 **Pair-Midpoint**：原始 Pair-R + 训练专用无序点对中点 KL 监督（`R_MIDPOINT_ONLY`）；辅助头读取原始解码特征 `F_map`，无 FFT/证据传递，推理路径与 Pair-R 相同；训练专用参数 2,064，仅实现与无数据自检（28/28），未启动训练 |
| `zznet-S-midgeom-structural.yaml` | 阶段 4 **MiDGeom-Structural**：MiDGeom-H + 多深度局部自相似性结构方向监督（`STRUCTURAL_DIRECTION`）；位置路径保留原始 Z，方向路径只读无参数结构表示 R(Z)；仅实现与无数据自检，未启动训练 |
| `zznet-S-midgeom-cad-feedback.yaml` | 阶段 4 **MiDGeom-CADFeedback**：MiDGeom-H + Block 8/9 之间 Backbone 内部 CAD 留一几何反馈与相对深度修正（`CAD_FEEDBACK.ENABLE`）；新增 55,737 参数计入推理路径；仅实现与无数据自检（22/22），未启动训练 |
| `zznet-S-midgeom-detail.yaml` | 阶段 4 **MiDGeom-Detail**：MiDGeom-H + 主 Heatmap Head 的 448 原图高分辨率细节残差（`MODEL.HEAD.DETAIL_ENABLE`）：RGB DetailEncoder → Decoder 语义 gate → 固定重叠可分离 7×7 高通 → 零初始化 1×1 投影；新增 11,104 参数计入推理路径；仅实现与无数据自检（23/23），未启动训练 |
| `zznet-S-midgeom-cad-decoupled.yaml` | 阶段 4 **MiDGeom-CADDecoupled**：完整 MiDGeom-CADFeedback + 仅隔离 `L_read` 对 Backbone 直接梯度（`CAD_FEEDBACK.DECOUPLE_READOUT`）：训练期共享同一读出器 R，路径一 `R(F8)` 原几何反馈全梯度，路径二 `R(F8.detach())` 监督 `L_read`；推理只走原反馈路径；Params/FLOPs 与 CADFeedback 相同；仅实现与无数据自检（13/13），未启动训练 |
| `zznet-S-midgeom-cad-voting.yaml` | 阶段 4 **MiDGeom-CADVoting**：完整 MiDGeom-CADFeedback，唯一结构改动为粗关键点 q 的全连接回归替换为 Z 上 32→33 二维空间投票（每点 score/offset_x/offset_y，784 位置 Softmax，无界 offset，token [-13.5,13.5]），深度支路保持原初始化；无额外监督/门控/热图融合，不叠加 CADDecoupled；新增 22,275 参数计入推理路径；仅实现与无数据自检（18/18），未启动训练 |
| `zznet-S-midgeom-cad-partial.yaml` | 阶段 4 **MiDGeom-CADPartial**：完整 MiDGeom-CADFeedback（`ENABLE True`、`READOUT 'fc'`、`DECOUPLE_READOUT False`），仅将 `0.1 * L_read` 直接回到注入前 Block 8 特征 `F8` 的梯度乘以 `READOUT_GRAD_SCALE=0.50`（`F_loss = detach(F8) + λ*(F8-detach(F8))`，同一读出器 R、训练期 λ<1 读两次、推理一次）；读出头参数梯度、反馈路径、目标/损失与推理成本不变；仅实现及无数据自检（16/16），未启动训练 |
| `zznet-S-midgeom-cad-readout.yaml` | 阶段 4 **MiDGeom-CADReadout**：MiDGeom-H + 独立 training-only Block 8 CAD 几何读出辅助头（`CAD_READOUT.ENABLE`，复用 CADFeedback 的 q/g 读出、坐标/深度定义、初始化与 SmoothL1，无重建/差异热图/注入）；推理剥离全部辅助头，Params/FLOPs 与 H 相同；仅实现与无数据自检（16/16），未启动训练 |
| `zznet-S-midgeom-fourier-mix.yaml` | 阶段 4 **MiDGeom-FourierMix**：发布版 `zznet_v2`（MidGeom-B）+ 训练期 Fourier Amplitude Mix（448×448 RoI 裁剪后、RC_mix 前从同 batch 另选供体，`prob=0.5`、`λ~U(0,0.5)`，保留源相位与全部源标签，独立 RNG 流；模型/损失/优化器/推理与其余增强不变）；仅实现与无数据自检（16/16），未启动训练 |
| `zznet-S-midgeom-rotation-competition.yaml` | 阶段 4 **MiDGeom-RotationCompetition**：MiDGeom-H + 主热图头图像方向竞争与通道乘性调制（`ROTATION_COMPETITION.ENABLE`）：全局池化 `x[384]` → `orient(384→9)` 有界 3×3 方向偏好 A 对 24 个固定 SO(3) 候选姿态（`R=rotationmatrix.T`，`Q_k=R S_k`）做零标签 CE，`gate(9→128)` 零初始化映射到 `1+gamma` 乘性调制第二激活后的 128 通道特征；无空间偏移/第二热图；新增 4,617 参数计入推理路径；仅实现与无数据自检（27/27），未启动训练 |
| `zznet-S-midgeom-cross-match.yaml` | 阶段 4 **MiDGeom-CrossMatch**：MiDGeom-H + 训练专用跨视图关键点检索 KL（`CROSS_MATCH.ENABLE`，`TEMPERATURE 0.07`、`WEIGHT 0.03`）：主热图头第二次 GELU 后特征上按观测方向取 batch 内最近供体，源关键点双线性采样特征对供体全位置做温度缩放 cosine softmax，目标为供体归一化 GT 高斯热图；无可学习参数、推理不变；仅实现与无数据自检（26/26），未启动训练 |
| `zznet-S-midgeom-randconv25.yaml` | 阶段 4 **MiDGeom-RandConv25**：MiDGeom-H，仅训练期 `AUGMENT.RANDOM_CONV_PROB` 0.5→0.25；已启动并完成 seed 2025 训练与三域测试，单 seed 探索状态 `negative` |
| `zznet-S-midgeom-randconv75.yaml` | 阶段 4 **MiDGeom-RandConv75**：MiDGeom-H，仅训练期 `AUGMENT.RANDOM_CONV_PROB` 0.5→0.75；已启动并完成 seed 2025 训练与三域测试，单 seed 探索状态 `mixed` |
| `zznet-S-midgeom-zero-moment.yaml` | 阶段 4 **MiDGeom-ZeroMoment**：MiDGeom-H + 训练增强 RC_mix 保持触发概率 0.50，触发且 k>1 时逐 [out,in] 核消除 x/y 一阶空间矩（保留核和与平方和/直流；投影不取随机数）；模型/损失/评测与 H 相同；仅实现及无数据自检（13/13），未启动训练 |

## archive/

已完成实验的快照，只读，不回头调参。分组与 `experiments/` 一致：

| 目录 | 内容 | 数量 |
| --- | --- | ---: |
| `baseline_b/` | `zznet_baseline*` 15 个，含 14 个单变量对照 | 15 |
| `legacy_spnv2/` | `SPNv2_*`，含 3 个 BN/颈部探针配置 | 11 |
| `legacy_spnv3/` | `SPNv3_*` 与 `SPNv3_S_baseline_v1_261213.yaml`（旧 S 复现快照） | 16 |
| `line_keypoints/` | `zznet_keypoints_*`，2026-12-14 并入 | 23 |
| `line_preprocess/` | `zznet_preprocess_v1_fgstyle_261203.yaml` | 1 |
| `misc/` | `baseline.yaml`、`odr_*`、`official_*` | 5 |

## 规则

- 改配置前先读 [AGENTS.md](AGENTS.md)。单变量对照主要服务于归因和消融；探索阶段允许在已授权方法内提交完整设计（可含耦合改动），相关消融另配对照。
- `active/` 里的配置保持报告用评测路径：`TEST.POSE_PROTOCOL: 'spnv3'`、`TEST.HEAD ['heatmap']`、`DATASET.ROI.BOX_SOURCE: 'keypoints'`、11 点解码和标准解算。基线模板保持 `MODEL.BACKBONE.NAME: 'vitpose_vits16'`、`MODEL.HEAD.HEATMAP_ARCH: 'vitpose'`；`MODE=research` 的配置可换通用 `vitpose_vit` 或已注册骨干，不要求所有 active 配置都是 ViT-S/16。
- 历史 YAML 里的 `EFFICIENTDET_PHI`、`USE_GROUPNORM_*`、`ODR.*`、anchor、EfficientPose 键只为兼容合并，已是 no-op。
- 代码取配置用 `configs/active/`；历史配置由 `utils.experiment_paths.config_path()` 回落到 `configs/archive/<category>/`。
