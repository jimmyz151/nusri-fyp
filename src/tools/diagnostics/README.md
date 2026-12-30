# src/tools/diagnostics

所有诊断、探针与只读审计脚本统一放在本目录，避免散落在 `src/tools/` 各处。它们不训练、不修改主表、不改变评测协议；原始输出写入 `results/diagnostics/`（不入库）。

环境与完整复现命令见 `docs/zznet-knowledge/04_Diagnostics/README.md` 与 `docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md`。脚本可直接运行：

```bash
$PY src/tools/diagnostics/diag_align.py --frames 200 --device cuda:0
```

`_init_paths.py` 会把 `src/` 加入 `sys.path`，因此可直接 import `config`、`nets`、`dataset`、`utils` 与 `tools` 包。

## 脚本分组

### 共享 helpers

- `diag_lib.py`：裁剪/投影、可见性、部件映射、固定压力集、峰值解码、模型加载（`--arm` 注册）
- `diag_p_common.py`：P1–P5 共享（paired bootstrap、exact McNemar、heatmap eval）
- `diag_p81012_common.py`：P8/P10/P12 共享
- `diag_report.py`：汇总诊断 JSON 为 markdown 表

### D1–D4 / stress / near-side / S1–S2

- `diag_align.py`：crop / keypoint / CAE / segmentation label / face topology 对齐审计
- `diag_stress.py`：冻结 512 帧合成压力集 manifest
- `diag_s1_existing.py`、`diag_s1.py`、`diag_s1_recheck.py`：S1 全量干净 / 固定压力 / ray-occlusion 复核
- `diag_s2.py`：附件遮挡、竞争峰、身份混淆、F30
- `diag_nearside.py`：近侧视 clean + 2048 压力复核

### Data audit / D2 / illumination / K1

- `audit_spnv3.py`：SPEED+ labels / saved SPNv3 results 只读一致性检查（`check_spnv3.py`、`zznet_s.py`、`shirt_eval.py` 共享）

- `audit_consistency.py`：C1/C2 surface consistency 训练前 purity/coverage 审计
- `audit_d2.py`：D2-A/B offline audit（触发、区域形态、光度、关键点损伤、公平性）
- `diag_p5_illumination.py`：冻结 v1.1 光照敏感性（P5）
- `diag_d2_stress.py`：D2 独立压力集 + 两套方向一致性评估
- `diag_d2_surface_stress.py`：surface-mask aligned 压力集 re-examination
- `diag_k1_precheck.py`、`diag_k1_lambda.py`：K1 teacher 可靠性 / λ 梯度敏感性（训练前）

### P1–P7 / P8–P12

- `diag_p1_rotation.py`：四旋转 heatmap TTA 诊断
- `diag_p2_ensemble.py`：三 seed v1.1 heatmap ensemble
- `diag_p3_deepaugment.py`：DeepAugment CAE latent option 几何污染
- `diag_p4_distill.py`：teacher distillability
- `diag_p6_probe.py`：P6 逐层 decodability（设计/入口；未训练）
- `diag_p7_patch_phase.py`：P7 patch-phase / heatmap-phase spatial sensitivity
- `diag_p8_identity.py`、`diag_p8_tables.py`：P8 localization vs identity
- `diag_p10_rigidity.py`：P10 rigid geometry decomposition
- `diag_p12_layers.py`：P12 per-layer feature stability

### Stage 4 v1.9 midgeom 工程验证

- `verify_middle_geometry.py`：三维方向中间层深监督（A fixed / B camera）无训练验证：旋转约定、单位方向与目标能量、A/B 恒等与 90°/180° 标签、44 通道头/损失口径、梯度只到 Block 1–10、推理跳过辅助头、部署参数/FLOPs 与原始输出一致性；不读 SPEED+ 原始数据。
- `verify_midgeom_v2.py`：MiDGeom-C（spatially weighted direction loss）与 MiDGeom-D（viewpoint-aligned direction）无训练验证：配置公平性、`Q v = e_z` 几何与退化情形、C 损失公式/零输入能量/背景零梯度、训练前向与梯度路径、推理跳过辅助头、Params/FLOPs 不变；不读 SPEED+ 原始数据。结果写 `results/diagnostics/midgeom_v2_verify/summary.json`。
- `verify_midgeom_fg.py`：MiDGeom-F（balanced multi-depth geometry supervision）与 MiDGeom-G（learnable multi-depth geometry fusion）20 项无训练验证：F/G 相对 B 仅声明字段不同；12 个 Block 直接输出顺序/形状（不含 Final LayerNorm）；F 均衡采样、3 batch 周期每层 8 样本、断点可复现、标签顺序、未选特征零梯度、完整周期等价均匀多层监督、强制 Block 10 等价 B；G 初值 1/12、one-hot Block 10 等价 B、`depth_logits` 由 optimizer 管理且梯度非零有限；单次辅助 Head 调用、`L_total=L_main+0.1*L_aux`、eval 移除多层 hook、共享权重推理与 B/v1.9 一致、剥离后 state_dict 兼容、Params/FLOPs、BF16 稳定、采样不消耗全局 RNG。结果写 `results/diagnostics/midgeom_fg_verify/summary.json`。
- `verify_midgeom_edge.py`：MiDGeom-Edge（`DIRECTION_LOSS edge_extended`）25 项无训练验证：Tango 点序与 8 条机身边、camera 径向方向与已知旋转、UDP 坐标与 `normalized_to_heatmap` 对照、有向边权重/端点交换/通道独立、退化边与出界有限、能量匹配、附件与位置监督保持 H、零预测与精确目标损失、单通道手算、向量化对逐边参考、12 层投影梯度、BF16、配置 diff、参数量、推理跳过辅助头、共享权重热图与 H 一致、剥离后推理、历史 H/B/O 仍可构建；不读 SPEED+ 原始数据。结果写 `results/diagnostics/midgeom_edge_verify/summary.json`。

- `verify_dense_p.py`：dense P（单图表面碎片对应基线，`MODE=dense` / `dense_pnp`）31 项无训练验证：配置隔离与非法组合拒绝、NeuS 网格哈希/确定性锚点资产/关键点对齐、ROI 往返与边界、人工网格前/后表面遮挡与正深度、非零畸变非单位姿态标签与解码逆变换、257 通道/排序/top-2 接口/非有限清理、PnP 共线/不足/已知解/各向异性/确定性、masked loss/空样本/梯度/BF16、评测不生成 GT 稠密标签与无效样本统计、D2-B 延迟流水线目标保留；不读 SPEED+ 原始数据。结果写 `results/diagnostics/dense_p_verify/summary.json`。
- `verify_joint_q.py`：Joint-Q（`MODEL.HEAD.HEATMAP_LOSS='mse_joint_q'`）10 项无训练自检：配置公平/隔离、注册表/head kwargs/实例级 target 白名单、坐标映射与 `HeatmapGenerator` 边界、远区与全负最大值、配对项数值基准与排列/`n<2`、`Q_WEIGHT=0` 回退、双循环参考、远端峰/框外梯度、FP32/BF16、head/全模型 B=1/B>1 训练推理、权重保存重载、TensorBoard tags/日志导出/trainer 汇总；不读 SPEED+ 原始数据。结果写 `results/diagnostics/joint_q_verify/summary.json`。
- `verify_pair_r.py`：pair-R（`zznet-S-pair-r.yaml`，`MODEL.HEAD.R_ENABLE=True`）28 项无数据自检：配置/互斥/历史兼容、固定四对与附件几何（Z 轴 π 残差 0.020 m）、理想重建/交换/重叠 ln2、head 与全模型 B=1/B>1 训练推理、FP32/BF16、梯度与池化 detach、边界/空掩码/极端 logits、权重保存重载、R-off D2-B 旧权重严格兼容、Params/FLOPs 与部署分支、诊断字段、离线配对分析器、TensorBoard tags/导出；不读 SPEED+ 原始数据。结果写 `results/diagnostics/pair_r_verify/summary.json`。
- `verify_pair_t.py`：Pair-T（`zznet-S-pair-t.yaml`，原始 Pair-R + 原始 MiDGeom-H，`R_WITH_MIDGEOM_H=True`）无数据自检：历史配置仍可加载、组合开关与非 H/S 互斥、双任务目标、R 只读 `features[0]`、H 读取 12 层直接输出、独立投影、`L_total=L_R+0.1 L_geo`、反传连通、hook/缓存切换、eval 跳过辅助头、与独立 R 推理一致、checkpoint 严格重载、剥离后与 R 部署结构对齐、FP32/BF16 有限、实测 Params/FLOPs；不读 SPEED+ 原始数据。结果写 `results/diagnostics/pair_t_verify/summary.json`。
- `verify_pair_s.py`：Pair-S（`zznet-S-pair-s.yaml`，Pair-R + 上下文条件化共享位置，`R_DYNAMIC_POSITION=True`）无数据自检：相对 R 仅声明字段变化、S 依赖 R 且与 T/Q 互斥、新增参数 20,608、初始化 `delta_S=0` 且前向/损失与 R 一致、`H_i+H_j=S`、首次/二次反传梯度、边界与 BF16、B=1/B=2、checkpoint 重载、历史 R/H/baseline 兼容、optimizer/strip、Params/FLOPs；不读 SPEED+ 原始数据。结果写 `results/diagnostics/pair_s_verify/summary.json`。
- `verify_pair_structured.py`：Pair-Split / Pair-Affine（`PAIR_VARIANT` split/affine）无数据自检：配置隔离与历史兼容、公共位置解码器初始化、11 通道重建与 `H_i+H_j=S`、与原始 R 损失数学一致、B=1/B=2 前向反向、边界/重叠/出框、Affine 理论 Gaussian 身份场、FP32/BF16、eval 不依赖 GT、单次 Backbone 前向、checkpoint 重载、历史权重严格加载、optimizer 含身份分支、Params/FLOPs 计入身份分支；不读 SPEED+ 原始数据。结果写 `results/diagnostics/pair_structured_verify/summary.json`。
- `verify_midgeom_pair_residual.py`：MiDGeom-PairResidual（`zznet-S-midgeom-pair-residual.yaml`，`PAIR_RESIDUAL=True`）30 项无数据自检：相对 H 仅声明字段变化、非法组合拒绝、独立 11 通道顺序、零初始化 `U/Delta=0` 且输出与 H 一致、成对加减与热图和守恒、附件池化 detach、MSE 分解与 Delta 解析梯度、首步/次步梯度、12 层投影反传、BF16/FP32、strip 后残差分支仍在、历史 H/R/S/T/Split/Affine 可构建、实测 Params/FLOPs；不读 SPEED+ 原始数据。结果写 `results/diagnostics/midgeom_pair_residual_verify/summary.json`。
- `verify_pair_geometry.py`：MiDGeom-PairGeometry / Pair-PairGeometry（`DIRECTION_LOSS pair_geometry`）31 项无数据自检：配置解析与相对 H / Pair-T 的完整 diff、非法组合拒绝、点对/附件方向与 `rotationmatrix.T` 约定、标签构造与交换不变、重叠/出界/尾部/支持区、64 组能量匹配、损失分母 11 与 XYZ 求和、初始化公平、12 层梯度、FP32/BF16、推理 11 热图、checkpoint 重载、历史模型兼容、Params/FLOPs；不读 SPEED+ 原始数据。结果写 `results/diagnostics/pair_geometry_verify/summary.json`。
- `verify_midgeom_rotation_competition.py`：MiDGeom-RotationCompetition（`ROTATION_COMPETITION.ENABLE`）27 项无数据自检：相对 H 仅声明字段变化、非法/叠加组合拒绝、历史配置兼容、24 个正常旋转矩阵及角度计数 1/6/8/9、有序 logits 逐候选 `trace(Aᵀ R S_k)/(3τ)` 参考与非交换乘法核验、零 A 的 `ln(24)`、`A=R` 唯一最高类、`||A||_F<√3` 与零门控、同 seed H 共享参数/RNG 隔离、开关关闭与零门控热图逐位一致、FP32/BF16 梯度路径（主 MSE→gate、零门控→orient 零梯度、CE→orient 非零）、人工非零 gate 改变热图、仅换 GT 旋转只改竞争项、无标签推理不执行 CE/单次解码/无实例缓存、严格重载与 `strip_training_only_heads()` 保留两层、优化器包含新增参数、训练/部署参数量与实测 FLOPs；不读 SPEED+ 原始数据/预训练文件。结果写 `results/diagnostics/midgeom_rotation_competition_verify/summary.json`。
- `verify_midgeom_cross_match.py`：MiDGeom-CrossMatch（`CROSS_MATCH.ENABLE`）26 项无数据自检：相对 H 仅声明字段变化、关闭开关等同 H、非法参数/叠加组合拒绝、历史配置兼容、UDP 坐标映射与 xy 次序、非单位旋转/平移下的观测方向与供体配对、双线性采样与 KL 的向量化实现对照手算、越界/非有限点与无效姿态隔离、无有效条目返回可微零、查询侧与检索侧特征梯度非零、初始化与父类一致且无新增参数、启用时 target key 扩展、H 与关闭开关前向损失/梯度逐位一致、总损失权重只加一次、单图训练匹配项为零、混合 batch 推理与 H 一致且不调用匹配、eval 忽略标签、缺训练目标清晰报错、无实例图缓存、严格重载与 `strip_training_only_heads()`、训练/推理参数量与 FLOPs 与 H 相同、FP32/BF16 有限、TensorBoard tags 与导出映射一致；不读 SPEED+ 原始数据/预训练文件。结果写 `results/diagnostics/midgeom_cross_match_verify/summary.json`。
- `verify_midgeom_rotation_projection.py`：MiDGeom-RotationProjection（`ROTATION_PROJECTION_ENABLE`）23 项无数据自检：畸变解析 Jacobian 与有限差分、UDP 映射、Gaussian 中心导数、22 维压缩与高维参考、边界/越界/退化有限、`H=G` / 纯平移 / 纯旋转、`0<=L_rot<=L_main`、梯度与 GT 基底、BF16、与 H 共享权重 eval 一致、推理 Params/FLOPs、关闭开关兼容；使用人工 CAD/相机 fixture，不读 SPEED+ 原始数据。结果写 `results/diagnostics/midgeom_rotation_projection_verify/summary.json`。
- `verify_pair_direction.py`：Pair-Direction（`R_DIRECTION_ENABLE`）31 项无数据自检：点对顺序与符号、与 PairGeometry 前四个方向一致、单位/90°/随机 SO(3)、`d_pred` 形状与 96 参数、闭式损失 0/1/4、`L_dir` 反传到 `U` 与 Backbone、附件池化 detach、S/D/P/H 与 Pair-R 一致、BF16、checkpoint、eval 不读 GT 方向、strip 后输出一致、部署 Params/FLOPs、历史 Pair 配置构建；不读 SPEED+ 原始数据。结果写 `results/diagnostics/pair_direction_verify/summary.json`。
- `verify_pair_transport.py`：Pair-Transport（`R_TRANSPORT_ENABLE`）30 项无数据自检：配置 diff/非法组合拒绝/历史兼容、Pair-R 初始化 RNG/输出不变、S0/D0/A/U/P 语义、midpoint logits 与每对独立 LogSoftmax 归一化、连续 UDP 坐标和 `q=p_i+p_j`、整数/半像素/边界 `C_gt`、FFT 与直接互相关抽查、delta 双向映射/重合端点/无边界回绕、`M=0` 恢复 S0、强峰不降、单端缺失补偿、负 S0 梯度、KL 边界与空有效对、`L_pair` 监督 S0、`L_main` 使用融合 S、主损失反传至中点分支、11 通道顺序、B=1/B=2、CUDA BF16 FP32 FFT、checkpoint 重载、参数/FLOPs 与 TensorBoard tags/导出；另含 DARK 双高斯漂移工程验证（不代表真实域收益）；不读 SPEED+ 原始数据。结果写 `results/diagnostics/pair_transport_verify/summary.json`。
- `verify_pair_midpoint.py`：Pair-Midpoint（`R_MIDPOINT_ONLY`）28 项无数据自检：配置加载与相对 Pair-R 的完整 diff、非法/叠加组合拒绝、历史 R/Transport/Direction 配置兼容、同 seed 共享模块初始化与 RNG 一致、同权重 S0/D0/A/U/P/H 与 Pair-R 一致、辅助分支与 Transport `PairMidpointBranch` 同权重输出一致、新 `L_mid` 与 Transport 中点 KL 一致、UDP 连续坐标/方向/整数半像素边界出框、C 与 C_gt 归一化、无有效点对可微零损失、极端无效坐标无 NaN、`L_mid`/`L_main` 独立梯度路径与总损失单次加权、B=1/B=2、CUDA BF16 中点数学 FP32、checkpoint 严格重载、eval 辅助 Head 调用与 FFT 均为 0、strip 后输出/state_dict 与 Pair-R 一致、Params/FLOPs、TensorBoard tags/导出；不读 SPEED+ 原始数据。结果写 `results/diagnostics/pair_midpoint_verify/summary.json`。
- `verify_midgeom_structural.py`：MiDGeom-Structural（`STRUCTURAL_DIRECTION`）20 项无数据自检：配置加载与相对 H 的 diff、非法组合拒绝、历史配置/行为兼容、Z/R 与 44 通道输出形状、同权重位置与 H 一致、方向只读 R、12 层投影 `L_dir` 梯度、常量/缩放偏置/邻域顺序/反射边界、B=1/B=2 与全模型前向反向、CUDA BF16（变换保持 FP32）、权重重载、strip 后推理一致、训练/推理 Params 与 FLOPs；仅用人工张量与标签，不读 SPEED+ 原始数据。结果写 `results/diagnostics/midgeom_structural_verify/summary.json`。
- `verify_midgeom_detail.py`：MiDGeom-Detail（`MODEL.HEAD.DETAIL_ENABLE`）无数据工程自检 23 项：相对 H 仅 `EXP_NAME` 与开关变化、非法组合拒绝、DetailEncoder 结构/形状、固定 1D/2D 核求和与 buffer、常量/线性斜坡/平移等变/impulse/无固定 4×4 相位/可分离 vs 直接 7×7、gate 范围与梯度、零初始化与 H 输出一致、H 共享模块与辅助初始化/RNG 一致、首步 `detail_proj` 非零与 Encoder/Gate 零梯度、非零 `detail_proj` 梯度覆盖、B=1/B=2 FP32/BF16、checkpoint 严格重载、eval 无 GT 保留 Detail、strip 保留 Detail、历史 H/B/baseline/Pair-R/N2/N3 兼容、Params/FLOPs；另复现 DARK 理想半像素位移响应数学自检（仅算子响应，不是训练收益证据）；不读 SPEED+ 原始数据。结果写 `results/diagnostics/midgeom_detail_verify/summary.json`。
- `verify_midgeom_cad_voting.py`：MiDGeom-CADVoting（`CAD_FEEDBACK.READOUT='voting'`）18 项无数据自检：相对 CADFeedback 配置 diff 仅 `EXP_NAME`+`READOUT`、非法/叠加 CADDecoupled 拒绝、CAD 矩阵不变、同 seed 共享权重/深度支路初始化逐位与构造 RNG 一致、Block 8 Z 与深度 g 等同 parent、空间投票与独立 FP64 784 位置 Softmax 参考一致、常 score/峰值/单轴 offset/出框无界/梯度语义、零初始化注入与 H 一致、12 层捕获与注入边界、单次 readout（无 CADDecoupled）、隔离 vote→q 与 depth_fc→g 梯度、`L_total=L_main+0.1*L_geo+0.1*L_read` 且无额外监督项、BF16 B=1/B=2、eval 单热图、checkpoint 严格重载、strip 后推理 Params、实测 Params/FLOPs、历史 baseline/B/H/CADFeedback/CADReadout/Pair-R 兼容；不读 SPEED+ 原始数据。结果写 `results/diagnostics/midgeom_cad_voting_verify/summary.json`。
- `verify_midgeom_cad_readout.py`：MiDGeom-CADReadout（`CAD_READOUT.ENABLE`）16 项无数据自检：相对 H 配置 diff、CAD 归一化统计、同 seed 与 H 共享权重及与 CADFeedback readout 权重/初始化 RNG 一致、无 W/Xn/inject、坐标/深度目标与 SmoothL1 复用、读出前向与 CADFeedback 读出等价、Block 8 原始输出索引与 Blocks 9–12 路径/H 逐位一致、`L_total=L_main+0.1*L_geo+0.1*L_read`、梯度路径与隔离 `L_read` 反传、BF16 B=1/B=2、推理跳过辅助头且与 H 输出一致、strip 后 Params、checkpoint 严格重载（含 FP64 buffer）、Params/FLOPs、历史 baseline/B/H/CADFeedback/Pair-R 兼容；不读 SPEED+ 原始数据。结果写 `results/diagnostics/midgeom_cad_readout_verify/summary.json`。
- `verify_midgeom_cad_decoupled.py`：MiDGeom-CADDecoupled（`CAD_FEEDBACK.DECOUPLE_READOUT`）13 项无数据自检：相对 CADFeedback 仅配置两项 diff、孤立开关拒绝、同一共享读出器无复制/无冻结（state_dict schema 与参数量一致）、同权 eval 热图与训练损失/日志逐位一致、训练期同一 R 依次 `R(F8)`（grad）与 `R(F8.detach())`（no grad）且 `q_loss/g_loss` 数值一致、推理仅一次反馈路径、`L_read` 对 Backbone encoder/inject 零直接梯度、同权下 `L_read` 值与读出器梯度与原版一致、几何反馈 `L_main` 反传至 inject/q/g/discrepancy/readout/12 Blocks、BF16 B=1/B=2、checkpoint 严格重载、strip 后 Params 与输出、Params/FLOPs 与历史配置兼容；不读 SPEED+ 原始数据。结果写 `results/diagnostics/midgeom_cad_decoupled_verify/summary.json`。
- `verify_midgeom_fourier_mix.py`：MiDGeom-FourierMix（`AUGMENT.FOURIER_MIX.ENABLE`）无数据工程自检 16 项：配置仅 `EXP_NAME` + `FOURIER_MIX` 相对 `zznet_v2` 父配置变化、非法参数/缺 style-first 流水线拒绝、逐图 `prob=0.5` 与 `λ~U(0,0.5)` 采样及同 batch 异图供体、独立随机流不消费全局/门控 RNG 且不扰动 RC_mix 抽样、NumPy float64 幅度混合与源相位参考误差、`λ=0`/未选中逐位不变、互选供体同批计算、uint8 量化、`StyleBeforeAugment._prepare` 中 Fourier Mix 先于 RC_mix 且 targets 保留；不读 SPEED+ 原始数据。结果写 `results/diagnostics/midgeom_fourier_mix_verify/summary.json`。
- `verify_training_efficiency.py`：MiDGeom-H 训练效率开关无数据验证：默认关闭、独立旧路径参照、RC_KEEP_GPU / REUSE_HEAD_TARGETS 图像与模型等价、非法组合拒绝、微基准；不读 SPEED+ 原始数据，不启动训练。结果写 `results/diagnostics/training_efficiency_verify_261230/`。
- `analyze_pair_r.py`：pair-R 授权评测后的离线分析器：从 `per_sample_performance.mat` 计算固定/最小主体配对 RMSE、C_swap<C_id 对数与每帧多对频率（按 GT 间距分层）、同 seed D2-B 逐帧配对救回/新增/持续失败、`dark_error_px>10 px` 点数按 fail30 分层及报告口径统计；缺字段写 `missing`，不重跑也不改预测。

### Historical probes（SPNv3 / B line）

- `probe_feature_mirror.py`：mirror-pair feature separability
- `probe_style_mechanism.py`：style/order/DeepAug 探针
- `probe_gap_p123.py`：P1 ghost / P2 out-of-frame / P3 DARK padding

> 说明：`src/tools/` 根目录保留核心运行工具（`test.py`、`zznet_s.py`、`shirt_eval.py`、`cost_report.py`、`preprocess.py`、`audit_spnv3.py`、`check_spnv3.py`、`plan_spnv3.py`、`reviewer.py`、`export_tensorboard.py`、`tb_annotate.py`）。
