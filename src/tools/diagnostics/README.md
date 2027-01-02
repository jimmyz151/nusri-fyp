# src/tools/diagnostics

所有诊断、探针与只读审计脚本统一放在本目录，避免散落在 `src/tools/` 各处。它们不训练、不修改主表、不改变评测协议；原始输出写入 `results/diagnostics/`（不入库）。

环境与完整复现命令见 `docs/zznet-knowledge/04_Diagnostics/README.md` 与 `docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md`。脚本可直接运行：

```bash
$PY src/tools/diagnostics/diag_align.py --frames 200 --device cuda:0
```

`_init_paths.py` 会把 `src/` 加入 `sys.path`，因此可直接 import `config`、`nets`、`dataset`、`utils` 与 `tools` 包。

`verify_midgeom_surface_pair.py`：MiDGeom-SurfaceMean / SurfaceRobust 无数据自检（人工图像与 mask，不读 SPEED+）。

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

### 当前树保留的工程验证

已退役方法臂的 `verify_*.py` 随实现代码一并移出当前树；实验记录与知识库结论仍在。复现那些自检需要对应 git 历史。

### Stage 4 v1.9 midgeom 工程验证

- `verify_middle_geometry.py`：三维方向中间层深监督（A fixed / B camera）无训练验证：旋转约定、单位方向与目标能量、A/B 恒等与 90°/180° 标签、44 通道头/损失口径、梯度只到 Block 1–10、推理跳过辅助头、部署参数/FLOPs 与原始输出一致性；不读 SPEED+ 原始数据。
- `verify_training_efficiency.py`：MiDGeom-H 训练效率开关无数据验证：默认关闭、独立旧路径参照、RC_KEEP_GPU / REUSE_HEAD_TARGETS 图像与模型等价、非法组合拒绝、微基准；不读 SPEED+ 原始数据，不启动训练。结果写 `results/diagnostics/training_efficiency_verify_261230/`。
- `verify_midgeom_coarse_aux.py`：MiDGeom-CoarseAux 无数据验证：σ=4 能量匹配标签、头实际收到的标签、独立重算 geom_pos/geom_ori、缺键报错、H 旧路径与默认路径回归；不读 SPEED+ 原始数据，不启动训练。结果写 `results/diagnostics/midgeom_coarse_aux_verify_261230/`。
- `verify_midgeom_body_rotation.py`：MiDGeom-BodyRotation 无数据验证：H 配方差分、`R @ C @ u_i` 旋转约定、单位模长/Gram/方向能量、错误顺序对照、相机转动、辅助损失、CPU FP32 / CUDA BF16 主路径对照、eval 剥离与基线/B/H 默认路径；不读 SPEED+ 原始数据，不启动训练。
- `verify_midgeom_lr.py`：MiDGeom-LayerDecay / BackboneLR 无数据验证：配置默认与合法性、参数分组、30 epoch 学习率曲线、AdamW 数值、resume 元数据、推理 Params/FLOPs 与输出一致性；不读 SPEED+ 原始数据，不启动训练。结果写 `results/diagnostics/midgeom_lr_verify_270101/`。
- `verify_midgeom_exposure_allocation.py`：MiDGeom-ExposureAllocation 无数据验证：1024 组合穷举、有效 D2 计数守恒、平方和下降、force_trigger 传递、关闭开关历史路径与配置差分；不读 SPEED+ 原始数据，不启动训练。结果写 `results/diagnostics/midgeom_exposure_allocation_verify_270102/`。
- `diag_midgeom_counterfactual_crop.py`：MiDGeom-H Counterfactual Crop。冻结 seed 2025，Synthetic validation 五窗口独立前向；只写 `results/diagnostics/midgeom_counterfactual_crop_<date>/`，不进主表。
- `audit_training_time.py`：只读审计已完成 `train_rank0.log` 的墙钟、ms/batch、验证耗时与两卡对齐；不训练、不读 SPEED+ 原始数据。结论见 `docs/zznet-knowledge/04_Diagnostics/training-efficiency.md`。

### Historical probes（SPNv3 / B line）

- `probe_feature_mirror.py`：mirror-pair feature separability
- `probe_style_mechanism.py`：style/order/DeepAug 探针
- `probe_gap_p123.py`：P1 ghost / P2 out-of-frame / P3 DARK padding

> 说明：`src/tools/` 根目录保留核心运行工具（`test.py`、`zznet_s.py`、`shirt_eval.py`、`cost_report.py`、`preprocess.py`、`audit_spnv3.py`、`check_spnv3.py`、`plan_spnv3.py`、`reviewer.py`、`export_tensorboard.py`、`tb_annotate.py`）。
