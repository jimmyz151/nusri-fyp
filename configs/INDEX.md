# configs 目录分类

2026-12-14 起分 `active/` 与 `archive/`。

## active/

新实验只能从这里取配置。命令行覆盖 `EXP_NAME` 和 `SEED`。2026-12-30 起当前方法线基线是 `zznet_v2.2`（MiDGeom-H）。已测探索臂的 YAML 移到 `archive/baseline_s/`，只读。

| 配置 | 用途 |
| --- | --- |
| `zznet-S-baseline.yaml` | 冻结对照 `zznet-S-baseline`，方法实验的模板 |
| `zznet-S-ens3diag.yaml` | 三 seed 热图集成，仅诊断，不进 `report` |
| `zznet-S-shirt-eval.yaml` | SHIRT 外部验证，封存至方法冻结 |
| `zznet-S-d2b-surface-exposure.yaml` | 阶段 4 D2-B / v1.9 历史对照：`zznet_v1.1` + 表面对齐局部曝光 |
| `zznet-S-midgeom-fixed.yaml` | MidGeom-A 同容量对照：D2-B + Block 10 固定本体方向；仅 seed 2025 |
| `zznet-S-midgeom-camera.yaml` | `zznet_v2` parent：D2-B + Block 10 相机系 3D 方向中间监督；三 seed 已完成 |
| `zznet-S-midgeom-h.yaml` | **当前方法线基线 `zznet_v2.2`（MiDGeom-H）**：MidGeom-B + 12 层独立 384→32 投影后通道拼接；三 seed 已完成 |
| `zznet-S-midgeom-layer-decay.yaml` | MiDGeom-LayerDecay：H + 预训练骨干逐层 LR 衰减（decay 0.90）；seed 2025 已完成 |
| `zznet-S-midgeom-backbone-lr.yaml` | MiDGeom-BackboneLR：H + 骨干统一较低 LR（12 个 Block 倍率算术平均）；seed 2025 已完成 |
| `zznet-S-midgeom-layer-decay95.yaml` | MiDGeom-LayerDecay95：H + 预训练骨干逐层 LR 衰减（decay 0.95）；seed 2025 已完成 |
| `zznet-S-midgeom-layer-decay95-randconv75.yaml` | MiDGeom-LayerDecay95-RandConv75：LayerDecay95 + `RANDOM_CONV_PROB 0.75`；seed 2025 已完成 |
| `zznet-S-midgeom-layer-decay95-randconv75-betamix.yaml` | MiDGeom-LayerDecay95-RandConv75-BetaMix：父实验 + RC_mix `alpha ~ Beta(2,2)`；seed 2025 探索 |
| `zznet-S-midgeom-layer-decay925-randconv75.yaml` | MiDGeom-LayerDecay925-RandConv75：LayerDecay95-RandConv75 + `LAYER_DECAY 0.925`；seed 2025 探索 |
| `zznet-S-midgeom-exposure-allocation.yaml` | MiDGeom-ExposureAllocation：LayerDecay95-RandConv75 + `LOCAL_EXPOSURE.ALLOCATION subset_swap`；seed 2025 探索 |
| `zznet-S-midgeom-surface-reflectance.yaml` | MiDGeom-SurfaceReflectance：LayerDecay95-RandConv75 + 高光面方向性微表面反射残差；seed 2025 探索 |
| `zznet-S-midgeom-surface-mean.yaml` | MiDGeom-SurfaceMean：H + 双面 D2 四视图主损失平均；seed 2025 探索 |
| `zznet-S-midgeom-surface-robust.yaml` | MiDGeom-SurfaceRobust：H + 双面 D2 四视图 `max(R_same, R_opposite)`；seed 2025 探索 |
| `zznet-S-midgeom-body-rotation.yaml` | MiDGeom-BodyRotation：H 配方，训练期把相机系径向换成 `R @ C @ u_i`（`C` 为绕物体 +Z 转 +90°）；尚未训练 |
| `zznet-S-midgeom-h-train-efficiency.yaml` | MiDGeom-H 训练效率候选：配方与 H 相同，打开计时、worker 线程限制与 RC 留 GPU；双头标签复用保持关闭。计时作业未完成 |

## archive/

已完成实验的快照，只读，不回头调参。分组与 `experiments/` 一致：

| 目录 | 内容 | 数量 |
| --- | --- | ---: |
| `baseline_s/` | 已测 S 线探索臂 YAML（C1/C2、N2/N3、K1、D2-A、MiDGeom 变体、pair 线、dense P 等） | 46 |
| `baseline_b/` | `zznet_baseline*` 15 个，含 14 个单变量对照 | 15 |
| `legacy_spnv2/` | `SPNv2_*`，含 3 个 BN/颈部探针配置 | 11 |
| `legacy_spnv3/` | `SPNv3_*` 与 `SPNv3_S_baseline_v1_261213.yaml`（旧 S 复现快照） | 16 |
| `line_keypoints/` | `zznet_keypoints_*`，2026-12-14 并入 | 23 |
| `line_preprocess/` | `zznet_preprocess_v1_fgstyle_261203.yaml` | 1 |
| `misc/` | `baseline.yaml`、`odr_*`、`official_*` | 5 |

## 规则

- 改配置前先读 [AGENTS.md](AGENTS.md)。单变量对照主要服务于归因和消融；探索阶段允许在已授权方法内提交完整设计（可含耦合改动），相关消融另配对照。
- `active/` 里的配置保持报告用评测路径：`TEST.POSE_PROTOCOL: 'spnv3'`、`TEST.HEAD ['heatmap']`、`DATASET.ROI.BOX_SOURCE: 'keypoints'`、11 点解码和标准解算。基线模板保持 `MODEL.BACKBONE.NAME: 'vitpose_vits16'`、`MODEL.HEAD.HEATMAP_ARCH: 'vitpose'`；`MODE=research` 的配置可换通用 `vitpose_vit` 或已注册骨干，不要求所有 active 配置都是 ViT-S/16。
- 历史 YAML 里的 `EFFICIENTDET_PHI`、`USE_GROUPNORM_*`、`ODR.*`、anchor、EfficientPose 键只为兼容合并，已是 no-op。已退役方法臂的开关键仍留在 `default.py` 以便旧 YAML 合并，但启用时会被拒绝。
- 代码取配置用 `configs/active/`；历史配置由 `utils.experiment_paths.config_path()` 回落到 `configs/archive/<category>/`。
