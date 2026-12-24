---
id: KB-06-013
title: MiDGeom-PairGeometry / Pair-PairGeometry：点对几何中间监督
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-24
updated: 2026-12-24
audience: [human, agent]
tags: [stage4, midgeom-h, pair-r, pair-t, pair-geometry, middle-supervision, implementation]
sources:
  - configs/active/zznet-S-midgeom-pair-geometry.yaml
  - configs/active/zznet-S-pair-pair-geometry.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - configs/active/zznet-S-pair-t.yaml
  - src/nets/heads/geom_direction.py
  - src/nets/loss/middle_geometry_loss.py
  - src/dataset/target_generators/direction_generator.py
  - src/tools/diagnostics/verify_pair_geometry.py
  - results/diagnostics/pair_geometry_verify/summary.json
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 06_Hypotheses/approximate-symmetry-pair-r.md
  - 06_Hypotheses/pair-t-r-plus-midgeom-h.md
  - 06_Hypotheses/midgeom-edge.md
  - 06_Hypotheses/midgeom-pair-residual.md
  - 00_Index/current-state.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: hypothesis
---

# MiDGeom-PairGeometry / Pair-PairGeometry：点对几何中间监督

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**。未启动训练、正式测试、真实数据 Probe、单 epoch 或子集评估。未改 `README.md`，未写入训练/测试数字。
- 实验一直接对照：MiDGeom-H seed 2025 `zznet-S_baseline_v2_midgeom_h_261220_seed2025`。次对照：MiDGeom-B、D2-B。
- 实验二直接对照：Pair-T seed 2025 `zznet-S_baseline_v3_pair_t_261222_seed2025`。性能参考：Pair-R 与 MiDGeom-H 同 seed。
- 拟用 `EXP_NAME`：
  - `zznet-S_baseline_v2_midgeom_pair_geometry_261224_seed2025`
  - `zznet-S_baseline_v3_pair_pair_geometry_261224_seed2025`
- 当前无同名实验/权重目录。建议 GPU 0 / GPU 1。
- 工程自检：`src/tools/diagnostics/verify_pair_geometry.py` 31/31 通过（`results/diagnostics/pair_geometry_verify/summary.json`，`cuda:0`，含 BF16）。
- 实测 Params / FLOPs 与设计预期一致；latency、训练耗时、峰值显存 `missing`。
- 不预设机制一定有效；不把 Pair-T 失败直接归因于梯度冲突；不预设真实域主要错误来自身份交换；不宣称已解决物体对称性或 180° 姿态歧义。
- novelty 暂记 `insufficient-search`。不写 first/novel，不宣称跨域收益。

## 1. 研究假设

> 原始 MiDGeom-H 对每个机身关键点独立监督位置与径向方向，而 Pair-R 将近似对称机身关键点组织为共享位置与身份分配。两套监督在关键点组织方式上存在差异，可能限制联合学习。将 MiDGeom 中间几何监督重组为共享点对位置 + 三维点对方向场 + 独立附件几何监督，并保持原推理协议，是否改善跨域姿态估计，需正式训练后比较。

- Setting / inference contract：Protocol A，GT RoI ×1.2，448 输入，11 点热图，UDP/DARK，plain EPnP，单模型单次前向。
- 实验一 Intervention：保持原始 ViTPose 独立 11 通道主热图头；只把 H 的 44 通道单点几何辅助监督换成 28 通道点对几何辅助监督。
- 实验二 Intervention：完整保留原始 Pair-R 主头与 `L_main + 0.10 L_pair + 0.25 L_assign`；只把 Pair-T 的 44 通道 H 辅助监督换成与实验一相同的 28 通道点对几何监督。
- Competing mechanisms：辅助通道数变化、目标能量重分配、训练动态变化。无训练结果前不能归因。

## 2. 两个实验

| 项 | 实验一 MiDGeom-PairGeometry | 实验二 Pair-PairGeometry |
| --- | --- | --- |
| 配置 | `configs/active/zznet-S-midgeom-pair-geometry.yaml` | `configs/active/zznet-S-pair-pair-geometry.yaml` |
| Parent | MiDGeom-H | Pair-T |
| 主头 | 原始 ViTPose 11 通道 | 原始 Pair-R |
| 辅助 | 共用 PairGeometry 28 通道头 / 标签 / 损失 / 初始化 | 同左 |
| 总损失 | `L_main + 0.10 L_geo` | `L_R + 0.10 L_geo` |
| 推理 | Backbone + 原热图头 | Backbone + Pair-R |

相对各自 parent 的解析配置 diff 仅 `EXP_NAME` 与 `MIDDLE_SUPERVISION.DIRECTION_LOSS='pair_geometry'`。

## 3. 标签、头与损失

固定点对 `(0,2)(1,3)(4,6)(5,7)`，附件 `8,9,10`，与 Pair-R 一致。

- 共享位置：`T_k = G_i + G_j`，不 clamp、不取 max、不除以 2。
- 点对方向：`u_k = (X_i - X_j) / ||X_i - X_j||`，`d_k = rotationmatrix.T @ u_k`，`V_k = (G_i - G_j) * d_k`。
- 附件：保持原始 H 径向方向，质心为全部 11 点均值；`T_a = G_a`，`V_a = G_a * d_a`。
- 数据仍返回 `heatmap [B,11,112,112]` 与 `direction [B,7,3]`；`T/V` 在损失内由原始热图和方向向量化构造。
- 辅助头输出 `[B,28,112,112]`，通道 `[0:7] 位置 / [7:14] x / [14:21] y / [21:28] z`。禁止 reshape 为 `[B,7,4,H,W]`。`NUM_KEYPOINTS` 仍为 11。
- 初始化：先按原始 H 构造 44 通道头与 12 个 DepthProjection，再在隔离 RNG 中把最终层换成 28 通道，并从随机初始化的 44 通道按每组 `[0,1,4,5,8,9,10]` 抽取权重。不加载历史训练参数。
- `L_pos = sum (T_pred - T)^2 / (B * 11)`
- `L_dir = sum (V_pred - V)^2 / (B * 11)`
- `L_geo = 0.5 * (L_pos + L_dir)`
- 分母保持原始 11 个关键点；XYZ 求和；空间求和；外层 0.10 只乘一次。目标构造与损失在关闭 autocast 的 FP32 中执行。

能量关系：对每个机身点对，`T_k^2 + ||V_k||^2 = 2 (G_i^2 + G_j^2)`。该性质只保证目标能量与原始 H 匹配，不保证损失、梯度或优化轨迹相同。

## 4. 配置隔离

`DIRECTION_LOSS='pair_geometry'` 仅允许 `MODE=research`、camera、`multi_layer_projection`、`BLOCK_INDICES [0..11]`、11 点、448 输入、112 热图、UDP、无关键点反射、原始 ViTPose 主头或原始 Pair-R 主头、无融合 Neck。

`R_WITH_MIDGEOM_H=True` 现允许原始 `gaussian_target` 与新增 `pair_geometry`；其他历史限制保留。拒绝 Pair-S、PairResidual、Pair-Split/Affine、Joint-Q、Edge、gradient projection、consistency、distillation。历史 H/R/Pair-T/Edge/PairResidual 行为不变。

## 5. 工程自检摘要

脚本：`src/tools/diagnostics/verify_pair_geometry.py`；结果：`results/diagnostics/pair_geometry_verify/summary.json`（31/31）。

| 项 | 结果 |
| --- | --- |
| 方向旋转约定 | max abs `3.69e-8` |
| 向量化 vs 循环目标 | max abs `5.96e-8` |
| 像素能量匹配（64 姿态） | max abs `2.38e-7` |
| 联合目标能量 vs H | max abs `3.05e-5` |
| 零预测联合损失 vs H | abs err `0.0` |
| 单像素手算 | abs err `2.12e-11` |
| 训练 Params | 实验一 `23,925,927`；实验二 `24,046,503` |
| 推理 Params | 实验一 `22,725,003`；实验二 `22,845,579` |
| 推理 FLOPs | 实验一 `48,070,150,144`；实验二 `48,185,985,024` |
| 辅助头参数 | H `1,202,988` → PairGeometry `1,200,924`（减少 `2,064`） |

latency / 训练耗时 / 峰值显存：`missing`。

## 6. 拟执行命令（待用户确认，本轮不启动）

环境见 `08_Protocol/server-and-tensorboard.md` §1。

实验一，建议 GPU 0：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-midgeom-pair-geometry.yaml
export EXP=zznet-S_baseline_v2_midgeom_pair_geometry_261224_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

实验二，建议 GPU 1：

```bash
export CUDA_VISIBLE_DEVICES=1
export CFG=configs/active/zznet-S-pair-pair-geometry.yaml
export EXP=zznet-S_baseline_v3_pair_pair_geometry_261224_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

`model_final` 三域全量测试（Protocol A、GT RoI ×1.2、strict spnv3、single forward、UDP/DARK、plain EPnP、11 点、无 RANSAC、无 ensemble），一次一个域：

```bash
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV lightbox/labels/lightbox.csv TEST.REPORT_COST True

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV synthetic/labels/validation.csv
```

后台包装见 `server-and-tensorboard.md` §4。等待用户明确确认后才可启动训练或测试。单 seed 只作探索。不得根据 HIL 搜索超参数或选择 checkpoint。Pair-R seed 2025 曾在 epoch 22 中断后续训，随机状态完整恢复存在不确定性；比较时作为历史限制记录，不修改旧实验。
