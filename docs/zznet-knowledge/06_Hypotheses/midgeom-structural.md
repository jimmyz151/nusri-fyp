---
id: KB-06-016
title: MiDGeom-Structural：多深度结构几何监督
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-25
updated: 2026-12-25
audience: [human, agent]
tags: [stage4, midgeom-h, structural-direction, self-similarity, middle-supervision, implementation]
sources:
  - configs/active/zznet-S-midgeom-structural.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - src/nets/heads/geom_direction.py
  - src/tools/diagnostics/verify_midgeom_structural.py
  - results/diagnostics/midgeom_structural_verify/summary.json
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 06_Hypotheses/midgeom-rotation-projection.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# MiDGeom-Structural：多深度结构几何监督

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**。未启动训练、正式测试、真实数据 Probe、子集评估或单 epoch。未改 `README.md`，未写入训练/测试数字。
- 直接对照：MiDGeom-H seed 2025 `zznet-S_baseline_v2_midgeom_h_261220_seed2025`（LB `E_q*` 2.739549°、`E_t*` 0.01530、`E_pose*` 0.06312、fail30 50；SL 3.261023° / 0.01791 / 0.07482 / 19；SY 0.596417°、fail30 5）。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_structural_261225_seed2025`。当前无同名实验/权重目录。建议 GPU 0。
- 工程自检：`src/tools/diagnostics/verify_midgeom_structural.py` 20/20 通过（`results/diagnostics/midgeom_structural_verify/summary.json`，`cuda:0`，含 BF16）。
- 实测 Params：训练 23,927,991 / 推理 22,725,003（训练专用 1,202,988）；推理 FLOPs 48,070,150,144，与 H 相同。latency、训练耗时、训练峰值显存 `missing`。
- 自相似性仅用于局部空间关系表达，不描述为完全光照不变；不宣称相关文献机制已证实有效或首次提出。novelty 暂记 `insufficient-search`。不预设跨域收益。

## 1. 研究假设

> 即使监督目标具有明确三维几何含义，网络仍可能依赖合成域纹理、亮度和局部外观统计完成方向预测。将方向预测限制在多深度局部空间自相似性表示上，可能促使 Backbone 学习能通过局部空间关系表达物体几何结构的特征，同时保留原始位置监督的精细定位能力。

- Setting / inference contract：Protocol A，GT RoI ×1.2，448 输入，11 点热图，UDP/DARK，plain EPnP，单模型单次前向。推理仍只保留 Backbone + 原始 ViTPose Heatmap Head。
- Intervention：保留 H 全部 12 层独立投影 `Z`；位置路径仍解码原始 `Z`，方向路径只解码无参数结构变换 `R(Z)`；两路径共享同一套 `GeomDirectionHead` 解码器参数。
- 创新候选：多深度几何监督内部的位置与方向信息分配方式；不是局部自相似性算子本身。
- Competing mechanisms：额外训练计算/正则、特征尺度变化、训练动态变化。无训练结果前不能归因。

## 2. 保持不变的 H 配方

- DeiT III ViT-S/16（IN-22K→IN-1K），448 输入，112 热图，11 点；seed 2025，30 epochs，batch 32，BF16，AUTO_RESUME False。
- D2-B、noflip、shift、完整增强顺序、AdamW/LR 1e-3/WD 1e-4/cosine/warmup/裁剪 1.0。
- 12 个 Transformer Block 直接输出（Final LayerNorm 前，去 CLS，`F_l: [B,384,28,28]`）。
- 每层独立 `DepthProjection`：无仿射 LayerNorm → 1×1 Conv 384→32（bias=False）→ GELU；参数与初始化不变。
- `Z = Concat(Z_1..Z_12): [B,384,28,28]`，每层投影只执行一次，位置/结构方向路径复用同一 `Z`。
- camera 方向 `d_i = rotationmatrix.T @ u_i`；`LossGeomDirectionMSE`、`gaussian_target`；`L_geo = 0.5*(L_pos + L_dir)`，`L_total = L_main + 0.1*L_geo`。
- 推理移除 12 层辅助特征缓存、DepthProjection、结构变换与 GeomDirectionHead。

## 3. 多深度结构表示 `R(Z)`

`_build_structural_features(z)`（`src/nets/heads/geom_direction.py`）无学习参数：

1. `z: [B,384,28,28]` reshape 为 `[B,12,2,16,28,28]`（batch、depth、group、group channels、H、W）。
2. 对每个样本、深度、组、通道独立空间中心化：`Z_center = Z - mean(Z, dim=(-2,-1), keepdim=True)`，不跨 batch/层/组求均值。
3. 沿每组 16 通道做 `Q = F.normalize(Z_center, p=2, dim=3, eps=1e-6)`。
4. 固定半径 `r = 1, 2`，每半径 8 个偏移，顺序 `(-r,-r) (-r,0) (-r,+r) (0,-r) (0,+r) (+r,-r) (+r,0) (+r,+r)`；`R_l,g,delta(x) = sum_c Q_l,g,c(x) Q_l,g,c(x+delta)`；统一 `reflection padding=2`，不使用 `torch.roll`。
5. 输出 `[B,384,28,28]`，通道顺序固定 `depth → group → radius → direction`；无额外可学习投影、Softmax、positional embedding 或外观特征拼接。
6. 中心化、归一化、相似性计算在显式关闭 autocast 的 FP32 下执行并保留梯度；不构造完整 `784×784` 矩阵或全邻域 unfold。

`GeomDirectionHead.decode` 中 `pred_position = _decode_map(Z)[:, :11]`，`pred_direction = _decode_map(R)[:, 11:44]`，拼接为 `[B,44,112,112]`。方向路径不加 `Z` residual；同一解码器（input_norm、两级 deconv+LayerNorm2d+GELU、44 通道 1×1 head）同时接收两路梯度。

## 4. 配置隔离

新增 `MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION`（默认 False）。只允许 `MODE=research`、`MIDDLE_SUPERVISION.ENABLE=True`、`MODE=multi_layer_projection`、`BLOCK_INDICES=[0..11]`、`DIRECTION_FRAME=camera`、`DIRECTION_LOSS=gaussian_target`。拒绝与 GRAD_PROJECTION、Pair-R/Direction/S/T/Residual/Split/Affine、RotationProjection、consistency、distillation 叠加；非法组合在 config 校验与 head 工厂双重拒绝。

## 5. 工程自检摘要

脚本：`src/tools/diagnostics/verify_midgeom_structural.py`；结果 20/20，只用人工张量与人工标签，不读 SPEED+ 文件。

| 项 | 结果 |
| --- | --- |
| 配置 diff vs H | 仅 `EXP_NAME` 与 `MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION` |
| 非法组合 | 13/13 拒绝 |
| 历史 baseline / H / RotationProjection 配置 | 仍可加载；H head structural_direction False |
| `Z` / `R` / 输出形状 | `[B,384,28,28]` / `[B,384,28,28]` / `[B,44,112,112]` |
| 同权重位置输出 vs H | max abs `0.0` |
| 方向路径只读 R | spy 两次 decode；R 置零后位置不变、方向等于零 R 解码 |
| 仅 `L_dir` 反传 | 12/12 投影与 12/12 层特征有限非零梯度 |
| 常量特征 | 前向/反向有限，无 NaN/Inf |
| 正比例缩放 + 空间共享通道偏置 | 结构表示 max abs 差 `4.172e-07` |
| 邻域方向/半径顺序 | 手算 16 偏移 max abs `5.960e-08`；全通道参考 `3.576e-07` |
| 边界 | 反射参考差 `1.192e-07`；与循环 roll 差 `1.113` |
| B=1 / B=2 | head 与全模型训练前向/反向有限，梯度非零 |
| CUDA BF16 | 变换输出 FP32、全模型 loss/梯度有限 |
| 权重保存重载 | eval 输出 max abs `0.0` |
| 去除训练专用头 | 输出不变且与 H eval 一致，参数键匹配 |
| 训练 Params | `23,927,991`（训练专用 `1,202,988`） |
| 推理 Params | `22,725,003` |
| 推理 FLOPs | `48,070,150,144`（与 H 相同） |

## 6. 成本、风险与边界

- 推理 FLOPs/Params 与 H 相同；训练计算与峰值显存会增加：结构变换在 FP32 下保留 batch×384×28×28 的中心化/归一化/反射填充与逐偏移中间量，第二次共享解码前向也保留反向激活。H 训练峰值显存约 13,832 MiB（RTX 5090 31.4 GiB），预计仍有空间，需正式训练时实测 `peak_memory_mb`。latency `missing`。
- 文献机制参考（仅定位，不表示已验证或首次提出）：Matching Local Self-Similarities across Images and Videos (CVPR 2007)；FCSS (CVPR 2017)；Splicing ViT Features for Semantic Appearance Transfer (CVPR 2022) §3.2；Learning Self-Similarity in Space and Time as Generalized Motion for Video Action Recognition (ICCV 2021)。
- 自相似性对正比例缩放与空间共享通道偏置在数值上近似不变，但不完全光照不变；真实域光照、视角和材质变化仍会改变局部关系。
- 直接对照 H seed 2025；单 seed 只判断方向、不宣称显著或跨域共同收益，不锁定方法。正式运行后同时比较两真实域 `E_q*`、`fail30`、`E_t*`、`E_pose*`、PCK 与 J6；辅助方向 loss 更低不能单独作为成功依据。HIL 为开发域；SHIRT 保持封存。

## 7. 拟执行命令（待用户确认，本轮不启动）

环境见 `08_Protocol/server-and-tensorboard.md` §1。建议 GPU 0：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-midgeom-structural.yaml
export EXP=zznet-S_baseline_v2_midgeom_structural_261225_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

`model_final` 三域全量测试（Protocol A、strict spnv3）一次一个域：

```bash
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV lightbox/labels/lightbox.csv
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV synthetic/labels/validation.csv
```

等待用户明确确认后才可启动训练或测试。
