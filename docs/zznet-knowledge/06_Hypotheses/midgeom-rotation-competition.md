---
id: KB-06-022
title: MiDGeom-RotationCompetition：图像方向竞争与主头通道调制
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-27
updated: 2026-12-27
audience: [human, agent]
tags: [stage4, midgeom-rotation-competition, heatmap-head, rotation-discrimination, implementation]
sources:
  - configs/active/zznet-S-midgeom-rotation-competition.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - src/nets/heads/vitpose_rotation_competition.py
  - src/tools/diagnostics/verify_midgeom_rotation_competition.py
  - results/diagnostics/midgeom_rotation_competition_verify/summary.json
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 06_Hypotheses/midgeom-rotation-projection.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# MiDGeom-RotationCompetition：图像方向竞争与主头通道调制

## 0. 状态与结论先行

- **仅交付实现、配置、无数据自检与实验方案**。未启动训练、测试、Probe 或单 epoch；未改 `README.md`，未覆盖历史实验/权重，未登记实验结果，未锁定方法或推进阶段。
- 直接对照：MiDGeom-H seed 2025 `zznet-S_baseline_v2_midgeom_h_261220_seed2025`（LB `E_q*` 2.739549° / `E_t*` 0.01530 / `E_pose*` 0.06312 / fail30 50；SL 3.261023° / 0.01791 / 0.07482 / 19；SY 0.596417° / fail30 5）。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_rotation_competition_261227_seed2025`。当前无同名实验/权重目录；计划 GPU 1。
- 工程自检：`src/tools/diagnostics/verify_midgeom_rotation_competition.py` **27/27** 通过（`results/diagnostics/midgeom_rotation_competition_verify/summary.json`，`cuda:0` = 物理 GPU1，含 FP32 与 BF16 autocast）。
- 实测 Params：训练 23,932,608 / 推理 22,729,620（训练专用 1,202,988 不变；新增 4,617）；实测推理 FLOPs 48,070,159,360（较 H +9,216；`FlopCounterMode` 口径，不含未计入的逐元素调制开销）。Latency 中位数 / P95、峰值显存：`missing`。

## 1. 研究假设

> 几何上自洽的错误姿态可能仍有较小重投影残差。让网络从单张图像学习正确姿态相对一组大角度替代姿态的优势，再用同一份图像证据调制热图特征，检验是否减少多点同时错位和严重旋转错误。该实验不直接检测实际 EPnP 输出的对错。

- Setting / inference contract：Protocol A，GT RoI ×1.2，448 输入，11 点热图，UDP/DARK，plain EPnP，单模型单次前向；推理保留 `orient` 与 `gate`（计入成本）。
- Failure mode / measurable signature：两真实域 `E_q*` / `E_pose*` / `fail30` 与逐帧救援/新增、J6；训练期 `rotation_ce`、`rotation_top1`、`rotation_gamma_abs` 只作候选判别监控，**CE 或 top-1 改善只支持候选判别任务**，不直接证明 EPnP 输出正确。
- Intervention：只改主 Heatmap Head。读取 `features[0]`（最终 LayerNorm、去 CLS 的 `[B,384,28,28]`），全局平均池化 `x[384]` → `orient(384→9)` → 有界 `A` → `gate(9→128)` → `gamma=tanh(...)` → 在第二次激活后、最终 1×1 卷积前对 128 通道做 `z*(1+gamma)` 乘性调制；无空间偏移、无第二热图。
- Competing mechanisms：新增 4,617 参数/容量、辅助 CE 的正则或优化动态、候选集合仅覆盖部分大角度混淆（不是目标真实对称群）；无训练结果前不能归因。与 CrossMatch 互斥，二者同时开启被配置校验拒绝。

## 2. 固定 MiDGeom-H 配方（不变）

- DeiT III ViT-S/16（IN-22K→IN-1K），448²，D2-B（noflip + shift + 原表面局部曝光增强），Synthetic-only，seed 2025，30 epochs，batch 32，AdamW + cosine + warmup，BF16，`AUTO_RESUME False`。
- H 的 12 层独立投影拼接、44 通道 `geom_dir`、camera 方向、`gaussian_target`、`L_geo=0.5*(L_pos+L_dir)`、`NAMES/LOSS_HEADS=['heatmap','geom_dir']`、`LOSS_FACTORS=[1.0,0.1]` 全部保留。
- 不增加其他辅助分支、新增强、蒸馏、一致性、TTA/ensemble、RANSAC 或拒识；不加载 H 训练结果，从相同原始预训练权重独立训练。

## 3. 实现

- `src/nets/heads/vitpose.py`：`decode_features(features)` 返回两次反卷积/归一化/激活后的 `z=[B,128,112,112]`；`decode` 继续调用 `self.head(z)`；原层名、初始化和参数键不变（与同工作树的 CrossMatch 共用该提取）。
- `src/nets/heads/vitpose_rotation_competition.py`：`ViTPoseRotationCompetitionHead`；父类初始化后，在 `torch.random.fork_rng(devices=[])` 内用局部 `torch.random.default_generator.manual_seed(seed)` 在 CPU 创建 `orient=Linear(384,9,bias=True)`（PyTorch 默认非零权重、零偏置）与 `gate=Linear(9,128,bias=False)`（全部置零），`rotations` 为 `persistent=False` buffer；`decode` 与 `forward` 共用 `_forward_modulated` 单次路径，无实例图缓存。
- `rotation_set()`：24 个行列各一个 ±1、行列式 +1 的矩阵，单位阵固定第 0 项；`competition`：`R=rotationmatrix.T`，`Q_k=R S_k`（右乘），`logits=trace(Aᵀ Q_k)/(3τ)`，固定标签 0，无类别偏置/可学习分类器；`A` 不做 SVD，不作为求解器输出。
- 主头返回 `L_main + 0.05 * L_comp`（权重来自配置一次）与日志：`hmap`（原始 MSE）、`rotation_ce`、`rotation_weighted`、`rotation_top1`、`rotation_gamma_abs`，仅 detach 标量。`L_total = L_main + 0.1*L_geo + 0.05*L_comp`。
- `src/nets/build.py`：仅开启本开关的模型实例去重追加实例级 `head_target_keys += ('rotationmatrix',)`；全局 `_RESEARCH_TARGETS`、数据集、采样器与增强代码不变；训练缺 `rotationmatrix` 明确 `KeyError`，推理无需标签。
- TensorBoard：`TB_KEY_TAGS` 与 `export_tensorboard.py::KEY_TAGS` 同步新增 `train/rotation_ce`、`train/rotation_weighted`、`train/rotation_top1`、`train/rotation_gamma_abs`，并加入导出解析与映射。

## 4. 配置隔离

默认 `ROTATION_COMPETITION.ENABLE=False`、`TEMPERATURE=0.15`、`WEIGHT=0.05`；温度和权重必须有限且为正。开启仅允许 `MODE=research` + MiDGeom-H 布局（12 层独立投影、camera、`gaussian_target`）+ 原 ViTPose 主头 + MSE + 原 448²/UDP/11 点/GT RoI/plain EPnP 协议；拒绝 Pair 系列、Detail、RotationProjection、CADFeedback/CADReadout、Consistency、Distillation、FourierMix、GRAD_PROJECTION、STRUCTURAL_DIRECTION、CrossMatch、probe/ensemble/ODR 等叠加。

## 5. 无数据自检摘要（27/27）

| 项 | 实测 |
| --- | --- |
| 24 矩阵唯一/正交/行列式 +1；角度计数 0°/90°/120°/180° | 正交误差 `0.0`；`[1, 6, 8, 9]` |
| 有序 logits vs 逐项 `trace(Aᵀ R S_k)/(3τ)` | max err `0.0`；错误左乘差 `26.69` |
| 零 A CE = ln 24 | `3.17805386` vs `3.17805383` |
| `A=R` 第 0 项唯一最高 | logit `6.6667` vs 其他 max `2.2222` |
| `||A||_F` 上界 | 正常 `0.0593`；大输入 `1.732043 < √3` |
| 同 seed H 共享参数/后续 RNG | 共享逐位相等，3 个新键，RNG 相等 |
| 开关关闭复现 H / 零 gate 与 H 热图 | max diff `0.0` / `0.0` |
| FP32 梯度：主 MSE→gate 非零 / →orient 零；CE→orient 非零 | gate `9.06e-3`，orient `0`；CE orient `2.62e-2` |
| BF16 autocast 梯度路径 | 同上隔离成立，有限 |
| 人工非零 gate 改热图 | hm max diff `7.79e-4`；仅换 GT 旋转 CE `3.1359→3.1825`，热图 diff `0` |
| 推理调用 | CE 调用 0；每头每前向解码 1 次；无实例图缓存 |
| 严格重载 / strip 保留两层 | reload/strip max diff `0.0`；部署 Params 22,729,620 |
| 实测 Params / FLOPs | 训练 23,932,608（H+4,617）/ 推理 22,729,620（H+4,617）；FLOPs 48,070,159,360（+9,216） |

Latency / 训练耗时 / 峰值显存：`missing`（本轮不测）。

## 6. 拟执行命令（待用户确认，本轮未执行）

环境见 `08_Protocol/server-and-tensorboard.md` §1。计划 GPU 1：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-midgeom-rotation-competition.yaml
export EXP=zznet-S_baseline_v2_midgeom_rotation_competition_261227_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

三域全量测试（`model_final.pth.tar`，Protocol A、strict spnv3；`TEST.REPORT_COST True` 用于延迟/显存记录；未执行）：

```bash
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV lightbox/labels/lightbox.csv TEST.REPORT_COST True
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv TEST.REPORT_COST True
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV synthetic/labels/validation.csv TEST.REPORT_COST True
```

## 7. 后续判读与风险

- CE 或训练 top-1 改善只能支持候选判别任务，不直接说明 EPnP 输出正确；即使 `fail30` 下降，也不能断言已识别所有几何自洽的错误姿态。
- 候选集合为固定离散替代姿态，覆盖部分大角度混淆，不是真实对称群；A 的 3×3 偏好不是求解器旋转输出。
- 单 seed 探索；不按 HIL 选轮次/调参/改协议；结果按分域变化与退化报告，不用两域均值掩盖权衡。
