---
id: KB-06-020
title: MiDGeom-CADReadout：独立的 Block 8 CAD 几何读出辅助头
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-26
updated: 2026-12-26
audience: [human, agent]
tags: [stage4, midgeom, cad-readout, geometry, auxiliary-head, implementation]
sources:
  - configs/active/zznet-S-midgeom-cad-readout.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - configs/active/zznet-S-midgeom-cad-feedback.yaml
  - src/nets/heads/cad_readout.py
  - src/nets/layers/cad_feedback.py
  - src/nets/loss/cad_feedback_loss.py
  - src/nets/build.py
  - src/tools/diagnostics/verify_midgeom_cad_readout.py
  - results/diagnostics/midgeom_cad_readout_verify/summary.json
related:
  - 06_Hypotheses/midgeom-cad-feedback.md
  - 06_Hypotheses/middle-geometry-supervision.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# MiDGeom-CADReadout：独立的 Block 8 CAD 几何读出辅助头

## 0. 状态与结论先行

- **仅交付实现、配置与无数据工程自检**。未启动训练、正式测试、真实数据 Probe、子集评估或单 epoch 试跑；未改 `README.md`，未写入训练/测试数字；未进入 Stage 5，未锁定方法。
- 研究问题：把 CADFeedback 的 Block 8 几何读出从“反馈注入”拆成**独立的 training-only auxiliary head**，只保留联合读出监督，检验它对主任务定位的独立价值。
- 直接对照（均为同 seed 2025，`model_final.pth.tar`，Protocol A + strict spnv3）：
  - MiDGeom-H `zznet-S_baseline_v2_midgeom_h_261220_seed2025`：LB `E_q*` 2.739549° / `E_t*` 0.01530 / `E_pose*` 0.06312 / fail30 50；SL 3.261023° / 0.01791 / 0.07482 / 19；SY 0.596417° / 0.00393 / 0.01434 / fail30 5。
  - MiDGeom-CADFeedback `zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025`：LB 2.900746° / 0.01792 / 0.06854 / fail30 61；SL 3.113557° / 0.01881 / 0.07315 / 19；SY 0.610896° / 0.00402 / 0.01468 / fail30 5。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_cad_readout_261226_seed2025`。已检查 checkpoints / logs / experiments / results tables / tensorboard 无同名项；建议 GPU 0。
- 工程自检：`src/tools/diagnostics/verify_midgeom_cad_readout.py` **16/16 通过**（`results/diagnostics/midgeom_cad_readout_verify/summary.json`，`cuda:0`，含 BF16）。复用的 CADFeedback 自检仍 **22/22 通过**。
- 实测 Params：训练 **23,979,504** / 推理 **22,725,003**（训练专用总 1,254,501 = H geom_dir 1,202,988 + readout 51,513；推理与 H 完全相同）。推理 FLOPs **48,070,150,144**（与 H 相同）。latency、训练耗时、训练峰值显存 `missing`。

## 1. 研究假设与定位

> CADFeedback 将读出预测的 q/g 经固定 CAD 留一几何关系重建后，把差异注入 Block 9–12；该臂同时改变“读出监督”和“推理前向路径”。若收益主要来自读出监督对 Block 8 表征的约束，则移除几何重建、差异热图与反馈注入、只保留独立训练辅助头，仍应相对于 H 改善；若只在保留反馈注入时有效，则该臂接近 H。

- Setting / inference contract：Protocol A（GT RoI ×1.2）、448×448、11 点、112×112 热图、UDP/DARK、plain EPnP、单模型单次前向；不改变评测协议。
- 本实验的新组合候选：Block 8 原始输出上的独立 CAD 几何读出监督，联合 H 的全层 3D 方向监督。
- Competing mechanisms：额外训练参数/容量、多任务正则、H 的 `geom_dir` 已覆盖部分几何信息、Block 8 读出仅作为浅层辅助梯度。无训练结果前不能归因。
- 与 CADFeedback 的区别：**无**几何重建、**无**差异热图、**无**反馈注入、**不改动** Block 9–12 输入；读出头在推理时被移除，不增加推理成本。

## 2. 不变的 MiDGeom-H 配方

完整复制 MiDGeom-H 作为 parent，保留以下全部项；**不从 H 权重续训**，从相同原始 DeiT III 预训练权重独立训练：

- DeiT III ViT-S/16（IN-22K→IN-1K pretrained）、448×448 输入、12 Blocks、384 channels、28×28 patch grid。
- 原始 ViTPose Heatmap Head（两层 k4 stride2 deconv、11×112×112、Gaussian Heatmap MSE 空间求和）。
- H 的 12 层独立投影拼接：每层无仿射 LayerNorm + 384→32 1×1 Conv + GELU，共享 44 通道 `GeomDirectionHead`，camera 方向、`gaussian_target`、`L_geo = 0.5*(L_pos + L_dir)`。
- D2-B 全增强、noflip + shift、Synthetic-only、seed 2025、30 epochs、batch 32、AdamW + cosine + warmup、BF16、`AUTO_RESUME False`。
- 不引入 Pair Head、RANSAC、额外解算器、TTA、ensemble、distillation 或其他历史实验组件。

## 3. 独立读出头设计与复用

新增注册头 `cad_readout`（`src/nets/heads/cad_readout.py`，`training_only=True`），读取 H 已捕获的 Block 8（0-based index 7）原始直接输出，CLS 已去除，`F8 [B,384,28,28]`：

- `CadGeometryReadout`（`src/nets/layers/cad_feedback.py`）为 CADFeedback 与 CADReadout 共享的读出模块：`LayerNorm2d(384, affine=False)` → `Conv2d(384,32,1,bias=False)`（Xavier uniform）→ `GELU` → `AvgPool2d(4,4)` → `Flatten(1568)` → `Linear(1568,25,bias=True)`（std=0.01，bias=0）。
- 输出 `q = out[:, :22].reshape(B,11,2)` 与 `v = out[:, 22:25]`，`g = depth_direction_from_readout(v)`（`a = v/14`，`g = a / sqrt(1 + ||a||²/0.8²)`，`||g|| < 0.8`）；q 不受 sigmoid 限制。
- 完全复用 CADFeedback 坐标定义：`q_gt = (keypoints * 448 - 223.5) / 16`，无 clamp/反射/UDP 往返；深度目标沿用 `R = rotationmatrix.T`、`Z_center = (R @ mu + t)_z`、`g_gt = rho * R[2,:] / Z_center`。
- 初始化完全复用原读出模块的独立局部 Generator（`(seed * 1000003 + 0x0CADF) & 0x7fffffff`）与保存/恢复全局 RNG；自检确认同 seed 下与 CADFeedback 的 conv/fc 权重逐位一致，且共享 H 权重与构造后 RNG 状态逐位一致。
- 仅注册 persistent FP64 `mu`/`rho` buffer 供目标计算；**不创建** `W`/`Xn` 重建矩阵，**不创建** injection 层，不计算 `q_geo`、高斯差异或反馈。
- 作为独立 head 加入 `MODEL.HEAD.NAMES/LOSS_HEADS`；数据集适配器复用已有 `keypoints` / `rotationmatrix` / `translation` 目标，无新字段、不读原始数据。
- 推理路径：两个辅助头（`geom_dir`、`cad_readout`）均标记 `training_only`，eval 跳过；`strip_training_only_heads` 后仅剩 `heatmap`，结构与 H 推理一致，共享权重同输入输出与 H 逐位一致。

## 4. 损失函数与日志

- `L_main`：原始 Gaussian Heatmap MSE（空间求和，不改逐像素 mean）。
- `L_geo = 0.5*(L_pos + L_dir)`：H 原样，`MODEL.HEAD.LOSS_FACTORS[geom_dir] = 0.1`。
- `L_read = L_coord + L_depth`：直接实例化 `LossCadReadout`（`src/nets/loss/cad_feedback_loss.py`）：
  - `L_coord = SmoothL1(q, q_gt, beta=1.0, reduction='mean')`
  - `L_depth = SmoothL1(14*g, 14*g_gt, beta=1.0, reduction='mean')`
  - 读出头 `MODEL.HEAD.LOSS_FACTORS[cad_readout] = 0.1`。
- `L_total = L_main + 0.1*L_geo + 0.1*L_read`；新增损失只加权一次，计算在 autocast 关闭的 FP32 下执行。
- 新增/复用 TensorBoard scalar（detached）：`train/cad_readout`（raw `L_read`）、`train/cad_coord_loss`、`train/cad_depth_loss`、`train/cad_read_weighted`（0.1-weighted `L_read`）。`TB_KEY_TAGS` 与 `tools/export_tensorboard.py:KEY_TAGS` 已同步（163 项，逐项一致）。

## 5. 配置差异

`configs/active/zznet-S-midgeom-cad-readout.yaml` 相对 `configs/active/zznet-S-midgeom-h.yaml` 仅：

| 字段 | H | MiDGeom-CADReadout |
| --- | --- | --- |
| `EXP_NAME` | `zznet-S_baseline_v2_midgeom_h_261220_seed2025` | `zznet-S_baseline_v2_midgeom_cad_readout_261226_seed2025` |
| `MODEL.HEAD.NAMES` / `LOSS_HEADS` | `['heatmap', 'geom_dir']` | `['heatmap', 'geom_dir', 'cad_readout']` |
| `MODEL.HEAD.LOSS_FACTORS` / `LOSS_NUMS` | `[1.0, 0.1]` / `[1, 1]` | `[1.0, 0.1, 0.1]` / `[1, 1, 1]` |
| `CAD_READOUT.ENABLE` | `False` | `True` |

新增 `CAD_READOUT.ENABLE` 默认 False；config 校验锁定 `MODE=research` + H 布局（multi_layer_projection、BLOCK_INDICES [0..11]、camera、gaussian_target、三头列表与 `[1.0,0.1,0.1]` 权重），并拒绝与 CADFeedback、Pair 系列、RotationProjection、Detail、GRAD_PROJECTION、STRUCTURAL_DIRECTION、consistency、distillation 叠加；关闭开关时若出现 `cad_readout` 头也报错。

## 6. 无数据工程自检摘要

脚本：`src/tools/diagnostics/verify_midgeom_cad_readout.py`；结果 **16/16 通过**；只用人工张量、随机刚体姿态和仓库 CAD，不读 SPEED+ 文件。

| 项 | 结果 |
| --- | --- |
| 0 配置 diff vs H | 仅 `EXP_NAME`、`CAD_READOUT.ENABLE` 与 `cad_readout` 头列表字段 |
| 1 CAD 归一化统计 | `mu=[0.027727,0.043309,0.186373]`，`rho=0.726207`，FP64，与 CADFeedback 一致 |
| 2 同 seed 初始化 | 共享 H 权重逐位一致；readout conv/fc 与 CADFeedback 逐位一致；mu/rho 一致；构造 RNG 状态一致；无 W/Xn/inject |
| 3 坐标/深度目标 | 与 CADFeedback `compute_cad_targets` 一致；`max||g_gt||=0.2843 < 0.8`；`min_z>0` |
| 4 读出前向 | 同权重同 F8 下 q/g 与 CADFeedback 读出 `max diff = 0.0`；形状 `[2,11,2]`/`[2,3]`、FP32、有限、`||g||<0.8` |
| 5 读出损失 | 与 `LossCadReadout` 参考一致；`L_read = L_coord+L_depth`（7.279407） |
| 6 Block 8 输入与块路径 | features 13 个；12 层直接输出与 H 逐位一致（最大差 0.0）；Block 8 与 hook 捕获一致；Blocks 9–12 输入路径未变 |
| 7 总损失组成 | `L_total = L_main + 0.1*L_geo + 0.1*L_read`（4594.704590）；日志字段齐全 |
| 8 梯度路径 | 总损失梯度有限；readout conv/fc/bias 与 Block 8 梯度非零 |
| 9 独立 `L_read` 反传 | 只到 readout 头与 Block 8（含更早层）；Block 9 及之后无梯度 |
| 10 BF16 autocast | B=1/B=2 前向反向 loss/全部梯度有限；读出输出保持 FP32 |
| 11 推理路径 | 辅助头调用 0 次；返回单热图 `[1,11,112,112]`；与同权重 H 输出差 0.0 |
| 12 strip 训练专用头 | 删除 geom_dir + cad_readout；推理 Params `22,725,003`，training-only `0`，strip 前后输出一致 |
| 13 checkpoint 严格重载 | `max_abs=0.0`；readout 权重与 FP64 mu/rho 保存/加载 |
| 14 Params / FLOPs | 训练 `23,979,504` / 推理 `22,725,003` / 训练专用 `1,254,501` / readout 头 `51,513`；FLOPs `48,070,150,144`（=H） |
| 15 历史兼容 | baseline / B / H / CADFeedback / Pair-R 配置仍可加载构建；CADFeedback 仍保留反馈分支；无 `cad_readout` 头 |

## 7. 参数与 FLOPs

- 新增读出头参数：`384*32`（1×1 Conv 12,288）+ `1568*25 + 25`（Linear 39,225）= **51,513**（训练专用，推理剥离；无 `11*384` 注入层）。
- 训练参数 = H 训练参数 23,927,991 + 51,513 = **23,979,504**；推理参数 = H 推理参数 **22,725,003**；推理 FLOPs 与 H 相同 **48,070,150,144**。latency 需正式测试实测。

## 8. 风险与边界

- 读出监督只作用于 Block 8 表征梯度，不直接改变前向推理；若收益存在，应归因于训练期表征正则/联合监督。
- 与 H 的 `geom_dir` 辅助监督可能信息重叠（H 已含全层方向与位置监督），独立增量可能小；不宣称自动优于 CADFeedback 或 H，需要同 seed 比较。
- 读出目标复用 raw crop keypoints 与 GT 姿态；不引入推理期依赖，不读取 HIL 标签/统计。
- 单 seed 探索只判断方向；不宣称显著或跨域共同收益，不锁定方法。HIL 为开发域；SHIRT 保持封存。

## 9. 拟执行命令与比较计划（待用户确认，本轮不启动）

环境见 `08_Protocol/server-and-tensorboard.md` §1。建议 GPU 0：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-midgeom-cad-readout.yaml
export EXP=zznet-S_baseline_v2_midgeom_cad_readout_261226_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

`model_final` 三域全量测试（Protocol A、strict spnv3；建议加 `TEST.REPORT_COST True` 记录 latency）：

```bash
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" TEST.REPORT_COST True \
  TEST.TEST_CSV lightbox/labels/lightbox.csv
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" TEST.REPORT_COST True \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" TEST.REPORT_COST True \
  TEST.TEST_CSV synthetic/labels/validation.csv
```

正式运行后与同 seed H 及同 seed CADFeedback 分别比较：主看两真实域 `E_q*` 与 `fail30`，同时报 `E_t*`、`E_pose*`、三域全套指标、J6/PCK 诊断，并判断联合读出监督在移除反馈注入后是否仍有独立价值。等待用户明确确认后才可启动训练或测试。
