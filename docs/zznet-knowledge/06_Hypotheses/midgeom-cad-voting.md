---
id: KB-06-019
title: MiDGeom-CADVoting：Block 8 空间投票粗关键点读出
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-27
updated: 2026-12-27
audience: [human, agent]
tags: [stage4, midgeom, cad-feedback, cad-voting, geometry, spatial-voting, implementation]
sources:
  - configs/active/zznet-S-midgeom-cad-voting.yaml
  - configs/active/zznet-S-midgeom-cad-feedback.yaml
  - src/nets/layers/cad_feedback.py
  - src/nets/loss/cad_feedback_loss.py
  - src/nets/backbones/vitpose.py
  - src/nets/build.py
  - src/tools/diagnostics/verify_midgeom_cad_voting.py
  - results/diagnostics/midgeom_cad_voting_verify/summary.json
related:
  - 06_Hypotheses/midgeom-cad-feedback.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# MiDGeom-CADVoting：Block 8 空间投票粗关键点读出

## 0. 状态与结论先行

- **仅交付实现、配置与无数据工程自检**。未启动训练、正式测试、真实数据 Probe、子集评估或单 epoch 试跑；未改 `README.md`，未写入训练/测试数字；未进入 Stage 5，未锁定方法。
- 直接 parent：完整 **MiDGeom-CADFeedback**（`configs/active/zznet-S-midgeom-cad-feedback.yaml`，seed 2025 `zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025`：LB `E_q*` 2.900746° / `E_t*` 0.01792 / `E_pose*` 0.06854 / fail30 61；SL 3.113557° / 0.01881 / 0.07315 / 19；SY 0.610896° / 0.00402 / 0.01468 / fail30 5）。唯一结构改动：把粗坐标 q 的全连接回归替换为从 Z 出发的二维关键点空间投票；网络其余部分、CAD 留一重建、Gaussian discrepancy、零初始化注入与全部损失保持不变。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_cad_voting_261227_seed2025`。已检查 checkpoints / logs / experiments / results tables / tensorboard 路径均无同名项；训练拟用 GPU 1、seed 2025、30 epochs。
- 工程自检：`src/tools/diagnostics/verify_midgeom_cad_voting.py` **18/18 通过**（`results/diagnostics/midgeom_cad_voting_verify/summary.json`，`cuda:0`，含 BF16）。
- 实测 Params：训练 **23,950,266** / 推理 **22,747,278**（新增 CAD 反馈与投票 **22,275**；训练专用 MiDGeom-H 辅助头 1,202,988 仍在训练存在、推理剥离）。推理 FLOPs **48,097,706,726**（相对 H 48,070,150,144 增加 27,556,582）。latency、训练耗时、训练峰值显存 `missing`。
- 不叠加 CADDecoupled：`CAD_FEEDBACK.DECOUPLE_READOUT` 强制 `False`，配置校验显式拒绝 `READOUT='voting'` 与 `DECOUPLE_READOUT=True` 组合；保留原始梯度路径。

## 1. 研究假设与定位

> CADFeedback 的粗坐标 q 由 `AvgPool2d(4,4)` 后单个 `Linear(1568,25)` 全连接回归产生，空间位置信息在池化与全连接中混合。若把 q 改为在 28×28 token 网格上的空间 softmax 投票（每点位置直接预测 score 与无界 2D offset），使粗坐标读出具有显式空间对应与稀疏峰敏感性，CAD 留一几何反馈的 q/q_geo/discrepancy 是否更可靠，从而改善跨域关键点定位与 tail fail30，需正式训练后比较。

- Setting / inference contract：Protocol A（GT RoI ×1.2）、448×448、11 点、112×112 热图、UDP/DARK、plain EPnP、单模型单次前向；不改变评测协议。
- Reference mechanisms（仅定位，不宣称首次提出）：spatial voting / soft-argmax keypoint heads、TokenPose (ICCV 2021)、ViT-Pose heatmap regression；本实验仅作为 CADFeedback 内部粗坐标读出替换。
- Competing mechanisms：参数量略降（55,737→22,275）、读出支路优化动态、深度支路共享 Z、反馈注入本身。无训练结果前不能归因。

## 2. 不变的 MiDGeom-CADFeedback 配方

完整复制 MiDGeom-CADFeedback 作为 parent，保留以下全部项；**不从 CADFeedback 或 H 权重续训**，从相同原始 DeiT III 预训练权重独立训练：

- DeiT III ViT-S/16（IN-22K→IN-1K pretrained）、448×448 输入、12 Blocks、384 channels、28×28 patch grid。
- 原始 ViTPose Heatmap Head（两层 k4 stride2 deconv、11×112×112、Gaussian Heatmap MSE 空间求和）。
- H 的 12 层独立投影拼接：每层无仿射 LayerNorm + 384→32 1×1 Conv + GELU，共享 44 通道 `GeomDirectionHead`，camera 方向、`gaussian_target`、`L_geo = 0.5*(L_pos + L_dir)`。
- D2-B 全增强、noflip + shift、Synthetic-only、seed 2025、30 epochs、batch 32、AdamW + cosine + warmup、BF16、`AUTO_RESUME False`。
- 完整 CAD 反馈：Block 8（index 7）后单次插入，CLS 绕过，F8 预注入输出供 H 第 8 层辅助投影；固定 FP64 CAD 留一矩阵 W/Xn/mu/rho；`q_geo = (W @ (s * q)) / s`；`D = G(q_geo) - G(q)`（σ=1.5 token）；零初始化 `Conv1×1(11→384)` 注入 `F8_new = F8 + W_inj(D)` 后送入 Blocks 9–12。
- 不引入 Pair Head、RANSAC、额外解算器、TTA、ensemble、distillation、CADDecoupled 或其他历史实验组件。
- 推理输出路径不变；CAD 反馈与投票模块保留在推理路径中并计入 Params/FLOPs/latency。

## 3. 唯一结构改动：Z 上的空间投票与深度双路

Block 8 原始特征提取保持不变：

`F8 [B,384,28,28] → LayerNorm2d(384, affine=False) → Conv1×1(384→32, bias=False) → GELU → Z [B,32,28,28]`

从 Z 分出两条预测路径：

**(一) 二维关键点空间投票**

- `Conv1×1(32→33, bias=False)`；每个关键点 i 对应三个连续通道：`score_i, offset_x_i, offset_y_i`（通道顺序 `[3i, 3i+1, 3i+2]`）。
- 对每个关键点在全部 784 个空间位置上执行 Softmax：`w_i(p) = Softmax_p(score_i(p))`。
- 每个位置预测候选坐标：`v_i(p) = p + offset_i(p)`；offset 为无界线性输出，不裁剪、不反射，允许出框预测。
- 最终粗坐标：`q_i = Σ_p w_i(p) * v_i(p)`，SP32，坐标单位为 token，网格范围 `[-13.5, 13.5]`，输出 `q [B,11,2]`（x 为列方向、y 为行方向，与 q_gt / Gaussian 约定一致）。
- 不添加逐位置 Offset Loss、置信度监督、分割监督、额外门控、投票热图融合或额外坐标修正。

**(二) 相对深度预测**

- `Z → AvgPool2d(4,4) → Flatten(1568) → Linear(1568,3) → depth_direction_from_readout`。
- 保持原深度分支初始化一致：parent `Linear(1568,25)` 中深度向量对应权重行 `22:25`；新 `Linear(1568,3)` 在同一局部生成器序列下逐位取得相同权重，bias=0。共享 conv 384→32 初始化与 parent 逐位一致；新 vote conv 32→33 使用同风格 Xavier uniform（无 bias）。

初始化与构造使用保存/恢复全局 RNG + 局部 Generator；自检确认同 seed 下 H/parent/new 共享 key 权重逐位一致、depth 权重等于 parent `fc.weight[22:25]`、构建后 CPU RNG 状态一致。

## 4. 损失、梯度与日志

保留 parent 全部损失与日志，不添加新监督项：

- `L_main`（原始 Gaussian Heatmap MSE，空间求和）、`L_geo = 0.5*(L_pos + L_dir)`（LOSS_FACTORS 0.1）。
- `L_coord = SmoothL1(q, q_gt, beta=1.0, reduction='mean')`；`L_depth = SmoothL1(14*g, 14*g_gt, beta=1.0, reduction='mean')`；`L_read = L_coord + L_depth`（0.1）。
- `L_total = L_main + 0.1*L_geo + 0.1*L_read`，新增 loss 计算在 autocast 关闭的 FP32 下执行。
- 保留原始梯度路径：训练与推理都使用预测 `q`/`g`，不 detach `q`、`g`、`q_geo`、`D`；不启用 CADDecoupled 的 `R(F8.detach())` 监督路径。
- TensorBoard 日志沿用 parent 7 项（`cad_coord_loss`、`cad_depth_loss`、`cad_read_weighted`、`cad_discrepancy_rms`、`cad_injection_rms`、`cad_feature_rms`、`cad_min_relative_depth`）。

## 5. 配置差异

`configs/active/zznet-S-midgeom-cad-voting.yaml` 相对 parent `configs/active/zznet-S-midgeom-cad-feedback.yaml` 的有效配置差异仅：

| 字段 | CADFeedback | MiDGeom-CADVoting |
| --- | --- | --- |
| `EXP_NAME` | `zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025` | `zznet-S_baseline_v2_midgeom_cad_voting_261227_seed2025` |
| `CAD_FEEDBACK.READOUT` | `'fc'`（默认） | `'voting'` |

新增 `CAD_FEEDBACK.READOUT` 默认 `'fc'`，合法值 `'fc'` / `'voting'`；校验要求非 `'fc'` 时 `ENABLE True`，并拒绝与 `DECOUPLE_READOUT True` 叠加；其余 parent 校验（`MODE=research`、H 布局、无 Pair/Detail/RotationProjection/GRAD_PROJECTION/consistency/distillation、严格 spnv3 与 plain EPnP）全部沿用。

## 6. 无数据工程自检摘要

脚本：`src/tools/diagnostics/verify_midgeom_cad_voting.py`；结果 **18/18 通过**；只用人工张量、随机刚体姿态和仓库 CAD，不读 SPEED+ 文件。

| 项 | 结果 |
| --- | --- |
| 0 配置 diff vs CADFeedback | 仅 `EXP_NAME` 与 `CAD_FEEDBACK.READOUT`；ENABLE True、DECOUPLE False、seed 2025、30 epochs |
| 1 非法/叠加校验 | 非法 READOUT、无 ENABLE 的 voting、voting+CADDecoupled、非 H 布局均拒绝 |
| 2 CAD 留一矩阵 | `max|W@C-C|=3.803e-15`，diag=0，行和 1，FP64 buffers |
| 3 同 seed 初始化 | 共享权重逐位一致；conv384→32 一致；`depth_fc.weight == parent fc.weight[22:25]`、bias=0；vote conv 32→33 Xavier（bound 0.30382）无 bias；无 `fc`；构造 RNG 一致 |
| 4 投票数值参考 | 与独立 FP64 逐位置 784 Softmax 参考 max q err `1.36e-07` |
| 5 投票语义/梯度 | 常 score+常 offset → q=(1.25,-2.5)；单峰 (row=3,col=5) → q=(-8.5,-10.5)；offset_x 只改 q_x、offset_y 只改 q_y；offset=±100 出框未被裁剪；score/offset 梯度有限非零且 Σ_p dscore≈3.9e-07 |
| 6 Block 8 与深度支路 | Z `[2,32,28,28]` 与 parent max err `0.0`；g 与 parent max diff `0.0`；q 与 parent 不同 |
| 7 零初始化注入 | 与 H 及 CADFeedback 共享权重 eval 热图 max abs `0.0` |
| 8 12 层捕获/注入边界/CAD aux | 零注入 13 特征逐位等于 H；非零注入 Block 1–8 相同、Block 9–12 改变；边界误差 `0.0`；单次 readout（feedback/vote 各 1 次）；q/q_geo/discrepancy/injection/relative_depth 形状与有限性通过，no q_loss/g_loss |
| 9 隔离梯度路径 | vote→q 梯度非零、depth_fc→q 无梯度；depth_fc→g 梯度非零、vote→g 无梯度 |
| 10 损失组合与无额外项 | `total=4595.225098 == L_main + 0.1*L_geo + 0.1*L_read`；cad_* keys 恰为 parent 7 项，无 offset/confidence/seg/gate 项 |
| 11 全损失反传 | vote/depth/conv/inject 与 Block 1/8 有限非零梯度，全模型梯度有限 |
| 12 BF16 autocast | B=1/B=2 loss、全部梯度有限；vote/depth 梯度非零；q/g 保持 FP32 |
| 13 eval 无 GT | 单热图 `[1,11,112,112]`；feedback/vote 各调用 2 次（零/非零注入）；非零注入改变输出 |
| 14 checkpoint 严格重载 | `max_abs=0.0`；vote/depth keys 存在、无 `fc` keys；FP64 buffers 保留 |
| 15 strip_training_only_heads | 保留 voting CAD feedback；删除 geom_dir 头；推理 Params `22,747,278`，training-only `0` |
| 16 Params / FLOPs | 训练 `23,950,266` / 推理 `22,747,278` / CAD `22,275`；推理 FLOPs `48,097,706,726`（H `48,070,150,144`，+`27,556,582`） |
| 17 历史配置兼容 | baseline/B/H/CADFeedback/CADReadout/Pair-R 均保持 READOUT=`fc`、DECOUPLE=False |

## 7. 参数与 FLOPs 细节

- 理论新增参数：`384*32`（readout 1×1 Conv 12,288）+ `32*33`（vote 1×1 Conv 1,056）+ `1568*3 + 3`（depth Linear 4,707）+ `11*384`（W_inj 4,224）= **22,275**。训练参数 = H 训练参数 23,927,991 + 22,275 = **23,950,266**；推理参数 = H 推理参数 22,725,003 + 22,275 = **22,747,278**。实测与理论一致。
- 推理 FLOPs（`FlopCounterMode`，一次 448 frame batch 1）：实测 `48,097,706,726`，H `48,070,150,144`，差值 `27,556,582`。解析 conv/linear MAC×2 为 `19,267,584 + 1,655,808 + 9,408 + 6,623,232 = 27,556,032`；实测多 `550` 为投票/逐元素项。AvgPool2d、GELU、LayerNorm2d、Gaussian exp 与部分逐元素运算未被 FLOPs 工具完整计入；latency 需正式测试 `TEST.REPORT_COST True` 实测。
- 训练峰值显存 `missing`，需正式训练观察。

## 8. 风险与边界

- 粗坐标读出从全局全连接换成空间 softmax 投票后，初值与优化动态改变；若投票塌缩到少数位置或 offset 漂移，可能影响 q 与 CAD discrepancy；无训练结果前不能判断。
- 参数量较 parent 略降（55,737→22,275），若出现差异，不能单独归因于“空间投票”而不排除容量/初始化动态影响；同 seed 单臂探索仅判方向。
- 单 seed 探索只判断方向；不宣称显著或跨域共同收益，不锁定方法。HIL 为开发域；SHIRT 保持封存。
- 固定 CAD 矩阵来自 Tango 11 点；换目标/点集必须重新构造并单列实验。

## 9. 拟执行命令（待用户确认后启动）

环境见 `08_Protocol/server-and-tensorboard.md` §1。GPU 1、seed 2025、30 epochs：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-midgeom-cad-voting.yaml
export EXP=zznet-S_baseline_v2_midgeom_cad_voting_261227_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

`model_final` 三域全量测试（Protocol A、strict spnv3；加 `TEST.REPORT_COST True` 记录 latency）：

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
