---
id: KB-06-017
title: MiDGeom-CADFeedback：Backbone 内部 CAD 几何反馈
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-26
updated: 2026-12-26
audience: [human, agent]
tags: [stage4, midgeom, cad-feedback, geometry, block-intervention, implementation]
sources:
  - configs/active/zznet-S-midgeom-cad-feedback.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - src/nets/layers/cad_feedback.py
  - src/nets/loss/cad_feedback_loss.py
  - src/nets/backbones/vitpose.py
  - src/nets/build.py
  - src/tools/diagnostics/verify_midgeom_cad_feedback.py
  - results/diagnostics/midgeom_cad_feedback_verify/summary.json
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 06_Hypotheses/midgeom-rotation-projection.md
  - 06_Hypotheses/midgeom-structural.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# MiDGeom-CADFeedback：Backbone 内部 CAD 几何反馈

## 0. 状态与结论先行

- **仅交付实现、配置与无数据工程自检**。未启动训练、正式测试、真实数据 Probe、子集评估或单 epoch 试跑；未改 `README.md`，未写入训练/测试数字；未进入 Stage 5，未锁定方法。
- 直接对照：MiDGeom-H seed 2025 `zznet-S_baseline_v2_midgeom_h_261220_seed2025`（LB `E_q*` 2.739549° / `E_t*` 0.01530 / `E_pose*` 0.06312 / fail30 50；SL 3.261023° / 0.01791 / 0.07482 / 19；SY 0.596417° / fail30 5）。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025`。已检查 checkpoints / logs / experiments / results tables / tensorboard 路径均无同名项；建议 GPU 0。
- 工程自检：`src/tools/diagnostics/verify_midgeom_cad_feedback.py` **22/22 通过**（`results/diagnostics/midgeom_cad_feedback_verify/summary.json`，`cuda:0`，含 BF16）。
- 实测 Params：训练 **23,983,728** / 推理 **22,780,740**（新增 CAD 反馈 **55,737**；原有训练专用 MiDGeom-H 辅助头 1,202,988 仍在训练存在、推理剥离）。推理 FLOPs **48,096,119,910**（相对 H 48,070,150,144 增加 25,969,766）。latency、训练耗时、训练峰值显存 `missing`。
- 本方法只研究“推理阶段显式 CAD 几何反馈”的价值；不保证解决几何自洽整体错误姿态，不宣称自动消除 near-flip 或 symmetry failure；novelty 暂记 `insufficient-search`，不写 first/novel，不宣称首次提出。

## 1. 研究假设与定位

> 当前 MiDGeom-H 的几何监督主要通过反向传播影响 Backbone。若在 Backbone 内部对粗关键点定位与已知三维 CAD 留一几何关系进行显式比较，并把几何差异注入后续 Transformer Blocks，后续 Block 是否能识别局部关键点定位与整体几何结构的不一致并重新处理视觉证据，需正式训练后比较。

- Setting / inference contract：Protocol A（GT RoI ×1.2）、448×448、11 点、112×112 热图、UDP/DARK、plain EPnP、单模型单次前向；不改变评测协议。
- Reference mechanisms（仅定位，不宣称首次提出）：TokenPose (ICCV 2021)、ViT-Adapter (ICLR 2023)、CRT-6D (WACV 2023)、TALON (arXiv:2605.31217)、EPnP 的三维控制点与重心坐标表达。
- 本实验的新组合候选：固定 CAD 留一几何关系 + 相对深度修正 + Backbone 内部几何差异反馈。
- Competing mechanisms：额外参数/计算容量、零初始化注入训练动态、相对深度监督本身、多任务正则。无训练结果前不能归因。

## 2. 不变的 MiDGeom-H 配方

完整复制 MiDGeom-H 作为 parent，保留以下全部项；**不从 H 权重续训**，从相同原始 DeiT III 预训练权重独立训练：

- DeiT III ViT-S/16（IN-22K→IN-1K pretrained）、448×448 输入、12 Blocks、384 channels、28×28 patch grid。
- 原始 ViTPose Heatmap Head（两层 k4 stride2 deconv、11×112×112、Gaussian Heatmap MSE 空间求和）。
- H 的 12 层独立投影拼接：每层无仿射 LayerNorm + 384→32 1×1 Conv + GELU，共享 44 通道 `GeomDirectionHead`，camera 方向、`gaussian_target`、`L_geo = 0.5*(L_pos + L_dir)`。
- D2-B 全增强、noflip + shift、Synthetic-only、seed 2025、30 epochs、batch 32、AdamW + cosine + warmup、BF16、`AUTO_RESUME False`。
- 不引入 Pair Head、RANSAC、额外解算器、TTA、ensemble、distillation 或其他历史实验组件。
- 推理输出路径不变；CAD 反馈模块保留在推理路径中并计入 Params/FLOPs/latency。

## 3. CAD 几何矩阵与数学约定

使用仓库已有 Tango 11 个三维关键点（`src/utils/models/tangoPoints.mat`，复用 `load_tango_3d_keypoints`），初始化时仅在 CPU/FP64 构造一次并注册为不可训练 buffer：

- `X: [11,3]`；`mu = mean(X, axis=0)`；`rho = max_i ||X_i - mu||_2`；`Xn = (X - mu) / rho`。
- `C = concat(Xn, ones([11,1]), dim=1): [11,4]`。
- 对每个 `i`：`C_minus_i = delete(C, i)`；`w_i = C[i] @ pinv(C_minus_i)`（FP64）；填入 `W[i, j!=i]`；`W[i,i] = 0`。
- 自检确认：`rank(C)=4`、`max|W@C-C|=3.803e-15`、`diag(W)=0`、`sum(W,dim=1)=1`、`max|W|=0.5660847`、`rank(W-I)=7`。
- Buffers：`W`、`Xn`、`mu`、`rho` 均注册为 persistent、不可训练 buffer（FP64）。

Token 坐标与深度约定：

- `q_gt = (keypoints * 448 - 223.5) / 16`，直接使用原始连续 RoI 像素坐标；不经过 UDP 热图坐标、不做 argmax/取整/反射/裁剪。Token 网格中心 `x = arange(28) - 13.5`（列方向）、`y = arange(28) - 13.5`（行方向），Gaussian 张量 `[B,11,H,W]` 的 H 为 y、W 为 x。
- `R = rotationmatrix.transpose(-1,-2)`；`X_cam = R @ X + t`；`Z_center = (R @ mu + t)_z`；`g_gt = rho * R[2,:] / Z_center`。
- 相对深度方向参数化（FP32）：`a = v / 14`，`g = a / sqrt(1 + ||a||² / 0.8²)`，因此 `||g|| < 0.8`，`s_i = 1 + Xn_i · g > 0.2`。
- 透视修正留一反馈：`s = 1 + Xn @ g`，`q_geo = (W @ (s[...,None] * q)) / s[...,None]`，shape `[B,11,2]`。理论依据为针孔投影下齐次坐标线性关系；当前相机含径向/切向畸变，本实验仅将该关系作为粗尺度近似几何反馈，不做在线去畸变、内参输入或 PnP。
- 训练和推理始终使用预测 `q`/`g`，不用 GT 替换；不 detach `q`、`g`、`q_geo`、`D`。
- 高斯差异：`G(x;p)=exp(-||x-p||²/(2*sigma²))`，`sigma=1.5` token，单位峰值、非空间归一化、无 Softmax；`D_i(x) = G(x;q_geo_i) - G(x;q_i)`，shape `[B,11,28,28]`。
- GT 深度参数范围说明：自检随机姿态（距离 1.5–10 m）下 `min_s_gt > 0.2`、`max||g_gt|| = 0.484 < 0.8`；数学上 `||g_gt|| = rho / |Z_center|`，最近距离小于约 0.908 m 时 GT 范数会超过 0.8。loss 不静默裁剪 GT；若真实数据出现该情况需显式记录并重新检查参数化。

## 4. Backbone 插入与模块结构

插入位置：第 8 个 Transformer Block 完成后、第 9 个 Block 开始前（Python Block index 7 与 8 之间），仅一次；禁止搜索插入层。实现采用显式 Block 间调用 `_forward_timm_cad`，train/eval 均执行：

- `tokens = [B,785,384]`；`CLS = tokens[:, :1]` 不经过反馈模块；`patch = tokens[:, 1:]`；`F8 = patch.transpose(1,2).reshape(B,384,28,28)`。
- Coarse Geometry Readout：`LayerNorm2d(384, affine=False)` → `Conv2d(384,32,1,bias=False)`（Xavier uniform）→ `GELU` → `AvgPool2d(4,4)` → `Flatten(1568)` → `Linear(1568,25,bias=True)`（std=0.01，bias=0）。输出 `q = out[:, :22].reshape(B,11,2)`、`v = out[:, 22:25]`；`q` 不受 sigmoid 限制。
- 注入：`W_inj = Conv2d(11,384,1,bias=False)` 初始化为全零；`F8_new = F8 + W_inj(D)`；恢复 `tokens_new = concat(CLS, flatten(F8_new))` 送入 Block 9–12。
- 不额外加入 Attention gate、置信度门控、learnable alpha、Layer search、直接关键点坐标修正、最终热图融合、额外几何一致性损失或迭代反馈。
- 初始化和构造使用保存/恢复全局 RNG + 局部 Generator；自检确认 H/CAD 共享 key 权重逐位一致、构建后 CPU RNG 状态一致。自检确认零初始化时与 H 共享权重最终热图 max abs diff `0.0`。
- 辅助特征语义：显式循环中直接捕获 Block 直接输出，不依赖 hook 安装顺序。自检确认零注入时 H 的 12 层特征逐层等于 H；非零注入时 Block 1–8（index 0–7）与 H 逐位一致，Block 9–12（index 8–11）改变，且 Block 9 输入等于 Block 8 输出 + injection（边界误差 `0.0`）。

模块位置：`src/nets/layers/cad_feedback.py`；`src/nets/backbones/vitpose.py` 集成显式 Block 间调用；`src/nets/loss/cad_feedback_loss.py` 实现 `LossCadReadout` 与 `compute_cad_targets`。

## 5. 损失函数与日志

保留 H 主损失和辅助损失的计算方式及空间求和 reduction：

- `L_main`（原始 Gaussian Heatmap MSE，空间求和，不改逐像素 mean）。
- `L_geo = 0.5*(L_pos + L_dir)`（H 原样，LOSS_FACTORS 0.1）。
- 新增：`L_coord = SmoothL1(q, q_gt, beta=1.0, reduction='mean')`；`L_depth = SmoothL1(14*g, 14*g_gt, beta=1.0, reduction='mean')`；`L_read = L_coord + L_depth`。
- `L_total = L_main + 0.1*L_geo + 0.1*L_read`；新增 loss 只加权一次；新增 loss 计算在 autocast 关闭的 FP32 下执行。
- 预测 `q`、`g` 通过本次 forward 的局部返回上下文传给训练损失，不长期缓存含梯度 Tensor；eval 不需要训练标签，不计算 loss。
- 新增 TensorBoard 日志（detached scalar）：`train/cad_coord_loss`、`train/cad_depth_loss`、`train/cad_read_weighted`、`train/cad_discrepancy_rms`、`train/cad_injection_rms`、`train/cad_feature_rms`、`train/cad_min_relative_depth`。`TB_KEY_TAGS` 与 `tools/export_tensorboard.py:KEY_TAGS` 已同步（162 项，逐项一致）。

## 6. 配置差异

`configs/active/zznet-S-midgeom-cad-feedback.yaml` 相对 `configs/active/zznet-S-midgeom-h.yaml` 的有效配置差异仅：

| 字段 | H | MiDGeom-CADFeedback |
| --- | --- | --- |
| `EXP_NAME` | `zznet-S_baseline_v2_midgeom_h_261220_seed2025` | `zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025` |
| `CAD_FEEDBACK.ENABLE` | `False` | `True` |

新增 `CAD_FEEDBACK.ENABLE` 默认 False；config 校验只允许 `MODE=research` + 原始 H 布局（multi_layer_projection、BLOCK_INDICES [0..11]、camera、gaussian_target、MAIN/aux heads ['heatmap','geom_dir']、LOSS_FACTORS [1.0,0.1]）且拒绝与 Pair-R/S/T/Direction/Residual/Split/Affine、RotationProjection、GRAD_PROJECTION、consistency、distillation 叠加。

## 7. 无数据工程自检摘要

脚本：`src/tools/diagnostics/verify_midgeom_cad_feedback.py`；结果 **22/22 通过**；只用人工张量、随机刚体姿态和仓库 CAD，不读 SPEED+ 文件。

| 项 | 结果 |
| --- | --- |
| 0 配置 diff vs H | 仅 `EXP_NAME` 与 `CAD_FEEDBACK.ENABLE` |
| 1 CAD 矩阵 | `max|W@C-C|=3.803e-15`，`diag=0`，行和 1，`rank(W-I)=7`，`max|W|=0.5660847` |
| 2 任意理想针孔重建 | max token err `1.526e-05`，`min_s=0.6653` |
| 3 距离/旋转/平移/RoI 仿射 | max token err `1.526e-05`，`max||g_gt||=0.4841` |
| 4 透视修正 vs 仿射近似 | persp RMSE `2.406e-06` vs affine RMSE `1.052`（depth spread 1.333 m） |
| 5 单点扰动留一 | 自身变化 `0.0`，`dq_geo/dq_self=0.0` |
| 6 单点误差传播记录 | 自身 `0.0`；其余点 Δ token `[0.23495, 0.01012, 0.163, 0.01447, 0, 0.29045, 0.11551, 0.2808, 0.08713, 0.19672, 0.14615]` |
| 7 几何自洽错误姿态零残差 | residual max `7.629e-06`，`D_max=0.0`；**限制已记录**：任何自洽刚体姿态（含近翻转/对称混淆）均零残差，局部 CAD 关系无法识别整体错误姿态 |
| 8 人工镜头畸变 | `k1=-0.18,k2=0.035,p1=8e-4,p2=-5e-4`：vs 理想投影 max `0.0331 token`（0.53 px），vs 畸变观测 max `0.0294 token` |
| 9 q_gt 与网格中心 | `q_gt=[-8.5,-13.5]` 对齐；x/y 与 Gaussian 峰值 `(row=0,col=5)` 正确 |
| 10 出框点 | q 连续范围 `[-20.969,23.831] / [-22.369,25.231]`，无反射无裁剪，Gaussian 有限 |
| 11 零注入 vs H | 共享权重一致；最终热图 max abs `0.0`；构造 RNG 状态一致 |
| 12 H 12 层辅助捕获与注入边界 | 零注入 12 层逐位一致；非零注入 Block 1–8 一致、Block 9–12 改变；Block 9 输入 = Block 8 输出 + injection（误差 `0.0`）；反馈调用 1 次 |
| 13 L_read 反传 | readout conv/fc/bias 与 Block 1/Block 8 Backbone 有限非零梯度 |
| 14 L_main 反传 injection | 非零注入下 injection、q/g/discrepancy、readout、Block 1/8/9 有限非零梯度 |
| 15 零初始化首步 | 主损失对 readout 梯度 `[0,0,0]`；人工非零注入后完整梯度链有限非零 |
| 16 BF16 autocast B=1/B=2 | 前向/反向 loss 与全部梯度有限，几何计算保持 FP32，无 NaN |
| 17 eval 无 GT | 返回单热图 `[1,11,112,112]`；eval 调用反馈 2 次且非零注入改变输出 |
| 18 checkpoint 严格重载 | `max_abs=0.0`；FP64 CAD buffers 保存/加载 |
| 19 strip_training_only_heads | 保留 `backbone.cad_feedback`，删除 geom_dir 头；推理 Params `22,780,740`，training-only `0` |
| 20 历史配置兼容 | baseline / B / H / Pair-R 配置仍可加载、无 CAD 模块、可构建 |
| 21 Params / FLOPs | 训练 `23,983,728` / 推理 `22,780,740` / CAD `55,737`；FLOPs `48,096,119,910`（H `48,070,150,144`，+`25,969,766`） |

## 8. 参数与 FLOPs 细节

- 理论新增参数：`384*32`（readout 1×1 Conv 12,288）+ `1568*25 + 25`（Linear 39,225）+ `11*384`（W_inj 4,224）= **55,737**。训练参数 = H 训练参数 23,927,991 + 55,737 = **23,983,728**；推理参数 = H 推理参数 22,725,003 + 55,737 = **22,780,740**。实测与理论一致。
- FLOPs（`FlopCounterMode`，一次 448 frame batch 1）：实测 CAD `48,096,119,910`，H `48,070,150,144`，差值 `25,969,766`。解析 conv/linear MAC×2 为 `19,267,584 + 78,400 + 6,618,624 = 25,964,608`；实测多 `5,158` 为计数器识别到的几何乘加/逐元素项。`AvgPool2d`、GELU、LayerNorm2d、Gaussian `exp`、透视 einsum 中的部分逐元素运算等未被 FLOPs 工具完整计入；latency 需正式测试 `TEST.REPORT_COST True` 实测。
- 训练时额外显存来自 readout/高斯/注入的计算图与 `D [B,11,28,28]`、`injection [B,384,28,28]`；峰值显存 `missing`，需正式训练观察。

## 9. 风险与边界

- **几何自洽但整体错误的姿态可能零残差**：反馈只比较局部定位与固定 CAD 留一线性关系；任何自洽刚体姿态（包括 near-flip / symmetry 混淆）都有 `q_geo ≈ q`、`D ≈ 0`，因此该方法不保证修正整体错误姿态，也不宣称自动消除 near-flip 或 symmetry failure。
- 真实相机存在径向/切向畸变；无畸变假设是粗尺度近似。自检人工畸变下约 0.53 px 近似误差，说明反馈不是精确物理重建，不含在线去畸变、内参输入或 PnP。
- 注入分支保留在推理路径并计入成本；相对 H 增加 55,737 参数与约 0.054% FLOPs，时延代价待实测。H 训练峰值显存约 13,832 MiB（RTX 5090 31.4 GiB），新增分支预计仍有余量但需实测。
- 固定 CAD 矩阵来自 Tango 11 点；换目标/点集必须重新构造并单列实验。
- 单 seed 探索只判断方向；不宣称显著或跨域共同收益，不锁定方法。HIL 为开发域；SHIRT 保持封存。

## 10. 拟执行命令（待用户确认，本轮不启动）

环境见 `08_Protocol/server-and-tensorboard.md` §1。建议 GPU 0：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-midgeom-cad-feedback.yaml
export EXP=zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025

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

正式运行后与 H seed 2025 比较（LB `E_q*=2.739549°`、`E_t*=0.01530`、`E_pose*=0.06312`、fail30 50；SL `E_q*=3.261023°`、`E_t*=0.01791`、`E_pose*=0.07482`、fail30 19），记录关键点 RMSE、J6、rescued/newly failed、Median/P90/P95/P99、Params、FLOPs 与 latency。等待用户明确确认后才可启动训练或测试。
