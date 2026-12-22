---
id: KB-06-007
title: 联合关键点失效抑制（Joint-Q，`MODEL.HEAD.HEATMAP_LOSS='mse_joint_q'`）
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-22
updated: 2026-12-22
audience: [human, agent]
tags: [stage4, joint-q, heatmap-loss, multi-point-failure, D2-B, implementation]
sources:
  - configs/active/zznet-S-joint-q.yaml
  - src/nets/loss/joint_q_loss.py
  - src/config/default.py
  - src/tools/diagnostics/verify_joint_q.py
  - results/diagnostics/joint_q_verify/summary.json
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 06_Hypotheses/candidate-innovations.md
  - 00_Index/current-state.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: hypothesis
---

# 联合关键点失效抑制（Joint-Q）

## 0. 状态

- **仅交付实现与无数据工程自检**：配置、损失、头部/工厂接口、自检脚本与 TensorBoard 导出同步已完成。
- **未启动训练、测试、真实数据 Probe、单 epoch 或子集试跑**；未生成训练/测试结果，也未改动 `README.md` 或 `current-state.md` 的比赛数字。
- 直接历史对照：`zznet-S_baseline_v1.9_d2b_261217_seed2025`（D2-B，seed 2025）。
- 拟用新 `EXP_NAME`：`zznet-S_baseline_v3_joint_q_261222_seed2025`（执行日若变化，按执行日替换 `YYMMDD`；已检查当前 `experiments/baseline_s/` 与 `checkpoints/` 无同名目录）。建议单卡 GPU 0。
- 工程自检：`src/tools/diagnostics/verify_joint_q.py` 在项目环境实际运行，结果 `results/diagnostics/joint_q_verify/summary.json`（10/10 项通过，含 CUDA BF16、全模型 eval 等价与权重保存重载）。自检不使用 SPEED+ 原始数据。

## 1. 假设（H1-joint-q）

> 同一帧内多个关键点通道同时保留远处竞争响应，会造成多点同时定位失败；对这些通道施加联合惩罚，可能减少同一帧多点同时失效。

- **机制分解**
  - Setting / inference contract：Protocol A（GT RoI ×1.2、448×448 输入、11×112×112 热图、UDP σ=2、noflip、shift、D2-B 表面曝光 0.3、单模型单次前向、UDP/DARK、plain EPnP、无筛点/拒绝/RANSAC/重排/多候选/精修）。
  - Failure mode / measurable signature：严重失效与多点同时错误相关；预期是 Lightbox / Sunlamp 的 `E_q*`、`fail30` 与真实域长尾下降，同时多点失误减少。
  - Primitive：热图通道在训练时不仅各自拟合高斯，还应抑制“同一帧多个通道各自存在远端强峰”的联合模式；主 MSE 只监督每个通道像素，缺少显式的同帧跨通道共同惩罚。
  - Intervention：只给 D2-B 增加一项训练损失 `L_joint`，保留 `ViTPoseHead` 全部预测计算与推理路径不变。
  - Competing mechanisms：困难帧重加权（联合项含 `((sum d)^2 - sum d^2)/(n(n-1))` 形式）、多任务正则、损失尺度变化。
- **重要边界**：这里**未使用三维点对关系**（不是刚体/几何一致性约束），也**不是实际失效概率**；`d_i>0` 只称“间隔不足”，不得与 `>10 px` 或 `fail30` 混用。

## 2. 与历史负结果的区别

- K1 弱教师 KD、N2/N3 多深度融合、MiDGeom-C/D/F/G/H/I/M/N/O、dense P 均不是同一机制：Joint-Q 不改 backbone/head 结构，不使用 3D 方向标签、稠密对应、教师模型或额外求解器。
- 历史负结果只是有边界的参考，不是永久否决；本项仍是待训练验证的新可证伪假设，不宣称 novelty/first；prior-art 检索状态仍为 `insufficient-search`。

## 3. 配置与实现契约

- 配置：`configs/active/zznet-S-joint-q.yaml`。复制 D2-B 有效配方；`MODE: 'research'`，`MODEL.HEAD.HEATMAP_LOSS: 'mse_joint_q'`，`Q_MARGIN: 0.20`、`Q_RADIUS_SIGMA: 3.0`、`Q_WEIGHT: 1.0`（首版常数为实验起点，未经性能调优）；`MODEL.HEAD.NAMES/LOSS_HEADS` 与 `TEST.HEAD` 均为 `['heatmap']`，`LOSS_FACTORS: [1.0]`、`LOSS_NUMS: [1]`、`HEATMAP_FUSE: 'none'`、`NECK.NAME: 'none'`、附件权重 1.0；关闭中间监督、梯度投影、KD、consistency、dense、ODR、ensemble、probe 与并行 R 头（`R_ENABLE: False`，互斥校验拒绝叠加）。
- 初始化/预算不变：原始 DeiT III ViT-S/16 预训练初始化、全量微调、seed 2025、30 epochs、batch 32、AdamW、cosine、warmup 1、BF16、clip 1.0、验证频率与优化器参数不变；不从 H/B/P 权重续训。
- 损失：`src/nets/loss/joint_q_loss.py:LossHeatmapJointQ`，注册名 `mse_joint_q`（`uses_keypoints=True`）；`_heatmap_loss_kwargs` 传入 σ、`input_size` 与三个超参数；仅此类损失在 `src/nets/heads/vitpose.py` 的训练分发中接收 `p`。
- 目标白名单：`src/nets/build.py` 全局 `_RESEARCH_TARGETS` 不变；仅对 `uses_keypoints` 模型在实例级 `head_target_keys` 追加一次 `keypoints`。推理时 head 返回单个热图张量、模型返回 `[heatmap]`；只在训练损失路径访问 `p` 与 `G`。
- 不新增可训练参数；state_dict keys 与 D2-B 完全一致，推理 Params 22,725,003 不变。

## 4. 公式

主项始终走原路径：`L_mse` 为 `LossHeatmapMSE` 的 spatial-sum → 11 点均值 → batch 均值；`v` 不改写主项。

- 坐标映射：按 `normalized_to_heatmap(..., udp=True, reflect=False)` 向量化；框内 `cx = clip(px·W_in·(W_hm−1)/(W_in−1), 0, W_hm−1)`，`cy` 同理，`p=1` 映射到 111；保留亚像素中心，不用 `G.argmax` 代替。框外坐标先判 `v` 再做安全处理，不夹回有效点。
- 有效性：`v_i = 1[0 ≤ p_x ≤ 1 且 0 ≤ p_y ≤ 1 且 sum_xy(G_i²) > 0]`；坐标与标签必须有限，异常数据显式报错。
- 模板响应：`a_i = sum_xy(H_i·G_i) / max(sum_xy(G_i²), ε)`，`ε=1e−6`；不是峰高或置信概率。
- 远端竞争区：`far_i = (x−cx_i)² + (y−cy_i)² > (Q_RADIUS_SIGMA·σ)²`，默认 σ=2、半径倍数 3（6 个热图像素），**严格大于**。
- 远端峰：`b_i = max_{far_i} H_i`，用 `masked_fill(~far_i, −inf)` 后 `amax`（保留全负热图的负最大值）；远区非空检查，空时该点不参与附加项并在 ReLU 前置安全值。
- 间隔不足：`d_i = 1[v_i 且有 far_i] · relu(m + b_i − a_i)`，`m=Q_MARGIN=0.20`；`a、b、d` 均不 detach；无效点无 NaN/Inf 且无附加梯度。
- 联合项：显式构造 `[B,11,11]` 的 `d` 外积，仅取严格上三角求和，除以 `max(n(n−1)/2, 1)`（`n` 为该图有效点数），`n<2` 时该图贡献可微零；最后对全部 B 张图平均：

  \[
  L_{joint} = \frac{1}{B}\sum_{b=1}^{B}
  \frac{\sum_{i<j} d_{b,i} d_{b,j}}{\max(n_b(n_b-1)/2,\,1)},\qquad
  L = L_{mse} + Q_{WEIGHT}\,L_{joint}.
  \]

- 等价形式：`L_joint` 的单图分子等于 `((sum d)² − sum d²)/(n(n−1))`（因为 `sum_{i<j} d_i d_j = ((sum d)² − sum d²)/2`，分母再除 `n(n−1)/2`）。因此可能主要表现为困难帧重加权；单一严重离群点没有额外惩罚（仍由 MSE 处理），因为联合项需要至少两个 `d>0` 才非零。
- `Q_WEIGHT=0` 时直接返回原 MSE，loss 与梯度与原 `LossHeatmapMSE` 一致；不按总权重重新平均。
- 训练记录标量：`hmap` 为头总损失，`q_mse` 为主 MSE，另记录 `q_joint`、`q_joint_weighted`、`q_active_points`（每图 `d>0` 点数均值）、`q_valid_points`（每图有效点数均值）、`q_multi_rate`（每图 `d>0` 点数 ≥2 的帧比例）、`q_joint_over_mse`（加权项与主项之比）；均走 `loss_items` → epoch stats，并已加入 `src/train.py:TB_KEY_TAGS` 与 `src/tools/export_tensorboard.py:KEY_TAGS` 及日志导出解析。监控该项是否长期为零或异常支配主项。

## 5. 工程自检覆盖（无数据）

脚本：`src/tools/diagnostics/verify_joint_q.py`（输出 `results/diagnostics/joint_q_verify/summary.json`）。覆盖：

- 配置解析：Q 相对 D2-B 生效差异仅 `EXP_NAME`/`MODE`/`MODEL.HEAD.HEATMAP_LOSS`；非法组合（baseline/dense 模式、负 margin、零半径、负权重、非有限值、错误点数/输入尺寸/损失因子/头数/fuse/neck/附件权重、consistency/midgeom/ensemble 开启）明确报错；全部 `configs/active` 历史配置可解析。
- 注册表、构造参数、全局白名单未变、实例级 `keypoints` 仅追加一次。
- 向量化坐标映射与仓库 NumPy `normalized_to_heatmap` 对齐（最大绝对误差 3.1e−6，`p=1 → 111`）；`HeatmapGenerator` 覆盖框内、亚像素、0/1 边界、略出框有尾部、完全出框；`H=G` 新增损失为零；恰好距中心 6 格不属于远区、超过 6 格属于远区；全负远区保留负最大值 `b=−1`；空远区安全值且零梯度。
- 数值基准：8 个有效点，k=1/2/4 个 `d=0.5` 时 `L_joint=0、0.25/28、1.5/28`，固定 n 时单个激活 d 导数 `0.5/28`（k=2）与 `1.5/28`（k=4）；有效点全排列不变；两图各一个激活点时联合项为 0；n=0/1 与真实路径 n=0/1 均为有限零且梯度有限零。
- `Q_WEIGHT=0` 与原 MSE 同预测同标签 loss/梯度逐位一致；全框外 `p` 时 `q_mse` 与原 MSE 一致且总损失/梯度不被 `v` 改写。
- 人工热图与独立双循环参考对照（联合值误差 6.1e−9，`d` 最大误差 1.0e−7）；非有限/错误形状输入显式 ValueError。
- 两个唯一远端错误峰：远端峰梯度为正、GT 中心附近梯度为负（总损失减 MSE 隔离联合梯度一致）；单独检查框外有尾部点不收联合梯度。
- head 级 B=1/B=2 训练前向/反传、eval 单张量、`decode` 一致；BF16（CUDA autocast）有限且联合项为 FP32；全模型工厂 B=1/B=2 eval 与 D2-B 同权重逐元素一致、state_dict keys/参数数不增、权重保存再加载输出一致、全模型人工输入训练反传与 BF16 有限。
- TensorBoard tags 同步、导出日志解析 `q_*`、trainer 跨 batch 平均与 progress summary 包含新项。

## 6. 消融与证伪条件

- **必要消融（后续独立授权后再跑）**：独立点间隔对照 `mean_valid(d_i²)`，保持相同 `a、b、v`、边距与训练预算；报告梯度或损失尺度差异。联合项 vs 独立项用于区分“跨通道联合”与“逐通道间隔抑制/困难帧重加权”。
- 若只改善总体 MSE、未改善多点失效及真实域长尾，或独立点间隔项同样改善，**不宣称联合机制成立**。
- 单一严重离群点没有额外惩罚；若失败主要由单点离群主导，预期联合项作用有限，仍由 MSE 处理。
- 若 `q_joint` 长期为零或 `q_joint_over_mse` 异常支配主项（监控曲线），记录并分析，不在真实域上调权重/阈值/选 checkpoint。

## 7. 拟执行的训练与三域评测命令（未执行）

建议 GPU 0；以下命令**均未执行**，实际启动前需按安全不变量获得用户确认并核对作业范围、命令和设备。

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"

$PY src/train.py --cfg configs/active/zznet-S-joint-q.yaml \
  EXP_NAME zznet-S_baseline_v3_joint_q_261222_seed2025 SEED 2025 \
  AUTO_RESUME False VERBOSE True

$PY src/tools/test.py --cfg configs/active/zznet-S-joint-q.yaml \
  EXP_NAME zznet-S_baseline_v3_joint_q_261222_seed2025 VERBOSE True \
  TEST.MODEL_FILE zznet-S_baseline_v3_joint_q_261222_seed2025/model_final.pth.tar \
  TEST.TEST_CSV lightbox/labels/lightbox.csv

$PY src/tools/test.py --cfg configs/active/zznet-S-joint-q.yaml \
  EXP_NAME zznet-S_baseline_v3_joint_q_261222_seed2025 VERBOSE True \
  TEST.MODEL_FILE zznet-S_baseline_v3_joint_q_261222_seed2025/model_final.pth.tar \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv

$PY src/tools/test.py --cfg configs/active/zznet-S-joint-q.yaml \
  EXP_NAME zznet-S_baseline_v3_joint_q_261222_seed2025 VERBOSE True \
  TEST.MODEL_FILE zznet-S_baseline_v3_joint_q_261222_seed2025/model_final.pth.tar \
  TEST.TEST_CSV synthetic/labels/validation.csv
```

后台包装见 `docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md` §4；`TRAIN.IMAGES_PER_GPU`、`TRAIN.WORKERS` 可按机器内存调整，不改其他配方字段。执行日若非 2026-12-22，请同步替换 `EXP_NAME` 中的 `YYMMDD` 并重新检查目录冲突。

## 8. 独立授权后的报告与判读约定

- 权重：第 30 轮 `model_final.pth.tar`；三域全量：Lightbox 6,740、Sunlamp 2,791、Synthetic validation 11,994。
- 真实域分别报 `E_q*`、`E_t*`、`E_pose*`，Synthetic 报 raw；三域均报原始旋转误差严格 `>30°` 的 `fail30` 数量与比例、`>90°`、`>150°`、P95/P99、最差 `ceil(5%·n_valid)` 均值；另列 reject、无效解、覆盖率与总失败率。无效样本不从总分母删除，失败不填零。
- 成本：报 Params、FLOPs、同机时延中位数/P95 及训练成本；未测写 `missing`。
- 逐帧配对：按域与唯一 `filename` 配同 seed D2-B（`zznet-S_baseline_v1.9_d2b_261217_seed2025`），检查缺失与重复；使用 `heat_eR` 的度数，避免对 raw 重复转弧度；分别列出救回、新增与持续失败。用 `dark_error_px` 统计每帧超过 10 个输入 crop 像素的点数 0–11，并按 `fail30` 分层。B、H 同 seed 仅作横向参考。
- 真实域已接触，不能用来调权重、阈值或选 checkpoint；单 seed 只作探索，不宣称显著或首创；SHIRT 保持封存。
