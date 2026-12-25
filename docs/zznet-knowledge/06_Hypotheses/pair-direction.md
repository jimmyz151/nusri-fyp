---
id: KB-06-015
title: Pair-Direction：监督 Pair-R 动态身份向量的点对三维方向
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-24
updated: 2026-12-24
audience: [human, agent]
tags: [stage4, pair-r, pair-direction, identity-assignment, implementation]
sources:
  - configs/active/zznet-S-pair-direction.yaml
  - configs/active/zznet-S-pair-r.yaml
  - src/nets/heads/pair_direction.py
  - src/nets/heads/vitpose_pair_r.py
  - src/tools/diagnostics/verify_pair_direction.py
  - results/diagnostics/pair_direction_verify/summary.json
related:
  - 06_Hypotheses/approximate-symmetry-pair-r.md
  - 06_Hypotheses/midgeom-pair-geometry.md
  - 06_Hypotheses/pair-t-r-plus-midgeom-h.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# Pair-Direction：监督 Pair-R 动态身份向量的点对三维方向

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**。未启动训练、正式测试、真实数据诊断或子集试跑。未改 `README.md`，未写入训练/测试数字。
- 直接对照：Pair-R seed 2025 `zznet-S_baseline_v3_pair_r_261222_seed2025`。辅助参考：MiDGeom-H 与 Pair-PairGeometry seed 2025。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v3_pair_direction_261224_seed2025`。当前无同名实验/权重目录。建议 GPU 1。
- 工程自检：`src/tools/diagnostics/verify_pair_direction.py` 31/31 通过（`results/diagnostics/pair_direction_verify/summary.json`，`cuda:0`，含 BF16）。
- 实测推理 Params / FLOPs 与 Pair-R 相同；训练专用参数 96。latency、训练耗时、峰值显存 `missing`。
- 不预设身份交换为主要失败来源，不将近似对称点视为等价身份。
- novelty 暂记 `insufficient-search`。不写 first/novel，不宣称跨域收益。
- Pair-R seed 2025 曾在 epoch 22 后续训，比较时保留这一历史限制。

## 1. 研究假设

> Pair-R 的动态身份向量 `U` 来源于全局特征和附件池化特征。直接要求 `U` 表达对应点对在相机坐标系中的有向三维方向，是否改善跨域身份判断与整体姿态估计，同时保留原始位置定位能力，需正式训练后比较。

- Setting / inference contract：Protocol A，原始 Pair-R 推理路径，11 点热图，UDP/DARK，plain EPnP。
- Intervention：完整保留原始 Pair-R；新增训练专用共享 `Linear(32,3,bias=False)`，用同一个 `U` 预测四个点对方向。
- Competing mechanisms：额外 96 参数、方向监督本身的正则、训练动态变化。无训练结果前不能归因。

## 2. 与历史负结果的区别

- Pair-T / Pair-PairGeometry 用额外多深度辅助头做几何监督，未直接作用于动态身份向量 `U`。
- 本方案不添加 MiDGeom 多深度头、Pair-S 动态位置、Affine、Split 或 PairResidual。
- P8 显示冻结 v1.1 在 clean 合成上身份错配不是主瓶颈。本方案不把身份交换写成既定失败来源。
- 方向标签保持符号，不做绝对值或正负等价。

## 3. 标签、头与损失

固定点对 `(0,2)(1,3)(4,6)(5,7)`，直接复用 `PAIR_I` / `PAIR_J`，并与 `PairGeometryDirectionGenerator` 前四个标签一致。

- `u_k = (X_i - X_j) / ||X_i - X_j||`
- `d_k = rotationmatrix.T @ u_k`
- target `[B,4,3]`，独立键 `pair_direction_target`，仅训练生成
- 不使用附件径向方向，不使用中心点径向方向，不使用 viewpoint alignment

原始 Pair-R：

- `c = context_act(context_fc1(context_norm(context)))`
- `U = context_fc2(c).reshape(B,4,32)`
- 本实验使用同一个 `U`，不 detach，不新建第二个 U，不复制 context MLP

训练专用头：共享 `Linear(32,3,bias=False)`，Xavier Uniform，新增参数 96。`d_pred = direction_head(U)`，形状 `[B,4,3]`。不对 `U` 或 `d_pred` 做 L2 / 单位化。

- `L_dir = mean_{b,k} sum_c (d_pred - d_gt)^2`
- 四个点对都参与，不按可见性筛选
- `L_total = L_main + 0.10 L_pair + 0.25 L_assign + 0.10 L_dir`
- 主头仍内部计算 `L_R`；方向头返回未加权 `L_dir`，外层 `LOSS_FACTORS` 乘一次 0.1

开关：`MODEL.HEAD.R_DIRECTION_ENABLE` 默认 False。仅开启时允许 Pair-R 与 `pair_direction` 训练头共存。`training_only=True`，`strip_training_only_heads()` 可移除。context 只保留当前 forward 生命周期。

日志：`pair_direction_loss`、`pair_direction_weighted`、`pair_direction_cosine`、`pair_direction_pred_norm`。余弦只作 detached 诊断。保留原有 Pair-R diagnostics。

## 4. 配置隔离

`R_DIRECTION_ENABLE=True` 要求 `R_ENABLE=True`，heads `['heatmap','pair_direction']`，`LOSS_FACTORS [1.0, 0.1]`。拒绝 Pair-T、Pair-S、Pair-PairGeometry、RotationProjection、Split/Affine、PairResidual。历史 Pair-R / Pair-T / Pair-PairGeometry 校验不放宽。

## 5. 工程自检摘要

脚本：`src/tools/diagnostics/verify_pair_direction.py`；结果 31/31。自检使用人工 CAD 与随机特征，不读 SPEED+ 文件。

| 项 | 结果 |
| --- | --- |
| 方向旋转约定 | max abs `2.489e-08` |
| 新增参数 | `96` |
| `d_pred=0` / `-d_gt` | `L_dir=1` / `4` |
| 训练 Params | `22,845,675` |
| 推理 Params | `22,845,579` |
| 推理 FLOPs | `48,185,985,024` |

latency / 训练耗时 / 峰值显存：`missing`。

## 6. 预期与失败原因

直接对照 Pair-R seed 2025。若两真实域主指标无共同改善，不宣称跨域收益。可能失败：`U` 已被身份点积占用，方向监督干扰分配；方向标签与热图身份顺序虽对齐，但跨域外观变化下 `U` 不能稳定表达三维方向；96 参数过弱。单 seed 只作探索。

## 7. 拟执行命令（待用户确认，本轮不启动）

环境见 `08_Protocol/server-and-tensorboard.md` §1。建议 GPU 1：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-pair-direction.yaml
export EXP=zznet-S_baseline_v3_pair_direction_261224_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

`model_final` 三域全量测试一次一个域。等待用户明确确认后才可启动训练或测试。
