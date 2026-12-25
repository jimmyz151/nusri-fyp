---
id: KB-06-014
title: MiDGeom-RotationProjection：主热图残差的旋转投影监督
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-24
updated: 2026-12-24
audience: [human, agent]
tags: [stage4, midgeom-h, rotation-projection, heatmap-loss, implementation]
sources:
  - configs/active/zznet-S-midgeom-rotation-projection.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - src/nets/loss/rotation_projection_loss.py
  - src/tools/diagnostics/verify_midgeom_rotation_projection.py
  - results/diagnostics/midgeom_rotation_projection_verify/summary.json
  - docs/zznet-knowledge/04_Diagnostics/p8-p10-p12.md
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 06_Hypotheses/midgeom-pair-geometry.md
  - 04_Diagnostics/p8-p10-p12.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# MiDGeom-RotationProjection：主热图残差的旋转投影监督

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**。未启动训练、正式测试、真实数据诊断或子集试跑。未改 `README.md`，未写入训练/测试数字。
- 直接对照：MiDGeom-H seed 2025 `zznet-S_baseline_v2_midgeom_h_261220_seed2025`。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_rotation_projection_261224_seed2025`。当前无同名实验/权重目录。建议 GPU 0。
- 工程自检：`src/tools/diagnostics/verify_midgeom_rotation_projection.py` 23/23 通过（`results/diagnostics/midgeom_rotation_projection_verify/summary.json`，`cuda:0`，含 BF16）。
- 实测 Params / FLOPs 与 H 相同；latency、训练耗时、峰值显存 `missing`。
- 该损失约束局部旋转相关热图误差能量，不是旋转角误差，也不是 EPnP 精确梯度。不预设它一定改善 `fail30`。
- novelty 暂记 `insufficient-search`。不写 first/novel，不宣称跨域收益。

## 1. 研究假设

> 独立热图 MSE 不区分相互抵消的随机定位误差，与多个关键点共同偏向错误旋转姿态的相关误差。在 GT 位姿附近用刚体投影 Jacobian 提取主热图残差中的旋转相关分量并增加监督，是否改善跨域姿态估计，需正式训练后比较。

- Setting / inference contract：Protocol A，GT RoI ×1.2，448 输入，11 点热图，UDP/DARK，plain EPnP，单模型单次前向。
- Intervention：完整保留 MiDGeom-H 结构与 `L_geo`；只把主热图训练损失改为 `L_main + 1.0 * L_rot`。
- Competing mechanisms：额外损失尺度、GT 几何线性化本身、训练动态变化。无训练结果前不能归因。

## 2. 与历史负结果的区别

- P10 显示早期 v1.1 在 Synthetic clean 上，关键点误差总能量中约 61.8% 可由刚体运动解释。本方案把该线索做成训练损失，不是事后分解诊断。
- 不实现完整 Linear-Covariance Loss，不使用可微 PnP。只借鉴 Liu et al., ICCV 2023 的 GT 附近几何线性化。
- 不复用 `MIDDLE_SUPERVISION.GRAD_PROJECTION`（MiDGeom-N）。那是另一种梯度处理机制。
- 历史 Edge / PairResidual / PairGeometry / M / N / O 只作边界记录，不是永久否决。

## 3. 数学定义与实现

保留 H：12 层 pre-final-LN 特征、独立无仿射 LN、1×1 Conv 384→32、GELU、拼接 `[B,384,28,28]`、44 通道 `GeomDirectionHead`、camera-frame direction、`gaussian_target`、`L_geo = 0.5*(L_pos+L_dir)`。

主损失保持空间求和、关键点平均、batch 平均：

- `e = vec(H-G)`
- `L_main = mean_batch(||e||^2 / 11)`
- `J_R = d vec(G) / dω`，`J_t = d vec(G) / dt`
- `Q_t = orth(J_t)`，`A_R = J_R - Q_t (Q_t.T J_R)`，`Q_R = orth(A_R)`
- `L_rot = mean_batch(||Q_R.T e||^2 / 11)`
- `L_total = L_main + 1.0 * L_rot + 0.1 * L_geo`

旋转约定：`R = rotationmatrix.T`，`X_cam = R @ X + t`。左乘微扰 `R_delta = Exp([δω]) @ R`，`t_delta = t + δt`，因此 `d X_cam / dω = -skew(R @ X)`，`d X_cam / dt = I`。旋转项不写成 `-skew(X_cam)`。

投影遵循 `project_keypoints`：径向/切向畸变。`roi_affine` 在微扰时固定。UDP：`u_hm = u_crop * 111/447`。`REFLECT_KEYPOINTS=False`。饱和 clamp 轴导数为 0；越界 Gaussian 只保留有效截断区域。

低维等价实现：每个关键点在 16×16 窗口上构造 `D_i`，`D_i = Q_i R_i`，`e_small_i = Q_i.T e_i`，`J_small_i = R_i P_i`，拼接为 `[B,22]` / `[B,22,6]`。不构建完整高维投影矩阵，也不压缩 `L_main`。

`D_i`、`P_i`、QR、SVD 均为 GT-only、`no_grad`。`e_small` 与最终投影保留预测热图梯度。关闭 autocast 后用 FP32；小型正交化用 FP64。`orth` 用薄 SVD，相对阈值 `1e-6`、绝对下限 `1e-10`；旋转分量相对参考取消除平移前 `J_R` 的最大奇异值。有效旋转秩为 0 时该样本 `L_rot=0`，不删样本。

开关：`MODEL.HEAD.ROTATION_PROJECTION_ENABLE` 默认 False；`ROTATION_PROJECTION_WEIGHT=1.0`。CAD 与相机在初始化加载一次，buffer `persistent=False`。实例级 `head_target_keys` 仅为本实验增加 `keypoints`、`rotationmatrix`、`translation`、`roi_affine`。

日志：`rot_main`、`rot_projection`、`rot_projection_over_main`、`rot_effective_rank`。只记录，不改变优化。

## 4. 配置隔离

仅允许 MiDGeom-H 布局：`MODE=research`、`multi_layer_projection`、`BLOCK_INDICES [0..11]`、camera、`gaussian_target`、原始 ViTPose 主头、`HEATMAP_LOSS mse`。拒绝 Pair-R、Pair-Direction、Pair-S/T、PairResidual、Split/Affine、GRAD_PROJECTION、consistency、distillation。

## 5. 工程自检摘要

脚本：`src/tools/diagnostics/verify_midgeom_rotation_projection.py`；结果 23/23。自检使用人工 CAD/相机 fixture，不读 SPEED+ 文件。

| 项 | 结果 |
| --- | --- |
| 畸变解析 Jacobian vs 有限差分 | max abs `8.459e-07` |
| UDP 映射 vs `normalized_to_heatmap` | max abs `6.324e-06` |
| 22 维压缩 vs 高维参考 | max abs `1.151e-06` |
| 训练 Params | `23,927,991`（与 H 相同） |
| 推理 Params | `22,725,003` |
| 推理 FLOPs | `48,070,150,144` |

latency / 训练耗时 / 峰值显存：`missing`。

## 6. 预期与失败原因

直接对照 H seed 2025。若两真实域 `E_q*` / `E_pose*` / `fail30` 无共同改善，不宣称跨域收益。可能失败：局部线性化与真实 EPnP 误差不对齐；`L_rot` 过强干扰主 MSE；旋转分量在跨域外观变化下不稳定。单 seed 只作探索。

## 7. 拟执行命令（待用户确认，本轮不启动）

环境见 `08_Protocol/server-and-tensorboard.md` §1。建议 GPU 0：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-midgeom-rotation-projection.yaml
export EXP=zznet-S_baseline_v2_midgeom_rotation_projection_261224_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

`model_final` 三域全量测试（Protocol A、strict spnv3）一次一个域。等待用户明确确认后才可启动训练或测试。
