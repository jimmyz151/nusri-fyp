---
id: KB-06-021
title: MiDGeom-CADDecoupled：隔离 L_read 对 Backbone 直接梯度的 CAD 反馈
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-27
updated: 2026-12-27
audience: [human, agent]
tags: [stage4, midgeom, cad-feedback, cad-decoupled, readout, gradient, implementation]
sources:
  - configs/active/zznet-S-midgeom-cad-decoupled.yaml
  - configs/active/zznet-S-midgeom-cad-feedback.yaml
  - src/nets/layers/cad_feedback.py
  - src/nets/loss/cad_feedback_loss.py
  - src/nets/backbones/vitpose.py
  - src/nets/build.py
  - src/config/default.py
  - src/tools/diagnostics/verify_midgeom_cad_decoupled.py
  - results/diagnostics/midgeom_cad_decoupled_verify/summary.json
related:
  - 06_Hypotheses/midgeom-cad-feedback.md
  - 06_Hypotheses/midgeom-cad-readout.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# MiDGeom-CADDecoupled：隔离 L_read 对 Backbone 直接梯度的 CAD 反馈

## 0. 状态与结论先行

- **仅交付实现、配置与无数据工程自检**。未启动训练、正式测试、真实数据 Probe、子集评估或单 epoch 试跑；未改 `README.md`，未写入训练/测试数字；未进入 Stage 5，未锁定方法。
- 直接 parent：完整 **MiDGeom-CADFeedback**（`configs/active/zznet-S-midgeom-cad-feedback.yaml`，`zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025`）。所有网络结构、CAD 几何反馈、D2-B/noflip/shift 增强、优化器、30 epochs、batch 32 与损失权重保持不变。
- 唯一算法改动：训练期让 `L_read` 只经 `R(F8.detach())` 监督同一共享读出器 `R`，不再把 `L_read` 的坐标/深度误差直接反传到 Backbone；原始几何反馈路径 `R(F8)` 仍全梯度反传。两个路径严格共享同一读出器参数，无参数复制、无冻结、无反馈公式改动、无梯度投影、无损失权重调整。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025`；配置 `configs/active/zznet-S-midgeom-cad-decoupled.yaml`；建议 GPU 0，seed 2025，30 epochs（继承父配置）；已检查无同名目录。
- 工程自检：`src/tools/diagnostics/verify_midgeom_cad_decoupled.py` **13/13 通过**（`results/diagnostics/midgeom_cad_decoupled_verify/summary.json`，`cuda:0`，含 BF16）。父 MiDGeom-CADFeedback 原自检 `verify_midgeom_cad_feedback.py` 仍 **22/22 通过**。
- Params / FLOPs 与 CADFeedback 完全相同：训练 **23,983,728** / 推理 **22,780,740**（训练专用 1,202,988，CAD 分支 55,737）；推理 FLOPs **48,096,119,910**；latency、训练耗时、训练峰值显存 `missing`。

## 1. 研究假设与定位

> CADFeedback 中 `L_read` 通过 `R(F8)` 对 Backbone 的 Block 8 特征直接施加坐标/深度读出梯度，同时 Block 9–12 已接收 CAD 差异注入。若把该读出监督改为 `R(F8.detach())`，可以保留“读出器参数受 L_read 监督”与“几何反馈路径全梯度反传”，同时隔离 `L_read` 对 Backbone 的直接梯度，检验 CADFeedback 的读出监督收益是否依赖于这条直接梯度路径。

- Setting / inference contract：Protocol A（GT RoI ×1.2）、448×448、11 点、112×112 热图、UDP/DARK、plain EPnP、单模型单次前向；推理只运行原几何反馈路径，不执行第二条读出路径。
- 与 CADFeedback 的单变量差异：仅 `L_read` 的读出输入由 `F8` 改为 `F8.detach()`；`R(F8)` 反馈前向、`L_main`/`L_geo`、网络结构、增强、优化器和损失权重全部不变。
- Competing mechanisms：读出器参数更新后对下一轮反馈路径的间接影响仍存在（`R` 共享）；单 seed 训练收益/退化不能单独归因于梯度隔离，需要与 parent CADFeedback 及 MiDGeom-H 同 seed 对比。

## 2. 训练与推理路径

训练阶段共享同一个 `CadGeometryFeedback`（继承 `CadGeometryReadout`）中的读出器 `R`：

- 路径一（原始几何反馈，完整反向传播，不 detach）：
  `q, g = R(F8)` → `q_geo = PerspectiveCAD(q, g)` → `D = Gaussian(q_geo) - Gaussian(q)` → `F8_new = F8 + Inject(D)`；Block 9–12 读取 `F8_new`。
- 路径二（独立读出监督，仅训练期）：
  `q_loss, g_loss = R(F8.detach())`；
  `L_read = SmoothL1(q_loss, q_gt) + SmoothL1(14*g_loss, 14*g_gt)`。
- 总损失不变：`L_total = L_main + 0.1*L_geo + 0.1*L_read`。
- `q_loss`/`g_loss` 与路径一 `q`/`g` 数值相同（同权重同输入），但 `q_loss`/`g_loss` 的梯度只进入 `R` 参数，不进入 `F8`/Backbone；路径一 `q`/`g` 继续保留到 `F8` 的完整梯度。
- 推理阶段（`self.training == False`）只运行路径一；第二条读出路径不执行、不返回 `q_loss`/`g_loss`。

## 3. 配置隔离

`configs/active/zznet-S-midgeom-cad-decoupled.yaml` 相对 parent `configs/active/zznet-S-midgeom-cad-feedback.yaml` 的有效配置差异仅：

| 字段 | CADFeedback | CADDecoupled |
| --- | --- | --- |
| `EXP_NAME` | `zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025` | `zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025` |
| `CAD_FEEDBACK.DECOUPLE_READOUT` | `False` | `True` |

新增默认 `CAD_FEEDBACK.DECOUPLE_READOUT = False`；校验只允许在 `CAD_FEEDBACK.ENABLE True` 下开启，关闭 `ENABLE` 而保留开关会报错。CADFeedback 原配置与行为不变。

## 4. 无数据工程自检摘要

脚本：`src/tools/diagnostics/verify_midgeom_cad_decoupled.py`；结果 **13/13 通过**；只用人工张量、随机刚体姿态和仓库 CAD，不读 SPEED+ 文件。

| 项 | 结果 |
| --- | --- |
| 0 配置 diff vs CADFeedback | 仅 `EXP_NAME` 与 `CAD_FEEDBACK.DECOUPLE_READOUT`；孤立开关被拒绝 |
| 1 单一共享读出器 | 与 parent state_dict keys 完全一致；CAD 参数 55,737；训练/推理参数与 parent 一致 |
| 2 同权复制 | 212/212 全部 key 复制且逐位一致（含共享 R 参数） |
| 3 同权前向一致 | eval 热图 max abs diff `0.0`；训练总损失 diff `0.0`；日志项 keys 与数值 max diff `0.0` |
| 4 两路径调用 | 训练期同一 `R` 被调用 2 次：`R(F8)` `requires_grad=True`，`R(F8.detach())` `requires_grad=False`；`q_loss==q`、`g_loss==g`（diff `0.0`）；推理期仅 1 次且无 `q_loss`/`g_loss` |
| 5 L_read 对 Backbone 无直接梯度 | encoder 梯度全为 None/0；inject 梯度为 0；读出器 conv/fc/bias 梯度有限非零 |
| 6 L_read 对读出器梯度与原版一致 | `L_read=6.530463` 双方相同；读出器梯度 max abs diff `0.0` |
| 7 几何反馈仍传播到 Backbone | 非零注入下 `L_main` 反传：inject 梯度非零、q/g/discrepancy 梯度非零、读出器梯度非零、12 个 Block 梯度均非零 |
| 8 BF16 autocast | B=1/B=2 前向/反向有限，保留全部原有 CAD 日志字段 |
| 9 权重保存重载 | strict 重载 max abs `0.0`；FP64 W/Xn/mu/rho；state_dict schema 与 parent 一致 |
| 10 推理与 strip | 推理读出器调用 1 次；strip 保留 CAD 模块，推理参数 22,780,740，training-only 0，输出不变 |
| 11 Params/FLOPs | 训练 23,983,728 / 推理 22,780,740 / training-only 1,202,988；FLOPs 48,096,119,910（与 parent 相同） |
| 12 历史兼容 | baseline / B / H / CADReadout / CADFeedback 仍可加载构建，CADFeedback 保持 `DECOUPLE_READOUT False` |

## 5. 风险与证据边界

- **仅实现与无数据自检，尚无训练/测试结果**：不宣称收益、显著性或 cross-domain 改善；单 seed 探索只判方向。
- 两条路径共享 `R` 参数，故 `L_read` 仍通过更新 `R` 参数间接影响下一轮几何反馈；本改动只隔离当前前向图中 `L_read` 对 Backbone 的直接梯度，不做梯度投影、不冻结读出器。
- 推理路径与 CADFeedback 完全一致，因此**若训练后完全无变化，说明该直接梯度在当前设置下无独立作用；若变好/变坏，需结合 parent 同 seed 与 MiDGeom-H 同 seed 比较，不能仅凭单点估计归因**。
- HIL 为开发域；SHIRT 保持封存；不称首次提出，novelty 记 `insufficient-search`。

## 6. 拟执行命令（待用户确认，本轮不启动）

环境见 `08_Protocol/server-and-tensorboard.md` §1。建议 GPU 0，seed 2025，30 epochs（配置继承）：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-midgeom-cad-decoupled.yaml
export EXP=zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

`model_final` 三域全量测试（Protocol A、strict spnv3）：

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

正式运行后与同 seed CADFeedback / MiDGeom-H 比较三域 `E_q*`、`E_t*`、`E_pose*`、fail30，并记录 Params、FLOPs 与 latency。等待用户明确确认后才可启动训练或测试。
