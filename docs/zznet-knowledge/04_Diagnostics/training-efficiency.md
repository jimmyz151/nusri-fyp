---
id: KB-04-012
title: 训练效率审计、开关验证与未完成计时作业
category: 04_Diagnostics
type: report
status: active
language: zh
created: 2026-12-30
updated: 2027-01-01
audience: [human, agent]
tags: [training-efficiency, timing, RC_KEEP_GPU, REUSE_HEAD_TARGETS, MiDGeom-H]
sources:
  - results/diagnostics/training_efficiency_audit_261230/audit_logs.py
  - results/diagnostics/training_efficiency_verify_261230/summary.json
  - results/diagnostics/training_efficiency_verify_261230_r2/summary.json
  - src/tools/diagnostics/verify_training_efficiency.py
  - src/tools/diagnostics/audit_training_time.py
  - logs/zznet-S_baseline_v2_midgeom_h_261220_seed2025/
  - logs/zznet-S_baseline_v2_midgeom_zero_moment_261229_seed2025/
  - logs/zznet-S_baseline_v2_midgeom_cad_partial_261229_seed2025/
  - logs/zznet-S_baseline_v2_midgeom_h_timing_control_261230_seed2025.console.log
  - logs/zznet-S_baseline_v2_midgeom_h_timing_control_dual_261230_seed2025.console.log
  - logs/zznet-S_baseline_v2_midgeom_h_train_efficiency_261230_seed2025.console.log
related:
  - 04_Diagnostics/README.md
  - 00_Index/current-state.md
  - 08_Protocol/server-and-tensorboard.md
evidence_level: primary
---

# 训练效率审计、开关验证与未完成计时作业

> 本页只记录已落盘的日志审计、无数据验证和中断计时作业。不改评测协议，不把微基准写成整轮加速结论。三域测试数字 `missing`。

## 结论

1. **2026-12-29 两路约 16 小时，几乎全部花在变慢的 train step。** ZeroMoment 墙钟 16h25m26s、均值 1300.5 ms/batch；CADPartial 墙钟 15h58m02s、均值 1264.3 ms/batch。验证分别 10m32s / 10m17s，无法解释时间约 49s。
2. **对照日志完整。** H seed 2025 墙钟 7h00m18s、均值 554.1 ms/batch；CADFeedback / CADDecoupled / RandConv25 / RandConv75 均值 527–536 ms/batch。30 轮、每轮 1498 batch，无缺轮、无重复。
3. **图像路径等价通过。** 复验 `training_efficiency_verify_261230_r2`：20 PASS / 0 FAIL / 2 未验证。`RC_KEEP_GPU` 相对旧路径图像逐位一致；B=32 的 H2D/D2H 从 2 次降到 1 次。
4. **双头标签复用保持关闭。** 原路径反向本身不确定：FP32 old-vs-old 梯度差 56399 项、max_abs 2.38e-7；BF16 39627 项、max_abs 7.45e-9。`REUSE_HEAD_TARGETS` 未通过精确梯度一致，候选 YAML 保持 `False`。
5. **模块微基准不是整轮结论。** RC+CAE+Style 旧路径 median 221.438 ms、新路径 220.275 ms；标签搬运 2.044 ms → 1.035 ms。
6. **计时对照训练未完成。** 同卡对照跑完 epoch 1–2（314.2 / 301.2 ms/batch）后在 epoch 3 中断；双卡对照与效率候选均未完成 epoch 1。三域指标 `missing`。不得据此宣称加速或精度等价。

## 1. 日志审计（只读）

脚本：`src/tools/diagnostics/audit_training_time.py`（由 `results/diagnostics/training_efficiency_audit_261230/audit_logs.py` 迁入）。

| 实验 | 墙钟 | 训练均值 ms/batch | 由 ms 还原的训练时间 | 验证 | 无法解释 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H seed 2025 | 7h00m18s | 554.1 | 6h55m03s | 4m24s | 51s |
| CADFeedback | 6h46m23s | 536.2 | 6h41m38s | 3m56s | 49s |
| CADDecoupled | 6h42m33s | 530.6 | 6h37m27s | 4m15s | 51s |
| RandConv25 | 6h43m18s | 531.8 | 6h38m20s | 4m08s | 50s |
| RandConv75 | 6h40m07s | 527.1 | 6h34m48s | 4m29s | 50s |
| ZeroMoment | 16h25m26s | 1300.5 | 16h14m05s | 10m32s | 49s |
| CADPartial | 15h58m02s | 1264.3 | 15h46m56s | 10m17s | 49s |

- 最慢轮：ZeroMoment epoch 9，1688.7 ms/batch；CADPartial epoch 14，1483.1 ms/batch。只有 epoch 均值，batch P95 `missing`。
- 两卡按时钟对齐后，ZeroMoment / CADPartial 在 epoch 3–28 两侧同时高于 1000 ms。该共现只说明当时机器整体变慢，不能单独归因给某一方法臂。

## 2. 无数据验证

脚本：`src/tools/diagnostics/verify_training_efficiency.py`。不读 SPEED+ 原始数据，不启动训练。

| 轮次 | 路径 | 结果 |
| --- | --- | --- |
| r1 | `results/diagnostics/training_efficiency_verify_261230/summary.json` | 16 PASS / 4 FAIL：非法 RC 开关、连续 batch RNG、FP32/BF16 梯度精确一致 |
| r2 | `results/diagnostics/training_efficiency_verify_261230_r2/summary.json` | 20 PASS / 0 FAIL / 2 未验证（`model_fp32`、`model_bf16`） |

r2 要点：

- 默认关闭时 H / baseline 走旧路径。
- 候选开关：`TIMING` / `LIMIT_WORKER_THREADS` / `RC_KEEP_GPU` 打开，`REUSE_HEAD_TARGETS` 关闭。
- 原始 `zznet-S-midgeom-h.yaml` 的 `EXP_NAME` 未改。
- 推理 Params 23,927,991（训练图，含辅助头）与旧路径一致；eval 输出逐位一致。
- `copy_counts_B32`：旧 2/2 次 H2D/D2H，新 1/1 次。

## 3. 未完成计时作业（2026-12-30）

这些作业由用户确认后启动，随后中断。没有 `model_final.pth.tar`，没有三域测试。

| EXP_NAME | 配置 | 开关 | 落盘进度 | 状态 |
| --- | --- | --- | --- | --- |
| `zznet-S_baseline_v2_midgeom_h_timing_control_261230_seed2025` | `zznet-S-midgeom-h.yaml` + `TIMING True` | 其余效率开关关闭 | epoch 1 314.2 ms；epoch 2 301.2 ms、wait 196.0 ms（65.1%）、median 294.4、P95 383.5；epoch 3 约 1404/1498 后中断 | 未完成 |
| `zznet-S_baseline_v2_midgeom_h_timing_control_dual_261230_seed2025` | 同上 | 其余效率开关关闭 | epoch 1 约 930/1498、约 315.6 ms/batch 后中断 | 未完成 |
| `zznet-S_baseline_v2_midgeom_h_train_efficiency_261230_seed2025` | `zznet-S-midgeom-h-train-efficiency.yaml` | TIMING / LIMIT_WORKER_THREADS / RC_KEEP_GPU 开；REUSE 关 | epoch 1 约 795/1498、约 323.2 ms/batch 后中断 | 未完成 |

- 对照作业把历史 H 的约 550 ms/batch 降到约 300 ms/batch，同时出现 wait 占比 65%。这是中断前的日志观察，不是完成的 30 轮对照。
- 效率候选在双卡并发、epoch 1 未完成时约 323 ms/batch，不能与单卡对照直接比加速比。
- 权重：对照仅有中间 `checkpoint.pth.tar`；另外两路 checkpoint 目录为空。三域 `E_q*` / `fail30` 均为 `missing`。

## 4. 边界

- 效率开关默认关闭；原始 H YAML 不变。
- 未完成作业不得写入主表，不得用来选择权重、种子或阈值。
- 重新跑完整 30 轮计时对照需要用户再次确认作业。
- 训练/测试启动必须带 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`。漏设会造成 CPU 线程超订和 GPU 空等，不是方法变慢。命令与反例见 `08_Protocol/server-and-tensorboard.md` §1。
