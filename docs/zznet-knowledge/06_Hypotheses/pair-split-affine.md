---
id: KB-06-011
title: Pair-Split / Pair-Affine：独立位置定位与结构化身份判断
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-23
updated: 2026-12-23
audience: [human, agent]
tags: [stage4, pair-split, pair-affine, pair-r, identity-assignment, implementation]
sources:
  - configs/active/zznet-S-pair-split.yaml
  - configs/active/zznet-S-pair-affine.yaml
  - configs/active/zznet-S-pair-r.yaml
  - src/nets/heads/vitpose_pair_structured.py
  - src/nets/heads/vitpose_pair_r.py
  - src/config/default.py
  - src/tools/diagnostics/verify_pair_structured.py
related:
  - 06_Hypotheses/approximate-symmetry-pair-r.md
  - 06_Hypotheses/pair-s-context-conditioned-position.md
  - 06_Hypotheses/pair-t-r-plus-midgeom-h.md
  - 00_Index/current-state.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: hypothesis
---

# Pair-Split / Pair-Affine：独立位置定位与结构化身份判断

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**。未启动训练、测试、真实数据 Probe、单 epoch 或子集评估。未改 `README.md`，未写入训练/测试数字。
- 直接对照：原始 Pair-R / Pair-Dynamic `zznet-S_baseline_v3_pair_r_261222_seed2025`。次对照：同 seed D2-B 与 MiDGeom-H。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v3_pair_split_261223_seed2025`、`zznet-S_baseline_v3_pair_affine_261223_seed2025`。当前无同名实验/权重目录。建议 GPU 0 / GPU 1。
- 工程自检：`src/tools/diagnostics/verify_pair_structured.py` 22/22 通过（`results/diagnostics/pair_structured_verify/summary.json`，`cuda:0`，含 BF16）。构建实测 Split 23,118,091 / Affine 23,158,419 参数；FLOPs Split 48,675,473,408 / Affine 48,060,820,480。
- 本轮不实现 Pair-Static、Pair-SumLoss，不叠加 MiDGeom、Joint-Q、动态位置修正。不预先认定跨域失效主要来自身份错配，不宣称 novelty 或显著性。
- Pair-S / Pair-T 相对 Pair-R 的单 seed 负结果只作边界，不是本方向的永久否决。

## 1. 研究假设

> 原始 R 在输出表示上分离了共享位置与身份，但位置、身份和附件仍依赖同一套高分辨率解码特征。位置精确定位与关键点身份判断可能需要不同的空间建模：独立位置解码器负责精细定位，结构化身份分支负责区域区分，或可改善跨域关键点定位与姿态精度。

- Setting / inference contract：Protocol A，GT RoI ×1.2，448 输入，11 点热图，UDP/DARK，plain EPnP，单模型单次前向。
- Intervention：两个新模型共用位置解码器 `S[4]+A[3]`，分别用独立空间身份解码器（Split）或仿射身份场（Affine）生成 `D/P`，再按 R 的公式重建 11 张热图。
- Competing mechanisms：仅增加参数/容量、去掉 R 的附件池化与动态点积、训练动态变化。无消融时不能把总差值归因于“位置/身份分离”。

## 2. 公共表示与损失

- 固定点对：`(0,2)(1,3)(4,6)(5,7)`，附件 `8,9,10`。复用 `vitpose_pair_r.py` 的 `PAIR_I/PAIR_J` 与 `reconstruct_heatmaps`。
- `P=sigmoid(D)`，`H_I=S·P`，`H_J=S·(1-P)`，`H_8:11=A`，恢复原通道顺序。`S`、`A` 保持线性实值；重叠时 `T=G_i+G_j` 允许接近 2。
- 损失与 R 相同：`L_total = L_main + 0.10 L_pair + 0.25 L_assign`。主损失为原 `LossHeatmapMSE`。身份项使用 R 的 softplus 稳定形式与有效点对判定。
- 两个新模型移除 R 的附件池化、全局上下文 MLP、动态身份点积和动态位置残差。历史 R/S/T 代码与配置保持不变。

## 3. 两个身份分支

**Pair-Split**：身份解码器只读 `V`，`ConvTranspose 384→64` + `LayerNorm2d` + `GELU` + `1×1 Conv 64→4` 得到 `D_low[B,4,56,56]`；先对 logits 双线性上采样到 112×112（`align_corners=True`），再 sigmoid。反卷积 Xavier Uniform；输出层 `normal std=0.01`、bias 0。

**Pair-Affine**：`AvgPool 4×4` 保留 7×7 布局，再 `1×1 Conv 384→64`、展平、`LayerNorm(3136)`、`Linear 3136→128`、GELU、`Linear 128→12`，得到 `theta[B,4,3]`。固定网格通道为 `[x,y,1]`，坐标 `[-1,1]`。`D=a x + b y + c`，`P=sigmoid(D)`。几何 MLP 与仿射场在 FP32 计算。有限窗口 Gaussian 使该表达在共同有效区域近似成立。

理论参数与构建实测一致：Split 23,118,091；Affine 23,158,419。身份分支保留在推理路径中。FLOPs 实测 Split 48,675,473,408、Affine 48,060,820,480（`FlopCounterMode`，CPU 单帧）；Affine 因 7 通道位置头与轻量几何编码器，计数可低于冻结基线 48,070,150,144，elementwise 插值/sigmoid/网格不计入该计数。

## 4. 配置隔离与接口

- 新开关 `MODEL.HEAD.PAIR_VARIANT`，默认 `'none'`；合法值 `'none'|'split'|'affine'`。
- 新方法要求 `MODE=research`、`R_ENABLE=False`，并拒绝与 R/S/T、Joint-Q、middle supervision、consistency、distill、fusion、ensemble、RANSAC、非 spnv3 叠加。
- `R_ENABLE=False` 时仍须：factory 返回新头；`build.py` 把 `keypoints` 加入实例训练白名单；`inference.py` 在 `PAIR_VARIANT` 或 `TEST.PAIR_DIAGNOSTIC` 下导出既有点对诊断字段。
- 禁止用同时打开 `R_ENABLE` 绕过上述接口。`strip_training_only_heads` 不删除位置或身份分支。

## 5. 拟执行命令（未执行）

正式训练/测试须另获用户确认。Pair-Split 建议 GPU 0，Pair-Affine 建议 GPU 1：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"

# Pair-Split, GPU 0
export CUDA_VISIBLE_DEVICES=0
export CFG=configs/active/zznet-S-pair-split.yaml
export EXP=zznet-S_baseline_v3_pair_split_261223_seed2025
"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True

# Pair-Affine, GPU 1
export CUDA_VISIBLE_DEVICES=1
export CFG=configs/active/zznet-S-pair-affine.yaml
export EXP=zznet-S_baseline_v3_pair_affine_261223_seed2025
"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

三域全量测试（每个 EXP 单独执行，`model_final`）：

```bash
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV lightbox/labels/lightbox.csv TEST.REPORT_COST True

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV synthetic/labels/validation.csv
```

单 seed 只作探索。不得根据 HIL 搜索超参数或选择 checkpoint。不自动补 seed、不开消融、不改评估协议、不正式关闭方向。
