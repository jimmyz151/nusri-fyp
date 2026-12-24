---
id: KB-06-012
title: MiDGeom-PairResidual：上下文条件成对残差修正
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-23
updated: 2026-12-23
audience: [human, agent]
tags: [stage4, midgeom-h, pair-residual, pair-r, implementation]
sources:
  - configs/active/zznet-S-midgeom-pair-residual.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - configs/active/zznet-S-pair-r.yaml
  - src/nets/heads/vitpose_pair_residual.py
  - src/nets/heads/vitpose_pair_r.py
  - src/config/default.py
  - src/tools/diagnostics/verify_midgeom_pair_residual.py
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 06_Hypotheses/approximate-symmetry-pair-r.md
  - 06_Hypotheses/pair-t-r-plus-midgeom-h.md
  - 06_Hypotheses/pair-split-affine.md
  - 00_Index/current-state.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: hypothesis
---

# MiDGeom-PairResidual：上下文条件成对残差修正

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**。未启动训练、测试、真实数据 Probe、单 epoch 或子集评估。未改 `README.md`，未写入训练/测试数字。
- 直接对照：MiDGeom-H seed 2025 `zznet-S_baseline_v2_midgeom_h_261220_seed2025`。次对照：原始 Pair-R 与历史 Pair-T。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_pair_residual_261223_seed2025`。当前无同名实验/权重目录。建议 GPU 1。
- 工程自检：`src/tools/diagnostics/verify_midgeom_pair_residual.py` 30/30 通过（`results/diagnostics/midgeom_pair_residual_verify/summary.json`，`cuda:0`，含 BF16）。构建实测训练参数 24,048,567、推理参数 22,845,579；推理 FLOPs 48,185,985,024（相对 H +115,834,880）。
- 本实验不预设真实域误差主要来自对称身份颠倒，也不预设附件一定可以解决歧义。
- Pair-S / Pair-T / Pair-Split / Pair-Affine 相对 Pair-R 的单 seed 负结果只作边界，不是本方向的永久否决。
- 仓库中尚无 MiDGeom-Edge 实现；本实验不叠加 Edge。
- prior-art 状态：`insufficient-search`。不写 novelty/first，不宣称跨域收益。

## 1. 研究假设

> 保留 MiDGeom-H 已经学习到的几何表征与独立关键点预测，利用 Pair-R 的全局及附件上下文动态调整近似对称关键点的相对热图响应，可能改善局部外观模糊时的定位可靠性。

- Setting / inference contract：Protocol A，GT RoI ×1.2，448 输入，11 点热图，UDP/DARK，plain EPnP，单模型单次前向。
- Intervention：H 主体不变；在原始独立 11 通道输出 `H0` 上，对四组近似对称点做成对反向残差 `H_i = H0_i + Delta_k`、`H_j = H0_j - Delta_k`。附件 8–10 保持 `H0`。
- Competing mechanisms：仅增加参数/容量、附件池化与上下文分支本身、训练动态变化。无消融时不能把总差值归因于“成对残差”或“附件消歧”。

## 2. 与 Pair-R / Pair-T 的代码区别

| 机制 | 输出表示 | 动态项 | 额外损失 | 与 H 组合 |
| --- | --- | --- | --- | --- |
| Pair-R | 共享 `S` + 身份 `P=sigmoid(D)` | `D = D0 + U·Z/sqrt(32)` | `L_pair` + `L_assign` | 无 |
| Pair-S | 同 R，另加 `S = S0 + delta_S` | 身份 + 动态位置 | 同 R | 无 |
| Pair-T | 同 R | 同 R | 同 R + `0.1 L_geo` | Pair-R 头 + H 辅助 |
| Pair-Split / Affine | 独立位置解码 + 结构化身份 | 无 R 动态点积 | 同 R | 无 |
| **PairResidual** | **保留 H 的独立 11 通道 `H0`** | **`Delta = U·Z/sqrt(32)`，成对反向加减** | **仅 `L_main + 0.1 L_geo`** | **H 辅助 + 残差头** |

禁止把原始 `head` 输出解释为 `S/D0/A`。禁止 `R_ENABLE=True` 绕过校验。

## 3. 前向、初始化与损失

- `V=[B,384,28,28]` → 原两级反卷积 → `F=[B,128,112,112]` → `H0=[B,11,112,112]`。
- 附件 `A=H0[:,8:11]`；池化权重 `relu(A.detach())^2` 归一化；`F` 与 `V` 不 detach。全非正附件图返回零向量。
- 上下文 `concat(mean_xy(V), pool(F,A))` → LayerNorm(768) → Linear 768→128 → GELU → Linear 128→128 → `U[B,4,32]`。
- `Z=Conv1x1(128→32,bias=False)(F)`；`Delta = einsum(U,Z)/sqrt(32)`。不对 `Delta` 做 sigmoid/tanh/clamp/Softmax。
- 固定点对 `(0,2)(1,3)(4,6)(5,7)`。`H_i+H_j=H0_i+H0_j` 只保证成对热图和不变，不保证坐标、峰值或 PnP 位姿不变。
- 初始化：保留 ViTPose 原规则；`context_fc2` 权重与偏置全零，使初始 `U=0`、`Delta=0`、`H=H0`。`local_proj` 保持 Xavier。构造新模块时保存/恢复 CPU（及 CUDA）RNG。
- 首步：`context_fc2` 可有非零梯度；`context_fc1` / `context_norm` / `local_proj` 梯度可能为零，这是零初始化的正常行为。一次人工更新后，前级参数应能获得有限非零梯度。
- 损失：`L_main = LossHeatmapMSE(H,G)`，`L_geo = 0.5 (L_pos + L_dir)`，`L_total = L_main + 0.1 L_geo`。不监督未修正 `H0`，不给 `Delta` 人工 GT。
- AMP：解码与 `local_proj` 可走原 BF16 路径；池化、上下文 MLP、einsum 与最终加减在禁用 autocast 的 FP32 中计算。

理论新增参数 `1,536+98,432+16,512+4,096=120,576`。构建实测：推理 22,845,579，训练 24,048,567，与 H 的差值正好是 120,576。推理 FLOPs 实测 48,185,985,024（H 为 48,070,150,144）。`FlopCounterMode` 计入局部 1×1 卷积、上下文两个 Linear、einsum 与附件池化 bmm；附件 ReLU/平方/归一化、`V` 全局均值、LayerNorm/GELU、成对加减和 FP32 cast 未计入。latency、训练耗时、峰值显存为 `missing`。

## 4. 配置隔离与推理

- 新开关 `MODEL.HEAD.PAIR_RESIDUAL`，默认 False。
- 新实验要求 `MODE=research`、`HEAD.NAMES/LOSS_HEADS=['heatmap','geom_dir']`、`LOSS_FACTORS=[1.0,0.1]`、原始 H 的 `multi_layer_projection` / camera / `gaussian_target`，且 `R_ENABLE=False`、`PAIR_VARIANT=none`。
- 拒绝与 Pair-R/S/T、Pair-Split/Affine、Joint-Q、Dense、Consistency、KD、heatmap fusion、gradient projection、ensemble、RANSAC 组合。
- 推理保留 Backbone、原 ViTPose Decoder、原 11 通道头与 PairResidual 分支；`strip_training_only_heads` 只移除 H 辅助头。默认推理不走 Pair-R 专属诊断路径。
- 从原始 DeiT III 预训练初始化，不从 H 或 R checkpoint 续训。

## 5. 拟执行命令（未执行）

正式训练/测试须另获用户确认。建议 GPU 1：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CUDA_VISIBLE_DEVICES=1
export CFG=configs/active/zznet-S-midgeom-pair-residual.yaml
export EXP=zznet-S_baseline_v2_midgeom_pair_residual_261223_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

三域全量测试（`model_final`）：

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
