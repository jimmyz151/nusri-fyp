---
id: KB-06-017
title: Pair-Complement：互补身份感知证据传递
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-25
updated: 2026-12-25
audience: [human, agent]
tags: [stage4, pair-r, pair-transport, pair-complement, identity-transport, implementation]
sources:
  - configs/active/zznet-S-pair-complement.yaml
  - configs/active/zznet-S-pair-transport.yaml
  - src/nets/heads/pair_transport.py
  - src/nets/heads/vitpose_pair_r.py
  - src/nets/heads/__init__.py
  - src/config/default.py
  - src/tools/diagnostics/verify_pair_complement.py
  - results/diagnostics/pair_complement_verify/summary.json
related:
  - 06_Hypotheses/pair-transport.md
  - 06_Hypotheses/approximate-symmetry-pair-r.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# Pair-Complement：互补身份感知证据传递

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**。未启动训练、正式测试、子集评估或真实数据 Probe；未修改 `README.md`、未改变正式评测协议、未写入训练/测试结果。
- 直接对照：Pair-Transport `zznet-S_baseline_v3_pair_transport_261225_seed2025`（seed 2025）；次对照：Pair-R `zznet-S_baseline_v3_pair_r_261222_seed2025`、MiDGeom-H `zznet-S_baseline_v2_midgeom_h_261220_seed2025`。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v3_pair_complement_261225_seed2025`；若执行日变化按仓库命名规则更新 `YYMMDD`，启动前再次检查 `experiments/`、`checkpoints/`、`logs/` 与 `results/` 无同名冲突。建议 GPU 0（单卡）。
- 工程自检：`src/tools/diagnostics/verify_pair_complement.py` 26/26 通过（`results/diagnostics/pair_complement_verify/summary.json`，`cuda:0`，含 CUDA BF16）。历史回归：`verify_pair_transport.py` 30/30、`verify_pair_r.py` 28/28 仍通过。
- 参数与计算：实测推理/训练参数 `22,847,643`（与 Pair-Transport 完全相同，无新增可学习参数）；FLOPs 工具实测 `48,237,365,248`（与 Pair-Transport 相同）；FFT、PixelShuffle、空间 LogSoftmax/exp、W/clamp/融合、KL 未被该工具计入（FFT 实测计数 0），真实推理成本包含这些算子，正式测试需记录真实 median / P95 latency 与显存。
- 不宣称身份混淆已被证明是真实域失败主因，不宣称首次提出或已获跨域收益；novelty 暂记 `insufficient-search`。

## 1. 研究假设

> Pair-Transport 只传递位置响应 `M = T_C(relu(S0))`，补偿后的目标位置仍用目标自身 `P` 分配身份。固定点对 `(i, j)` 的来源端若属于 `i`，其对应端应为 `j`；将来源端身份概率与位置证据一起传递，同时保持原始共享位置总响应、原始身份分支、主损失、辅助损失与中点预测完全一致，仅改变新增正位置证据的身份分配，可能改善跨域关键点定位与位姿估计。

- Setting / inference contract：Protocol A（GT RoI ×1.2、448×448 输入、11×112×112 热图、UDP σ=2、D2-B 增强、单模型单次前向），UDP/DARK、plain EPnP，无筛点、拒绝、RANSAC、TTA、ensemble，不改变 PnP 输入。
- Mechanism primitive：无序点对互补身份；`M_i = T_C(relu(S0)·(1−P))` 与 `M = T_C(relu(S0))` 同批 FP32 FFT 计算；互补权重 `W_i = clamp((M_i + eps·P)/(M + eps), 0, 1)`，`W_j = 1−W_i`。
- Competing mechanisms：相同参数量下训练动态变化、额外 FFT/身份路径正则效应、对弱响应补充的偏好；无消融不能把差值单独归因于互补身份传递。
- 相关先例（机制设计参考，不构成有效性/新颖性证明）：Structured Feature Learning for Pose Estimation (CVPR 2016)、Deep Globally Constrained MRFs for Human Pose Estimation、Occlusion-Net (CVPR 2019)、GKNet (2025)；Pair-Transport 文档中的先例同样相关。

## 2. 数学定义与实现位置

- 完整保留 Pair-R / Pair-Transport 所有模块与默认值：DeiT III ViT-S/16、两级 ViTPose decoder、`F_map [B,128,112,112]`、原始 `Conv 128→11`、`S0/D0/A`、附件池化、context MLP、`U`、`Z`、`D`、`P=sigmoid(D)`、`PairMidpointBranch`、PixelShuffle、223×223 `C`、中点 GT、`midpoint_kl_loss`、固定点对 `PAIR_I=[0,1,4,5]` / `PAIR_J=[2,3,6,7]` 与附件 `8,9,10`、原始初始化与 RNG 保护。
- 互补传递（`src/nets/heads/pair_transport.py` 的 `evidence_transport_complement`）：
  - `E = relu(S0)`；`sources = stack([E, E·(1−P)], dim=2)`；
  - `C` 的 224×224 FP32 `rfft2` 只算一次；两路源证据批量 `rfft2`；`irfft2(fc.unsqueeze(2) * fe.conj())`；裁 `[..., :112, :112]` 并 `clamp_min(0)`；`M, M_i = unbind`。
  - 无 `fftshift`、无循环空间映射、不跨点对/batch、不 detach `S0/P/C`、显式关闭 autocast；历史 `evidence_transport()` 接口与行为保持不变。
- 融合（`fuse_evidence_complement`，复用原 `fuse_evidence_transport`）：
  - `alpha=0.25`，`delta = relu(alpha·M − relu(S0))`，`S = S0 + delta`；
  - `B = relu(S) − relu(S0)`，`base = S − B`；
  - `W_i = clamp((M_i + 1e−6·P)/(M + 1e−6), 0, 1)`，`W_j = 1 − W_i`；
  - `H_i = base·P + B·W_i`，`H_j = base·(1−P) + B·W_j`。
  - 满足 `H_i + H_j = S`、`B ≥ 0`；`M=0` 或 `delta=0` 恢复原始 Pair-R；`S ≤ 0` 区域不产生正响应；`S0 ≥ 0` 时原始分配不变、仅新增补偿按互补身份分配；`P → 1−P` 交换两端热图；`P=0.5` 且源身份均匀时退化为历史 Transport 等比例分配。
- 输出通道：`grouped = cat([H_i, H_j, A], dim=1)`，按已有 `GROUPED_ORDER` 还原 11 通道；不调用 `reconstruct_heatmaps(S,P,A)` 覆盖互补结果。`C/M/M_i/W/B` 不进入 PnP。

## 3. 损失与训练日志

- 损失完整沿用 Pair-Transport：`L_total = L_main + 0.10 L_pair + 0.25 L_assign + 0.10 L_mid`。
  - `L_main` 使用互补融合后的 11 通道 `H`；
  - `L_pair` 仍只监督原始 `S0`；`L_assign` 仍只保留原始 `D` 的 GT 加权 soft-label BCE；
  - `L_mid` 完全复用原始中点 KL；不把 `W` 作为监督目标，不增加任何新损失或权重。
- 新增 detached 日志标量（仅诊断，不加入 loss、不缓存跨 batch 图、不增加 Backbone forward）：
  - `r_complement_positive_gain_rms = sqrt(mean(B²))`
  - `r_complement_identity_change = sum(B·|W_i − P|) / max(sum(B), 1e-6)`
  - `r_complement_conservation_error = max(|H_i + H_j − S|)`
- 已同步 `src/train.py:TB_KEY_TAGS` 与 `src/tools/export_tensorboard.py:KEY_TAGS`/日志解析。

## 4. 配置隔离

- 新配置 `configs/active/zznet-S-pair-complement.yaml` 严格复制 `zznet-S-pair-transport.yaml`；相对 Pair-Transport 的配置差异只有 `EXP_NAME` 与新增开关 `MODEL.HEAD.R_COMPLEMENT_ENABLE=True`（默认 `False`）。
- 保持 `R_ENABLE=True`、`R_TRANSPORT_ENABLE=True`、`R_TRANSPORT_WEIGHT=0.25`、`R_MIDPOINT_WEIGHT=0.10`、`R_MIDPOINT_SIGMA=1.0`、`R_PAIR_WEIGHT=0.10`、`R_ASSIGN_WEIGHT=0.25`、`R_CONTEXT_DIM=32`。
- `R_COMPLEMENT_ENABLE=True` 必须要求 `R_ENABLE=True` 且 `R_TRANSPORT_ENABLE=True`；拒绝与 `R_DYNAMIC_POSITION`、`R_WITH_MIDGEOM_H`、`R_DIRECTION_ENABLE`、`R_MIDPOINT_ONLY`、`PAIR_RESIDUAL`、非 `none` 的 `PAIR_VARIANT`、middle supervision、consistency、distillation、RotationProjection、Joint-Q、ensemble、probe、非严格 spnv3 等叠加；历史配置均仍通过校验。
- 严格继承 Pair-Transport 正式训练配方：synthetic-only、seed 2025、30 epochs、batch 32、BF16、448×448、DeiT III ViT-S/16 IN-22K→IN-1K、AdamW+cosine+warmup、D2-B surface exposure、noflip+shift、`AUTO_RESUME=False`；不从任何历史 checkpoint 续训。推理为 Protocol A、GT RoI ×1.2、11 点、UDP/DARK、plain EPnP、无过滤/拒绝/RANSAC/TTA/ensemble。

## 5. 无数据工程自检摘要

脚本：`src/tools/diagnostics/verify_pair_complement.py --json results/diagnostics/pair_complement_verify/summary.json`；26/26 通过（`cuda:0`）。

| 项 | 结果 |
| --- | --- |
| 配置与严格父配置差异 | 仅 `EXP_NAME` 与 `MODEL.HEAD.R_COMPLEMENT_ENABLE`（False→True） |
| 非法/叠加组合拒绝 | 30 项全部拒绝（含无 Transport/R、Pair-Midpoint、配对变体、middle/consistency/distill、Joint-Q、RotationProjection、ensemble、baseline 等） |
| 同 seed 初始化 / RNG / state_dict | 与 Pair-Transport 完全一致，无新增键、RNG 相同 |
| `S0/D/P/A/C` 同权重输出 | 与父模型逐位一致（最大差 0.0） |
| 新 `M` vs 原 `evidence_transport` | 最大差 `0.0` |
| `M_i` vs 独立直接求和 | 最大绝对误差 `1.118e-08`（8 个采样点） |
| `H_i + H_j − S` 最大误差 | 函数级 `2.384e-07`；头级 `1.863e-09`；`B ≥ 0` |
| `P→1−P` 身份交换 | 最大差 `5.588e-09` / `1.192e-07`；`M` 差 `0.0` |
| `M=0` / `delta=0` | 精确恢复 Pair-R 分配与输出；零传递质量下 `W` 回退 `P`（差 0.0） |
| 单端缺失（正确来源身份） | 缺失端 `H_i=0.2499997`、`H_j=2.384e-07`；源端保持 `H_j=1.0` |
| 单端缺失（错误来源身份） | 明确验证错误身份同样传播：缺失端 `H_i=0.0`、`H_j=0.2499999`（负面行为不隐藏） |
| `L_main` 梯度（激活补偿 + 非对称 GT） | 对 `S0/P/C/midpoint_branch` 均有限非零；采用完整 11 通道而非 `H_i+H_j` |
| 损失语义 | `L_pair` 只跟 `S0`、`L_assign` 只跟原 `D`、`L_mid` 与 Transport 同公式；总损失权重不变 |
| 通道顺序 / B=1,2 / BF16 / 保存重载 | 全通过；BF16 下 FFT/概率/融合为 FP32；保存重载推理最大差 0.0；Transport state_dict 可严格加载，Pair-R state_dict 被拒绝 |
| 参数量 / FLOPs | `22,847,643` / `48,237,365,248`，均与 Pair-Transport 相同；`strip_training_only_heads` 保留全部推理必需模块 |
| TB tags / 导出解析 | 两处 tag 集合一致并包含 3 个新 `r_complement_*` 标量 |

## 6. 成本与未覆盖算子

- Counted FLOPs 与 Pair-Transport 相同，是因为 `FlopCounterMode` 不统计 FFT 与多数逐元素融合；本实现相对 Pair-Transport 增加第二路源证据的 FFT 与逆变换以及 `W_i/base/H_i/H_j` 逐元素运算，真实推理/训练开销必须通过同条件 latency 与显存实测披露，不能用相同 FLOPs 推断时延不变。
- 参数量与 Pair-Transport 完全一致（无新增可学习参数，`PairMidpointBranch` 仍为 2,064 参数，推理保留）。
- 正式训练后需记录真实 median / P95 latency、峰值显存与训练耗时；未测前写 `missing`。

## 7. 风险、判读与证据边界

- 若来源端身份判断错误，互补传递会把错误身份继续传播（自检明确记录）；若两端同时缺失或中点预测偏差，传递仍可能引入偏移响应。
- 单 seed 探索，HIL 为开发域；不宣称显著、跨域共同收益或 novelty；不自动锁定、正式关闭方向或补多 seed。
- 正式评测重点：两真实域 `E_q*` 与 `fail30`、`E_t*` / `E_pose*`、原始身份固定 RMSE、minimum pair RMSE、swap-better rate、J6、rescued / newly failed；缺失值写 `missing`；不改变评测与解码。
- 当前直接对照 Pair-Transport seed 2025：Lightbox `E_q*=2.705391°`、`E_t*=0.01824`、`E_pose*=0.06546`、`fail30=54`；Sunlamp `E_q*=3.263243°`、`E_t*=0.01718`、`E_pose*=0.07413`、`fail30=23`；Synthetic `E_q=0.580693°`、`fail30=5`。Pair-Transport 相对 Pair-R 为 mixed（LB 退化、SL `E_q*` 略好），本实验需要在两真实域同时观察主指标与严重失效率，不得只凭单一域点估计宣称收益。

## 8. 拟执行命令（未执行，等待用户确认）

建议 GPU 0；以下命令均**未执行**。启动前需用户明确确认 `EXP_NAME`、配置、GPU 与命令；若执行日不同请更新 `EXP` 中的 `YYMMDD` 并确认目录无冲突。

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-pair-complement.yaml
export EXP=zznet-S_baseline_v3_pair_complement_261225_seed2025

# 正式训练（30 epochs，单卡 GPU 0；执行日若变化请更新 EXP 的 YYMMDD 并确认无冲突）
"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True

# model_final 三域全量测试（严格 Protocol A / spnv3；另记录同机 latency 与显存）
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV lightbox/labels/lightbox.csv TEST.REPORT_COST True

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv TEST.REPORT_COST True

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV synthetic/labels/validation.csv TEST.REPORT_COST True

# 授权评测完成后离线分析（直接对照 Pair-Transport seed 2025）
"$PY" src/tools/diagnostics/analyze_pair_r.py \
  --run "$EXP" \
  --reference zznet-S_baseline_v3_pair_transport_261225_seed2025 \
  --domains lightbox sunlamp synthetic \
  --json "results/diagnostics/pair_r_${EXP}.json"
```

## 8. 2026-12-26 结果（seed 2025 单模型探索）

- 训练 2026-12-25 20:37:48–2026-12-26 03:16:06（GPU 0，rc=0），2026-12-26 03:16–03:28 三域全量测试；权重 `checkpoints/zznet-S_baseline_v3_pair_complement_261225_seed2025/model_final.pth.tar`。
- 结果（LB / SL / SY）：`E_q*` 2.805227° / 3.367131° / 0.604344°；`E_t*` 0.01626 / 0.01819 / 0.00399；`E_pose*` 0.06522 / 0.07696 / 0.01453；fail30 54 (0.801%) / 26 (0.932%) / 4 (0.033%)；reject 0；n 6740 / 2791 / 11994。
- 相对直接对照 Pair-Transport seed 2025：LB `E_q*` +0.099836°、`E_t*` 0.01824→0.01626、`E_pose*` 0.06546→0.06522、fail30 54→54；SL `E_q*` +0.103888°、`E_t*` 0.01718→0.01819、`E_pose*` 0.07413→0.07696、fail30 23→26；SY `E_q*` +0.023651°、fail30 5→4。相对 Pair-R：LB/SL/SY `E_q*` +0.120606° / +0.014432° / +0.007044°，两真实域 `E_t*`/`E_pose*`/fail30 均更差。离线配对 vs Pair-R：LB rescue 20 / new 23 / persist 31，SL 14 / 16 / 10，SY 2 / 2 / 2。
- 成本：推理/训练 Params 22,847,643（训练专用 0），FLOPs 48,237,365,248（未计 FFT/PixelShuffle/Softmax 等）；三域 REPORT_COST latency median / P95：LB 6.049 / 6.143 ms，SL 6.110 / 7.622 ms，SY 6.089 / 6.478 ms（batch 1，1500 frames）。训练峰值显存/耗时 `missing`。
- 判读：状态 `negative`；单 seed 探索，不宣称显著、不锁定、不正式关闭；当前方法线配方仍为 `zznet_v2`。证据：`experiments/baseline_s/zznet-S_baseline_v3_pair_complement_261225_seed2025/`、`results/diagnostics/pair_r_zznet-S_baseline_v3_pair_complement_261225_seed2025.json`。
