---
id: KB-06-016
title: Pair-Transport：无序点对中点概率分布与双向空间证据传递
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-25
updated: 2026-12-25
audience: [human, agent]
tags: [stage4, pair-r, pair-transport, midpoint, spatial-evidence, implementation]
sources:
  - configs/active/zznet-S-pair-transport.yaml
  - configs/active/zznet-S-pair-r.yaml
  - src/nets/heads/pair_transport.py
  - src/nets/heads/vitpose_pair_r.py
  - src/nets/heads/__init__.py
  - src/config/default.py
  - src/tools/diagnostics/verify_pair_transport.py
  - results/diagnostics/pair_transport_verify/summary.json
related:
  - 06_Hypotheses/approximate-symmetry-pair-r.md
  - 06_Hypotheses/pair-s-context-conditioned-position.md
  - 06_Hypotheses/pair-direction.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# Pair-Transport：无序点对中点概率分布与双向空间证据传递

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**。未启动训练、正式测试、子集评估或真实数据 Probe；未修改 `README.md` 与评测协议；未写入训练/测试数字。
- 直接对照：Pair-R `zznet-S_baseline_v3_pair_r_261222_seed2025`（seed 2025）；Pair-R 曾在 epoch 22 中断后续训，比较时保留这一历史限制。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v3_pair_transport_261225_seed2025`；若执行日变化按命名规则替换 `YYMMDD` 并确认无目录冲突。建议 GPU 1。
- 工程自检：`src/tools/diagnostics/verify_pair_transport.py` 30/30 通过（`results/diagnostics/pair_transport_verify/summary.json`，`cuda:0`，含 CUDA BF16）。历史回归：`verify_pair_r.py` 28/28、`verify_pair_s.py` 26/26、`verify_pair_direction.py` 31/31 仍通过。
- 构建实测推理/训练参数 `22,847,643`（相对 Pair-R +2,064）；FLOPs 工具实测 `48,237,365,248`（+51,380,224，仅新增 1×1 Conv 的 2×MAC）；FFT、PixelShuffle、Softmax/exp 与融合未计入该工具，真实推理成本包含这些算子。同条件 median / P95 latency 与训练显存/耗时 `missing`。
- 不预设真实域失败主要来自遮挡或身份交换；不宣称文献已证明有效；不宣称首次提出；novelty 暂记 `insufficient-search`。

## 1. 研究假设

> Pair-R 以 `S` 为共享位置图、`P` 为身份概率：`H_i = S·P`、`H_j = S·(1−P)`，因此 `H_i + H_j = S`。当共享位置图缺少某一端点响应时，仅改善身份 `P` 无法恢复缺失空间证据。若显式学习无序点对中点 `q = p_i + p_j = 2m` 的二维概率分布并做中心对称证据传递，有机会由一端响应补出另一端定位；保留 Pair-R 原始身份分支不变。

- Setting / inference contract：Protocol A（GT RoI ×1.2、448 输入、11 点热图、UDP σ=2、D2-B 增强、单模型单次前向），UDP/DARK、plain EPnP，无筛点、拒绝、RANSAC、TTA、ensemble，不改变 PnP 输入。
- 机制 primitive：无序点对中点概率分布 + `M(x)=Σ_y C(x+y)·relu(S0)(y)` + 弱响应补充。
- Competing mechanisms：额外 2,064 参数/容量、辅助 KL 正则、FFT 额外算术、训练动态变化；无消融不能把收益单独归因于“中点证据传递”。
- 相关机制线索：Joint Training CNN + Graphical Model (NeurIPS 2014)、PersonLab (ECCV 2018)、Occlusion-Net (CVPR 2019)、HoughNet、GKNet (2025)。这些仅用于机制设计参考，不构成有效性或新颖性证明。

## 2. 固定表示与实现位置

- 固定点对不变：`PAIR_I=[0,1,4,5]`、`PAIR_J=[2,3,6,7]`、附件 `8,9,10`；骨干、两级反卷积、`F_map [B,128,112,112]`、原始 1×1 Conv 128→11、`S0/D0/A`、附件池化、context MLP、local projection、动态身份向量 `U`、身份 logits `D`、`P=sigmoid(D)`、`reconstruct_heatmaps` 与通道恢复顺序均不改。
- 新增中点分支（`src/nets/heads/pair_transport.py` 的 `PairMidpointBranch`，在 `ViTPosePairRHead` 中创建，位于原始 Pair-R 全部模块初始化之后并处于同一 RNG 保护区）：`Conv2d(128→16,k=1,bias=True)` + `PixelShuffle(2)`，裁剪 `[..., :223, :223]` 得 logits `[B,4,223,223]`；权重 `Normal(0,0.001)`、偏置 0。每样本每点对独立空间 LogSoftmax：`logC=log_softmax(logits.float().flatten(2),-1).reshape_as`，`C=exp(logC)`；不跨点对 Softmax、不用 hard argmax、训练期不以 GT 分布替换 `C`。
- 连续坐标：复用 `normalized_to_heatmap_torch(keypoints, [448,448], [112,112], udp=True, reflect=False)` 得到连续热图坐标后求和 `q_gt=p_i+p_j`，不提前取整，不用 `112*normalized` 或原图坐标。
- `C_gt`：223×223 网格上 `C_gt(x) ∝ exp(-||x-q_gt||²/(2σ_q²))`，`σ_q=1.0`，FP32 Gaussian logits + spatial softmax，边界截断仍归一化为 1；坐标顺序 keypoint `[x,y]`、tensor `[y,x]`。连续性/空有效点对规范与 Pair-R 一致：两端 normalized 坐标均在 `[0,1]` 且两端 GT 热图能量 >0；无效点对先安全占位为 `q=0` 再构造分布，不参与 midpoint KL；无有效点对返回可微零。
- 传递：`E=relu(S0)`，`M(x)=Σ_y C(x+y)E(y)`，用 `rfft2(...,s=(224,224))`、`fc * fe.conj()`、`irfft2`、`m[..., :112, :112].clamp_min(0)`；右侧/下侧零填充，无 fftshift、无循环回绕，FP32 且关闭 autocast；不 detach `C` 或 `E`。
- 融合（最终公式，不采用早期线性 `0.75 S0 + 0.25 M`）：
  `alpha=0.25`，`delta_S=relu(alpha*M - relu(S0))`，`S=S0+delta_S`。`S0` 保持线性实值；最终 `S` 不做整体 ReLU/归一化/上限裁剪；`M=0` 时严格等于 `S0`；不增加门控网络、动态 alpha 或迭代传播。
- 恢复有序热图仍用原 `reconstruct_heatmaps(S,P,A)`；`P` 与附件 `A`、`H_attachment` 不变，身份分配公式不改；`C/M` 不进入 PnP。

## 3. 损失与日志

- 主损失：原始 `LossHeatmapMSE`，作用于融合后的 `S` 重建出的 `H`。
- 共享位置损失明确监督原始 `S0`：`T=G_i+G_j`，`L_pair=mean_{b,k} Σ_xy (S0−T)²`；历史 Pair-R / Pair-S 行为不变（非 transport 仍走原路径）。
- 身份损失保持原 Pair-R GT 加权 soft-label BCEWithLogits 及有效性/reduction。
- 新增中点损失：`L_mid=KL(C_gt||C_pred)`，`F.kl_div(logC,C_gt,reduction='none')` 先空间求和，再按每图有效点对数平均（空为可微零），最后 batch 平均；全部 FP32。
- 总损失：`L_total=L_main+0.10·L_pair+0.25·L_assign+0.10·L_mid`。不加入方向监督、中点 L1、反向循环一致性、位置对称损失、熵正则、可微 PnP、warmup 或额外权重搜索。
- 新增 detached 标量：`r_midpoint`、`r_midpoint_weighted`（0.10×`L_mid`）、`r_transport_delta_rms`、`r_transport_source_rms`（`relu(S0)` RMS）、`r_transport_valid_pairs`；已同步 `src/train.py:TB_KEY_TAGS` 与 `src/tools/export_tensorboard.py:KEY_TAGS`/导出解析。原 Pair-R 标量保留。
- 正式测试沿用已有 pair diagnostics（`pair_c_id_px2`、`pair_c_swap_px2`、`pair_gt_spacing_px`、fixed/min pair RMSE、swap-better rate 等）；`analyze_pair_r.py` 可离线统计单端定位失败（`dark_error_px`）与 minimum pair RMSE，不改变 PnP 输入、不增加第二次模型前向或额外评测任务。

## 4. 配置隔离

- 新配置 `configs/active/zznet-S-pair-transport.yaml` 严格从 Pair-R 复制；默认 `R_TRANSPORT_ENABLE=False`，实验显式开启：
  `R_TRANSPORT_ENABLE=True`、`R_TRANSPORT_WEIGHT=0.25`、`R_MIDPOINT_WEIGHT=0.10`、`R_MIDPOINT_SIGMA=1.0`。
- 仅允许 `MODE=research`、`R_ENABLE=True`、`HEATMAP_LOSS=mse`、`R_DYNAMIC_POSITION=False`、`R_WITH_MIDGEOM_H=False`、`R_DIRECTION_ENABLE=False`、`PAIR_VARIANT=none`、原始 11 点定义；拒绝与 Pair-S/T/Direction/Split/Affine/PairResidual/Joint-Q、middle supervision、consistency、distill 等叠加。历史 Pair-R/S/T/Direction/Split/Affine/baseline/D2-B 配置仍通过校验。
- 继承 Pair-R 训练配方：seed 2025、30 epochs、batch 32、BF16、DeiT III ViT-S/16 IN-22K→IN-1K、448×448、AdamW+cosine+warmup、D2-B surface exposure、noflip+shift、synthetic-only、`AUTO_RESUME=False`；不从已训练 Pair-R checkpoint 初始化。

## 5. 无数据工程自检摘要

脚本：`src/tools/diagnostics/verify_pair_transport.py --json results/diagnostics/pair_transport_verify/summary.json`；30/30 通过（`cuda:0`）。覆盖配置/互斥/历史兼容、Pair-R 初始化与 RNG/输出不变、S0/D0/A/U/P 语义、midpoint logits 形状与独立归一化、连续 UDP 映射、整数/半像素/边界 `C_gt`、FFT 与直接互相关逐点抽查、delta 中点双向映射、重合端点、无边界回绕、`M=0` 严格恢复 `S0`、强峰值不被降低、单端缺失补偿、负 `S0` 数值/梯度、KL 边界与空有效对无 NaN、`L_pair` 监督 `S0`、`L_main` 使用融合 `S`、完整损失与主损失反传至中点分支、11 通道顺序、B=1/B=2、CUDA BF16 下 FFT/新数学 FP32、保存重载推理一致、Params/FLOPs 与 TB tags/导出。

| 项 | 结果 |
| --- | ---: |
| FFT vs 直接互相关最大绝对误差（8 点抽查） | `2.235e-08` |
| `C` 空间和最大误差 | `4.768e-07` |
| KL 边界损失 / 空有效对损失 | `8.7785` / `0.0`（空对梯度 0，无 NaN） |
| 新增参数 / 推理总参数 | `2,064` / `22,847,643` |
| Counted FLOPs（Pair-Transport / Pair-R / 差值） | `48,237,365,248` / `48,185,985,024` / `+51,380,224` |
| 未计数算子 | FFT（工具实测计数 0）、PixelShuffle、spatial LogSoftmax/exp、relu/clamp 融合 |

DARK 人工双高斯工程验证（σ_heatmap=2、σ_q=1、端点 `(44.3,55.2)`/`(76.4,63.1)`；中点误差按原热图像素计，`q=2m` 网格位移为两倍；仅工程验证，不据此声称真实域定位提升）：

| 中点误差 (px) | q 位移 (grid px) | 原始 S0 max err (px) | 早期线性融合 max err (px) | 当前弱响应补充 max err (px) |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.0 | 0.000048 | 0.000061 | 0.000048 |
| 0.5 | 1.0 | 0.000048 | 0.204063 | 0.000483 |
| 1.0 | 2.0 | 0.000048 | 0.376309 | 0.010570 |
| 1.5 | 3.0 | 0.000048 | 0.480339 | 0.032197 |
| 2.0 | 4.0 | 0.000048 | 0.484012 | 0.047955 |

## 6. 风险与边界

- 机制无法保证修复所有错误峰值：两个端点同时缺少响应时传递能力有限；源位置错误时会把错误证据传到另一端；中点预测存在偏差时可能引入偏移响应。保留原始强峰、只补弱响应只能降低拉偏风险，不能证明真实域有效。
- 推理保留新分支与 Transport，FFT 等实际执行但未被 FLOPs 工具计数；不能用几乎不变的参数量推断时延不变，正式测试必须记录同设备同条件 median / P95 latency。
- 单 seed 探索、HIL 为开发域；未做消融时不能把差值单独归因于中点传递。不得提前锁定、正式关闭方向或自动补多 seed。

## 7. 拟执行命令（未执行，等待用户确认）

建议 GPU 1；以下命令均**未执行**；启动前必须获得明确指出 `EXP_NAME`、配置、GPU 与命令的用户确认。

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-pair-transport.yaml
export EXP=zznet-S_baseline_v3_pair_transport_261225_seed2025

# 正式训练（30 epochs，单卡 GPU 1；执行日若变化请更新 EXP 的 YYMMDD 并确认无冲突）
"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True

# model_final 三域全量测试
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV lightbox/labels/lightbox.csv TEST.REPORT_COST True

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv TEST.REPORT_COST True

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV synthetic/labels/validation.csv TEST.REPORT_COST True

# 授权评测后离线分析（pair diagnostics / fail30 救回新增 / 单端定位失败）
"$PY" src/tools/diagnostics/analyze_pair_r.py \
  --run "$EXP" \
  --reference zznet-S_baseline_v3_pair_r_261222_seed2025 \
  --domains lightbox sunlamp synthetic \
  --json "results/diagnostics/pair_r_${EXP}.json"
```

未来结果判断重点：两域 `E_q*`、fail30、`E_t*` / `E_pose*`、minimum pair RMSE、单端定位失败与新增身份错误；不得仅凭 Lightbox 改善宣称跨域共同提升。当时对照（Pair-R seed 2025）：Lightbox `E_q*=2.684621°`、`E_t*=0.01582`、`E_pose*=0.06267`、fail30 51；Sunlamp `E_q*=3.352699°`、`E_t*=0.01713`、`E_pose*=0.07564`、fail30 24；Synthetic `E_q=0.597300°`、fail30 4。
