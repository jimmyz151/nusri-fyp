---
id: KB-06-017
title: Pair-Midpoint：训练专用无序点对中点监督
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-25
updated: 2026-12-25
audience: [human, agent]
tags: [stage4, pair-r, pair-midpoint, midpoint, supervision, implementation]
sources:
  - configs/active/zznet-S-pair-midpoint.yaml
  - configs/active/zznet-S-pair-r.yaml
  - src/nets/heads/pair_midpoint.py
  - src/nets/heads/vitpose_pair_r.py
  - src/nets/heads/__init__.py
  - src/config/default.py
  - src/tools/diagnostics/verify_pair_midpoint.py
  - results/diagnostics/pair_midpoint_verify/summary.json
related:
  - 06_Hypotheses/approximate-symmetry-pair-r.md
  - 06_Hypotheses/pair-transport.md
  - 06_Hypotheses/pair-direction.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# Pair-Midpoint：训练专用无序点对中点监督

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**。未启动训练、正式测试、子集评估或真实数据 Probe；未修改 `README.md` 与评测协议；未写入训练/测试数字。
- 直接对照：Pair-R `zznet-S_baseline_v3_pair_r_261222_seed2025`（seed 2025）；Pair-R seed 2025 曾在 epoch 22 中断后续训，比较时保留这一历史限制。
- 机制对照：Pair-Transport `zznet-S_baseline_v3_pair_transport_261225_seed2025`；次对照：MiDGeom-H `zznet-S_baseline_v2_midgeom_h_261220_seed2025`。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v3_pair_midpoint_261225_seed2025`；执行日若不同按命名规则替换 `YYMMDD` 并确认无目录冲突。建议 GPU 1。
- 工程自检：`src/tools/diagnostics/verify_pair_midpoint.py` 28/28 通过（`results/diagnostics/pair_midpoint_verify/summary.json`，`cuda:0`，含 CUDA BF16）。回归：`verify_pair_r.py` 28/28、`verify_pair_transport.py` 30/30 仍通过；全部 active YAML 可解析。
- 构建实测训练参数 `22,847,643`（相对 Pair-R +2,064），训练专用参数 `2,064`，推理参数 `22,845,579`；推理 FLOPs 工具实测 `48,185,985,024`，与 Pair-R 相同。同条件 median / P95 latency、训练显存与耗时 `missing`。
- **不预先认定** Transport 的收益来自中点监督；不宣称中点具有一般光照不变性；不把结果提前写为正面；novelty 暂记 `insufficient-search`。

## 1. 研究假设

> 对无序点对端点 `p_i`、`p_j`，定义中点 `m=(p_i+p_j)/2` 与半差 `d=(p_i-p_j)/2`，则 `p_i=m+d`、`p_j=m-d`。交换身份时 `m` 不变而 `d` 符号反转，因此中点天然兼容 Pair-R 的共享位置表示 `S`。仅以训练期辅助 KL 监督无序点对中点分布 `q=p_i+p_j=2m`，可能提供与身份交换无关的整体位置监督，帮助 Pair-R 学习更稳定的空间结构表示，同时不在推理阶段引入错误位置传播、FFT 或额外成本。

- Setting / inference contract：Protocol A（GT RoI ×1.2、448 输入、11 点热图、UDP σ=2、D2-B 增强、单模型单次前向），UDP/DARK、plain EPnP，无筛点、拒绝、RANSAC、TTA、ensemble，不改变 PnP 输入。
- Intervention：完整保留原始 Pair-R 主路径与损失；新增独立训练专用 `PairMidpointHead`，仅读取原始 Pair-R 的 `F_map`，预测 `223×223` 空间归一化中点分布并计算 KL。
- Competing mechanisms：额外 2,064 参数/容量、辅助 KL 正则、训练动态变化；无消融不能把结果单独归因于“中点监督”。本实验相对 Transport 同时去除 FFT 证据传递、弱位置响应补充和 `S` 融合；与 Transport 的差异不能单独归因于推理阶段的 FFT，因为训练期主损失梯度路径也不同。
- 相关机制参考：Detecting Arbitrary Intermediate Keypoints for Human Pose Estimation with Vision Transformers；历史 MiDGeom-H 训练专用辅助监督；历史 Pair-Transport 中点分布标签与 KL。上述仅作设计参考，不构成有效性或新颖性证明。

## 2. 固定表示与实现位置

- 固定点对不变：`PAIR_I=[0,1,4,5]`、`PAIR_J=[2,3,6,7]`、附件 `8,9,10`；Backbone、两级反卷积、LayerNorm2d、GELU、原始 `1×1 Conv(128→11)`、`S0/D0/A`、附件池化、context MLP、`local_proj`、动态身份向量 `U`、身份 logits `D`、`P=sigmoid(D)`、`reconstruct_heatmaps` 与通道恢复顺序均不改。
- 主路径逐式保持 Pair-R：`S0=raw[:,0:4]`、`D0=raw[:,4:8]`、`A=raw[:,8:11]`、`Z=local_proj(F)`、`D=D0+einsum(U,Z)/sqrt(32)`、`P=sigmoid(D)`、`H_i=S0*P`、`H_j=S0*(1-P)`、`reconstruct_heatmaps(S0,P,A)`；不加入 FFT、`evidence_transport`、`fuse_evidence_transport`、中点残差、位置补偿、中点条件身份修正、中点特征拼接或动态门控。中点分布只参与辅助监督。
- 特征传递：`ViTPosePairRHead.forward` 仅在 `R_MIDPOINT_ONLY` 开启且进入训练损失分支时写入 `context['pair_midpoint_features'] = parts['F']`（即 `F_map [B,128,112,112]`，位于第二次反卷积→LayerNorm2d→GELU→原始 1×1 heatmap Conv 之前）。保留梯度、不 detach、不 no_grad、不跨 batch 缓存、不在模块属性长期保存；推理分支不写入。
- 辅助头（`src/nets/heads/pair_midpoint.py`，`PairMidpointHead`，`training_only=True`）：复用 `pair_transport.py` 的 `PairMidpointBranch`（`Conv2d(128→16,k=1,bias=True)` + `PixelShuffle(2)`，裁剪 `[..., :223, :223]`，权重 `Normal(0,0.001)`、偏置 0），不增加其他层。中点 logits、LogSoftmax、KL 在关闭 autocast 的 FP32 路径中计算：`logC=log_softmax(logits.float().flatten(2),dim=-1).reshape_as`，`C=exp(logC)`；每样本每点对独立空间归一化。
- 中点 GT 与有效性直接复用 `pair_midpoint_coordinates`、`pair_valid_mask`、`build_midpoint_probability_target`、`midpoint_kl_loss`：连续 UDP 坐标 `q_gt=p_i+p_j`（`input_size=[448,448]`、`heatmap_size=[112,112]`、`udp=True`、`reflect=False`，不取整、不用 GT heatmap argmax、不用三维投影替代），单轴范围 `[0,222]`，`C_gt(x)∝exp(-||x-q_gt||²/(2σ_q²))`、`σ_q=1.0`、空间归一化。仅当两端 normalized 坐标均在 `[0,1]` 且对应 GT heatmap 能量均 >0 时计算 KL；无效点对不参与；无有效点对图像贡献可微零损失。
- RNG/初始化：辅助头通过工厂在 RNG 保护区内构建，确保 Backbone 与原始 Pair-R 模块初始化及全局随机流与 Pair-R 一致。**记录**：Pair-Midpoint 将中点预测器放在独立注册的辅助头中（`heads.1.midpoint_branch`），而 Pair-Transport 把同名结构放在 heatmap head 内部（`heads.0.midpoint_branch`）；两者初始化分布与规则相同（`Normal(0,0.001)`、bias 0），但随机抽样顺序/具体初值不同。优先级是父模型共享权重初始化一致。

## 3. 损失与日志

- 原始 Pair-R Head 保留 `L_R=L_main+0.10·L_pair+0.25·L_assign`，不在其内部再次计算 KL。
- `PairMidpointHead` 返回未加权 `L_mid=KL(C_gt||C)`，reduction 沿用 `midpoint_kl_loss`：先空间求和，再按每图有效点对数平均（空为可微零），最后 batch 平均。
- 模型整体：`L_total=L_main+0.10·L_pair+0.25·L_assign+0.10·L_mid`；中点权重只施加一次（Head 返回原始 KL，外层 `LOSS_FACTORS [1.0,0.1]` 乘 0.1）。配置校验强制 `LOSS_FACTORS[1] == R_MIDPOINT_WEIGHT`（`R_MIDPOINT_WEIGHT=0.10`），禁止 `0.10×0.10` 重复加权。
- 新增 detached 日志：`r_midpoint`（原始 KL）、`r_midpoint_weighted`（`0.10×KL`）、`r_midpoint_valid_pairs`（每图有效点对数均值）；保留原有 `r_main/r_pair/r_assign/r_pair_weighted/r_assign_weighted/r_valid_pairs/r_empty_pool_ratio/r_assign_entropy`。已同步 `src/train.py:TB_KEY_TAGS`、`src/tools/export_tensorboard.py:KEY_TAGS` 与导出解析；不加入新的优化目标，不将中点误差用于模型选权。
- 推理/部署：`SPNv2` 推理跳过 `training_only` 头，`strip_training_only_heads()` 移除 `pair_midpoint`；只返回 11 通道热图。剥离后 `state_dict` 与同权重原始 Pair-R 严格兼容。

## 4. 配置隔离

- 新配置 `configs/active/zznet-S-pair-midpoint.yaml` 以 Pair-R YAML 为父配置，相对 Pair-R 仅声明差异为 `EXP_NAME`、`MODEL.HEAD.NAMES/LOSS_HEADS=['heatmap','pair_midpoint']`、`LOSS_FACTORS=[1.0,0.1]`、`LOSS_NUMS=[1,1]`、`R_MIDPOINT_ONLY=True`。
- 保留 `R_ENABLE=True`、`R_PAIR_WEIGHT=0.10`、`R_ASSIGN_WEIGHT=0.25`、`R_CONTEXT_DIM=32`、`R_MIDPOINT_WEIGHT=0.10`、`R_MIDPOINT_SIGMA=1.0`；显式关闭 `R_TRANSPORT_ENABLE=False`、`R_COMPLEMENT_ENABLE=False`、`R_DIRECTION_ENABLE=False`、`R_DYNAMIC_POSITION=False`、`R_WITH_MIDGEOM_H=False`、`PAIR_VARIANT='none'`、`MIDDLE_SUPERVISION.ENABLE=False`。
- 相对 Pair-Transport：去掉 `R_TRANSPORT_ENABLE=True` 与 FFT/融合路径，改为独立 `pair_midpoint` 训练头；中点权重仍为 0.10。
- 校验拒绝：无 `R_ENABLE`、与 Transport/Complement/Direction/S/ T/PairSplit/PairAffine/PairResidual/Joint-Q 叠加、`MODE=baseline`、middle/consistency/distill、probe/RANSAC、非 spnv3、PRETRAIN_FILE、冻结主干、改变 ROI reflect、`R_MIDPOINT_WEIGHT<=0/非有限`、`R_MIDPOINT_SIGMA<=0/非有限`、`LOSS_FACTORS` 与 `R_MIDPOINT_WEIGHT` 不一致、`pair_midpoint` head 与开关不一致。历史 active YAML 仍全部可解析。
- 继承 Pair-R 训练配方：Synthetic-only、seed 2025、30 epochs、batch 32、BF16、448×448、DeiT III ViT-S/16 IN-22K→IN-1K 预训练、AdamW+cosine+warmup、D2-B surface local exposure、noflip+shift、`AUTO_RESUME=False`；从原始预训练权重启动，不加载 Pair-R/H/Transport 历史权重。

## 5. 无数据工程自检摘要

脚本：`src/tools/diagnostics/verify_pair_midpoint.py --json results/diagnostics/pair_midpoint_verify/summary.json`；28/28 通过（`cuda:0`）。覆盖：配置加载与相对 Pair-R 的完整 diff、32 类非法/叠加组合拒绝、历史 R/Transport/Direction/baseline/D2-B 等配置兼容、同 seed 共享模块初始化与全局 RNG 一致、同权重下 `S0/D0/A/U/P/H` 与 Pair-R 逐位一致、新分支与 Transport `PairMidpointBranch` 同权重输出一致、同人工坐标与 logits 下新 `L_mid` 与 Transport 中点 KL 完全一致、UDP 连续坐标/方向/整数与半像素/边界/出框、`C` 与 `C_gt` 空间归一化、无有效点对可微零损失、极端无效坐标无 NaN、`L_mid` 独立反传到达 midpoint Conv/F_map/decoder/Backbone 且不直达 identity MLP/local_proj/原输出 Conv、`L_main` 独立反传不给 midpoint Conv 梯度、`L_total` 数值恒等式与单次加权、B=1/B=2 全前向反向、CUDA BF16 下中点数学 FP32、checkpoint 严格保存重载、eval 时辅助 Head 调用数为 0 且无 FFT、`strip_training_only_heads` 前后输出一致且 `state_dict` 可严格加载到原始 Pair-R、剥离后与同权重 Pair-R 输出一致、参数量与 FLOPs、TensorBoard tags/日志导出解析。

| 项 | 结果 |
| --- | ---: |
| 配置 diff（相对 Pair-R） | 仅 6 个声明字段 |
| 同权重 `S0/D0/A/U/P/H` 最大差 | `0.0` |
| 新中点分支 vs Transport 分支最大差 | `0.0` |
| 新 `L_mid` vs Transport 中点 KL 差 | `0.0` |
| 训练总参数 | `22,847,643` |
| 训练专用参数 | `2,064` |
| 推理参数 | `22,845,579`（= Pair-R） |
| 推理 FLOPs | `48,185,985,024`（= Pair-R） |
| eval 辅助 Head 调用 / FFT 调用 | `0` / `0` |

latency、训练耗时、峰值显存 `missing`。

## 6. 对照与结果判读边界

直接对照 Pair-R seed 2025：Lightbox `E_q*=2.684621°`、`E_t*=0.01582`、`E_pose*=0.06267`、fail30 51；Sunlamp `E_q*=3.352699°`、`E_t*=0.01713`、`E_pose*=0.07564`、fail30 24；Synthetic `E_q=0.597300°`、fail30 4。机制对照 Pair-Transport seed 2025：Lightbox `E_q*=2.705391°`、`E_t*=0.01824`、`E_pose*=0.06546`、fail30 54；Sunlamp `E_q*=3.263243°`、`E_t*=0.01718`、`E_pose*=0.07413`、fail30 23；Synthetic `E_q=0.580693°`、fail30 5。Pair-R seed 2025 曾 epoch 22 后续训，披露为历史限制。

正式运行后重点报告两真实域 `E_q*`、fail30、`E_t*`、`E_pose*`、固定身份与 minimum pair RMSE、J6、rescued/newly failed、Params/FLOPs/median latency/P95 latency。不能仅凭 Synthetic 提高认定跨域收益，不能仅凭训练 KL 下降认定姿态精度提升；单 seed 探索不宣称显著、不锁定、不正式关闭方向。HIL 为开发域。

## 7. 拟执行命令（未执行，等待用户确认）

建议 GPU 1；以下命令均**未执行**；启动前必须获得明确指出 `EXP_NAME`、配置、GPU 与命令的用户确认。

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-pair-midpoint.yaml
export EXP=zznet-S_baseline_v3_pair_midpoint_261225_seed2025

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

## 8. 2026-12-26 结果（seed 2025 单模型探索）

- 训练 2026-12-25 20:31:36–2026-12-26 03:16:30（GPU 1，rc=0），2026-12-26 03:16–03:29 三域全量测试；权重 `checkpoints/zznet-S_baseline_v3_pair_midpoint_261225_seed2025/model_final.pth.tar`。
- 结果（LB / SL / SY）：`E_q*` 2.966231° / 3.565984° / 0.587458°；`E_t*` 0.02008 / 0.01749 / 0.00405；`E_pose*` 0.07186 / 0.07973 / 0.01430；fail30 69 (1.024%) / 24 (0.860%) / 4 (0.033%)；reject 0；n 6740 / 2791 / 11994。
- 相对直接对照 Pair-R seed 2025：LB `E_q*` +0.281610°、SL +0.213285°、SY −0.009842°；两真实域 `E_t*`/`E_pose*` 更高，LB fail30 51→69、SL 24→24。相对机制对照 Pair-Transport：LB/SL/SY `E_q*` +0.260840° / +0.302741° / +0.006765°。离线配对 vs Pair-R：LB rescue 19 / new 37 / persist 32，SL 10 / 10 / 14，SY 1 / 1 / 3。
- 成本：训练 Params 22,847,643，推理 Params 22,845,579，FLOPs 48,185,985,024（= Pair-R）；三域 REPORT_COST latency median / P95：LB 5.172 / 6.241 ms，SL 5.289 / 5.700 ms，SY 5.302 / 5.573 ms（batch 1，1500 frames）。训练峰值显存/耗时 `missing`。
- 判读：状态 `negative`；单 seed 探索，不宣称显著、不锁定、不正式关闭；当前方法线配方仍为 `zznet_v2`。证据：`experiments/baseline_s/zznet-S_baseline_v3_pair_midpoint_261225_seed2025/`、`results/diagnostics/pair_r_zznet-S_baseline_v3_pair_midpoint_261225_seed2025.json`。
