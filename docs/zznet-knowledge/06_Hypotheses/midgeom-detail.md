---
id: KB-06-018
title: MiDGeom-Detail：原图高分辨率细节残差
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-26
updated: 2026-12-26
audience: [human, agent]
tags: [stage4, midgeom-detail, high-resolution, rgb-detail, heatmap-head, implementation]
sources:
  - configs/active/zznet-S-midgeom-detail.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - src/nets/heads/vitpose_detail.py
  - src/tools/diagnostics/verify_midgeom_detail.py
  - results/diagnostics/midgeom_detail_verify/summary.json
  - results/diagnostics/midgeom_detail_verify/cost.json
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 06_Hypotheses/open-questions.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# MiDGeom-Detail：原图高分辨率细节残差

## 0. 状态与结论先行

- **仅交付实现、配置、无数据工程自检与实验方案**。未启动训练、正式测试、真实数据 Probe、子集评估或单 epoch。未改 `README.md`，未覆盖历史实验记录，未进入 Stage 5，未锁定方法。
- 直接对照：MiDGeom-H seed 2025 `zznet-S_baseline_v2_midgeom_h_261220_seed2025`（LB `E_q*` 2.739549° / `E_t*` 0.01530 / `E_pose*` 0.06312 / fail30 50；SL 3.261023° / 0.01791 / 0.07482 / 19；SY 0.596417° / fail30 5）。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_detail_261226_seed2025`。当前无同名实验/权重目录。建议 GPU 1。
- 工程自检：`src/tools/diagnostics/verify_midgeom_detail.py` 23/23 通过（`results/diagnostics/midgeom_detail_verify/summary.json`，`cuda:1`，含 FP32/BF16）；含 DARK 算子数学自检。
- 实测 Params：训练 23,939,095 / 推理 22,736,107（训练专用 1,202,988；新增 11,104）；实测推理 FLOPs 48,358,361,088（较 H +288,210,944）。同条件 RTX 5090 cost_report（batch 1，1500 帧，`results/diagnostics/midgeom_detail_verify/cost.json`）：detail median 4.886 ms / P95 4.976 ms / peak 131.44 MB；H 同条件 median 4.249 ms / P95 4.332 ms / peak 124.94 MB（+15.0% median / +14.9% P95）。
- 参考机制（不宣称首次提出，不假定必然提升）：ViTMatte (arXiv:2305.15272)、FADE (ECCV 2022)、FeatUp (ICLR 2024)、FreqFusion (TPAMI 2024)、Explorable Super Resolution (CVPR 2020)。本实验组合候选：原图高分辨率细节提取 + Decoder 语义选择 + 重叠窗口细节残差投影。novelty 暂记 `insufficient-search` / `new-combination` 候选。

## 1. 研究假设

> 所有 ViT Blocks 共享同一 28×28 原生 Patch 网格；历史 N2/N3 表明在 28/56/112 重采样多深度特征无法恢复 Patch Embedding 丢失的局部空间细节。从已完成增强与归一化的 448×448 输入直接提取 112×112 细粒度特征，由原 Decoder 深层语义控制细节注入，并采用无固定分块边界的高通残差，可能提高关键点热图的局部空间重建精度，重点降低常规样本的定位与姿态误差。

- Setting / inference contract：Protocol A，GT RoI ×1.2，448 输入，11 点热图，UDP/DARK，plain EPnP，单模型单次前向；推理保留 Detail 分支（计入成本）。
- 失败模式 / 可测签名：常规样本（非仅 >30° 尾部）定位误差 `peak_error_px` / `dark_error_px`、per-frame RMSE、PCK、J6 与两真实域 `E_q*`/`E_pose*` 改善；不只报告尾部救援。
- Intervention：只改主 Heatmap Head 的 112×112 解码特征：原始 ViTPose 两级 deconv 输出 `F: [B,128,112,112]`，在第二层 GELU 后、最终 1×1 Heatmap Conv 前加 `DeltaF = detail_proj(DetailResidual)`，`F_new = F + DeltaF`；`geom_dir` 辅助头、共享 Backbone、损失、增强、初始化与优化预算不变。
- Competing mechanisms：额外参数/容量、RGB 细节分支对训练正则或优化动态的影响、Decoder 语义门控的容量效应、仅在合成域过拟合高频纹理。无训练结果前不能归因。

## 2. 固定 MiDGeom-H 配方（不变）

- DeiT III ViT-S/16（IN-22K→IN-1K），448×448，原始 28×28 Backbone 输出，原始两层 ViTPose k4 stride2 deconvolution（128 通道），11×112×112 Heatmaps，原始最终 1×1 Conv 与 Heatmap MSE。
- H 的 12 层独立投影拼接、44 通道 `GeomDirectionHead`、camera direction、`gaussian_target`。
- D2-B、`noflip` + `shift`、完整原始增强顺序、Synthetic-only、seed 2025、30 epochs、batch 32、AdamW + cosine + warmup、BF16、`AUTO_RESUME False`；从与 H 相同原始预训练初始权重独立训练。
- 不增加：几何反馈、Pair Head、新损失、Edge/HF/图像重建监督、segmentation、distillation、新增强、多尺度预测、TTA/ensemble。
- 损失保持 `L_geo = 0.5*(L_pos + L_dir)`，`L_total = L_main + 0.1*L_geo`；Detail Encoder、Semantic Gate、Detail Projection 全部只经原始 `L_main` 学习。

## 3. 网络输入与真实 forward 路径

- `SPNv2.forward` 已确认输入 `images_a = x.to(gpu)` 为完成增强/归一化后的 `[B,3,448,448]`；`src/nets/build.py` 在 research 模式共享 `context` 中传递：
  - 训练：`context = {}; context['detail_image'] = images_a`
  - 推理：`context = {'features': features, 'detail_image': images_a}`
- 不读取第二张图像、不单独加载未增强图像、不重做增强/归一化、不使用 GT Mask 或训练标签生成细节；不全局缓存输入；Backbone `features` 列表的语义/顺序不变；baseline 与其它研究分支 `context` 额外键不参与计算。
- 只对主 Heatmap Head（`heads.0`）启用 Detail；`GeomDirectionHead`（`heads.1`）不使用 Detail。

## 4. Detail 模块

### 4.1 Detail Encoder（`src/nets/heads/vitpose_detail.py: DetailEncoder`）

`I [B,3,448,448]` → 4×4 stride-4 Conv(3→32, bias=False) → LayerNorm2d(32, affine=True) → GELU → depthwise Conv(32→32, k3, s1, p1, groups=32, bias=False) → GELU → pointwise Conv(32→32, k1, bias=False) → `D [B,32,112,112]`。

- 无额外多层 CNN/FPN/Attention/Transformer；stem 与 depthwise Kaiming normal fan-in，pointwise 与 gate_conv Xavier uniform；LayerNorm weight=1 / bias=0。
- 新增模块在保存/恢复全局 CPU/CUDA RNG 的状态下构建与初始化；H 共享模块与辅助特征初始化、数据采样 RNG 逐位不变（自检 11）。

### 4.2 Semantic Gate

`gate_conv = Conv2d(128,32,k1,bias=False)`；`A = sigmoid(gate_conv(F))`；`D_gated = A * D`。完整梯度，不 detach，不 Softmax/Top-K/hard threshold，不增加 gate 监督。

### 4.3 Overlapping Detail Projection

`h = [1,2,3,4,3,2,1]/16`，`K = outer(h,h)`，`[7,7]`，`sum(K)=1`；固定 buffer，不训练、不 FFT、不学习核、不搜索 kernel size。实现为：

1. horizontal reflect padding 3 → depthwise 1×7 Conv
2. vertical reflect padding 3 → depthwise 7×1 Conv

`LowPass(D_gated) = K * D_gated`；`DetailResidual = D_gated - LowPass(D_gated)`。内部高通计算在 FP32（显式关闭 autocast），完成后再按主干精度转换；梯度保留。

数学性质（按边界表述）：
- 常数输入残差为零；
- 内部线性斜坡残差为零；
- 不依赖固定 4×4 分块起始相位；
- 保留局部空间变化；
- 不保证每个固定 4×4 区域均值严格为零；reflect 边界不宣称严格保留全局均值；
- 不描述为严格正交投影、完全频率分离或严格局部质量守恒。

### 4.4 Detail Fusion

`detail_proj = Conv2d(32,128,k1,bias=False)`，权重全零初始化；`DeltaF = detail_proj(DetailResidual)`；`F_new = F + DeltaF`；`H = original_heatmap_head(F_new)`。原始最终 1×1 Conv 及 bias 不变；`F_new` 后不加 LayerNorm/BatchNorm/GELU/Sigmoid/3×3 Conv/置信度校正，无 learnable alpha。零初始化保证同共享权重下训练开始前输出与 H 逐位一致（自检 10）。

### 4.5 训练日志（detached scalar）

`loss_items` 增加：`detail_feature_rms`、`detail_gate_mean`、`detail_gate_std`、`detail_highpass_rms`、`detail_injection_rms`、`detail_decoder_rms`、`detail_injection_ratio = RMS(DeltaF)/max(RMS(F),1e-8)`、`detail_projection_weight_norm`。均为 `torch.no_grad` 下的 detached 0-d scalar；不改变损失/梯度；不保存大尺寸特征；不增加真实数据 Probe。对应 TensorBoard 标签 `train/detail_*`，已同步 `train.py:TB_KEY_TAGS` 与 `export_tensorboard.py:KEY_TAGS`/日志解析。

## 5. 配置隔离

新增 `MODEL.HEAD.DETAIL_ENABLE`（默认 False）及 `config/default.py` 默认/合法性检查/注释。配置 `configs/active/zznet-S-midgeom-detail.yaml` 相对 H 的解析后差异仅：`EXP_NAME` 与 `MODEL.HEAD.DETAIL_ENABLE=True`。合法性检查只允许 `MODE=research`、H 12 层投影布局、`['heatmap','geom_dir']`、`LOSS_FACTORS [1.0,0.1]`、`HEATMAP_ARCH vitpose`、`HEATMAP_FUSE none`、`HEATMAP_LOSS mse`、`ATTACHMENT_LOSS_WEIGHT 1.0`、DeiT III ViT-S/16、UDP 11 点 448 输入 112 热图 σ=2、strict spnv3、单模型、无 probe/ensemble/consistency/distill/ODR/PAIR/R/RotationProjection/GRAD_PROJECTION/STRUCTURAL_DIRECTION。非法组合 16/16 拒绝。

## 6. 无数据工程自检摘要

脚本：`src/tools/diagnostics/verify_midgeom_detail.py`；结果 23/23（`results/diagnostics/midgeom_detail_verify/summary.json`，`cuda:1`，不读 SPEED+ 任何文件）。

| 项 | 结果 |
| --- | --- |
| 00 配置 diff / 非法组合 | 仅 2 字段；16/16 拒绝 |
| 01–02 Encoder 形状/结构、固定核 | `[B,3,448,448]→[B,32,112,112]`；LN w=1 b=0；核和 1.0，无参数 |
| 03–04 常量 / 内部线性斜坡 | max abs `0.0` / `3.05e-05` |
| 05 可分离 vs 直接 7×7 | lowpass / residual max abs `2.98e-07` |
| 06 内部单像素平移等变性 | err_x / err_y `0.0` |
| 07 人工 impulse | patch max abs `0.0`，sum `0.0` |
| 08 固定 4×4 周期边界 | 相位响应差 `0.0`，斜坡最大 `1.53e-05` |
| 09 Gate 范围/梯度 | min 0.0022 / max 0.9974；F/gate 权重非零有限梯度 |
| 10 零初始化输出 vs H | max abs `0.0` |
| 11 H 共享模块/辅助初始化/RNG | 204 个共享 key 逐位一致；RNG/NumPy 状态一致；无额外非法 key |
| 12 第一步 detail_proj 梯度/日志 | 梯度非零有限；8 个 detail scalar 均为 detached 有限 |
| 13 零初始化第一步 Encoder/Gate 梯度 | 6/6 参数为 None 或零梯度 |
| 14 人工非零 detail_proj | 5/5 Encoder 参数、Gate、Backbone 非零有限梯度 |
| 15 B=1/B=2、FP32/BF16 | 均前向/反向有限，detail 日志有限 |
| 16 checkpoint 严格保存重载 | max abs `0.0`；kernel buffer 保存 |
| 17 eval 无 GT 输入且保留 Detail | 无 target 调用成功；4 个模块各调用 1 次；detail 非零输出差 `4.73e-03` |
| 18 strip_training_only_heads | 保留 `ViTPoseDetailHead` 与 Detail 参数；输出不变；移除 `geom_dir` |
| 19 历史配置兼容 | H / B / baseline / Pair-R / N2 / N3 均可构建并推理 |
| 20 Params/FLOPs | 训练 23,939,095；推理 22,736,107；新增 11,104；FLOPs 48,358,361,088 |
| 21 DARK 数学自检 | 见 §7 |

## 7. DARK 数学自检（仅算子响应，不是训练收益证据）

使用 `src/utils/postprocess.py` 的 `_refine_dark_udp` / `_dark_kernel_size`（σ=2 → kernel 11），112×112 Gaussian，初始中心 `(48+a,48+b)`，a,b ∈ {0,0.25,…,3.75}（256 组），目标中心 `(48+a+0.5,48+b)`；`R = G_target - G_original`，分别加入 `G_original` 后同一 argmax + DARK 解码：

| 残差形式 | 水平位移 mean | std | min | max | 垂直误差 mean / max abs |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 完整残差 `R` | 0.50000 | 0.00002 | 0.49996 | 0.50004 | 1.2e-07 / 3.5e-05 |
| B 固定非重叠 4×4 块减均值 | 0.21523 | 0.07306 | 0.08866 | 0.33108 | 2.8e-05 / 0.01043 |
| C 当前重叠窗口高通 `R - K*R` | 0.21543 | 0.00160 | 0.21355 | 0.21871 | -1.6e-04 / 0.00241 |

参考值：完整 mean≈0.5000, std≈0.00005；固定分块 mean≈0.2152, std≈0.07304；重叠窗口 mean≈0.2154, std≈0.00157。三者复现；固定分块有明显相位依赖（min/max 见 summary.json），重叠窗口 std 显著更小。该检查只验证算子对理想位移的响应，**不能作为真实训练收益证据**。

## 8. 成本与算子覆盖

理论新增参数：RGB Conv 1536 + LayerNorm 64 + Depthwise 288 + Pointwise 1024 + Gate 4096 + Projection 4096 = 11,104；实测一致。

- 实测 Params：训练 23,939,095（H 23,927,991 + 11,104）；推理 22,736,107（H 22,725,003 + 11,104）；训练专用 1,202,988（同 H）。
- 实测 FLOPs（`FlopCounterMode`，batch 1，448×448，HF `48,070,150,144`）：Detail `48,358,361,088`；新增 `288,210,944` FLOPs（= 2 × 144,105,472 MACs；可学习卷积 138,485,248 MACs + 固定可分离滤波 5,619,712 MACs）。
- 算子覆盖：`FlopCounterMode` 仅统计 `aten.convolution`、`aten.addmm`、SDPA；未覆盖 `LayerNorm2d`、`GELU`、`sigmoid`、逐元素乘/加、reflect padding、日志统计（eval 不计算日志）。因此上述 FLOPs 与理论卷积 MAC 完全一致，但不是端到端指令级真实计算量。
- 同条件 latency（`src/tools/cost_report.py`，RTX 5090，batch 1，warmup 20，500 帧 ×3 重复，随机输入，未加载权重）：Detail median 4.886 ms / P95 4.976 ms / peak_mem 131.44 MB；H 同条件 median 4.249 ms / P95 4.332 ms / peak_mem 124.94 MB（+15.0% median / +14.9% P95，+6.5 MB）。该延迟增幅接近 Stage-1 ≤15% 边界且高于进阶 ≤5%；正式训练后可追踪真实时延，但需注意该测量不含训练，且为同机顺序测量。
- 训练峰值显存、训练耗时：`missing`。

## 9. 潜在风险与边界

- 参数/FLOPs 增幅小（+0.049% 参数、+0.60% FLOPs），但同条件实测延迟约 +15%，可能与 Stage-1 时延目标冲突；小卷积在 RTX 5090 上更受 kernel launch/访存开销影响。
- 原图细节分支可能学到合成域高频纹理/边缘而非跨域几何线索；真实域光照、模糊、过曝可能破坏高通细节；训练增强后的纹理随机化与 DeepAugment 可能降低细节信噪比。
- Decoder 语义门控 + 零初始化注入按原方案只经 `L_main` 学习；第一步 Encoder/Gate 梯度为零是预期行为（自检 13），若训练中 detail_proj 长期保持小范数或注入比低，需结合 `train/detail_*` 曲线诊断，但不能据此自动改配方/加辅助损失。
- 本实验不增加几何反馈/Pair 头/新损失/新监督；仅比较 H seed 2025 判方向；单 seed 不宣称显著、不锁定方法、不正式关闭方向。HIL 已作为开发域；SHIRT 保持封存。
- 参考文献机制定位不表示已证实本任务有效或首次提出；正式结果依赖训练后验证。

## 10. 实验方案与正式运行后比较口径（待用户确认，本轮不启动）

- 直接对照：`zznet-S_baseline_v2_midgeom_h_261220_seed2025`（完整同步 H 数值见 §0）。
- 拟用配置：`configs/active/zznet-S-midgeom-detail.yaml`；拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_detail_261226_seed2025`；建议 GPU 1；新 run 目录/权重目录当前不存在。
- 训练命令（待用户明确确认后执行）：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-midgeom-detail.yaml
export EXP=zznet-S_baseline_v2_midgeom_detail_261226_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True
```

- `model_final` 三域全量测试（Protocol A、strict spnv3；一次一个域）：

```bash
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV lightbox/labels/lightbox.csv
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv
"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV synthetic/labels/validation.csv
```

- 运行后重点比较 H seed 2025：
  - Lightbox：`E_q*` 2.739549°、`E_t*` 0.01530、`E_pose*` 0.06312、fail30 50（0.742%）；
  - Sunlamp：`E_q*` 3.261023°、`E_t*` 0.01791、`E_pose*` 0.07482、fail30 19（0.681%）；
  - Synthetic（诊断）：`E_q*` 0.596417°、fail30 5。
- 同时记录：Peak 与 DARK 关键点误差；Median / P90 / P95 / P99；每帧 RMSE；J6；rescued / newly failed / persistent；不同旋转误差区间贡献；Params / FLOPs / latency / memory；`train/detail_*` 训练日志与首步/后续梯度行为。
- 不在本轮修改评测协议、不自动进入 Stage 5、不自动锁定方法；正式训练/测试/Probe 需用户明确确认。
