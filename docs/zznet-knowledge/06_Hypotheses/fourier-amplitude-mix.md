---
id: KB-06-019
title: MiDGeom-FourierMix：训练期傅里叶幅度混合
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-26
updated: 2026-12-26
audience: [human, agent]
tags: [stage4, midgeom-fourier-mix, fourier, amplitude-mix, data-augmentation, implementation]
sources:
  - configs/active/zznet-S-midgeom-fourier-mix.yaml
  - configs/active/zznet-S-midgeom-camera.yaml
  - src/dataset/transforms/fourier_mix.py
  - src/utils/style_pipeline.py
  - src/config/default.py
  - src/tools/diagnostics/verify_midgeom_fourier_mix.py
  - results/diagnostics/midgeom_fourier_mix_verify/summary.json
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 06_Hypotheses/novelty-review.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# MiDGeom-FourierMix：训练期傅里叶幅度混合

## 0. 状态与结论先行

- **仅交付实现、配置与无数据工程自检**。未启动训练、正式测试、真实数据 Probe、子集评估或单 epoch 试跑；未改 `README.md`，未写入训练/测试数字；未进入 Stage 5，未锁定方法。
- 唯一直接对照：发布版 `zznet_v2`（MidGeom-B）seed 2025 `zznet-S_baseline_v1.9_midgeom_camera_261219_seed2025`（LB `E_q*` 2.723277° / `E_t*` 0.01594 / `E_pose*` 0.06347 / fail30 52；SL 3.483873° / 0.01761 / 0.07842 / 26；SY `E_q*` 0.585053° / fail30 4）。
- 父配置：`configs/active/zznet-S-midgeom-camera.yaml`；新配置 `configs/active/zznet-S-midgeom-fourier-mix.yaml` 相对父配置的有效差异仅 `EXP_NAME` 与 `AUGMENT.FOURIER_MIX.ENABLE`。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_fourier_mix_261226_seed2025`。已检查 `experiments/`、`checkpoints/`、`logs/`、`results/` 无同名项。
- 工程自检：`src/tools/diagnostics/verify_midgeom_fourier_mix.py` **16/16 通过**（`results/diagnostics/midgeom_fourier_mix_verify/summary.json`，`cuda:0`）；仅用人工张量与配置文件，不读 SPEED+ 原始数据。
- 推理路径、Params、FLOPs 与 latency 不变（仅训练期像素增强）；模型结构、损失、优化器和已有增强链均保持不变。

## 1. 研究假设

> 跨域失败包含光照/材质差异导致的幅度谱分布偏移。在 448×448 RoI 裁剪后、原增强链之前，将同 batch 另一张合成训练图像的幅度谱以较小权重 `λ ≤ 0.5` 混入源图，同时保留源图相位与全部几何标签，可在不改变源图内容结构、不引入目标域数据的前提下增加幅度谱多样性，提升模型对 Lightbox / Sunlamp 光照与纹理偏移的稳健性；预期两真实域 `E_q*` 与 `fail30` 主要受益，Synthetic 可能因分布扰动略退。

- Setting / inference contract：Protocol A（GT RoI ×1.2）、448×448 输入、11 点、112×112 热图、UDP/DARK、plain EPnP、单模型单次前向；推理不执行该操作，评测协议不变。
- 失败模式/可测签名：真实域 `E_q*` 与 `fail30` 均下降；特别在大幅度谱域差异（强光/阴影）帧上检验，而非仅合成域。
- Competing mechanisms：额外训练正则/增强强度、单纯模糊或亮度变化、随机混合造成的局部纹理噪声、合成域过拟合。无训练结果前不能归因，也不宣称首次提出（频率域混合与傅里叶域数据增强已有先例，novelty 暂记 `insufficient-search`）。

## 2. 固定父模型与不变项

- 严格复制 `zznet-S-midgeom-camera.yaml`（`zznet_v2` / MidGeom-B）：DeiT III ViT-S/16、448×448 输入、Block 10 44 通道训练专用 3D 相机方向辅助头（`L_total = L_main + 0.1 * L_aux`）、推理仅 Backbone + 原 ViTPose 热图头。
- 优化器（AdamW、LR 1e-3、cosine、warmup 1、WD 1e-4、BF16、CLIP_GRAD_NORM 1.0）、30 epochs、batch 32、Synthetic-only、seed 2025、`AUTO_RESUME False`、初始化/预训练权重均不变。
- 不引入：目标域图像、额外教师、第二次前向、一致性损失、局部纹理噪声、额外频带策略；不改求解器、解码、协议或其它模型分支。

## 3. Fourier Amplitude Mix 定义与实现

实现：`src/dataset/transforms/fourier_mix.py`，由 `src/utils/style_pipeline.py: StyleBeforeAugment._prepare` 在 448×448 RoI 裁剪 batch 上、`_apply_randconv`（RC_mix）之前调用；仅训练期生效。

对每张源图 `x_i`（NCHW uint8）：

1. 独立判定执行：`prob = 0.5`；不执行则保持原图像素完全不变。
2. 执行时从**当前 Synthetic Training Batch** 的其余 `B-1` 张图中均匀选一张供体 `x_j`（`j != i`），并采样 `λ ~ Uniform(0, 0.5)`；供体始终取原始 batch（混合前）像素，两张互选时不顺序污染。
3. 逐通道二维 FFT：
   - `F_i = FFT(x_i)`，`F_j = FFT(x_j)`
   - `A_mix = (1 - λ)|F_i| + λ|F_j|`
   - `F_mix = A_mix × exp(j × angle(F_i))`
   - `x_mix = Real(IFFT(F_mix))`
4. uint8 路径对 `x_mix` 做 `clamp(0, 255)` 与 round 后写回；未选中样本逐位不变。

标签处理：只替换源图 `images[i]`，不修改 `targets` 中 `keypoints`、`boundingbox`（RoI）、`heatmap`、`direction`、`surface_map` 等任何字段；源图像的全部标签、关键点、掩码与 RoI 信息保留。

随后进入未修改的原增强链：`Fourier Amplitude Mix → RC_mix → DeepAugment → Style → SomeOf(5) → D2-B → Normalize`（配置打印顺序同步更新）。

## 4. 独立随机数流

- `sample_fourier_mix_plan` 对每张图以独立盐值 `FOURIER_MIX_STREAM_SALT = 0x46554D58` 派生 `(seed, batch_idx, image_idx)` 种子并创建局部 `np.random.RandomState`；不消费全局 `random` / `numpy` / `torch` RNG，也不使用 `StyleBeforeAugment.gate_rng`。
- `apply_fourier_amplitude_mix` 只使用 `torch.fft` 与确定性张量运算，不消费 RNG。
- RC_mix 的逐图种子公式、DeepAugment/Style 门控 `gate_rng`、像素 worker 种子顺序均未改变；自检验证插入 Fourier Mix 不改变原增强抽样（全局 RNG 状态、门控 RNG 状态、未选中图像 RC_mix 输出逐位一致）。

## 5. 配置隔离

`configs/active/zznet-S-midgeom-fourier-mix.yaml` 相对 `configs/active/zznet-S-midgeom-camera.yaml` 的加载后有效配置差异仅：

| 字段 | 父配置 `zznet_v2` | MiDGeom-FourierMix |
| --- | --- | --- |
| `EXP_NAME` | `zznet-S_baseline_v1.9_midgeom_camera_261219_seed2025` | `zznet-S_baseline_v2_midgeom_fourier_mix_261226_seed2025` |
| `AUGMENT.FOURIER_MIX.ENABLE` | `False`（默认） | `True` |

新增默认键：`AUGMENT.FOURIER_MIX.ENABLE=False`、`PROB=0.5`、`LAMBDA_MIN=0.0`、`LAMBDA_MAX=0.5`；校验概率在 `[0,1]`、`0 <= LAMBDA_MIN <= LAMBDA_MAX <= 1`，且启用时必须存在 style-first 延迟增强流水线（DeepAugment 或 `ONLINE_TEXTURE_BEFORE_AUGMENT`）。父配置与历史 baseline 保持 `FOURIER_MIX.ENABLE=False`。

## 6. 无数据工程自检

`src/tools/diagnostics/verify_midgeom_fourier_mix.py` **16/16 通过**，覆盖：

- 配置有效 diff 仅 `EXP_NAME` + `FOURIER_MIX.ENABLE`，raw YAML 四个 `FOURIER_MIX` 字段正确，父配置/历史 baseline 关闭；
- 非法概率、非法 λ 区间、缺少 style-first 流水线被拒绝；
- 采样可复现、按 batch 变化、逐图激活率约 0.5（20,000 样本）、λ 范围 `[0, 0.5]`、供体必为同 batch 另一张图、`B<=1` 不执行；
- 采样与 FFT 不消费全局 RNG，`gate_rng` 状态不变，RC_mix 抽样流及未选中图像 RC_mix 输出不变；
- 浮点输出对独立 NumPy float64 参考的最大误差 `<1e-4`，幅度谱混合与源相位保留误差达标，`λ=0` 恢复源图，未选中样本逐位不变，互选供体按混合前 batch 同时计算；
- uint8 路径与参考四舍五入结果最大差 ≤1，未选中样本逐位不变，不合法 plan/自供体被拒绝；
- `StyleBeforeAugment._prepare` 调用顺序确认为 Fourier Mix 先于 RC_mix，全部 targets 字段逐位保留，`batch_idx` 正常递增。

## 7. 拟执行命令（未启动，需用户确认）

```bash
export CFG=configs/active/zznet-S-midgeom-fourier-mix.yaml
export EXP=zznet-S_baseline_v2_midgeom_fourier_mix_261226_seed2025
export GPUS=0
# 后台包装见 docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md §4
$PY src/train.py --cfg $CFG EXP_NAME $EXP SEED 2025 AUTO_RESUME False VERBOSE True
```

- 仅 seed 2025；三域全量测试在训练完成后按 `model_final.pth.tar`、Protocol A + strict spnv3 运行；不自动补 seed、不自动锁定或关闭任何方向。
