---
id: KB-01-006
title: 训练增强与 D2 Local Exposure
category: 01_Foundations
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [augmentation, RC_mix, DeepAugment, CAE, style-augmentation, RandAugment, D2, local-exposure]
sources:
  - configs/active/zznet-S-baseline.yaml
  - src/dataset/transforms/build.py
  - src/dataset/transforms/local_exposure.py
  - src/utils/deepaugment.py
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
related:
  - 04_Diagnostics/alignment.md
  - 04_Diagnostics/illumination-d2.md
  - 05_Experiments/baseline-s.md
evidence_level: summary
---

# 训练增强与 D2 Local Exposure

## 1. Baseline 增强链

配置：`configs/active/zznet-S-baseline.yaml`（fixed control）。

```text
synthetic train image
  → GT RoI warp (448×448, K∈[1,1.5], center jitter ±10%, reflect101)
  → RC_mix (RANDCONV_MIX=True, RANDCONV_FIRST=True, p=0.5)
  → DeepAugment CAE (p=0.5; RESAMPLE_SCOPE='image'; RESAMPLE_PROB=0.05)
  → style augmentation (ONLINE_TEXTURE=True, BEFORE_AUGMENT=True, p=0.5)
  → Table-1 ops: SomeOf(n=5, replace=False) among 11 pixel ops
  → LocalExposure (only if configured, D2-A/D2-B)
  → ImageNet normalize (mean 0.485/0.456/0.406, std 0.229/0.224/0.225)
  → tensor
```

11 个 Table-1 ops（`src/dataset/transforms/build.py`）：`_randaugment_ops` 包含 brightness/contrast、solarize、sharpen、spatter、equalize、gamma、Box/RandomSunFlare 等（具体顺序与参数以代码为准）；`RANDAUGMENT_N=5`，`DEFAULT_FLARE=True`。

### 关键控制变量（Stage 3 对应）

| 键 | baseline 默认 | 作用 |
| --- | --- | --- |
| `AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP` | `False` | `noflip` 改为 `True`，禁止 CAE latent option 5 全局翻转 |
| `AUGMENT.DEEPAUGMENT.SHIFT_ONLY` | `True` | `shift` 改为 `False`，允许逐通道 latent shift |
| `DATASET.ROI.KEEP_KEYPOINTS` | `False` | `keep` 改为 `True`，保留出框 keypoint（不裁掉） |
| `AUGMENT.RANDCONV_MIX` | `True` | RC_mix 替换原 RandomConv |
| `AUGMENT.RANDCONV_FIRST` | `True` | RandomConv 在 DeepAugment/Style 之前 |
| `AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE` | `'image'` | per-image latent 重采样 |

`zznet_v1.1` = baseline + `SKIP_GLOBAL_FLIP=True` + `SHIFT_ONLY=False`（见 `05_Experiments/baseline-s.md`）。

## 2. DeepAugment CAE 诊断要点

- CAE 在 448 crop **之后**运行；关键点/heatmap target 不经过 CAE，没有坐标重采样。
- D1 对齐审计（v1）：option 8（shift-only，开启）的纹理位移中位数 `3.57 px`（p95 3.92）；option 5 全局翻转位移 `130.9 px`（翻转非平移）。v1.1 的 `noflip+shift` 把 option 8 位移降到 `0.18 px`，全局翻转实际触发率为 0。
- 这说明 shift 是增强纹理位移（分布变量），不是标签错位；`shift`/`noflip` 对真实域影响见 Stage 3 结果。
- FG_LOCK 把增强限制在前景 mask 内，lightbox 崩坏（`E_q*` 28.89°，fail30 26.62%），见 `05_Experiments/preprocess-line.md`。

## 3. D2-A / D2-B 几何感知局部曝光

实现：`src/dataset/transforms/local_exposure.py:LocalExposure`；只在 synthetic train 启用，推理路径零改动。

- 输入：448 crop + 与 RGB 同 affine 的 Legrand surface mask（0=background，1..6=visible physical surfaces）。
- 三个独立 RNG substream：`region`（gate/light direction/surfaces/roles）、`exposure`（shadow/highlight gain/bias/gamma/sigma）、`shape`（仅 D2-A low-frequency random field）。
- **D2-B (`REGION surface`)**：在选中的真实物理表面 mask 上施加成对 shadow/highlight；按 2D light direction 排序角色，soft mask 3σ finite support。
- **D2-A (`REGION random`)**：保持选中表面的面积、角色与曝光参数，但在可见机身 `surface_map>0` 内阈值化低频 random field 生成 area-matched 随机区域；与 D2-B 只差区域几何。
- 审计（`04_Diagnostics/illumination-d2.md`）：触发 151/512 = 29.49%；区域面积/亮度/梯度等逐像素匹配；D2-B 区域更紧致/单连通（solidity 0.978 vs A 0.773）。
- 训练结果：D2-B 三 seed `E_q*` 2.860/3.425（LB/SL），Sunlamp 稳定改善、Lightbox CI 含 0、干净合成退化 +5.1%；D2-A 仅在压力集好，干净合成/Lightbox 退化。用户 2026-12-18 暂缓 D2-B lock。

## 4. 训练预算与超参

| 项 | 值 |
| --- | --- |
| Optimizer | AdamW，lr `1e-3`，wd `1e-4`，eps `1e-4` |
| Scheduler | warmup 1 epoch + cosine |
| Epochs / batch | 30 / 32 |
| AMP | BF16（配置键 `FP16`） |
| Clip grad norm | 1.0 |
| Train / val | synthetic train 47,966；val 10% 截断至 1,184 frames（仅曲线） |
| 选权 | zznet-S 固定 `model_final`（第 30 轮）；B 线历史用 `model_best` |

> 训练期 1,184 帧比全量 synthetic 乐观 19–23%，验收必须用全量 11,994；所有报告数字来自三域全量测试，不来自 `val/*`。
