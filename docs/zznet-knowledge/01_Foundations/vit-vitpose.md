---
id: KB-01-005
title: ViT 骨干与 ViTPose 热图头
category: 01_Foundations
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [ViT, DeiT-III, ViT-S/16, ViTPose, deconv, LayerNorm2d, Params, FLOPs]
sources:
  - src/nets/backbones/vitpose.py
  - src/nets/heads/vitpose.py
  - configs/active/zznet-S-baseline.yaml
  - docs/zznet-knowledge/05_Experiments/baseline-s.md
related:
  - 01_Foundations/udp-dark-heatmap.md
  - 05_Experiments/baseline-s.md
  - 05_Experiments/legacy-spnv3.md
evidence_level: summary
---

# ViT 骨干与 ViTPose 热图头

## 1. Backbone：DeiT III ViT-S/16

| 属性 | 值 |
| --- | --- |
| 模型 | DeiT III ViT-S/16（IN-22K → IN-1K） |
| 权重 | `checkpoints/pretrained/deit3_small_patch16_224_in22k_ft_in1k.pth`（SHA-256 校验；timm `.safetensors` 为替代源） |
| 输入 | 448×448 → patch 16 → 28×28 tokens（196 patch + 1 CLS） |
| 维度 | 384，12 blocks，6 heads，MLP hidden 1536，GELU，LayerScale |
| 位置插值 | `POS_EMBED_ANTIALIAS=True`（timm resample，测试/训练保持一致） |
| 输出 | 1/16 feature map `1×384×28×28`；`VIT_BACKBONE` 支持 `timm` / `torchvision` |
| 校验 | `_verify_small` 检查 dim、patch、12 blocks、6 heads、GELU、pos_embed 14×14 等，防止误载 DeiT/自定义 ViT |

历史对照：
- B 线为 DeiT III ViT-B/16（~86M）；与 S 线共享增强、σ=2、per-sample gating、UDP/DARK decode。
- keypoints 线为 ViT-B/16 或 DINOv3 ViT-B / ViT-S；由于 backbone/scale/recipe 不同，分数只作机制经验，不能直接进 S 主表。
- SPNv3 论文 S/M/B：22.7M / 39.6M / 86.3M；本仓库冻结 S 线 22,725,003 params。

## 2. Heatmap head：ViTPose-style

实现：`src/nets/heads/vitpose.py:ViTPoseHead`。

| 层 | 配置（baseline） | 说明 |
| --- | --- | --- |
| `deconv1` | `ConvTranspose2d(384, 128, kernel=4, stride=2, padding=1, bias=False)` | 28×28 → 56×56 |
| `norm1` / `act1` | `LayerNorm2d(128)` + `GELU` | batch-agnostic，不用 BatchNorm |
| `deconv2` | `ConvTranspose2d(128, 128, kernel=4, stride=2, padding=1, bias=False)` | 56×56 → 112×112 |
| `norm2` / `act2` | `LayerNorm2d(128)` + `GELU` | |
| `head` | `Conv2d(128, 11, kernel_size=1)` | 11 heatmaps |

- **初始化**：ViTPose 风格 `normal_(std=0.001)` for deconv1/deconv2/head，bias 为 0（若启用）。这是反推项（论文未写）。
- **kernel 4 vs 2**：k4 会混合相邻 token，参数量 22,725,003 对齐论文 22.7M；k2 为 21,938,571（历史对照）。
- **参数量组成**：backbone 21,674,496 + head 1,050,507 = 22,725,003。FLOPs `48,070,150,144`（`cost.json`）；latency `missing`（同条件未测）。
- **推理接口**：`HEAD=['heatmap']`，只输出 11 heatmaps；辅助头若在 `MODE=research` 保留于 forward 中，成本必须计入。

## 3. 层次与诊断线索

- Backbone 输出 28×28 token；ViT-S patch grid 固定 28×28。N3-A 想换 28/56/112 多尺度头，但底层 token grid 没有更多浅层细节（见 `07_Decisions/closed-directions.md`）。
- P8/P10/P12 诊断（v1.1 seed 2025）：
  - 身份错配不是主瓶颈（clean PCK@10 ~99.24%，Hungarian/匹配提升 <0.01 pp）。
  - 误差有较强刚体结构（非刚体残差 ~35–50%），大误差更像整体错误刚体位姿。
  - 末段 backbone（Block 10–12）表征在 `overexpose_shadow` 下退化最明显；特征漂移与误差相关（deconv2 ρ≈0.95），但只作机制线索，不能反推因果。
- P6 逐层 decodability 诊断（v1.1 seed 2025，固定 lightweight Probe，30 epochs）：clean 全量 PCK@10 随深度单调上升 block2 39.5% → block6 76.5% → block8 88.0% → block10 97.3% → block12 99.3%；Block 12 Probe `E_q` 0.581°、fail30 0.033%。逐层错误嵌套，GT 逐点选层 Oracle 仅把 `E_q` 降到 0.444°。

## 4. 代码地图

| 路径 | 作用 |
| --- | --- |
| `src/nets/backbones/vitpose.py` | ViTPoseBackbone、权重加载与 `_verify_small` |
| `src/nets/heads/vitpose.py` | ViTPoseHead、初始化、loss 接口 |
| `src/nets/heads/vitpose_fuse.py` | 研究用多深度/多尺度融合头（N2/N3 等） |
| `src/nets/layers/norm.py` | `LayerNorm2d` |
| `src/nets/build.py` | `build_spnv2` 模型工厂（strict baseline 校验） |
