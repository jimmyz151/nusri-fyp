---
id: KB-02-001
title: SPNv2 → SPNv3 技术演进与论文锚点
category: 02_Literature
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-22
audience: [human, agent]
tags: [SPNv2, SPNv3, SPN_v3-S, heatmap, ViT, UDP, DARK, technical-evolution]
sources:
  - docs/zznet-knowledge/05_Experiments/legacy-spnv2.md
  - docs/zznet-knowledge/05_Experiments/baseline-s.md
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - experiments/legacy_spnv2/
  - experiments/legacy_spnv3/
related:
  - 05_Experiments/legacy-spnv2.md
  - 05_Experiments/legacy-spnv3.md
  - 03_Benchmarks/model-comparison.md
evidence_level: historical
---

# SPNv2 → SPNv3 技术演进与论文锚点

## 1. 主线演进

```text
2026-11 SPNv2 方向（EfficientDet / BiFPN / ConvNeXt / UDP / SegROI / GTBBox）
   ├─ 结论：检测框质量是当时主瓶颈；UDP 干净对照无收益；SegROI 未跑通
   ▼
2026-11/12 SPNv3 复现（ViT-B/16）
   v1 → v2（RoI 改 keypoint extent）→ v3（keypoint-RoI + σ=2 + 逐样本增强）
        → v4/v4.1–v4.6/v5（单变量与打包对照，最终 baseline v4.5）
   ▼
2026-12-13 zznet-S 冻结基线（DeiT III ViT-S/16 + ViTPose head）
   → 复现 SPNv3-S Table 8；冻结为方法研究对照
```

## 2. SPNv2（前史/已放弃）

- SPNv2 论文/代码方向：EfficientDet 风格 backbone + BiFPN + UDP 热图 + SegROI / GTBBox 分支。
- 关键经验：
  1. GT-box upper bound（`lightbox 0.069 / sunlamp 0.158` final_pose）显著优于当时的 self-trained baseline（0.153 / 0.270），说明 detector box quality 是当时主瓶颈，而不是 heatmap 精度；这直接支持后续 S 线先固定 Protocol A（GT RoI）做方法研究。
  2. UDP 重写必须与 baseline 用相同 BN 定义/训练 recipe；非干净对照曾得到 0.279 的假方向。
  3. 换 EfficientDet/ConvNeXt/BiFPN backbone 无收益；两阶段 SegROI 未跑通。
- 详见 [05_Experiments/legacy-spnv2.md](../05_Experiments/legacy-spnv2.md)。

## 3. SPNv3 论文（Park & D'Amico）与复现要点

- 论文：SPNv3（SPNv3-S / M / B），Table 8 报告 GT RoI 下 DARK / star-metric 结果。公开链接：<https://arxiv.org/html/2409.11661v2>（以当前可访问版本为准）。
- 论文 S（22.7M）：`E_q*` lightbox / sunlamp = **3.044° / 4.371°**；`E_t*` = 0.016 / 0.020；`E_pose*` = 0.069 / 0.097；为三次 single-model training 均值。
- 论文 M（39.6M）：2.595° / 4.158°；B（86.3M）：2.183° / 3.612°。
- 复现架构：DeiT III ViT-S/16（IN-22K → IN-1K）448 输入、ViTPose-style head、11×112×112 heatmap、σ=2、UDP/DARK、plain EPnP；22,725,003 params（与论文 22.7M 一致）。
- 复现设定中的**反推项**（论文未明写，已落地为固定配置）：
  - deconv kernel k4（k2 参数量 21,938,571，对不上 22.7M）；
  - head 初始化 `std=0.001`（照 ViTPose source）；
  - 增强参数（p=0.5、顺序、SomeOf n=5 等）；
  - 选权：固定第 30 轮 `model_final.pth.tar`（论文未说明）。
- 实际复现（三 seed 2025/2026/2027）：
  - lightbox `E_q*` 3.088 ± 0.106°（std `ddof=0`；`ddof=1` 为 0.130°），比论文 +1.44%，t=+0.72，统计不可分；
  - sunlamp 4.062 ± 0.090°（std `ddof=0`；`ddof=1` 为 0.110°），比论文 −7.1%，t=−6.0，优于论文；
  - 结论：“两域同时低于论文”未成立，但复现达成（lightbox 略高、sunlamp 更好）。

## 4. 关键组件来自哪里

| 组件 | 来源 / 作用 | 本项目证据 |
| --- | --- | --- |
| Keypoint-RoI（min/max box square ×1.2） | SPNv3 / baseline test protocol | v1→v3 lightbox 0.129→0.061；`04_Diagnostics/alignment.md` |
| σ=2 Gaussian + UDP/DARK | Huang UDP / DARK subpixel | 复现参数与 Table 8 对齐；`01_Foundations/udp-dark-heatmap.md` |
| Augmentation chain | RC_mix → DeepAugment CAE → style → 10-choose-5 | 来自 B 线成熟 recipe；D1/P3/P4 诊断 |
| ViTPose head | 2× deconv + LayerNorm2d + GELU + 1×1 | params 与论文一致；`01_Foundations/vit-vitpose.md` |
| B-line controls | GELU、eps、mask 等 | 见 `05_Experiments/baseline-b.md` |

## 5. 与后续方法线的连接

- S 线冻结后，方法线只改训练/模型/增强，不改 strict inference contract；`zznet_v1.1` 来自训练增强控制（`noflip`+`shift`）。
- 历史 negative 证据（keypoints、N2/N3、C1/C2、FG_LOCK）不是永久禁令；重开需新机制或可证伪形式，正式关闭需用户确认（见 `07_Decisions/closed-directions.md`）。
