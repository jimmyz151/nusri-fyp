---
id: KB-01-000
title: 01_Foundations 基础理论索引
category: 01_Foundations
type: index
status: active
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [foundations, camera, pose, EPnP, UDP, DARK, ViT, augmentation]
sources:
  - src/utils/roi.py
  - src/utils/postprocess.py
  - src/utils/metrics.py
  - src/dataset/target_generators/heatmap_generator.py
  - src/nets/backbones/vitpose.py
  - src/nets/heads/vitpose.py
related:
  - 01_Foundations/camera-and-roi.md
  - 01_Foundations/pose-and-metrics.md
  - 01_Foundations/epnp-solver.md
  - 01_Foundations/udp-dark-heatmap.md
  - 01_Foundations/vit-vitpose.md
  - 01_Foundations/augmentation.md
evidence_level: summary
---

# 01_Foundations 基础理论索引

本目录解释 zznet 依赖的 imaging geometry、pose representation、heatmap decoding 与 ViT backbone。内容是对实现和论文的导读，不改变 `08_Protocol/` 的评测口径。

| 文件 | 主题 | 关键问题 |
| --- | --- | --- |
| [camera-and-roi.md](camera-and-roi.md) | 相机模型与 GT RoI | 448 输入如何从原图得到？投影/反投影与边界如何处理？ |
| [pose-and-metrics.md](pose-and-metrics.md) | 姿态表示与指标公式 | quaternion double cover、`E_q*`、`E_t*`、`E_pose*`、`fail30` 如何定义？ |
| [epnp-solver.md](epnp-solver.md) | EPnP 与 solver contract | 11 点如何进入 plain EPnP？为什么禁止筛选/RANSAC？ |
| [udp-dark-heatmap.md](udp-dark-heatmap.md) | UDP/DARK 热图 | 11×112×112 热图如何编码、峰值如何解码到 448 像素？ |
| [vit-vitpose.md](vit-vitpose.md) | ViT/ViTPose 架构 | DeiT III ViT-S/16 + ViTpose head 的结构、字段与成本 |
| [augmentation.md](augmentation.md) | 数据增强与 D2 local exposure | RC_mix → CAE → style → Table-1 ops 的执行顺序与边界 |
| [pose-and-metrics.md](pose-and-metrics.md) | 指标与统计的衔接 | 指标定义见 08 协议；本目录给出公式与直觉 |

## 关键约定

- **Coordinate frame**：原图 1920×1200 → GT RoI（keypoint box × 1.2）→ 448×448 crop；GT 关键点与预测均先映射到原图，再进 PnP。
- **Heatmap scale**：UDP 使用像素间隔 `(size - 1)`，112×112 heatmap 对应 448 输入；1 heatmap cell = `447/111 = 4.027 px`。
- **No hidden filtering**：strict spnv3 下所有 11 个峰值都进入解算，不按 heatmap confidence 筛选、不拒绝样本、不 RANSAC。
- **GT RoI caveat**：test crop 由 GT pose 构造；`E_t*` 由 EPnP 解出，但不是独立 full-image translation 指标（见 `08_Protocol/evidence-boundaries.md`）。
