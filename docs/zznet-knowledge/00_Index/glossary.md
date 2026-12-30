---
id: KB-00-004
title: 术语、符号与单位
category: 00_Index
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-30
audience: [human, agent]
tags: [glossary, metrics, notation, units]
sources:
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - src/AGENTS.md
  - src/utils/metrics.py
  - src/engine/inference.py
related:
  - 08_Protocol/evaluation-and-statistics.md
  - 01_Foundations/pose-and-metrics.md
evidence_level: summary
---

# 术语、符号与单位

> 中文解释 + English technical terms；涉及报告数字时一律按本表单位。

## 指标

| 符号 / 术语 | 含义 | 单位 / 方向 | 备注 |
| --- | --- | --- | --- |
| `E_q` / `E_q*` | mean rotation error / mean rotation error after HIL zeroing | degree（°），↓ 越低越好 | 主精度指标；正式口径按 `E_q*` |
| `e_q` | 单帧 angular error，double-cover quaternion distance | rad / degree | `e_q = 2 arccos(min(1, |<q̂,q>|))` |
| `E_t` / `E_t*` | translation error / HIL-zeroed translation error | normalized（无量纲） | 按 `e_t = ||t̂ - t||_2`、`ē_t = e_t / ||t||_2`；主表用 `E_t*` |
| `E_pose*` | pose completeness score | dimensionless | `e_q*[rad] + ē_t*`，再取均值；与 `E_q*` 并列报告 |
| `fail30` | severe failure event share | % / share（↓） | 原始 angular error `>30°` 的帧占全量 `N` 的比例；不是 HIL 阈值事件 |
| `>10°` / `>150°` | tail descriptors | share / count | 只作描述，不作为预登记主终点 |
| median | 中位数 angular error | degree | 用于解释均值与尾部，不替代均值比较 |
| `reject` | rejected frames | count | strict spnv3 下应为 0；不得从分母剔除 |
| `n` | denominator | frames | rejections、failed solves、non-finite outputs count as failures and stay in `n` |

## 定位与机制诊断

| 术语 | 定义 | 单位 |
| --- | --- | --- |
| PCK@x px | percentage of correct keypoints within x pixels in 448 input coordinates | % |
| PCK@0.05 / @0.02 | normalized by crop long side `L_i` | % |
| per-frame point-set RMSE | RMSE over the 11 keypoint errors of one frame | px |
| J6 | ≥6 keypoints with error >10 px in one frame | event / share |
| J6 × F30 | 2×2 cross table of multi-point miss and severe pose failure | counts |
| candidate peak spacing / R@1 / R@3 | candidate rank recall within 8 / 10 px neighborhood | % |
| `E_loc` | localization error of decoded keypoints | px |
| `E_shift` | localization error change under spatial shift | px |
| `grazing` / near-side | `edge_angle >= 85°` / `depth_gap < 0.02 m` | deg / m |

## 数据集与协议

| 术语 | 含义 |
| --- | --- |
| SPEED+ | benchmark with `synthetic` train/validation, `lightbox`, `sunlamp` HIL domains |
| Lightbox / Sunlamp | public HIL test domains；已被用于 probes，非 blind test |
| SHIRT | external trajectory dataset (ROE1/ROE2)，sealed until method freeze |
| SPEED-UE-Cube | second spacecraft structure (3U CubeSat)；须重定义点集并重训 |
| Protocol A | GT RoI；11 GT points min/max box → square → ×1.2 → 448 warp；主表协议 |
| Protocol B | perturbed RoI（shift/scale），reserved，未实现 |
| Protocol C | predicted RoI（frozen detector），reserved，未实现 |
| standard solver | all 11 points + plain EPnP，无过滤/拒绝/RANSAC |
| expanded solver | multi-candidate / weighted / refinement，单列，不进主表 |
| GT RoI | test crop built from ground-truth pose；target position/scale normalized by GT |
| strict spnv3 | strict evaluation path: all peaks, UDP/DARK, plain EPnP, reject off |

## 模型与训练

| 术语 | 含义 |
| --- | --- |
| `zznet-S-baseline` | frozen control，DeiT III ViT-S/16 + ViTPose heatmap head，22,725,003 params |
| `zznet_v1.1` | frozen baseline + `noflip` + `shift`；3-seed reference |
| `D2-A` / `D2-B` | 历史代号；对应 `d2-random-exposure` / `d2-surface-exposure` |
| `model_final` | last epoch weight；zznet-S reported weight |
| `model_best` | synthetic-validation best weight；historical B-line reported weight，S line diagnostic only |
| CAE | DeepAugment Contrastive Auto-Encoder latent mutation |
| UDP / DARK | Unit/Directional ... heatmap encoding and sub-pixel decoding（Huang et al.） |
| EPnP | Efficient Perspective-n-Point solver |
| `MODE=baseline` | strict single heatmap model path |
| `MODE=research` | model design allowed; protocol remains strict spnv3 |
| `d2 / p5 / p7 / ...` | diagnostic or stage-4 arm IDs；见 `04_Diagnostics/` |

## 方法臂命名（2026-12-23 起）

新臂、新配置、新讨论用 **方法系列名 + 机制描述**，不再新造单字母代号。已落盘的 `EXP_NAME`、配置文件名、实验目录保持历史名称；指向已完成跑次时写磁盘 ID，讨论机制时用下表新名。规则见 `experiments/AGENTS.md` §5。

| 历史代号 | 新名 | 机制 |
| --- | --- | --- |
| `D2-A` | `d2-random-exposure` | 随机区域局部曝光增强 |
| `D2-B` / v1.9 | `d2-surface-exposure` | 表面对齐局部曝光增强 |
| MidGeom-A / `midgeom_fixed` | `midgeom-fixed-direction` | Block 10 固定本体方向同容量对照 |
| MidGeom-B / `zznet_v2` | `midgeom-camera-direction` | Block 10 相机系 3D 方向中间监督；现为 `zznet_v2.2` 的 parent 对照 |
| MidGeom-H / `zznet_v2.2` | `midgeom-all12-projection` | 12 层独立投影后拼接；2026-12-30 定为当前方法线基线 |
| MidGeom-C | `midgeom-spatially-weighted` | 空间加权方向损失 |
| MidGeom-D | `midgeom-viewpoint-direction` | 视点对齐方向参考系 |
| MidGeom-F | `midgeom-balanced-depth` | 12 层均衡深度采样 |
| MidGeom-G | `midgeom-learnable-fusion` | 12 层可学习标量融合 |
| MidGeom-I | `midgeom-deepest-projection` | 同容量、全部读 Block 12 |
| MidGeom-M | `midgeom-mean-delta-projection` | 层均值 + 相邻层增量投影 |
| MidGeom-N | `midgeom-grad-projection` | 主任务引导辅助梯度投影 |
| MidGeom-O | `midgeom-global-outer-product` | 方向损失全局外积项 |
| dense P | `dense-fragment-correspondence` | 单图表面碎片稠密对应 |
| Joint-Q | `joint-failure-suppression` | 联合关键点失效抑制损失 |
| pair-R | `pair-shared-assignment` | 近似对称点共享位置与身份分配 |
| pair-S | `pair-dynamic-position` | 上下文条件化共享位置 |
| pair-T | `pair-all12-direction` | pair 头 + 12 层方向监督 |

## 统计与判断

| 术语 | 含义 |
| --- | --- |
| paired bootstrap | same frames paired by filename；fixed seed，10,000 resamples，report diff + 95% CI |
| exact McNemar | paired binary failure events (rescued / newly failed) |
| Holm correction | family-wise error control across endpoints (0.05) |
| `ddof=0` / `ddof=1` | population / sample standard deviation；旧表 `ddof=0`，新统计 `ddof=1` |
| common improvement | only when all four domain × primary-endpoint diffs are negative |
| evidence boundary | 哪些结论可写、哪些只能收缩或写 `missing`；见 `08_Protocol/evidence-boundaries.md` |

## 单位速查

- 角度：degree（报告）、radian（公式与部分内部字段）；比较前统一。
- 平移：`E_t*` normalized / dimensionless；原始 `E_t` 为 metre。
- 热图 / 图像：crop pixel（448 坐标系）与 heatmap cell（112 坐标系，1 cell = 4.027 px UDP scale `447/111`）。
- 相对误差：百分比仅用于相对变化；绝对分数保留原始精度。
- 缺失数字一律写 `missing`；不使用 `0` 代替。
