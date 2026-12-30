---
id: KB-00-002
title: 项目全貌：跨域航天器位姿估计与 zznet
category: 00_Index
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-30
audience: [human, agent]
tags: [overview, spacecraft-pose, SPEED+, heatmap, EPnP, cross-domain]
sources:
  - README.md
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - docs/zznet-knowledge/05_Experiments/baseline-s.md
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
related:
  - 00_Index/current-state.md
  - 05_Experiments/baseline-s.md
  - 08_Protocol/research-protocol.md
evidence_level: summary
---

# 项目全貌：跨域航天器位姿估计与 zznet

## 一句话

给定已知三维结构和单张 RGB 图像，只用 **synthetic pose data** 训练，在**单次前向、11 点热图解码、plain EPnP** 的固定推理契约下，降低 Lightbox / Sunlamp 的 `E_q*`（mean rotation error, degrees）与 `fail30`（raw angular error >30° share），并如实报告 `E_t*`、`E_pose*`、Params、FLOPs、latency。

## 研究问题

- **Setting**：SPEED+ benchmark，spacecraft pose estimation（6D pose）。
- **Input**：单张 RGB 图像 + 已知 3D 结构 + camera intrinsics；协议 A 使用 GT RoI（11 个 GT keypoint 外接框 → 正方形 → ×1.2 → 448×448 warp）。
- **Method line contract**：一次前向、11×112×112 heatmap、Huang UDP/DARK 亚像素解码、plain EPnP；不筛点、不拒识、不 RANSAC。
- **目标**：cross-domain generalization（Lightbox / Sunlamp），不是拟合 synthetic stress 或人工 highlight/shadow 分布。
- **冻结对照**：`zznet-S-baseline`（`zznet-S_baseline_v1_261213`，seeds 2025/2026/2027）。
- **方法线参考**：`zznet_v1.1` = frozen baseline + `noflip` + `shift`（三 seed）。
- **当前方法线基线 `zznet_v2.2`（MiDGeom-H，2026-12-30 更新）**：`zznet_v2` MidGeom-B + 12 层独立投影后拼接（三 seed；推理不变）。`zznet_v2` 与 `D2-B` 保留为 parent / 历史对照。

## 技术主线

```mermaid
flowchart LR
    SPNv2[SPNv2 direction<br/>EfficientDet / BiFPN / ConvNeXt<br/>abandoned] --> SPNv3[SPNv3 ViT-B<br/>v1-v5]
    SPNv3 --> Bline[B line zznet_baseline<br/>ViT-B/16, final_pose 0.06139 / 0.08228]
    Bline --> Key[keypoints line<br/>seg-aided v1-v9.2, negative/flat]
    Bline --> Pre[preprocess line<br/>FG_LOCK negative]
    Bline --> Sline[S line zznet-S<br/>ViT-S/16, frozen control]
    Sline --> V11[zznet_v1.1<br/>noflip + shift, 3 seeds]
    V11 --> Stage4[Stage 4 arms<br/>C1/C2 negative, N2/N3 negative<br/>K1 paused, D2-B parent recipe<br/>MidGeom-B = zznet_v2 current recipe]
```

## 当前系统组成

| 组件 | 现状 | 证据 |
| --- | --- | --- |
| Backbone | DeiT III ViT-S/16（IN-22K → IN-1K），448 input，28×28 tokens | `configs/active/zznet-S-baseline.yaml`、`01_Foundations/vit-vitpose.md` |
| Heatmap head | ViTPose-style deconv head（k4/stride 2/pad 1，128 mid，LayerNorm+GELU，1×1 out），输出 11×112×112 | `src/nets/heads/vitpose.py` |
| Decode | UDP encoding（σ=2）+ all-channel peaks + UDP/DARK 亚像素 + plain EPnP | `src/utils/postprocess.py`、`01_Foundations/udp-dark-heatmap.md` |
| Training | AdamW 1e-3 / wd 1e-4，30 epochs，batch 32，BF16，augmentation 链 | `05_Experiments/baseline-s.md` |
| Params / FLOPs | 22,725,003 / 48,070,150,144 FLOPs（baseline & v1.1）；延迟 `missing` | `cost.json` |
| Data roles | Synthetic train 47,966 / validation 11,994；Lightbox 6,740；Sunlamp 2,791；SHIRT sealed | `03_Benchmarks/speed-plus.md`、`08_Protocol/evidence-boundaries.md` |

## 关键数字快照（截至 2026-12-18）

| 版本 | Lightbox `E_q*` ↓ | Sunlamp `E_q*` ↓ | Lightbox `fail30` ↓ | Sunlamp `fail30` ↓ | 状态 |
| --- | ---: | ---: | ---: | ---: | --- |
| Paper SPNv3-S (Table 8) | 3.044° | 4.371° | missing | missing | 参照 |
| Frozen baseline（3-seed mean, ddof=0） | 3.088 ± 0.106° | 4.062 ± 0.090° | 0.964% | 1.433% | 冻结对照（`ddof=1`：`E_q*` ±0.130° / ±0.110°） |
| `zznet_v1.1`（3-seed mean, ddof=1） | 2.9423 ± 0.1173° | 3.9679 ± 0.1719° | 0.816% | 1.230% | 方法线参考 |
| D2-B / v1.9（3-seed mean, ddof=1） | 2.860 ± 0.043° | 3.425 ± 0.040° | 0.791% | 0.896% | v2 parent recipe / 对照 |
| `zznet_v2` MidGeom-B（3-seed mean, ddof=1） | 2.7444 ± 0.0232° | 3.4035 ± 0.0854° | 0.712% | 0.884% | 当前方法线配方（未正式 lock） |

> 完整数字、CI、逐 seed 与证据边界见 [current-state.md](current-state.md) 与 [evidence-boundaries.md](../08_Protocol/evidence-boundaries.md)；实验原始 CSV 在 `experiments/baseline_s/`。

## 仓库地图

```text
AGENTS.md                    当前研究目标、安全边界与文档导航
README.md                    对外目标、当前状态、快速使用（更新需用户明确要求）
docs/zznet-knowledge/        本知识库（长期科研资产，唯一 docs 目录）
docs/zznet-knowledge/00_Index/current-state.md  当前状态、数字、风险与证据边界（现行）
docs/zznet-knowledge/10_Archive/  旧计划、审查、清单、路径对照与完整诊断报告（归档，只读）
experiments/                 按线路分类的实验记录：config.yaml + metrics.csv + notes.md
experiments/probes/          探针记录
configs/active/              当前主线、诊断、外部评测配置
configs/archive/             按线路归档的只读 YAML 快照
src/nets|dataset|engine|...  模型、数据、训练、测试与共享实现
src/tools/                   训练/测试/编排/服务工具
src/tools/diagnostics/       统一诊断、探针与审计脚本
results/                     逐帧结果、TensorBoard、诊断输出（不入库）
checkpoints/ logs/           权重与运行日志（不入库）
```

## 数据与验证职责（速览）

| 数据 | 角色 | 约束 |
| --- | --- | --- |
| Synthetic Train（47,966） | 训练与辅助标签构造 | HIL labels/images/statistics never enter training |
| Synthetic Validation（11,994） | 方法开发、收敛、合成机制诊断 | 训练期 10% 切片（1,184 帧）只用于曲线，不能替代全量 |
| Synthetic stress / perturbation sets | 验证特定失效机制、解释模型行为 | 辅助诊断，无否决权，不单独支持迁移主张 |
| Lightbox / Sunlamp（HIL） | 评价真实跨域效果 | 已被用于 probes，不是 blind test；须披露 HIL contact |
| SHIRT ROE1/ROE2 | 方法冻结后的独立外部验证 | Sealed until freeze；仅支持 same-target trajectory transfer |
| SPEED-UE-Cube | 第二目标结构迁移 | 重定义 point set 并重训 baseline/method，单列 |

## 相关入口

- 当前状态与待决策：[current-state.md](current-state.md)
- 术语与单位：[glossary.md](glossary.md)
- 实验目录与教训：[05_Experiments/README.md](../05_Experiments/README.md)
- 诊断机制：[04_Diagnostics/README.md](../04_Diagnostics/README.md)
- 论文主张与缺口：[09_Paper/README.md](../09_Paper/README.md)
- 历史演进：[02_Literature/spnv-lineage.md](../02_Literature/spnv-lineage.md)、[05_Experiments/legacy-spnv2.md](../05_Experiments/legacy-spnv2.md)、[05_Experiments/legacy-spnv3.md](../05_Experiments/legacy-spnv3.md)
