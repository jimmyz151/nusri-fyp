---
id: KB-10-HIST-TODO-zznet-S-stage4-consistency-261216
title: "阶段 4 · 表面引导跨光照一致性结项记录（2026-12-16）"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/TODO-zznet-S-stage4-consistency_261216.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

# 阶段 4 · 表面引导跨光照一致性结项记录（2026-12-16）

2026-12-15 登记、2026-12-16 测完归档。假设：按 Legrand 表面均衡地约束同一空间位置在仅光照不同的 A/B 视图上的 28×28×384 骨干特征一致，可降低 `E_q*` 与 `fail30`；推理零新增。当前方法线仍为 `zznet_v1.1`。记录以 `experiments/baseline_s/<EXP>/metrics.csv` 与 `results/tables/baseline_s/<EXP>/<domain>/mean_performance.txt` 为准；协议 A + 标准解算，单模型 seed 2025，第 30 轮 `model_final`。

## 1 · 结果

| 臂 | 改动（相对 v1.1） | lightbox E_q* | sunlamp E_q* | synthetic E_q* | F30 (LB/SL/SY) | E_pose* (LB/SL) | 判定 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| v1.1 `noflip_shift` | 对照 | 2.8151° | 3.7980° | 0.5787° | 50 / 29 / 3 | 0.06441 / 0.08511 | 当前版本 |
| C1 / v1.2 `uniform` | `CONSISTENCY.ENABLE True`，`SAMPLE uniform`，`SURFACE_BALANCED False`，λ=0.1 | 2.8853° | 3.8497° | 0.5842° | 56 / 31 / 4 | 0.06729 / 0.08786 | 对照，未改善 |
| C2 / v1.3 `surface` | 同 C1，`SAMPLE surface`，`SURFACE_BALANCED True` | 2.8993° | 3.9584° | 0.5845° | 61 / 42 / 4 | 0.06602 / 0.09625 | 否决关闭 |

- C2 相对 C1（配对 bootstrap，10,000 次，固定种子 20261216）：lightbox +0.0139° [−0.1615,+0.1962]、sunlamp +0.1087° [−0.1658,+0.3797]、synthetic +0.0003° [−0.0169,+0.0155]；F30 61/42/4 对 56/31/4。
- C2 相对 v1.1：lightbox +0.0843° [−0.1230,+0.2830]、sunlamp +0.1604° [−0.0822,+0.4004]、synthetic +0.0058° [−0.0097,+0.0217]。
- 训练末轮：C1 `cons_feat_cos` 0.98357、梯度方向余弦 +0.293、`cons_grad_ratio` 0.0039；C2 0.98241 / +0.078 / 0.0048。两臂一致性均收敛，未转化为定位/位姿收益。
- C1/C2 均未做固定压力集与近侧视压力集：预登记判据的干净合成退化与主精度门槛在 HIL 两域已完成否决（C2 两域 E_q* 与 F30 均不优于 C1，且 E_pose* sunlamp 变差），不再投入压力集；如需机制解释可离线补跑。

## 2 · 预审计与 pilot

- purity 审计（合成训练 512 帧，seed 20261215，0.75 冻结）：有效 token 均值 171（p10 102）、平均有效面 2.68/2.88、空样本 0%、coverage R 0.9318、近侧视 2.28 面 / 0.8542；小面（面积 <5%）保留率 21.7%。证据 `experiments/probes/baseline_s/zznet_probe_consistency_purity_261215/notes.md`。
- 1 epoch pilot：两臂损失有限、梯度回传共享骨干，R_g≈0.061/0.060、梯度方向余弦≈+0.179/+0.177；`CONSISTENCY.ENABLE False` 与冻结基线 state_dict/推理输出/训练损失逐位一致；推理成本仍 22,725,003 / 48,070,150,144 FLOPs。证据 `experiments/probes/baseline_s/zznet_probe_consist_{uniform,surface}_run2_261215/notes.md`。

## 3 · 结论与下一步

- **C2 否决关闭**：预登记条件“C2 与 C1 相当或收益归于多视图正则”“一致性下降但定位/位姿无改善”成立；不补 C3（二值前景采样），不推进多 seed。
- 方向关闭：表面均衡的跨光照特征一致性（在 v1.1、ViT-S/16、λ=0.1、64 点、purity 0.75 下）未降低两域 `E_q*`/`fail30`；不追加 λ 扫描或阈值回改（小面 21.7% 已记录）。重开需新可证伪假设。
- 阶段 4 仍需另选下一主假设；当前版本保持 `zznet_v1.1`。
