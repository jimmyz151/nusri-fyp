---
id: KB-04-005
title: 光照诊断：D2 audit、P5、独立压力集与 post-training stress
category: 04_Diagnostics
type: report
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [illumination, D2-A, D2-B, P5, local-exposure, stress, surface-aligned, highlight, shadow]
sources:
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - results/diagnostics/d2_audit/audit.json
  - results/diagnostics/p5_illumination/summary.json
  - results/diagnostics/d2_independent_stress/manifest.json
  - results/diagnostics/d2_stress_eval/summary.json
  - results/diagnostics/d2b_confirm_261218/summary.json
  - results/diagnostics/d2_surface_stress/
  - src/tools/diagnostics/audit_d2.py
  - src/tools/diagnostics/diag_p5_illumination.py
  - src/tools/diagnostics/diag_d2_stress.py
  - src/tools/diagnostics/diag_d2_surface_stress.py
related:
  - 01_Foundations/augmentation.md
  - 04_Diagnostics/p1-p5.md
  - 07_Decisions/closed-directions.md
evidence_level: primary
---

# 光照诊断：D2 audit、P5、独立压力集与 post-training stress

## 1. D2-A / D2-B 离线审计（`results/diagnostics/d2_audit/audit.json`，512 帧）

- 触发 151/512 = **29.49%**；关闭路径存在性通过，支撑外像素改动最大 0，同 seed 复现 16/16；A/B 触发、区域数、角色、曝光参数不匹配均为 0；扰动面积逐像素匹配 151/151。
- 加权面积（weighted_area_px）：A `32543.95` / B `32486.38`（中位绝对差 85.69 px）；支撑内绝对亮度变化 A 0.1342 / B 0.1434；整图绝对亮度变化 A 0.0337 / B 0.0349；机身外软权重占比 A 3.56% / B 3.46%。
- 饱和率 A 1.71% / B 1.62%；欠曝率 A 42.96% / B 42.94%；梯度能量保留率 A 1.109 / B 1.104；keypoint 原始损坏均值 A/B 1.901，D2 新增损坏 A 1.497 / B 1.020（新增 gradient damage A 1.642 / B 1.172）。
- 区域形态：紧致度 A 0.413 / B 0.487；连通域 A 1.55 / B 1.00；solidity A 0.773 / B 0.978。D2-A/B 仅差区域几何（B 更贴合物理 surface）。

## 2. P5 冻结 v1.1 光照敏感性（`results/diagnostics/p5_illumination/summary.json`，512 帧）

> P5 是冻结 v1.1 对 D2 扰动的**敏感性诊断**，不是训练后收益证据。

| Condition | `E_q*` | F30 | n_dark_gt10 |
| --- | ---: | ---: | ---: |
| clean | 0.514° | 0 | 20 |
| clean+D2-B (`surface_both`) | 0.631° | 0 | 35 |
| clean+D2-A (`random_both`) | 0.983° | 1 | 61 |
| `train_aug`（完整 v1.1 增强） | 5.613° | 20 | 657 |
| `train_aug+D2-A` | 14.514° | 59 | 1340 |
| `train_aug+D2-B` | 10.080° | 36 | 838 |

- 未扰动关键点逐帧 DARK 误差差（相对各自 base）：clean+D2-B `+0.151 px [0.110,0.194]`；clean+D2-A `+0.615 [0.144,1.522]`；`train_aug+D2-A` `+16.01 [11.05,21.23]`；`train_aug+D2-B` `+6.02 [2.41,9.89]`；同一完整增强下 D2-B−D2-A `−9.99 [−14.80,−5.45]`。
- 说明：完整训练增强链下 D2 扰动对冻结模型影响大，D2-B 比 D2-A 温和；这不等于训练后真实域收益。

## 3. 独立压力集与新压力（`results/diagnostics/d2_independent_stress/manifest.json`）

- 新独立 set：2,048 帧；排除既有 512 帧与 2,048 帧 manifest 共 2472 行；高光覆盖率均值 6.87%（中位 6.63%，min 0.15%，max 16.09%，nonzero 2048/2048），阴影覆盖率 15.77%（9.63–23.48%）；多边形中心 `(x,y)` 均值 `(225.4, 222.7)` px（crop 中心 224）；源 CSV sha256 `40f8e8de…aadb2`。
- 用途边界（2026-12-18 更新）：两套 2,048 压力集最初预登记为方向一致性筛选，用户取消强制否决权；保留为验证特定失效机制、解释行为的辅助诊断，不用于选权/选种子/调阈值。`fail30 ≤20`、`edge_angle>=85°` grazing `fail30 ≤6` 仅保留为期望目标，不作为主门槛。

## 4. 训练后压力集辅助诊断（`d2_stress_eval`）

既有 2,048 `overexpose_shadow` / 新独立 2,048：

| Arm | 1st set `E_q*` / F30 | 2nd set `E_q*` / F30 | edge>=85° F30（1st/2nd） | near_side F30（1st/2nd） |
| --- | ---: | ---: | ---: | ---: |
| v1.1 seed 2025 | 3.632° / 27 | 2.667° / 20 | 9 / 5 | 5 / 4 |
| D2-A seed 2025 | 2.830° / 18 | 1.600° / 5 | 8 / 3 | 7 / 3 |
| D2-B seed 2025 | 3.686° / 39 | 3.357° / 25 | 13 / 7 | 12 / 7 |

- v1.1 三 seed 补测：1st set `E_q*` 3.632 / 3.528 / 3.246°（均值 3.469 ± 0.200，ddof=1），F30 27/27/25；2nd set 2.667 / 2.919 / 2.579°（均值 2.722 ± 0.177），F30 20/21/20。
- D2-A 两套 set 对 v1.1 三个 seed 均显著更优（配对 CI 不含 0）；D2-B 两套均劣于 v1.1 三 seed 均值（1st +0.216°；2nd +0.635°；2nd 对三个 seed 配对 CI 均 >0，1st 对 seed 2027 显著 +0.441° [0.079,0.832]）。
- **结论仅辅助诊断，不再作为否决/筛选门槛**；压力集优势未转化为干净合成/HIL 稳定收益。

## 5. 压力集重新审视：surface-mask aligned（`diag_d2_surface_stress.py`，`results/diagnostics/d2_surface_stress/`）

原因：D2-B seed 2025 在 Sunlamp 明显改善（3.441° / F30 23 / E_pose* 0.07809）却未在两套原压力集体现。同一 2,048 帧、强制触发、D2 配置参数范围，两种条件：

- `surface_aligned_exposure`：v1.1 s2025/2026/2027 `E_q*` = 0.643 / 0.668 / 0.649°；D2-A 0.643°；D2-B 0.639°（相对 v1.1 s2025 −0.004° [−0.040,+0.052]）；各臂 F30 0–1，grazing/near-side F30 均 0。
- `random_aligned_exposure`：v1.1 = 0.795 / 0.787 / 0.772°；D2-A 0.648°（−0.147° [−0.194,−0.084]）；D2-B 0.846°（+0.050° [0.011,0.106]）。
- **判读**：surface-aligned 条件扰动温和、三臂差异小；random 条件仍复现“D2-A 好、D2-B 差”。“原压力集未用物理 surface mask”不足以解释 D2-B 的 Sunlamp 改善；re-examination 仍不能预测 Sunlamp。该不一致如实记录，不据此修改配方/阈值。

## 6. D2-B 三 seed 确认摘要

见 `00_Index/current-state.md` 与 `05_Experiments/baseline-s.md`：D2-B `E_q*` 2.860 ± 0.043° / 3.425 ± 0.040°，Sunlamp 三 seed 均改善、Lightbox CI 含 0、干净合成退化 +5.1%、压力集退化（辅助诊断）。2026-12-18 暂缓锁定。

## 7. 关键边界

- HIL 已作为开发域参与 D2-B 触发确认，须持续披露；不得按 HIL 选配方/阈值。
- D2 诊断只读合成 training/validation，不读 HIL/SHIRT。
- 不得向优化人工 highlight/shadow 分布方向发展。
