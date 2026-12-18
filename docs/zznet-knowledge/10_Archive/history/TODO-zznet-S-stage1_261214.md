---
id: KB-10-HIST-TODO-zznet-S-stage1-261214
title: "zznet-S 阶段 1 · 协议登记结项记录"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/TODO-zznet-S-stage1_261214.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

# zznet-S 阶段 1 · 协议登记结项记录

2026-12-14 归档 · 阶段 1「协议登记」完成记录。现行任务单见 [TODO.md](../../TODO.md)，研究协议见 [research-protocol.md](../../docs/knowledge/research-protocol.md)，诊断快照见 [docs/diagnostics/README.md](../diagnostics/README.md)。本文件只读，不改写已发布结果。

## 1 · 输入协议

| 协议 | 已实现 | 规格 | 支持的结论 |
| --- | --- | --- | --- |
| A · GT RoI（主表） | 是 | 11 点投影 min/max 框 → 正方形 → ×1.2 → 448 warp，reflect101 填充；`DATASET.ROI.BOX_SOURCE='keypoints'` | 给定 GT RoI 的模型精度与可靠性 |
| B · 扰动 RoI | 否，仅登记 | 在 A 方框上，中心沿上下左右各移原边长 `5% / 10% / 15%`；边长乘 `0.8 / 0.9 / 1.1 / 1.2`；另测四方向 `10%` 与 `0.9 / 1.1` 组合；保留零扰动 | 对框误差的敏感性 |
| C · 预测 RoI | 否，仅登记 | 全图经同一纯合成训练的冻结检测器得预测框，缓存同一预测框供各方法共用；禁止用 GT 选框、补框或删漏检 | 从整图到位姿的系统表现 |

B 实现时：同一原图用同一套扰动，键为 `(域, 原图 ID, 扰动 ID)`；保存原框、扰动框与实际仿射；零扰动须与 A 完全对齐；统一边界填充、相机还原与扰动清单；同图重复扰动在统计时成组；B/C 始终用原始 GT 长边评分；不按 HIL 选扰动。

C 实现时：必须报告检测召回、有效姿态覆盖率、有效帧误差与全样本任务失败率；漏检、解算失败、非有限输出计入失败，禁止填零误差；B/C 数字不进 A 主表。

## 2 · 解算条件

- 标准（进主表）：11 点全用、Huang UDP（像素间隔尺度 + DARK）、plain EPnP、不筛点、不拒识、不 RANSAC、单模型单次前向。
- 扩展（单列）：多候选、加权求解、精化、多假设；须同时给原解码可比项，无法兼容时单列。

## 3 · 终点与记录口径

- 预定重点：`E_q*`（度，主精度）与原始角误差 `>30°` 失败率（`fail30`，严重失效）。
- 必报：`E_t*`（归一化平移）、`E_pose*`（无量纲）、覆盖率与分母、`reject` / 解算失败 / 非有限输出计数。
- 定位与机制（附加）：PCK@0.05 与 @0.02、PCK@5/10/20 px、逐帧点集 RMSE、J6、J6×F30 四格、候选峰间距。
- 新实验的 `notes.md` 与 `metrics.csv` 必须含协议行、种子行与 `fail30` 列；缺失写 `missing`，不填零；失败与异常帧保留在分母。
- 合成域用无星号原始值；SHIRT 报原始 `E_q`/`E_t`/`E_pose`，按轨迹与连续时间块报告。
- 统计：同域按文件名对齐；连续指标同帧配对 bootstrap（固定种子、10,000 次、差值与 95% 区间）；二元逐帧事件精确 McNemar；多域多终点 Holm 校正；不以中位数比他人均值。

## 4 · 种子与 arm 组合

- 正式比较：相同 3 个种子（2025 / 2026 / 2027）；核心结论预先安排 5 个。
- 单种子只探索；方向明确后再补其余种子。
- 阶段 3 简单对照（一次只改一个主变量，B3 为两键组合）：

| 组 | arm | 改动 | 名称 |
| --- | --- | --- | --- |
| B0 | `base` | 原 S 线 | `zznet-S_baseline_v1_261213` |
| B1 | `noflip` | `AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP True` | `..._noflip_261213` |
| B2 | `keep` | `DATASET.ROI.KEEP_KEYPOINTS True` | `..._keep_261213` |
| B3 | `noflip_keep` | 上述两键同时启用 | `..._noflip_keep_261213` |

已测单变量（`bias` / `eps` 等）不作为「贴近论文」的对照，两种取值同等合规。A1 诊断另用 `shift`（`AUGMENT.DEEPAUGMENT.SHIFT_ONLY False`），已在 `ARMS` 登记。

## 5 · 训练预算

沿用 30 轮 / batch 32 / 448 输入 / AdamW lr 1e-3 / bf16 / 三 seed。任何预算变化（轮数、batch、分辨率、视图）须另立等成本对照，不能与标准 arm 混跑。固定权重测试协议不随训练 arm 改变。

## 6 · 失败处理

漏检、解算失败、非有限输出计入失败，按帧计入 `n` 与 `fail30`；禁止填零误差；异常帧保留在分母并保留原始值。SPNv3 下 EPnP 失败、非有限热图或非有限得分直接报错停止，不发布部分均值。

## 7 · 固定合成压力集（已冻结）

[诊断报告 §3](../diagnostics/README.md) 与 `results/diagnostics/stress/manifest.json`：官方 Synthetic Validation 固定 512 帧（seed 20261214）、9 个条件（clean、过曝、阴影、模糊、遮挡、框移、框缩、过曝+阴影、模糊+框移），源 CSV sha256 与参数均已记录。不按 HIL 失败名单构造，不用于选权重/种子/阈值。

## 8 · 外部留出

SHIRT（ROE1/ROE2）适配器与几何核对完成，见 [清单](../shirtv1_261214_manifest.md)；方法冻结前不跑推理。SPEED-UE-Cube 作第二目标单列。

## 9 · 完成确认

- 任务单与配置一一对应：A 协议主配置 `configs/active/zznet-S-baseline.yaml`；阶段 3 arm 在 `src/tools/zznet_s.py:ARMS` 登记并可由 `run_s train/test/report --arm <arm>` 复现。
- 固定压力集与外部留出均已冻结。
- 本阶段未启动任何训练或测试；基线三 seed 结果保持冻结。
