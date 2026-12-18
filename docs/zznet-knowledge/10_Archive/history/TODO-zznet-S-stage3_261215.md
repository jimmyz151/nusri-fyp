---
id: KB-10-HIST-TODO-zznet-S-stage3-261215
title: "阶段 3 · 简单对照结项记录（2026-12-15）"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/TODO-zznet-S-stage3_261215.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

# 阶段 3 · 简单对照结项记录（2026-12-15）

阶段 3 目标（[research-protocol.md](../../docs/knowledge/research-protocol.md) §7）：依次完成 B0–B3 简单对照，判断训练侧简单修正是否已解决剩余误差来源。所有结果均为单模型（seed 2025，方向筛选），未做多 seed 确认（留给方法锁定后的阶段 5）。记录以 `experiments/baseline_s/<EXP>/metrics.csv` 与 `results/tables/baseline_s/<EXP>/<domain>/mean_performance.txt` 为准；协议 A（GT RoI）+ 标准解算，权重固定第 30 轮 `model_final.pth.tar`。

## 1 · 对照结果（seed 2025）

| 臂 | 改动 | lightbox E_q* | sunlamp E_q* | synthetic E_q* | F30 (LB/SL/SY) | E_pose* (LB/SL) | 判定 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| B0 `base` | 冻结基线 v1 | 3.0934° | 4.1879° | 0.6083° | 69 / 42 / 3 | 0.07189 / 0.09195 | 对照 |
| B1 `noflip` | `SKIP_GLOBAL_FLIP=True` | 3.0131° | 3.8194° | 0.5782° | 62 / 29 / 5 | 0.06899 / 0.08669 | 两域改善；并入 v1.1 |
| B2 `keep` | `KEEP_KEYPOINTS=True` | 3.1859° | 3.9779° | 0.6039° | 66 / 36 / 4 | 0.07475 / 0.08941 | 两域方向相反；不推进 |
| A1 `shift` | `SHIFT_ONLY=False` | 2.9617° | 3.9568° | 0.6040° | 55 / 35 / 5 | 0.06922 / 0.09229 | 旋转/F30 改善，SL E_pose* 微升；并入 v1.1 |
| B1+A1 `noflip_shift` | 两键组合（=`zznet_v1.1`） | **2.8151°** | **3.7980°** | **0.5787°** | **50 / 29 / 3** | **0.06441 / 0.08511** | 两域目前最强单模型；定为当前版本 |
| `attw` | `ATTACHMENT_LOSS_WEIGHT=3.0` | 3.6192° | 4.3683° | 0.6872° | 77 / 39 / 6 | 0.08424 / 0.10061 | 三域退化；负结果 |
| `attw12` | `ATTACHMENT_LOSS_WEIGHT=1.2` | 3.3883° | 4.0084° | 0.6167° | 80 / 36 / 4 | 0.07901 / 0.09081 | LB 配对 +0.295° [0.108,0.485] 显著退化；负结果 |
| B3 `noflip_keep` | `noflip`+`keep` | — | — | — | — | — | 未训练，直接关闭 |

## 2 · 关键判定

- **当前版本 `zznet_v1.1`** = 冻结基线 v1 + `noflip` + `shift`，由 `noflip_shift` 单模型方向结果确定。相对 B0：lightbox E_q* −9.0%、sunlamp −9.3%、synthetic −4.9%；F30 69→50、42→29；两域 F30 过第一阶段目标线（≤0.772% / 1.147%），E_pose* lightbox 0.06441 过线（≤0.065）、sunlamp 0.08511 略高（≤0.085）；E_q* 仍略高于 2.80° / 3.70° 线。交互不稳健：加性超额只在 lightbox 出现（sunlamp 实测 3.7980 差于加性预期 3.5883）。
- **B1 `noflip` 记录补齐**：CAE latent option 5（全局翻转）在末轮被抽中 `2653/23828 = 11.1%`，但 `SKIP_GLOBAL_FLIP=True` 令实际全局翻转率 = 0（option 4 随机通道翻转仍在，`2703/23828`）；`RoI outside before target encoding = 11693/47936 = 24.4%` 的训练帧至少 1 个关键点在裁剪框外，与 B0 `11607/47936 = 24.2%`、`shift`/`noflip_shift` `11693/47936` 一致；`keep` 臂为 0。
- **B2 `keep`**：lightbox 变差（+3.0%）、sunlamp 变好（−5.0%），方向不一致；不并入、不补种子。**B3 `noflip_keep` 触发条件（单项有效或交互假设成立）未满足，直接结项关闭，未训练。**
- **`attw` / `attw12` 关闭**：S1 诊断复核（[诊断报告 §9](../../diagnostics/README.md)）已撤回“附件优先”依据；3.0 三域退化；1.2 在 lightbox 相对同 seed B0 显著退化（逐帧配对 bootstrap，10,000 次，+0.295° [0.108,0.485]），附件点 DARK 中位数与 PCK@10 无改善，预注册否决成立。不追加 1.05/1.1 权重扫描。
- **阶段 3 完成确认**：B0/B1/B2 已测，B3 关闭，A1 `shift` 与组合 `noflip_shift` 已测，`attw`/`attw12` 作为简单强对照已否决关闭；所有 arm 落盘 `notes.md`、`metrics.csv`、`config.yaml`。简单训练侧修正（增强/越界/难点重加权）未消除剩余误差，剩余误差来源留给阶段 4 核心方法。

## 3 · 诊断按 `zznet_v1.1` 重跑（2026-12-15，seed 2025）

旧 2026-12-14 诊断基于 v1 三 seed 基线；本轮按 `zznet_v1.1` 单模型 seed 2025 重跑对齐、固定 512 帧压力集 S1/S2、固定 2,048 帧近侧视压力复核与 S1 射线遮挡复核，输出在 `results/diagnostics/*_v11/`，旧 v1 结果保留。详细见 [诊断报告 §10](../../diagnostics/README.md)。

| 诊断 | v1.1（seed 2025）结果 | 与 v1 的关系 |
| --- | --- | --- |
| 对齐 | 裁剪往返 `2.54e-13 px`、热图往返 `8.04e-14 px`、数据集裁剪差 1 LSB；CAE option8 位移中位数 `0.18 px`（v1 `3.57 px`），随机 option `0.07 px`（v1 `0.12 px`，均值受 flip 离群 `33.3→0.18 px`） | 几何与标签对齐不变；两个增强变量按预期生效（全局翻转实际触发率 0） |
| S1 全量干净（11,994 帧） | 原始 DARK 近侧板/远侧板/附件 `1.422 / 1.840 / 1.861 px`；射线可见 `1.333 / 1.428 / 1.641`；遮挡 `3.602 / 2.461 / 3.107`；远−近原始 `+0.418 [0.390,0.450]`、射线可见 `+0.088 [0.058,0.123]`；遮挡点占 `>10 px` `51.6%` | 与 §9 v1 一致；单 seed 数值不逐位对比三 seed 均值 |
| S1 压力集 512 帧 | clean `1.332/1.710/1.742`，F30 0；blur 附件 `3.555`；overexpose_shadow `7.785/7.401/9.175`，F30 `5/512`（v1 seed 2025 `7/512`），近侧视 `2/31`。配对附件−可见 blur `+0.858`、框移 `+0.979` | 方向同 v1：附件局部定位较弱，F30 集中于近侧视+重压力；候选峰 R@3 余量仍很小 |
| S2 附件身份（483 帧） | clean 遮挡附件 `+1.55 px [1.39,1.72]` vs 机身 `+0.05`、背景 `+0.10`；竞争/对称响应比 0.0026–0.0030，身份混淆 0；overexpose_shadow F30 clean/遮挡附件/机身/背景 `3/3/6/6`（overlap 1） | 维持关闭；附件是自身定位地标，不是竞争峰/身份线索 |
| 近侧视（2,048 帧） | 干净全量 F30 `3/11,994`（近侧视 `1/754`）；压力集 F30 `27/2,048 = 1.32%`（与 v1 seed 2025 相同），近侧视 `5/128 = 3.91%` vs 其余 `22/1920 = 1.15%`，RR 3.41、Fisher p=0.023；`angle>=85°` `9/176` vs `18/1872`，RR 5.32、p=2.5e-4；23/27 事件伴随 J6 | 方向同 v1 三 seed（图像级 7.81% vs 1.56%），单 seed 证据；多点共同失败，不能归因单个附件点 |

**诊断结论**：v1.1 的增强改动只改变训练分布，没有改变推理几何、遮挡主导的尾部误差、附件局部地标性质或近侧视 F30 集中；v1 诊断的定性结论可直接用于 v1.1。多 seed 确认仍留给方法锁定后的阶段 5。

## 4 · 遗留与下一步

- 未做：多 seed 确认（方法锁定后统一做，正式比较相同 3 seed，核心结论预先安排 5 个）；协议 B/C、SHIRT（冻结后）、第二目标（阶段 6）。
- 下一步（阶段 4）：从 [IDEAS.md](../../IDEAS.md) 选一个可证伪主假设，先做最小对照再决定是否全量；诊断证据指向实际遮挡主导的尾部误差，而不是单纯难点加权或多峰排序。
- 记录小缺口：`noflip`/`keep`/`shift` 的 synthetic 目录与 `attw`/`attw12` 三域缺少 `single_model.json`（测试直接调用 `test.py` 或由 `zznet_s.py` 之外流程启动）；结果以 `mean_performance.txt` 与 `metrics.csv` 为准。
