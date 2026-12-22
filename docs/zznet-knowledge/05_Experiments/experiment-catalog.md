---
id: KB-05-008
title: 实验全目录（experiments/ 逐条索引）
category: 05_Experiments
type: catalog
status: active
language: zh
created: 2026-12-18
updated: 2026-12-22
audience: [human, agent]
tags: [catalog, experiments, metrics, probes, legacy]
sources:
  - experiments/
  - experiments/INDEX.md
related:
  - 05_Experiments/baseline-s.md
  - 05_Experiments/ablations-and-lessons.md
evidence_level: primary
---

# 实验全目录（experiments/ 逐条索引）

> 本页由磁盘上的 `experiments/**/{notes.md,metrics.csv}` 汇总生成；数字以原始文件为准，`missing` 表示该字段未在 `metrics.csv` 落盘（可能在 notes/正文另报）。modern 列为 `E_q* [deg] / E_pose* / fail30`；historical 列为 `final_pose / eR_deg / reject`。probes 另有表见 [probes.md](probes.md)。

列顺序：lightbox / sunlamp / synthetic。

## zznet-S 主线（冻结基线、方法臂、三 seed 确认）（`experiments/baseline_s/`，35 条）

| EXP_NAME | 日期 | lightbox | sunlamp | synthetic | 结论 / 状态 |
| --- | --- | --- | --- | --- | --- |
| `zznet-S_baseline_v1.2_c1_uniform_261215_seed2025` | 2026-12-15 21:27 训练至 2026-12-16 03:13 | 2.885 / 0.0673 / 0.83% | 3.850 / 0.0879 / 1.11% | 0.584 / 0.0141 / 0.03% | C1 对照：相对 v1.1（2.8151 / 3.7980 / 0.5787，F30 50/29/3）lightbox +0.070°、sunlamp +0.052°、synthetic +0.006°（配对 bo... |
| `zznet-S_baseline_v1.3_c2_surface_261215_seed2025` | 2026-12-15 21:27 训练至 2026-12-16 03:24 | 2.899 / 0.0660 / 0.91% | 3.958 / 0.0963 / 1.50% | 0.585 / 0.0141 / 0.03% | 否决：C2 相对 C1（2.8853 / 3.8497，F30 56/31）两域 E_q* 均略高（lightbox +0.014°，CI [−0.162,+0.196]；sunlamp +0.109°，CI [−... |
| `zznet-S_baseline_v1.4_n2a_mdfuse_261216_seed2025` | 2026-12-16 17:35–23:23 训练，23:28–23:42 测试 | 2.961 / 0.0671 / 0.83% | 3.998 / 0.0905 / 1.29% | 0.594 / 0.0143 / 0.03% | 相对 v1.1 seed 2025（2.8151 / 3.7980 / 0.5787，F30 50/29/3）：三域 E_q* 均变差（+0.146 / +0.200 / +0.015°），F30 56/36/4 ... |
| `zznet-S_baseline_v1.5_n3a_msfuse_261216_seed2025` | 2026-12-16 19:28 训练至 2026-12-17 01:02，2026-12-17 08:07–08:20 测试 | 3.121 / 0.0725 / 1.01% | 3.730 / 0.0868 / 1.11% | 0.605 / 0.0145 / 0.03% | 相对 v1.1 seed 2025（2.8151 / 3.7980 / 0.5787，F30 50/29/3）：lightbox E_q* +0.306°、sunlamp −0.068°、synthetic +0.... |
| `zznet-S_baseline_v1.6_k1kd_261217_seed2025` | 2026-12-17（训练至 19:40，测试 19:57–20:08） | 3.090 / 0.0702 / 1.01% | 4.220 / 0.0963 / 1.58% | 0.567 / 0.0138 / 0.03% | 相对 K0（`zznet_v1.1` seed 2025：2.8151 / 3.7980 / 0.5787°，F30 50/29/3）：lightbox +0.275°、sunlamp +0.422°、synthe... |
| `zznet-S_baseline_v1.7_k1kd03_261217_seed2025` | 2026-12-17（训练至 19:36，测试 20:02–20:22） | 3.009 / 0.0686 / 0.91% | 3.882 / 0.0890 / 1.40% | 0.569 / 0.0139 / 0.03% | 相对 K0（`zznet_v1.1` seed 2025：2.8151 / 3.7980 / 0.5787°，F30 50/29/3）：lightbox +0.194°、sunlamp +0.084°、synthe... |
| `zznet-S_baseline_v1.8_d2a_261217_seed2025` | 2026-12-17 21:51–2026-12-18 04:37 训练 | 3.191 / 0.0733 / 0.98% | 3.386 / 0.0794 / 1.22% | 0.646 / 0.0155 / 0.04% | 两套压力集主筛选通过（相对 v1.1：旧 2048 `E_q*` −0.802°、F30 27→18；新 2048 −1.067°、F30 20→5；逐帧配对方向一致），但 `edge_angle>=85°` F3... |
| `zznet-S_baseline_v1.9_d2b_261217_seed2025` | 2026-12-17 21:51–2026-12-18 04:07 训练 | 2.882 / 0.0657 / 0.77% | 3.441 / 0.0781 / 0.82% | 0.623 / 0.0149 / 0.03% | 三 seed 确认（seed 2025/2026/2027）：Sunlamp 均值 3.425 ± 0.040°（相对 v1.1 −0.543° [−0.835,−0.285]，逐 seed CI 均不含 0）；L... |
| `zznet-S_baseline_v1.9_d2b_261217_seed2026` | 2026-12-18 09:02–15:57 训练 | 2.887 / 0.0688 / 0.82% | 3.379 / 0.0761 / 0.90% | 0.604 / 0.0146 / 0.04% | 同配置种子确认：相对 v1.1 seed 2026，lightbox E_q* −0.159°（CI 含 0）、sunlamp −0.585° [−0.974,−0.232]、synthetic +0.028°（C... |
| `zznet-S_baseline_v1.9_d2b_261217_seed2027` | 2026-12-18 09:02–15:52 训练 | 2.811 / 0.0654 / 0.79% | 3.454 / 0.0774 / 0.97% | 0.594 / 0.0144 / 0.03% | 同配置种子确认：相对 v1.1 seed 2027，lightbox E_q* −0.154°（CI 含 0）、sunlamp −0.688° [−1.100,−0.314]、synthetic +0.016°（C... |
| `zznet-S_baseline_v1_261213` | 2026-12-13 ~ 2026-12-14 | 3.088 / 0.0715 / missing | 4.062 / 0.0916 / missing | 0.601 / 0.0145 / missing | **主指标 E_q\*：sunlamp 4.062 优于论文 4.371（−7.1%，t=−6.0）；lightbox 3.088 高 1.4%，与论文 3.044 统计上不可分（t=+0.72）**，严格 `≤`... |
| `zznet-S_baseline_v1_attw12_261215_seed2025` | 2026-12-15 15:16–19:46 训练，19:53–20:04 测试 | 3.388 / 0.0790 / 1.19% | 4.008 / 0.0908 / 1.29% | 0.617 / 0.0150 / 0.03% | 相对 B0 seed 2025（逐帧配对 bootstrap，10,000 次，按文件名对齐）：lightbox E_q* +0.295°（95% CI [0.108, 0.485]）显著退化；sunlamp −0... |
| `zznet-S_baseline_v1_attw_261215_seed2025` | 2026-12-15 09:28–14:41 训练，14:44–14:52 测试 | 3.619 / 0.0842 / 1.14% | 4.368 / 0.1006 / 1.40% | 0.687 / 0.0165 / 0.05% | 相对 B0 seed 2025：lightbox E_q* +0.526°（+17.0%）、sunlamp +0.180°（+4.3%）、synthetic +0.079°（+13.0%），三域均退化；F30 77... |
| `zznet-S_baseline_v1_keep_261213_seed2025` | 2026-12-14 23:26 ~ 2026-12-15 04:25 | 3.186 / 0.0747 / 0.98% | 3.978 / 0.0894 / 1.29% | 0.604 / 0.0147 / 0.03% | 同 seed 对照（B0 seed 2025）：lightbox E_q* 3.0934 → 3.1859（+3.0%，变差），sunlamp 4.1879 → 3.9779（−5.0%，变好）；两域方向相反，F3... |
| `zznet-S_baseline_v1_noflip_261213_seed2025` | 2026-12-14（训练 17:39–22:44） | 3.013 / 0.0690 / 0.92% | 3.819 / 0.0867 / 1.04% | 0.578 / 0.0140 / 0.04% | 同 seed 对照（B0 seed 2025）：lightbox E_q* 3.0934 → 3.0131（−2.6%），sunlamp 4.1879 → 3.8194（−8.8%）；F30 69→62、42→29... |
| `zznet-S_baseline_v1_noflip_shift_261213_seed2025` | 2026-12-15 08:34–13:43 训练，13:45–13:59 测试 | 2.815 / 0.0644 / 0.74% | 3.798 / 0.0851 / 1.04% | 0.579 / 0.0140 / 0.03% | 相对 B0 seed 2025：lightbox E_q* −9.0%、sunlamp −9.3%、synthetic −4.9%；F30 69→50、42→29；E_pose* 0.07189→0.06441、0... |
| `zznet-S_baseline_v1_noflip_shift_261213_seed2026` | 2026-12-16 10:11–16:05 训练，16:44–16:58 测试 | 3.046 / 0.0692 / 0.82% | 3.964 / 0.0897 / 1.36% | 0.576 / 0.0139 / 0.03% | 相对同 seed 冻结基线：lightbox E_q* +0.0909°（退化）、sunlamp −0.0447°、synthetic −0.0206°；F30 55/38/4 对 62/39/3。 |
| `zznet-S_baseline_v1_noflip_shift_261213_seed2027` | 2026-12-16 10:11–16:05 训练，16:44–16:59 测试 | 2.966 / 0.0676 / 0.89% | 4.142 / 0.0947 / 1.29% | 0.578 / 0.0140 / 0.03% | 相对同 seed 冻结基线：lightbox E_q* −0.2495°、sunlamp +0.1536°（退化）、synthetic −0.0205°；F30 60/36/4 对 64/39/3。 |
| `zznet-S_baseline_v1_shift_261213_seed2025` | 2026-12-14 19:59 ~ 2026-12-15 01:44 | 2.962 / 0.0692 / 0.82% | 3.957 / 0.0923 / 1.25% | 0.604 / 0.0145 / 0.04% | 同 seed 对照（B0 seed 2025）：lightbox E_q* 3.0934 → 2.9617（−4.3%），sunlamp 4.1879 → 3.9568（−5.5%）；F30 69→55、42→35... |
| `zznet-S_baseline_v1.9_midgeom_fixed_261219_seed2025` | 2026-12-19 | 2.834 / 0.0656 / 0.82% | 3.451 / 0.0772 / 1.00% | 0.586 / 0.0141 / 0.04% | MidGeom-A（fixed 方向同容量对照）：相对同 seed v1.9 无跨域收益（F30 55/28/5）；仅 seed 2025，不补多 seed。 |
| `zznet-S_baseline_v1.9_midgeom_camera_261219_seed2025` | 2026-12-19 | 2.723 / 0.0635 / 0.77% | 3.484 / 0.0784 / 0.93% | 0.585 / 0.0140 / 0.03% | MidGeom-B（`zznet_v2`，seed 2025）：三 seed 之一；相对 v1.9 LB 改善、SL 略退；三 seed 均值 LB 2.744 ± 0.023° / SL 3.403 ± 0.085°（ddof=1）。 |
| `zznet-S_baseline_v1.9_midgeom_camera_261219_seed2026` | 2026-12-19 | 2.741 / 0.0641 / 0.67% | 3.413 / 0.0799 / 0.90% | 0.598 / 0.0143 / 0.03% | MidGeom-B（`zznet_v2`，seed 2026）：三 seed 确认之一；LB E_q* 同 seed v1.9 −0.1466°。 |
| `zznet-S_baseline_v1.9_midgeom_camera_261219_seed2027` | 2026-12-19 | 2.769 / 0.0656 / 0.70% | 3.314 / 0.0756 / 0.82% | 0.607 / 0.0146 / 0.04% | MidGeom-B（`zznet_v2`，seed 2027）：三 seed 确认之一；SL E_q* 同 seed v1.9 −0.1403°。 |
| `zznet-S_baseline_v2_midgeom_c_261220_seed2025` | 2026-12-20 | 2.862 / 0.0679 / 0.83% | 3.377 / 0.0783 / 0.75% | 0.604 / 0.0145 / 0.03% | MiDGeom-C（B + spatially weighted direction loss）：相对 B SL −0.107°、LB +0.139°，方向不一致；单 seed 探索。 |
| `zznet-S_baseline_v2_midgeom_d_261220_seed2025` | 2026-12-20 | 2.866 / 0.0707 / 0.89% | 3.404 / 0.0766 / 0.86% | 0.585 / 0.0141 / 0.03% | MiDGeom-D（B + viewpoint-aligned direction）：相对 B SL −0.080°、LB +0.143°，方向不一致；单 seed 探索。 |
| `zznet-S_baseline_v2_midgeom_f_261220_seed2025` | 2026-12-20 | 2.701 / 0.0645 / 0.82% | 3.508 / 0.0790 / 1.15% | 0.612 / 0.0148 / 0.03% | MiDGeom-F（balanced 12 层共享 head）：仅 LB E_q* −0.023°，SL +0.025° 且 fail30 26→32；单 seed 探索。 |
| `zznet-S_baseline_v2_midgeom_g_261220_seed2025` | 2026-12-20 | 2.796 / 0.0645 / 0.82% | 3.457 / 0.0783 / 0.86% | 0.616 / 0.0147 / 0.04% | MiDGeom-G（12 层可学习融合）：仅 SL E_q* −0.027°，LB +0.073°，融合权重向 Block 12 集中；单 seed 探索。 |
| `zznet-S_baseline_v2_midgeom_h_261220_seed2025` | 2026-12-21 | 2.740 / 0.0631 / 0.74% | 3.261 / 0.0748 / 0.68% | 0.596 / 0.0143 / 0.04% | MiDGeom-H（12 层独立投影）：相对 B SL E_q* −0.223°、F30 26→19；三 seed 确认之一。 |
| `zznet-S_baseline_v2_midgeom_h_261220_seed2026` | 2026-12-21 | 2.723 / 0.0684 / 0.73% | 3.376 / 0.0752 / 0.86% | 0.595 / 0.0144 / 0.03% | MiDGeom-H（seed 2026）：三 seed 确认之一；SL 优于同 seed B，LB 仅本 seed E_q* 改善。 |
| `zznet-S_baseline_v2_midgeom_h_261220_seed2027` | 2026-12-21 | 2.815 / 0.0651 / 0.82% | 3.261 / 0.0742 / 0.75% | 0.608 / 0.0147 / 0.05% | MiDGeom-H（seed 2027）：三 seed 确认之一；三 seed 均值 LB 2.759 ± 0.049° / SL 3.299 ± 0.067°（ddof=1）。 |
| `zznet-S_baseline_v2_midgeom_i_261220_seed2025` | 2026-12-21 | 2.891 / 0.0672 / 0.85% | 3.613 / 0.0807 / 0.86% | 0.605 / 0.0146 / 0.03% | MiDGeom-I（Block 12 同容量最深对照）：H 三域 E_q* 均优于 I；单 seed 探索。 |
| `zznet-S_baseline_v2_midgeom_m_261221_seed2025` | 2026-12-21/22 | 2.784 / 0.0650 / 0.76% | 3.730 / 0.0830 / 1.15% | 0.619 / 0.0149 / 0.03% | MiDGeom-M（mean+delta projection）：相对 H 三域 E_q* 均退化（+0.045/+0.469/+0.023°）；单 seed 探索，negative。 |
| `zznet-S_baseline_v2_midgeom_n_261221_seed2025` | 2026-12-21/22 | 2.839 / 0.0656 / 0.79% | 3.456 / 0.0793 / 0.97% | 0.615 / 0.0149 / 0.03% | MiDGeom-N（grad projection）：相对 H 三域 E_q* 均退化（+0.100/+0.195/+0.019°）；单 seed 探索，negative。 |
| `zznet-S_baseline_v2_midgeom_o_261222_seed2025` | 2026-12-22 | 2.992 / 0.0688 / 0.86% | 3.475 / 0.0815 / 0.82% | 0.592 / 0.0144 / 0.03% | MiDGeom-O（global outer-product）：相对 H 两真实域全指标退化、仅 SY 略好；单 seed 探索，negative。 |
| `zznet-S_baseline_v3_dense_p_261222_seed2025` | 2026-12-22 | 7.721 / 0.1699 / 4.23% | 10.731 / 0.2310 / 6.09% | 4.696 / 0.1118 / 2.73% | dense P（单图表面碎片对应 + `dense_pnp` 扩展）：相对同 seed H 三域大幅退化，reject 18/14/71，coverage 0.994–0.997；negative。 |

## 历史 B 线（ViT-B/16）（`experiments/baseline_b/`，1 条）

| EXP_NAME | 日期 | lightbox | sunlamp | synthetic | 结论 / 状态 |
| --- | --- | --- | --- | --- | --- |
| `zznet_baseline` | 2026-12-01 | 0.0614 / 2.65° / rej 0 | 0.0823 / 3.65° / rej 0 | 0.0106 / 0.44° / rej 0 | 仅将 head 激活从 ReLU 改为 GELU；对 v4 两域分别 −3.7% / −4.5%，是广谱小幅收益而非尾部运气。 |

## SPNv2 方向（已放弃）（`experiments/legacy_spnv2/`，9 条）

| EXP_NAME | 日期 | lightbox | sunlamp | synthetic | 结论 / 状态 |
| --- | --- | --- | --- | --- | --- |
| `SPNv2_BiFPNConvNeXt_v1_261119` | 2026-11-19 | 0.1736 / 7.97° / rej 4 | 0.2543 / 12.07° / rej 4 | 0.0160 / 0.70° | ConvNeXt-T + BiFPN（heat + seg 双头，stage-1 全帧单阶段）：lightbox final_pose 0.174 vs baseline 0.153，sunlamp 0.254 v... |
| `SPNv2_BiFPNConvNeXt_v2_261122` | 2026-11-22 | 0.1827 / 10.06° / rej 7 | 0.3855 / 19.74° / rej 9 | 0.0240 / 0.90° | ConvNeXt-T + LN→GN 颈部（三头）：lightbox final_pose 0.183、sunlamp 0.386，均劣于 baseline（0.153 / 0.270）。 |
| `SPNv2_BiFPNConvNeXt_v3_261123` | 2026-11-23 | 0.2118 / 9.78° / rej 7 | 0.3479 / 16.48° / rej 1 | 0.0200 / 0.86° | 在 v2 基础上去掉 efficientpose 改双头：lightbox final_pose 0.212、sunlamp 0.348。 |
| `SPNv2_GTBBox_v1_261118` | 2026-11-18 | 0.0695 / 3.15° / rej 1 | 0.1584 / 7.28° / rej 0 | 0.0070 / 0.29° | GT 框裁剪收益明确：lightbox final_pose 0.153→0.069（-54%），sunlamp 0.270→0.158（-41%），eR 同步大幅下降。 |
| `SPNv2_SegROI_v1_261124_s1` | 2026-11-24 | missing | missing | missing | （无 metrics.csv）废案：2026-11-24 启动后仅跑到第一个 epoch 的 LR 输出，无 checkpoint、无测试结果。 |
| `SPNv2_UDP_v1_261119` | 2026-11-19 | 0.2791 / 14.81° / rej 12 | 0.3085 / 16.16° / rej 0 | 0.0200 / 0.65° | 真实域相对 baseline 全面变差（lightbox 0.153→0.279，sunlamp 0.270→0.309），但该 run 为 `DIST.SYNCBN=False`，与 baseline 的 BN ... |
| `SPNv2_UDP_v2_261121` | 2026-11-21 | missing | 0.5562 / 28.18° / rej 7 | missing | 作废：训练发散（hmap 95 → NaN，2026-11-22 03:06 NCCL collective timeout），无有效结果。 |
| `SPNv2_UDP_v2_261123` | 2026-11-23 | 0.1744 / 9.92° / rej 4 | 0.2911 / 15.31° / rej 1 | 0.0200 / 0.60° | UDP 干净单变量对照（仅 `DATASET.UDP=True`，BN 口径一致）：lightbox final_pose 0.174 vs baseline 0.153（+14.1%），sunlamp 0.291... |
| `SPNv2_baseline_v1_261113` | 2026-11-13 | 0.1528 / 8.48° / rej 2 | 0.2698 / 14.37° / rej 1 | 0.0230 / 0.83° | 建立 SPNv2 全帧基线：lightbox / sunlamp final_pose 0.153 / 0.270，作为后续实验的对照基准。 |

## SPNv3 复现历程（ViT-B）（`experiments/legacy_spnv3/`，13 条）

| EXP_NAME | 日期 | lightbox | sunlamp | synthetic | 结论 / 状态 |
| --- | --- | --- | --- | --- | --- |
| `SPNv3_baseline_v1_261126` | 2026-11-26 | 0.1289 / 5.22° / rej 0 | 0.1392 / 6.21° / rej 0 | 0.0140 / 0.58° / rej 0 | 严格 spnv3 + keypoint RoI：final_pose 0.01398 / 0.12890 / 0.13919。 |
| `SPNv3_baseline_v2_261127` | 2026-11-27 | 0.1201 / 5.14° / rej 0 | 0.1405 / 6.25° / rej 0 | missing | 唯一变量为训练 RoI 改为 keypoint extent；lightbox 0.12011、sunlamp 0.14052。 |
| `SPNv3_baseline_v3_261128` | 2026-11-27 | 0.0617 / 2.68° / rej 0 | 0.0848 / 3.67° / rej 0 | 0.0114 / 0.47° / rej 0 | SPNv3 主 session（seed 2021）：final_pose 0.01137 / 0.06175 / 0.08483。 |
| `SPNv3_baseline_v3_261128_ens3` | 2026-11-28 | 0.0596 / 2.59° / rej 0 | 0.0788 / 3.35° / rej 0 | 0.0103 / 0.42° / rej 0 | 3-session 热图平均（seed 2021/2026/2027）：final_pose 0.01026 / 0.05960 / 0.07876。 |
| `SPNv3_baseline_v3_261128_seed2026` | 2026-11-28 | 0.0686 / 2.95° / rej 0 | 0.0863 / 3.74° / rej 0 | 0.0116 / 0.47° / rej 0 | v3 配方 + seed 2026 + 逐图增强设种：final_pose 0.01156 / 0.06863 / 0.08626。 |
| `SPNv3_baseline_v3_261128_seed2027` | 2026-11-28 | 0.0672 / 2.93° / rej 0 | 0.0870 / 3.80° / rej 0 | 0.0115 / 0.47° / rej 0 | v3 配方 + seed 2027 + 逐图增强设种：final_pose 0.01150 / 0.06716 / 0.08700。 |
| `SPNv3_baseline_v4.1_261130` | 2026-11-30 | 0.0726 / 3.25° / rej 0 | 0.0855 / 3.83° / rej 0 | 0.0101 / 0.41° / rej 0 | 相对 v4 唯一变量：backbone 预训练分辨率 224 → 384（448 输入）。 |
| `SPNv3_baseline_v4.2_261130` | 2026-11-30 | 0.0595 / 2.60° / rej 0 | 0.1302 / 5.95° / rej 0 | 0.0115 / 0.47° / rej 0 | 打包改动：head 激活 GELU + AdamW eps 1e-8 + DeepAugment 逐图 p=0.05 重采样。 |
| `SPNv3_baseline_v4.3_N_261130` | 2026-11-30 | missing | missing | missing | （无 metrics.csv）RandAugment-N 筛选未开训，没有三域结果，不能判断 N 是否有效。 |
| `SPNv3_baseline_v4.4_eps_261201` | 2026-12-01 | missing | missing | missing | （无 metrics.csv）相对 v4 的唯一变量是 AdamW eps 1e-4 → 1e-8。`results/tables` 与 `logs` 没有三域测试文件。 |
| `SPNv3_baseline_v4_261128` | 2026-11-28 | 0.0637 / 2.76° / rej 0 | 0.0861 / 3.78° / rej 0 | missing | 独立 session（seed 2025，batch 级 CAE）：lightbox 0.06374、sunlamp 0.08614。 |
| `SPNv3_baseline_v4v5_ens2_261129` | 2026-11-29 | 0.0616 / 2.69° / rej 0 | 0.0765 / 3.35° / rej 0 | 0.0099 / 0.40° / rej 0 | 2-session 热图平均（v4 + v5）：final_pose 0.00992 / 0.06157 / 0.07648。 |
| `SPNv3_baseline_v5_261129` | 2026-11-29 | 0.0694 / 3.06° / rej 0 | 0.0824 / 3.68° / rej 0 | 0.0102 / 0.42° / rej 0 | 相对 v3 唯一变量：DeepAugment 由 batch 级改为逐图 CAE 权重扰动。 |

## 分割辅助关键点线（`experiments/line_keypoints/`，22 条）

| EXP_NAME | 日期 | lightbox | sunlamp | synthetic | 结论 / 状态 |
| --- | --- | --- | --- | --- | --- |
| `zznet_keypoints_v1_partseg_261203` | missing | 0.0631 / 2.75° / rej 0 | missing | missing | missing |
| `zznet_keypoints_v2.1_segfeat_261206` | 2026-12-07 | 0.0626 / 2.81° / rej 0 | 0.0876 / 3.77° / rej 0 | 0.0102 / 0.42° / rej 0 | 相对 v2（唯一变量：表面特征零初始化相加）：lightbox +0.00084，sunlamp +0.00366，synthetic −0.00002。 |
| `zznet_keypoints_v2.2_pair_261206` | 2026-12-07 | 0.0645 / 2.84° / rej 0 | 0.0826 / 3.61° / rej 0 | 0.0102 / 0.42° / rej 0 | 相对 v2（唯一变量：关键点对表面特征交叉注意力）：lightbox +0.00270，sunlamp −0.00134，synthetic −0.00002。 |
| `zznet_keypoints_v2_surfaces_261205` | missing | 0.0618 / 2.74° / rej 0 | 0.0839 / 3.67° / rej 0 | 0.0102 / 0.42° / rej 0 | missing |
| `zznet_keypoints_v3_uniformce_261205` | missing | 0.0626 / 2.79° / rej 0 | 0.0867 / 3.85° / rej 0 | 0.0101 / 0.41° / rej 0 | missing |
| `zznet_keypoints_v4_sqrtce_261205` | missing | 0.0623 / 2.68° / rej 0 | 0.0819 / 3.64° / rej 0 | 0.0100 / 0.41° / rej 0 | missing |
| `zznet_keypoints_v5.1_band2_261206` | 2026-12-06 | 0.0625 / 2.79° / rej 0 | 0.0819 / 3.67° / rej 0 | 0.0102 / 0.42° / rej 0 | 相对 v5（半径 0）：lightbox −0.00032，sunlamp +0.00184，synthetic −0.00016。真实域一升一降。 |
| `zznet_keypoints_v5.2_loss1_261206` | 2026-12-06 | 0.0628 / 2.75° / rej 0 | 0.0873 / 3.89° / rej 0 | 0.0100 / 0.41° / rej 0 | 相对当前发布 v4.5：lightbox +2.3%，sunlamp +6.1%，synthetic −5.6%。 |
| `zznet_keypoints_v5_boundary_261206` | missing | 0.0628 / 2.69° / rej 0 | 0.0801 / 3.56° / rej 0 | 0.0104 / 0.43° / rej 0 | missing |
| `zznet_keypoints_v6_dist_261207` | missing | 0.0692 / 3.07° / rej 0 | 0.1033 / 4.46° / rej 0 | 0.0131 / 0.54° / rej 0 | missing |
| `zznet_keypoints_v6_layout_261207` | missing | 0.0650 / 2.85° / rej 0 | 0.1013 / 4.40° / rej 0 | 0.0140 / 0.58° / rej 0 | missing |
| `zznet_keypoints_v7.1_boundary_261207` | 2026-12-08 | 0.0701 / 3.06° / rej 0 | 0.0925 / 4.16° / rej 0 | 0.0107 / 0.44° / rej 0 | 相对 v7：lightbox −0.00267，sunlamp +0.00043，synthetic +0.00013。真实域不是两个都更好。 |
| `zznet_keypoints_v7_conv_261207` | 2026-12-08 | 0.0727 / 3.23° / rej 0 | 0.0921 / 4.13° / rej 0 | 0.0106 / 0.43° / rej 0 | 相对 v4.5：lightbox +0.01136，sunlamp +0.00983，synthetic −0.00005。两真实域都变差。 |
| `zznet_keypoints_v9.1.1_lora16_261209` | 2026-12-09 | 0.1817 / 8.21° / rej 0 | 0.1525 / 6.94° / rej 0 | 0.0158 / 0.66° / rej 0 | 相对 v4.5：lightbox +0.12028，sunlamp +0.07026，synthetic +0.00514。三个域都差于发布版。 |
| `zznet_keypoints_v9.1.2_lora3e4_261209` | missing | 0.2331 / 9.88° / rej 0 | 0.2107 / 9.20° / rej 0 | 0.0238 / 1.01° / rej 0 | missing |
| `zznet_keypoints_v9.2.1_bb5e4_261209` | missing | 0.1055 / 4.61° / rej 0 | 0.1230 / 5.58° / rej 0 | 0.0120 / 0.49° / rej 0 | missing |
| `zznet_keypoints_v9_dinosurf_261208` | 2026-12-08 | 0.0590 / 2.59° / rej 0 | 0.0825 / 3.60° / rej 0 | 0.0097 / 0.40° / rej 0 | 相对 v4.5：lightbox −0.00237，sunlamp +0.00026，synthetic −0.00088。 |
| `zznet_keypoints_v9_dinosurf_261208_e30` | 2026-12-08 | 0.0604 / 2.64° / rej 0 | 0.0815 / 3.56° / rej 0 | 0.0097 / 0.39° / rej 0 | 相对 v4.5：lightbox −0.00104，sunlamp −0.00076，synthetic −0.00097。 |
| `zznet_keypoints_v9_dinosurf_save20_261210` | missing | missing | missing | missing | （无 metrics.csv） |
| `zznet_keypoints_v9_dinouni_261208` | 2026-12-08 | 0.0613 / 2.70° / rej 0 | 0.0842 / 3.70° / rej 0 | 0.0097 / 0.40° / rej 0 | 相对 v4.5：lightbox −0.00011，sunlamp +0.00187，synthetic −0.00089。 |
| `zznet_keypoints_v9_hmap_261208` | 2026-12-09 | 0.1258 / 5.38° / rej 0 | 0.1231 / 5.71° / rej 0 | 0.0133 / 0.55° / rej 0 | 相对 v4.5：lightbox +0.06446，sunlamp +0.04082，synthetic +0.00268。三个域都差于发布版。 |
| `zznet_keypoints_v9_surf_261208` | 2026-12-09 | 0.1128 / 4.87° / rej 0 | 0.1147 / 5.03° / rej 0 | 0.0132 / 0.56° / rej 0 | 相对 v4.5：lightbox +0.05145，sunlamp +0.03243，synthetic +0.00253。三个域都差于发布版。 |

## 前景锁定增强线（FG_LOCK）（`experiments/line_preprocess/`，1 条）

| EXP_NAME | 日期 | lightbox | sunlamp | synthetic | 结论 / 状态 |
| --- | --- | --- | --- | --- | --- |
| `zznet_preprocess_v1_fgstyle_261203` | missing | 28.887 / 0.6528 / 26.62% | missing | missing | 负结果。对照 v4.5 的 lightbox E_pose 0.06139，本次 0.65279，恶化约 10 倍；中位角误差 8.39°，均值几乎全部由尾部撑起。 |

## 官方离线权重参照（`experiments/reference/`，1 条）

| EXP_NAME | 日期 | lightbox | sunlamp | synthetic | 结论 / 状态 |
| --- | --- | --- | --- | --- | --- |
| `official_offline` | 2026-11-12 | 0.1415 / 8.00° / rej 3 | 0.2267 / 12.44° / rej 4 | 0.0267 / 2.29° / rej 0 | 官方 SPNv2 权重离线评测：两真实域 final_pose 为 0.14148 / 0.22673，明显弱于自训 SPNv3。 |

## 探针（`experiments/probes/`，按类别）

- **baseline_s**（7）：`zznet_probe_cae_latent_261211`, `zznet_probe_consist_surface_run2_261215`, `zznet_probe_consist_uniform_run2_261215`, `zznet_probe_consistency_purity_261215`, `zznet_probe_gap_p123_261211`, `zznet_probe_head_k4_261211`, `zznet_probe_heatmap_edge_261211`
- **line_keypoints**（8）：`seg_ap_fullframe_261208`, `seg_ap_paper_261208`, `zznet_keypoints_v6_delta_261207`, `zznet_keypoints_v6_gate_261207`, `zznet_keypoints_v8_layprior_261208`, `zznet_keypoints_v91_hilcf_261209`, `zznet_keypoints_v91_peak_261209`, `zznet_keypoints_v91_resid_261209`
- **legacy_spnv3**（13）：`audit_p0p1_261129`, `contour_mirror_cues_261201`, `feature_mirror`, `lowlight_mechanism`, `mirror_competition`, `probe_bnneck`, `probe_ctl`, `probe_noln`, `repro_audit2_261130`, `style_mechanism`, `sub400`, `v1_recheck_probe400`, `xyz_mismatch_injection_261201`

逐条探针结论见 [probes.md](probes.md)。

## 计数说明

- `baseline_s` 35 条含：冻结基线 1 + `zznet_v1.1` 三 seed（含 seed 2025 的 noflip_shift）3 + Stage 3 其余单变量/强对照 5（noflip/keep/shift/attw/attw12）+ Stage 4 臂 26（C1/C2、N2、N3、K1×2、D2-A、D2-B×3、MidGeom A×1、B×3、C/D、F/G、H×3、I、M/N、O、dense P）。
- `baseline_b` 目录下仅保留 `zznet_baseline` 之一条；14 个历史单变量对照记录在 `configs/archive/baseline_b/`、历史 review 与结果表中，具体见 `10_Archive/history/`。
- `legacy_spnv3` 13 条中 `v4.3_N`、`v4.4_eps` 无 `metrics.csv`（未训练/未测），保留 notes 作为负/未完成记录。
- `line_keypoints` 22 条中部分只有 `metrics.csv`（notes 在旧文档/本知识库汇总），`v9.2_dinos16` 无结果（source dir cleaned before merge）。
- 探针计数：baseline_s 7 + line_keypoints 8 + legacy_spnv3 13 = 28。
