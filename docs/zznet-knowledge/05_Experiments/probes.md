---
id: KB-05-007
title: 探针记录索引（28 个 probe）
category: 05_Experiments
type: catalog
status: active
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [probes, baseline-s, legacy-spnv3, line-keypoints, diagnostics, catalog]
sources:
  - experiments/probes/
related:
  - 05_Experiments/experiment-catalog.md
  - 04_Diagnostics/README.md
evidence_level: primary
---

# 探针记录索引（28 个 probe）

原始记录在 `experiments/probes/<category>/<NAME>/notes.md`（部分含 `metrics.csv`/`config.yaml`）。下表汇总结论，详细数字见各 probe notes / `metrics.csv`。

## baseline_s（7）

| Probe | 日期 | 结论 |
| --- | --- | --- |
| `zznet_probe_cae_latent_261211` | 2026-12-11 | 随机 CAE 潜变量路径接通；option 0 与二值化放大一致；option 8 调用 conv2d 1 次；正向 |
| `zznet_probe_consist_surface_run2_261215` | 2026-12-15 | C2 1-epoch pilot 通过：loss 有限、梯度回传、cons_feat_cos 0.9536、cos 0.177；按原配方进 30 轮 |
| `zznet_probe_consist_uniform_run2_261215` | 2026-12-15 | C1 1-epoch pilot 通过：loss 有限、cons_feat_cos 0.9562、cos 0.179；关闭 consistency 与 baseline 逐位一致 |
| `zznet_probe_consistency_purity_261215` | 2026-12-15 | purity 0.75 下无空样本、有效 token 171、近侧视 2.28 面；小面保留 21.7%；冻结 0.75 用于 C1/C2 |
| `zznet_probe_gap_p123_261211` | 2026-12-11 | P1 原图 ghost 影响小（均值抬高 0.167°）；P2 出框率 ~30% 但框内误差小；P3 DARK padding 差 −0.00027° 可忽略 |
| `zznet_probe_head_k4_261211` | 2026-12-11 | k4 deconv 混邻 token；k2 不混但参数量 21,938,571 对不上 22.7M；k4 正向 |
| `zznet_probe_heatmap_edge_261211` | 2026-12-11 | UDP `pt=1` 饱和到最后 center 447；贴边 DARK 可到 x≈449.014；边界行为与定义一致 |

## line_keypoints（8）

| Probe | 日期 | 结论 |
| --- | --- | --- |
| `seg_ap_paper_261208` | 2026-12-08 | GT crop 下 seg AP 87.84 / 84.29；seg head 工作正常 |
| `seg_ap_fullframe_261208` | 2026-12-08 | full-frame AP 降到 30.47 / 19.81；tight-crop segmenter 不能直接用于全图 |
| `zznet_keypoints_v6_delta_261207` | 2026-12-07 | δ p01=0.4193；仅由 synthetic 决定 |
| `zznet_keypoints_v6_gate_261207` | 2026-12-07 | layout gate α=1.844<5；可区分点对但不足产生 pose 收益 |
| `zznet_keypoints_v8_layprior_261208` | 2026-12-08 | negative：layout 预测对 large-error points 更近次数 <50%；准确点被增 4–9 px |
| `zznet_keypoints_v91_hilcf_261209` | 2026-12-09 | 失败帧 ~6 点同时无 8 px 候选；GT 替换窗内点仅救回 4/62 与 1/38 |
| `zznet_keypoints_v91_peak_261209` | 2026-12-09 | clean synthetic 误差在 8 px 内；whiteout 才出现缺峰；Top-3 只收回 16 点 |
| `zznet_keypoints_v91_resid_261209` | 2026-12-09 | negative：local heatmap+RGB 小头不能预测真实域姿态修正；B/C 参数 45874/55186 |

## legacy_spnv3（13）

| Probe | 日期 | 结论 |
| --- | --- | --- |
| `audit_p0p1_261129` | 2026-11-29 | SPNv3-B v3 三 seed 失败机制系统性（共享弱光/镜像竞争区域），阈值穿越随机；解码/EPnP/集成非跨域差距来源 |
| `contour_mirror_cues_261201` | 2026-12-01 | oracle 轮廓/部件/对应均能把 GT 排在 mirror 前；部件 margin 更高；天线并入机体后部件选择降到 0.940 |
| `feature_mirror` | 未标日期 | ≥170° flip 样本的 mirror-pair feature 相似度高于 matched control；子集机制证据 |
| `lowlight_mechanism` | 未标日期 | 无训练亮度/对比度编辑未在 600 张 lightbox 上制造 mirror peaks；不足以改训练 |
| `mirror_competition` | 未标日期 | 风格 alpha 下特征 margin 与 heatmap own−mirror margin；union clean heatmap margin +0.0454 → a1.00 −0.0855 |
| `probe_bnneck` | 2026-11-23 | ConvNeXt probe 对照；见 `experiments/probes/legacy_spnv3/probe_bnneck/notes.md` |
| `probe_ctl` | 2026-11-23 | 微调对照 final_pose 0.36731；sunlamp_probe400 子集 |
| `probe_noln` | 2026-11-23 | 去掉 4 个输出 LayerNorm 后 0.39907（比 ctl 差 8.6%）；LN 不是 v2 退化主因；ConvNeXt 方向结项 |
| `repro_audit2_261130` | 2026-11-30 | 训练标注 24.32% 至少 1 keypoint 越界；全零通道 2.868%；LightBox 当前解码接近该口径最佳 |
| `style_mechanism` | 未标日期 | flip-union n=9 上 style/order/DeepAug 的 eR 均值都高于 clean；样本太少不改配方 |
| `sub400` | 2026-11-23 | sunlamp_probe400 基准行 final_pose 0.36260；子集比全量更容易，仅同子集比较 |
| `v1_recheck_probe400` | 2026-11-23 | v1 stage-1 同子集 0.22675，比 v2 原模型 0.36260 好 37.5%；v2 退化不是子集口径 |
| `xyz_mismatch_injection_261201` | 2026-12-01 | 注入比例约 0.55 时 scoring 与 PnP 候选一起失效；热图候选仍覆盖正确姿态；瓶颈是打分 |

> 注：历史 probe 中 `probe_bnneck` 的完整数字见原 notes；本表只保留可引用结论。`experiments/probes/legacy_spnv3/` 中部分目录名未带日期，保留原名以免丢证据。
