---
id: KB-06-023
title: MiDGeom-CrossMatch：训练期跨视图关键点检索监督
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-27
updated: 2026-12-27
audience: [human, agent]
tags: [stage4, midgeom-cross-match, cross-view-matching, auxiliary-loss, implementation, negative]
sources:
  - configs/active/zznet-S-midgeom-cross-match.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - src/nets/heads/vitpose_cross_match.py
  - src/nets/loss/cross_match_loss.py
  - src/tools/diagnostics/verify_midgeom_cross_match.py
  - results/diagnostics/midgeom_cross_match_verify/summary.json
  - results/diagnostics/midgeom_cross_match_verify/paired_vs_h.json
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 06_Hypotheses/midgeom-rotation-competition.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# MiDGeom-CrossMatch：训练期跨视图关键点检索监督

## 0. 状态与结论先行

- **已交付实现、配置、无数据自检，并完成 seed 2025 训练与三域全量测试**；已登记实验记录，但未锁定方法、未推进阶段、未正式关闭方向。
- 直接对照：MiDGeom-H seed 2025 `zznet-S_baseline_v2_midgeom_h_261220_seed2025`（LB `E_q*` 2.739549° / `E_t*` 0.01530 / `E_pose*` 0.06312 / fail30 50；SL 3.261023° / 0.01791 / 0.07482 / 19；SY 0.596417° / fail30 5）。
- 实验：`zznet-S_baseline_v2_midgeom_cross_match_261227_seed2025`（seed 2025，GPU 0，30 epochs）。相对直接对照 H，三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 LB/SL 更多（LB 2.909660° / 0.01765 / 0.06843 / 63；SL 3.425466° / 0.02106 / 0.08085 / 23；SY 0.607445° / 0.00398 / 0.01459 / 5；reject 0），状态 `negative`。单 seed 探索，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭。
- 工程自检：`src/tools/diagnostics/verify_midgeom_cross_match.py` **26/26** 通过（`results/diagnostics/midgeom_cross_match_verify/summary.json`）。
- 参数/FLOPs 与 H 完全相同（无新增可学习参数）：训练 Params 23,927,991 / 推理 Params 22,725,003（训练专用 1,202,988）/ 推理 FLOPs 48,070,150,144；`cost.json` latency 4.366 ms median / 4.469 ms P95（batch 1，1500 frames，synthetic 最后写入）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`。

## 1. 研究假设

> 合成域单图监督缺少跨视角的关键点对应约束；若要求同一关键点在主热图头特征上能匹配到同 batch 另一近视角图像中的对应位置，可能提升特征的关键点可定位性，并缓解光照/域偏移下的错位与严重旋转失效。预期两真实域 `E_q*` 与 `fail30` 受益，合成域不显著退化。

- Setting / inference contract：Protocol A，GT RoI ×1.2，448 输入，11 点热图，UDP/DARK，plain EPnP，单模型单次前向；推理不计算匹配、不读取位姿标签，路径与 H 相同。
- Failure mode / measurable signature：两真实域 `E_q*`、`E_pose*`、`fail30` 与逐帧救援/新增、J6；训练期 `match_kl`、`match_valid_fraction`、`match_pair_deg` 只作优化与配对监控。
- Intervention：仅主热图头训练期新增无参数跨视图关键点检索 KL，作用于第二次 GELU 后解码特征；不改 Backbone、Decoder、其他损失、增强或优化器。
- Competing mechanisms：额外辅助损失的正则/优化动态、近视角配对偏置（训练期 batch 内观测方向最近邻）、检索目标与主热图 MSE 共享特征可能相互干扰；无训练结果前不能归因。与 RotationCompetition 互斥，二者同时开启被配置校验拒绝。

## 2. 固定 MiDGeom-H 配方（不变）

- DeiT III ViT-S/16（IN-22K→IN-1K），448²，D2-B（noflip + shift + 原表面局部曝光增强），Synthetic-only，seed 2025，30 epochs，batch 32，AdamW + cosine + warmup，BF16，`AUTO_RESUME False`。
- H 的 12 层独立投影拼接、44 通道 `geom_dir`、camera 方向、`gaussian_target`、`L_geo=0.5*(L_pos+L_dir)`、`NAMES/LOSS_HEADS=['heatmap','geom_dir']`、`LOSS_FACTORS=[1.0,0.1]` 全部保留。
- 不增加其他辅助分支、新增强、蒸馏、一致性、TTA/ensemble、RANSAC 或拒识；不加载 H 训练结果，从相同原始预训练权重独立训练。

## 3. 实现

- `src/nets/heads/vitpose.py`：`ViTPoseHead.decode_features(features)` 返回两次反卷积/归一化/激活后的 `z=[B,128,112,112]`；`decode` 继续调用 `self.head(z)`；原层名、初始化和参数键不变。
- `src/nets/heads/vitpose_cross_match.py`：`ViTPoseCrossMatchHead` 继承 `ViTPoseHead`；训练前向解码一次 `z`，原 MSE 热图损失不变，附加 `match_weight * loss_match`。推理/无标签路径只走原解码并返回 11 热图，不构建匹配。
- `src/nets/loss/cross_match_loss.py`：`cross_match(z, keypoints, rotationmatrix, translation, heatmap, tau=0.07, input_size=(448,448))`：`v = normalize(-R t)`（`R=rotationmatrix.T`，物体到相机；`r=-(M t)`），每张源图 a 在 batch 内取观测方向 cosine 最大的另一张有效图 b 为供体；`keypoints` 连续 GT 坐标经 UDP 映射到 28×28 热图坐标 `xy`，`grid_sample` 双线性采样 `z` 得到源关键点特征 `q`；`q` 对供体全位置归一化特征 `keys` 做 `logits = q·keys / tau` 的 cosine softmax，目标为供体同一关键点归一化 GT 高斯热图 `T_b`，`L_match = mean_valid KL(T_b || P_{a→b})`；点/姿态无效或缺失时排除，全无效返回可微零；两侧特征均不 detach，损失在 autocast 关闭下 FP32 计算。
- `L_total = L_main + 0.1 * L_geo + 0.03 * L_match`；权重来自配置且只加一次。新增日志（detached）：`hmap`（原 MSE）、`match_kl`、`match_weighted`、`match_valid_fraction`、`match_pair_deg`。
- `src/nets/build.py`：仅开启本开关的模型实例去重追加实例级 `head_target_keys += ('keypoints', 'rotationmatrix', 'translation')`；全局 `_RESEARCH_TARGETS`、数据集、采样器与增强代码不变；训练缺目标字段明确 `KeyError`，推理无需标签。
- TensorBoard：`TB_KEY_TAGS` 与 `export_tensorboard.py::KEY_TAGS` 同步新增 `train/match_kl`、`train/match_weighted`、`train/match_valid_fraction`、`train/match_pair_deg`。

## 4. 配置隔离

`configs/active/zznet-S-midgeom-cross-match.yaml` 相对 MiDGeom-H 的有效差异仅 `EXP_NAME`、`CROSS_MATCH.ENABLE=True`、`CROSS_MATCH.TEMPERATURE=0.07`、`CROSS_MATCH.WEIGHT=0.03`（默认均为 `False` / 正数，关闭时与 H 逐位一致）。开启要求 `MODE=research` + MiDGeom-H 布局（12 层独立投影、camera、`gaussian_target`）+ 原 ViTPose 主头 + MSE + 原 448²/UDP/11 点/GT RoI/plain EPnP 协议；拒绝 RotationCompetition、Pair 系列、Detail、RotationProjection、CADFeedback/CADReadout、Consistency、Distillation、FourierMix、GRAD_PROJECTION、STRUCTURAL_DIRECTION、probe/ensemble/ODR 等叠加。

## 5. 无数据自检摘要（26/26）

- 配置相对 H 仅声明字段变化；开关关闭等同 H；非法温度/权重/模式/叠加组合被拒绝；历史配置仍可校验。
- UDP 坐标与 xy 次序、非单位旋转与平移下的观测方向和供体配对、双线性采样与 KL 向量化实现相对手算参考误差 `<1.3e-6`（`7.7414236` vs `7.7414249`）。
- 越界/非有限点与无效姿态被隔离且不污染有效对；无有效条目返回可微零；查询侧与检索侧梯度均非零。
- 同 seed 初始化与 H 共享参数逐位一致且无新增可学习参数；启用时 target key 扩展；H 与关闭开关前向损失/梯度逐位一致；总损失权重只加一次；单图训练匹配项为零；混合 batch 推理与 H 一致且不调用匹配；eval 忽略标签；缺训练目标清晰报错；无实例图缓存。
- 严格重载与 `strip_training_only_heads()` 保留推理输出一致；训练/推理参数量与 FLOPs 与 H 相同；FP32/BF16 有限；TensorBoard tags 与导出映射一致。

## 6. 实测结果（seed 2025，单模型探索）

记录：`experiments/baseline_s/zznet-S_baseline_v2_midgeom_cross_match_261227_seed2025/`、`results/diagnostics/midgeom_cross_match_verify/paired_vs_h.json`。训练 2026-12-27 13:16:57–19:56:40（约 6h39m，rc=0）；19:56:40–20:07:39 三域全量测试 rc=0。`model_final.pth.tar`，Protocol A + strict spnv3，reject 0。

| 域 | `E_q*` [deg] | `E_t*` | `E_pose*` | fail30 |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.909660 | 0.01765 | 0.06843 | 63 (0.935%) |
| sunlamp | 3.425466 | 0.02106 | 0.08085 | 23 (0.824%) |
| synthetic | 0.607445 | 0.00398 | 0.01459 | 5 (0.042%) |

- 相对同 seed H：LB `E_q*` +0.170111°、fail30 50→63；SL +0.164443°、fail30 19→23；SY +0.011028°、fail30 5→5。逐帧配对 fail30：LB 救回 14 / 新增 27 / 持续 36，SL 7 / 11 / 12，SY 1 / 1 / 4。三域 `E_q*`/`E_t*`/`E_pose*` 均更高。
- 训练监控：第 30 轮 `hmap 2.07`、`geom_dir 2.19`、`match_kl 0.521`、`match_weighted 1.56e-2`、`match_valid_fraction 0.945`、`match_pair_deg 18.2°`；只说明检索目标可优化，不代表定位改善。

## 7. 后续判读与风险

- 跨视图匹配 KL 在 seed 2025 单模型三域均未带来改善（`negative`）；不据此正式关闭该方向，也不把退化归因于匹配损失或供体选择等单一组件（单 seed、无消融）。
- 近视角供体定义仅基于 batch 内观测方向余弦，不等于真实图像外观相似度；配对覆盖 `match_valid_fraction` 约 0.945。
- HIL 为开发域；不按 HIL 选轮次/调参/改协议；结果按分域变化与退化报告。
