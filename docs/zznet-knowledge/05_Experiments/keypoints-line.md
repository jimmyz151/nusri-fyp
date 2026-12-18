---
id: KB-05-005
title: 分割辅助关键点线（keypoints line v1–v9.2）
category: 05_Experiments
type: note
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [keypoints-line, segmentation, part-level, surface, layout, mirror, DINOv3, LoRA, negative]
sources:
  - docs/knowledge/keypoints-line.md
  - experiments/line_keypoints/
  - experiments/probes/line_keypoints/
  - configs/archive/line_keypoints/
related:
  - 05_Experiments/probes.md
  - 05_Experiments/ablations-and-lessons.md
  - 07_Decisions/closed-directions.md
evidence_level: historical
---

# 分割辅助关键点线（keypoints line v1–v9.2）

2026-12-03 → 12-10 从 `keypoints` worktree 并入（branch `keypoints`，commit `d6cc05a`）；22 model experiments + 8 probes。记录：`experiments/line_keypoints/`；配置：`configs/archive/line_keypoints/`；per-frame：`results/tables/line_keypoints/`。权重与源码未复制，原 worktree 于 2026-12-14 删除；重评需按 archived configs 重写代码/重训。

> 前提：整条线用 ViT-B/16（~86M），高于 25M small-model reference；分数只回答“机制是否有信号”，不能直接进 S 主表。单 seed、synthetic-only train、strict spnv3。Control baseline = B 线 `zznet_baseline`：LB 0.06139 / SL 0.08228 / SY 0.01062（final_pose）。

## 1. 版本阶梯（final_pose）

| Experiment | 主变量 / 相对上一步 | lightbox | sunlamp | synthetic | 状态 / 备注 |
| --- | --- | ---: | ---: | ---: | --- |
| v1_partseg | 6-class part segmentation 辅助头（factor 0.1） | 0.06314 | missing | missing | lightbox only |
| v2_surfaces | 改 7-class surface labels | 0.06180 | 0.08393 | 0.01020 | 起点 |
| v2.1_segfeat | 零初始化 surface features 加进 heatmap head | 0.06264 | 0.08759 | 0.01018 | negative |
| v2.2_pair | keypoint-to-surface feature cross attention | 0.06450 | 0.08259 | 0.01018 | negative |
| v3_uniformce | uniform class weights | 0.06260 | 0.08669 | 0.01015 | 对照 |
| v4_sqrtce | sqrt class weights | 0.06231 | 0.08186 | 0.01005 | 对照 |
| v5_boundary | face boundaries only + inverse weights | 0.06283 | **0.08009** | 0.01036 | SL 最好、LB 更差 |
| v5.1_band2 | boundary dilate 2 px | 0.06251 | 0.08193 | 0.01020 | negative |
| v5.2_loss1 | seg loss 0.1→1.0 | 0.06282 | 0.08729 | 0.01002 | negative |
| v6_dist | mirror-position ranking, distance gate（δ=p01=0.4193, λ=31.731） | 0.06922 | 0.10334 | 0.01311 | negative |
| v6_layout | ranking weight × part/surface total variation（α=1.844） | 0.06504 | 0.10125 | 0.01405 | negative |
| v7_conv | layer-8 conv residual | 0.07275 | 0.09211 | 0.01057 | negative |
| v7.1_boundary | layer 8 + boundary supervision | 0.07008 | 0.09254 | 0.01070 | negative |
| v9_dinouni | DINOv3 ViT-B + uniform consistency sampling | 0.06128 | 0.08415 | 0.00973 | reference arm |
| v9_dinosurf | same + surface consistency sampling | **0.05902**（e29） | 0.08254 | 0.00974 | best LB（epoch 29，pick 违规） |
| v9_dinosurf_e30 | same-epoch control（e30） | 0.06035 | 0.08152 | 0.00965 | 同 epoch 对照 |
| v9_dinosurf_save20 | epoch ladder 20–30 | see `epoch_ladder.csv` | same | — | post-hoc model selection only |
| v9_hmap | consistency off，backbone LR 1e-4 | 0.12585 | 0.12310 | 0.01330 | negative |
| v9_surf | consistency on，backbone LR 1e-4 | 0.11284 | 0.11471 | 0.01315 | negative |
| v9.1.1_lora16 | full finetune→frozen base + LoRA r16 | 0.18167 | 0.15254 | 0.01576 | negative |
| v9.1.2_lora3e4 | LoRA r16, peak LR 3e-4 | 0.23310 | 0.21075 | 0.02382 | negative |
| v9.2.1_bb5e4 | backbone LR 5e-4 | 0.10548 | 0.12301 | 0.01202 | negative |
| v9.2_dinos16 | DINOv3 ViT-S/16 | missing | missing | missing | source dir cleaned before merge；config only |

- `v9_dinosurf_save20` best epoch 25 lightbox 0.05991、epoch 30 0.06172；按真实域挑 epoch 违规，记录为不可用证据。
- 注意 `v9_dinosurf_261208`（e29）与 `_e30` 必须用同轮比较；不要用 e29 对 `dinouni` e30。

## 2. Probe 结论（`experiments/probes/line_keypoints/`）

| Probe | 结论 |
| --- | --- |
| `seg_ap_paper_261208` | GT-box crop 下 seg AP 87.84 / 84.29；seg head 本身工作 |
| `seg_ap_fullframe_261208` | full-frame 降到 30.47 / 19.81；tight-crop seg head 不是 full-frame segmenter |
| `zznet_keypoints_v6_delta_261207` | δ = synthetic full-set peak-diff p01 = 0.4193；120/11991 frames below δ；δ、λ 仅由 synthetic 决定 |
| `zznet_keypoints_v6_gate_261207` | layout gate α=1.844（<5）；能区分 point pairs 但不足以带来 pose gain |
| `zznet_keypoints_v8_layprior_261208` | negative：predicted layout 更近的 large-error points 少于一半，且 fusion 给准确点增加 4–9 px 误差 |
| `zznet_keypoints_v91_hilcf_261209` | failure frames 约 6 个点同时没有 8 px 内候选；用 GT 替换 in-window 点只救回 4/62 与 1/38 |
| `zznet_keypoints_v91_peak_261209` | clean synthetic error 在 8 px 内；missing peaks 只在 whiteout 出现；Top-3 只收回 16 点 |
| `zznet_keypoints_v91_resid_261209` | negative：local heatmap + RGB patch 无法预测改善真实域 pose 的修正；B 45874 / C 55186 params |

## 3. 关闭路线（最重要的负面证据）

| Route | 证据 | 对后续假设的含义 |
| --- | --- | --- |
| Surface/part semantic auxiliary supervision（plain seg / face / part / dual-task） | v1–v5.2 未超过 B-line default；最好仅 SL 0.08009 | 覆盖 MF/MP/MFP：普通 multi-task regularization 不改善 cross-domain localization；不要单独重开 |
| Surface feature fusion（add / cross-attention） | v2.1 LB +0.00084；v2.2 LB +0.00270 | N1 “keep predicted region inside inference” 的轻量前身已失败 |
| Structure/layout prior as ranking or coarse heatmap | v6_dist/v6_layout/v8 layprior 全退化 | L2/L1 需要新可证伪形式，不只是改权重 |
| Mirror-peak reranking / single-point voting | hilcf：failure frames 平均仅 1.69–1.79 近候选；即使 GT 选峰仍剩 35/19 帧 >30° | L3 前提（正确峰存在）在部分 B-line 帧不成立；先在 synthetic stress 诊断 |
| Local high-resolution refinement（small head） | v91_resid：B 55186 / C 45848 params，synthetic/real 无稳定增益 | Local-window-only correction 不过域 |
| Backbone swap（DINOv3 ViT-B/S、ConvNeXt） | DINOv3 best 0.05902 仅 B-line level；低 backbone LR 崩坏 | 不是 drop-in gain；如实报 Params/FLOPs/latency；≤25M 仅 subgroup 条件 |
| Frozen base + LoRA instead of full finetune | v9.1.1 0.18167, v9.1.2 0.23310 | 直接否决：frozen base cross-domain 崩坏 |

## 4. 仍有用资产

- `configs/archive/line_keypoints/` 保留 recipes；seg-head/face/part label loading 代码（`partseg.py`、`segmentation.py`、`mirror_pair.py`、`mirror_rank.py`、`surface_consistency.py`、`lora.py` 等）只在旧 worktree，已删除；重跑需按 configs 重写。
- 8 个 probe 定义（R@1/R@3、J6、F30、in-window pixels、GT-peak upper bound）被 S 线 diagnostics 复用（见 `04_Diagnostics/README.md`）。
- `epoch_ladder.csv` 给出同一 recipe 跨 epoch 的真实域波动，可用于估计 seed/epoch noise floor（但不可用来挑 epoch）。

## 5. 与 S 线的关系

- S 线使用 ViT-S/16 + 仅 heatmap head；keypoints 线的 semantic/geometry supervision、local residual、backbone swap 全部为机制经验（negative/flat），不能进 S 主表。
- 其中 P8/P10/P12 诊断（`04_Diagnostics/p8-p10-p12.md`）在 S 线上重验了“identity 非主瓶颈 / 误差有刚体结构 / 末段特征退化”线索，为当前开放假设提供依据但非方法收益。
