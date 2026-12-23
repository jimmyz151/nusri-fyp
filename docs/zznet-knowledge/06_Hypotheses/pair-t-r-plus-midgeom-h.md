---
id: KB-06-009
title: Pair-T：原始 Pair-R 与原始 MiDGeom-H 的联合训练
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-22
updated: 2026-12-22
audience: [human, agent]
tags: [stage4, pair-t, pair-r, midgeom-h, combination, D2-B, implementation]
sources:
  - configs/active/zznet-S-pair-t.yaml
  - configs/active/zznet-S-pair-r.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - src/config/default.py
  - src/nets/build.py
  - src/nets/heads/vitpose_pair_r.py
  - src/nets/heads/geom_direction.py
  - src/tools/diagnostics/verify_pair_t.py
related:
  - 06_Hypotheses/approximate-symmetry-pair-r.md
  - 06_Hypotheses/middle-geometry-supervision.md
  - 00_Index/current-state.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: hypothesis
---

# Pair-T：原始 Pair-R 与原始 MiDGeom-H 的联合训练

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**：组合开关、配置、日志标量与 `verify_pair_t.py` 已落地。**未启动训练、测试、真实数据 Probe、单 epoch 或子集评估**。未改 `README.md`，未写入任何训练/测试数字。
- 直接历史对照（seed 2025）：D2-B `zznet-S_baseline_v1.9_d2b_261217_seed2025`、H `zznet-S_baseline_v2_midgeom_h_261220_seed2025`、R `zznet-S_baseline_v3_pair_r_261222_seed2025`。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v3_pair_t_261222_seed2025`。当前 `experiments/`、`checkpoints/`、`logs/`、`results/tables/` 无同名目录。建议 GPU 1。
- 工程自检：`src/tools/diagnostics/verify_pair_t.py` 24/24 通过（`results/diagnostics/pair_t_verify/summary.json`，`cuda:0`，含 BF16）。构建实测训练参数 24,048,567、推理参数 22,845,579、推理 FLOPs 48,185,985,024。
- 本实验是二因素组合，不预先假定 R 与 H 互补。

## 1. 研究假设

> MiDGeom-H 在全部 12 个 Transformer Block 上施加训练期三维几何中间监督；Pair-R 在最终热图头中分解近似对称点对的共享位置与身份分配。二者分别作用于特征学习与最终输出表示。联合训练是否能同时保留 R 的 Lightbox 精度收益和 H 在 Sunlamp 上的几何泛化优势，需正式训练后比较。

- Setting / inference contract：Protocol A，GT RoI ×1.2，448 输入，11 点热图，UDP/DARK，plain EPnP，单模型单次前向。推理只保留 Backbone + Pair-R。
- Intervention：`T = 原始 Pair-R + 原始 MiDGeom-H`。两者只共享 Backbone 特征与正常反传。
- 禁止：Pair-S 动态位置、改 R 表示/损失、改 H 投影/几何目标、特征融合、额外 attention、梯度投影、动态损失平衡、新监督标签、H↔R 预测互喂、额外 detach。

## 2. 二因素设计

| 臂 | H | R |
| --- | --- | --- |
| D2-B | 无 | 无 |
| MiDGeom-H | 有 | 无 |
| Pair-R | 无 | 有 |
| Pair-T | 有 | 有 |

探索性比较统一 seed 2025。交互项 `I = E_T - E_H - E_R + E_D2B` 只作辅助，不能单独判定方法有效。

## 3. 数据流与损失

- 训练：Backbone 返回 `features[0]`（最终特征）+ `features[1:]`（12 层 Block 直接输出，Final LayerNorm 前，去 CLS）。
- Pair-R 只读 `features[0]`，输出 11 张有序热图；损失 `L_R = L_main + 0.10 L_pair + 0.25 L_assign`。
- MiDGeom-H 只读 12 层直接输出，独立投影后进原 `GeomDirectionHead`；`L_geo = 0.5 (L_pos + L_dir)`。
- `HEAD.NAMES/LOSS_HEADS = ['heatmap','geom_dir']`，`LOSS_FACTORS = [1.0, 0.1]`，`LOSS_NUMS = [1, 1]`。
- `L_total = L_R + 0.10 L_geo`。heatmap 头返回已加权的 `L_R`；geom_dir 头返回未乘外层 0.1 的 `L_geo`。
- 研究模式全局白名单仍含 `direction`；R 实例级扩展 `keypoints`。baseline 全局白名单不变。

## 4. 配置兼容

- 新开关 `MODEL.HEAD.R_WITH_MIDGEOM_H`，默认 False。
- 关闭时，原始 R 互斥校验完全保留：单 heatmap 头、`LOSS_FACTORS [1.0]`、禁止 middle supervision。
- 仅当 `MODE=research`、`R_ENABLE`、组合开关、原始 H 配方、预定损失权重与 `TEST.HEAD ['heatmap']` 同时满足时允许组合。
- `R_DYNAMIC_POSITION` 属于 Pair-S，默认 False；T 保持 False、不实现 S。S 与 T 同时开启会被拒绝。
- 拒绝 R+B/G/I/M/N/O、R+Joint-Q、R+consistency、R+distillation、非预定辅助权重。

## 5. 初始化、推理与成本口径

- 从原始 DeiT III 预训练 Backbone 训练，不加载已训练的 R/H/B/D2-B 全模型。
- 同 seed 下 Backbone 与 Pair-R Head 初始化应与独立 R 一致；H 投影与几何头沿用 H 的构造与 RNG 恢复。
- `GeomDirectionHead.training_only=True`；eval 不注册 H hook、不缓存 12 层特征、不执行辅助头。
- `strip_training_only_heads` 只移除 H，保留 R 身份分配分支。
- 理论值（须由构建实测核对，不得冒充实测）：训练参数 24,048,567；推理参数 22,845,579；推理 FLOPs 与 R 相同 48,185,985,024。

## 6. 工程自检与拟执行命令

脚本：`src/tools/diagnostics/verify_pair_t.py` 24/24 通过。结果写 `results/diagnostics/pair_t_verify/summary.json`。不读 SPEED+ 原始数据。原 `verify_pair_r.py` 在本次配置改动后仍 28/28 通过。

正式训练/测试须另获用户确认。建议命令（未执行）：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-pair-t.yaml
export EXP=zznet-S_baseline_v3_pair_t_261222_seed2025

"$PY" src/train.py --cfg "$CFG" \
  EXP_NAME "$EXP" SEED 2025 AUTO_RESUME False VERBOSE True

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV lightbox/labels/lightbox.csv TEST.REPORT_COST True

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv

"$PY" src/tools/test.py --cfg "$CFG" EXP_NAME "$EXP" VERBOSE True \
  TEST.MODEL_FILE "$EXP/model_final.pth.tar" \
  TEST.TEST_CSV synthetic/labels/validation.csv
```

单 seed 只作探索，不宣称显著、不锁定、不正式关闭。
