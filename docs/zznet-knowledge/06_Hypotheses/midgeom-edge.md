---
id: KB-06-012
title: MiDGeom-Edge：边扩展几何监督
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-23
updated: 2026-12-23
audience: [human, agent]
tags: [stage4, midgeom-edge, edge-extended, middle-supervision, MiDGeom-H]
sources:
  - configs/active/zznet-S-midgeom-edge.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - src/nets/loss/middle_geometry_loss.py
  - src/tools/diagnostics/verify_midgeom_edge.py
  - results/diagnostics/midgeom_edge_verify/summary.json
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 00_Index/current-state.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: hypothesis
---

# MiDGeom-Edge：边扩展几何监督

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**。未启动训练、正式测试、真实数据 Probe、子集评估或单 epoch。未改 `README.md`，未写入训练/测试数字。
- 直接对照：MiDGeom-H（`configs/active/zznet-S-midgeom-h.yaml`，seed 2025 记录 `experiments/baseline_s/zznet-S_baseline_v2_midgeom_h_261220_seed2025/`）。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_edge_261223_seed2025`。当前无同名实验/权重目录。建议 GPU 0。
- 工程自检：`src/tools/diagnostics/verify_midgeom_edge.py` 25/25 通过（`results/diagnostics/midgeom_edge_verify/summary.json`，`cuda:0`，含 BF16）。
- 实测 Params：训练 23,927,991 / 推理 22,725,003；推理 FLOPs 48,070,150,144，与 H 相同。latency `missing`。
- 不假设所有结构边可见，不假设真实域失败主要由角点丢失引起，不声称增加了新的三维姿态标签信息。novelty 暂记 `insufficient-search`。

## 1. 研究假设

> 保留原有三维径向方向和关键点身份，将方向监督的空间支持从角点附近扩展到与其相邻的结构边，可以促进多深度特征学习更广泛的几何证据，从而改善跨域姿态估计。

- Setting / inference contract：Protocol A，GT RoI ×1.2，448 输入，11 点热图，UDP/DARK，plain EPnP，单模型单次前向。推理仍只保留 Backbone + 原始 heatmap head。
- Intervention：只改变方向场空间目标 `G_i → S_i`。位置监督仍用原始 `G_i`。
- Competing mechanisms：更宽的空间正则、角点峰值被边场稀释（本设计用能量匹配约束）、训练动态变化。无训练结果前不能归因。

## 2. 保持不变的 H 配方

- DeiT III ViT-S/16，IN-22K→IN-1K；448 输入；112 热图；11 点。
- D2-B、noflip、shift 与完整增强顺序。
- Block 1–12，pre-final-LN，去 CLS；每层独立无仿射 LN + 1×1 Conv 384→32（bias=False）+ GELU；通道拼接 384。
- 原始 `GeomDirectionHead` 44 通道；原始 ViTPose 主头。
- `d_i = rotationmatrix.T @ u_i`，质心为全部 11 点均值。
- `L_total = L_main + 0.1 * L_geo`，`L_geo = 0.5 * (L_pos + L_dir)`。
- 训练：seed 2025，30 epochs，batch 32，AdamW，BF16。

## 3. 结构边与空间目标

零起始点序：上层 0–3，下层 4–7，附件 8–10。无向边：

`(0,1) (1,2) (2,3) (3,0) (4,5) (5,6) (6,7) (7,4)`

不加入上下层连接、对角线和附件边。后 3 个附件完全沿用 H：`S_i = G_i`。

`G_i` 直接使用主任务 GT heatmap。`q_i` 由增强/ROI 后的归一化关键点按 `normalized_to_heatmap(..., udp=True, reflect=False)` 映射：框内轴 `clamp(x * 448 * 111 / 447, 0, 111)`，出界轴保留未截断连续坐标。

对机身点 `i` 与邻居 `j`：

```
v = q_j - q_i
t = clamp(dot(p - q_i, v) / max(||v||^2, eps), 0, 1)
W_ij(p) = (1 - t) * exp(-||p - closest||^2 / (2 sigma^2))
W_i(p) = max(W_ij1, W_ij2)
```

`||v||^2 <= 1e-12` 时该边权重为 0。`sigma = 2`。

能量匹配（FP32，`eps = 1e-12`）：

```
E_G = sum G_i^2 , E_W = sum W_i^2
若 E_G > eps 且 E_W > eps:
    W_norm = W_i * sqrt(E_G / E_W)
    A_i = G_i + W_norm
    S_i = A_i * sqrt(E_G / max(sum A_i^2, eps))
否则:
    S_i = G_i
V_i_gt(p) = S_i(p) * d_i
```

因此 `sum_p ||V_i_gt(p)||^2 = sum_p G_i(p)^2`。若原始 `G_i` 全零，不通过结构边引入新方向目标。两条边都退化时自动退回 H。

## 4. 损失与通道

通道仍为 `[0:11] 位置 / [11:22] x / [22:33] y / [33:44] z`，禁止 reshape 成 `[B,11,4,H,W]`。

- `L_pos = mean_(b,i) sum_p (H_pos_i - G_i)^2`
- `L_dir = mean_(b,i) sum_(p,c) (V_pred_i,c - S_i * d_i,c)^2`
- 空间求和，方向三分量求和，关键点与 batch 分别取均值。
- `geom_pos` / `geom_ori` / `geom_dir` 含义不变。0.1 只在 `LOSS_FACTORS` 乘一次。

实现：`LossGeomDirectionEdgeMSE`（`uses_keypoints=True`）；仅该损失启用时，实例级 target whitelist 增加 `keypoints`。目标构造在 `no_grad` + 关闭 autocast 的 FP32 中完成。无新增可训练参数。

## 5. 配置隔离

`edge_extended` 仅允许与 `MODE=research`、`camera`、`multi_layer_projection`、`BLOCK_INDICES [0..11]`、原始 ViTPose 主头共同启用。拒绝 Pair-R / Pair-S / Pair-T / PairResidual / Split / Affine、Joint-Q、Dense、Consistency、Distillation、gradient projection、global direction loss。历史 H/B/O 默认行为不变。

相对 H 的解析配置 diff 仅：`EXP_NAME`、`MIDDLE_SUPERVISION.DIRECTION_LOSS`。

## 6. 拟执行命令（待用户确认，本轮不启动）

环境见 `08_Protocol/server-and-tensorboard.md` §1。训练：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"

export CFG=configs/active/zznet-S-midgeom-edge.yaml
export EXP=zznet-S_baseline_v2_midgeom_edge_261223_seed2025
export GPUS=0
mkdir -p logs

echo "EXP=$EXP CFG=$CFG GPUS=$GPUS"
echo "cmd: $PY src/train.py --cfg $CFG EXP_NAME $EXP SEED 2025 AUTO_RESUME False VERBOSE True"

setsid script -q -f -c \
  "CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl $PY src/train.py --cfg $CFG EXP_NAME $EXP SEED 2025 AUTO_RESUME False VERBOSE True" \
  "logs/${EXP}.console.log" </dev/null >/dev/null 2>&1 &
echo "pid $!"
```

`model_final` 三域测试（Protocol A、GT ROI、strict spnv3、single forward、UDP/DARK、plain EPnP、11 点、无 RANSAC、无 ensemble），一次一个域：

```bash
export CFG=configs/active/zznet-S-midgeom-edge.yaml
export EXP=zznet-S_baseline_v2_midgeom_edge_261223_seed2025
export GPUS=0

$PY src/tools/test.py --cfg $CFG EXP_NAME $EXP VERBOSE True \
  TEST.MODEL_FILE $EXP/model_final.pth.tar \
  TEST.TEST_CSV lightbox/labels/lightbox.csv

$PY src/tools/test.py --cfg $CFG EXP_NAME $EXP VERBOSE True \
  TEST.MODEL_FILE $EXP/model_final.pth.tar \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv

$PY src/tools/test.py --cfg $CFG EXP_NAME $EXP VERBOSE True \
  TEST.MODEL_FILE $EXP/model_final.pth.tar \
  TEST.TEST_CSV synthetic/labels/validation.csv
```

后台包装见 `server-and-tensorboard.md` §4.2。等待用户明确确认后才可启动训练或测试。
