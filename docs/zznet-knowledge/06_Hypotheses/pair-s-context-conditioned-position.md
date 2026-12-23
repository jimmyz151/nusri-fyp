---
id: KB-06-010
title: Pair-S：上下文条件化共享位置预测（`R_DYNAMIC_POSITION`）
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-22
updated: 2026-12-22
audience: [human, agent]
tags: [stage4, pair-s, pair-r, context-conditioned, shared-position, D2-B, implementation]
sources:
  - configs/active/zznet-S-pair-s.yaml
  - configs/active/zznet-S-pair-r.yaml
  - src/nets/heads/vitpose_pair_r.py
  - src/config/default.py
  - src/nets/heads/__init__.py
  - src/tools/diagnostics/verify_pair_s.py
related:
  - 06_Hypotheses/approximate-symmetry-pair-r.md
  - 06_Hypotheses/pair-t-r-plus-midgeom-h.md
  - 00_Index/current-state.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: hypothesis
---

# Pair-S：上下文条件化共享位置预测

## 0. 状态与结论先行

- **仅交付实现与无数据工程自检**：配置、位置分支、工厂/校验/日志接口与 `verify_pair_s.py` 已落地。**未启动训练、测试、真实数据 Probe、单 epoch 或子集评估**。未改 `README.md`，未写入任何训练/测试数字。
- 直接对照：Pair-R `zznet-S_baseline_v3_pair_r_261222_seed2025`（seed 2025）。参考：LB/SL `E_q*` 2.684621° / 3.352699°，`E_pose*` 0.06267 / 0.07564，fail30 51/6740 / 24/2791；synthetic raw `E_q` 0.597300°，fail30 4/11994。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v3_pair_s_261222_seed2025`。当前 `experiments/`、`checkpoints/`、`logs/`、`results/tables/` 无同名目录。建议 GPU 0。
- 工程自检：`src/tools/diagnostics/verify_pair_s.py` 26/26 通过（`results/diagnostics/pair_s_verify/summary.json`，`cuda:0`，含 BF16）。构建实测推理参数 22,866,187、FLOPs 48,291,989,504。原 `verify_pair_r.py` 28/28、`verify_pair_t.py` 24/24 仍通过。
- 本方案相对 R **只增加**上下文条件化共享位置预测。不预先认定真实域失败主要来自身份错配或位置主峰缺失。

## 1. 研究假设（H1-pair-S）

> Pair-R 把四组近似对称主体点对写成共享位置图 `S` 与身份分配 `P`。身份分配已使用全局视觉特征与预测附件上下文，但 `S` 仍只由原始 ViTPose Head 的线性输出生成。若局部纹理受光照影响导致共享位置图缺少正确响应，后续身份分配难以恢复正确位置。实验 S 检验：能否用当前图像已经提取的全局与附件上下文，对共享位置图做条件化预测，提高跨域关键点定位精度和严重失效鲁棒性。

- Setting / inference contract：Protocol A，GT RoI ×1.2，448 输入，11 点热图，UDP/DARK，plain EPnP，单模型单次前向。
- Intervention：保留 R 的骨干、解码器、四对/三附件、附件池化、全局上下文、动态身份分配、11 通道重建与三项损失；新增独立位置分支 `S = S0 + delta_S`。
- Competing mechanisms：仅增加参数/容量、上下文 MLP 本身、训练动态变化。无消融时不能把总收益归因于“位置恢复”。

## 2. 公式与代码对应

隐藏上下文（R 原路径，`context_fc2` 之前）：

```
c = GELU(context_fc1(context_norm(concat(mean_xy(V), flatten(pooled)))))
```

身份分支（与 R 一致，不改）：

```
U_D = context_fc2(c).reshape(B,4,32)
Z_D = local_proj(F)
D   = D0 + einsum('bkc,bchw->bkhw', U_D, Z_D) / sqrt(32)
P   = sigmoid(D)
```

新增位置分支：

```
U_S     = position_fc(c).reshape(B,4,32)          # Linear 128→128
Z_S     = position_proj(F)                       # Conv2d 128→32, bias=False
delta_S = einsum('bkc,bchw->bkhw', U_S, Z_S) / sqrt(32)
S       = S0 + delta_S
```

重建仍为 `H_i = S·P`，`H_j = S·(1−P)`，`H_8:11 = A`，故 `H_i + H_j = S`。`S` 不加 sigmoid/ReLU/softmax/clamp。

实现：`src/nets/heads/vitpose_pair_r.py` 的 `ViTPosePairRHead`；开关 `MODEL.HEAD.R_DYNAMIC_POSITION`。关闭时不创建 `position_fc` / `position_proj`。

## 3. 初始化、损失与精度

- 单侧零初始化：`position_fc.weight/bias = 0`，`position_proj` Xavier uniform。禁止两层同时零初始化。
- 在 R 原 RNG 保护区中，全部 R 模块初始化完成后再构造 S 模块，然后恢复 RNG。初始化时 `delta_S = 0`，`S` 与 R 一致。
- 损失完全复用 R：`L_total = L_main + 0.10 L_pair + 0.25 L_assign`。`L_main` 与 `L_pair` 使用更新后的 `S`。不对 `S0` 单独监督，不对 `delta_S` 加正则。
- 普通卷积允许 BF16 autocast；上下文 MLP、动态点积、`delta_S`、`S`、身份概率、热图重建与损失在 FP32。
- 建议日志（detached）：`s_base_rms`、`s_delta_rms`、`s_delta_over_base`。只观察，不据此改权重。

## 4. 配置隔离

- 新开关默认 False。S 必须依赖 `R_ENABLE`。
- 禁止 S 与 T 同时启用；禁止 Joint-Q、middle supervision、consistency、distill、融合头。
- 原始 R / H / baseline 默认行为不变。R 配置不写该开关时有效值为 False。

## 5. 成本口径（构建后须实测核对）

- 新增参数：Linear 128→128 = 16,512；Conv 128→32 = 4,096；合计 20,608。
- 理论推理总参数：22,845,579 + 20,608 = 22,866,187。构建实测一致。
- 推理 FLOPs 实测：R 48,185,985,024 → S 48,291,989,504，差值 106,004,480，恰为位置 Linear、1×1 Conv 与动态 einsum 的 2×MAC。`FlopCounterMode` 不计 elementwise 加法；`S = S0 + delta_S` 仍在前向中执行。
- 位置分支保留在推理路径中，计入 Params / FLOPs / latency。latency `missing`。

## 6. 拟执行命令（未执行）

正式训练/测试须另获用户确认。建议 GPU 0：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
export CFG=configs/active/zznet-S-pair-s.yaml
export EXP=zznet-S_baseline_v3_pair_s_261222_seed2025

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

单 seed 只作探索。若只有位姿改善而定位指标没有改善，不得把收益归因于位置恢复。平均精度改善而 fail30 退化按混合结果报告。不得根据 HIL 搜索 alpha、分支维度或损失权重。
