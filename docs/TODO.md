# zznet-S 现行任务单

2026-12-17 · 只保留当前任务，完成即清出并归档到 [history/](history/)。研究协议见 [research-protocol.md](knowledge/research-protocol.md)，假设池见 [IDEAS.md](IDEAS.md)，实现审查与证据边界见 [review.md](review.md)。主配置 [../configs/active/zznet-S-baseline.yaml](../configs/active/zznet-S-baseline.yaml)，编排脚本 [../src/tools/zznet_s.py](../src/tools/zznet_s.py)。

> **当前版本 `zznet_v1.1`**：冻结基线 `v1`（`zznet-S_baseline_v1_261213` 三 seed）＋ `noflip`（`AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP=True`）＋ `shift`（`AUGMENT.DEEPAUGMENT.SHIFT_ONLY=False`），由单模型 `noflip_shift`（seed 2025）方向结果确定。阶段 0–3 已结项，记录见 [history/](history/)。K1 两臂（v1.6 / v1.7）已测，按 2026-12-17 决定暂停，不推进蒸馏变体，保留既有记录与权重；下一轮只做 **D2-A / D2-B**。**2026-12-18 更新**：D2-B 在 Sunlamp 的明显改善（3.441° vs v1.1 三 seed 3.798/3.964/4.142°）触发重开确认，按用户确认补训 seed 2026/2027；HIL 因此作为开发域披露，不据此改超参，只做同配方种子确认。**同日用户决定：合成压力集取消强制否决权，保留为辅助诊断工具；研究目标是提升跨域泛化，不朝优化人工高光/阴影分布方向发展。** D2-B seed 2026/2027 补训与三域/压力集测试已完成（2026-12-18）：三 seed Sunlamp 3.425 ± 0.040°（相对 v1.1 −13.7%，汇总配对 CI 不含 0）、Lightbox 2.860 ± 0.043°（−2.8%，汇总 CI 含 0）、干净合成 +5.1% 退化；2026-12-18 用户决定暂缓锁定决定，保留记录与权重，暂不推进阶段 5。

## 0 · 状态

| 项目 | 状态 |
| --- | --- |
| 阶段 0–3 · 基线 / 协议 / 诊断 / 简单对照 | ✅ 已结项（[归档](history/INDEX.md)） |
| 阶段 4 · 核心方法 | 🟡 C1/C2、N2-A（v1.4）、N3-A（v1.5）已否决关闭；K1-A（v1.6）/ K1-B（v1.7）已测但暂停；D2-A（v1.8）压力集改善（辅助诊断）但干净合成/Lightbox 退化；D2-B（v1.9）三 seed 确认完成：Sunlamp 3.425 ± 0.040°（相对 v1.1 −13.7%，汇总 CI 不含 0），Lightbox 2.860 ± 0.043°（−2.8%，CI 含 0），干净合成 +5.1% 退化，压力集退化（辅助诊断）；**2026-12-18 用户决定暂缓锁定决定，保留记录与权重，暂不推进阶段 5** |
| 阶段 5 · 确认性比较 | 🟡 `zznet_v1.1` 三 seed 测试已补齐：E_q* 2.9423° / 3.9679°（F30 0.816% / 1.230%），相对冻结基线 −4.7% / −2.3%；D2-B 三 seed 确认已补齐（2026-12-18）；方法未锁定，正式确认待 D2 结论后选定主假设 |
| 阶段 6 · 泛化（协议 B、SHIRT、第二目标） | ⬜ |
| 阶段 7 · 投稿 | ⬜ |

## 1 · 当前任务：阶段 4 · D2 几何感知局部曝光增强（D2-A / D2-B）

基线固定为 `zznet_v1.1`（v1 + `noflip` + `shift`），保留 `ViT-S/16`、ViTPose 热图头、MSE、AdamW、30 轮 / batch 32、协议 A + 标准解算；**不改模型、损失、推理输入、11 点解码或 EPnP**。唯一主变量是训练期 D2 局部曝光增强，D2-A 与 D2-B 只差区域几何来源，不把 HIL 用于选择权重、种子或阈值，不覆盖已有实验。

| 臂 | 配置 | EXP_NAME | REGION | GPU | 角色 |
| --- | --- | --- | --- | ---: | --- |
| D2-A | `configs/active/zznet-S-d2a-random-exposure.yaml` | `zznet-S_baseline_v1.8_d2a_261217_seed2025` | `random`：可见机身内低频随机场，面积/角色/曝光参数与 D2-B 配对 | 0 | 随机区域对照 |
| D2-B | `configs/active/zznet-S-d2b-surface-exposure.yaml` | `zznet-S_baseline_v1.9_d2b_261217_seed2025` | `surface`：对齐 Legrand 物理表面掩码 | 1 | 真实表面（三 seed 确认完成，待锁定决定） |

共同设置：首轮 `PROB 0.3`、每次 1–2 个区域、最小有效面积 2% RoI、阴影增益 0.25–0.65、高光增益 1.4–2.5、高光偏置 0.05–0.20、Gamma 0.8–1.2、边界平滑 σ=3–6 px；另加 `DIRECTION_RAMP 0.25`（统一光照方向下高光偏向受光侧、阴影偏向背光侧）及像素级方向约束（阴影取原值/变换后最小值，高光取最大值）。软掩码重叠处逐像素按 `np.maximum(weights_sum, 1.0)` 归一化，不做全局最大值缩放。区域采样与曝光参数使用独立 RNG 子流，D2-A/B 共用同一逐图种子，区域数、角色、曝光参数和面积严格配对；D2-A 不沿用旧的整图旋转/平移/回卷控制。记录 `weighted_area_px`、实际亮度变化（整图/支撑内均值与绝对均值）、机身外软权重占比、饱和率、欠曝率、梯度能量保留率、关键点原始损坏与 D2 新增损坏（局部梯度用二维空间梯度）、区域形态（紧致度/连通域/边界）与增强叠加统计。

- [x] 代码与配置：`LOCAL_EXPOSURE` 默认关闭、校验、对齐掩码读取、`src/dataset/transforms/local_exposure.py`、worker/训练统计日志（TensorBoard 与 epoch 日志），旧 v1.1 路径保持不变。
- [x] 诊断工具：`src/tools/audit_d2.py`（回归/掩码/配对公平性/形态/机制/开销）、`src/tools/diag_p5_illumination.py`（冻结 v1.1 模型上真实表面曝光与随机区域曝光对**未扰动关键点**的影响）、`src/tools/diag_d2_stress.py`（独立 2048 帧压力集 manifest 与两套压力集辅助诊断评估）。
- [x] 离线审计、P5 与独立压力集 manifest 已于 2026-12-17 执行（未启动训练、未读 HIL、未改已有实验）。运行命令：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
export PYTHONPATH="$PWD/src:$PWD/src/tools:$PWD/src/style-augmentation-master/style-augmentation-master"
export MPLCONFIGDIR=/tmp/mpl
unset LD_LIBRARY_PATH

# 1) 训练前 D2 审计（只读合成训练集聚合 JSON，不训练）
$PY src/tools/audit_d2.py --frames 512 --seed 20261217 \
  --out results/diagnostics/d2_audit/audit.json

# 2) P5 冻结 v1.1 光照敏感性诊断（只读合成数据，不训练）
CUDA_VISIBLE_DEVICES=0 $PY src/tools/diag_p5_illumination.py \
  --arm noflip_shift --seed 2025 --frames 512 --device cuda:0 \
  --out results/diagnostics/p5_illumination

# 3) 构建独立压力集（排除已有 512 帧与 2048 帧 manifest；不覆盖旧文件）
$PY src/tools/diag_d2_stress.py build \
  --out results/diagnostics/d2_independent_stress
```

- [x] **审计结果（512 帧，seed 20261217）**：触发 151/512 = 29.49%；D2 关闭路径一致、支撑外像素改动最大 0、同 seed 复现 16/16；A/B 触发/区域数/角色/曝光参数不匹配均为 0，扰动面积逐像素匹配 151/151。加权面积 A 32,544 px / B 32,486 px（中位绝对差 85.7 px），支撑内绝对亮度变化 A 0.134 / B 0.143，机身外软权重占比 A 3.56% / B 3.46%；关键点原始损坏均值 A/B 均 1.90，D2 新增损坏 A 1.50 / B 1.02；区域紧致度 A 0.413 / B 0.487、连通域 A 1.55 / B 1.00。证据：`results/diagnostics/d2_audit/audit.json`。
- [x] **P5 结果（512 帧，冻结 v1.1 seed 2025，strict spnv3）**：clean `E_q*` 0.514° / F30 0 / `n_dark_gt10` 20；clean+D2-B `0.631°` / F30 0，clean+D2-A `0.983°` / F30 1；完整 v1.1 增强 `train_aug` 5.613° / F30 20 / `n_dark_gt10` 657，`train_aug+D2-A` 14.514° / F30 59，`train_aug+D2-B` 10.080° / F30 36。未扰动关键点逐帧 `DARK` 误差差：clean+D2-B +0.151 px [0.110,0.194]，clean+D2-A +0.615 px [0.144,1.522]；`train_aug+D2-A` +16.01 px [11.05,21.23]，`train_aug+D2-B` +6.02 px [2.41,9.89]；同一完整增强下 D2-B−D2-A = −9.99 px [−14.80,−5.45]。这是冻结 v1.1 对 D2 扰动的敏感性诊断，不是训练后 D2 模型的收益证据。证据：`results/diagnostics/p5_illumination/summary.json`。
- [x] **独立压力集构建**：2048 帧（排除既有 512 帧与 2048 帧 manifest 共 2,472 行，seed 20261217）；高光覆盖率均值 6.87%（中位 6.63%，范围 0.15%–16.09%，nonzero 2048/2048），阴影覆盖率均值 15.77%（范围 9.63%–23.48%）。manifest 已冻结：`results/diagnostics/d2_independent_stress/manifest.json`。
- [x] 审计门槛结论：回归/路径/配对/面积检查全部通过；P5 显示 D2 对冻结 v1.1 的未扰动关键点与完整增强画面有明显扰动退化（风险证据，不据此调参）。
- [x] 已按单模型 seed 2025、30 轮、batch 32、`model_final.pth.tar` 并行训练两臂（单卡独立进程，DDP 关闭）并完成三域全量 + 两套压力集测试（2026-12-18）。

```bash
CUDA_VISIBLE_DEVICES=0 $PY src/train.py --cfg configs/active/zznet-S-d2a-random-exposure.yaml \
  AUTO_RESUME False VERBOSE True
CUDA_VISIBLE_DEVICES=1 $PY src/train.py --cfg configs/active/zznet-S-d2b-surface-exposure.yaml \
  AUTO_RESUME False VERBOSE True
```

**筛选结果（2026-12-18，单模型 seed 2025，protocol A）**

| 臂 | synthetic E_q* | lightbox E_q* | sunlamp E_q* | F30 (LB/SL/SY) | E_pose* (LB/SL) |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1.1 `noflip_shift`（对照） | 0.5787° | 2.8151° | 3.7980° | 50 / 29 / 3 | 0.06441 / 0.08511 |
| D2-A / v1.8 `random` | 0.6459° | 3.1912° | 3.3857° | 66 / 34 / 5 | 0.07330 / 0.07941 |
| D2-B / v1.9 `surface` | 0.6226° | 2.8822° | 3.4411° | 52 / 23 / 4 | 0.06571 / 0.07809 |

| 压力集（2048 帧） | v1.1 E_q* / F30 | D2-A E_q* / F30 | D2-B E_q* / F30 |
| --- | ---: | ---: | ---: |
| 既有 `overexpose_shadow` | 3.632° / 27 | 2.830° / 18 | 3.686° / 39 |
| 新独立 polygon/ellipse | 2.667° / 20 | 1.600° / 5 | 3.357° / 25 |

- **D2-A**：两套压力集相对 v1.1 的 `E_q*` 差值均负（−0.802° / −1.067°）、F30 均降（27→18 / 20→5），作为辅助诊断提示压力下改善；旧集 `fail30≤20` 达到，但 `edge_angle>=85°` F30 8（v1.1 9；期望 ≤6 未达）。干净合成退化 +0.067° [0.036,0.106]（F30 3→5）；HIL lightbox +0.376° [0.155,0.603]（F30 50→66）、sunlamp −0.412° [−0.789,−0.040]（F30 29→34）。
- **D2-B**：两套压力集 `E_q*` 均变差（相对 v1.1 seed 2025：+0.054° / +0.690°）、F30 均升（27→39 / 20→25），且显著差于 D2-A（旧 +0.856° [+0.516,+1.225]、新 +1.757° [+1.389,+2.154]）；作为辅助诊断如实记录，**不再据此否决**。补测 v1.1 seed 2026/2027 后，v1.1 三 seed 压力集均值 3.469° / 2.722°，D2-B 仍劣于三 seed 均值（+0.216° / +0.635°）；干净合成退化 +0.044° [0.026,0.069]；HIL lightbox +0.067°（F30 52）、sunlamp −0.357°（F30 23）。
- **D2-B 三 seed 确认（2026-12-18 完成）**：seed 2025/2026/2027 同配置（`configs/active/zznet-S-d2b-surface-exposure.yaml`，不按 HIL 修改配方或阈值）三域全量 + 两套压力集测试完成。三 seed 均值（std ddof=1）：Lightbox `E_q*` 2.860 ± 0.043°、Sunlamp 3.425 ± 0.040°、synthetic 0.607 ± 0.014°；相对 v1.1 三 seed（2.9423 / 3.9679 / 0.5775）差值 −0.082 / −0.543 / +0.030°（−2.8% / −13.7% / +5.1%）。逐 seed 配对差：Sunlamp 三 seed 均 <0 且 CI 不含 0（−0.357 / −0.585 / −0.688°），Lightbox 三 seed CI 均含 0（+0.067 / −0.159 / −0.154°），干净合成退化（汇总 CI [0.018, 0.041]）；三 seed 汇总配对差 Sunlamp −0.543° [−0.835,−0.285]、Lightbox −0.082° [−0.196,0.030]。F30 合并：Lightbox 160/20220=0.791%（v1.1 0.816%）、Sunlamp 75/8373=0.896%（v1.1 1.230%）、synthetic 13/35982=0.036%（v1.1 0.031%）。两套压力集三 seed 均退化（旧 3.948 ± 0.229° vs 3.469 ± 0.200°，F30 112 vs 79；新 3.528 ± 0.198° vs 2.722 ± 0.177°，F30 84 vs 61；仅作辅助诊断，不否决）。`E_pose*` 均值 Lightbox 0.06666（v1.1 0.06709）、Sunlamp 0.07721（v1.1 0.08982）；`E_t*` Lightbox 略升 0.01674（v1.1 0.01573）、Sunlamp 降 0.01743（v1.1 0.02057）。证据：`results/diagnostics/d2b_confirm_261218/summary.json`、各 seed `experiments/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed*/{metrics.csv,notes.md}`。
- **压力集重新审视（已完成，2026-12-18）**：新增 `src/tools/diag_d2_surface_stress.py`，在同一 2,048 帧上用合成验证集 Legrand 掩码做强制触发的表面/随机曝光压力条件（`results/diagnostics/d2_surface_stress/`）。`surface_aligned_exposure`：v1.1 三 seed 为 0.643 / 0.668 / 0.649°，D2-A 0.643°，D2-B 0.639°（F30 0–1，掠射/near_side 均 0）；`random_aligned_exposure`：v1.1 为 0.795 / 0.787 / 0.772°，D2-A 0.648°，D2-B 0.846°。表面掩码对齐条件扰动较温和、三臂差异小；仅作辅助诊断，如实记录，不据此改配方。
- **成本**：两臂 Params 22,725,003 / FLOPs 48,070,150,144（`cost.json`，时延 `missing`），推理路径与 v1.1 相同。
- **下一步（2026-12-18 用户决定暂缓）**：用户选择先不决定锁定或关闭 D2-B，保留 D2-B 三个 seed 的记录与权重，暂不推进阶段 5 正式确认；待用户后续决定是否锁定 D2-B 或从 [IDEAS.md](IDEAS.md) 另选主假设。

## 2 · 后续阶段

阶段规则：每个阶段是持续优化，不是找到一个创新点验证成功就结束；是否进入下一阶段由用户明确确认。当前仍在阶段 4，D2-B 三 seed 确认完成不构成进入阶段 5 的自动条件。阶段定义见 [research-protocol.md](knowledge/research-protocol.md) §7。

| 阶段 | 工作 |
| --- | --- |
| 4 · 核心方法 | D2 离线诊断、两臂筛选与 D2-B 三 seed 确认完成；2026-12-18 用户决定暂缓锁定决定，保留记录与权重；合成压力集仅作辅助诊断 |
| 5 · 确认性比较 | 方法锁定并冻结版本后统一做多 seed 确认，再跑主表、消融、效率、修复与新增失败、困难案例与负结果 |
| 6 · 泛化 | 先协议 B 与 SHIRT，再按论文主张选择协议 C 与第二目标 |
| 7 · 投稿 | 航天应用方向补检测、轨迹与工程约束；视觉方向补跨目标、机制与同预算强对照 |

## 3 · 对照设计（阶段 4）

一次只改一个主变量。判读只看 `E_q*`，`E_pose*` 与 `E_t*` 同步记录；只改 E_t 不动 E_q 的 arm 直接记无效。已测过或已关闭的对照与理由见 [阶段 3 结项记录](history/TODO-zznet-S-stage3_261215.md)。

| 组 | 改动 | 需要排除的解释 |
| --- | --- | --- |
| D2-A | 可见机身内低频随机场区域，面积/强度/区域数配对 | 普通局部曝光/颜色增强的收益 |
| D2-B | 对齐物理表面掩码的区域曝光 | 真实几何相对随机区域的额外价值 |
| P5 | 冻结 v1.1 模型光照敏感性诊断（含完整 v1.1 增强、完整增强+D2-A、完整增强+D2-B） | 判断表面/随机曝光对未扰动关键点的影响机制 |
| C1 / C2 | 简单强对照、单项核心方法 | 额外参数、增加训练视图、普通难例加权是否足够 |
| C3 | 核心方法去除关键结构或置乱语义 | 几何先验是否真的参与改进 |
| C4 | 仅组合单独有效且作用互补的两项 | 2×2 交互，单独报告训练开销 |
| S | 固定权重，替换框来源或解算器 | 分离模型、检测与后处理的贡献，不混入标准主表 |

## 4 · 服务器速查

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/tools:$PWD/src/style-augmentation-master/style-augmentation-master"
unset LD_LIBRARY_PATH
run_s() { "$PY" src/tools/zznet_s.py "$@"; }
```

- 2 × RTX 5090 31.4 GiB，128 核 / 503 GB；训练 350–360 ms/batch（约 520 s/轮）。同条件时延按 [research-protocol.md](knowledge/research-protocol.md) §6 另行测量。
- 权重：S `.pth` 88,301,517 B / `7936e704…14584f`；CAE `ef321b18…a3e0250`。哈希核对与标签审计命令见 [README.md](../README.md) 与 [zznet_s_261213_manifest.txt](zznet_s_261213_manifest.txt)。
- 训练、测试命令与目录约定见 [README.md](../README.md)；`run_s` 默认只打印命令，正式执行加 `--execute`。
- SHIRT 外部验证（封存至方法冻结）：`preprocess` 已生成标签，`shirt_eval.py prepare/check/run` 分别做生成、几何核对与固定权重评测；`run --execute` 另需 `--frozen`。标签与哈希见 [清单](shirtv1_261214_manifest.md)。
- 统计与判读规则（配对 bootstrap、ddof、McNemar、Holm、不得按 HIL 筛选）见 [research-protocol.md](knowledge/research-protocol.md) §5。

## 5 · 已归档

阶段 0–3 的全部记录已移入 [history/INDEX.md](history/INDEX.md)；当前待补：`find src -name '*.py' | sha256sum` 的代码树 hash 尚未写进 [zznet_s_261213_manifest.txt](zznet_s_261213_manifest.txt)。
