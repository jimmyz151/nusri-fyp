---
id: KB-07-001
title: 方向状态记录（closed directions）
category: 07_Decisions
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [closed-directions, status, negative, null, paused, falsified, reopening]
sources:
  - experiments/baseline_s/
  - experiments/line_keypoints/
  - experiments/line_preprocess/
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
related:
  - 05_Experiments/ablations-and-lessons.md
  - 07_Decisions/decision-log.md
  - 06_Hypotheses/candidate-innovations.md
evidence_level: summary
---

# 方向状态记录（closed directions）

> 历史方向保留稳定 ID（`N2`, `N3`, `L4`, `C1/C2`, …），ID 不复用；原始记录在 `experiments/`、`results/`、`docs/zznet-knowledge/10_Archive/history/`。本页只汇总状态、证据与教训。

## 1. 状态定义

| Status | 含义 |
| --- | --- |
| `negative` | 一个或多个测试 recipe/arm 退化或未达预定 criterion；证据受 recipe/seed/domain/protocol/budget 边界约束，是 warning/reference，不是“机制绝对不可能”的证明 |
| `null` | 测试 arm 无实质变化或只得到微小/不稳健效应 |
| `falsified` | 特定机制/前提在预注册对照中失败或被直接反驳；重开仍需新机制或不同可证伪前提 |
| `paused` | 用户决定或优先级暂停（例如算力聚焦），不是机制被证伪；记录与权重保留，resume 需用户确认 |
| `closed` | 用户明确确认正式关闭；新用户消息可重开任何方向 |

> 历史条目在旧规则下曾把 negative 自动写作 “closed”；按当前权限规则，正式关闭需要用户确认。Pre-diagnostics 与 synthetic stress sets 不是强制前置门槛，只在能明显降低不确定性或解释机制时执行。

## 2. 当前总览

| Record | Status | One-line outcome |
| --- | --- | --- |
| C1 / C2 surface cross-illumination consistency（v1.2/v1.3） | `negative` | 两臂相对 v1.1 HIL 域均退化；一致性收敛但无定位/位姿收益 |
| N2 multi-depth residual fusion（v1.4） | `negative` | 三域全退化 |
| N3 MonSter-style multi-scale fusion（v1.5） | `negative` | Lightbox 明显退化、Sunlamp 略好、clean synthetic 退化 |
| L4 / K1 weak-teacher ensemble distillation（v1.6/v1.7） | `paused`（2026-12-17 用户决定） | HIL 两域退化、synthetic 仅微幅；保留记录与权重，不补多 seed/λ |
| `attw` / `attw12` | `negative` | S1 复核撤回依据；3.0 三域退化；1.2 Lightbox 显著退化 |
| FG_LOCK（preprocess line） | `negative` | Lightbox collapse（`E_q*` 28.89°，fail30 26.62%） |
| Keypoints-line routes（seg/part, surface fusion, layout prior, mirror rerank, local residual, backbone swap, LoRA） | `negative` / `null` | 逐路线证据见 [05_Experiments/keypoints-line.md](../05_Experiments/keypoints-line.md) |
| Historical B-line directions | `negative` / `null` | 仅经验参考；见 [05_Experiments/baseline-b.md](../05_Experiments/baseline-b.md) |
| SPNv2 UDP / ConvNeXt / SegROI / GTBBox | `negative` / abandoned | 见 [05_Experiments/legacy-spnv2.md](../05_Experiments/legacy-spnv2.md) |
| SPNv3 v4.1/v4.2/v4.4/v5 variants | `negative` / mixed | 见 [05_Experiments/legacy-spnv3.md](../05_Experiments/legacy-spnv3.md) |
| D2-A random local exposure | 无多 seed；`negative`? 未正式定 | 压力集改善（辅助诊断）；clean synthetic/Lightbox 退化；不推进多 seed/不追加扫描（待用户决定状态；见 `decision-log.md`） |
| D2-B surface local exposure | 3-seed confirmed；v2 parent recipe；**pending user lock** | Sunlamp 稳健 −13.7%、Lightbox CI 含 0、synthetic +5.1%、stress 退化；2026-12-18 暂缓锁定；2026-12-19 作为 `zznet_v2`（MidGeom-B）的 parent recipe |
| `zznet_v2` / MidGeom-B（camera 方向中间层监督） | 当前方法线配方（2026-12-19 用户确认更新），未正式 lock | 三 seed：LB 2.7444±0.0232°、SL 3.4035±0.0854°、E_pose* 0.06439/0.07800、fail30 0.712%/0.884%；LB 逐 seed 改善，SL 均值略降但逐 seed 方向不一致；A(fixed) 仅 seed 2025 对照无跨域收益 |
| P7 patch-phase structure ideas | 未立项（证据不足） | H7-A 不显著；H7-B 现象确认但姿态不显著；不自动触发结构立项 |

## 3. 详细记录

### C1 / C2 · 表面引导跨光照一致性（v1.2 / v1.3，2026-12-16）

- **Status**：`negative`（历史记为否决关闭；正式关闭待用户确认）。
- **Recipe**：在 `zznet_v1.1` 上加 `MODE research` + `CONSISTENCY.ENABLE True`，分别 `SAMPLE uniform`（C1）与 `SAMPLE surface` + `SURFACE_BALANCED True`（C2）；`FEATURE backbone_final`、64 points、`WEIGHT 0.1`、`PATCH_PURITY 0.75`；单 seed 2025、30 epochs、`model_final`。
- **Result**（protocol A，control v1.1 seed 2025 = 2.8151 / 3.7980 / 0.5787°，F30 50/29/3）：

| Arm | LB `E_q*` | SL `E_q*` | SY `E_q*` | F30 LB/SL/SY | `E_pose*` LB/SL |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 / v1.2 | 2.8853° | 3.8497° | 0.5842° | 56/31/4 | 0.06729 / 0.08786 |
| C2 / v1.3 | 2.8993° | 3.9584° | 0.5845° | 61/42/4 | 0.06602 / 0.09625 |

- C2 vs C1 paired bootstrap：LB +0.0139 [−0.1615,+0.1962]、SL +0.1087 [−0.1658,+0.3797]、SY +0.0003 [−0.0169,+0.0155]；F30 61/42/4 vs 56/31/4；sunlamp E_pose* 明显变差。C2 vs v1.1 两域也略退化且 CI 含 0。
- 训练末轮一致性已收敛（C1 cos 0.98357 / grad cos +0.293；C2 0.98241 / +0.078）但未转化为定位/位姿收益。
- 关闭路径与成本：`CONSISTENCY.ENABLE False` 与 baseline 逐位一致；推理仍 22,725,003 ops / 48,070,150,144 FLOPs，latency missing。
- Records：`experiments/baseline_s/zznet-S_baseline_v1.{2_c1_uniform,3_c2_surface}_261215_seed2025/`；`docs/zznet-knowledge/10_Archive/history/TODO-zznet-S-stage4-consistency_261216.md`。

### N2 · Multi-depth residual fusion（v1.4，2026-12-16）

- **Status**：`negative`（历史记为否决关闭；正式关闭待用户确认）。
- **Recipe**：`zznet_v1.1` + `MODE research` + `HEATMAP_FUSE mdfuse` + `OUT_INDICES [3,7]`；Block 4/8 经 1×1 384→128（无 bias std=0.001）+ bilinear upsample + zero-init scalar α 并入 112/56，最终 1×1 unchanged；单 seed 2025、30 epochs。
- **Result**（vs v1.1 seed 2025）：LB 2.8151→2.9608（+0.1457）；SL 3.7980→3.9978（+0.1998）；SY 0.5787→0.5940（+0.0153）；F30 50→56 / 29→36 / 3→4；`E_pose*` 0.06441→0.06711、0.08511→0.09051。三域均退化。
- **Cost**：Params 22,725,003→22,823,309（+98,306）；FLOPs 48.070G→48.224G（+0.32%）；latency missing。
- Records：`experiments/baseline_s/zznet-S_baseline_v1.4_n2a_mdfuse_261216_seed2025/`；`docs/zznet-knowledge/10_Archive/history/TODO-zznet-S-stage4-structure_261216.md`。
- **Lesson**：冻结 ViTPose head + 30 epoch 下，zero-init residual injection 未帮助；与 keypoints 线 multi-depth/local residual negative 一致；新可证伪机制比重试 init/α 更有价值。

### N3 · MonSter-style lightweight multi-scale fusion（v1.5，2026-12-17）

- **Status**：`negative`（历史记为否决关闭；正式关闭待用户确认）。
- **Recipe**：`zznet_v1.1` + `MODE research` + `HEATMAP_FUSE msfuse2` + `OUT_INDICES [2,5,8]`；28/56/112 三级；Block 12 经 pretrained final norm 为 deep residual main，Block 3/6/9 独立 LayerNorm2d 局部修正；PixelShuffle 深层上采样；内部 conv Xavier/Kaiming；最终 1×1 64→11 保留 ViTPose std=0.001；单 seed 2025。
- **Result**（vs v1.1 seed 2025）：LB 2.8151→3.1212（+0.3061，明显退化）；SL 3.7980→3.7296（−0.0684，略好）；SY 0.5787→0.6047（+0.0261）；F30 50→68 / 29→31 / 3→3；`E_pose*` 两域均变差（0.07253 / 0.08676）。相对 v1.1 三 seed 均值：+0.179 / −0.238 / +0.027°。
- **Cost**：Params 21,971,467（−753,536）；FLOPs 46.172G（−3.95%）；latency missing。
- Records：`experiments/baseline_s/zznet-S_baseline_v1.5_n3a_msfuse_261216_seed2025/`；`docs/zznet-knowledge/10_Archive/history/TODO-zznet-S-stage4-n3a_261217.md`。
- **Lesson**：ViT-S/16 blocks 都是 28×28 native；“multi-scale” head 只是 resampled pyramid，不能恢复 patch-embedding detail；继续在 v1.1 recipe 下堆 multi-depth head 期望值低。

### L4 / K1 · Weak-augmentation ensemble teacher heatmap distillation（v1.6 / v1.7，paused 2026-12-17）

- **Status**：`paused` by user 2026-12-17；未晋升；保留记录/权重；resume 需用户确认；stress set `missing`（辅助诊断，非前置门槛）。
- **Recipe**：teachers = frozen v1.1 seeds 2025/2026/2027 `model_final` 的 clean crop view 11×112×112 heatmap 平均；student = v1.1 full augmentation；`L = (L_gt + λ L_kd)/(1+λ)`，`L_kd` vs stop-gradient teacher mean；K1-A v1.6 λ=0.1；K1-B v1.7 λ=0.3；单 seed 2025、30 epochs。
- **Result**（K0 = v1.1 seed 2025 2.8151 / 3.7980 / 0.5787°，F30 50/29/3）：

| Arm | LB `E_q*` | SL `E_q*` | SY `E_q*` | F30 LB/SL/SY | `E_pose*` LB/SL |
| --- | ---: | ---: | ---: | ---: | ---: |
| K1-A λ=0.1 | 3.0904° | 4.2196° | 0.5667° | 68/44/3 | 0.07019 / 0.09629 |
| K1-B λ=0.3 | 3.0093° | 3.8824° | 0.5685° | 61/39/3 | 0.06856 / 0.08895 |

- HIL 两域 `E_pose*`/`E_t*`/F30 均变差；synthetic 仅 ~−2%；相对 v1.1 三 seed 均值 K1-A +0.148/+0.252/−0.011°，K1-B +0.067/−0.086/−0.009°。
- **Lesson**：weak teacher / strong student MSE distillation 只改善 clean synthetic、损害 HIL；P4 已显示 teacher 在 full aug 下可靠性下降。λ 扫描期望值低；新机制（teacher construction/view consistency）需用户确认后再考虑。

### `attw` / `attw12` · 附件点加权（2026-12-15）

- **Status**：`negative`。
- **Evidence**：基于已被撤回的 S1 “附件最弱”依据；`ATTACHMENT_LOSS_WEIGHT=3.0` 三域退化（LB 3.6192 / SL 4.3683 / SY 0.6872°；F30 77/39/6）；1.2 在 LB 相对同 seed B0 显著退化（+0.295° [0.108,0.485]），SL 不显著，附件点 DARK 中位数与 PCK@10 无改善；不追加 1.05/1.1。
- Records：`experiments/baseline_s/zznet-S_baseline_v1_attw{12,}_261215_seed2025/`。

### FG_LOCK · 前景锁定增强（2026-12-03/04）

- **Status**：`negative`；单 seed、lightbox only；不永久禁令 foreground-aware augmentation 其他形式。
- **Evidence**：`E_q*` 28.88738°、`E_pose*` 0.65279、fail30 26.62%（n=6740，reject 0），对比 B-line default lightbox final_pose 0.06139 约 10× 退化；末轮 synthetic val final_pose 0.02 rad 未预警 collapse。详见 `05_Experiments/preprocess-line.md`。

### Keypoints line（v1–v9.2）

- **Status**：`negative` / `null`（分路线）；详见 `05_Experiments/keypoints-line.md`。无一路线超过 B-line default；DINOv3 最佳仅 B-line level；LoRA/frozen base 崩坏；seg AP GT-crop 87.84/84.29、full-frame 30.47/19.81。
- **Lesson**：普通语义/部件监督、surface fusion、layout prior、mirror rerank、local residual、backbone swap、frozen+LoRA 都不作为 S 线候选；重开需新机制。

### dense P / v3 `dense_p` · 单图表面碎片对应基线（2026-12-22）

- **Status**：`negative`（seed 2025 单模型探索；不宣称显著，不自动正式关闭；不补 seed）。
- **Recipe**：独立 `MODE=dense` + `TEST.POSE_PROTOCOL=dense_pnp`；`configs/active/zznet-S-dense-p.yaml`；DeiT III ViT-S/16 + 257 通道表面碎片头（F=64）+ top-1 稠密对应 PnP；在线 GT 射线求交 `mesh20000.obj` 标签；与 D2-B/H 同增强与优化预算。
- **Result**（`experiments/baseline_s/zznet-S_baseline_v3_dense_p_261222_seed2025/metrics.csv`，`model_final`）：LB `E_q*` 7.721033° / `E_pose*` 0.16994 / fail30 4.228%（285，reject 18，n=6740）；SL 10.731197° / 0.23098 / 6.091%（170，reject 14，n=2791）；SY 4.695770° / 0.11181 / 2.726%（327，reject 71，n=11994）；coverage 0.99733/0.99498/0.99408；full failure 0.04496/0.06593/0.03318。
- **对比**：同 seed H `E_q*` 2.7395°/3.2610°/0.5964°；dense P 三域均大幅退化。仅作系统参考，不能归因给单一组件（监督+表示+求解器同时改变）。
- **Disclosure**：NeuS 网格重建数据来源（是否接触 Synthetic validation/HIL）与专属许可未核实，存在潜在信息泄漏风险，不宣称纯合成几何监督；网格与关键点最大表面距离 6.85 mm。

### Historical B line / SPNv2 / SPNv3

- B 线单变量/打包方向多 `negative`/`null`（见 `05_Experiments/baseline-b.md`）；SPNv2 UDP/ConvNeXt/SegROI/GTBBox 见 `legacy-spnv2.md`；SPNv3 v4.1/v4.2/v4.4/v5 见 `legacy-spnv3.md`。
- SPNv3 ens3/ens2 与 S 线 heatmap ensemble 为诊断收益（多前向），不进 main table。

### D2-A / D2-B（无/有 3-seed）

- **D2-A / v1.8**：单 seed；两套 pressure sets 改善（辅助诊断），但 clean synthetic +0.067°、Lightbox +0.376° [0.155,0.603] 退化；edge>=85° 期望未达；无多 seed，不推进 D2-A 多 seed/不追加参数扫描。
- **D2-B / v1.9**：2026-12-18 三 seed 完成；Sunlamp 三 seed 均改善（−0.357/−0.585/−0.688°，CI 不含 0）；Lightbox 汇总 −0.082 [−0.196,+0.030]（CI 含 0）；synthetic +0.030 [0.018,0.041]；stress sets 三 seed 均退化（辅助诊断，不否决）。2026-12-18 用户决定**暂缓锁定决定**，保留记录与权重，暂不推进 Stage 5。
- 详见 `00_Index/current-state.md`、`04_Diagnostics/illumination-d2.md`。

## 4. 重开要求

- 历史 negative 是带边界的 status；重开需写新假设（不同于旧 recipe 的机制/form）与 falsifiable controls，并在 `06_Hypotheses/` 记录。
- 正式关闭、锁定方法、进入阶段 5/6、启动训练/测试均需用户确认。
- 不得把 synthetic stress sets 或 HIL 信息用于事后调参/选权；任何 HIL-informed 选择披露为 development。
