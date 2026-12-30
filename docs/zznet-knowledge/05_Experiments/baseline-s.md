---
id: KB-05-001
title: zznet-S 主线：冻结基线、v1.1 与 Stage 3/4 臂
category: 05_Experiments
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-30
audience: [human, agent]
tags: [zznet-S, baseline, zznet_v1.1, noflip, shift, D2-B, C1, C2, N2, N3, K1, attw]
sources:
  - experiments/baseline_s/zznet-S_baseline_v1_261213/metrics.csv
  - experiments/baseline_s/zznet-S_baseline_v1_noflip_shift_261213_seed2025/metrics.csv
  - experiments/baseline_s/zznet-S_baseline_v1_noflip_shift_261213_seed2026/metrics.csv
  - experiments/baseline_s/zznet-S_baseline_v1_noflip_shift_261213_seed2027/metrics.csv
  - experiments/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed2025/metrics.csv
  - experiments/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed2026/metrics.csv
  - experiments/baseline_s/zznet-S_baseline_v1.9_d2b_261217_seed2027/metrics.csv
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - configs/active/zznet-S-baseline.yaml
related:
  - 00_Index/current-state.md
  - 05_Experiments/experiment-catalog.md
  - 07_Decisions/closed-directions.md
evidence_level: primary
---

# zznet-S 主线：冻结基线、v1.1 与 Stage 3/4 臂

## 1. 冻结基线 `zznet-S-baseline`

配置：`configs/active/zznet-S-baseline.yaml`；记录：`experiments/baseline_s/zznet-S_baseline_v1_261213/`（seed 2025/2026/2027）；per-frame：`results/tables/baseline_s/`；权重：`checkpoints/zznet-S_baseline_v1_261213_seed{2025,2026,2027}/model_final.pth.tar`（封存副本在 `/opt/data/private/zznet-baseline/`）。

| 组件 | 值 |
| --- | --- |
| Backbone | DeiT III ViT-S/16，IN-22K→IN-1K，448 input，28×28 tokens |
| Head | ViTPose-style k4 / stride 2 / pad 1，128 mid，LayerNorm+GELU，1×1 out |
| Heatmap | 11×112×112，σ=2，UDP，DARK 亚像素 |
| Input | 448 keypoint RoI；train 1–1.5× + 10% center jitter，test 1.2× |
| Params | 22,725,003（backbone 21,674,496 + head 1,050,507） |
| FLOPs | 48,070,150,144；latency `missing` |
| Training | AdamW 1e-3 / wd 1e-4 / eps 1e-4；warmup 1 + cosine；30 epochs；batch 32；BF16 |
| Aug | RC_mix → CAE（p=0.5；重抽 p=0.05）→ style（p=0.5）→ SomeOf(n=5) |
| Inference | strict spnv3：all peaks + UDP/DARK + plain EPnP，no filter/reject/RANSAC |
| Weight | `model_final.pth.tar`（第 30 轮） |

### 三 seed 复现结果（`model_final`，strict spnv3，reject 0）

> std 口径为旧表 `ddof=0`（与 `experiments/baseline_s/zznet-S_baseline_v1_261213/notes.md` 一致）；`ddof=1` 重算：`E_q*` LB 0.130° / SL 0.110°，`E_pose*` LB 0.0035 / SL 0.0004。后续 v1.1 / D2-B / `zznet_v2` 表均为 `ddof=1`。

| Domain | n | `E_q*` [deg] | `E_t*` | `E_pose*` | `fail30` | median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 6,740 | **3.088 ± 0.106** | 0.01758 | 0.0715 ± 0.0029 | 0.964% | 1.39° |
| sunlamp | 2,791 | **4.062 ± 0.090** | 0.02070 | 0.0916 ± 0.0003 | 1.433% | 2.06° |
| synthetic（诊断） | 11,994 | 0.601 ± 0.005 | 0.00405 | 0.0145 | — | — |

- Per-seed `E_q*`（2025/2026/2027）：lightbox 3.0934/2.9553/3.2151；sunlamp 4.1879/4.0089/3.9881；synthetic 0.6083/0.5963/0.5985。
- vs Paper Table 8：lightbox +1.44%（t=+0.72，统计不可分）；sunlamp −7.1%（t=−6.0，优于论文）。paper std 0.234/0.314 大于本复现跨 seed std 0.106/0.090。
- 尾部：`>10°` 帧 3.86%/3.75% 贡献 42.1%/40.9% 的 `E_q`；`>30°` 严重失效 0.964%/1.433%；`>150°` frames 10/15/12 与 11/10/7。
- 可靠性：88.72%/91.67% 的 severe-failure 帧同时有 ≥6 个点 `>10 px`，但 multi-point-miss 帧中仅 17.60%/12.87% 变成 severe failure。逐帧诊断见 `04_Diagnostics/`。
- 热图集成（仅诊断，不进主表）：lightbox 2.816（−8.8%）/ sunlamp 3.725（−8.3%）；`E_pose` 0.06528 / 0.08430。记录在 `experiments/baseline_s/zznet-S_baseline_v1_261213/`；结果目录 `..._ensdiag`。
- 已关闭的基线疑问：单 seed 噪声（跨 seed std 0.106/0.090）、径向精度不足（GT RoI 下 98.8% translation change 是 radial；`E_t*` 非独立全图指标）、crop scale/affine bug（`VAL_K=1.2` 硬锁）、deconv bias/AdamW eps（效应 ≤1σ）。

## 2. Stage 3 单变量对照（seed 2025）

| Arm | 改动 | lightbox `E_q*` | sunlamp `E_q*` | F30（LB/SL） | 判定 |
| --- | --- | ---: | ---: | ---: | --- |
| B0 `base` | 无（冻结基线 v1） | 3.0934° | 4.1879° | 69 / 42 | 同 seed 对照 |
| B1 `noflip` | `SKIP_GLOBAL_FLIP=True` | 3.0131° | 3.8194° | 62 / 29 | 两域改善，并入 v1.1 |
| B2 `keep` | `KEEP_KEYPOINTS=True` | 3.1859° | 3.9779° | 66 / 36 | 方向相反，不推进；B3 未训练 |
| A1 `shift` | `SHIFT_ONLY=False` | 2.9617° | 3.9568° | 55 / 35 | 两域改善，并入 v1.1 |
| `noflip_shift` | 两键组合 = **`zznet_v1.1`** | **2.8151°** | **3.7980°** | **50 / 29** | 两域最强单模型；当前版本 |
| `attw` | `ATTACHMENT_LOSS_WEIGHT=3.0` | 3.6192° | 4.3683° | 77 / 39 | 两域退化，negative |
| `attw12` | `ATTACHMENT_LOSS_WEIGHT=1.2` | 3.3883° | 4.0084° | 80 / 36 | LB 显著退化（+0.295° [0.108,0.485]），negative |

- 组合相对 B0：LB −9.0%、SL −9.3%、SY −4.9%；F30 过 Stage-1 线，`E_pose*` lightbox 0.06441 过线、sunlamp 0.08511 略高；`E_q*` 仍略高 2.80/3.70°。
- 交互不稳健：加性超额只在 lightbox 出现（sunlamp 实测 3.7980 差于加性预期 3.5883）。
- B1 触发统计：CAE option 5 抽中 2653/23828=11.1%，但实际全局翻转 0；RoI outside before target encoding 24.4%（与 B0 24.2% 一致）；`keep` 为 0。
- `attw`/`attw12` 关闭依据：S1 复核撤回“附件优先”诊断，附件点 DARK 中位数/PCK@10 无改善；不追加 1.05/1.1 扫描。

## 3. `zznet_v1.1` 三 seed（2026-12-16）

`zznet_v1.1` = baseline v1 + `SKIP_GLOBAL_FLIP=True` + `SHIFT_ONLY=False`；记录：`experiments/baseline_s/zznet-S_baseline_v1_noflip_shift_261213_seed{2025,2026,2027}/`。三 seed mean ± sample std（ddof=1）：

| Domain | `E_q*` [deg] | `E_t*` | `E_pose*` | `fail30` pooled |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.9423 ± 0.1173 | 0.01573 | 0.06709 ± 0.00246 | 0.816% (165/20220) |
| sunlamp | 3.9679 ± 0.1719 | 0.02057 | 0.08982 ± 0.00478 | 1.230% (103/8373) |
| synthetic | 0.5775 ± 0.0015 | 0.00388 | 0.01396 ± 0.00004 | 0.031% (11/35982) |

- 逐 seed `E_q*`（LB/SL，2025/2026/2027）：2.8151/3.0462/2.9656，3.7980/3.9642/4.1417。
- 逐 seed diff vs 同 seed 基线：LB −0.2784 / +0.0909 / −0.2495；SL −0.3899 / −0.0447 / +0.1536（方向不一致）；SY 三 seed 均改善（−0.0296/−0.0206/−0.0205）。
- 相对 baseline 三 seed 均值 −4.7% / −2.3%；相对 Paper Table 8 三 seed 均值均更低（LB 2.9423<3.044、SL 3.9679<4.371），`report --arm noflip_shift` 两域 pose target 通过；但 Stage-1 目标（2.80/3.70、E_pose 0.065/0.085、fail30 0.772%/1.147%）未达。
- 均值偏高来源：seed 2026/2027 中位数（LB 1.379°/1.335°、SL 2.069°/2.051°）与非尾部误差接近 seed 2025；差异来自 `fail30` 与 >150° 翻转帧。
- 代码复核：三 seed 训练快照仅差 SEED/EXP_NAME 与默认关闭项；三份 `model_final` 182 个张量键名/形状一致；推理/测试代码 2026-12-14 后未变。

## 4. Stage 4 臂总览（v1.1 之上）

| Arm / version | 主变量 | LB `E_q*` | SL `E_q*` | SY `E_q*` | F30 LB/SL/SY | 判定 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| v1.1 (对照 seed 2025) | — | 2.8151° | 3.7980° | 0.5787° | 50/29/3 | 参考 |
| C1 / v1.2 `c1_uniform` | surface consistency uniform | 2.8853° | 3.8497° | 0.5842° | 56/31/4 | negative |
| C2 / v1.3 `c2_surface` | surface consistency surface | 2.8993° | 3.9584° | 0.5845° | 61/42/4 | negative |
| N2-A / v1.4 `n2a_mdfuse` | multi-depth residual fusion | 2.9608° | 3.9978° | 0.5940° | 56/36/4 | negative |
| N3-A / v1.5 `n3a_msfuse` | multi-depth pyramid head | 3.1212° | 3.7296° | 0.6047° | 68/31/3 | negative |
| K1-A / v1.6 `k1kd` | weak teacher KD λ=0.1 | 3.0904° | 4.2196° | 0.5667° | 68/44/3 | paused |
| K1-B / v1.7 `k1kd03` | weak teacher KD λ=0.3 | 3.0093° | 3.8824° | 0.5685° | 61/39/3 | paused |
| D2-A / v1.8 `d2a` | random-region local exposure | 3.1912° | 3.3857° | 0.6459° | 66/34/5 | 无多 seed；仅辅助诊断 |
| **D2-B / v1.9 `d2b`** | surface-aligned local exposure | **2.860 ± 0.043°**（3s） | **3.425 ± 0.040°**（3s） | 0.607 ± 0.014°（3s） | 160/75/13 pooled（0.791%/0.896%/0.036%） | 3-seed confirmed，v2 parent recipe |
| **MidGeom-B / v1.9 `midgeom_camera` = `zznet_v2`** | Block 10 3D direction middle supervision (training only) | **2.7444 ± 0.0232°**（3s） | **3.4035 ± 0.0854°**（3s） | 0.5969 ± 0.0112°（3s） | 144/74/13 pooled（0.712%/0.884%/0.036%） | `zznet_v2.2` 的 parent 对照（2026-12-19 曾为当前配方） |
| MiDGeom-A / v1.9 `midgeom_fixed` | fixed-direction same-capacity control | 2.8336°（1s） | 3.4509°（1s） | 0.5864°（1s） | 55/28/5 | seed 2025 对照；未见跨域收益 |
| MiDGeom-F / v2 `midgeom_f` | balanced 12-layer shared head | 2.7005°（1s） | 3.5085°（1s） | 0.6117°（1s） | 55/32/4 | seed 2025 探索；仅 LB `E_q*` 略优 |
| MiDGeom-G / v2 `midgeom_g` | learnable 12-layer fusion | 2.7960°（1s） | 3.4567°（1s） | 0.6162°（1s） | 55/24/5 | seed 2025 探索；仅 SL `E_q*` 略优 |
| **MiDGeom-H / `zznet_v2.2` `midgeom_h`** | 12-layer independent projection | **2.759 ± 0.049°**（3s） | **3.299 ± 0.067°**（3s） | 0.600 ± 0.007°（3s） | 154/64/14 pooled（0.762%/0.764%/0.039%） | 2026-12-30 用户定为当前方法线基线；SL 三 seed 均改善、LB 均值略差于 B；未正式 lock |
| MiDGeom-I / v2 `midgeom_i` | Block-12 same-capacity projection control | 2.8907°（1s） | 3.6129°（1s） | 0.6054°（1s） | 57/24/4 | seed 2025 探索；H 三域 `E_q*` 均优于 I |
| MiDGeom-C / v2 `midgeom_c` | B + spatially weighted direction loss | 2.8618°（1s） | 3.3773°（1s） | 0.6043°（1s） | 56/21/3 | seed 2025 探索；SL 改善、LB 退化 |
| MiDGeom-D / v2 `midgeom_d` | B + viewpoint-aligned direction | 2.8664°（1s） | 3.4044°（1s） | 0.5852°（1s） | 60/24/3 | seed 2025 探索；SL 改善、LB 退化 |
| MiDGeom-M / v2 `midgeom_m` | H + 全层平均与相邻层增量分解输入 | 2.7845°（1s） | 3.7302°（1s） | 0.6193°（1s） | 51/32/4 | seed 2025 探索；相对 H 三域退化 |
| MiDGeom-N / v2 `midgeom_n` | H + 训练期分层辅助梯度冲突投影 | 2.8393°（1s） | 3.4561°（1s） | 0.6149°（1s） | 53/27/4 | seed 2025 探索；相对 H 三域退化 |
| MiDGeom-O / v2 `midgeom_o` | H + 方向损失 0.8 `L_dir` + 0.2 全局方向外积项 (`gaussian_target_global`) | 2.9917°（1s） | 3.4752°（1s） | 0.5916°（1s） | 58/23/3 | seed 2025 探索；相对 H 两真实域严重退化、仅 SY 略好，`negative` |
| **dense P / v3 `dense_p`**（`dense_pnp` 扩展行） | 独立单图表面碎片头（257 通道，F=64）+ top-1 稠密对应 PnP | 7.7210°（1s） | 10.7312°（1s） | 4.6958°（1s） | 285/170/327（4.228%/6.091%/2.726%） | seed 2025 探索；相对同 seed H 三域大幅退化，coverage 0.994–0.997，`negative` |

### 关键细节

- **C1/C2**：关闭路径与 baseline 逐位一致；推理仍 22,725,003 / 48,070,150,144；C2 vs C1 配对差 LB +0.0139 [−0.1615,+0.1962]、SL +0.1087 [−0.1658,+0.3797]、SY +0.0003 [−0.0169,+0.0155]；一致性收敛（cos ~0.982–0.984）但无定位/位姿收益。详见 `04_Diagnostics/` 与 `07_Decisions/closed-directions.md`。
- **N2-A**：Params 22,725,003→22,823,309（+98,306），FLOPs 48.070G→48.224G（+0.32%），latency missing；三域全退化。
- **N3-A**：Params 21,971,467（−753,536），FLOPs 46.172G（−3.95%）；LB +0.306° 退化、SL −0.068° 略好、SY +0.026°；`E_pose*`/`E_t*` 两域均变差。
- **dense P（v3）**：配置 `configs/active/zznet-S-dense-p.yaml`；DeiT III ViT-S/16 + 两级上采样 257 通道头（1 fg + 64 碎片 + 64×3 局部偏移），在线 GT 位姿射线求交 NeuS `mesh20000.obj` 标签（synthetic train only），top-1 稠密对应后 EPnP RANSAC 256 + LM ≤10；Params 22,756,737 / FLOPs 48,860,121,088 / 网络前向 4.269 ms median、4.373 ms P95；`verify_dense_p.py` 31/31；seed 2025 三域全量：LB `E_q*` 7.7210°/`E_t*` 0.03519/`E_pose*` 0.16994/F30 285/reject 18，SL 10.7312°/0.04368/0.23098/F30 170/reject 14，SY 4.6958°/0.02986/0.11181/F30 327/reject 71；属独立 `dense_pnp` 求解器扩展行，不进 spnv3 主表；`negative`；网格重建数据来源/许可未核实，存在潜在泄漏风险。
- **K1-A/B**：三教师 v1.1 ensemble（clean view）→ v1.1 学生（full aug）；HIL 两域 `E_pose*`/`E_t*`/F30 均变差；synthetic 仅微幅（~−2%）；λ 未扫描；2026-12-17 用户暂停。
- **D2-A**：两套压力集改善（辅助诊断），但干净合成/Lightbox 退化、`edge_angle>=85°` 期望未达；无多 seed。
- **D2-B**：三 seed 确认见 `00_Index/current-state.md`；Sunlamp 逐 seed 配对 CI 均不含 0，Lightbox CI 含 0，synthetic 退化 +5.1%，压力集退化；HIL 已成为开发域；2026-12-18 用户暂缓锁定。
- **MidGeom-B / `zznet_v2`**：基于 D2-B + Block 10 训练专用 3D 方向辅助头（A=fixed 仅 seed 2025 对照，未见跨域收益）；B 三 seed 均完成三域测试，Lightbox E_q* 逐 seed 改善、Sunlamp 均值略降但逐 seed 方向不一致、E_pose* 均值略高；推理参数/FLOPs 不变，latency missing；2026-12-19 用户确认更新为当前方法线配方。
- **MiDGeom-A/F/G/H/I**：A（fixed，seed 2025）相对 B 未见跨域收益；F/G（seed 2025）分别仅 LB / SL 的 `E_q*` 略优，另一域与 fail30 未优于 B；H 三 seed Sunlamp 三 seed 均改善（3.299° vs B 3.403°，fail30 64 vs 74），Lightbox 仅 seed 2026 改善（均值 2.759° vs 2.744°，fail30 154 vs 144）；H 三域 `E_q*` 均优于同容量最深对照 I（仅 seed 2025）；未做 paired bootstrap，不自动锁定或关闭。成本见 `00_Index/current-state.md` 与 `06_Hypotheses/middle-geometry-supervision.md`。
- **MiDGeom-C / D（v2，seed 2025）**：基于 MidGeom-B，C 改 spatially weighted direction loss，D 改 viewpoint-aligned direction；两者相对 B seed 2025 均 Sunlamp E_q* 改善（3.3773°/3.4044° vs 3.4839°）但 Lightbox 退化（2.8618°/2.8664° vs 2.7233°，F30 52→56/60），synthetic C 0.6043° 略退、D 0.5852° 持平；E_pose* LB 0.06791/0.07071、SL 0.07832/0.07661；单 seed 探索，未显示跨域共同改善，未做配对 bootstrap/多 seed 确认。
- **MiDGeom-M / N（v2，seed 2025，直接对照 H）**：H seed 2025 = LB 2.7395°/F30 50、SL 3.2610°/F30 19、SY 0.5964°/F30 5。M 三域 E_q* 均退化（+0.045/+0.469/+0.023°），LB/SL E_pose* 0.06502/0.08297、F30 51/32；N 三域 E_q* 均退化（+0.100/+0.195/+0.019°），E_pose* 0.06561/0.07929、F30 53/27；两者均未显示相对 H 的跨域收益（单 seed，未关闭）。N 的梯度冲突仅第 1 epoch 出现（block12 18.0%、block10 11.1%、block01 3.6%），第 2–30 epoch 全为 0。

- **MiDGeom-O（v2，seed 2025，直接对照 H）**：H 前向/损失尺度不变，仅方向损失换为 `gaussian_target_global`；`verify_midgeom_o.py` 9/9；训练 6.13 h、峰值显存 12,799 MiB；三域全量：LB `E_q*` 2.9917°/`E_t*` 0.01663/`E_pose*` 0.06884/F30 58、SL 3.4752°/0.02084/0.08150/F30 23、SY 0.5916°/0.00404/0.01436/F30 3；相对 H seed 2025（LB 2.7395°/F30 50、SL 3.2610°/F30 19、SY 0.5964°/F30 5）两真实域退化（LB +0.252°、SL +0.215°，配对 bootstrap CI 分别为 [+0.072,+0.444] 与 [−0.010,+0.447]；fail30 纠错/误改 LB 15/23、SL 5/9），仅 synthetic 略好（−0.005°，3/1）；`negative`（单 seed 探索，不正式关闭；O 改变方向总尺度，尺度匹配对照未启动）。

## 5. 证据路径

- 每个实验的原始配置/数字/结论：`experiments/baseline_s/<EXP_NAME>/{config.yaml,metrics.csv,notes.md}`。
- 逐帧结果：`results/tables/baseline_s/<EXP_NAME>/<domain>/`。
- 当前状态：`00_Index/current-state.md`；完整审查快照：`10_Archive/review-zznet-S_261218.md`。
- 方向状态：`07_Decisions/closed-directions.md`。
- 成本：各实验 `cost.json`（latency 未测记 `missing`）。
