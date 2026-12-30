---
id: KB-06-024
title: MiDGeom-ZeroMoment：RC_mix 核一阶空间矩归零
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-29
updated: 2026-12-29
audience: [human, agent]
tags: [stage4, zznet_v2, midgeom-zero-moment, randconv, rc-mix, spatial-moments, augmentation, implementation]
sources:
  - configs/active/zznet-S-midgeom-zero-moment.yaml
  - configs/active/zznet-S-midgeom-h.yaml
  - src/config/default.py
  - src/dataset/transforms/randconv.py
  - src/utils/style_pipeline.py
  - src/utils/tb_figures.py
  - src/tools/diagnostics/verify_midgeom_zero_moment.py
  - results/diagnostics/midgeom_zero_moment_verify/summary.json
related:
  - 06_Hypotheses/middle-geometry-supervision.md
  - 06_Hypotheses/midgeom-cross-match.md
  - 08_Protocol/evidence-boundaries.md
  - 00_Index/current-state.md
evidence_level: hypothesis
---

# MiDGeom-ZeroMoment：RC_mix 核一阶空间矩归零

## 0. 状态与结论先行

- **仅实现及无数据自检**。未启动训练、正式测试、单 epoch、子集、resume、真实数据 probe 或后台排队；未下载权重；未读或列出 `/opt/data/private/SPEED+` 图像、掩码、风格或标签；未写入任何实验结果或预填指标。
- 父配置 `configs/active/zznet-S-midgeom-h.yaml`（MiDGeom-H，`zznet_v2` 方法线 in-repo 直接对照）；新配置 `configs/active/zznet-S-midgeom-zero-moment.yaml`。经同一版默认值合并后，仅 `EXP_NAME` 与 `AUGMENT.RANDCONV_ZERO_MOMENT` 不同；`AUGMENT.RANDOM_CONV_PROB` 仍为 `0.50`。
- 拟用 `EXP_NAME`：`zznet-S_baseline_v2_midgeom_zero_moment_261229_seed2025`。已核对 `experiments/`、`checkpoints/`、`logs/`、`results/`（含 TensorBoard 目录）无同名项；建议物理 GPU 0。
- 固定基准/直接对照：`zznet-S_baseline_v2_midgeom_h_261220_seed2025`。H 本是 `RANDOM_CONV_PROB=0.50` 对照，不重复训练；新臂从原始 DeiT III 预训练权重起训，不加载 H 或其他实验权重。
- 无数据自检：`src/tools/diagnostics/verify_midgeom_zero_moment.py` **13/13 通过**（`results/diagnostics/midgeom_zero_moment_verify/summary.json`；`cuda:0` 与 `cpu` 均覆盖，实际设备 NVIDIA GeForce RTX 5090）。仅使用生成张量、配置与无预训练权重模型构建，不读取 SPEED+ 原始数据。
- 推理路径、Params、FLOPs 与模型结构应与 H 完全相同（自检 state_dict keys/shapes 与 param count 相等：训练参数 23,927,991）。单列训练耗时风险：投影在增强流水线线程上对每张触发且 `k>1` 的图做 NumPy float64 运算，未在本轮测量，需在训练时记录 epoch 时间。
- 本轮不修改 `README.md`、历史配置、已完成记录、模型、训练损失、解码或评测；不锁定方法、不切换阶段、不关闭方向。

## 1. 研究假设

> 在 MiDGeom-H 的训练增强中保持 RC_mix 触发概率 `0.50`，只对命中 RC_mix 且核大小 `k>1` 的随机卷积核，按每个 `[out, in]` 空间核消除 x/y 一阶空间矩，同时保留核总和与平方和（直流分量保留）。对完整卷积支持域内的线性亮度坡面，一阶矩决定卷积引入的斜率相关常数项；消除它仍允许随机通道混合与高阶纹理变化，可能减少增强对关键点相对位置的扰动。投影也会改变频谱与方向分布，不能保证边缘、非线性截断或真实关键点位置不变。

- Setting / inference contract：Protocol A（GT RoI ×1.2）、448×448 输入、11 点、112×112 热图、UDP/DARK、plain EPnP、单模型单次前向、无 TTA/RANSAC/筛图/拒绝策略；推理不执行该增强，评测协议不变。
- 可测签名：两真实域分别比较 `E_q*`（°）与 `fail30`（原始角误差严格大于 30° 的份额）；同时披露 `E_t*`、`E_pose*` 与平移代价。Synthetic validation 仅开发/机制诊断，不作单独跨域门槛。单 seed 只判方向。
- Competing mechanisms：仅改变 RandConv 触发频率（已有 RandConv25/75 单 seed 对照）；单纯低通/高方差变化；通道混合方式变化；随机种子差异。不能把差值单独归因于矩投影，除非以后有匹配的消融。
- 设计前离线试验（用户提供，未入库、仅模拟触发后的增强且未经过网络）：2,048 组人工 11 点中，双方均完整的 2,001 组去公共平移后 RMS 的 P95 从 0.534 降至 0.254 px，但至少缺一点的组数从 38 增至 47；因此实验判读须特别关注 `fail30` 新增失败样本，不可仅凭该离线指标推断网络定位改善。

## 2. RandConv 现有语义与参考对照

- 父配方使用 Xu RC_mix：每图 `RandomState(int(seed) % 2**31)` 依次抽门控（`prob=0.50`）、`k ∈ {1,3,5,7}`、形状 `[3,3,k,k]` 高斯权重（标准差 `1/sqrt(3*k*k)`，先转 float32）、混合系数 `alpha ~ U(0,1)`；`F.conv2d` 零填充 `k//2`，输出 `alpha * filtered + (1-alpha) * original`，保留原设备与 dtype。
- 同 seed RandConv25：LB / SL `E_q*` 2.933358° / 3.665702°；RandConv75：2.728207° / 3.347655°。两者均未取得双域共同改善。本臂固定 `0.50`，检验固定频率下改变空间核是否帮助。
- H 同 seed 已有记录（直接对照）：

| 域 | E_q* (°) | E_t* | E_pose* | fail30 |
| --- | ---: | ---: | ---: | ---: |
| Lightbox | 2.739549 | 0.01530 | 0.06312 | 50/6740 |
| Sunlamp | 3.261023 | 0.01791 | 0.07482 | 19/2791 |
| Synthetic val | 0.596417 | 0.00393 | 0.01434 | 5/11994 |

## 3. 实现

- 配置默认：`src/config/default.py` 新增 `AUGMENT.RANDCONV_ZERO_MOMENT=False`（注释 + 布尔类型校验）；开启时要求 `APPLY_RANDOM_CONV`、`RANDCONV_FIRST`、`RANDCONV_MIX` 都为真，保留现有校验。仅新 YAML 设为 `True`。
- 投影：`src/dataset/transforms/randconv.py: _remove_first_moments`，在 `apply_rc_mix_batch(..., zero_moment=False)` 原始 float32 抽样之后、`torch.from_numpy` 之前调用；`zero_moment=False`、未命中或 `k=1` 时完整沿用旧分支。投影不再取随机数。
- 逐 `[out,in]` 空间核（最后两维归约，坐标以核中心为原点）：

```python
a = weight_np.astype(np.float64)
y, x = np.mgrid[:k, :k] - k // 2
mu = S(a) / (k * k)
z = a - mu
v = z - x * S(z*x) / S(x*x) - y * S(z*y) / S(y*y)
b = ((x == 0) & (y == 0)).astype(np.float64) - 1.0 / (k*k)
v = np.where(norm(v) <= 1e-12 * norm(z), b, v)
weight_np = np.ascontiguousarray(mu + v * (norm(z) / norm(v)), dtype=np.float32)
```

常量核 `z=0` 经退化分支后仍为原常量；退化的纯线性核使用中心脉冲去均值后的方向并保留原能量；阈值仅作浮点保护。不跨通道归一、不强制核和为 1、不改方差、不镜像对称化。
- 透传：`StyleBeforeAugment` 在 `__init__` 读取开关，经 `_rc_mix` 传 `zero_moment`；通过 `getattr(..., False)` 兼容旧调用与 `__new__` 自检对象（缺省关闭）。`src/utils/tb_figures.py: _augment_stage_images` 的示意分支传同一开关，保留 `prob=1.0` 强制展示并标明示意用途。
- 量化与顺序不变：`apply_rc_mix_batch` 保持 `F.conv2d`、零填充 `k//2`、原混合式、原设备与 dtype；输入保持 0–255；仅由 `StyleBeforeAugment._apply_randconv` 在混合后 clamp、round、转 uint8。原 CAE、style、像素增强、D2-B 流程、模型、训练损失、解码与评测全部不变。

## 4. 配置隔离与固定配方

`configs/active/zznet-S-midgeom-zero-moment.yaml` 相对 `zznet-S-midgeom-h.yaml` 的有效差异仅：

| 字段 | 父配置 H | MiDGeom-ZeroMoment |
| --- | --- | --- |
| `EXP_NAME` | `zznet-S_baseline_v2_midgeom_h_261220_seed2025` | `zznet-S_baseline_v2_midgeom_zero_moment_261229_seed2025` |
| `AUGMENT.RANDCONV_ZERO_MOMENT` | `False`（默认） | `True` |

- 固定配方：DeiT III ViT-S/16 原始预训练权重起训，Synthetic-only，448×448，seed 2025，单卡 batch 32，30 epochs，AdamW，LR 0.001，cosine，warmup 1 epoch，BF16，`AUTO_RESUME=False`；沿用 D2-B、noflip + shift、H 的 12 层独立投影拼接、44 通道几何辅助头、camera 方向和 gaussian_target；其他增强和训练参数由父 YAML 决定；`AUGMENT.RANDOM_CONV_PROB` 仍为 `0.5`；不引入 CAD、Roll、FourierMix 或其他新机制。
- 配置校验拒绝：开启零矩但 `APPLY_RANDOM_CONV=False`、`RANDCONV_FIRST=False` 或 `RANDCONV_MIX=False`；开关非布尔值。H、冻结 baseline 与 RandConv25/75 的历史配置保持缺省关闭并可加载。

## 5. 无数据工程自检

命令：`$PY src/tools/diagnostics/verify_midgeom_zero_moment.py --json results/diagnostics/midgeom_zero_moment_verify/summary.json`（环境见 `08_Protocol/server-and-tensorboard.md` §1）。**13/13 通过**，覆盖：

- 有效配置 diff 仅 `EXP_NAME` + `RANDCONV_ZERO_MOMENT`，固定配方字段与父配置一致；非法组合与非布尔值被拒绝；历史 H 与 RandConv25/75 缺省关闭且逐位保持旧行为。
- 用独立原版逻辑作参照，固定多组 seeds 覆盖 p=0、0.5、1 与四种 k；关闭开关逐值相同；开启后门控、k、原权重、alpha、后续随机流一致（采样调用序列恰为 `rand/choice/normal/uniform`，权重捕获逐位一致，投影不消耗随机数）；未触发与 k=1 逐值不变；触发且 k>1 的普通随机核输出确有改变。`cuda:0` 与 `cpu` 均覆盖。
- 逐 `[out,in]` 以 float64 重新累加 float32 投影核：常规抽样 `atol=rtol=2e-6` 下 sum 最大绝对误差 6.15e-8、平方和 3.14e-8、x/y 一阶矩最大绝对误差 6.80e-8 / 7.54e-8，与独立 per-pair 参考实现最大误差 0；覆盖常量、纯线性、零核与随机核，检查有限值、shape、dtype 与特殊分支。
- 生成的 `a+b*x+c*y` 平面未截断内区输出与“各输入平面按对应核总和加权再原混合式”一致（k=3/5/7 最大绝对误差约 2.7e-5 / 2.8e-5 / 1.3e-4，按 float64 期望与 float32 卷积累加误差报告；容差 `atol=2e-4, rtol=2e-5`）；覆盖 1×1、2×3、4×5、8×8 边界尺寸（小核/小图，含 k=7 大于图像尺寸）。
- 实际 `StyleBeforeAugment._apply_randconv` 验证开关透传、`__new__` 缺省关闭，以及与“0–255 float 混合后 clamp(0,255)、round、转 uint8”逐位一致；`tb_figures` 示意分支静态核对同开关与 `prob=1.0`。
- 训练/推理模型 state_dict keys/shapes、训练参数 23,927,991 与 H 相同；模型配置字段无差异。未覆盖：投影对训练 epoch 时间的实际影响、真实图像/关键点扰动、训练后 `fail30` 新增样本数。

## 6. 文献核对与证据边界（cutoff 2026-12-29）

- Xu 等，RandConv（[原文 §3.2 / 算法 1](https://colinraffel.com/publications/arxiv2020robust.pdf)）：随机卷积与原图混合用于视觉域泛化；本实现继承仓库逐图采样与混合语义，不引入其其他训练目标。
- Choi 等，Pro-RandConv，CVPR 2023（[图 3–4](https://openaccess.thecvf.com/content/CVPR2023/papers/Choi_Progressive_Random_Convolutions_for_Single_Domain_Generalization_CVPR_2023_paper.pdf)）讨论大核失真并使用连续小核；Zhang 等，Split-and-Combine，ICCV 2025（[图 1 及相关工作](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_Split-and-Combine_Enhancing_Style_Augmentation_for_Single_Domain_Generalization_ICCV_2025_paper.pdf)）进一步讨论风格多样性。两者侧重单源泛化，不能据此推断 11 点定位改善。
- Long 等，PDE-Net，ICML 2018（[§2.1](https://proceedings.mlr.press/v80/long18a/long18a.pdf)）：卷积核矩与微分算子关系；该数学依据来自 PDE 学习。保留核和、恢复能量并移除一阶矩，用于 SPEED+ 的 RC_mix 属于待验证组合；引文链尚未穷尽，novelty 标注 `insufficient-search`，不声称首创。
- 可比性参照 Park 与 D’Amico，SPNv3（[arXiv:2409.11661 摘要](https://arxiv.org/abs/2409.11661)）合成训练与硬件在环评测设定；所有结论以本仓库相同解码和评测路径为准，外部论文结果不作为组内对照。
- HIL（Lightbox/Sunlamp）历史结果参与了本轮设计，必须披露为目标域开发；HIL labels/images/statistics 永不进训练；本轮不跑 SHIRT。

## 7. 判读规则与停止位置

- 主比较锁定 `zznet-S_baseline_v2_midgeom_h_261220_seed2025`；统一按“新臂减 H”报差值。仅当 Lightbox/Sunlamp 的 `E_q*` 与 `fail30` 四个差值都小于零时，才可写“双域主指标共同改善”；持平、单域收益或准确率与尾部冲突逐项写清，并披露平移与 pose 代价。单 seed 只判方向。
- 若以后获准跑完并有逐帧结果：按 filename 配对汇报 fail30 修复、新增及共同失败数，独立帧二元失败事件按协议做 exact McNemar；连续指标按协议固定种子做 10,000 次配对 bootstrap 与 95% 区间；逐域报告 n、四项指标、fail30 计数与比例、reject、训练/推理参数、推理 FLOPs、batch 1 前向延迟中位数与 P95、训练耗时与峰值显存，磁盘没有的数写 `missing`。不得用 HIL 调参、选 checkpoint、拟合统计或训练；不自动补 seed、切换阶段、关闭方向或锁定方法。
- 本次交付停在代码、配置、文档与无数据自检；拟执行命令见最终交付消息，只有用户后续明确确认的作业才可执行，确认请求当轮不启动。
