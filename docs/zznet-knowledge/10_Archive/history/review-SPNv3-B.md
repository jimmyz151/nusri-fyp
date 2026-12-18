---
id: KB-10-HIST-review-SPNv3-B
title: "zznet 对照 SPNv3-B 的代码审查（历史存档）"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/review-SPNv3-B.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

# zznet 对照 SPNv3-B 的代码审查（历史存档）

> 归档：2026-12-13。B 线已被 zznet-S-baseline 主线取代，本文只作经验参考，不再执行。现行状态见 [review.md](../../docs/review.md)，S 审查见 [review.md](../../review.md)，B 线计划见 [TODO-SPNv3-B_261213.md](TODO-SPNv3-B_261213.md)。

2026-12-13 · 以收到的工作区为准。仓库已有大量未提交修改，直接比较 Git HEAD 会把先前的 UDP、CAE 潜变量接线、KRN 和 RandConv 实验也算进来。下文区分原有实现与本轮改动。服务器操作见 [TODO-SPNv3-B_261213.md](TODO-SPNv3-B_261213.md)。

## 判断与证据

**尚未追平。最值得先验证的是训练图像与热图监督是否仍然对齐。** 当前 CAE 有一个分支翻转所有通道的空间位置，训练标签不随之变化。训练裁剪也会把框外点折入框内，实际图像没有对应的折返。两项都能从代码和合成输入验证，尚不能把实测差距归因于其中任何一项。

依据 [Park 与 D’Amico，SPNv3，v2 第 5、6 节及表 6–8](https://arxiv.org/html/2409.11661v2)、[SLAB SPEED+ 基线](https://github.com/tpark94/speedplusbaseline)、[Park 的 SPNv2 计分实现](https://github.com/tpark94/spnv2/blob/main/core/utils/metrics.py)。SPNv3 的数值依据是论文。开源基线用于交叉检查，不能据此确定作者未披露的 SPNv3 训练细节。

| 结果 | synthetic 全量 | lightbox pose / q* ° / t* | sunlamp pose / q* ° / t* |
|---|---:|---:|---:|
| 表 8 B，三个 seed 各自计分再平均 | — | 0.051 / 2.183 / 0.013 | 0.079 / 3.612 / 0.016 |
| 表 8 B†，三个热图平均后解算 | — | 0.047 / 2.033 / 0.012 | 0.074 / 3.400 / 0.015 |
| 发布版 `zznet_baseline`，单次 | 0.01062 | 0.06139 / 2.653 / 0.01509 | 0.08228 / 3.645 / 0.01866 |
| `SPNv3_baseline_vC_udp_261210`，单次 | 0.00994 | 0.06349 / 2.808 / 0.01449 | 0.08580 / 3.740 / 0.02053 |
| 当前对照 `zznet_baseline_align_k2_261211`，单次 | 0.01119 | 0.06257 / 2.656 / 0.01621 | 0.10088 / 4.297 / 0.02589 |
| `zznet_baseline_align_k4_261211`，单次 | 0.01107 | 0.06525 / 2.824 / 0.01596 | 0.08711 / 3.833 / 0.02022 |
| `zznet_baseline_debias_261212`，单次 | 缺 | 0.06010 / 2.616 / 0.01444 | 缺 |

数据来自本地 `results/tables/<实验>/<域>/per_sample_performance.mat` 与 `mean_performance.txt`。历史记录的协议名均为 spnv3，但实现有版本差异。q* 是逐样本阈值处理后再平均的角度，t* 是阈值处理后的归一化平移。各分量独立舍入。表 8 没给 B 的 synthetic 目标。

- 发布版对表 8 的 pose 差为 +0.01039 / +0.00328。lightbox 主要差在角度，sunlamp 主要差在归一化平移。当前对照差为 +0.01157 / +0.02188，需先找出 sunlamp 退化来源。不同 seed 的波动不可忽略，旧 v3 三个 seed 的均值与总体标准差为 0.06585±0.00296 / 0.08603±0.00090。
- 按 `sum(pose[eR>30°])/全域帧数` 分解，发布版 sunlamp 的 36 帧贡献 0.02175，其余贡献 0.06053。align_k2 的 47 帧贡献 0.03084，其余贡献 0.07005，单帧最大 15.33447。两部分都退化。lightbox 的对应尾部贡献反而从 0.01738 降至 0.01495，主体贡献从 0.04401 升至 0.04763。此分解仅用于诊断，所有帧参与排名。
- 既有探针 `experiments/probes/zznet_probe_gap_p123_261211/notes.md` 显示单改 DARK 模糊边界的 lightbox 旋转差约 −0.00027°。已有单次 lightbox 的 KRN 裁剪 0.15145、jitter 0.2 为 0.07486、关闭折返 0.06799、RC_mix 前置 0.06596。没有把这些方向再打包进主方案。去 bias 的 0.06010 还缺另外两域，不能定为新 baseline。

## 复核历史版本和异常帧

**先比较相同裁剪下的两种监督。** 新增 `r` 组仅关闭 `REFLECT_KEYPOINTS`，保持原图边界填充、平移范围和全部通道损失。出框高斯只保留重叠部分，无重叠时为全零。`j` 组改变平移范围以保留全部点。只有 `r−base` 直接检验折返规则。`noreflect_261212` 仅有 lightbox，无法据此判断 sunlamp。训练中点超出 crop 和测试中 crop 超出原图是两个事件，不能互用发生率。示例 x=1.10 折到 0.90，在 448 输入上偏移 89.6 px。实际发生率看训练计数。

### sunlamp 退化分解

按每组帧的 pose 总和除以全域 2,791 帧，分成互斥的三部分。t* > 1 表示平移误差超过真值距离，仅用于诊断。

| 运行 | eR > 30° | eR ≤ 30° 且 t* > 1 | 其余帧 | 全域均值 |
|---|---:|---:|---:|---:|
| vC_udp | 0.025106 | 0 | 0.060694 | 0.085800 |
| align_k2 | 0.030836 | 0.005494 | 0.064553 | 0.100883 |
| 差值 | +0.005730 | +0.005494 | +0.003858 | +0.015083 |

`align_k2` 第二组仅一帧，MAT 零基索引 1992，eR 21.702°、t* 14.95570、平移误差 75.30 m。该帧贡献相当于总差值约 36%。中位 pose 也从 0.04542 升至 0.04951。旧 MAT 无文件名，这里比较分组总量，不能推断同一帧跨模型的变化。两个 run 同为 seed 2025，旧 v3 的三个 seed 不能估计本次配对差的标准差，不能据此断言“15σ”或锁定原因。

发布版 lightbox 有 57/6,740 帧 eR > 30°，按全帧数计算对原始 eR 均值贡献 0.79176°。剩余帧条件均值为 1.87801°，不可与论文全量结果直接比较。

### 版本边界

- 发布版日志有两段。`logs/zznet_baseline/train_20261201_11_11_36` 到第 14 轮，`train_20261201_16_43_32` 从该检查点续训至第 30 轮。后段增强 worker 从 8 改为 12、预取从 2 改为 3，配置不再列出 `RANDOM_CONV_IMPL`。应保留两份 config.txt 和续训记录。单份 YAML 无法重建当时的代码和随机流。
- 发布提交 `9dfebe2` 和 `787dcfd` 的 `CAE.forward` 直接执行 `_decode(_encode(...))`，没有调用 `_distort_latent`。因此没有证据表明发布权重经历了 option 0 的卷积。vC 和 align_k2 日志的 config.txt 仅实验名不同，但 align_k2 的 YAML 注释同时列出潜变量路径、边缘热图和 DARK 边界变化。若需追溯，优先单独比较整条潜变量路径的开关，保留权重扰动。当前 `a` 只检验 option 5。option 4 只翻部分通道，不能把触发率当成整图错标率。option 7 保留中心对角项，另将随机位置置 1，重合时仍为 1。
- [论文第 6 节](https://arxiv.org/html/2409.11661v2)要求正方形、测试放大 20%，未明确框来自 mask。维持 11 点协议。KRN 两次 lightbox 分别为 0.15145 和 0.13249，均关闭标签折返。分数本身无法证明实现错误。RandConv 顺序、混合方式和优化器变量留作独立后续对照。

## 数据到损失的实际路径

1. `tools/preprocess.py` 由标量在前的四元数、米制平移、K 和畸变投影原点与 11 点。CSV 共 36 列，零起始的 5–8 为 q，9–11 为 t，12–13 为原点，14–35 为点。`SPEEDPLUSDataset._load_annotations` 读回，`ROISPEEDPLUSDataset` 从点重算框，CSV 框列即使陈旧也不决定此次裁剪。原有预处理把 HIL 的 test.json 写成 test.csv，模板却读域名.csv，还会生成 RoI 路径不用的缩略图。新增 `--labels-only` 只新建所需 CSV，拒绝覆盖。新审计工具按文件名对照 JSON，用独立的 SciPy 旋转和 OpenCV 投影核实列序、坐标和畸变。
2. `dataset/build.py` 按 ROI.ENABLE 进入原分辨率图像。新增尺寸检查，并接通 PIN_MEMORY。测试按 11 点外接框取正方形、放大 1.2、warp 至 448。训练倍率 1–1.5，平移上限为扩框边长的 10%。`utils/roi.py` 在原图边界反射像素，而热图生成器在 crop 边界反射坐标，二者不等价。新增 `KEEP_KEYPOINTS` 按像素中心可用余量采样平移，必要时把边长下限增至点跨度乘 448/447。仅训练启用，保留全部通道。另修复非 UDP 远出界窗口和过期的模块示例。
3. `train.py → StyleBeforeAugment → dataset/transforms/build.py`。第一次 Compose 只转 uint8 CHW。GPU 对逐样本子集执行 CAE、风格化，CPU worker 执行 RandConv 和十选五、ImageNet 归一化。常规 RandConv 原本已在 worker 生效，旧日志漏写。`AUGMENT.P` 不控制此处的五选操作。`APPLY_TEXTURE_RANDOMIZATION` 预渲染目录不参与 RoI，模板关闭。在线风格用仓库 Ghiasi、SPEED+ 均值和随机嵌入，已核对实际权重键完全匹配，改为严格加载。第三方目录未改。
4. `utils/deepaugment.py` 收到时已接通潜变量。核对 [CAE 原实现](https://github.com/hendrycks/imagenet-r/blob/master/DeepAugment/CAE_Model/cae_32x32x32_zero_pad_bin.py) 和 [扰动脚本](https://github.com/hendrycks/imagenet-r/blob/master/DeepAugment/CAE_distort_imagenet.py)，option 5 前后半通道仅交换 flip 的轴顺序，翻转结果相同。逐图处理时 N=1，抽两个轴至少有一个空间轴。默认约 0.5/9 即 5.56% 的训练样本经过该分支。新增 `SKIP_GLOBAL_FLIP` 只跳过该次整图翻转，保留抽样、权重扰动与随机二值化。这是适配几何监督的假设，论文未声明该处理。option 4 部分通道扰动保留。新增逐轮实际分支计数。
5. [Albumentations 1.3.1 的 RandomSunFlare](https://github.com/albumentations-team/albumentations/blob/1.3.1/albumentations/augmentations/transforms.py#L632) 默认白光、半径 400、6–10 圈。原项目扩展会随机黑白、缩小半径并取 1–10 圈。表 1 只说明限制光源区域及使用默认范围。新增 `DEFAULT_FLARE` 用原库默认参数动态替换中心区域，作为独立对照。随机卷积的概率、分布、增强总顺序仍有未披露细节。
6. `nets/build.py` 的工厂虽叫 build_spnv2，实际为 timm DeiT III B/16，预训练位置表在前向插值，CLS 参与注意力、输出时去掉。原来根据 token 数开方恢复空间形状，改按输入高宽和前缀数还原。448 对应 28×28×768，经两层全通道转置卷积、逐位置 LayerNorm、GELU、1×1 输出 11×112×112。GN 标志在这条路径只检查 BN，原日志误报 GN，已修正。k2 总参 86,277,259 与表 8 舍入一致，不能据此证明作者卷积核或 bias。`USE_OUTPUT_LN` 属于 ConvNeXt。
7. `LossHeatmapMSE` 对空间求和、对点和 batch 平均，符合式 2。σ=2 对应表 6 的 448 设置，表 6 测的是 S。多头权重按 LOSS_HEADS 的顺序索引已修正，当前单头系数 1 不变。EfficientDet、ConvNeXt、BiFPN、anchor、直接姿态回归、分割、相应损失、ODR、表面标签生成、镜像探针和可视化均未进入本次主损失或测试融合。旧分支按入口与依赖排查，未独立重训验证。

## 优化、解算和计分

- `train.py` 单进程配置只解析一次，spawn 子进程在设种子前解析。`solver/build.py` 使用 AdamW，初始 LR 0.001，WD 0.0001，β=(0.9,0.999)，eps=1e-4。FP16 是 AMP 总开关，实际为 BF16 autocast，无 scaler。首轮按步 warmup，之后按 epoch cosine，末轮 LR 约 2.93e-6。旧硬编码的全局范数裁剪 1.0 现可配置，记录裁剪前均值、命中率及出框率。论文未给 eps、裁剪或完整调度粒度。保留原值作对照。
- 30 轮，每 5 轮看一次 synthetic，0.1 是按 batch 截断，实际 37×32=1,184 帧。`model_best` 按该分数选择，`model_final` 是末轮，二者可能不同。HIL probe 关闭。恢复文件有优化器和轮次，但未保存全部增强器和随机流状态，续训需单列。
- `tools/test.py` 仅未指定文件时使用 best，显式路径缺失、集成成员重复或入口冲突会报错。ViT 全模型严格加载时跳过无用的骨干初始化权重读取。`HeadEnsemble` 先平均热图，再共用解码。旧发布权重所用的是抛物线亚像素和 W/hm，当前是 DARK 与 (W−1)/(hm−1)。旧配置的 UDP=True 不能辨别二者。旧分数用历史产物审计，不用当前解码器重标。
- `utils/postprocess.py → engine/inference.py` 在输入坐标系精修，再按原裁剪仿射逆变换，使用原相机全 11 点 plain EPnP。strict 强制忽略筛点、RANSAC 与视场拒识开关。新增对非有限热图、OpenCV 失败、非有限位姿或得分、空集和漏帧的检查，失败停止报告。没有删点、删帧、替换失败解或限制 DARK 步长。
- `utils/metrics.py` 与论文式 3–5 的阈值调用一致，保持原公式。仅 HIL 逐帧将小于 0.169°、0.002173 的对应项独立归零，旋转转弧度与相对平移相加，再跨帧平均。`heat_eR` 是原始角度，`heat_eT` 是米制误差。新增 q* 度数、样本数，以及逐帧文件名、原图预测点、峰值与 DARK 误差、DARK 位移、PnP 重投影残差。后四项以 crop 像素计，GT 在解算之后用于诊断。GT RoI 已包含定位信息，结果不能代表端到端检测系统。
- `config/default.py` 加入开关合法性、协议、阈值和步幅校验，`configs/SPNv3_baseline_default.yaml` 显式固定对照值。保留 `configs/zznet_baseline.yaml` 和已完成实验。`tools/plan_spnv3.py` 生成分组命令，`tools/audit_spnv3.py` 校验数据与历史产物，`tools/check_spnv3.py` 提供离线回归。

## 本机验证范围

使用本机 Python 3.10、torch 2.5.1、timm 1.0.22、Albumentations 1.3.1、OpenCV 4.10 的 CPU 环境。7 项合成回归覆盖 JSON→CSV、进程池增强与真实风格权重、随机 CAE、448 前向和小尺寸反向、全部参数梯度及优化器覆盖、标量 warmup 和裁剪、带畸变几何闭环、同裁剪折返对照、互斥尾部分解、集成与失败保护。理想热图样例 DARK 中位误差约 0.00015 crop px。46 份 YAML 中 45 份能合并，已废弃的 `SPNv2_SegROI_v1_261124_s1.yaml` 仍依赖已删除的 TEST.ROI。未恢复旧接口。

本机没有原始 SPEED+、训练用 DeiT III/CAE 检查点或发布模型。历史 MAT 只足以核实残差、分量、样本数和均值，无法独立确认每张原图与 GT 的配对或重跑网络。未在本机启动正式训练和数据集测试，新增开关没有实测 HIL 收益。
