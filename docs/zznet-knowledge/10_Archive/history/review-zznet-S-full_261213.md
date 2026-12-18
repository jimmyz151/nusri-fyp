---
id: KB-10-HIST-review-zznet-S-full-261213
title: "zznet-S-baseline 代码审查"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/review-zznet-S-full_261213.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

# zznet-S-baseline 代码审查

2026-12-13 · 目标是搭建 zznet-S-baseline，并在架构和表 8 指标上追平单模型 SPNv3-S。服务器实验计划见 [TODO-zznet-S-full_261213.md](TODO-zznet-S-full_261213.md)。此前工作区内的 B 版审查已原样保留在 [docs/history/review-SPNv3-B.md](docs/history/review-SPNv3-B.md)，B 线配置归档在 `docs/history/configs/`。以下只说明本轮增量和实际执行路径，不把收到时已有的改动算成本轮成果。

## 结论和证据

[原论文 v2 第 5、6 节及表 6–8](https://arxiv.org/html/2409.11661v2) 将 S 定义为 DeiT III 预训练的 ViT-S/16，输入 448×448，约 22.7M 参数。表 8 的 S 行为三个独立模型分别评测后的均值，lightbox / sunlamp 为 **0.069 / 0.097**。带 † 的 0.064 / 0.088 对应热图集成。没有找到可核验的作者 SPNv3 完整训练仓库，以下用原论文确定约束，用相关开源实现补全细节。

**当前没有 S 的实测分数。** 已有 `zznet_baseline` 使用 B 骨干，且历史 UDP 和 CAE 路径有差异。它的结果无法证明 S 达标。论文未公开的超参数、增强时序和选权规则都需要服务器实验验证。

## 1. 骨干与解码头

- 新增 [configs/zznet-S-baseline.yaml](configs/zznet-S-baseline.yaml)。沿用 `src/nets/build.py` 的 `build_spnv2` 工厂。实际执行的是 `ViTPoseBackbone → ViTPoseHead → LossHeatmapMSE`，没有 BiFPN、分割、直接姿态回归、检测器、ODR 或多头融合。去掉头部输入通道的 768 兜底值，直接读骨干输出。加入总参和解码细节日志。
- [timm 的 DeiT III 定义](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/deit.py) 与 [Meta 原实现](https://github.com/facebookresearch/deit/blob/main/models_v2.py) 支持小型骨干的选择。`src/nets/backbones/vitpose.py` 检查 16×16 patch、384 维、12 层、每层 6 头、MLP 1536、LayerScale、GELU、末端 LN 与独立 CLS。CLS 参与注意力，恢复空间特征前去掉。预训练位置表只有 196 个 patch，前向时用 timm 插值至 28×28。没有把 448 当成预训练尺寸。
- 训练固定使用 [IN‑22K 预训练再 IN‑1K 微调的文件](https://huggingface.co/timm/deit3_small_patch16_224.fb_in22k_ft_in1k/blob/main/model.safetensors)。在读取之前校验 SHA‑256，仅移除分类器 `head.*`，其余严格加载。`requirements.txt` 显式列出 safetensors。单纯用无后缀模型名加 `pretrained=True` 可能拿到不同的预训练来源。评测时先空建结构，再严格加载单个微调权重，不重复下载。
- [ViTPose Small 配置](https://github.com/ViTAE-Transformer/ViTPose/blob/main/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_small_coco_256x192.py) 和 [解码头源码](https://github.com/ViTAE-Transformer/ViTPose/blob/main/mmpose/models/heads/topdown_heatmap_simple_head.py) 支持 k4、stride 2、padding 1、无反卷积偏置、末端 1×1。`src/nets/heads/vitpose.py` 新增 `VITPOSE_INIT=vitpose`，仅将头部三个卷积权重按标准差 0.001 正态初始化，末层偏置置零。原版人体任务的 256 通道、BN 和 ReLU 与 SPNv3 第 6.2 节不同，S 按该节改用 128 通道、逐位置通道 LN 和 GELU，输出线性热图。没有导入人体任务翻转测试。

| 阶段 | 单样本形状（省略 batch） | 参数量推算 |
| --- | --- | ---: |
| DeiT III Small，去分类器 | 3×448×448 → 785×384 → 384×28×28 | 21,674,496 |
| 第一次全通道反卷积及 LN | 128×56×56 | 786,688 |
| 第二次全通道反卷积及 LN | 128×112×112 | 262,400 |
| 1×1 输出 | 11×112×112 | 1,419 |
| 合计 | 单模型 | **22,725,003** |

k2 在相同无偏置配置下为 21,938,571，无法对应表 8 的 22.7M。k4 的推断同时有参数量和开源实现支持。仅靠论文的舍入精度无法区分反卷积偏置相差的 256 个参数，也无法推断初始化方法。

## 2. 训练图像与监督

1. `src/dataset/build.py` 选择原图 RoI 数据集。[SLAB 的 SPEED+ 预处理](https://github.com/tpark94/speedplusbaseline/blob/master/preprocess.py) 从 11 个投影点计算外接框。当前代码直接读关键点列重建该框，取长边构成正方形，测试固定放大 1.2。训练沿用 1–1.5 倍和扩框边长 ±10% 的随机平移。原图边缘仍可反射填充，S 关闭训练标签的 RoI 折返，避免为已经移出裁剪的点制造虚假峰值。可见高斯尾部仍参与监督，完全无交集时目标为零。论文未给精确平移区间和越界处理。
2. `src/train.py → utils/style_pipeline.py → dataset/transforms/build.py`。第一次 Compose 仅转为 uint8 张量。`RANDCONV_FIRST=True` 和 `RANDCONV_MIX=True` 使 [RC_mix](https://openreview.net/pdf?id=BVSM0x3EDK6) 在 CAE、风格化前作用于原始 crop。每张图从 1、3、5、7 中选核，3 入 3 出，正态方差 1/(3k²)，随机权重线性混合后限幅。像素 worker 不会再执行一次旧的共享二维核。随后逐图门控 CAE 和 Ghiasi 风格化，再从表 1 十类操作无放回选五类，最后 ImageNet 归一化。`DEFAULT_FLARE=True` 使用 [Albumentations 1.3.1](https://github.com/albumentations-team/albumentations/blob/1.3.1/albumentations/augmentations/transforms.py) 的光斑默认范围，只限制中心位于 GT 框内。
3. [DeepAugment 脚本](https://github.com/hendrycks/imagenet-r/blob/master/DeepAugment/CAE_distort_imagenet.py) 以 0.05 的概率换一组权重扰动。S 沿用这个概率对进入 CAE 的图逐张重抽，未抽中时复用上一次权重。每张图仍独立抽潜变量操作。[原 CAE 的潜变量分支 8](https://github.com/hendrycks/imagenet-r/blob/master/DeepAugment/CAE_Model/cae_32x32x32_zero_pad_bin.py#L195-L207) 从零核开始，每通道只放一个偏移。旧实现还叠加了中心位置。`src/utils/deepaugment.py` 新增 `SHIFT_ONLY` 并通过 `train.py` 传入，只修正分支 8，保留 6、7 的中心项。原始权重扰动只抽 0–7，不能把它和九种潜变量操作混为一谈。
4. 本项目在线执行 CAE，输入 512，再回到 448。三类额外增强各自的触发概率取 0.5，风格插值 α=0.5，使用仓库的 SPEED+ 平均嵌入和 Painter by Numbers 随机风格统计。SPNv3 没有披露这些概率或全部顺序。保留上游 CAE 分支 5 的全通道翻转，有图像和关键点错位风险，单独用 `noflip` 检验。`batch` 对照只改权重重采样范围。
5. 表 6 在 448 下取 σ=2 热图像素。`HeatmapGenerator` 按连续中心生成高斯，UDP 编码使用像素间隔比 111/447。式 2 的实现是先把每通道的平方误差在空间维求和，再对 11 点和 batch 取均值。没有加可见性掩码或除以 112²。

## 3. 优化与计分

- `solver/build.py` 和 `engine/trainer.py` 已实现全参数 AdamW、LR 0.001、WD 0.0001、batch 32、30 轮、首轮逐步线性 warmup 和随后逐轮 cosine。`FP16=True` 仅开启 AMP，实际为 BF16，无 GradScaler。沿用 β=(0.9,0.999)、ε=1e−4、梯度范数上限 1.0。这些细节及调度粒度没有论文保证。`train.py` 为 S 检查 BF16 与初始化权重，拒绝复用已有新训目录或空续训。
- `config/default.py` 校验新键、S 骨干组合和单模型约束，训练与验证只用 synthetic，禁用 HIL probe、集成和冻结。头初始化由 `VITPOSE_INIT` 选择，默认仍是 PyTorch 初始化，只在主配置里显式改为 `vitpose`。B 线模板与旧实验 YAML 移入 `docs/history/configs/`，只作历史快照；实验目录与已有权重不改。
- `tools/test.py` 对 S 默认选 `model_final.pth.tar`，避免看 HIL 挑轮次，旧版仍默认 best。每个域只写一次。论文说明训练 30 轮，未声明如何选权，固定末轮是本次实验约定。
- `engine/inference.py` 强制 11 个峰值全部参与。`utils/postprocess.py` 做对数热图 DARK 亚像素精修、447/111 逆缩放、仿射还原后用原相机和畸变做 plain EPnP。无置信度筛点、RANSAC、相机拒识或后续迭代优化。对照 [ViTPose 的 UDP 实现](https://github.com/ViTAE-Transformer/ViTPose/blob/main/mmpose/core/evaluation/top_down_eval.py)，项目在模糊后另保留原峰值尺度，可能影响接近截断值的像素。本轮保持仓库 strict 协议，未更换解码器。
- 按式 3–5 及 [SLAB 计分函数](https://github.com/tpark94/spnv2/blob/main/core/utils/metrics.py)，HIL 逐帧独立将小于 0.169° 的角误差、小于 0.002173 的相对平移误差归零。角度转弧度后与相对平移相加，再跨帧平均。synthetic 不套阈值。原始 `heat_eR` 和米制 `heat_eT` 不能直接与表 8 两个分量对比。使用 GT RoI，因此结果不衡量检测器误差。

## 4. 验证边界

新增 `src/tools/zznet_s.py`，主线和十个单因素对照共用同一配置。`report` 核对训练日志、三份独立权重、分域预测与指标文件哈希，复用 `audit_spnv3.summary` 检查样本数、拒识、数值和逐帧计分关系。仅在两个域的三次单模型 pose 均值都达标时报告主指标通过。

`src/tools/check_spnv3.py` 的 S 结构与配方回归覆盖 token 和解码形状、参数量、初始化、公式、反向传播、配置误用及 CAE 偏移核。本轮已在本机运行导入检查和该回归，未启动训练、调试或数据集评测。实际权重加载到 GPU、服务器依赖、显存峰值及 HIL 表现仍待服务器验证。

## 5. 仓库清理边界

- 删除旧架构代码：EfficientDet / EfficientNet / BiFPN / ConvNeXt 骨干，EfficientPose、segmentation、heatmap（EfficientDet 版）头，anchor / CIOU / focal / SPEED / transformation 损失，ODR 适配器与表面标签工具。`nets/build.py`、`engine/inference.py`、`engine/trainer.py`、`dataset/build.py` 及包 `__init__` 同步收窄。
- 保留 `src/dataset/SPEEDPLUSDataset.py`，因为 `ROISPEEDPLUSDataset` 继承它；只移除 segmentation target 和非 ROI 分支。
- `config/default.py` 保留历史配置仍引用的 schema 键（`EFFICIENTDET_PHI`、`USE_GROUPNORM_*`、`ODR` 等），标注为 legacy/no-op，避免历史 YAML 无法合并；但工厂只接受 `vitpose` 骨干和 `vitpose` 热图头。
- `configs/` 只留主线配置、`SPNv3_S_baseline_v1_261213.yaml` 和 `AGENTS.md`。其余 YAML 移到 `docs/history/configs/`，不删除。
- `plan_spnv3.py`、`audit_spnv3.py` 和 `SPNv3_S_baseline_v1_261213.yaml` 作为历史 S 复现工具保留，文档明确它们不是 zznet-S 主线，不能与主线分数混用。
