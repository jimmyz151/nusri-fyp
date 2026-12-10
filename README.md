# 基于分割和热图的航天器位姿估计网络

本项目以 SPEED+ 为 benchmark，用分割与热图做航天器位姿估计，目标是提升跨域位姿估计结果的精度。实现以 SPNv3 为基础进行改造。当前发布版本：**baseline**。

`final_pose = eR_HIL [rad] + eT_norm_HIL [-]`，越小越好。下表是 strict spnv3、`model_best`。

| 域 | final_pose |
| --- | ---: |
| synthetic | 0.01062 |
| lightbox | 0.06139 |
| sunlamp | 0.08228 |

- 配置：`configs/SPNv3_baseline_default.yaml`
- 模型：ViT-B/16（DeiT III 224 @448）+ ViTPose 解码头，448×448 keypoint RoI，112×112 热图

## 环境

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
cd /opt/data/private/speNet
$PY -c "import torch, yacs, cv2, albumentations; print(torch.__version__, torch.cuda.is_available())"
```

虚拟环境是 `/opt/data/private/venvs/zz_fyp`，用 `--system-site-packages` 创建。依赖见 `requirements.txt`。SPEED+ 在仓库外的 `/opt/data/private/SPEED+`。

## 训练

命令行覆盖 `EXP_NAME`。单卡使用 `CUDA_VISIBLE_DEVICES=0`。`DIST.MULTIPROCESSING_DISTRIBUTED` 在代码里默认 `False`。

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl \
  $PY src/train.py --cfg configs/SPNv3_baseline_default.yaml \
  EXP_NAME <your_exp> AUTO_RESUME False VERBOSE True
```

多卡必须同时加上 `DIST.MULTIPROCESSING_DISTRIBUTED True`。只写 `CUDA_VISIBLE_DEVICES=0,1` 时仍是单进程。续训保持原来的 `EXP_NAME` 和卡数，并去掉 `AUTO_RESUME False`。

训练标量写在 `results/tensorboard/<EXP>/`。

```bash
env -u LD_LIBRARY_PATH tensorboard --logdir results/tensorboard \
  --port 6006 --bind_all --reload_interval 5
```

## 测试

划分文件用 `labels/` 路径。

```bash
# lightbox
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  $PY src/tools/test.py --cfg configs/SPNv3_baseline_default.yaml \
  EXP_NAME <your_exp> VERBOSE True \
  TEST.TEST_CSV lightbox/labels/lightbox.csv

# sunlamp
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  $PY src/tools/test.py --cfg configs/SPNv3_baseline_default.yaml \
  EXP_NAME <your_exp> VERBOSE True \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv

# synthetic validation
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  $PY src/tools/test.py --cfg configs/SPNv3_baseline_default.yaml \
  EXP_NAME <your_exp> VERBOSE True \
  TEST.TEST_CSV synthetic/labels/validation.csv
```

`TEST.MODEL_FILE` 缺省为该实验的 `model_best.pth.tar`。

## 目录

```
configs/        实验配置。SPNv3_baseline_default.yaml 是模板
src/            模型、数据、训练和测试
experiments/    每次运行的 config.yaml、metrics.csv、notes.md
```

`checkpoints/`、`logs/`、`results/` 不入库。

## 实验

真实域看 `final_pose`。synthetic 列是全量独立测试的 `final_pose`；SPNv2 行的 synthetic 来自各次笔记，部分是训练期 10% 验证。探针记录在 `experiments/probes/`，不并入下表。

| 实验 | lightbox | sunlamp | synthetic | 状态 |
| --- | ---: | ---: | ---: | --- |
| `official_offline` | 0.1415 | 0.2267 | 0.0267 | 官方离线权重参照 |
| `SPNv2_baseline_v1` | 0.1528 | 0.2698 | — | SPNv2 自训 baseline |
| SPNv2 GTBBox v1 | 0.069 | 0.158 | 0.007 | GT 框上界，无检测器 |
| SPNv2 UDP v1 | 0.279 | 0.309 | 0.020 | BN 口径不一致，仅留档 |
| SPNv2 UDP v2（261121） | — | — | — | 训练发散，作废 |
| SPNv2 UDP v2（261123） | 0.174 | 0.291 | 0.02 | UDP 干净对照，负结果结项 |
| SPNv2 BiFPNConvNeXt v1 | 0.174 | 0.254 | 0.016 | 骨干替换，不作为候选 |
| SPNv2 BiFPNConvNeXt v2 | 0.183 | 0.386 | 0.024 | 负结果 |
| SPNv2 BiFPNConvNeXt v3 | 0.212 | 0.348 | 0.020 | 负结果 |
| SPNv2 SegROI v1 | — | — | — | 废案，无结果 |
| SPNv3 v1 | 0.12890 | 0.13919 | 0.01398 | ViT 单阶段 baseline |
| SPNv3 v2 | 0.12011 | 0.14052 | — | keypoint RoI 重训 |
| SPNv3 v3 | 0.06175 | 0.08483 | 0.01137 | sigma=2 + 逐样本增强门控 |
| SPNv3 v3 seed2026 | 0.06863 | 0.08626 | 0.01156 | ens3 成员 |
| SPNv3 v3 seed2027 | 0.06716 | 0.08700 | 0.01150 | ens3 成员 |
| SPNv3 v4 | 0.06374 | 0.08614 | — | ens2 成员 |
| SPNv3 v4.1 | 0.07264 | 0.08549 | 0.01012 | 384 预训练，负结果 |
| SPNv3 v4.2 | 0.05954 | 0.13024 | 0.01153 | 打包改动，负结果 |
| SPNv3 v4.3_N | missing | missing | missing | 未开训 |
| SPNv3 v4.4 | missing | missing | missing | 仅 eps=1e-8，无三域表，负结果结项 |
| **SPNv3 baseline（默认）** | **0.06139** | **0.08228** | **0.01062** | **当前最佳单 session** |
| SPNv3 v5 | 0.06944 | 0.08243 | 0.01020 | ens2 成员 |
| SPNv3 ens2（v4+v5） | 0.06157 | 0.07648 | 0.00992 | 2-session 热图集成 |
| SPNv3 ens3（v3 三 seed） | 0.05960 | 0.07876 | 0.01026 | 3-session 热图集成 |

### 结论

- **baseline 是当前默认配方**（原 v4.5，`SPNv3_baseline`）：相对 v4，lightbox −3.7%、sunlamp −4.5%，是广谱小幅收益而非尾部运气；当前最好的真实域单 session。
- **真实域全局最好结果仍是集成**：ens2 `0.06157 / 0.07648`，ens3 `0.05960 / 0.07876`。2 个 session 已拿到大部分集成收益。成员权重已删除，分数留在上表和对应笔记。
- **以下方向为负结果，不并入默认**：v4.1（384 预训练 @448）、v4.2（GELU + eps 1e-8 + CAE p=0.05 打包）、v4.4（仅 eps=1e-8；无三域表）、v4.6_mask（出界通道 mask；训练日志只到启动，无可用指标）、v4.6_da（官方 DeepAugment 口径）、v4_rcfloat（上游 float RandConv）。
- **v4.6_da 没有实验目录和权重**。lightbox 数字只出现在 `configs/SPNv3_baseline_default.yaml` 注释：seed 2025 epoch 30 为 0.06616，seed 2026 epoch 28 为 0.06311，对照 baseline 的 0.06139。sunlamp 与 synthetic 为 missing。
- **SPNv2 的 UDP、ConvNeXt、SegROI 方向均已结项/废案**。SPNv2 结果仅作历史记录。
- **主要剩余问题**：lightbox 近 180° 翻转集中在 heatmap 到 2D keypoint 这一步，正确峰存在，argmax 选到镜像对侧峰。与弱光强相关，因果性尚未验证，事后选峰不可修复。

## 分支

| 分支 | 用途 |
| --- | --- |
| `main` | 发布版本。实验分支从 main 拉出，再合回 main |
| `ViT` | ViT backbone |
| `ConvNeXt` | ConvNeXt backbone |
| `seg_train` | 分割训练 |
| `seg_keypoint` | 分割与关键点联合训练 |
