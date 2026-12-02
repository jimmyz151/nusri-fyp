# nusri-fyp / SPEED+ 航天器位姿估计

基于 SPNv2 / SPNv3 的单阶段航天器位姿估计实现。当前发布版本：**v4.5**。

## 当前版本

- 默认配置：`configs/SPNv3_baseline_default.yaml`
- 模型：ViT-B/16（DeiT III 224 @448）+ ViTPose 解码头，448×448 keypoint RoI，112×112 热图
- strict spnv3 指标（`model_best`，全峰值 + UDP + plain EPnP，不筛点、不拒识）：

| 域 | final_pose |
| --- | ---: |
| synthetic | 0.01062 |
| lightbox | 0.06139 |
| sunlamp | 0.08228 |

训练 / 测试的完整流程见 `docs/SOP.md`。

## 环境与快速开始

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
cd /opt/data/private/speNet

# 训练（必须覆盖 EXP_NAME）
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl \
  $PY src/train.py --cfg configs/SPNv3_baseline_default.yaml \
  EXP_NAME <your_exp> AUTO_RESUME False VERBOSE True

# 测试
CUDA_VISIBLE_DEVICES=0 $PY src/tools/test.py \
  --cfg configs/SPNv3_baseline_default.yaml \
  EXP_NAME <your_exp> VERBOSE True \
  TEST.TEST_CSV lightbox/labels/lightbox.csv
```

SPEED+ 数据集位于仓库外 `/opt/data/private/SPEED+`。依赖安装、断点续训、逐 epoch 权重、TensorBoard / probe 用法见 `docs/SOP.md`。

## 分支模型

| 分支 | 用途 |
| --- | --- |
| `main` | 发布分支，只接受 `dev` 合入 |
| `dev` | 集成分支，汇总各实验分支 |
| `ViT` | ViT backbone 相关实验 |
| `ConvNeXt` | ConvNeXt backbone 相关实验 |
| `seg_train` | 分割训练实验 |
| `seg_keypoint` | 分割 + 关键点联合实验 |

## 实验结果

strict spnv3 真实域指标为 `final_pose`（`eR_HIL [rad] + eT_norm_HIL`，越小越好）；synthetic 为全量独立测试的 `final_pose`。

| 实验 | lightbox | sunlamp | synthetic | 状态 |
| --- | ---: | ---: | ---: | --- |
| `official_offline` | 0.1415 | 0.2267 | 0.0267 | 官方离线权重参照 |
| `SPNv2_baseline_v1` | 0.1528 | 0.2698 | — | SPNv2 自训 baseline |
| SPNv3 v1 | 0.12890 | 0.13919 | 0.01398 | ViT 单阶段 baseline |
| SPNv3 v2 | 0.12011 | 0.14052 | — | keypoint RoI 重训 |
| SPNv3 v3 | 0.06175 | 0.08483 | 0.01137 | sigma=2 + 逐样本增强门控 |
| SPNv3 v4 | 0.06374 | 0.08614 | — | ens2 成员 |
| **SPNv3 v4.5（默认）** | **0.06139** | **0.08228** | **0.01062** | **当前最佳单 session** |
| SPNv3 v5 | 0.06944 | 0.08243 | 0.01020 | ens2 成员 |
| SPNv3 ens2（v4+v5） | 0.06157 | 0.07648 | 0.00992 | 2-session 热图集成 |
| SPNv3 ens3（v3 三 seed） | 0.05960 | 0.07876 | 0.01026 | 3-session 热图集成 |

## 结论

- **v4.5 是当前默认配方**：相对 v4，lightbox −3.7%、sunlamp −4.5%，是广谱小幅收益而非尾部运气；当前最好的真实域单 session。
- **真实域全局最好结果仍是集成**：ens2 `0.06157 / 0.07648`，ens3 `0.05960 / 0.07876`；2 个 session 已拿到大部分集成收益。
- **以下方向为负结果，不并入默认**：v4.1（384 预训练 @448）、v4.2（GELU + eps 1e-8 + CAE p=0.05 打包）、v4.4（仅 eps=1e-8）、v4.6_mask（出界通道 mask）、v4.6_da（官方 DeepAugment 口径）、v4_rcfloat（上游 float RandConv）。
- **SPNv2 的 UDP、ConvNeXt、SegROI 方向均已结项/废案**；SPNv2 结果仅作历史记录。
- **主要剩余问题**：lightbox 近 180° 翻转集中在 heatmap → 2D keypoint 环节，表现为“正确峰存在但 argmax 选到镜像对侧峰”；与弱光强相关，但因果性尚未验证，事后选峰不可修复。

## 实验记录规范

每次实验在 `experiments/<EXP_NAME>/` 下保留三件套：

- `config.yaml`：训练配置快照
- `metrics.csv`：各域核心指标
- `notes.md`：≤20 行，只记录配置、三域指标与 1–3 条结论

`notes.md` 模板：

```markdown
# <EXP_NAME>

- 配置：`configs/<cfg>.yaml`
- 日期：YYYY-MM-DD
- 权重：`checkpoints/<EXP>/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | ... | ... | ... | ... |
| sunlamp | ... | ... | ... | ... |
| synthetic | ... | ... | ... | ... |

## 结论

- 收益/退化幅度、是否结项、是否并入默认。
```

大型产物（checkpoints、logs、results、probe CSV、可视化）不入库，按实验名存放在仓库外或忽略目录中。
