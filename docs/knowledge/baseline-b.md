# baseline_b · ViT-B 历史线（zznet_baseline，原 v4.5）

2026-12-13 起被 zznet-S 主线取代。完整成绩表在 [../history/README-B-line_261213.md](../history/README-B-line_261213.md)，代码审查在 [../history/review-SPNv3-B.md](../history/review-SPNv3-B.md)。本次归并只把记录移到 [experiments/baseline_b/](../../experiments/baseline_b/) 与 [results/tables/baseline_b/](../../results/tables/baseline_b/)，数字未改。

## 为什么仍要读

- B 线是 ViT-B/16 的成熟配方，S 线的增强序列、σ=2、逐样本门控、UDP/DARK 解码都从 B 线继承。
- B 线做过大量单变量对照，结论可以直接复用，避免在 S 线上重复花钱。

## 默认配方与成绩

`zznet_baseline`（仅把 head 激活从 ReLU 换成 GELU），strict spnv3，`model_best`：

| 域 | lightbox | sunlamp | synthetic |
| --- | ---: | ---: | ---: |
| final_pose | 0.06139 | 0.08228 | 0.01062 |

相对 v4 两域 −3.7% / −4.5%，是同配方 seed 波动带内的广谱小幅收益。

## 已关闭的方向

| 方向 | 结论 |
| --- | --- |
| 384 预训练 @448（v4.1） | lightbox 0.07264，负结果 |
| GELU + eps 1e-8 + CAE p=0.05 打包（v4.2） | sunlamp 0.13024，负结果 |
| 仅 eps=1e-8（v4.4） | 无三域表，方向结项 |
| 出界通道 mask（v4.6_mask） | 只有启动日志，无可用指标 |
| 官方 DeepAugment 口径（v4.6_da） | lightbox 0.06616 / 0.06311 对照 0.06139，尾部翻转增多 |
| 上游 float RandConv（v4_rcfloat） | 负结果 |
| SPNv2 UDP / ConvNeXt / SegROI / GTBBox | 结项或废案，见 [legacy-spnv2.md](legacy-spnv2.md) |

单变量对照（`experiments/baseline_b/` 内只留 `metrics.csv`，配置在 `configs/archive/baseline_b/`）：`align_k2`、`align_k4`、`b_k4`、`border0`、`debias`、`jitter02`、`krnj02`、`krnwarp`、`noreflect`、`posaa`、`rcfirst`、`rckernel`、`rcpaper`、`adameps`。这些都没有翻过默认配方，其中 `bias`（−0.037°）与 `eps`（+0.114°）落在 1σ 内。

## 集成

B 线真实域最好成绩来自热图集成，不是单模型：ens2（v4+v5）0.06157 / 0.07648，ens3（v3 三 seed）0.05960 / 0.07876。全部 B 线权重已于 2026-12-14 删除，分数只留表和笔记；S 线复现时把三 seed 集成重跑成诊断项，结论一致（约 −8%）。

## 对 S 线的意义

- B 线参数约 86M，超出方法线 ≤25M 预算；它的分数不能与 S 主表混用。
- B 线的主要遗留问题（lightbox 近 180° 翻转、正确峰存在但 argmax 选到镜像对侧）已转成 S 线的待验证假设，对应 [IDEAS.md](../../IDEAS.md) 的 K1 与 S2。
