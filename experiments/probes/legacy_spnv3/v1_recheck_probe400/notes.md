# v1_recheck_probe400

- 日期：2026-11-23
- 对象/子集：v1 stage-1（SPNv2_BiFPNConvNeXt_v1_261119），sunlamp_probe400 固定子集（400 张）。

## 指标

| 指标 | heatmap | efficientpose | segmentation | final |
| --- | ---: | ---: | ---: | ---: |
| eR [°] | 10.87 | — | — | — |
| IoU | — | — | 0.85473 | — |
| pose | 0.22675 | — | — | 0.22675 |
| reject | 0 | — | — | — |

v1 只有 heatmap + segmentation 两头，无 efficientpose，故无 effi 指标。

## 结论

- 同一 400 子集上 v1 stage-1 为 0.22675，v2 原模型为 0.36260；v1 好 37.5%。
- v2 退化不是子集口径造成，主要来自上游 ConvNeXt 特征/训练配方的整体差异，而非输出 LN 或 GN neck。
