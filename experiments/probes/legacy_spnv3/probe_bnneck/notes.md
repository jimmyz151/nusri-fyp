# probe_bnneck

- 日期：2026-11-23
- 对象/子集：v2 best 冻结 ConvNeXt、BiFPN 的 GroupNorm 改为 BatchNorm、微调 1 epoch；sunlamp_probe400（400 张）。

## 指标

| 指标 | heatmap | efficientpose | segmentation | final |
| --- | ---: | ---: | ---: | ---: |
| eR [°] | 24.65 | 23.81 | — | — |
| IoU | — | 0.87684 | 0.84395 | — |
| pose | 0.54033 | 0.47978 | — | 0.49444 |
| reject | 0 | 0 | — | — |

合成域 10% 验证：eR 1.291°、eT 0.099 m、final_pose 0.040。

## 结论

- 相对 probe_ctl（0.36731），GN→BN 后 final_pose 变差 34.6%，合成域也从 0.025 掉到 0.040。
- 更像整体拟合能力下降，不能据此把 v2 退化归因于 GN neck。
