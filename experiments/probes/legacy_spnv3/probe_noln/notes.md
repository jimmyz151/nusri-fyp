# probe_noln

- 日期：2026-11-23
- 对象/子集：v2 best 冻结 ConvNeXt、移除 4 个输出 LayerNorm、微调 1 epoch；sunlamp_probe400（400 张）。

## 指标

| 指标 | heatmap | efficientpose | segmentation | final |
| --- | ---: | ---: | ---: | ---: |
| eR [°] | 19.40 | 20.23 | — | — |
| IoU | — | 0.88626 | 0.85797 | — |
| pose | 0.41104 | 0.41357 | — | 0.39907 |
| reject | 0 | 0 | — | — |

合成域 10% 验证：eR 0.949°、eT 0.051 m、final_pose 0.026。

## 结论

- 相对 probe_ctl（0.36731），去掉输出 LN 后 final_pose 变差 8.6%。
- 输出 LN 不是 v2 退化的原因，反而略有帮助；根因未定位，ConvNeXt 方向已结项。
