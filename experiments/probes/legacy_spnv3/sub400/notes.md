# sub400

- 日期：2026-11-23
- 对象/子集：SPNv2 v2 原模型，sunlamp_probe400 固定子集（400 张）。

## 指标

| 指标 | heatmap | efficientpose | segmentation | final |
| --- | ---: | ---: | ---: | ---: |
| eR [°] | 17.42 | 18.93 | — | — |
| IoU | — | 0.88601 | 0.85646 | — |
| pose | 0.36358 | 0.38890 | — | 0.36260 |
| reject | 0 | 0 | — | — |

合成域 10% 验证：eR 0.900°、eT 0.048 m、final_pose 0.024。

## 结论

- 400 子集基准行：final_pose 0.36260，供所有微调探针对照。
- 子集比全量 sunlamp（final_pose 0.38552）更容易，只能与同子集比较。
