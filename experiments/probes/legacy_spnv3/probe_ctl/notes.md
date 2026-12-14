# probe_ctl

- 日期：2026-11-23
- 对象/子集：v2 best 冻结 ConvNeXt、仅训练 neck/heads 1 epoch 的对照；sunlamp_probe400（400 张）。

## 指标

| 指标 | heatmap | efficientpose | segmentation | final |
| --- | ---: | ---: | ---: | ---: |
| eR [°] | 17.58 | 19.65 | — | — |
| IoU | — | 0.88433 | 0.85361 | — |
| pose | 0.35776 | 0.40411 | — | 0.36731 |
| reject | 1 | 0 | — | — |

合成域 10% 验证：eR 0.924°、eT 0.051 m、final_pose 0.025。

## 结论

- 相对 v2 原模型（0.36260），额外微调后 final_pose 0.36731，仅差 1.3%，属对照噪声量级。
- 用于解释 probe_noln / probe_bnneck 的差值，不能与全量 sunlamp 横向比较。
