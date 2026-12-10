# SPNv3_baseline_v4.3_N_261130

- 配置：`configs/SPNv3_baseline_v4.3_N_261130.yaml`
- 日期：2026-11-30
- 权重：无。计划中的 arm 名为 `..._n3` / `_n7` / `_n10`，checkpoints 与 logs 均不存在。

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | missing | missing | missing | missing |
| sunlamp | missing | missing | missing | missing |
| synthetic | missing | missing | missing | missing |

## 结论

- RandAugment-N 筛选未开训，没有三域结果，不能判断 N 是否有效。
- 未并入默认。相对当前发布 baseline 的三域差：missing。该方向没有结项结论。
