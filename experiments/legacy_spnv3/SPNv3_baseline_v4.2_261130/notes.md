# SPNv3_baseline_v4.2_261130

- 配置：`configs/SPNv3_baseline_v4.2_261130.yaml`
- 日期：2026-11-30
- 权重：`checkpoints/SPNv3_baseline_v4.2_261130/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.59835 | 0.08520 | 0.05954 | 0 |
| sunlamp | 5.94883 | 0.15554 | 0.13024 | 0 |
| synthetic | 0.47077 | 0.01770 | 0.01153 | 0 |

## 结论

- 打包改动：head 激活 GELU + AdamW eps 1e-8 + DeepAugment 逐图 p=0.05 重采样。
- 相对 v4：lightbox −6.6%、sunlamp +51.2%，sunlamp 严重退化，整体混合且不可单独归因。
- 按打包负结果结项归档，未并入默认（仅 GELU 后续在 baseline 单独验证）。
