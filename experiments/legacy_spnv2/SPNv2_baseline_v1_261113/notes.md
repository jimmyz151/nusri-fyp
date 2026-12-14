# SPNv2_baseline_v1_261113

- 配置：`configs/baseline.yaml`
- 日期：2026-11-13
- 权重：`checkpoints/SPNv2_baseline_v1_261113/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 6.92 | 0.202 | 0.153 | 2 |
| sunlamp | 12.97 | 0.250 | 0.270 | 1 |
| synthetic | 0.830 | 0.046 | 0.023 | — |

## 结论

- 建立 SPNv2 全帧基线：lightbox / sunlamp final_pose 0.153 / 0.270，作为后续实验的对照基准。
- 合成域数值来自训练期 10% 验证（约 1,199 张）的 best epoch，不是独立全量测试。
