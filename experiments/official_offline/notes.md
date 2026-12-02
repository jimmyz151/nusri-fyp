# official_offline

- 配置：`configs/official_phi3_bn.yaml`
- 日期：2026-11-12
- 权重：`checkpoints/pretrained/spnv2_efficientnetb3_fullconfig_offline.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 6.44194 | 0.17375 | 0.14148 | 3 |
| sunlamp | 10.87148 | 0.23864 | 0.22673 | 4 |
| synthetic | 0.98681 | 0.04228 | 0.02665 | 0 |

## 结论

- 官方 SPNv2 权重离线评测：两真实域 final_pose 为 0.14148 / 0.22673，明显弱于自训 SPNv3。
- synthetic 为全量 11,994 张独立测试（final_pose 0.0267），其余自训实验为训练期 10% 验证，口径不同，不可直接比较。
- eR/eT 取 heatmap 头，final_pose 为多头择优结果；仅作参照，未并入默认。
