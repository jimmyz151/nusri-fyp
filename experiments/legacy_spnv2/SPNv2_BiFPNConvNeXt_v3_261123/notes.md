# SPNv2_BiFPNConvNeXt_v3_261123

- 配置：`configs/SPNv2_BiFPNConvNeXt_v3_261123.yaml`
- 日期：2026-11-23
- 权重：`checkpoints/SPNv2_BiFPNConvNeXt_v3_261123/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 9.78 | 0.250 | 0.212 | 7 |
| sunlamp | 16.48 | 0.415 | 0.348 | 1 |
| synthetic | 0.860 | — | 0.020 | — |

## 结论

- 在 v2 基础上去掉 efficientpose 改双头：lightbox final_pose 0.212、sunlamp 0.348。
- 相对 v2（0.183 / 0.386）lightbox 变差、sunlamp 略好，整体仍显著劣于 baseline，不采纳。
