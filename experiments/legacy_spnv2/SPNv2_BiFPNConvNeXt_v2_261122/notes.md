# SPNv2_BiFPNConvNeXt_v2_261122

- 配置：`configs/SPNv2_BiFPNConvNeXt_v2_261122.yaml`
- 日期：2026-11-22
- 权重：`checkpoints/SPNv2_BiFPNConvNeXt_v2_261122/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 8.57 | 0.214 | 0.183 | 7 |
| sunlamp | 18.61 | 0.420 | 0.386 | 9 |
| synthetic | 0.900 | 0.048 | 0.024 | — |

## 结论

- ConvNeXt-T + LN→GN 颈部（三头）：lightbox final_pose 0.183、sunlamp 0.386，均劣于 baseline（0.153 / 0.270）。
- sunlamp 退化明显（eR 18.61° vs 12.97°），未作为候选；相关探针已归档到 `probes/`。
