# SPNv2_BiFPNConvNeXt_v1_261119

- 配置：`configs/SPNv2_BiFPNConvNeXt_v1_261119_s1.yaml`
- 日期：2026-11-19
- 权重：`checkpoints/SPNv2_BiFPNConvNeXt_v1_261119/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 7.97 | 0.222 | 0.174 | 4 |
| sunlamp | 12.07 | 0.278 | 0.254 | 4 |
| synthetic | 0.698 | — | 0.016 | — |

## 结论

- ConvNeXt-T + BiFPN（heat + seg 双头，stage-1 全帧单阶段）：lightbox final_pose 0.174 vs baseline 0.153，sunlamp 0.254 vs 0.270。
- 骨干替换未带来整体收益（仅 sunlamp 略好），不作为候选。
