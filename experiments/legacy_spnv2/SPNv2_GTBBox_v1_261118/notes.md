# SPNv2_GTBBox_v1_261118

- 配置：`configs/SPNv2_GTBBox_v1_261118.yaml`
- 日期：2026-11-18
- 权重：`checkpoints/SPNv2_GTBBox_v1_261118/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 3.15 | 0.087 | 0.069 | 1 |
| sunlamp | 7.28 | 0.183 | 0.158 | 0 |
| synthetic | 0.291 | — | 0.007 | — |

## 结论

- GT 框裁剪收益明确：lightbox final_pose 0.153→0.069（-54%），sunlamp 0.270→0.158（-41%），eR 同步大幅下降。
- 属"给定完美检测"的上界口径，无检测器，不代表端到端部署效果；旧裁剪实现已删除，仅保留记录。
