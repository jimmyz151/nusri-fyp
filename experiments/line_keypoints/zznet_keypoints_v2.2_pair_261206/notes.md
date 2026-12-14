# zznet_keypoints_v2.2_pair_261206

- 配置：`configs/zznet_keypoints_v2.2_pair_261206.yaml`
- 日期：2026-12-07
- 权重：`checkpoints/zznet_keypoints_v2.2_pair_261206/model_best.pth.tar`（epoch 30）

## 指标（synthetic：全量 11,994；strict spnv3，reject 0）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.84437 | 0.09112 | 0.06450 | 0 |
| sunlamp | 3.60982 | 0.11879 | 0.08259 | 0 |
| synthetic | 0.41613 | 0.01577 | 0.01018 | 0 |

## 结论

- 相对 v2（唯一变量：关键点对表面特征交叉注意力）：lightbox +0.00270，sunlamp −0.00134，synthetic −0.00002。
- 相对发布版 v4.5：lightbox +5.1%，sunlamp +0.4%，synthetic −4.1%。sunlamp 接近，lightbox 明显变差。
- 负结果。pair 融合不采用，这一步结项。
