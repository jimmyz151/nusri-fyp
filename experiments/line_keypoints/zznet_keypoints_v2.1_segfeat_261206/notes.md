# zznet_keypoints_v2.1_segfeat_261206

- 配置：`configs/zznet_keypoints_v2.1_segfeat_261206.yaml`
- 日期：2026-12-07
- 权重：`checkpoints/zznet_keypoints_v2.1_segfeat_261206/model_best.pth.tar`（epoch 30）

## 指标（synthetic：全量 11,994；strict spnv3，reject 0）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.80953 | 0.08219 | 0.06264 | 0 |
| sunlamp | 3.77092 | 0.13922 | 0.08759 | 0 |
| synthetic | 0.41612 | 0.01558 | 0.01018 | 0 |

## 结论

- 相对 v2（唯一变量：表面特征零初始化相加）：lightbox +0.00084，sunlamp +0.00366，synthetic −0.00002。
- 相对发布版 v4.5：lightbox +2.0%，sunlamp +6.5%，synthetic −4.1%。两个真实域都变差。
- 负结果。热图头加表面特征不采用，这一步结项。
