# zznet_keypoints_v7_conv_261207

- 配置：`configs/zznet_keypoints_v7_conv_261207.yaml`
- 日期：2026-12-08
- 权重：`checkpoints/zznet_keypoints_v7_conv_261207/model_best.pth.tar`（epoch 30）

## 指标（synthetic：全量 11,994）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 3.22823 | 0.10067 | 0.07275 | 0 |
| sunlamp | 4.13321 | 0.11949 | 0.09211 | 0 |
| synthetic | 0.43075 | 0.01635 | 0.01057 | 0 |

## 结论

- 相对 v4.5：lightbox +0.01136，sunlamp +0.00983，synthetic −0.00005。两真实域都变差。
- 第 8 层卷积残差不并入默认。层位未搜索，这一插入点结项。
