# zznet_keypoints_v9_dinosurf_261208

- 配置：`configs/zznet_keypoints_v9_dinosurf_261208.yaml`
- 日期：2026-12-08
- 权重：`checkpoints/zznet_keypoints_v9_dinosurf_261208/model_best.pth.tar`（epoch 29 写出）
- 协议：strict spnv3。synthetic 是全量 `synthetic/labels/validation.csv`（11994，375 batch）

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.59421 | 0.08341 | 0.05902 | 0 |
| sunlamp | 3.59932 | 0.12307 | 0.08254 | 0 |
| synthetic | 0.39585 | 0.01494 | 0.00974 | 0 |

## 结论

- 相对 v4.5：lightbox −0.00237，sunlamp +0.00026，synthetic −0.00088。
- 上表是第 29 轮，相对 dinouni 第 30 轮轮次不同。同轮对照在 `_e30`。
- 第 29 轮没有验证。验证分数最优是第 25 轮，权重已被覆盖。这一臂不结项。
