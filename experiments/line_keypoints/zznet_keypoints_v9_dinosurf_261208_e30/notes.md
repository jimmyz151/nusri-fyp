# zznet_keypoints_v9_dinosurf_261208_e30

- 配置：`configs/zznet_keypoints_v9_dinosurf_261208.yaml`
- 日期：2026-12-08
- 权重：`checkpoints/zznet_keypoints_v9_dinosurf_261208/model_final.pth.tar`（第 30 轮）
- 协议：strict spnv3。synthetic 是全量 `synthetic/labels/validation.csv`（11994，375 batch）

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.63616 | 0.08721 | 0.06035 | 0 |
| sunlamp | 3.55837 | 0.12069 | 0.08152 | 0 |
| synthetic | 0.39179 | 0.01489 | 0.00965 | 0 |

## 结论

- 相对 v4.5：lightbox −0.00104，sunlamp −0.00076，synthetic −0.00097。
- 相对 dinouni 第 30 轮：lightbox −0.00093，sunlamp −0.00263，synthetic −0.00008。这是同轮对照。
- 第 29 轮没有验证。验证分数最优是第 25 轮，权重已被覆盖。不用真实域在第 29 与第 30 轮之间挑选。这一臂不结项。
