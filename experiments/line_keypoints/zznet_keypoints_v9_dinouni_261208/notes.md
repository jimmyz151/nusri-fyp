# zznet_keypoints_v9_dinouni_261208

- 配置：`configs/zznet_keypoints_v9_dinouni_261208.yaml`
- 日期：2026-12-08
- 权重：`checkpoints/zznet_keypoints_v9_dinouni_261208/model_best.pth.tar`
- 协议：strict spnv3。synthetic 是全量 `synthetic/labels/validation.csv`（11994，375 batch）

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.69701 | 0.08740 | 0.06128 | 0 |
| sunlamp | 3.70003 | 0.11777 | 0.08415 | 0 |
| synthetic | 0.39652 | 0.01505 | 0.00973 | 0 |

## 结论

- 相对 v4.5：lightbox −0.00011，sunlamp +0.00187，synthetic −0.00089。
- 合成域略好，lightbox 持平，sunlamp 变差。表面采样臂 dinosurf 已测完：lightbox 0.05902，sunlamp 0.08254，synthetic 0.00974。
