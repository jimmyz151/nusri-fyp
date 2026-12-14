# zznet_keypoints_v5.1_band2_261206

- 配置：`configs/zznet_keypoints_v5.1_band2_261206.yaml`
- 日期：2026-12-06
- 权重：`checkpoints/zznet_keypoints_v5.1_band2_261206/model_best.pth.tar`（epoch 30）

## 指标（synthetic：全量 11,994）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.78601 | 0.08368 | 0.06251 | 0 |
| sunlamp | 3.67213 | 0.10743 | 0.08193 | 0 |
| synthetic | 0.41594 | 0.01586 | 0.01020 | 0 |

## 结论

- 相对 v5（半径 0）：lightbox −0.00032，sunlamp +0.00184，synthetic −0.00016。真实域一升一降。
- 相对发布版 v4.5：lightbox +0.00112，sunlamp −0.00035，synthetic −0.00042。lightbox 仍高于 0.06139。
- 边界再膨胀 2 像素不并入默认。sunlamp 相对 v5 变差，这一步结项。
