# zznet_keypoints_v7.1_boundary_261207

- 配置：`configs/zznet_keypoints_v7.1_boundary_261207.yaml`
- 日期：2026-12-08
- 权重：`checkpoints/zznet_keypoints_v7.1_boundary_261207/model_best.pth.tar`（epoch 30）

## 指标（synthetic：全量 11,994）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 3.05841 | 0.10529 | 0.07008 | 0 |
| sunlamp | 4.16117 | 0.11434 | 0.09254 | 0 |
| synthetic | 0.43691 | 0.01643 | 0.01070 | 0 |

## 结论

- 相对 v7：lightbox −0.00267，sunlamp +0.00043，synthetic +0.00013。真实域不是两个都更好。
- 相对 v4.5：lightbox +0.00869，sunlamp +0.01026。差于发布版，也差于 v5 sunlamp 0.08009。
- 在第 8 层卷积分支上加边界监督不并入默认，这一步结项。
