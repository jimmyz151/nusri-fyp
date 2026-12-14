# zznet_keypoints_v9_hmap_261208

- 配置：`configs/zznet_keypoints_v9_hmap_261208.yaml`
- 日期：2026-12-09
- 权重：`checkpoints/zznet_keypoints_v9_hmap_261208/model_final.pth.tar`（第 30 轮）
- 协议：strict spnv3。synthetic 是全量 `synthetic/labels/validation.csv`（11994，375 batch）

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 5.37595 | 0.20318 | 0.12585 | 0 |
| sunlamp | 5.70993 | 0.14425 | 0.12310 | 0 |
| synthetic | 0.55467 | 0.01857 | 0.01330 | 0 |

## 结论

- 相对 v4.5：lightbox +0.06446，sunlamp +0.04082，synthetic +0.00268。三个域都差于发布版。
- 与 surf 只差一致性关闭。surf 第 30 轮是 0.11284 / 0.11471 / 0.01315。
- 骨干学习率 1e-4 与 surf 相同。这一臂是对照，不并入默认。
