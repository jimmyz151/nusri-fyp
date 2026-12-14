# zznet_keypoints_v9_surf_261208

- 配置：`configs/zznet_keypoints_v9_surf_261208.yaml`
- 日期：2026-12-09
- 权重：`checkpoints/zznet_keypoints_v9_surf_261208/model_final.pth.tar`（第 30 轮）
- 协议：strict spnv3。synthetic 是全量 `synthetic/labels/validation.csv`（11994，375 batch）

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 4.87435 | 0.17400 | 0.11284 | 0 |
| sunlamp | 5.03038 | 0.16004 | 0.11471 | 0 |
| synthetic | 0.55542 | 0.01806 | 0.01315 | 0 |

## 结论

- 相对 v4.5：lightbox +0.05145，sunlamp +0.03243，synthetic +0.00253。三个域都差于发布版。
- 相对 hmap 第 30 轮（唯一变量：一致性打开）：lightbox −0.01301，sunlamp −0.00839，synthetic −0.00015。sunlamp 平移从 0.14425 升到 0.16004。
- 与 dinosurf 只差骨干学习率 1e-4。dinosurf 第 30 轮是 0.06035 / 0.08152 / 0.00965。低骨干学习率不采用。一致性不因这次结项。
