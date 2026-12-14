# zznet_keypoints_v9.1.1_lora16_261209

- 配置：`configs/zznet_keypoints_v9.1.1_lora16_261209.yaml`
- 日期：2026-12-09
- 权重：`checkpoints/zznet_keypoints_v9.1.1_lora16_261209/model_final.pth.tar`（第 30 轮）
- 协议：strict spnv3。synthetic 是全量 `synthetic/labels/validation.csv`（11994，375 batch）

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 8.21410 | 0.23001 | 0.18167 | 0 |
| sunlamp | 6.93507 | 0.18861 | 0.15254 | 0 |
| synthetic | 0.66039 | 0.02166 | 0.01576 | 0 |

## 结论

- 相对 v4.5：lightbox +0.12028，sunlamp +0.07026，synthetic +0.00514。三个域都差于发布版。
- 相对 dinosurf 第 30 轮（唯一变量：全量微调换成冻结底座 LoRA r16/alpha 16，峰值同为 1e-3）：lightbox +0.12132，sunlamp +0.07102，synthetic +0.00611。
- 这一设置不并入默认。同学习率的 r16 替换结项。
