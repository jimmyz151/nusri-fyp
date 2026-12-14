# SPNv3_baseline_v1_261126

- 配置：`configs/SPNv3_baseline_v1_261126.yaml`
- 日期：2026-11-26
- 权重：`checkpoints/SPNv3_baseline_v1_261126/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 5.22156 | 0.24273 | 0.12890 | 0 |
| sunlamp | 6.21175 | 0.17582 | 0.13919 | 0 |
| synthetic | 0.57726 | 0.01896 | 0.01398 | 0 |

## 结论

- 严格 spnv3 + keypoint RoI：final_pose 0.01398 / 0.12890 / 0.13919。
- 测试框从 mask 改为 keypoint 外接框后，synthetic eR 1.168°→0.577°、final_pose 0.03160→0.01398。
- checkpoint 训练时仍用旧 mask 框；已被 v3 取代，仅作旧权重对照，未并入默认。
