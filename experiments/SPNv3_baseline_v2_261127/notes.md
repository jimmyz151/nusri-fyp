# SPNv3_baseline_v2_261127

- 配置：`configs/SPNv3_baseline_v2_261127.yaml`
- 日期：2026-11-27
- 权重：`checkpoints/SPNv3_baseline_v2_261127/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 5.14397 | 0.18791 | 0.12011 | 0 |
| sunlamp | 6.24592 | 0.18039 | 0.14052 | 0 |
| synthetic | — | — | — | — |

## 结论

- 唯一变量为训练 RoI 改为 keypoint extent；lightbox 0.12011、sunlamp 0.14052。
- 相对 v1 同权重换 keypoint 框结果：lightbox −6.8%、sunlamp +1.0%，收益有限且混合。
- 仅作 RoI 重训对照；未跑独立 synthetic 全量，已被 v3 取代，未并入默认。
