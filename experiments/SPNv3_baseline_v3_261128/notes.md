# SPNv3_baseline_v3_261128

- 配置：`configs/SPNv3_baseline_v3_261128.yaml`
- 日期：2026-11-27
- 权重：`checkpoints/SPNv3_baseline_v3_261128/model_best.pth.tar`

## 指标（synthetic：全量 11,994）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.67884 | 0.09379 | 0.06175 | 0 |
| sunlamp | 3.67318 | 0.12508 | 0.08483 | 0 |
| synthetic | 0.46558 | 0.01725 | 0.01137 | 0 |

## 结论

- SPNv3 主 session（seed 2021）：final_pose 0.01137 / 0.06175 / 0.08483。
- 相对 v2 提升 lightbox −48.6%、sunlamp −39.6%，来自 sigma=2 + 逐样本增强 + RoI 一致的组合。
- 作为基线保留并用于 ens3；单 session 未并入默认（默认采用 v4.5）。
