# SPNv3_baseline_v4_261128

- 配置：`configs/SPNv3_baseline_v4_261128.yaml`
- 日期：2026-11-28
- 权重：`checkpoints/SPNv3_baseline_v4_261128/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.76385 | 0.09402 | 0.06374 | 0 |
| sunlamp | 3.77740 | 0.11968 | 0.08614 | 0 |
| synthetic | — | — | — | — |

## 结论

- 独立 session（seed 2025，batch 级 CAE）：lightbox 0.06374、sunlamp 0.08614。
- 相对 v3 为 +3.2% / +1.5%，属同量级；未跑独立 synthetic 全量。
- 作为 ens2 成员；未并入默认。
