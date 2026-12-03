# SPNv3_baseline_v3_261128_seed2026

- 配置：`configs/SPNv3_baseline_v3_261128.yaml`（SEED 2026）
- 日期：2026-11-28
- 权重：`checkpoints/SPNv3_baseline_v3_261128_seed2026/model_best.pth.tar`

## 指标（synthetic：全量 11,994）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.94715 | 0.10584 | 0.06863 | 0 |
| sunlamp | 3.74100 | 0.12313 | 0.08626 | 0 |
| synthetic | 0.47439 | 0.01754 | 0.01156 | 0 |

## 结论

- v3 配方 + seed 2026 + 逐图增强设种：final_pose 0.01156 / 0.06863 / 0.08626。
- 相对 seed 2021：lightbox +11.1%、sunlamp +1.7%，属正常 seed 波动。
- 作为 ens3 成员，未单独并入默认。
