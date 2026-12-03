# SPNv3_baseline_v3_261128_seed2027

- 配置：`configs/SPNv3_baseline_v3_261128.yaml`（SEED 2027）
- 日期：2026-11-28
- 权重：`checkpoints/SPNv3_baseline_v3_261128_seed2027/model_best.pth.tar`

## 指标（synthetic：全量 11,994）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.92684 | 0.09655 | 0.06716 | 0 |
| sunlamp | 3.79880 | 0.12469 | 0.08700 | 0 |
| synthetic | 0.47421 | 0.01714 | 0.01150 | 0 |

## 结论

- v3 配方 + seed 2027 + 逐图增强设种：final_pose 0.01150 / 0.06716 / 0.08700。
- 相对 seed 2021：lightbox +8.8%、sunlamp +2.6%，属正常 seed 波动。
- 作为 ens3 成员，未单独并入默认。
