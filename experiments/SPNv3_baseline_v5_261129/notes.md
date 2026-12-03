# SPNv3_baseline_v5_261129

- 配置：`configs/SPNv3_baseline_v5_261129.yaml`
- 日期：2026-11-29
- 权重：`checkpoints/SPNv3_baseline_v5_261129/model_best.pth.tar`

## 指标（synthetic：全量 11,994）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 3.06128 | 0.10198 | 0.06944 | 0 |
| sunlamp | 3.68249 | 0.10840 | 0.08243 | 0 |
| synthetic | 0.41543 | 0.01580 | 0.01020 | 0 |

## 结论

- 相对 v3 唯一变量：DeepAugment 由 batch 级改为逐图 CAE 权重扰动。
- 相对 v3：lightbox +12.5%、sunlamp −2.8%、synthetic −10.3%，混合结果，未改善弱光尾部。
- 作为 ens2 成员；逐图扰动未并入默认。
