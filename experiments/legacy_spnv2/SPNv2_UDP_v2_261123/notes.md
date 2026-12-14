# SPNv2_UDP_v2_261123

- 配置：`configs/SPNv2_UDP_v2_261123.yaml`
- 日期：2026-11-23
- 权重：`checkpoints/SPNv2_UDP_v2_261123/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 7.92 | 0.206 | 0.174 | 4 |
| sunlamp | 14.28 | 0.323 | 0.291 | 1 |
| synthetic | 0.60 | 0.05 | 0.02 | — |

## 结论

- UDP 干净单变量对照（仅 `DATASET.UDP=True`，BN 口径一致）：lightbox final_pose 0.174 vs baseline 0.153（+14.1%），sunlamp 0.291 vs 0.270（+7.9%），eR 同步变差。
- UDP 无收益、单变量差异为负；UDP 方向结项为负结果，不再作为候选。
