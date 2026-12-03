# SPNv3_baseline_v3_261128_ens3

- 配置：`configs/SPNv3_baseline_v3_261128_ens3.yaml`
- 日期：2026-11-28
- 权重：`checkpoints/SPNv3_baseline_v3_261128{,_seed2026,_seed2027}/model_best.pth.tar`（3 成员）

## 指标（synthetic：全量 11,994）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.58973 | 0.08905 | 0.05960 | 0 |
| sunlamp | 3.34626 | 0.12594 | 0.07876 | 0 |
| synthetic | 0.41537 | 0.01591 | 0.01026 | 0 |

## 结论

- 3-session 热图平均（seed 2021/2026/2027）：final_pose 0.01026 / 0.05960 / 0.07876。
- 相对单 session 均值：lightbox −9.6%、sunlamp −8.4%、synthetic −11.9%。
- 已完成；未并入默认（默认仍为 v4.5）。
