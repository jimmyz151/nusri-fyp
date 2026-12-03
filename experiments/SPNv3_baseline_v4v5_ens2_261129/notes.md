# SPNv3_baseline_v4v5_ens2_261129

- 配置：`configs/SPNv3_baseline_v4v5_ens2_261129.yaml`
- 日期：2026-11-29
- 权重：`checkpoints/SPNv3_baseline_{v4_261128,v5_261129}/model_best.pth.tar`（2 成员）

## 指标（synthetic：全量 11,994）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.68670 | 0.09033 | 0.06157 | 0 |
| sunlamp | 3.34610 | 0.10926 | 0.07648 | 0 |
| synthetic | 0.40315 | 0.01549 | 0.00992 | 0 |

## 结论

- 2-session 热图平均（v4 + v5）：final_pose 0.00992 / 0.06157 / 0.07648。
- 相对 v4：lightbox −3.4%、sunlamp −11.2%；相对 v5：lightbox −11.3%、sunlamp −7.2%。
- 与 ens3 互有胜负，已完成；未并入默认。
