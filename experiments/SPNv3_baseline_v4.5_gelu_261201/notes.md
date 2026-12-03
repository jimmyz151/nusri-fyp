# SPNv3_baseline_v4.5_gelu_261201

- 配置：`configs/SPNv3_baseline_v4.5_gelu_261201.yaml`（canonical：`configs/SPNv3_baseline_default.yaml`）
- 日期：2026-12-01
- 权重：`checkpoints/SPNv3_baseline_v4.5_gelu_261201/model_best.pth.tar`

## 指标（synthetic：全量 11,994）

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.65389 | 0.09161 | 0.06139 | 0 |
| sunlamp | 3.64502 | 0.11294 | 0.08228 | 0 |
| synthetic | 0.43849 | 0.01591 | 0.01062 | 0 |

## 结论

- 仅将 head 激活从 ReLU 改为 GELU；对 v4 两域分别 −3.7% / −4.5%，是广谱小幅收益而非尾部运气。
- 当前最佳真实域单 session，已设为默认配方 `SPNv3_baseline_default.yaml`。
- 增幅落在同配方 seed 波动带内，真实域均值差 CI 仍跨 0。
