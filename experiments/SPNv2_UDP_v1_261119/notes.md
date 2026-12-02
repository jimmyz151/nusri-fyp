# SPNv2_UDP_v1_261119

- 配置：`configs/SPNv2_UDP_v1_261119.yaml`
- 日期：2026-11-19
- 权重：`checkpoints/SPNv2_UDP_v1_261119/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 12.61 | 0.332 | 0.279 | 12 |
| sunlamp | 15.17 | 0.329 | 0.309 | 0 |
| synthetic | 0.652 | 0.048 | 0.020 | — |

## 结论

- 真实域相对 baseline 全面变差（lightbox 0.153→0.279，sunlamp 0.270→0.309），但该 run 为 `DIST.SYNCBN=False`，与 baseline 的 BN 统计口径不一致。
- 非干净单变量对比，不能据此判定 UDP 无效；干净对照由 `SPNv2_UDP_v2_261123` 完成，本实验仅留档。
