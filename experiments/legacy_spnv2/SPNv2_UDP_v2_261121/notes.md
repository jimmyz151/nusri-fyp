# SPNv2_UDP_v2_261121

- 配置：`configs/SPNv2_UDP_v2_261121.yaml`
- 日期：2026-11-21
- 权重：`checkpoints/SPNv2_UDP_v2_261121/model_best.pth.tar`（仅早期 best，不可用）

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | — | — | — | — |
| sunlamp | — | — | — | — |
| synthetic | — | — | — | — |

## 结论

- 作废：训练发散（hmap 95 → NaN，2026-11-22 03:06 NCCL collective timeout），无有效结果。
- 发散 run 的中间 best 在 sunlamp 上 final_pose 0.556，仅作失败量级记录，不构成 UDP 结论；已由 `SPNv2_UDP_v2_261123` 重做。
