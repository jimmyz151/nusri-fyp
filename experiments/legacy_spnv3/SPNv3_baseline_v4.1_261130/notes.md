# SPNv3_baseline_v4.1_261130

- 配置：`configs/SPNv3_baseline_v4.1_261130.yaml`
- 日期：2026-11-30
- 权重：`checkpoints/SPNv3_baseline_v4.1_261130/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 3.24782 | 0.09962 | 0.07264 | 0 |
| sunlamp | 3.83197 | 0.11130 | 0.08549 | 0 |
| synthetic | 0.41272 | 0.01571 | 0.01012 | 0 |

## 结论

- 相对 v4 唯一变量：backbone 预训练分辨率 224 → 384（448 输入）。
- 相对 v4：lightbox +14.0%、sunlamp −0.8%，lightbox 明显退化，384 预训练无收益。
- 该方向结项为负结果，未并入默认。
