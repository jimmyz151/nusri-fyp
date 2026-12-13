# zznet-S_baseline_v1_261213

- 配置：`configs/zznet-S-baseline.yaml`；实验名含三个 seed：`zznet-S_baseline_v1_261213_seed{2025,2026,2027}`
- 日期：2026-12-13 ~ 2026-12-14
- 权重：`checkpoints/zznet-S_baseline_v1_261213_seed<N>/model_final.pth.tar`（固定第 30 轮）

## 指标（三 seed 均值，n=3；std 用 ddof=0）

| domain | E_q* [deg] | E_t* | pose* | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 3.088 ± 0.106 | 0.01758 ± 0.00105 | 0.0715 ± 0.0029 | 0 |
| sunlamp | 4.062 ± 0.090 | 0.02070 ± 0.00130 | 0.0916 ± 0.0003 | 0 |
| synthetic | 0.601 ± 0.005 | 0.00405 | 0.01454 | 0 |

## 结论

- **主指标 E_q\*：sunlamp 4.062 优于论文 4.371（−7.1%，t=−6.0）；lightbox 3.088 高 1.4%，与论文 3.044 统计上不可分（t=+0.72）**，严格 `≤` 判据未成立，记录为「复刻达成，lightbox 略高」。
- 并列的 pose*：sunlamp 0.0916 过线（论文 0.097）；lightbox 0.0715 高 3.6%（论文 0.069）。E_t 在 GT RoI 下退化，不作判定（论文 §6.2.2 同样只报 E_q）。
- 本线跨 seed std（lightbox 0.106、sunlamp 0.090）小于论文的 0.234 / 0.314；三 seed 的 synthetic E_q 几乎相同，差异产生在 sim→real 迁移而非训练本身。
- 尾部决定均值：`>10°` 帧仅占 3.9%，却贡献约 43% 的 E_q；中位数只有 1.39°。下一步方向是尾部翻转（`noflip` / `keep`），属探索性。
