# zznet-S_baseline_v1_shift_261213_seed2025

- 配置：`configs/active/zznet-S-baseline.yaml`，唯一变量 `AUGMENT.DEEPAUGMENT.SHIFT_ONLY False`
- 日期：2026-12-14 19:59 ~ 2026-12-15 01:44
- 权重：`checkpoints/zznet-S_baseline_v1_shift_261213_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子 2025（单 seed 探索）

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.961691 | 0.01753 | 0.06922 | 0.816% (55) | 0 | 6740 |
| sunlamp | 3.956801 | 0.02323 | 0.09229 | 1.254% (35) | 0 | 2791 |
| synthetic | 0.603961 | 0.00396 | 0.01450 | 0.042% (5) | 0 | 11994 |

## 结论

- 同 seed 对照（B0 seed 2025）：lightbox E_q* 3.0934 → 2.9617（−4.3%），sunlamp 4.1879 → 3.9568（−5.5%）；F30 69→55、42→35；`>90°` 31→21、20→16；E_pose* 0.07189→0.06922（lightbox 改善），sunlamp 0.09195→0.09229（微升，E_t* 0.01886→0.02323 变差）。
- 方向偏正（旋转与 F30 改善、尾部减少），单模型（seed 2025）探索结果；方法筛选阶段不补种子，是否并入配方留待方法锁定后的多 seed 确认。
