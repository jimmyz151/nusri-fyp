# zznet-S_baseline_v1_keep_261213_seed2025

- 配置：`configs/active/zznet-S-baseline.yaml`，唯一变量 `DATASET.ROI.KEEP_KEYPOINTS True`
- 日期：2026-12-14 23:26 ~ 2026-12-15 04:25
- 权重：`checkpoints/zznet-S_baseline_v1_keep_261213_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子 2025（单 seed 探索）

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.185897 | 0.01915 | 0.07475 | 0.979% (66) | 0 | 6740 |
| sunlamp | 3.977913 | 0.01998 | 0.08941 | 1.290% (36) | 0 | 2791 |
| synthetic | 0.603933 | 0.00414 | 0.01468 | 0.033% (4) | 0 | 11994 |

## 结论

- 同 seed 对照（B0 seed 2025）：lightbox E_q* 3.0934 → 3.1859（+3.0%，变差），sunlamp 4.1879 → 3.9779（−5.0%，变好）；两域方向相反，F30 66 / 36 均略降；E_pose* lightbox 变差（0.07189→0.07475）。
- 方向不明，不作为主对照并入；B3 `noflip_keep` 触发条件未满足，阶段 3 直接关闭（未训练，见 `docs/zznet-knowledge/10_Archive/history/TODO-zznet-S-stage3_261215.md`）。
