# zznet-S_baseline_v1_noflip_261213_seed2025

- 配置：`configs/active/zznet-S-baseline.yaml`，唯一变量 `AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP True`
- 日期：2026-12-14（训练 17:39–22:44）
- 权重：`checkpoints/zznet-S_baseline_v1_noflip_261213_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子 2025（单 seed 探索）

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.013109 | 0.01641 | 0.06899 | 0.920% (62) | 0 | 6740 |
| sunlamp | 3.819399 | 0.02003 | 0.08669 | 1.039% (29) | 0 | 2791 |
| synthetic | 0.578206 | 0.00386 | 0.01395 | 0.042% (5) | 0 | 11994 |

## 结论

- 同 seed 对照（B0 seed 2025）：lightbox E_q* 3.0934 → 3.0131（−2.6%），sunlamp 4.1879 → 3.8194（−8.8%）；F30 69→62、42→29；E_pose* 0.07189→0.06899、0.09195→0.08669。
- 方向为正，单模型（seed 2025）探索结果；方法筛选阶段不补种子，是否并入配方留待方法锁定后的多 seed 确认。
- 触发率/出界率（第 30 轮训练日志）：CAE latent option 5（全局翻转）被抽中 2653/23828 = 11.1% 的 CAE 调用，但 `SKIP_GLOBAL_FLIP=True` 使其实际全局翻转率 = 0（option 4 随机通道翻转不受影响，2703/23828）；`RoI outside before target encoding` 11693/47936 = 24.4% 的训练帧至少 1 个关键点在裁剪框外，与 B0（11607/47936 = 24.2%）、`shift`/`noflip_shift`（11693/47936）一致，未改变出界分布；`keep` 臂为 0。
