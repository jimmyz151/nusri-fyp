# zznet-S_baseline_v1_noflip_shift_261213_seed2025

- 配置：`configs/active/zznet-S-baseline.yaml`，两个方法变量 `AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP True` + `AUGMENT.DEEPAUGMENT.SHIFT_ONLY False`（A1+B1 组合）
- 日期：2026-12-15 08:34–13:43 训练，13:45–13:59 测试；权重：`checkpoints/zznet-S_baseline_v1_noflip_shift_261213_seed2025/model_final.pth.tar`（第 30 轮）；当前版本名 `zznet_v1.1`（v1 + `noflip` + `shift`）
- 协议：A（GT RoI）+ 标准解算；种子 2025（单模型探索）；Params 22,725,003 / FLOPs 48,070,150,144（`cost.json`，时延未实测）
- 参考：同 seed B0 3.0934 / 4.1879（E_q*，下同）、noflip 3.0131 / 3.8194、shift 2.9617 / 3.9568（°）

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.815082 | 0.01527 | 0.06441 | 0.742% (50) | 0 | 6740 |
| sunlamp | 3.797974 | 0.01882 | 0.08511 | 1.039% (29) | 0 | 2791 |
| synthetic | 0.578686 | 0.00389 | 0.01399 | 0.025% (3) | 0 | 11994 |

## 结论

- 相对 B0 seed 2025：lightbox E_q* −9.0%、sunlamp −9.3%、synthetic −4.9%；F30 69→50、42→29；E_pose* 0.07189→0.06441、0.09195→0.08511。两域同时改善，是阶段 3 目前最强单模型对照。
- 相对单项：lightbox 优于 noflip（3.0131→2.8151）和 shift（2.9617→2.8151）；sunlamp 略优于 noflip（3.8194→3.7980），明显优于 shift（3.9568→3.7980）。超额叠加只看 lightbox（优于加性预期 2.8814），sunlamp 实测 3.7980 差于加性预期 3.5883，交互不稳健。
- 相对第一阶段目标：F30 两域均过线（≤0.772% / 1.147%），E_pose* lightbox 过线 0.06441（≤0.065）、sunlamp 0.08511 略高（≤0.085）；E_q* 两项均未达线（2.815 vs 2.80，3.798 vs 3.70）。单模型（seed 2025）方向为正；2026-12-16 已补 seed 2026/2027（见同前缀 `seed2026`、`seed2027` 记录），三 seed 均值 2.9423° / 3.9679°，逐 seed 方向不一致。
