# zznet_keypoints_v91_hilcf_261209

- 配置：`configs/zznet_keypoints_v9_dinosurf_261208.yaml`
- 日期：2026-12-09
- 权重：`checkpoints/zznet_keypoints_v9_dinosurf_261208/model_final.pth.tar`
- 阶：无训练。归档全部 eR>30°（lightbox 62，sunlamp 38），≤5° 与 5–30° 各种子 2025 抽 100。plain EPnP。重算 eR 与归档的中位差约 3e-5°。
- 三种替换都用了 GT，是离线上界。证据在 `metrics.csv`。

## 指标

易帧半步：lightbox eR 1.478→0.840，final_pose 0.03450→0.01951；sunlamp 2.012→1.178，0.04675→0.02701。
失败帧把窗内点直接换成 GT，只救回 4/62 和 1/38。缺峰替换平均 6.13/6.61 点，eR 到 16.99°/18.50°，仍剩 13/5 张 >30°。
Top-1>8 且 Top-3 内有 ≤8 px 候选的点，失败帧平均 1.69/1.79。GT 选最近候选后 eR 49.46°/44.16°，仍剩 35/19 张。

## 结论

- 两域普通帧的窗内偏差有离线上界。失败帧的大角度不在这个窗口里。
- 失败帧约 6 个点同时没有 8 px 内的候选，11 个身份都有。近候选大约 2 个点，不据此启动重排或单点投票。
