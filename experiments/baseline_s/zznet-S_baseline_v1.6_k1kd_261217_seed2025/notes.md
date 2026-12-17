# zznet-S_baseline_v1.6_k1kd_261217_seed2025

- 配置：`configs/active/zznet-S-k1-kd.yaml`（K1-A，λ=0.1，强度对照）；基于 `zznet_v1.1` + `MODE research` + `DISTILL.ENABLE True`
- 日期：2026-12-17（训练至 19:40，测试 19:57–20:08）
- 权重：`checkpoints/zznet-S_baseline_v1.6_k1kd_261217_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；单模型探索（seed 2025）；synthetic 全量 11,994；Params 22,725,003 / FLOPs 48,070,150,144，时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.090376 | 0.01625 | 0.07019 | 1.009% (68) | 0 | 6740 |
| sunlamp | 4.219605 | 0.02264 | 0.09629 | 1.576% (44) | 0 | 2791 |
| synthetic | 0.566740 | 0.00388 | 0.01377 | 0.025% (3) | 0 | 11994 |

## 结论

- 相对 K0（`zznet_v1.1` seed 2025：2.8151 / 3.7980 / 0.5787°，F30 50/29/3）：lightbox +0.275°、sunlamp +0.422°、synthetic −0.012°；F30 68/44/3，两域 `E_pose*` 与 `E_t*` 变差。
- HIL 两域明显退化，干净合成 `E_q*` 仅微幅改善且 `fail30` 持平；相对 v1.1 三 seed 均值（2.9423 / 3.9679 / 0.5775）lightbox +0.148°、sunlamp +0.252°。
- 固定压力集（`diag_s1` / `diag_nearside`）未跑：`missing`；按预登记暂不判关闭或推进，待补压力集与用户确认。证据：`results/tables/baseline_s/zznet-S_baseline_v1.6_k1kd_261217_seed2025/<domain>/mean_performance.txt`。
