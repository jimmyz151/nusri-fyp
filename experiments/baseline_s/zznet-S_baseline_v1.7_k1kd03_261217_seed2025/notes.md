# zznet-S_baseline_v1.7_k1kd03_261217_seed2025

- 配置：`configs/active/zznet-S-k1-kd03.yaml`（K1-B，λ=0.3，预登记主实验）；基于 `zznet_v1.1` + `MODE research` + `DISTILL.ENABLE True`
- 日期：2026-12-17（训练至 19:36，测试 20:02–20:22）
- 权重：`checkpoints/zznet-S_baseline_v1.7_k1kd03_261217_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；单模型探索（seed 2025）；synthetic 全量 11,994；Params 22,725,003 / FLOPs 48,070,150,144，时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.009281 | 0.01604 | 0.06856 | 0.905% (61) | 0 | 6740 |
| sunlamp | 3.882431 | 0.02119 | 0.08895 | 1.397% (39) | 0 | 2791 |
| synthetic | 0.568522 | 0.00393 | 0.01386 | 0.025% (3) | 0 | 11994 |

## 结论

- 相对 K0（`zznet_v1.1` seed 2025：2.8151 / 3.7980 / 0.5787°，F30 50/29/3）：lightbox +0.194°、sunlamp +0.084°、synthetic −0.010°；F30 61/39/3，两域 `E_pose*` 与 `E_t*` 变差。
- HIL 相对 K0 两域均退化，干净合成 `E_q*` 微幅改善且 `fail30` 持平；相对 v1.1 三 seed 均值 lightbox +0.067°、sunlamp −0.086°，方向不一致。
- 固定压力集（`diag_s1` / `diag_nearside`）未跑：`missing`；按预登记暂不判关闭或推进，待补压力集与用户确认。证据：`results/tables/baseline_s/zznet-S_baseline_v1.7_k1kd03_261217_seed2025/<domain>/mean_performance.txt`。
