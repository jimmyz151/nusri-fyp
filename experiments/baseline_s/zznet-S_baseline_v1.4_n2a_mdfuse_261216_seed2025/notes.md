# zznet-S_baseline_v1.4_n2a_mdfuse_261216_seed2025

- 配置：`configs/active/zznet-S-n2a-mdfuse.yaml`；基于 v1.1（`noflip_shift`）+ `MODE research` + `HEATMAP_FUSE mdfuse` + `OUT_INDICES [3, 7]`（Block 4/8→112/56，α=0 标量残差）
- 日期：2026-12-16 17:35–23:23 训练，23:28–23:42 测试；权重：`checkpoints/zznet-S_baseline_v1.4_n2a_mdfuse_261216_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子 2025（单模型探索）；Params 22,823,309 / FLOPs 48,224,290,816（`cost.json`，时延未实测）

## 指标（全量：synthetic 11,994）

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.960827 | 0.01543 | 0.06711 | 0.831% (56) | 0 | 6740 |
| sunlamp | 3.997765 | 0.02074 | 0.09051 | 1.290% (36) | 0 | 2791 |
| synthetic | 0.593995 | 0.00398 | 0.01434 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对 v1.1 seed 2025（2.8151 / 3.7980 / 0.5787，F30 50/29/3）：三域 E_q* 均变差（+0.146 / +0.200 / +0.015°），F30 56/36/4 均变差，E_pose* 0.06711 / 0.09051 均变差；无任何域改善。
- 按预登记否决条件（干净合成 `E_q*`/`fail30` 无改善）**否决关闭**，不补 N2-C/N2-D，不推进多 seed；固定压力集未跑（干净合成与两域已明确退化）。
- 单模型（seed 2025）方向结果；理由记录见 `docs/zznet-knowledge/00_Index/current-state.md` 与 `docs/zznet-knowledge/10_Archive/history/TODO-zznet-S-stage4-structure_261216.md`。
