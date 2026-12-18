# zznet-S_baseline_v1.5_n3a_msfuse_261216_seed2025

- 配置：`configs/active/zznet-S-n3a-msfuse.yaml`；基于 v1.1（`noflip_shift`）+ `MODE research` + `HEATMAP_FUSE msfuse2` + `OUT_INDICES [2, 5, 8]`（28/56/112 三级，深层残差主路径，浅层独立 LayerNorm，Block 12 预训练 final norm，PixelShuffle 上采样）
- 日期：2026-12-16 19:28 训练至 2026-12-17 01:02，2026-12-17 08:07–08:20 测试；权重：`checkpoints/zznet-S_baseline_v1.5_n3a_msfuse_261216_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子 2025（单模型探索）；Params 21,971,467 / FLOPs 46,171,992,064（`cost.json`，时延未实测）

## 指标（全量：synthetic 11,994）

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.121162 | 0.01806 | 0.07253 | 1.009% (68) | 0 | 6740 |
| sunlamp | 3.729590 | 0.02167 | 0.08676 | 1.111% (31) | 0 | 2791 |
| synthetic | 0.604747 | 0.00396 | 0.01452 | 0.025% (3) | 0 | 11994 |

## 结论

- 相对 v1.1 seed 2025（2.8151 / 3.7980 / 0.5787，F30 50/29/3）：lightbox E_q* +0.306°、sunlamp −0.068°、synthetic +0.026°；F30 68/31/3；E_pose* 0.07253 / 0.08676 两域均变差；两域方向不一致且干净合成退化。
- 按预登记否决条件（干净合成 `E_q*`/`fail30` 无改善）**否决关闭**；不补 N3-B/C/D/E，不推进多 seed，不追加消融扫描。
- 单模型（seed 2025）方向结果；结项记录见 `docs/zznet-knowledge/10_Archive/history/TODO-zznet-S-stage4-n3a_261217.md`。
