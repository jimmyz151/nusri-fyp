# zznet-S_baseline_v2_midgeom_c_261220_seed2025

- 配置：`configs/active/zznet-S-midgeom-c.yaml`（MiDGeom-C：camera 方向 + spatially weighted direction loss；Block 10 44 通道训练专用辅助头；parent = MidGeom-B / `zznet_v2`）
- 日期：2026-12-20 01:33 启动训练，07:57 完成；2026-12-20 三域测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_c_261220_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2025 单模型探索；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,780,535（辅助头 +1,055,532）；时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.861750 | 0.01797 | 0.06791 | 0.831% (56) | 0 | 6740 |
| sunlamp | 3.377318 | 0.01937 | 0.07832 | 0.752% (21) | 0 | 2791 |
| synthetic | 0.604256 | 0.00392 | 0.01447 | 0.025% (3) | 0 | 11994 |

## 结论

- 相对 parent MidGeom-B seed 2025（LB 2.7233°/0.06347/F30 52；SL 3.4839°/0.07842/F30 26；SY 0.5851°/F30 4）：LB E_q* +0.139° 且 F30 52→56 退化；SL E_q* −0.107° 但 E_pose* 0.07832 vs 0.07842 基本持平、F30 26→21；SY +0.019° 退化。两域方向不一致，单 seed 探索，不宣称跨域收益；latency missing。
- 相对 v1.9 seed 2025（LB 2.8822°、SL 3.4411°、SY 0.6226°）：LB −0.020°、SL −0.064°、SY −0.018°，但 F30 LB 52→56；未做配对 bootstrap / 多 seed 确认。
