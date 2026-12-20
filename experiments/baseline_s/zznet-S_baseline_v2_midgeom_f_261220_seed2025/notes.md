# zznet-S_baseline_v2_midgeom_f_261220_seed2025

- 配置：`configs/active/zznet-S-midgeom-f.yaml`（MiDGeom-F：balanced multi-depth geometric supervision；12 个 Block 直接输出共享同一 `GeomDirectionHead`，batch 内均衡深度采样；parent = MidGeom-B / `zznet_v2`）
- 日期：2026-12-20 15:21 启动训练，21:50 完成；2026-12-20 22:01–22:21 三域测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_f_261220_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2025 单模型探索；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,780,535（辅助头 +1,055,532）；时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.700535 | 0.01739 | 0.06453 | 0.816% (55) | 0 | 6740 |
| sunlamp | 3.508483 | 0.01780 | 0.07903 | 1.147% (32) | 0 | 2791 |
| synthetic | 0.611726 | 0.00411 | 0.01478 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对 parent MidGeom-B seed 2025（LB 2.7233°/0.06347/F30 52；SL 3.4839°/0.07842/F30 26；SY 0.5851°/F30 4）：LB E_q* −0.023° 但 E_t* +0.00145、E_pose* +0.0011、F30 52→55；SL E_q* +0.025°、E_pose* +0.0006、F30 26→32；SY +0.027°。未见相对 B 的跨域收益，SL 更差；单 seed 探索，latency missing。
- 相对 v1.9 seed 2025（LB 2.8822°、SL 3.4411°、SY 0.6226°、F30 52/23/4）：LB −0.182°、SL +0.067°、SY −0.011°；F30 LB 52→55、SL 23→32；未做配对 bootstrap / 多 seed 确认。
