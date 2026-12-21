# zznet-S_baseline_v2_midgeom_h_261220_seed2025

- 配置：`configs/active/zznet-S-midgeom-h.yaml`（MiDGeom-H：12 层直接输出逐层独立无仿射 LayerNorm + 1×1 Conv 384→32(bias=False) + GELU，通道拼接为 384 后直入原 44 通道 `GeomDirectionHead`；parent = MidGeom-B / `zznet_v2`）
- 日期：2026-12-20 23:35:56 启动训练，2026-12-21 06:36:14 完成；2026-12-21 06:36–06:51 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_h_261220_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2025 单模型探索；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991（辅助头 +1,202,988，含 12 投影 147,456）；训练峰值显存 13,832 MiB（reserved 24,400）；训练耗时约 7h00m；时延 `missing`

## 指标
| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.739549 | 0.01530 | 0.06312 | 0.742% (50) | 0 | 6740 |
| sunlamp | 3.261023 | 0.01791 | 0.07482 | 0.681% (19) | 0 | 2791 |
| synthetic | 0.596417 | 0.00393 | 0.01434 | 0.042% (5) | 0 | 11994 |

## 结论

- 相对同容量最深对照 I（LB 2.8907°/F30 57；SL 3.6129°/F30 24；SY 0.6054°/F30 4）：H 三域 E_q* 均更低（LB −0.151°、SL −0.352°、SY −0.009°），E_pose* 两域更低，LB/SL `fail30` 更少；多深度输入优于最深层同容量输入。
- 相对 parent MidGeom-B seed 2025（LB 2.7233°/0.06347/F30 52；SL 3.4839°/0.07842/F30 26；SY 0.5851°/F30 4）：SL E_q* −0.223°、F30 26→19、E_pose* −0.0036；LB E_q* +0.016° 但 E_pose* −0.0004、F30 52→50；SY +0.011°、F30 4→5。相对 F/G：SL 两域均明显更好，LB E_q* 略差于 F（+0.039°）但 E_pose*/F30 更好，优于 G。
- 本记录为 seed 2025。H 已补齐 seed 2026/2027：三 seed 均值 LB 2.759° / SL 3.299° / SY 0.600°；相对 B 三 seed，SL 三 seed 均改善，LB 仅 2026 改善。未做 paired bootstrap，不自动锁定。
