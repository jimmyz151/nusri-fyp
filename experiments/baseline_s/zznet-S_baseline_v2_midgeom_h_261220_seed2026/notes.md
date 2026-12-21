# zznet-S_baseline_v2_midgeom_h_261220_seed2026

- 配置：`configs/active/zznet-S-midgeom-h.yaml`（MiDGeom-H：12 层独立投影拼接；parent = MidGeom-B / `zznet_v2`）；命令行覆盖 `EXP_NAME` / `SEED 2026`
- 日期：2026-12-21 08:08:34 启动训练，14:44:53 完成；2026-12-21 14:54–15:06 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_h_261220_seed2026/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2026；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991；训练峰值显存 11,880 MiB（reserved 23,858）；训练耗时约 6h36m；时延 `missing`

## 指标
| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.722867 | 0.02085 | 0.06837 | 0.727% (49) | 0 | 6740 |
| sunlamp | 3.376127 | 0.01624 | 0.07517 | 0.860% (24) | 0 | 2791 |
| synthetic | 0.594957 | 0.00406 | 0.01445 | 0.025% (3) | 0 | 11994 |

## 结论

- 相对同 seed MidGeom-B（LB 2.7407°/0.06407/F30 45；SL 3.4128°/0.07994/F30 25；SY 0.5984°/F30 4）：LB E_q* −0.018° 但 E_t* +0.00461、E_pose* +0.0043、F30 45→49；SL E_q* −0.037°、E_t* −0.00414、E_pose* −0.0048、F30 25→24；SY −0.003°、F30 4→3。
- 三 seed 汇总见 `current-state.md`；未做 paired bootstrap，不自动锁定。
