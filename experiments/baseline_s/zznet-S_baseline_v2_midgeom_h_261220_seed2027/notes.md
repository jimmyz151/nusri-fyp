# zznet-S_baseline_v2_midgeom_h_261220_seed2027

- 配置：`configs/active/zznet-S-midgeom-h.yaml`（MiDGeom-H：12 层独立投影拼接；parent = MidGeom-B / `zznet_v2`）；命令行覆盖 `EXP_NAME` / `SEED 2027`
- 日期：2026-12-21 08:08:34 启动训练，14:53:13 完成；2026-12-21 14:54–15:06 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_h_261220_seed2027/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2027；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991；训练峰值显存 14,202 MiB（reserved 22,378）；训练耗时约 6h45m；时延 `missing`

## 指标
| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.815186 | 0.01594 | 0.06508 | 0.816% (55) | 0 | 6740 |
| sunlamp | 3.260794 | 0.01732 | 0.07423 | 0.752% (21) | 0 | 2791 |
| synthetic | 0.607742 | 0.00406 | 0.01467 | 0.050% (6) | 0 | 11994 |

## 结论

- 相对同 seed MidGeom-B（LB 2.7693°/0.06562/F30 47；SL 3.3138°/0.07565/F30 23；SY 0.6073°/F30 5）：LB E_q* +0.046°、E_pose* −0.0005、F30 47→55；SL E_q* −0.053°、E_pose* −0.0014、F30 23→21；SY +0.0004°、F30 5→6。
- 三 seed 汇总见 `current-state.md`；未做 paired bootstrap，不自动锁定。
