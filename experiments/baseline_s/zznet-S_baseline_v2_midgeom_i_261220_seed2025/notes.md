# zznet-S_baseline_v2_midgeom_i_261220_seed2025

- 配置：`configs/active/zznet-S-midgeom-i.yaml`（MiDGeom-I：与 H 完全相同的 12 个独立投影模块、初始化、拼接与几何辅助头，全部输入来自 Block 12 直接输出、在辅助头内复用；parent = MidGeom-B / `zznet_v2`）
- 日期：2026-12-20 23:35:56 启动训练，2026-12-21 06:29:03 完成；2026-12-21 06:36–06:51 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_i_261220_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2025 单模型探索；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991（辅助头 +1,202,988，含 12 投影 147,456）；训练峰值显存 13,684 MiB（reserved 24,348）；训练耗时约 6h53m；时延 `missing`

## 指标
| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.890730 | 0.01674 | 0.06719 | 0.846% (57) | 0 | 6740 |
| sunlamp | 3.612852 | 0.01764 | 0.08070 | 0.860% (24) | 0 | 2791 |
| synthetic | 0.605350 | 0.00400 | 0.01457 | 0.033% (4) | 0 | 11994 |

## 结论

- 作为 H 的最深层同容量对照：三域 E_q* 均高于 H（LB +0.151°、SL +0.352°、SY +0.009°），E_pose* 两域更高，LB/SL `fail30` 更多（57/24 vs 50/19）；不支持“仅加深同一层投影即可取得同等收益”。
- 相对 parent MidGeom-B seed 2025（LB 2.7233°/F30 52；SL 3.4839°/F30 26；SY 0.5851°/F30 4）：LB +0.167°、SL +0.129°、SY +0.020°，E_pose* 两域均更差，F30 LB/SL 更多；相对 F/G 也无两域共同优势。
- 单 seed 探索；方向状态 `null/negative`，不自动关闭。
