# zznet-S_baseline_v2_midgeom_o_261222_seed2025

- 配置：`configs/active/zznet-S-midgeom-o.yaml`（MiDGeom-O：H 全部前向不变，方向损失换为 `gaussian_target_global` = 0.8 `L_dir` + 0.2 样本内全局方向外积项 `L_global_scaled`；直接对照 H seed 2025）
- 日期：2026-12-22 01:28:19 启动训练，07:41:33 完成；07:41–07:55 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_o_261222_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2025 单模型探索；synthetic 全量 11,994；HIL 已作为开发域（非盲测）
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144 / 训练 Params 23,927,991；训练耗时 6.13 h（平均约 735.6 s/epoch，峰值显存 12,799 MiB，reserved 24,396 MiB）；时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.9917 | 0.01663 | 0.06884 | 0.861% (58) | 0 | 6740 |
| sunlamp | 3.4752 | 0.02084 | 0.08150 | 0.824% (23) | 0 | 2791 |
| synthetic | 0.5916 | 0.00404 | 0.01436 | 0.025% (3) | 0 | 11994 |

- 逐帧配对 vs H seed 2025（同 filename，全样本）：LB E_q 差 +0.252° [bootstrap 95% CI +0.072,+0.444]，fail30 50→58（救回 15 / 新增 23）；SL +0.215° [−0.010,+0.447]，19→23（救回 5 / 新增 9）；SY −0.005° [−0.022,+0.011]，5→3（救回 3 / 新增 1）。
- 相对 H：两真实域 `E_q*`/`E_t*`/`E_pose*`/`fail30` 均退化，仅 synthetic 略好且 fail30 5→3；次比 B seed 2025（LB 2.7233°/SL 3.4839°/SY 0.5851°）无共同收益。
- 结论：**negative**（单 seed 探索，不正式关闭方向）。O 也改变方向总尺度，不能据此断言共同分量机制无效；尺度匹配对照留作后续，未启动。
- 完整决策与归因见 `06_Hypotheses/middle-geometry-supervision.md` §14。
