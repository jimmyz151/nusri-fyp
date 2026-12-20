# zznet-S_baseline_v2_midgeom_g_261220_seed2025

- 配置：`configs/active/zznet-S-midgeom-g.yaml`（MiDGeom-G：learnable multi-depth geometry fusion；12 层直接输出逐层无仿射 LayerNorm 后由 12 个可学习 Softmax 标量融合再进同一 `GeomDirectionHead`；parent = MidGeom-B / `zznet_v2`）
- 日期：2026-12-20 15:21 启动训练，22:01 完成；2026-12-20 22:01–22:21 三域测试
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_g_261220_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子：2025 单模型探索；synthetic 全量 11,994
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,780,547（辅助头 +1,055,544，含 12 个 `depth_logits`）；时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.795985 | 0.01575 | 0.06455 | 0.816% (55) | 0 | 6740 |
| sunlamp | 3.456734 | 0.01792 | 0.07825 | 0.860% (24) | 0 | 2791 |
| synthetic | 0.616181 | 0.00397 | 0.01472 | 0.042% (5) | 0 | 11994 |

## 结论

- 相对 parent MidGeom-B seed 2025（LB 2.7233°/0.06347/F30 52；SL 3.4839°/0.07842/F30 26；SY 0.5851°/F30 4）：LB E_q* +0.073°、E_pose* +0.0011、F30 52→55；SL E_q* −0.027°、E_pose* −0.0002、F30 26→24；SY +0.031°、F30 4→5。两域方向不一致且 LB/SY 退化，未见相对 B 的跨域收益；单 seed 探索，latency missing。
- 融合权重明显向深层集中：`midgeom/weight/block12` 从 0.112（epoch 1）升至约 0.94（末轮），熵 2.46→约 0.37；其余层 <0.014，实际接近深层单点几何监督。相对 v1.9 seed 2025（LB 2.8822°、SL 3.4411°、SY 0.6226°）：LB −0.086°、SL +0.016°、SY −0.006°；F30 LB 52→55；未做配对 bootstrap / 多 seed 确认。
