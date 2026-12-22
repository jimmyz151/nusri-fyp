# zznet-S_baseline_v3_dense_p_261222_seed2025
- 配置：`configs/active/zznet-S-dense-p.yaml`（dense P：DeiT III ViT-S/16 + 257 通道表面碎片头，F=64，`MODE=dense` / `TEST.POSE_PROTOCOL=dense_pnp` 求解器扩展；历史 spnv3 主表不变）
- 日期：2026-12-22 01:38:17 启动训练，08:49:05 完成（约 7h11m）；08:49–09:18 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v3_dense_p_261222_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI ×1.2、448、单模型单次前向、无 TTA/ensemble）+ `dense_pnp` 扩展（top-1 稠密对应，EPnP RANSAC 256 iters + LM ≤10 iters）；种子：2025 单模型探索
- 成本：Params 22,756,737（backbone 21,674,496 + dense head 1,082,241）；FLOPs 48,860,121,088；网络前向 batch1 延迟 4.269 ms median / 4.373 ms P95（RTX 5090，`cost.json`）；端到端延迟/训练峰值显存/训练 FLOPs：`missing`
- 训练：标签构造均值约 26–40 ms/sample（raycast 10–16 ms/sample）；valid pixel ratio 约 93.4%、空前景样本比 0.44%、空有效样本 0；验证切片 10% `eR` ep05 12.33° → ep25 4.70° → ep30 4.27°
- 资产：NeuS `mesh20000.obj` SHA-256 `8d4b46c7…`、资产 SHA-256 `51b038a4…`；网格重建数据来源与许可未核实，存在潜在信息泄漏风险，不宣称纯合成几何监督
- 指标（均值按有效样本条件均值；fail30 为全样本 N 中原始角误差 >30° 比例；完整分母见 `dense_solver.json`）：

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 7.721033 | 0.03519 | 0.16994 | 4.228% (285) | 18 | 6740 |
| sunlamp | 10.731197 | 0.04368 | 0.23098 | 6.091% (170) | 14 | 2791 |
| synthetic | 4.695770 | 0.02986 | 0.11181 | 2.726% (327) | 71 | 11994 |

- 覆盖/失败：coverage 0.99733 / 0.99498 / 0.99408；full failure（reject 或 raw >30°）0.04496 / 0.06593 / 0.03318；raw `E_q` P95 25.96° / 35.42° / 15.45°，P99 85.39° / 135.55° / 81.98°，worst5% mean 62.11° / 84.51° / 51.03°；reject 主因 insufficient_correspondences（15/14/61）
- 求解统计：候选均值约 1014/1013/1010（多数触顶 1024），内点均值 514/474/626，LM 接受 5760/2339/10105；求解耗时均值 decode 37.6/37.7/38.1 ms、PnP 13.6/15.9/7.6 ms、refine 1.1/1.0/1.2 ms（CPU 逐样本统计，非端到端基准延迟）
- 结论：`negative`（单 seed 探索，不宣称显著、不正式关闭）。相对同 seed H（`E_q*` 2.7395° / 3.2610° / 0.5964°、fail30 50/19/5）：三域均显著退化（LB +4.98°、SL +7.47°、SY +4.10°），`E_pose*`/fail30/coverage 均更差；仅为 P 的基础前端与自研求解基线，不能作为有效方法候选。
- 归因边界：同时改变了监督形式、输出表示与求解器，不能把总差值归因于单一组件；网格与关键点表面距离最大 6.85 mm，不足以解释 4–11° 误差，具体失败机制（局部坐标回归/碎片判别/候选质量）待离线逐样本分析，未做任何追加实验。
