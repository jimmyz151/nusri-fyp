# zznet-S_baseline_v2_midgeom_d_261220_seed2025

- 配置：`configs/active/zznet-S-midgeom-d.yaml`（MiDGeom-D：viewpoint-aligned 方向 + 原 Gaussian-modulated MSE；Block 10 44 通道训练专用辅助头；parent = MidGeom-B / `zznet_v2`）
- 日期：2026-12-20 01:33 启动训练（训练中）
- 权重：`checkpoints/zznet-S_baseline_v2_midgeom_d_261220_seed2025/model_final.pth.tar`（待生成）
- 协议：A（GT RoI）+ 标准解算；种子：2025 单模型探索；30 epochs，从头加载 DeiT III 预训练权重
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,780,535（辅助头 +1,055,532）；时延 `missing`

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | missing | missing | missing | missing | missing | missing |
| sunlamp | missing | missing | missing | missing | missing | missing |
| synthetic | missing | missing | missing | missing | missing | missing |

## 结论

- 状态：训练中（GPU 1，seed 2025），尚无测试结果；viewpoint 几何与模型验证见 `results/diagnostics/midgeom_v2_verify/summary.json`（22/22 通过）。
- 设计：`d_i = Q R_object_to_camera u_i`，`Q v = e_z`，`v = c/||c||`，`c = R_object_to_camera P_center + t`；仅方向参考系变化，网络结构与推理不变。
