# zznet-S_baseline_v1_attw_261215_seed2025

- 配置：`configs/active/zznet-S-attw.yaml`；唯一方法变量 `MODE research` + `MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT 3.0`（附件点 8–10 权重 3.0，其余 1.0，按权重均值归一化）
- 日期：2026-12-15 09:28–14:41 训练，14:44–14:52 测试；权重：`checkpoints/zznet-S_baseline_v1_attw_261215_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子 2025（单模型探索）；Params 22,725,003 / FLOPs 48,070,150,144（`cost.json`，时延未实测）
- 参考：同 seed B0 3.0934 / 4.1879 / 0.6083（E_q*，LB/SL/SY）；v1.1（`noflip_shift`）2.8151 / 3.7980 / 0.5787

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.619161 | 0.02107 | 0.08424 | 1.142% (77) | 0 | 6740 |
| sunlamp | 4.368303 | 0.02436 | 0.10061 | 1.397% (39) | 0 | 2791 |
| synthetic | 0.687201 | 0.00448 | 0.01647 | 0.050% (6) | 0 | 11994 |

## 结论

- 相对 B0 seed 2025：lightbox E_q* +0.526°（+17.0%）、sunlamp +0.180°（+4.3%）、synthetic +0.079°（+13.0%），三域均退化；F30 77/39/6 vs B0 69/42/3。
- 附件点无净收益：lightbox/sunlamp 附件 DARK 均值 8.19/10.11 px，仍差于 v1.1 的 6.90/9.20 px；3.0 强权重还压低机身点有效权重（按权重均值归一化后机身约 0.65×），与原“附件优先”假设一起被 S1 复核（报告 §9）撤回。
- 负结果，方向关闭：`attw` 3.0 与 `attw12` 1.2 均不并入当前版本 `zznet_v1.1`；本记录仅作强权重参照。
