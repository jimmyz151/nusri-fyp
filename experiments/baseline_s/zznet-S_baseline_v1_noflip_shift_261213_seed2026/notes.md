# zznet-S_baseline_v1_noflip_shift_261213_seed2026

- 配置：`configs/active/zznet-S-baseline.yaml`，两个方法变量 `AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP True` + `AUGMENT.DEEPAUGMENT.SHIFT_ONLY False`（当前版本名 `zznet_v1.1`，与 seed 2025 同配方）
- 日期：2026-12-16 10:11–16:05 训练，16:44–16:58 测试；权重：`checkpoints/zznet-S_baseline_v1_noflip_shift_261213_seed2026/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子 2026（补齐 `zznet_v1.1` 三 seed）；Params 22,725,003 / FLOPs 48,070,150,144（`cost.json`，时延未实测）
- 参考：同一 seed 冻结基线 B0 2.9553 / 4.0089 / 0.5963（E_q*，lightbox / sunlamp / synthetic，下同）

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.046216 | 0.01607 | 0.06924 | 0.816% (55) | 0 | 6740 |
| sunlamp | 3.964151 | 0.02050 | 0.08968 | 1.362% (38) | 0 | 2791 |
| synthetic | 0.575728 | 0.00388 | 0.01392 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对同 seed 冻结基线：lightbox E_q* +0.0909°（退化）、sunlamp −0.0447°、synthetic −0.0206°；F30 55/38/4 对 62/39/3。
- 相对第一阶段目标：E_q* 均未达线（3.0462 vs ≤2.80，3.9642 vs ≤3.70）；F30 lightbox 0.816%（≤0.772%）与 sunlamp 1.362%（≤1.147%）未达线。
- 方向：本 seed 两 HIL 域方向不一致（lightbox 退化、sunlamp 略好）；仅作 `zznet_v1.1` 三 seed 确认，不做单 seed 取舍。
