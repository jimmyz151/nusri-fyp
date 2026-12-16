# zznet-S_baseline_v1_noflip_shift_261213_seed2027

- 配置：`configs/active/zznet-S-baseline.yaml`，两个方法变量 `AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP True` + `AUGMENT.DEEPAUGMENT.SHIFT_ONLY False`（当前版本名 `zznet_v1.1`，与 seed 2025 同配方）
- 日期：2026-12-16 10:11–16:05 训练，16:44–16:59 测试；权重：`checkpoints/zznet-S_baseline_v1_noflip_shift_261213_seed2027/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ 标准解算；种子 2027（补齐 `zznet_v1.1` 三 seed）；Params 22,725,003 / FLOPs 48,070,150,144（`cost.json`，时延未实测）
- 参考：同一 seed 冻结基线 B0 3.2151 / 3.9881 / 0.5985（E_q*，lightbox / sunlamp / synthetic，下同）

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.965599 | 0.01585 | 0.06761 | 0.890% (60) | 0 | 6740 |
| sunlamp | 4.141673 | 0.02238 | 0.09466 | 1.290% (36) | 0 | 2791 |
| synthetic | 0.578002 | 0.00388 | 0.01397 | 0.033% (4) | 0 | 11994 |

## 结论

- 相对同 seed 冻结基线：lightbox E_q* −0.2495°、sunlamp +0.1536°（退化）、synthetic −0.0205°；F30 60/36/4 对 64/39/3。
- 相对第一阶段目标：E_q* 均未达线（2.9656 vs ≤2.80，4.1417 vs ≤3.70）；F30 lightbox 0.890%（≤0.772%）与 sunlamp 1.290%（≤1.147%）未达线。
- 方向：本 seed 两 HIL 域方向不一致（lightbox 改善、sunlamp 退化）；仅作 `zznet_v1.1` 三 seed 确认，不做单 seed 取舍。
