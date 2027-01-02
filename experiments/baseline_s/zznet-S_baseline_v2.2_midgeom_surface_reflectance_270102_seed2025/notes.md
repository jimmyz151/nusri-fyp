# zznet-S_baseline_v2.2_midgeom_surface_reflectance_270102_seed2025

- 结论：相对直接 parent LayerDecay95-RandConv75 seed 2025，两真实域与 Synthetic 的 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化（LB 2.502141°→2.600192°、fail30 35→46；SL 3.078765°→3.464321°、fail30 19→24；SY 0.584389°→0.592362°、fail30 3→5），状态 `negative`。单 seed；未做配对 bootstrap；不宣称显著、不锁定、不正式关闭。
- 配置：`configs/active/zznet-S-midgeom-surface-reflectance.yaml`（parent + `LOCAL_EXPOSURE.SURFACE_REFLECTANCE True`）。实验目录无 `config.yaml` 快照。
- 日期：2027-01-02 12:19:25 启动（GPU 1），epoch 23 后 15:32:08 中断；15:44:50 AUTO_RESUME，16:39:16 完成；16:39:38–16:48:02 三域全量测试
- 权重：`checkpoints/zznet-S_baseline_v2.2_midgeom_surface_reflectance_270102_seed2025/model_final.pth.tar`（第 30 轮）
- 协议：A（GT RoI）+ strict spnv3；种子：2025 单模型探索；synthetic 全量 11,994；HIL 为开发域
- 成本：推理 Params 22,725,003 / FLOPs 48,070,150,144；训练 Params 23,927,991；latency 3.762 / 3.814 ms（median / P95，`cost.json`）；推理 peak_mem 124.94 MB；训练峰值显存 `missing`；实际训练段墙钟 4h 7m 9s；平均 324.8 ms/batch

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 2.600192 | 0.01596 | 0.06134 | 0.6825% (46) | 0 | 6740 |
| sunlamp | 3.464321 | 0.01693 | 0.07739 | 0.8599% (24) | 0 | 2791 |
| synthetic | 0.592362 | 0.00393 | 0.01426 | 0.0417% (5) | 0 | 11994 |
## 结论

- 相对 parent（LB 2.502141° / 0.01492 / 0.05859 / F30 35；SL 3.078765° / 0.01609 / 0.06982 / F30 19；SY 0.584389° / 0.00392 / 0.01412 / F30 3）：LB `E_q*` +0.098051°、SL +0.385556°、SY +0.007973°；fail30 LB 35→46（救回 16 / 新增 27 / 持续 19）、SL 19→24（7 / 12 / 12）、SY 3→5（0 / 2 / 3）。P95/P99 raw：LB 6.5116/20.0533→6.4286/23.4770，SL 6.3437/15.7929→7.0960/23.3272，SY 1.4373/3.0052→1.4729/3.0212。DARK RMSE：LB 7.334→7.596，SL 9.215→9.988，SY 2.075→2.097。
- 相对 H seed 2025：LB `E_q*` 2.600192° vs 2.739549° 更低、fail30 46 vs 50；SL `E_q*` 3.464321° vs 3.261023° 更高、fail30 24 vs 19。相对 README 第一阶段：LB/SL `E_q*`/`E_pose*`/fail30 点估计达线。进阶 `E_q*` 两域均未达。续训后 epoch 24–25 的 CAE/D2 reflectance 计数与 epoch 1–2 相同；epoch 26–30 与 epoch 3–5 不同。证据：`results/tables/baseline_s/zznet-S_baseline_v2.2_midgeom_surface_reflectance_270102_seed2025/`。
