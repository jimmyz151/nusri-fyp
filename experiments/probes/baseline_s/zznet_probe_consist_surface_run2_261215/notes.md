# zznet_probe_consist_surface_run2_261215

- 配置：`configs/active/zznet-S-consist-surface.yaml`；C2 主方法（`SAMPLE surface`，`SURFACE_BALANCED True`）；GPU 1，seed 2025。
- 日期：2026-12-15；1 epoch pilot（`TRAIN.END_EPOCH 1`）；权重 `checkpoints/zznet_probe_consist_surface_run2_261215/model_final.pth.tar`。
- 证据：`logs/zznet_probe_consist_surface_run2_261215/train_20261215_21_09_46/train_rank0.log`。

## pilot 结果（1 epoch）

- 损失有限：`hmap 10.8`，`loss_cons 0.047697`，`consist_ratio 4.39e-4`；`cons_feat_cos 0.95355`；特征范数 A/B `26.239 / 26.166`。
- 采样覆盖：空样本 `0%`；有效面均值 `2.643`；有效 token `173.37`；每批采样 token `63.98`；每面采样均值 `13.75 / 11.43 / 9.38 / 9.41 / 10.05 / 9.95`（表面均衡）。
- 梯度（共享骨干末 block，epoch1 batch5；单 epoch 下 early=late）：范数比 `0.05994`，方向余弦 `0.1772`；两项均有限且梯度回传。

## 结论

- pilot 通过：损失有限、梯度回传到共享骨干、`R_g > 1e-2` 且梯度方向余弦为正，不需要先改损失尺度；按原配方进入 30 轮正式训练。
