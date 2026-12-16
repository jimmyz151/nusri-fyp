# zznet_probe_consist_uniform_run2_261215

- 配置：`configs/active/zznet-S-consist-uniform.yaml`；C1 对照（`SAMPLE uniform`，`SURFACE_BALANCED False`）；GPU 0，seed 2025。
- 日期：2026-12-15；1 epoch pilot（`TRAIN.END_EPOCH 1`）；权重 `checkpoints/zznet_probe_consist_uniform_run2_261215/model_final.pth.tar`。
- 证据：`logs/zznet_probe_consist_uniform_run2_261215/train_20261215_21_07_56/train_rank0.log`。

## pilot 结果（1 epoch）

- 损失有限：`hmap 10.8`，`loss_cons 0.043848`，`consist_ratio 4.03e-4`；`cons_feat_cos 0.95615`；特征范数 A/B `26.006 / 25.927`。
- 采样覆盖：空样本 `0%`；有效面均值 `2.643`；有效 token `173.37`；每批采样 token `63.98`；每面有效/采样均值见日志（采样近均匀）。
- 梯度（共享骨干末 block，epoch1 batch5；单 epoch 下 early=late）：范数比 `0.06099`，方向余弦 `0.1786`；两项均有限且梯度回传。
- 关闭 `CONSISTENCY.ENABLE` 时模型参数、state_dict、推理输出和训练损失与冻结基线完全一致；推理成本仍 22,725,003 / 48,070,150,144 FLOPs。

## 结论

- pilot 通过：损失有限、梯度回传到共享骨干、`R_g > 1e-2` 且梯度方向余弦为正，不需要先改损失尺度；按原配方进入 30 轮正式训练。
