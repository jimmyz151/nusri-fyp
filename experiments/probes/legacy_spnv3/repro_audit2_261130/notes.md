# repro_audit2_261130

- 日期：2026-11-30
- 对象/子集：复现审计 2：训练标注裁剪统计（47,966）与 LightBox 全量解码器对照（6,740）。

## 指标

- 训练标注：24.32% 样本至少 1 个 keypoint 越出裁剪；全零通道 15,132/527,626（2.868%）。
- LightBox 当前解码（parab_local）：eR 2.67884°、eT 0.09379 m、final_pose 0.061751。
- Dark/UDP 变体最好 dark_local：eR 2.67360°、final_pose 0.061782；相对当前变化可忽略。
- 解码变体间 final_pose 配对差 ≤0.0025（MMPose scaling），local/interval 差 <0.0003。

## 结论

- 训练标注越界是确定性现象（与全零热图通道一一对应），非随机噪声。
- 当前解码器已达该 LightBox 口径的最佳水平；换 UDP/DARK 细化无实质收益。
- v4.6_mask / v4.7_pos 训练日志仅到启动阶段，无可用指标。
