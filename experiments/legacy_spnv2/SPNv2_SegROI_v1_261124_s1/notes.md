# SPNv2_SegROI_v1_261124_s1

- 配置：`configs/SPNv2_SegROI_v1_261124_s1.yaml`
- 日期：2026-11-24
- 权重：无（`checkpoints/SPNv2_SegROI_v1_261124_s1/` 为空）

## 指标

无有效结果（lightbox / sunlamp / synthetic 均为 —）。

## 结论

- 废案：2026-11-24 启动后仅跑到第一个 epoch 的 LR 输出，无 checkpoint、无测试结果。
- 该方向不补跑、不纳入汇总；配置依赖已废弃的 `seg_driven_ROI` 分支 `TEST.ROI` 代码。
