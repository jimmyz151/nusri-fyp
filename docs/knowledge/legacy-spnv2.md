# legacy_spnv2 · SPNv2 方向（已废案）

2026-11 至 2026-12 初的 SPNv2 分支（EfficientDet / BiFPN / ConvNeXt / UDP / SegROI / GTBBox）。全部结项或废案，只剩经验。记录 [experiments/legacy_spnv2/](../../experiments/legacy_spnv2/)，配置 [configs/archive/legacy_spnv2/](../../configs/archive/legacy_spnv2/)；`results/tables/` 里没有 SPNv2 的逐帧结果，成绩只来自各次笔记。

| 实验 | lightbox | sunlamp | synthetic | 状态 |
| --- | ---: | ---: | ---: | --- |
| SPNv2_baseline_v1 | 0.1528 | 0.2698 | — | 自训 baseline |
| SPNv2 GTBBox v1 | 0.069 | 0.158 | 0.007 | GT 框上界，无检测器，不可部署 |
| SPNv2 UDP v1 | 0.279 | 0.309 | 0.020 | BN 口径不一致，仅留档 |
| SPNv2 UDP v2（261121） | — | — | — | 训练发散，作废 |
| SPNv2 UDP v2（261123） | 0.174 | 0.291 | 0.02 | 干净对照，负结果结项 |
| SPNv2 BiFPNConvNeXt v1 | 0.174 | 0.254 | 0.016 | 骨干替换，不作候选 |
| SPNv2 BiFPNConvNeXt v2 | 0.183 | 0.386 | 0.024 | 负结果 |
| SPNv2 BiFPNConvNeXt v3 | 0.212 | 0.348 | 0.020 | 负结果 |
| SPNv2 SegROI v1 | — | — | — | 废案，无结果 |

## 可复用的教训

- GT 框上界（0.069 / 0.158）说明检测框质量是当时的主要瓶颈，而不是热图精度；这条经验直接支持 S 线固定协议 A（GT RoI）先做方法研究。
- UDP 改写在 BN 口径不一致时会给出完全错误的方向（v1 0.279），任何编码/解码比较都必须同配方。
- EfficientDet 系骨干换到 ConvNeXt 并没有带来收益，继续堆骨干不是有效方向。
- 两阶段（SegROI）没有跑通，说明在 448 紧裁剪上再套分割 ROI 的收益不明确。
