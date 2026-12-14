# zznet_probe_gap_p123_261211

- 日期：2026-12-11
- 权重：`checkpoints/zznet_baseline_align_k2_261211/model_best.pth.tar`，未改
- 数字：`experiments/probes/zznet_probe_gap_p123_261211/metrics.csv`
- 重解 lightbox / sunlamp 旋转 2.65729° / 4.29697°，与 `results/tables/zznet_baseline_align_k2_261211/` 的表一致

## P1 原图鬼影

鬼影是 1920×1200 上的 reflect-101：先在原图像素折，再乘测试仿射，只计落进 448 crop、且离真值超过 1 px 的点。argmax 用整数峰映射到 crop 像素。

- lightbox：有鬼影的通道 0.0719；argmax 更靠近鬼影 0.0023（有鬼影的通道里 0.0319）。样本比例 0.0214，这些样本旋转 10.30°，其余 2.490°。均值被抬高 0.167°。再要求至少近 4 px 才算赢，抬高仍是 0.161°。
- 中位旋转 1.244°，中位点误差 3.63 crop 像素。最差 5% 的样本占误差和的 0.438，其中鬼影样本只有 0.095。
- 去掉鬼影样本后仍是 2.490°，离 SPNv3-B 的 2.183° 还差 0.307°。鬼影不是那 0.47° 的大部分。

## P2 出框

测试 ×1.2 正方形伸出 1920×1200 的比例：synthetic 0.3022，lightbox 0.2972，sunlamp 0.2859。两域差 1.1 个百分点。

出框样本上，反射正方形和 KRN 取整夹紧的点距：lightbox 38.13 px，sunlamp 40.51 px（448 crop）。框内只有 0.57 px。

## P3 DARK

同一热图，模糊边界改成 0。lightbox 旋转 2.65701°，差 −0.00027°。结项，不作为测试期变量。

## 顺序

- E2a 不提前。E2 放到 E4 后面。E1 留在原位。
