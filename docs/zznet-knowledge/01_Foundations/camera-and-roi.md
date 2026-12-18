---
id: KB-01-001
title: 相机模型与 GT RoI 裁剪
category: 01_Foundations
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [camera-model, intrinsics, distortion, RoI, affine, crop_resize, SPEED+]
sources:
  - src/utils/roi.py
  - src/dataset/ROISPEEDPLUSDataset.py
  - src/utils/postprocess.py
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
related:
  - 01_Foundations/pose-and-metrics.md
  - 03_Benchmarks/speed-plus.md
  - 04_Diagnostics/alignment.md
evidence_level: summary
---

# 相机模型与 GT RoI 裁剪

## 1. 相机模型

- SPEED+ 相机内参、畸变来自 `speedplusv2/camera.json`（`K` 与 `[k1,k2,p1,p2,k3]`）；原图 1920×1200，网络输入统一 448×448。
- 3D 关键点来自 Tango 模型 `src/utils/models/tangoPoints.mat`（11 个点）；投影使用 OpenCV `cv2.projectPoints`（见 `src/utils/postprocess.py:project_keypoints`）与 `Rotation` 向量化。
- Pose 参数顺序在生产代码中需遵循 CSV/JSON 约定：`[qvec(4), tvec(3)]`；quaternion 在 `src/utils/metrics.py` 按 `[qvec, qcos]` 标量最后处理，在 `src/utils/postprocess.py` 转换为 scipy `xyzw` 时需重排（详见代码）。
- 单位：平移为 metre；投影为 original-image pixel；角度报告 degree，内部 HIL rotation 项用 radian。

## 2. GT RoI（Protocol A）

1. 取 11 个 GT 关键点的外接框 `[x1, y1, x2, y2]`（原图像素）。
2. `square_expand_box`：以框中心为中心，边长取 `max(width, height) * VAL_K`（test `VAL_K=1.2`）；`MIN_SIDE=1` 防止退化。
3. `crop_resize`：用单次 `cv2.warpAffine` 将方框重采样为 448×448；默认 `CROP_BORDER='reflect101'`，超出原图边界用 reflect-101 填充（不裁剪、不填零）。
4. 仿射参数 `(sx, sy, ox, oy)` 定义为 `original = crop_pixel / (sx, sy) + (ox, oy)`；`points_to_crop` 返回 normalized `[0,1]` crop 坐标。
5. 训练时 `K_MIN=1.0`、`K_MAX=1.5`、`CENTER_JITTER=0.1`（1–1.5× 随机缩放 + 中心 ±10% jitter）；测试固定 `VAL_K=1.2`。`KEEP_KEYPOINTS` 默认 `False`；`REFLECT_KEYPOINTS=False` 避免把出框点当作假峰值监督。

> **重要边界**：GT RoI 使目标在 crop 中的位置与尺度被真值归一化；`E_t*` 仍由 EPnP 从预测点解出，不是 crop 的常数，也不是独立 full-image translation 指标。全图平移只在 Protocol C 评价。

## 3. 实现细节与审计

- `crop_resize` 与 `HeatmapGenerator` 使用同一条 `normalized_to_heatmap` 尺度；诊断对齐审计（`04_Diagnostics/alignment.md`）测得：
  - 裁剪—关键点—UDP 热图往返误差约 `1e-13 px`（v1）与 `2.54e-13 / 8.04e-14 px`（v1/v1.1）。
  - 测试裁剪外点比例 0（×1.2 时全部 11 点框内）。
  - 全局翻转与 CAE shift 影响的是纹理位置，不是坐标/tag 错位。
- 边界 reflect：`crop_resize` 在原图边界反射；`reflect101_roi` 是 RoI 归一化边界反射（用于越框关键点）；两者不是同一条边，诊断报告 §2/§9 已区分。
- 原图边界与 UDP 端点：`pt=1` 在 UDP 下饱和到最后一个 heatmap center，解码回 pixel `447` 而非几何 `448`（见 `04_Diagnostics/alignment.md` 及 `01_Foundations/udp-dark-heatmap.md`）。

## 4. 训练 RoI 与协议边界

- 训练：`ROISPEEDPLUSDataset` 从 synthetic train CSV 读取 11 点，按 `K_MIN/K_MAX`、`CENTER_JITTER` 随机框并 warp；约 24% 训练帧至少有 1 个关键点落在裁剪框外（`KEEP_KEYPOINTS=False`，记录见 Stage 3 `noflip`/`shift` 与 `keep` 对照）。
- 测试：Protocol A 固定 GT RoI；Protocol B（perturbed RoI）与 C（predicted RoI）只登记、未实现；见 `08_Protocol/evaluation-and-statistics.md`。
- 诊断脚本中的 fixed crop 必须复用同一 `prepare_crop`/`crop_resize` 约定；不得在诊断里私自改 `VAL_K` 或边界处理。
