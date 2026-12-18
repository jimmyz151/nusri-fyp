---
id: KB-01-004
title: UDP / DARK 热图编码与解码
category: 01_Foundations
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [UDP, DARK, heatmap, Gaussian, argmax, subpixel, quantization]
sources:
  - src/utils/postprocess.py
  - src/dataset/target_generators/heatmap_generator.py
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - experiments/probes/baseline_s/zznet_probe_heatmap_edge_261211/notes.md
related:
  - 01_Foundations/epnp-solver.md
  - 04_Diagnostics/alignment.md
  - 04_Diagnostics/p7-patch-phase.md
evidence_level: primary
---

# UDP / DARK 热图编码与解码

## 1. 热图规格

- 预测输出：`11 × 112 × 112`，11 个 keypoint 各自对应一个 channel；`sigma=2`；输入 448×448 → ViT patch 16 → 28×28 token → head 2 次 stride-2 deconv → 112×112。
- 训练 target：Gaussian heatmap，逐点生成后对 batch 取 MSE（`LOSS_HEADS=['heatmap']`，`LOSS_FACTORS=[1.0]`，loss 为 spatial mean 的 MSE）。
- 无 visibility mask；所有 11 点均参与监督（出框点按 `REFLECT_KEYPOINTS=False` 不折返）。

## 2. UDP（Unbiased Data Processing）

实现位于 `src/utils/postprocess.py:normalized_to_heatmap` 与 `heatmap_to_input_pixel`：

- **UDP 使用像素间隔 `(size - 1)` 作为尺度**：

$$c_x = p_x \cdot W_{\text{in}} \cdot \frac{H_{\text{hm}}-1}{W_{\text{in}}-1}, \qquad c_y = p_y \cdot H_{\text{in}} \cdot \frac{H_{\text{hm}}-1}{H_{\text{in}}-1}$$

  其中 `p` 是 normalized crop 坐标，`W_in=448`，`H_hm=112`；因此 1 heatmap cell 对应 `447/111 = 4.027 px`。
- 逆映射：`pixel = hm_coord * (W_in - 1) / (hm - 1)`。
- 端点：`pt=1` 饱和到最后 heatmap center（111），解码为 pixel 447，而不是几何边界 448；非 UDP 端点会落到 444（差 3–4 px）。这是定义而非往返 bug。
- 出框点：`reflect101_roi` 在 RoI 归一化边界反射（`-0.05 → 0.05`，`1.05 → 0.95`）；`crop_resize` 的 reflect101 是原图边界填充，两者不同。
- 训练 target 使用亚像素 Gaussian 窗口（`HeatmapGenerator._subpixel_window`，中心连续坐标，`np.maximum` 合并），不是仅整数网格。

## 3. DARK 亚像素解码

实现：`src/utils/postprocess.py:_refine_dark_udp`、`_gaussian_blur_heatmaps`（默认 `BORDER_REFLECT_101`）：

1. 对每个 channel 取 argmax（整数 `(x, y)`）。
2. 用 Gaussian blur（`_dark_kernel_size(sigma)`，sigma=2 → kernel = `round(6*2-1)=11`）调制 heatmap，并保持峰值比例。
3. 取 log 后在 3×3 上做 Taylor 二阶展开，求 Hessian 逆更新亚像素坐标。
4. 经 `heatmap_to_input_pixel` 映射回 448 crop pixel，再经 affine 映射回原图，交给 EPnP。

诊断结论：
- DARK 是改善项而非误差源：原始峰 → DARK 平均改善约 0.65–0.80 px（全量干净三组）；DARK 只在个别模糊/过曝点移动几十像素，最大仍远小于 448 对角线。
- 诊断对齐审计：UDP 热图编码→argmax→解码往返误差约 `8e-14 px`（v1）；v1.1 同量级。
- P7 诊断：理想 UDP Gaussian + 相同 argmax/DARK 的平移波动几乎为 0（`~1.6e-4 px`）；实际冻结 v1.1 的 DARK `E_shift` 为 `0.716 px`，说明空间波动主要来自模型特征/解码器，不是量化本身。

## 4. 诊断探针证据

| 探针 | 结论 | 证据 |
| --- | --- | --- |
| `zznet_probe_heatmap_edge_261211` | 边界 `pt=1` 饱和到 447；DARK 贴边 Taylor 后 x≈449.014 可超出最后像素中心 | `experiments/probes/baseline_s/zznet_probe_heatmap_edge_261211/notes.md` |
| `zznet_probe_gap_p123_261211` | DARK 边界 padding 从 reflect 改 0：lightbox 差 −0.00027°（可忽略） | `experiments/probes/baseline_s/zznet_probe_gap_p123_261211/notes.md` |
| `zznet_probe_head_k4_261211` | k4 deconv 会混合邻 token；k2 不混，但 k4 才对齐 22.7M | 同上 |

## 5. 关键边界

- 热图输出只进入 solver 的 11 个 heatmap（`TEST.HEAD=['heatmap']`）；辅助头若保留在推理中要计入成本。
- 不允许在测试时换 decode（如用 Parabolic/Soft-argmax）进主表；DARK 探索已结项：解码差异 <0.02°（见旧 probe 与 `04_Diagnostics/alignment.md`）。
