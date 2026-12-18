---
id: KB-03-001
title: SPEED+ 数据集与评测协议
category: 03_Benchmarks
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [SPEED+, synthetic, lightbox, sunlamp, HIL, masks, protocol-A, protocol-B, protocol-C]
sources:
  - src/AGENTS.md
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - docs/zznet-knowledge/10_Archive/diagnostics-full-report.md
  - experiments/AGENTS.md
related:
  - 03_Benchmarks/model-comparison.md
  - 08_Protocol/evaluation-and-statistics.md
  - 08_Protocol/evidence-boundaries.md
evidence_level: summary
---

# SPEED+ 数据集与评测协议

## 1. 数据规模

| 数据 | 数量 | 角色 | 备注 |
| --- | ---: | --- | --- |
| Synthetic Train | 47,966 frames | 训练 + synthetic auxiliary labels | 仅 synthetic pose data；HIL never enters training |
| Synthetic Validation | 11,994 frames | 方法开发、收敛、合成机制诊断 | 训练期 `VALID_FRACTION=0.1` 截断为 1,184 帧（仅曲线） |
| Lightbox (HIL) | 6,740 frames | 实际 cross-domain eval | 已用于 probes，不是 blind test |
| Sunlamp (HIL) | 2,791 frames | 实际 cross-domain eval | 同上 |
| SHIRT ROE1/ROE2 | 2,371 frames/trajectory（HIL + synthetic companion） | sealed external validation | 方法冻结后跑；见 `shirt-and-other-datasets.md` |

## 2. 目录结构（`/opt/data/private/SPEED+`）

- 官方帧与标签：`speedplusv2/`
  - `<domain>/{images,images_768x512_RGB,labels,styles_768x512_RGB}`（镜像/风格仅部分域）
  - `synthetic/{train.json,validation.json}`、`lightbox/test.json`、`sunlamp/test.json`
  - 根：`camera.json`、`LICENSE.md`
  - 各域 `masks` / `masks_192x128` 指向 mask_sets 的 symlink。
- Mask 集合：`mask_sets/`
  - `binary_mask/<domain>/{masks,masks_192x128}`（前景二进制；训练读 192×128）
  - `legrand_surface_mask/<domain>/`（D2-B / consistency 用的 surface mask）
  - `part-level_mask/`（lava1302 5-class：0 background, 1 body, 2 solar, 3 antenna1, 4 antenna2, 5 antenna3；`synthetic_mask/`、`csv_files/`、`neus_meshes/mesh20000.obj`）
- 访问边界：Agent 不直接打开/列出 image/mask/style/label 文件；只读审计脚本需在确认的测试/诊断 job 下运行。`audit_spnv3.py` 是 data audit 入口。

## 3. 评测协议（Protocol）

### A · GT RoI（已实现，主表）

- 11 个 GT keypoints 的 min/max box → square → 边长 ×1.2 → single affine warp 到 448×448（reflect-101 padding）。
- 解码：all 11 peaks → UDP/DARK → plain EPnP；单模型一次前向；no filtering / rejection / RANSAC / TTA。
- 主指标：`E_q*`（主精度）、`E_t*`、`E_pose*`；`fail30`（严重失效）。所有分母全量，reject/failed solve/non-finite 留在 `n`。
- GT RoI caveat：crop 由 GT pose 构造；`E_t*` 由 EPnP 求解，不是独立 full-image translation 指标。

### B · Perturbed RoI（已登记，未实现）

- 在 A 框上：center 沿上/下/左/右移原边长 `5% / 10% / 15%`；side ×`0.8 / 0.9 / 1.1 / 1.2`；另加 `10%` shift 与 `0.9 / 1.1` side 的组合；保留 zero perturbation。
- 同一原图同一扰动集合；key = `(domain, image ID, perturbation ID)`；保存原框/扰动框/actual affine；zero perturbation 必须与 A 完全一致；统一边界 padding、camera restore 与 perturbation list；重复扰动按图像组统计。
- B/C 始终用原 GT 长边评分；不支持仅凭 B 声称 full-image system 更强。

### C · Predicted RoI（已登记，未实现）

- 全图经一个 frozen detector（仅 synthetic training）得 predicted box；所有方法共享同一 cached predicted box。
- 禁止用 GT box 选框、补框、删漏检；报告 detection recall、valid-pose coverage、valid-frame error、full-sample task failure rate；misses/solve failures/non-finite 计入 failures，禁止零填充。

## 4. HIL 阈值与合成域

- HIL：angular error `<0.169°` 独立归零；normalized translation `<0.002173` 独立归零。
- Synthetic / SHIRT：raw values，无星号（不套阈值）；SHIRT 按 trajectory + continuous time blocks 报告。
- 不合并域抵消差异；每域单独报告。

## 5. 固定合成压力集（stress sets）

| Set | 帧数 | 定义 | 角色 |
| --- | ---: | --- | --- |
| core fixed stress | 512 | `numpy default_rng(20261214)` 从 synthetic validation 无放回抽样；9 conditions | 验证特定机制、解释行为 |
| near-side stress | 2,048 | manifest seed `20261215`；`overexpose_shadow` 近侧视复核 | 复核 near-side F30 |
| D2 independent stress | 2,048 | 排除既有 512/2048 manifests（2472 rows）；polygon/ellipse highlights/shadows | D2 方向一致性筛选；2026-12-18 起仅辅助诊断 |
| D2 surface-aligned stress | 2,048 | surface_aligned / random_aligned exposure，mask 对齐 | 重审 D2-B 压力集不一致 |

9 个核心条件：`clean`、`overexpose`（半径 0.22×448，推向 250）、`shadow`（0.26×448, factor 0.25, offset (0.14,0.08)）、`blur`（σ=8 px）、`occlude`（0.18×448 填 128）、`box_shift_x10`、`box_scale09`、`overexpose_shadow`、`blur_box_shift`。完整参数见 `src/tools/diagnostics/diag_lib.py:STRESS` 与 `results/diagnostics/stress/manifest.json`。

> 2026-12-18 用户决定：强度压力集不再作为强制否决门槛；用于验证机制/解释模型，不用于选权重、种子或阈值，也不向优化人工高光/阴影分布方向发展（见 `docs/zznet-knowledge/00_Index/current-state.md` 与 `04_Diagnostics/illumination-d2.md`）。

## 6. 数据职责速查

| 数据 | 允许用途 | 禁止用途 |
| --- | --- | --- |
| Synthetic Train | 训练、synthetic auxiliary labels、surface/part masks provenance | 把 HIL label/image/statistic 加入训练 |
| Synthetic Validation | 开发、超参、收敛、合成机制诊断 | 用训练期 1,184 切片替代全量验收 |
| Synthetic stress | 特定机制验证、行为解释 | 作为主门槛/否决权、据此选权重/种子/阈值、单独支持迁移主张 |
| Lightbox / Sunlamp | 实际跨域效果评价；披露 HIL-informed development | 声称研究 blind；进入训练 |
| SHIRT | 冻结后独立 external validation | 训练、finetune、筛帧、作为 HIL 主表数字、跨目标声明 |
