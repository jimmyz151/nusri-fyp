---
id: KB-06-006
title: 单图稠密表面碎片对应基线（dense P / 方案 P）
category: 06_Hypotheses
type: note
status: active
language: zh
created: 2026-12-22
updated: 2026-12-22
audience: [human, agent]
tags: [stage4, dense-correspondence, surface-fragment, EPOS, EPnP, RANSAC, solver-extension]
sources:
  - configs/active/zznet-S-dense-p.yaml
  - experiments/baseline_s/zznet-S_baseline_v3_dense_p_261222_seed2025/metrics.csv
  - results/diagnostics/dense_p_verify/summary.json
  - src/tools/diagnostics/verify_dense_p.py
related:
  - 00_Index/current-state.md
  - 08_Protocol/evidence-boundaries.md
  - 07_Decisions/closed-directions.md
evidence_level: primary
---

# 单图稠密表面碎片对应基线（dense P）

## 状态与结论

- **状态**：`negative`（seed 2025 单模型探索；2026-12-22 训完 30 epochs 并完成三域全量测试；不宣称显著，不自动正式关闭或补 seed）。
- **定位**：与 MiDGeom 解耦的单图 6DoF 稠密对应前端与自研求解基线；仅训练 P，不运行存档方案或 O；不改冻结 Protocol A 主表及旧 spnv3 路径。
- **结果**（`experiments/baseline_s/zznet-S_baseline_v3_dense_p_261222_seed2025/metrics.csv`，`model_final`，reject 18/14/71）：
  - lightbox：`E_q*` 7.721033°、`E_t*` 0.03519、`E_pose*` 0.16994、fail30 4.228%（285/6740）、coverage 0.99733。
  - sunlamp：`E_q*` 10.731197°、`E_t*` 0.04368、`E_pose*` 0.23098、fail30 6.091%（170/2791）、coverage 0.99498。
  - synthetic validation：`E_q*` 4.695770°、`E_t*` 0.02986、`E_pose*` 0.11181、fail30 2.726%（327/11994）、coverage 0.99408。
- **相对同 seed H 参考**（非消融归因）：H `E_q*` 2.7395° / 3.2610° / 0.5964°、fail30 50/19/5；dense P 三域均大幅退化。同时改变监督形式、输出表示与求解器，总差值不能归因给单个组件。

## 设计与实现

- 前端：单一共享 DeiT III ViT-S/16（原始 IN-22K→IN-1K），28×28 特征两级上采样到 112×112，1×(1+4F)=257 通道（fg logit + F=64 fragment logits + F×3 局部偏移），无独立方向头/整体旋转回归；训练配置与 H 的 D2-B/noflip/shift/增强顺序/AdamW/LR/WD/eps/cosine/warmup/clip/BF16/验证节奏一致，`MIDDLE_SUPERVISION`、KD、CONSISTENCY、ensemble、ODR 关闭。
- 标签：固定 112×112 UDP 端点格点，原图外反射填充格点与无效射线忽略；合成训练中用 GT 位姿将相机射线反投影到物体系并对固定网格求最近正深度表面交点，保留自遮挡；仅有效前景监督碎片与 GT 碎片 3 通道局部偏移；局部坐标 SmoothL1(β=1)，每样本 masked mean 后平均 batch。
- 资产：`/opt/data/private/SPEED+/mask_sets/part-level_mask/neus_meshes/mesh20000.obj`（SHA-256 `8d4b46c77bdd5b5cfa7964ff7500deb016a0c97371c0505813e0e4ff07f839ab`），10,112 顶点 / 20,000 面，单位 m，与 `tangoPoints.mat` 物体系固定变换为单位阵；11 个关键点到表面距离 1.31–6.85 mm；F=64 锚点/半径资产 SHA-256 `51b038a4373249a249ac2aa62a1e9dc3d5a96586670455436e511894804a97b7`，无空片。
- 解算：每个有效格点取 `p_fg≥0.5` 与 top-1 碎片（保留 top-2 接口但不平均/不重复计点），按 `p_fg·p(f|fg)` 排序，稳定破平局，最多 1024 个不同像素；还原原图像素后用原 K/distCoeffs 做 EPnP RANSAC（256 次、confidence 0.99、4 个 448 裁剪像素阈值；各向异性时用 crop 等价内参）与一次 LM（≤10 迭代，仅在合法且误差不增时接受）；无 GT 兜底。
- 工程：`MODE=dense` 与 `TEST.POSE_PROTOCOL=dense_pnp` 为独立分支；`verify_dense_p.py` 31/31 通过，覆盖人工网格/相机/畸变/遮挡、ROI 往返、PnP 已知解、257 通道与 masked loss/梯度、空样本、BF16、评测不生成 GT 稠密标签、非法组合拒绝。

## 成本与边界

- Params 22,756,737（backbone 21,674,496 + dense head 1,082,241）；FLOPs 48,860,121,088；网络前向 batch 1 延迟 4.269 ms median / 4.373 ms P95（RTX 5090，`cost.json`）；端到端延迟、训练峰值显存、训练 FLOPs `missing`。
- 训练 2026-12-22 01:38:17–08:49:05（约 7h11m）；训练期标签构造约 26–40 ms/sample（raycast 10–16 ms/sample）；空前景样本比例约 0.44%，空有效样本 0。
- 网格重建数据来源（是否接触 Synthetic validation 或 HIL）与网格专属许可未核实；数据集许可文件为 CC BY-NC-SA 4.0。存在潜在信息泄漏风险，不宣称纯合成几何监督。
- 仅 H、B 同 seed 作历史系统参考；未做低秩相关模型、log-det 选择、几何扰动渲染或成对消歧；未运行 Probe、子集测试、单 epoch 试跑、补 seed。
