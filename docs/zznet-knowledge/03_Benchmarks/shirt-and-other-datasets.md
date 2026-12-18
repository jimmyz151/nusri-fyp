---
id: KB-03-002
title: SHIRT 与其他数据集
category: 03_Benchmarks
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [SHIRT, ROE1, ROE2, SPEED-UE-Cube, SPE3R, PRISMA25, external-validation]
sources:
  - src/AGENTS.md
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - configs/active/zznet-S-shirt-eval.yaml
  - src/tools/shirt_eval.py
related:
  - 03_Benchmarks/speed-plus.md
  - 08_Protocol/evidence-boundaries.md
  - 09_Paper/missing-evidence.md
evidence_level: summary
---

# SHIRT 与其他数据集

## 1. SHIRT（external trajectory hold-out）

- 路径：`/opt/data/private/SHIRT/shirtv1`（独立于 SPEED+）。
- 结构：`roe1/`、`roe2/` 各含一个 pose JSON（2,371 条 scalar-first `q_vbs2tango_true` / metre `r_Vo2To_vbs_true`）；每个 trajectory 有 `lightbox/images`（HIL）与 `synthetic/images`（renderer companion, diagnostic）。
- Camera：根 `camera.json` 包含 `K` 与 `[k1,k2,p1,p2,k3]` distortion。
- Labels：`<traj>/<domain>/labels/<domain>.csv`，由 `src/tools/preprocess.py --jsonfile roeN/roeN.json --labels-only` 生成；loader 以 `labels/` 父目录为 image folder。
- Adapter：`configs/active/zznet-S-shirt-eval.yaml` + `src/tools/shirt_eval.py prepare|check|run`。`run --execute` 需要 `--frozen`；SHIRT 在 method freeze 前 sealed。
- 报告口径：raw `E_q`、`E_t`、`E_pose`（不套 SPEED+ HIL star thresholds），按 trajectory（ROE1/ROE2）与连续时间块报告；`synthetic` companion 不是 HIL evidence。
- 证据边界：只支持 same-target trajectory transfer；不能声称 cross-target 或 on-orbit；scores 不进入 SPEED+ 主表；需核对 camera、coordinates、time、geometry。
- 当前状态：adapter 与几何核对完成（2026-12-14 manifest 记录于历史文档），**尚未推理**；待方法冻结。

## 2. SPEED-UE-Cube（第二目标）

- 3U CubeSat 结构；需重定义 point set、retrain baseline 与 method（不是直接 finetune 原模型）。
- 作用：验证方法 transferability；支持“第二目标”结论；属于 Stage 6。
- 当前状态：未开始。

## 3. SPE3R / PRISMA25（可选扩展）

| 数据 | 说明 | 边界 |
| --- | --- | --- |
| SPE3R | 64 个 synthetic targets，可按 target 划分 | 可用作跨目标扩展；需重新定义 point set / split |
| PRISMA25 | 小型 on-orbit case | 只有在合法 labels 可用时单列；不可外推、不可与 HIL 主表混 |

## 4. 外部验证原则

1. Method freeze 前不得用 SHIRT 选方法、选权重、选阈值；adapter 只做数据准备与几何审计。
2. 测试时使用 frozen weights frame-by-frame，不 finetune、不过滤、不改 solver；固定报告口径。
3. SHIRT 与 SPEED+ 同属 HIL 家族，但不同轨迹；其结论仅覆盖 same-target trajectory transfer。
4. 任何外部数据进入 repo 必须带 manifest hashes、units、quaternion order、distortion、point order、crop inverse transform、label provenance（见 `08_Protocol/evidence-boundaries.md`）。

## 5. 当前缺口

- SHIRT 答案 `missing`（未推理，符合 sealed 规则）。
- SPEED-UE-Cube、SPE3R、PRISMA25 均未接入/未执行；论文若声称第二目标或 on-orbit，补充计划见 `09_Paper/missing-evidence.md`。
