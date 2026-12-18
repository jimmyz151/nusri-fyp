---
id: KB-10-HIST-TODO-zznet-S-repro-261214
title: "zznet-S 复现结项记录"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/TODO-zznet-S-repro_261214.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

# zznet-S 复现结项记录

2026-12-14 归档 · 承接 [TODO-zznet-S-full_261213.md](TODO-zznet-S-full_261213.md) 的未闭合项（补 seed 2026/2027 与三域登记）。本文件只记录复现阶段的最终结果与关闭的假设，只读。现行任务单见 [TODO.md](../../TODO.md)，三 seed 结论见 [review.md](../../review.md)。

## 1 · 结项结论

S 线架构与表 8 已对齐，三 seed 复现完成，冻结为改进实验的固定对照。原验收线「lightbox 与 sunlamp 同时低于论文」未成立，退役。

| 域 | 指标 | 论文 SPNv3-S | 三 seed 均值 ± std | 差 | 判定 |
| --- | --- | ---: | ---: | ---: | --- |
| lightbox | E_q*（主） | 3.044 | 3.088 ± 0.106 | +1.44% | t=+0.72，统计不可分；严格 `≤` 不成立 |
| lightbox | E_pose* | 0.069 | 0.0715 ± 0.0029 | +3.6% | 不可分 |
| lightbox | E_t* | 0.016 | 0.01758 ± 0.00105 | — | GT RoI 下不判定 |
| sunlamp | E_q*（主） | 4.371 | 4.062 ± 0.090 | −7.1% | t=−6.0，优于论文 |
| sunlamp | E_pose* | 0.097 | 0.0916 ± 0.0003 | −5.6% | 过线 |
| sunlamp | E_t* | 0.020 | 0.02070 ± 0.00130 | — | GT RoI 下不判定 |
| synthetic | E_q | 0.47（表 6） | 0.601 ± 0.005 | +28% | 诊断，不作验收 |

逐 seed（`results/tables/zznet-S_baseline_v1_261213_seed{2025,2026,2027}/`，std 用 `ddof=0`）：

| 域 | 指标 | 2025 | 2026 | 2027 |
| --- | --- | ---: | ---: | ---: |
| lightbox | E_q* | 3.0934 | 2.9553 | 3.2151 |
| lightbox | E_pose* | 0.07189 | 0.06773 | 0.07479 |
| sunlamp | E_q* | 4.1879 | 4.0089 | 3.9881 |
| sunlamp | E_pose* | 0.09195 | 0.09165 | 0.09115 |
| synthetic | E_q | 0.6083 | 0.5963 | 0.5985 |

九个 `single_model.json` 全部 MATCH，三域零拒识，`run_s report` 通过。三 seed 的 synthetic E_q 几乎相同，差异产生在 sim→real 迁移。本线跨 seed std（0.106 / 0.090）小于论文的 0.234 / 0.314。

## 2 · 可靠性（三 seed 合并，未归零原始角误差）

| 量 | lightbox | sunlamp |
| --- | ---: | ---: |
| 中位数 | 1.39° | 2.06° |
| `>30°` 占比（主失效） | 0.964% | 1.433% |
| `>30°` 对均值贡献 | 27.7% | 31.8% |
| `>10°` 占比 / 贡献 | 3.86% / 42.10% | 3.75% / 40.90% |
| `>150°` 帧（2025/2026/2027） | 10 / 15 / 12 | 11 / 10 / 7 |
| `>150°` 对均值贡献 | 9.9% | 13.8% |

旧稿的 42.5% / 43.0% 是 seed 2025 单种子值，三 seed 逐 seed 求比例再平均为 42.10% / 40.90%。逐帧细节与分箱表见 [IDEAS.md §1](../../IDEAS.md#evidence)。

## 3 · 三 seed 热图集成（论文 †，仅诊断）

`run_s ensemble --execute`，2026-12-14 02:28–02:37，reject 全 0，记录为 `ensemble_diagnostic.json`。

| 域 | 单模型均值 | ens3 | 变化 | 论文 S† | vs S† |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.088 | 2.816 | −8.8% | 2.689 | +4.7% |
| sunlamp | 4.062 | 3.725 | −8.3% | 3.883 | −4.1% |

E_pose 同步：lightbox 0.06528、sunlamp 0.08430。集成不进表 8 主口径。

## 4 · 训练记录

| seed | 训练窗口 | 时长 | 步速 | 显存 |
| --- | --- | ---: | ---: | ---: |
| 2025 | 12-13 14:36 → 18:55 | 4 h 19 min | 350 ms | 19.4 GiB |
| 2026 | 12-13 19:37 → 12-14 01:47 | 6 h 10 min | 480 ms | 21.4 GiB |
| 2027 | 12-13 19:37 → 12-14 01:45 | 6 h 08 min | 500 ms | 20.4 GiB |

三者梯度范数 ~25 → ~8.7、全程 100% 触发 1.0 裁剪、出框率 24.1–24.6%、CAE 9 分支每轮约 23,900，均一致。`config.txt` 对比只差 `SEED`。

**代码漂移**：`src/train.py` 与 `src/config/default.py` 在 12-13 14:43 被改过，晚于 seed 2025 启动（14:36），改动只涉及 TensorBoard 标量过滤（`TRAIN.TENSORBOARD_ALL`）。`identity()` 比对时豁免 `TENSORBOARD` / `TENSORBOARD_ALL` 与 `TEST.ENSEMBLE_DIAGNOSTIC`。记录见 [../zznet_s_261213_manifest.txt](../zznet_s_261213_manifest.txt)。

## 5 · 关闭的假设

| 假设 | 结论 | 依据 |
| --- | --- | --- |
| 单 seed 噪声 | 关闭 | 跨 seed std 0.106 / 0.090，均值已稳定 |
| 径向精度不足 | 关闭 | GT RoI 下 E_t 退化；平移 98.8% 落径向、横向 1.2%，两域距离误差符号相反 |
| 裁剪尺度 / 仿射错误 | 关闭 | 同上；`VAL_K` 在 spnv3 下硬锁 1.2，论文同样固定放大 20% |
| deconv bias 拉近论文 | 关闭 | B 线单变量 −0.037°（0.30σ），需 44 seed 才能分辨 |
| AdamW ε 拉近论文 | 关闭 | B 线单变量 +0.114°（0.93σ），方向与怀疑相反 |
| 30 轮预算截断 | 只影响「离极限多远」 | 论文对 S 与 B 用同一预算 |

## 6 · 协议状态（交接给方法线）

原计划三次训练结束前不看 HIL，实际 1 个 seed 时就测了 lightbox / sunlamp。因此复现阶段之后的尾部、光照、镜像归因都属看过目标域后的探索性方向，不能声明研究全程未接触目标域。方法线必须先用合成验证集与固定扰动集筛选，预先登记主方案、对照和种子后统一报告 HIL，不得按 HIL 选权、选种子或调阈值。
