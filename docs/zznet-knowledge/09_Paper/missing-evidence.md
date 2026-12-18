---
id: KB-09-004
title: 尚缺证据与待补实验清单
category: 09_Paper
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [missing-evidence, gaps, stage5, stage6, protocol-B, protocol-C, SHIRT, latency]
sources:
  - README.md
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
related:
  - 09_Paper/contributions-and-claims.md
  - 06_Hypotheses/open-questions.md
  - 03_Benchmarks/shirt-and-other-datasets.md
evidence_level: summary
---

# 尚缺证据与待补实验清单

> 下表只列缺失/未做；不得把缺口写成已有结果。补做需要用户确认（尤其训练/测试 job），并遵守协议与安全不变量。

## A. 方法确认（Stage 5，需方法锁定后）

| 缺口 | 当前状态 | 补做条件 | 归属 |
| --- | --- | --- | --- |
| 方法锁定决定（D2-B vs 继续/切换） | pending user（2026-12-18 暂缓） | 用户确认 | 方法线 |
| 正式多 seed 确认（相同 3 seeds，核心 claim 预排 5） | v1.1/D2-B 已有 3 seeds；正式 Stage 5 比较未做 | lock 后统一协议 | Stage 5 |
| D2-B Lightbox 显著性 / 是否稳定 | 3-seed 汇总 CI 含 0；逐 seed 均不显著 | 更多种子或更强效应（需用户） | Stage 5 |
| D2-B 干净合成/压力集退化解释 | 已记录，无机制解释 | 机制诊断（不改变主表）；不拟合压力集 | 诊断 |
| D2-A 多 seed | 未做（单 seed + stress 辅助） | 用户确认；当前不推进 | 方法线 |
| Ablations / matched controls | Stage 5 未做 | 方法锁定后按 claim 设计 | Stage 5 |
| Rescued/newly failed、hard cases、worst-5%、P95/P99 | 部分诊断有，正式主表缺 | Stage 5 | Stage 5 |
| Efficiency 主表：latency（median/P95）、memory、forward+solve 计数 | latency `missing`；Params 22.725M、FLOPs 48.070G 有 | 同设备测量 | Stage 5 |

## B. 协议与外部验证（Stage 6）

| 缺口 | 当前状态 | 说明 |
| --- | --- | --- |
| Protocol B（perturbed RoI） | 仅登记，未实现 | 需部署/扰动清单/同 zero 对齐；不进 A 主表 |
| Protocol C（predicted RoI） | 仅登记，未实现 | 需 frozen detector、缓存 box、detection recall/coverage/failure rate；系统级 claim 的前提 |
| SHIRT ROE1/ROE2 | adapter/几何审计完成（历史 manifest）；**sealed，未推理** | 方法 freeze 后 frozen weights 逐帧；仅 same-target trajectory transfer；raw metrics，按 trajectory/time blocks |
| SPEED-UE-Cube（第二目标） | 未开始 | 重定义 point set，retrain baseline & method；单列 |
| SPE3R / PRISMA25 | 未接入 | 可选扩展；PRISMA25 需合法 labels，单列不外推 |
| 第二目标/跨轨迹报告 | missing | 依赖上面数据 |

## C. 诊断/机制缺口

| 缺口 | 当前状态 | 需要 |
| --- | --- | --- |
| P6 逐层 decodability | 已执行（2026-12-19，v1.1 seed 2025，clean 全量 + 固定 512 压力集；`results/diagnostics/p6_probe/`）；点级互补约 24% | 仅诊断、非主表数字；参考 final LN + Head 同脚本对照未落盘；浅层 Probe 容量混杂 |
| P12 漂移因果 | 相关线索，未验证因果 | 干预/消融；P12 不测 decodability |
| P10 刚体误差因果/方法 | 分解线索，无实现 | 假设登记 + matched controls + novelty search |
| 近侧视 F30 因果 | 压力集相关性；与尺度/遮挡/距离混杂 | 分层/干预；压力集无否决权 |
| D2-B stress vs Sunlamp 不一致 | surface/random-aligned recheck 不能解释 | 机制研究；不据此调配方/阈值 |
| S1/P8 多版本（v1.1 单 seed） | v1 三 seed + v1.1 seed 2025 侧证；v1.1 压力/对齐/近侧视已重跑但单 seed | 若要主表级诊断需多 seed/新版本重跑（确认 job） |
| 遮挡点监督新形式（H6） | 旧 L2 撤回、旧 keypoints 线 negative | 新可证伪假设 + 对照；novelty 检索 |

## D. 文献/新颖性缺口

- 所有候选（H1 刚体几何、H2 主峰/遮挡、H3 表征稳定性、H4 patch、H5 D2、H6 遮挡监督、solver/Protocol B/C）均为 `insufficient-search`。
- 需补齐 mechanism decomposition -> citation chain（backward 2 hops + forward + lateral）-> closest-neighbor novelty classification -> scoped claim wording；记录 cutoff/version/channels。
- 外部 anchors（Church & Nikolian、PRG-GDRNet 等）需保持 protocol-comparability 说明；不要跨表排名。

## E. 记录/工程缺口（低风险但需诚实）

| 缺口 | 说明 |
| --- | --- |
| 部分历史实验缺 `single_model.json` | noflip/keep/shift、attw/attw12 等由直接 test 启动；以 `mean_performance.txt`/`metrics.csv` 为准 |
| 旧文档路径引用 | 旧 `docs/knowledge/`、`docs/history/`、`docs/diagnostics/`、`docs/review.md` 与 manifest txt 已删除；历史原文归档在 `docs/zznet-knowledge/10_Archive/`，现行知识在 `docs/zznet-knowledge/` |
| 诊断脚本路径迁移 | 已统一至 `src/tools/diagnostics/`；旧文档命令需更新路径（见 `04_Diagnostics/README.md`） |
| `results/` 不入库 | 逐帧/图表磁盘资产会随环境变化；关键数字已入 `experiments/` metrics 与 KB |
| 旧实验 notes 格式不统一 | legacy/line_keypoints 部分旧 notes ≤20 行规范不适用；不重写历史，引用 metrics/notes 标注来源 |

## F. 补齐顺序建议（需用户确认）

1. 先决定 D2-B lock / Stage 4 continuation（否则后续计算方向不明）。
2. 若 lock：按 Stage 5 执行正式主表/ablation/efficiency/rescued-new-failure/hard cases/negative results；补 latency；补 novelty 检索。
3. 下一步重点（用户 2026-12-19）：深层特征如何形成正确的整体几何表征——先补 novelty 检索与最小可证伪 pre-diagnosis；多深度融合暂降优先级（非关闭）。
4. Stage 6：Protocol B/C、SHIRT（freeze 后）、第二目标按 claim 顺序。
