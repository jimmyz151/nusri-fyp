---
id: KB-08-003
title: 证据边界、数据职责与披露
category: 08_Protocol
type: protocol
status: active
language: zh
created: 2026-12-18
updated: 2027-01-01
audience: [human, agent]
tags: [evidence-boundary, data-roles, HIL, GT-RoI, SHIRT, disclosure, provenance]
sources:
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - docs/zznet-knowledge/08_Protocol/research-protocol.md
  - README.md
  - src/AGENTS.md
related:
  - 09_Paper/contributions-and-claims.md
  - 09_Paper/missing-evidence.md
  - 03_Benchmarks/speed-plus.md
evidence_level: primary
---

# 证据边界、数据职责与披露

## 1. 六条核心边界

1. **HIL 不是盲测**：原计划三次训练结束前不看 HIL，实际 1 seed 后即测 lightbox/sunlamp；此后按尾部/光照/镜像的归因属看过目标域后的探索性方向；D2-B 的 Sunlamp 结果触发 seed 2026/2027 确认，使 HIL 成为开发域。**必须持续披露**；HIL labels/images/statistics 永不进入训练。
2. **GT RoI 不是盲的全图评测**：crop 由 11 GT keypoint 框 ×1.2 得到；target position/scale 已被 GT 归一化；`E_t*` 由 EPnP 从定位点解出，不是 crop 常数，但不是独立 full-image translation 指标；全图 translation 只在 Protocol C 评价。位姿结论同报 `E_q*`、`E_t*`、`E_pose*`。
3. **旧稿数字/单 seed 边界**：历史附录的逐帧统计（如 30–150° 的 20.8%/19.2%、热图间距 −0.0855）是 seed 2025 单模型结论，不能当复现汇总证据；方法线探索 arm 仍以 seed 2025 筛方向；`zznet_v1.1` 已补三 seed 测试但正式确认仍待 lock 后按协议做。
4. **反推项**：k4、head init std、augmentation params、选权规则论文未写；bias/eps B 线单变量效应 ≤1σ，解释不了与论文 1.4% 残差；这些属 assumption，不是论文事实。
5. **均值由尾部撑起**：`>10°` 帧占 3.86%/3.75%，贡献 42.1%/40.9% `E_q`；`>30°` 是预注册 severe event（0.964%/1.433%）；不得用去掉若干帧倒推成功标准；中位数仅 1.39°/2.06°。
6. **诊断版本与复核边界**：2026-12-14 诊断基于 v1 三 seed 基线；2026-12-15 S1 复核（`04_Diagnostics/s1-visibility.md`）更正可见性混杂与压力表 batch 标签 bug，并撤回“附件最弱→L2 转向附件”；同日 v1.1 seed 2025 重跑诊断，方向与 v1 一致但数值为单 seed；`attw/attw12` negative（历史记关闭，正式关闭需用户确认）。

## 2. 数据职责（不能越界）

| Data | 允许 | 禁止 |
| --- | --- | --- |
| Synthetic Train | 训练、synthetic auxiliary labels | HIL labels/images/stats 进入训练 |
| Synthetic Validation | 方法开发、hyperparams、收敛、合成机制诊断 | 用训练期 1,184 切片替代全量；单靠它决定 real cross-domain |
| Synthetic stress sets | 验证特定机制、解释模型行为 | 作为主门槛/否决权；选权重/种子/阈值；单独支持 transfer claim；为人工 highlight/shadow 优化 |
| Lightbox/Sunlamp | 评价实际 cross-domain；披露 HIL contact | 声称 blind；进入训练；不披露 HIL-informed choices |
| SHIRT | 方法 freeze 后独立 external validation | freeze 前推理/选择方法；训练/finetune/filter frames；跨目标/on-orbit claim |
| SPEED-UE-Cube | 第二目标 retrain（重定义点集、baseline+method） | 当作直接迁移或与 HIL 主表混 |
| SPE3R/PRISMA25 | 可选扩展；合法 labels 时单列 | 外推、混主表 |

## 3. 已知风险清单（2026-12-18）

1. **尾部主导均值**：`>10°` 3.9% 帧贡献 ~42% `E_q`；均值不稳；`zznet_v1.1` seed 2026/2027 高均值主要来自少数 `fail30`/翻转帧。
2. **验证切片偏易**：训练期 1,184 帧比全量乐观 19–23%，验收必须全量测试。
3. **HIL 已被看过**：见上；D2-B 已使 HIL 成为开发域。
4. **30 轮未收敛**：ep25→30 synthetic 仍降 12.6%；论文 S/B 同预算，只影响离极限多远，不影响与论文口径对比。
5. **D2-B 三 seed 三项不一致**：Sunlamp 稳定（−13.7%，汇总配对 CI 不含 0）；Lightbox 不显著（CI 含 0）；clean synthetic 退化 +5.1%；synthetic stress sets 退化（辅助诊断，不否决）。若锁定，主表/结论必须披露这些边界，不能把 Sunlamp 单域改善当整体收益。
6. **Latency 未测**：多个 cost.json latency `missing`；Stage-1 latency 目标未验证；efficiency/系统级 claim 需补齐。
7. **外部验证未做**：SHIRT sealed；第二目标未开始；full-image system（Protocol C）未实现。
8. **Novelty 未系统检索**：所有候选 `insufficient-search`；投稿前必须补 citation chain。

## 4. 披露模板（记录/论文用）

```text
- Protocol: A (GT RoI ×1.2, 448 input, 11-point heatmap, UDP/DARK, plain EPnP, single model single forward, no filtering/RANSAC/TTA; strict spnv3).
- Training data: SPEED+ synthetic only; HIL labels/images/statistics never used in training.
- HIL contact: Lightbox/Sunlamp were used as probes / triggered confirmation [具体 decision/date]; therefore HIL is a development domain, not a blind test.
- Weight: model_final (30 epochs), seed(s) [list]; per-seed raw values + ddof.
- Evidence: [experiments/.../metrics.csv or results/tables/...]; fail30 = raw angular error >30° share.
- Missing/not done: [Protocol B/C, SHIRT, latency, second target, ...].
- Novelty: [insufficient-search / classification with cutoff & citation chain].
```

## 5. 当前 cannot-claim 清单

- ❌ “两域同时优于论文” / “beats both domains”。
- ❌ `zznet_v1.1` 稳定两域共同改善（逐 seed 方向不一致）。
- ❌ D2-B 整体跨域收益（仅 Sunlamp 稳健；Lightbox CI 含 0；合成/压力集退化）。
- ❌ “研究全程未接触目标域/盲测”。
- ❌ 附件是 competitive peak / identity cue（S2 关闭）。
- ❌ “背面点退化/优先附件”（S1 复核已撤回）。
- ❌ 任何 first/novel/SOTA claim（未系统检索）。
- ❌ 全图系统/on-orbit/跨目标（Protocol C/SHIRT/第二目标未完成）。
- ❌ `E_t*` 是独立 full-image translation 指标。
- ❌ MiDGeom-H 已在两域同时稳定改善（H 三 seed：Sunlamp `E_q*` 逐 seed 均优于同 seed B；Lightbox 仅 seed 2026 改善，三 seed 均值与 `fail30` 略差于 B；未做 paired bootstrap）。
- ❌ 仅凭 MiDGeom-H 三 seed 或 H/I seed 2025 结果锁定方法或正式关闭多深度/其他 MidGeom 方向。H vs I 同容量对照仍只有 seed 2025。
- ❌ 仅凭 MiDGeom-O seed 2025 单模型结果（相对直接对照 H 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，仅 synthetic 略好）就正式关闭“方向共同分量/全局外积约束”方向，或断言该分量无信息；O 同时改变方向总尺度，尺度匹配对照未做，且单 seed 探索未做多 seed 确认。
- ❌ 仅凭 MiDGeom-M / N seed 2025 单模型结果（均相对 H 退化）就正式关闭“多深度信息冗余”或“辅助梯度冲突”方向、宣称 M+N 组合必然无效，或反之宣称投影机制无普遍价值；N 的投影仅约束原始梯度空间方向关系，不保证 AdamW 更新后主任务下降，其冲突统计只来自单个 seed/一次训练轨迹。
- ❌ dense P（v3）有效或可作为方法候选：seed 2025 三域 `E_q*` 7.7210° / 10.7312° / 4.6958°、fail30 4.228% / 6.091% / 2.726%、coverage 0.994–0.997，相对同 seed H 大幅退化；且结果属独立 `dense_pnp` 求解器扩展行，不能进入冻结 Protocol A 主表，也不能单凭该总差值把退化归因给某个组件。
- ❌ 宣称 dense P 的几何监督为纯合成：NeuS 网格重建数据来源（是否接触 Synthetic validation 或 HIL）与网格专属许可未在仓库核实；`speedplusv2/LICENSE.md` 为 CC BY-NC-SA 4.0，存在潜在信息泄漏风险，必须披露。
- ❌ 仅凭 MiDGeom-Edge seed 2025 单模型结果（相对直接对照 H 两真实域 `E_q*`/`E_pose*` 均更高：LB 2.873176° / 0.06701 / fail30 55 vs 2.739549° / 0.06312 / 50；SL 3.433747° / 0.07796 / 24 vs 3.261023° / 0.07482 / 19）就正式关闭“边扩展方向空间支持”方向，或宣称该机制无效；单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 MiDGeom-PairResidual seed 2025 单模型结果（相对直接对照 H 两真实域 `E_q*`/`E_pose*` 均更高：LB 2.763739° / 0.06594 / fail30 50 vs 2.739549° / 0.06312 / 50；SL 3.496120° / 0.08130 / 24 vs 3.261023° / 0.07482 / 19）就正式关闭“H + 成对残差头”方向，或把差值单独归因于残差头；Pair-R 不是该臂 parent。单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 MiDGeom-PairGeometry seed 2025 单模型结果（相对直接对照 H 两真实域 `E_q*`/`E_pose*`/fail30 均更高：LB 2.759057° / 0.06903 / 52 vs 2.739549° / 0.06312 / 50；SL 3.439015° / 0.07739 / 25 vs 3.261023° / 0.07482 / 19；仅 SL `E_t*` 0.01791→0.01737 略低）就正式关闭“H + 28 通道点对几何监督”方向，或宣称该机制无效。单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 Pair-PairGeometry seed 2025 单模型结果宣称跨域共同收益或正式关闭该方向：相对直接对照 Pair-T，LB `E_q*` 2.674912° vs 2.909193°、fail30 40 vs 62，但 SL `E_q*` 3.512679° vs 3.505546° 略高；相对 Pair-R / H，LB `E_q*` 与 fail30 更好、SL 退化。Pair-R seed 2025 续训限制仍在。单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 MiDGeom-RotationProjection seed 2025 单模型结果宣称两域共同改善或正式关闭该方向：相对直接对照 H，SL `E_q*` 3.239164° vs 3.261023° 略低，但 SL `E_t*` 0.01791→0.02168、`E_pose*` 0.07482→0.07821、fail30 19→20 更差；LB `E_q*` 2.769201° vs 2.739549°、`E_t*`/`E_pose*` 更高，fail30 50→48。单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 Pair-Direction seed 2025 单模型结果正式关闭“Pair-R + 身份向量方向监督”方向，或宣称该机制无效：相对直接对照 Pair-R，两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 3.017968° / 0.07130 / 67 vs 2.684621° / 0.06267 / 51；SL 3.601000° / 0.08232 / 28 vs 3.352699° / 0.07564 / 24）。Pair-R seed 2025 续训限制仍在。单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 Pair-Midpoint seed 2025 单模型结果宣称中点监督带来跨域收益或正式关闭该方向：相对直接对照 Pair-R，两真实域 `E_q*`/`E_t*`/`E_pose*` 均更差（LB 2.966231° / 0.02008 / 0.07186 / fail30 69 vs 2.684621° / 0.01582 / 0.06267 / 51；SL 3.565984° / 0.01749 / 0.07973 / fail30 24 vs 3.352699° / 0.01713 / 0.07564 / 24），仅 Synthetic `E_q*` 略低（0.587458° vs 0.597300°）；相对机制对照 Pair-Transport 两真实域 `E_q*` 也更差。Pair-R seed 2025 续训限制仍在。单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 Pair-Complement seed 2025 单模型结果宣称互补身份传递带来跨域收益或正式关闭该方向：相对直接对照 Pair-Transport，LB `E_t*`/`E_pose*` 略好但 `E_q*` 2.805227° vs 2.705391°、fail30 54 vs 54，SL 全指标更差（`E_q*` 3.367131° vs 3.263243°、fail30 26 vs 23）；相对 Pair-R 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差。Pair-R seed 2025 续训限制仍在。单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 MiDGeom-Detail seed 2025 单模型结果宣称原图高分辨率细节残差带来跨域收益或正式关闭该方向：相对直接对照 H，两真实域 `E_q*` 均更高（LB 2.892398° vs 2.739549°、SL 3.542738° vs 3.261023°），`E_pose*` 0.06768 vs 0.06312 / 0.07967 vs 0.07482，fail30 58 vs 50 / 29 vs 19（SL `E_t*` 仅 0.01784 vs 0.01791 略低）。单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 MiDGeom-CADFeedback seed 2025 单模型结果宣称跨域共同收益或正式关闭该方向：相对直接对照 H，Sunlamp `E_q*` 3.113557° vs 3.261023°、`E_pose*` 0.07315 vs 0.07482、fail30 19 vs 19 持平但 `E_t*` 略高（0.01881 vs 0.01791），Lightbox 全指标退化（`E_q*` 2.900746° vs 2.739549°、`E_pose*` 0.06854 vs 0.06312、fail30 61 vs 50），Synthetic `E_q*` 0.610896° vs 0.596417° 更高。单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 MiDGeom-CADReadout seed 2025 单模型结果宣称独立 Block 8 CAD 读出监督带来收益或正式关闭该方向：相对直接对照 H，三域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 3.096992° vs 2.739549°、`E_pose*` 0.07305 vs 0.06312、fail30 69 vs 50；SL 3.554533° vs 3.261023°、`E_pose*` 0.08033 vs 0.07482、fail30 28 vs 19；SY 0.605749° vs 0.596417°、fail30 6 vs 5）。单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 MiDGeom-FourierMix seed 2025 单模型结果宣称训练期傅里叶幅度混合带来跨域收益或正式关闭该方向：相对直接对照 `zznet_v2`（MidGeom-B），Lightbox 全指标退化（`E_q*` 3.030078° vs 2.723277°、`E_pose*` 0.07257 vs 0.06347、fail30 66 vs 52），Synthetic 更差（`E_q*` 0.636878° vs 0.585053°、fail30 8 vs 4），Sunlamp 仅 `E_t*`/`E_pose*`/fail30 微幅改善而 `E_q*` 3.485128° vs 3.483873° 略高。单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 MiDGeom-CADVoting seed 2025 单模型结果宣称空间投票读出带来跨域共同收益或正式关闭该方向：相对直接 parent MiDGeom-CADFeedback，Lightbox `E_q*` 2.928868° vs 2.900746° 略高但 `E_t*`/`E_pose*`/fail30 更低（0.01599 / 0.06711 / 58 vs 0.01792 / 0.06854 / 61），Sunlamp 多数退化（`E_q*` 3.292217° vs 3.113557°、`E_pose*` 0.07548 vs 0.07315、fail30 21 vs 19，仅 `E_t*` 0.01802 vs 0.01881 略低），Synthetic `E_q*` 基本持平且 fail30 5→4；相对 MiDGeom-H 同 seed 两真实域全指标退化。单 seed 探索未做配对 bootstrap / 多 seed 确认，CADVoting 同时改变读出容量与优化动态，不能把差值单独归因于空间投票。HIL 为开发域。
- ❌ 仅凭 MiDGeom-RotationCompetition seed 2025 单模型结果宣称图像方向竞争/通道调制带来跨域收益或正式关闭该方向：相对直接对照 H，三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 均更多（LB 2.999053° / 0.01734 / 0.06968 / 64 vs 2.739549° / 0.01530 / 0.06312 / 50；SL 3.494621° / 0.02281 / 0.08380 / 26 vs 3.261023° / 0.01791 / 0.07482 / 19；SY 0.617380° / 0.00408 / 0.01485 / 6 vs 0.596417° / 0.00393 / 0.01434 / 5）；逐帧配对 fail30 LB 救回 13 / 新增 27 / 持续 37、SL 5 / 12 / 14、SY 1 / 2 / 4。训练期 `rotation_ce` 0.207 / `rotation_top1` 0.971 只支持 24 个固定候选姿态的判别任务，不能说明实际 EPnP 输出更正确，也不能断言已识别所有几何自洽的错误姿态。`cost.json` 测得 latency（synthetic 最后写入）；H seed 2025 latency `missing`，不能计算相对 H 的时延增幅。训练峰值显存 `missing`。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于方向竞争判别项或通道调制。HIL 为开发域。单 seed 探索，不正式关闭。
- ❌ 仅凭 MiDGeom-CADDecoupled seed 2025 单模型结果宣称隔离 `L_read` 直接梯度带来跨域共同收益或正式关闭该方向：相对直接 parent MiDGeom-CADFeedback，Lightbox 全指标改善（`E_q*` 2.761537° vs 2.900746°、`E_pose*` 0.06586 vs 0.06854、fail30 49 vs 61），但 Sunlamp 多数退化（`E_q*` 3.383277° vs 3.113557°、`E_pose*` 0.07757 vs 0.07315、fail30 25 vs 19，仅 `E_t*` 0.01852 vs 0.01881 略低），Synthetic `E_q*` 0.618590° vs 0.610896° 且 fail30 5→4；相对 MiDGeom-H 同 seed 两真实域 `E_q*`/`E_t*`/`E_pose*` 均更高，仅 LB/SY fail30 略低（50→49、5→4）。两路径共享 `R` 参数，`L_read` 仍经参数更新间接影响几何反馈。单 seed 探索未做配对 bootstrap / 多 seed 确认。HIL 为开发域。
- ❌ 仅凭 MiDGeom-CrossMatch seed 2025 单模型结果宣称跨视图关键点检索监督带来跨域收益或正式关闭该方向：相对直接对照 H，三域 `E_q*`/`E_t*`/`E_pose*` 均更高（LB 2.909660° / 0.01765 / 0.06843 vs 2.739549° / 0.01530 / 0.06312，SL 3.425466° / 0.02106 / 0.08085 vs 3.261023° / 0.01791 / 0.07482，SY 0.607445° / 0.00398 / 0.01459 vs 0.596417° / 0.00393 / 0.01434），fail30 LB 50→63、SL 19→23、SY 5→5；逐帧配对 fail30 LB 救回 14 / 新增 27 / 持续 36、SL 7 / 11 / 12、SY 1 / 1 / 4。训练期 `match_kl` 0.521 仅说明检索损失可优化，不代表主任务定位改善。`cost.json` 测得 latency（synthetic 最后写入）；H seed 2025 latency `missing`，不能计算相对 H 的时延增幅。训练峰值显存 `missing`。无配对 bootstrap / 多 seed / 消融，不能把差值单独归因于跨视图匹配损失或供体选择。HIL 为开发域。单 seed 探索，不正式关闭。
- ❌ 仅凭 MiDGeom-RandConv25 seed 2025 单模型结果宣称改变训练期 RandConv 触发概率带来收益或正式关闭该方向：相对直接对照 H，两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 2.933358° / 0.01909 / 0.07028 / 57 vs 2.739549° / 0.01530 / 0.06312 / 50；SL 3.665702° / 0.02012 / 0.08410 / 30 vs 3.261023° / 0.01791 / 0.07482 / 19），仅 SY `E_q*` 0.595282° vs 0.596417° 略低但 `E_t*`/`E_pose*` 更高。单 seed 探索未做配对 bootstrap / 多 seed / 消融，不能把差值单独归因于 RandConv 概率。HIL 为开发域。
- ❌ 仅凭 MiDGeom-RandConv75 seed 2025 单模型结果宣称跨域共同收益或正式关闭该方向：相对直接对照 H，仅 LB `E_q*` 2.728207° vs 2.739549° 略低且 fail30 50→47（救回 19 / 新增 16 / 持续 31），但 LB `E_t*`/`E_pose*` 略高；SL `E_q*` 3.347655° vs 3.261023°、`E_pose*` 0.07591 vs 0.07482、fail30 22 vs 19 更差（仅 `E_t*` 0.01749 vs 0.01791 略低）；SY `E_q*` 0.638672° vs 0.596417°、`E_t*`/`E_pose*`/fail30 6 vs 5 更差。`cost.json` 测得 latency（synthetic 最后写入）；H seed 2025 latency `missing`，不能算相对 H 的时延增幅。训练峰值显存 `missing`。单 seed 探索未做配对 bootstrap / 多 seed / 消融，不能把差值单独归因于 RandConv 概率。HIL 为开发域。
- ❌ 仅凭 MiDGeom-ZeroMoment seed 2025 单模型结果宣称 RC_mix 零一阶空间矩带来跨域收益或正式关闭该方向：相对直接对照 H，两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差（LB 2.855011° / 0.01692 / 0.06675 / 62 vs 2.739549° / 0.01530 / 0.06312 / 50；SL 3.388987° / 0.01884 / 0.07799 / 24 vs 3.261023° / 0.01791 / 0.07482 / 19）；逐帧配对 fail30 LB 救回 14 / 新增 26 / 持续 36、SL 6 / 11 / 13、SY 1 / 2 / 4。`cost.json` 测得 latency（synthetic 最后写入）；H seed 2025 latency `missing`，不能算相对 H 的时延增幅。训练峰值显存 `missing`。单 seed 探索未做配对 bootstrap / 多 seed / 消融，不能把差值单独归因于零一阶矩。HIL 为开发域。
- ❌ 仅凭 MiDGeom-CADPartial seed 2025 单模型结果宣称缩放 `L_read→F8` 直接梯度带来跨域共同收益或正式关闭该方向：相对直接 parent MiDGeom-CADFeedback，Lightbox 全指标改善（`E_q*` 2.883903° vs 2.900746°、`E_pose*` 0.06586 vs 0.06854、fail30 54 vs 61），但 Sunlamp 多数退化（`E_q*` 3.407791° vs 3.113557°、`E_pose*` 0.07813 vs 0.07315、fail30 26 vs 19，仅 `E_t*` 0.01865 vs 0.01881 略低）；相对 MiDGeom-H 同 seed 两真实域 `E_q*`/`E_pose*`/fail30 均更高；相对 CADDecoupled 同 seed LB/SL `E_q*` 更高。`cost.json` 测得 latency（synthetic 最后写入）；H seed 2025 latency `missing`。训练峰值显存 `missing`。单 seed 探索未做配对 bootstrap / 多 seed / 消融，不能把差值单独归因于梯度缩放系数 0.50。HIL 为开发域。
- ❌ 仅凭 MiDGeom-LayerDecay seed 2025 单模型结果宣称预训练骨干层衰减学习率带来跨域共同收益或正式关闭该方向：相对直接对照 H，Sunlamp/Synthetic 全指标点估计更好（SL `E_q*` 2.975822° vs 3.261023°、`E_pose*` 0.06898 vs 0.07482、fail30 17 vs 19；SY 0.546850° vs 0.596417°、fail30 4 vs 5），但 Lightbox 全指标更差（`E_q*` 2.846400° vs 2.739549°、`E_pose*` 0.06667 vs 0.06312、fail30 55 vs 50）。相对均值学习率对照 BackboneLR，三域 `E_q*` 点估计更低，仍不能写成跨域共同收益。单 seed 探索未做配对 bootstrap / 多 seed / 消融。HIL 为开发域。
- ❌ 仅凭 MiDGeom-BackboneLR seed 2025 单模型结果宣称均匀降低骨干学习率带来跨域共同收益或正式关闭该方向：相对直接对照 H，Lightbox 全指标更差（`E_q*` 2.877305° vs 2.739549°、`E_pose*` 0.06877 vs 0.06312、fail30 61 vs 50）；Sunlamp `E_q*` 3.200961° vs 3.261023°、`E_t*`/`E_pose*` 略低，但 fail30 19→22；Synthetic `E_q*` 略低、fail30 5→4，但 `E_t*`/`E_pose*` 略高。本臂是 LayerDecay 的均值学习率对照，只匹配名义 block LR 均值。单 seed 探索未做配对 bootstrap / 多 seed / 消融。HIL 为开发域。
- ❌ 仅凭 MiDGeom-LayerDecay95 seed 2025 单模型结果宣称把 layer decay 从 0.90 提到 0.95 带来跨域共同收益或正式关闭该方向：相对直接对照 H，Lightbox `E_q*` 2.721564° vs 2.739549°、`E_pose*` 0.06310 vs 0.06312、fail30 50→50，但 `E_t*` 0.01530→0.01560；Sunlamp `E_q*` 3.295001° vs 3.261023°、fail30 19→20，仅 `E_t*`/`E_pose*` 略低；Synthetic `E_q*` 0.566957° vs 0.596417° 更好，但 fail30 5→6。相对 LayerDecay 0.90，Lightbox 退化收窄，但未保留其 Sunlamp/Synthetic 收益。历史 0.90 臂存在 epoch 8 后续训混杂。单 seed 探索未做配对 bootstrap / 多 seed / 消融。HIL 为开发域。
- ❌ 仅凭 MiDGeom-LayerDecay95-RandConv75 seed 2025 单模型结果宣称 Decay 0.95 与 RandConv 0.75 组合带来已确认的跨域共同收益或正式关闭该方向：相对直接对照 H，两真实域 `E_q*`/`E_t*`/`E_pose*` 点估计均更好（LB 2.502141° / 0.01492 / 0.05859 vs 2.739549° / 0.01530 / 0.06312；SL 3.078765° / 0.01609 / 0.06982 vs 3.261023° / 0.01791 / 0.07482），LB fail30 50→35，SL fail30 19→19；Synthetic 全指标更好、fail30 5→3。相对同 seed LayerDecay95，提高 RandConv 概率后 LB/SL `E_q*` 更低。单 seed 探索未做配对 bootstrap / 多 seed / 消融，不能把差值单独归因于两种机制的线性叠加。HIL 为开发域。
