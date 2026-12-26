---
id: KB-08-001
title: 研究协议（中文版）
category: 08_Protocol
type: protocol
status: active
language: zh
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [research-protocol, claims, data-roles, protocols, metrics, statistics, goals, stages]
sources:
  - AGENTS.md
  - src/AGENTS.md
related:
  - 08_Protocol/evaluation-and-statistics.md
  - 08_Protocol/evidence-boundaries.md
  - 09_Paper/contributions-and-claims.md
evidence_level: primary
---

# 研究协议（中文版）

> 本页是研究协议的现行版本（由旧版英文文档迁移而来，旧路径已删除）。本页不是训练/测试/改协议/读 raw data 的 permission。

## 1. 冻结对照与当前状态

- 主配置：`configs/active/zznet-S-baseline.yaml`。冻结基线 `zznet-S_baseline_v1_261213`（30 epochs，报告 `model_final.pth.tar`；复现记录含 seeds 2025/2026/2027；heatmap ensemble 仅诊断）。详情：[05_Experiments/baseline-s.md](../05_Experiments/baseline-s.md)。
- 方法线参考版本：`zznet_v1.1`（frozen baseline v1 + `noflip` + `shift`，单模型 seed 2025 定方向）。Stage 3 于 2026-12-15 结项（`docs/zznet-knowledge/10_Archive/history/TODO-zznet-S-stage3_261215.md`）；v1.1 诊断重跑于 2026-12-15（`04_Diagnostics/README.md` §10）。seeds 2026/2027 于 2026-12-16 补测：三 seed `E_q*` 2.9423° / 3.9679°（ddof=1 std 0.1173 / 0.1719），`E_pose*` 0.06709 / 0.08982，pooled `fail30` 0.816% (165/20220) / 1.230% (103/8373)。相对冻结 baseline 均值 −4.72% / −2.31%，但逐 seed 符号不一致（lightbox 2026 +0.0909°，sunlamp 2027 +0.1536°）；仅 synthetic 三 seed 均改善（−3.92%）。Stage-1 目标未达。记录见 [00_Index/current-state.md](../00_Index/current-state.md) 与 [09_Paper/results-comparison.md](../09_Paper/results-comparison.md)。
- 最新臂 `D2-B`（`zznet_v1.9`，`LOCAL_EXPOSURE REGION surface`，三 seed 2025/2026/2027）于 2026-12-18 完成确认：`E_q*` 2.860 ± 0.043° / 3.425 ± 0.040°，`fail30` 0.791% / 0.896%，`E_pose*` 0.06666 / 0.07721。Sunlamp 三 seed 均改善（汇总配对 CI 不含 0）；Lightbox CI 含 0；synthetic 退化 +5.1%；synthetic stress sets 退化（仅辅助诊断）。2026-12-18 用户暂缓 lock，保留记录/权重，不推进 Stage 5。详见 [00_Index/current-state.md](../00_Index/current-state.md) 与 [05_Experiments/baseline-s.md](../05_Experiments/baseline-s.md)。
- 论文 S star values：3.044° / 4.371° rotation，0.016 / 0.020 translation，0.069 / 0.097 `E_pose*`。
- 本复现：DeiT III ViT-S/16（IN-22K→IN-1K），22,725,003 params，448 input，AdamW，batch 32，BF16，30-epoch cosine；k4、head init、augmentation params、weight selection 为反推项（见 `docs/zznet-knowledge/10_Archive/history/review-zznet-S-full_261213.md`）。
- 解码：11 GT projected points min/max box → square → ×1.2；all-channel peaks，UDP/DARK 映射回原图，plain EPnP；no point filtering/RANSAC/rejection/TTA；external means 仅 descriptive。
- GT RoI note：crop 由 GT pose 构造，故 object position/scale 在 crop 中被 GT 归一化；`E_t*` 仍由 EPnP 从 keypoint localization 解出，并非 crop 常数，但不是独立 full-image translation 指标；位姿结论同时报 `E_q*`、`E_t*`、`E_pose*`；全图 translation 只在 Protocol C 评价。
- 公开锚点（lightbox / sunlamp，degree，按原作者 convention）：
  - SPNv3-S/M/B Table 8（<https://arxiv.org/html/2409.11661v2>，GT RoI star values，三次 single-model training 均值）：22.7M 3.044/4.371；39.6M 2.595/4.158；86.3M 2.183/3.612。
  - Church & Nikolian Tables II/III（<https://arxiv.org/html/2609.26561v1>）：DeiT3 22M 3.60/5.19；EUPE-S + LoRA 22M 7.99/8.93（single seed）；DINOv3-H+ LoRA r64 840M 1.37/1.82（three seeds）。HIL 用于 inference setup comparison（authors disclose）。
  - PRG-GDRNet Table 5（<https://arxiv.org/html/2612.07141v1>）：GT box 18.62/26.65；FCOS 25.20/27.05，seed 42。仅协议设计参考（dense representation 与 solver 不同）。
  - 背景：SPNv2、EagerNet、fine-grained segmentation、visible-face augmentation、graph-structure works；只借 metrics/mechanisms，绝不跨数据集混数字。
- 措辞边界：可写 “under GT crop, lightbox/sunlamp rotation mean is 0.044° higher / 0.309° lower than SPNv3-S”；不可写 “beats both domains”。

## 2. 假设、claims 与证据边界

### 2.1 假设来源

三类同等允许：1) published paper validated mechanism；2) project recurring unexplained phenomenon；3) imaging physics / geometric constraints / optimization principles 推导的新机制。

**Prior-art search 与 novelty assessment** 是 `research-scientist` 的常驻责任，不是可选收尾；仅关键词查询不满足要求。

1. **Mechanism decomposition before query**：写清 setting & inference contract、failure mode & measurable signature、causal mechanism primitive、proposed intervention、competing mechanisms；每个 primitive 扩 synonyms、notation variants、adjacent-field terminology（spacecraft pose estimation、6D pose、keypoint/heatmap localization、domain generalization、illumination robustness、part visibility），包含 inverse formulations（“why X fails”、“X is unnecessary”）；关键词只是 facets 的 seed。
2. **Systematic citation-chain tracking**：每个 primitive 取 2–4 closest seed papers；backward references（default 2 hops）、forward “cited by”、lateral co-citation/author/benchmark lineage；记录 `seed -> direction and hop depth -> candidate -> include/exclude reason -> mechanism primitive`；连续两轮无新增可停止并记录饱和、open chains、cutoff date、paper versions、unavailable channels；cutoff 后工作算 concurrent work，不是 prior art。
3. **Novelty assessment**：比较 3–5 closest opened papers 的 setting/input、supervision & data、mechanism primitive、architecture/operation、inference contract、evaluation protocol、relation to claim；分类：`direct-prior-art` / `same-mechanism-elsewhere` / `new-combination` / `new-mechanism` / `evidence-only` / `insufficient-search`；说明 borrowed vs new parts 与 supported claim wording；禁止 bare “first” 与关键词非命中当 novelty。

外部 claim 必须打开 primary source，引用带 table/section 并说明是否 comparable；新 idea 不需要正向外部实验即可提出/测试。区分三类支持：theoretical reason、opened-paper external experiment、repo recorded result。历史 negative 是 status-tagged reference 而非永久 veto；重开需新机制或可证伪形式并记录理由；正式关闭需用户确认。

### 2.2 Claim-to-evidence boundaries

| 想说什么 | 必须比较什么 | 证据不足时如何收缩 |
| --- | --- | --- |
| Multi-point miss 与 severe pose error 相关 | Full-domain cross table、conditional rates、repeated seeds & independent perturbations、按 distance/projection size 分层 | 只报 co-occurrence；pose 由这些点解出，相关不是因果 |
| Keypoint localization 改善 | 同 crop、同 11 点、同分辨率/解码；PCK、per-frame RMSE、point-group error | 若仅 pose 改善，只 claim pose gain |
| Face/part semantics 提供额外信息 | 同 backbone、pixel supervision scope、view budget；对照：binary seg、plain semantic seg、structure transfer、broken correspondence | 若 plain seg 足够，只 claim auxiliary supervision；若仅大模型有效，归因 capacity |
| Cross-domain accuracy & reliability 同时改善（给定 RoI） | 标准 A 组、paired seeds、两域全量、两个 common primary endpoints、per-domain diff + uncertainty | 指明只有哪一域/哪项改善；披露 translation 退化 |
| 对 detection-box bias 更鲁棒 | 同权重在 B degradation curve、same-frame diff | 不称整图检测+位姿系统更强 |
| 迁移到另一 trajectory | frozen weights frame-by-frame SHIRT ROE1/ROE2 vs same-condition baseline | 只支持 same-target trajectory transfer；cross-target/on-orbit 需额外数据 |
| 推理更高效 / 更好 accuracy-cost | 同设备、同 measurement boundary；比较 error、failure rate、P95 latency、memory；含 same-budget alternatives | 参数少只是参数少；写出 trade-off cost，不能写 dominates on all axes |
| Full-image system 领先（可选） | Full-image input、one detector 或 separately fully billed、all samples covered | 无 C 组不写 system-level claim |

**Lines and scope**：Reproduction line 仅 audit；Method line 固定 448 input、11-point decode、GT box；开放 backbone、neck、heatmap head、multi-task auxiliary heads、segmentation/geometry supervision、custom losses、inference-internal use of model's own predicted region features；System line 固定 detector 与 failure definition，可改 predicted box、robust solver、multi-hypothesis。模型结构与评测协议解耦：Params/FLOPs 可改但必须如实报；≤25M 仅 small-model lead claim 的独立 subgroup 条件，不是硬 gate。Training-budget changes 需单独 equal-cost control。

**Exploration vs attribution**：探索阶段可设计并验证含多个耦合改动的完整方法；单变量对照主要服务 attribution/ablation：声称某组件导致收益时加 matched controls/ablations；不要把“一个科学假设”缩减为“只能改一个变量”。Pre-diagnosis 仅在能明显减少不确定性时优先，不是每个 hypothesis 的强制前置。

## 3. 数据职责与独立性

| Data | Role | Constraint |
| --- | --- | --- |
| Synthetic Train, 47,966 frames | Training + auxiliary label construction | 记录 pretraining、generator、CAD、mask provenance；HIL labels/images/statistics 永不入训练 |
| Synthetic Validation, 11,994 frames | Development、hyperparams、convergence、synthetic mechanism diagnostics | 官方验证；旧 first 37 full batches（1,184 frames）只跟曲线；加速需预先固定 stratified subset；不能单独决定 real cross-domain |
| Synthetic stress / perturbation sets | 验证特定失效机制、解释行为 | 仅辅助诊断；无 veto、无 mandatory gate；不能单独支持 transfer claim；不为 artificial highlight/shadow 分布优化 |
| Lightbox / Sunlamp | Evaluate actual cross-domain effect（两个 public HIL 域） | 全量 per-domain report；已作为 probes，pipeline 不是 blind；披露 HIL contact 与 HIL-informed choice；HIL labels/images/statistics 永不入训练 |
| SHIRT ROE1/ROE2 | Method freeze 后独立 external validation | Sealed until freeze；核对 camera/coords/time/geometry；fixed weights frame-by-frame，无 finetune/filtering；同 HIL family，不能称 cross-target/on-orbit |
| SPEED-UE-Cube | Second spacecraft structure | 3U CubeSat；重定义 point set，retrain baseline & method；只说明 transferability |
| SPE3R / PRISMA25 | Optional extension | SPE3R 64 synthetic targets，可按 target 划分；PRISMA25 小 on-orbit case 仅在合法 labels 时单列，不外推 |

**Provenance registry**：Pretraining 不是 real pose supervision；列 data、backbone、frozen scope、finetune method。来自同一 synthetic batch 的 binary/face/part masks 属 main-group stronger supervision：说明 provenance 与 label cost，不宣称等价 keypoint-only labels。额外 simulator、reconstructed geometry、external teacher 或 generated data 属独立 data increment，需检查 target-domain contact。未标 HIL 用于 self-training/calibration/test-time update 属 target-domain adaptation 组；labeled HIL 或 real pose masks 属 real-supervision 组；仅用 HIL 选 config 也属 target-domain development。

**Development boundary**：S 线只能描述为 trained on synthetic pose data。Public HIL 已用于 probes，pipeline 不是 blind：不写研究从未接触目标域。开发用 synthetic validation，机制验证用 stress sets，实际 cross-domain effect 用 Lightbox/Sunlamp，freeze 后用 SHIRT。HIL labels/images/stats 永不进训练；任何 HIL-informed decision 披露为 target-domain development。方法探索期每 arm 单模型（seed 2025）判方向；lock 后安排 multi-seed confirmation，统一 HIL report 前预注册 main scheme/controls/confirmation seeds。研究目标是 cross-domain generalization，不是拟合 artificial highlight/shadow。

**Data audit**：使用 `src/tools/diagnostics/audit_spnv3.py` 检查 splits、projection、sample counts。新数据需 manifest hashes、units、quaternion order、distortion、point order、crop inverse transform、label provenance；test ground truth 仅离线 scoring/diagnosis。

## 4. 输入协议与 solver conditions

Protocol A（GT RoI）已冻结、是 main table；不新增变体。保留协议：

| Protocol | Operation | Supported conclusion |
| --- | --- | --- |
| B · perturbed RoI | 在 A 框上：center 沿上下左右移原边长 5%、10%、15%；side ×0.8/0.9/1.1/1.2；另 10% shift ×0.9/1.1 组合；保留 zero perturbation | 对 box error 的敏感性 |
| C · predicted RoI | Full image → 一个仅 synthetic 训练的 frozen detector；缓存一个 predicted box 供所有方法共用 | 从 full image 到 pose 的系统表现 |

同 original image 用同 perturbation set；key = `(domain, image ID, perturbation ID)`；保存 original box、perturbed box、actual affine；zero perturbation 必须与 A 完全一致；统一 boundary padding、camera restoration、perturbation list；同一图重复扰动在统计时 grouped；B/C 始终用 original GT long side 评分。

**Solver conditions**：Standard = all 11 points + plain EPnP，进 main table。Extensions（multi-candidate、weighted solve、refinement）单列。C 不得用 GT box、补框、drop misses；报告 detection recall、valid-pose coverage、valid-frame error、full-sample task failure rate。Misses、solve failures、non-finite outputs count as failures；never fill zero error。

## 5. 指标与统计

归一化 quaternion；translation 单位 metre；double-cover angular distance 取 absolute inner product clamp [0,1]：

$$e_q=2\arccos(\min(1,|\langle\hat q,q\rangle|)),\qquad e_t=\|\hat t-t\|_2,\qquad \bar e_t=\frac{e_t}{\|t\|_2}$$

SPEED+ HIL 分别独立 zero：angular `<0.169°`、normalized translation `<0.002173`；per-frame $e_{pose}^*=e_q^*[\mathrm{rad}]+\bar e_t^*$ 再取 mean。Synthetic/SHIRT 报 raw values，不套 HIL thresholds。实现：`src/utils/metrics.py`、`src/engine/inference.py`。

| Metric | Statistics & interpretation |
| --- | --- |
| Primary endpoint 1: mean rotation error | Full valid A group 报 `E_q*`；也报 unstarred `E_q`；star 对齐 SPNv3，raw 对齐 base-model papers；domains 不合并抵消 |
| Primary endpoint 2: F30 | raw angular error strictly >30° count / full-domain N；给 count、share、percentage-point change、relative drop；对齐 Church Flip%；仅角度不能识别 mirror |
| Pose completeness & distribution | `E_t*`、`E_pose*`、raw `E_t`、coverage；median、P95、P99、mean of worst 5%、counts >10°/>90°/>150°；pose claim 同时检查 `E_t*`/`E_pose*`；per seed 取最大 ceil(0.05N) frames，加 paired degradation on fixed baseline ≤30° set |
| Localization evidence | PCK with `d_ij/L_i <=0.05`，also 0.02 and curve；per-frame point-set RMSE；分母 11N points per domain，含 self-occlusion 与 out-of-crop；peak 与 post-DARK 分列 |

GT RoI 下，不把 `E_t*` 当 crop 常数或独立 full-image translation；pose claims 同时看 `E_t*`/`E_pose*`；full-image translation 仅 Protocol C。

**Mechanism & segmentation**：A group 也报 PCK@5/10/20 px、J6（≥6 points error >10 px in 448 coords）、J6×F30 2×2 counts、candidate-peak spacing，仅机制分析。Legitimately labeled synthetic validation 上报 per-class IoU、foreground mIoU、valid fraction；segmentation score 不能替代 pose gain；PCK@0.05 与 @0.02 同时给。

Main table 要求 100% validity；invalid samples 单列，不 zero-fill/drop；若 coverage 不足也报 valid-frame conditional mean、conditional F30、full-sample task failure rate（invalid or >30° / N）。

**Locked judgment rules**

1. Staged seed strategy：方法探索每 arm 单模型（seed 2025）判方向；无需每个 arm 重复 seeds。Lock 后统一 multi-seed confirmation：正式比较相同 3 seeds；核心 claim 预排 5 seeds。报 per-seed raw values/diffs；training variation 用 sample std（n−1）；旧表 ddof=0 对比前重算。
2. 同 domain 按 filename 对齐；连续指标 same-frame paired bootstrap（fixed seed，10,000 resamples，diff + 95% interval）；method/seed/same-image perturbations sampled together；先 per-seed diff 再平均。
3. 报 per-seed rescued/newly failed counts；独立帧二元事件 exact McNemar；重复 seeds 不加独立样本。SHIRT 按 trajectory 和连续时间块报告，说明 block length。
4. Common improvement 仅当四个 domain × primary-endpoint diffs 全为负；per-endpoint statistical-improvement claim 先固定一个 main method 与 main control，paired permutation test 按图像同步 swap 方法标签，Holm 校正四端点（family-wise error 0.05）。
5. Never compare median vs 他人 mean；never use paper std as tolerance；never pick best seed/epoch；single-model mean、ensemble、TTA、target-domain adaptation 分组单列；外部论文只做 descriptive diffs。

## 6. 目标、成本与消融

顺序 lightbox / sunlamp；阈值是内部算力 checkpoint，绝不在看完 HIL 后倒推：

| Quantity | This repo baseline | Stage-1 goal | Advanced goal |
| --- | ---: | ---: | ---: |
| `E_q*` | 3.088° / 4.062° | ≤2.80° / 3.70° | ≤2.00° / 3.00° |
| `E_pose*` | 0.07147 / 0.09158 | ≤0.065 / 0.085 | ≤0.060 / 0.078 |
| F30 | 0.964% / 1.433% | each domain ≥20% relative drop (≤0.772% / 1.147%) | each domain ≥35% relative drop |
| Inference scale (ref) | 22.725M | report Params/FLOPs/latency truthfully | ≤25M (small-model subgroup only) |
| Same-condition latency increase | untested | ≤15% | ≤5% |
| A standard coverage | 100% | 100% | 100% |
| External validation | not in current snapshot | SHIRT | SHIRT + second target |

Advanced goal 的 `E_q*` 于 2026-12-26 由用户上调为 ≤2.00° / ≤3.00°，其余指标不变。

若 localization primary evidence 未改善，pose gain 不能归因于更好 localization。模型 scale/compute 不再是硬约束；method-line results 总报 Params、FLOPs、same-condition P95 latency；≤25M 仅独立 small-model-claim subgroup。

**Cost and lead-claim rules**

1. 区分 total training params、trainable params、total inference params；frozen weights 仍计 inference；training teachers/removed heads 计 training cost；retained internal segmentation 计 inference cost。
2. 一张 RTX 5090，同 CPU/precision/software stack/batch=1；warmup 后同步至少 500 frames，3 repeats；报 median、P95、peak memory、forward/solve counts、MACs、training GPU·h、annotation cost；不同硬件 paper latency 不 rank speed。
3. 分开报 network forward 与 image-to-pose total latency；后者从 decoded original image in memory 起，含 crop/transfer/aux branches/decode/PnP/return；C 加 detection。Cached-box timing 不能替代 system latency。
4. 画 per-domain accuracy vs P95 latency、failure rate vs inference params，标 memory；若某方法在两域 error、F30、declared cost 都不差且至少一项更好，则当前方法被 dominated；否则说明 gain 的 cost。
5. “Local SOTA” 仍待验证；投稿前注册 search cutoff date、version、task、input、data use、coverage、forward count、ranking metric；small-model lead 需预定义 ≤25M total inference params 独立 subgroup 并展示相邻大模型；不 post-hoc 排除强方法（by backbone/mask/favorable budget）。无 F30/timing/supervision 信息则不对该轴做 lead claim。

**Ablations**：单变量 controls 服务 attribution/ablation；formal attribution claims 需 matched controls（例如 same-capacity alternative、broken correspondence、random structure、ordinary difficulty weighting）。Exploration 可先跑完整方法再设计 controls；pre-diagnosis 仅在明显降低不确定性时先跑；不改变决策的 diagnostics 优先级低于 informative pilot/baseline comparison。

## 7. 阶段路线与交付

**Stage progression rule**：stage 是 hypotheses/controls/diagnostics 的持续优化循环，不是单 innovation 检查。一个 positive arm、达到阈值或关闭 hypothesis 不会自动结束 stage 或推进；是否继续当前 stage、切换 hypothesis、lock method、进入下一 stage 均需用户明确确认；agent 可建议但不得自动推进。正式关闭 research direction 也需用户确认；预注册 stop/risk conditions 是报告的 signal，不是自动 kill switch。以下条件是提出 transition 前要准备的 evidence，不是自动 trigger。

| Stage | Work & evidence before proposing next stage |
| --- | --- |
| 0 · Baseline | 保留 frozen baseline reproduction records（nine）；下一阶段前核对 env、commit、config、weights、splits、prediction hashes |
| 1 · Protocol | 在实验记录登记 input protocol、endpoints、paired seeds、training budget、perturbations、failure handling、external hold-out |
| 2 · Diagnostics | 复核 per-frame evidence，区分 multi-point conflict、near-flip、missing candidate；在明显降低机制不确定性时做 synthetic stress；v1 三 seed snapshot + S1 recheck + v1.1 seed 2025 rerun 已完成 |
| 3 · Simple controls | 顺序完成 B0–B3（当它们回答 live question）；若 supervision fixes 已解决，重识别剩余 error source |
| 4 · Core method | 持续迭代可证伪主假设；探索可设计验证完整方法（coupled changes）；单变量 controls 作 attribution/ablation；成功 arm 是 checkpoint 不是 stage 终点 |
| 5 · Confirmatory comparison | 仅在用户明确确认后进入；freeze version 后跑 main table、ablations、efficiency、rescued/new failure、hard cases、negative results |
| 6 · Generalization | Protocol B 与 SHIRT 先；再 Protocol C 与第二目标 per claim；保留 degraded domains 与 failure cases |
| 7 · Submission | Space track：加 detection、trajectory、engineering constraints；Vision track：加 cross-target、mechanism、same-budget strong controls |

**Record ownership**：`README.md` 拥有 research scope/goals/claims/frozen baseline；`00_Index/current-state.md` 拥有 current verdict/numbers/risks；`08_Protocol/evidence-boundaries.md` 拥有 evidence boundaries；`07_Decisions/closed-directions.md` 拥有 direction status；本协议拥有 protocol rules；`08_Protocol/server-and-tensorboard.md` 拥有 server commands/env 与 TensorBoard tools。未记录数据写 `missing`。

**Next-decision guide**：先确认 training supervision 是否 misaligned、正确 candidate 是否存在。若 pre-diagnosis 明显降低不确定性，先跑再 commit full training hypothesis；否则优先 informative pilot 或 complete-method experiment。用 synthetic stress sets 验证机制/解释行为，Lightbox/Sunlamp 评价真实 cross-domain，SHIRT 只在 freeze 后。当前状态与 open questions 见 `README.md`、`00_Index/current-state.md` 与 `06_Hypotheses/open-questions.md`。

## 8. Rule sync checklist

编辑根、`src`、`configs`、`experiments` 的 `AGENTS.md` 或 `.cursor/agents/` 角色时，检查触达文本：
1. Innovation permission：method-line 可改什么，什么需要新 protocol/separate row。
2. Metric units：`E_q*` degree、`E_t*` normalized、`E_pose*` dimensionless、`fail30` severe-failure event；GT RoI 不固定 `E_t*` 为 crop 常数。
3. External validation & data roles：SHIRT 独立 freeze 后验证；Lightbox/Sunlamp 评 cross-domain；第二目标单列；HIL 不 cross-target；HIL 不入训练。
4. Seed/statistics rules：单模型 seed 2025 探索；lock 后 multi-seed；formal 同 3 seeds；`ddof` split；paired bootstrap；no HIL-based selection。
5. Hypothesis/record rules：探索可组合组件；单变量 controls 服务 attribution/ablation；negative 保留 status 非永久 veto；formal close/lock/stage advance 需用户确认；pre-diagnosis 仅在明显降低不确定性时。
6. Prior art/novelty：mechanism decomposition before search；backward/forward/lateral citation chain；closest-neighbor verdict with cutoff & gaps；keyword-only non-finding 不是 novelty。
