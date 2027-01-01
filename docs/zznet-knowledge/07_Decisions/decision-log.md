---
id: KB-07-002
title: 决策与阶段时间线
category: 07_Decisions
type: note
status: active
language: zh
created: 2026-12-18
updated: 2026-12-30
audience: [human, agent]
tags: [decision-log, timeline, stages, baseline, v1.1, D2-B, lock]
sources:
  - docs/zznet-knowledge/10_Archive/history/INDEX.md
  - docs/zznet-knowledge/10_Archive/history/TODO-zznet-S-stage1_261214.md
  - docs/zznet-knowledge/10_Archive/history/TODO-zznet-S-stage3_261215.md
  - docs/zznet-knowledge/10_Archive/review-zznet-S_261218.md
  - README.md
related:
  - 07_Decisions/closed-directions.md
  - 00_Index/current-state.md
  - 08_Protocol/research-protocol.md
evidence_level: summary
---

# 决策与阶段时间线

> 只记录已发生/已确认的决策与关键里程碑；待用户确认见 `00_Index/current-state.md` 与 `06_Hypotheses/open-questions.md`。阶段推进/锁定/正式关闭均需用户确认。

## 2026-11 · SPNv2 / SPNv3 复现阶段

| 日期 | 事件 | 结果 / 决策 |
| --- | --- | --- |
| 2026-11-12 | 官方 SPNv2 离线权重参照 | final_pose 0.14148 / 0.22673，弱于自训 SPNv3；仅参照 |
| 2026-11-13 | SPNv2 baseline v1 | final_pose 0.153 / 0.270；建立全帧基线 |
| 2026-11-18 | SPNv2 GTBBox v1 | 0.069 / 0.158；确认 box quality 是主瓶颈 |
| 2026-11-19→24 | SPNv2 UDP / ConvNeXt / SegROI | UDP clean negative；ConvNeXt negative；SegROI 放弃；SPNv2 方向收缩 |
| 2026-11-26→28 | SPNv3 v1→v3 | keypoint-RoI + σ=2 + per-sample aug 组合使 LB 0.120→0.0618、SL 0.141→0.0848 |
| 2026-11-29→12-01 | SPNv3 v4/v5/v4.1/v4.2/v4.4 | 单变量多为 mixed/negative；ens2/ens3 仅诊断 |
| 2026-12-01 | `zznet_baseline`（原 v4.5，GELU） | LB 0.06139 / SL 0.08228；B 线默认，后续被 S 线取代 |

## 2026-12-03→12-10 · 两条并入支线

| 日期 | 事件 | 决策 / 结果 |
| --- | --- | --- |
| 12-03/04 | preprocess line FG_LOCK | lightbox `E_q*` 28.89° collapse；negative；不并入默认 |
| 12-03→12-10 | keypoints line v1–v9.2（22 experiments + 8 probes） | 全部 negative/flat；DINOv3 仅 B-line level；LoRA/frozen base 崩坏；不并入默认 |
| 12-14 | 两 worktree 并入主仓后删除 | 只保留记录/配置/结果；权重未保留 |

## 2026-12-13→12-16 · S 线 baseline、Stage 1、Stage 3

| 日期 | 事件 | 决策 / 结果 |
| --- | --- | --- |
| 12-13/14 | `zznet-S-baseline` 三 seed 复现结项 | `E_q*` 3.088°/4.062°；LB 与论文统计不可分、SL 优于论文；冻结为固定对照 |
| 12-14 | Stage 1 协议登记 | 固定 Protocol A、strict spnv3、指标/统计、B0–B3、预算、stress sets；Phase 1 结项 |
| 12-14/15 | Stage 2 诊断 v1 三 seed | 对齐、S1、S2、near-side；后续 S1 复核更正 |
| 12-15 | S1 复核 + `zznet_v1.1` 诊断重跑 | 撤回“背面点退化/附件优先”；attw 关闭；v1.1 诊断方向同 v1 |
| 12-15 | Stage 3 简单对照结项 | `noflip_shift` 定为 `zznet_v1.1`；B2 keep 方向相反、B3 未训练关闭；attw/attw12 negative；阶段 3 结项 |
| 12-16 | `zznet_v1.1` seed 2026/2027 补齐测试 | 三 seed 均值 2.9423/3.9679°，逐 seed 方向不一致；保持 v1.1，不关闭阶段 4/5 |
| 12-16 | Stage 4 C1/C2（v1.2/v1.3）结项 | negative；不补 C3/λ扫描/多 seed |
| 12-16 | Stage 4 N2-A（v1.4）结项 | negative；三域退化 |
| 12-17 | Stage 4 N3-A（v1.5）结项 | negative；LB 退化、SL 略好、SY 退化 |
| 12-17 | Stage 4 K1-A/B（v1.6/v1.7）测试 | 用户暂停 K1 与后续蒸馏变体；paused；保留权重/记录 |
| 12-17/18 | D2-A/B（v1.8/v1.9）单 seed + 诊断 | 压力集 D2-A 好、D2-B 差；Sunlamp D2-B 显著；用户确认对 D2-B 补 seed 2026/2027 |
| 12-18 | 用户取消 stress sets 否决权 | 保留为辅助诊断；研究目标为 cross-domain 而非拟合人工 highlight/shadow |
| 12-18 | D2-B 三 seed 确认完成 | Sunlamp 稳健 −13.7%、LB CI 含 0、SY +5.1%、stress 退化；**用户暂缓锁定决定**，保留记录/权重，暂不推进 Stage 5 |
| 12-18/19 | P6 逐层 decodability 诊断执行完成 | v1.1 seed 2025 冻结 backbone + 6 个独立 Probe×30 epochs；可解码性随深度单调上升（clean PCK@10 39.5%→99.3%）；点级互补复核：Block 12 失败点 24% 可被浅层 ≤10 px 补回、42% 严格更优，逐帧救援有限；仅诊断，不改主表/协议 |
| 12-19 | 用户定调下一步研究重点 | 暂降多深度特征融合优先级（非关闭）；下一步重点转向**深层特征如何形成正确的整体几何表征** |
| 12-19 | 三维几何感知中间层深监督（MidGeom A/B）实现、训练与三域测试 | A(fixed) 仅 seed 2025，未见跨域收益；B(camera) 补齐三 seed，Lightbox E_q* 2.7444±0.0232°（较 v1.9 −0.116°，三 seed 均改善）、Sunlamp 3.4035±0.0854°（均值 −0.021°，逐 seed 方向不一致）、E_pose* 0.06439/0.07800、fail30 0.712%/0.884%；推理 Params/FLOPs 不变 |
| 12-19 | 用户确认更新 `zznet_v2` 为当前 MidGeom-B 配方 | `configs/active/zznet-S-midgeom-camera.yaml` 标记为 `zznet_v2`（MidGeom-B）；v1.1/v1.9 保留对照；不自动进入 Stage 5 / 正式 lock |
| 12-20 | 用户确认开启 MiDGeom-C / MiDGeom-D 两个 v2 候选实验 | C（spatially weighted direction loss，GPU 0）与 D（viewpoint-aligned direction，GPU 1）seed 2025 训练于 01:33 启动；推理路径不变；无结果前不判方向 |
| 12-20 | MiDGeom-C / D seed 2025 训练完成并完成三域测试 | C：LB 2.8618°/F30 56，SL 3.3773°/F30 21，SY 0.6043°；D：LB 2.8664°/F30 60，SL 3.4044°/F30 24，SY 0.5852°；相对 B seed 2025 均 SL 改善、LB 退化，方向不一致；单 seed 探索，不自动锁定/关闭 |
| 12-20 | 用户确认开启 MiDGeom-F / MiDGeom-G 两个 v2 多深度候选实验 | F（`MODE balanced`，12 层共享 Head 的 batch 内均衡采样，GPU 0）与 G（`MODE learnable_fusion`，12 个可学习 Softmax 融合标量，GPU 1）seed 2025 训练于 15:21 启动；推理路径不变；无结果前不判方向 |
| 12-20 | MiDGeom-F / G seed 2025 训练完成并自动完成三域测试 | F：LB 2.7005°/F30 55，SL 3.5085°/F30 32，SY 0.6117°；G：LB 2.7960°/F30 55，SL 3.4567°/F30 24，SY 0.6162°/F30 5；相对 B 仅 F 的 LB `E_q*` −0.023°、G 的 SL `E_q*` −0.027°，另一域与 fail30 未优于 B；G 融合权重向 Block 12 集中（0.112→0.939）；单 seed 探索，不自动锁定/关闭 |
| 12-20 | 用户确认开启 MiDGeom-H / MiDGeom-I 两个 v2 多深度投影实验 | H（`MODE multi_layer_projection`，12 层独立 LayerNorm+384→32 Conv+GELU 投影后通道拼接，GPU 0）与 I（`MODE deepest_projection`，同容量 12 投影全部读取 Block 12，GPU 1）seed 2025 训练于 23:35 启动；均从头预训练权重训练，保持 D2-B 配方与推理路径；无结果前不判方向 |
| 12-21 | MiDGeom-H / I seed 2025 训练完成并自动完成三域测试 | H：LB 2.7395°/F30 50，SL 3.2610°/F30 19，SY 0.5964°/F30 5；I：LB 2.8907°/F30 57，SL 3.6129°/F30 24，SY 0.6054°/F30 4；H 三域 E_q* 均优于同容量最深对照 I，相对 B SL −0.223°/F30 26→19、LB +0.016° 但 E_pose* 与 F30 改善；多深度输入显示方向性互补价值，单 seed 探索，不自动锁定/关闭 |
| 12-21 | 用户确认补齐 MiDGeom-H seed 2026/2027 | 同一 H 配置，仅覆盖 `EXP_NAME`/`SEED`；GPU 0/1 于 08:08 启动；不从既有权重续训 |
| 12-21 | MiDGeom-H seed 2026/2027 训练完成并自动完成三域测试 | 2026：LB 2.7229°/F30 49，SL 3.3761°/F30 24，SY 0.5950°/F30 3；2027：LB 2.8152°/F30 55，SL 3.2608°/F30 21，SY 0.6077°/F30 6；三 seed 均值 LB 2.759±0.049° / SL 3.299±0.067° / SY 0.600±0.007°；相对 B，SL 三 seed 均改善，LB 仅 2026 改善且 fail30 144→154；未做 paired bootstrap，不自动锁定/关闭 |
| 12-21 | 用户确认开启 MiDGeom-M / MiDGeom-N 两个 v2 单机制正式实验 | M（`MODE mean_delta_projection`，全层平均特征 + 11 个相邻层增量经 12 个独立投影）GPU 0；N（H 前向/损失不变 + 训练期共享 Backbone 分层梯度的主任务引导投影，`GRAD_PROJECTION True`）GPU 1；均以 H 为直接对照、seed 2025 单模型、从头训练，禁止 M+N 组合；17:08 启动；验证脚本 `verify_midgeom_mn.py` 13/13 通过；无结果前不判方向 |
| 12-22 | MiDGeom-O（H + 方向全局外积项）实现、验证、训练与三域测试 | 新增 `gaussian_target_global`（仅 camera + `multi_layer_projection`）、配置 `zznet-S-midgeom-o.yaml` 与 `verify_midgeom_o.py` 9/9；训练/推理参数与 H 不变（23,927,991 / 22,725,003）；seed 2025 训练 01:28–07:41（6.13 h，峰值显存 12,799 MiB）并自动完成三域全量测试：LB 2.9917°/0.06884/F30 58、SL 3.4752°/0.08150/F30 23、SY 0.5916°/F30 3；相对直接对照 H 两真实域全指标退化、仅 SY 改善；`negative`（单 seed 探索，不正式关闭；尺度匹配对照留作后续） |
| 12-22 | dense P（单图表面碎片对应基线）实现、验证、训练与三域全量测试 | 新增独立 `MODE=dense` + `TEST.POSE_PROTOCOL=dense_pnp` 与配置 `zznet-S-dense-p.yaml`；`verify_dense_p.py` 31/31；seed 2025 于 01:38:17 启动、08:49:05 完成 30 epochs（约 7h11m），08:49–09:18 三域测试：LB `E_q*` 7.7210°/F30 4.228%/reject 18，SL 10.7312°/6.091%/14，SY 4.6958°/2.726%/71；相对同 seed H 三域大幅退化，状态 `negative`（单 seed 探索，不宣称显著、不正式关闭）；网格重建数据来源与许可未核实，披露潜在泄漏风险；指标见 `experiments/baseline_s/zznet-S_baseline_v3_dense_p_261222_seed2025/metrics.csv` |
| 12-22 | MiDGeom-M / N seed 2025 训练完成并自动完成三域全量测试 | M：LB 2.7845°/0.06502/F30 51，SL 3.7302°/0.08297/F30 32，SY 0.6193°/F30 4（6h05m）；N：LB 2.8393°/0.06561/F30 53，SL 3.4561°/0.07929/F30 27，SY 0.6149°/F30 4（6h50m）；相对直接对照 H（LB 2.7395°/0.06312/50、SL 3.2610°/0.07482/19、SY 0.5964°/5）三域 E_q* 均退化、两真实域 E_pose*/fail30 均更差；N 梯度冲突仅第 1 epoch 出现（block12 18.0%），第 2–30 epoch 全为 0；单 seed 探索，不自动补 seed、不运行 M+N 组合、不锁定/不关闭 |
| 12-23 | 用户改定方法臂命名 | 后续采用方法系列名 + 机制描述；停止新造单字母代号。历史 `EXP_NAME` / 配置 / 目录不改名。对照表见 `00_Index/glossary.md` |
| 12-24 | MiDGeom-Edge / MiDGeom-PairResidual seed 2025 训练完成并自动完成三域全量测试 | Edge：LB 2.873176°/0.06701/F30 55，SL 3.433747°/0.07796/F30 24，SY 0.617286°/F30 5；PairResidual：LB 2.763739°/0.06594/F30 50，SL 3.496120°/0.08130/F30 24，SY 0.617487°/F30 7；相对直接对照 H seed 2025（LB 2.739549°/0.06312/50、SL 3.261023°/0.07482/19、SY 0.596417°/5）两臂两真实域 `E_q*`/`E_pose*` 均更高；状态均为 `negative`（单 seed 探索，不宣称显著、不锁定、不正式关闭）；当前方法线配方仍为 `zznet_v2`；HIL 为开发域 |
| 12-24 | MiDGeom-PairGeometry / Pair-PairGeometry seed 2025 训练完成并自动完成三域全量测试 | PairGeometry：LB 2.759057°/0.06903/F30 52，SL 3.439015°/0.07739/F30 25，SY 0.608909°/F30 5；相对直接对照 H 两真实域 `E_q*`/`E_pose*`/fail30 均更高，仅 SL `E_t*` 略低，状态 `mixed`。Pair-PairGeometry：LB 2.674912°/0.06340/F30 40，SL 3.512679°/0.07969/F30 27，SY 0.606759°/F30 4；相对直接对照 Pair-T，LB 全指标更好，SL `E_q*` 略高但其余终点更好；相对 Pair-R / H，LB `E_q*` 与 fail30 更好、SL 退化，状态 `mixed`。单 seed 探索，不宣称显著、不锁定、不正式关闭；当前方法线配方仍为 `zznet_v2`；HIL 为开发域 |
| 12-25 | MiDGeom-RotationProjection / Pair-Direction seed 2025 训练完成并自动完成三域全量测试 | RotationProjection：LB 2.769201°/0.06444/F30 48，SL 3.239164°/0.07821/F30 20，SY 0.602275°/F30 6；相对直接对照 H，SL `E_q*` 略低（−0.021859°），但 SL `E_t*`/`E_pose*`/fail30 更差，LB `E_q*`/`E_t*`/`E_pose*` 更差、fail30 50→48，状态 `mixed`。Pair-Direction：LB 3.017968°/0.07130/F30 67，SL 3.601000°/0.08232/F30 28，SY 0.611499°/F30 5；相对直接对照 Pair-R 两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均更差，状态 `negative`。单 seed 探索，不宣称显著、不锁定、不正式关闭；当前方法线配方仍为 `zznet_v2`；HIL 为开发域 |
| 12-26 | Pair-Midpoint / Pair-Complement seed 2025 训练完成并自动完成三域全量测试 | Pair-Midpoint：LB 2.966231°/0.02008/0.07186/F30 69，SL 3.565984°/0.01749/0.07973/F30 24，SY 0.587458°/0.01430/F30 4；相对直接对照 Pair-R 两真实域 `E_t*`/`E_pose*`/`E_q*` 均更差、LB fail30 51→69，仅 SY `E_q*` 略低，状态 `negative`。Pair-Complement：LB 2.805227°/0.01626/0.06522/F30 54，SL 3.367131°/0.01819/0.07696/F30 26，SY 0.604344°/0.01453/F30 4；相对直接对照 Pair-Transport，LB `E_q*` +0.099836° 而 `E_t*`/`E_pose*` 略好，SL 全指标更差（fail30 23→26），相对 Pair-R 两真实域全指标更差，状态 `negative`。单 seed 探索，不宣称显著、不锁定、不正式关闭；当前方法线配方仍为 `zznet_v2`；HIL 为开发域 |
| 12-26 | 用户上调进阶目标 | 进阶目标 `E_q*` 由 ≤2.60° / ≤3.40° 改为 ≤2.00° / ≤3.00°，其余指标与第一阶段目标不变；写入 `README.md` 目标表与 `08_Protocol/research-protocol.md` §6；不锁定、不自动进入下一阶段 |
| 12-26 | MiDGeom-Detail / MiDGeom-CADFeedback seed 2025 训练完成并自动完成三域全量测试 | Detail：LB 2.892398°/0.01720/0.06768/F30 58，SL 3.542738°/0.01784/0.07967/F30 29，SY 0.630867°/0.00421/0.01522/F30 4；相对直接对照 H（LB 2.739549°/0.06312/50、SL 3.261023°/0.07482/19、SY 0.596417°/5）两真实域 `E_q*`/`E_pose*`/fail30 与 LB `E_t*` 均退化，状态 `negative`。CADFeedback：LB 2.900746°/0.01792/0.06854/F30 61，SL 3.113557°/0.01881/0.07315/F30 19，SY 0.610896°/0.00402/0.01468/F30 5；相对 H，SL `E_q*` −0.147466°、`E_pose*` 0.07482→0.07315、fail30 19→19 持平但 `E_t*` 略高，LB 全指标退化、SY `E_q*` 更高，状态 `mixed`。单 seed 探索，不宣称显著、不锁定、不正式关闭；当前方法线配方仍为 `zznet_v2`；HIL 为开发域 |
| 12-27 | 用户确认启动 MiDGeom-CADReadout / MiDGeom-FourierMix seed 2025 训练并自动三域测试 | 两者均 12-26 18:55 启动（GPU 0 / 1），12-27 01:38 / 01:35 完成并自动完成三域全量测试。CADReadout：LB 3.096992°/0.01900/0.07305/F30 69，SL 3.554533°/0.01829/0.08033/F30 28，SY 0.605749°/0.00421/0.01478/F30 6；相对直接对照 H（LB 2.739549°/0.06312/50、SL 3.261023°/0.07482/19、SY 0.596417°/5）三域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`。FourierMix：LB 3.030078°/0.01968/0.07257/F30 66，SL 3.485128°/0.01717/0.07800/F30 25，SY 0.636878°/0.00426/0.01537/F30 8；相对直接对照 `zznet_v2`（LB 2.723277°/0.06347/52、SL 3.483873°/0.07842/26、SY 0.585053°/4），Lightbox 全指标退化、Synthetic 更差，Sunlamp 基本持平（`E_q*` +0.001255°，`E_t*`/`E_pose*`/fail30 微幅改善），状态 `negative`。单 seed 探索，不宣称显著、不锁定、不正式关闭；当前方法线配方仍为 `zznet_v2`；HIL 为开发域 |
| 12-27 | MiDGeom-CADVoting / MiDGeom-CADDecoupled seed 2025 训练完成并完成三域全量测试 | 两者均 12-27 02:57 启动（GPU 1 / 0），09:33 / 09:40 完成并完成三域全量测试。CADVoting：LB 2.928868°/0.01599/0.06711/F30 58，SL 3.292217°/0.01802/0.07548/F30 21，SY 0.610675°/0.00405/0.01471/F30 4；相对直接 parent CADFeedback（LB 2.900746°/0.01792/0.06854/61、SL 3.113557°/0.01881/0.07315/19、SY 0.610896°/0.00402/0.01468/5），LB `E_q*` 略高但其余终点更好，SL 多数退化，SY 基本持平且 fail30 5→4；相对 H 两真实域全指标退化，状态 `mixed`。CADDecoupled：LB 2.761537°/0.01766/0.06586/F30 49，SL 3.383277°/0.01852/0.07757/F30 25，SY 0.618590°/0.00416/0.01496/F30 4；相对 parent，LB 全指标改善，SL 多数退化（仅 `E_t*` 略低），SY `E_q*` 略高且 fail30 5→4；相对 H 两真实域 `E_q*`/`E_t*`/`E_pose*` 更高、仅 LB/SY fail30 略低，状态 `mixed`。单 seed 探索，不宣称显著、不锁定、不正式关闭；当前方法线配方仍为 `zznet_v2`；HIL 为开发域 |
| 12-27 | 用户确认启动 MiDGeom-RotationCompetition seed 2025 训练并自动三域测试 | 13:21 启动（GPU 1，配置 `configs/active/zznet-S-midgeom-rotation-competition.yaml`），19:49:40 完成（约 6h28m）并自动完成三域全量测试（19:49–20:03，rc=0）。LB 2.999053°/0.01734/0.06968/F30 64，SL 3.494621°/0.02281/0.08380/F30 26，SY 0.617380°/0.00408/0.01485/F30 6，reject 0。相对直接对照 MiDGeom-H seed 2025（LB 2.739549°/0.06312/50、SL 3.261023°/0.07482/19、SY 0.596417°/5）三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 均更多；逐帧配对 fail30 LB 救回 13 / 新增 27 / 持续 37、SL 5 / 12 / 14、SY 1 / 2 / 4。训练期 `rotation_ce` 0.207 / `rotation_top1` 0.971 仅支持候选判别任务。状态 `negative`（单 seed 探索，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭）；当前方法线配方仍为 `zznet_v2`；HIL 为开发域 |
| 12-27 | MiDGeom-CrossMatch seed 2025 训练完成并完成三域全量测试 | 13:16 启动（GPU 0，配置 `configs/active/zznet-S-midgeom-cross-match.yaml`），19:56:40 完成（约 6h39m）并完成三域全量测试（19:56–20:07，rc=0）。LB 2.909660°/0.01765/0.06843/F30 63，SL 3.425466°/0.02106/0.08085/F30 23，SY 0.607445°/0.00398/0.01459/F30 5，reject 0。相对直接对照 MiDGeom-H seed 2025（LB 2.739549°/0.06312/50、SL 3.261023°/0.07482/19、SY 0.596417°/5）三域 `E_q*`/`E_t*`/`E_pose*` 均更高、fail30 LB/SL 更多（SY 持平 5→5）；逐帧配对 fail30 LB 救回 14 / 新增 27 / 持续 36、SL 7 / 11 / 12、SY 1 / 1 / 4。训练期 `match_kl` 0.521 仅说明跨视图检索目标可优化。状态 `negative`（单 seed 探索，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭）；当前方法线配方仍为 `zznet_v2`；HIL 为开发域 |
| 12-28 | MiDGeom-RandConv25 / MiDGeom-RandConv75 seed 2025 训练完成并完成三域全量测试 | RandConv25：LB 2.933358°/0.01909/0.07028/F30 57，SL 3.665702°/0.02012/0.08410/F30 30，SY 0.595282°/0.00401/0.01440/F30 4；相对直接对照 MiDGeom-H seed 2025（LB 2.739549°/0.06312/50、SL 3.261023°/0.07482/19、SY 0.596417°/5）两真实域 `E_q*`/`E_t*`/`E_pose*`/fail30 均退化，状态 `negative`。RandConv75：LB 2.728207°/0.01564/0.06326/F30 47，SL 3.347655°/0.01749/0.07591/F30 22，SY 0.638672°/0.00415/0.01529/F30 6；相对 H 仅 LB `E_q*` 略低且 fail30 50→47（救回 19 / 新增 16 / 持续 31）、LB `E_t*`/`E_pose*` 略高，SL 仅 `E_t*` 略低而 `E_q*`/`E_pose*`/fail30 更差，SY 三项与 fail30 均退化，未显示跨域共同收益，状态 `mixed`。单 seed 探索，未做配对 bootstrap / 多 seed / 消融，不宣称显著、不锁定、不正式关闭；当前方法线配方仍为 `zznet_v2`；HIL 为开发域 |
| 12-30 | 用户确认 MiDGeom-H 为 `zznet_v2.2` 基线，并要求把诊断记录入库、清理多余代码 | H 三 seed：`E_q*` 2.759 ± 0.049° / 3.299 ± 0.067°，`E_pose*` 0.06552 / 0.07474，fail30 0.762% / 0.764%。`zznet_v2` MidGeom-B 降为 parent 对照。不自动进入 Stage 5。训练效率诊断见 `04_Diagnostics/training-efficiency.md`；计时作业未完成，三域 `missing` |
| 01-01 | MiDGeom-LayerDecay95 / LayerDecay95-RandConv75 seed 2025 训练完成并完成三域全量测试 | LayerDecay95：LB 2.721564°/0.01560/0.06310/F30 50，SL 3.295001°/0.01636/0.07387/F30 20，SY 0.566957°/0.00398/0.01388/F30 6；相对 H，LB `E_q*` 略低、SL `E_q*` 略高，状态 `mixed`。相对 LayerDecay 0.90，LB 退化收窄，但未保留 SL/SY 收益。组合臂：LB 2.502141°/0.01492/0.05859/F30 35，SL 3.078765°/0.01609/0.06982/F30 19，SY 0.584389°/0.00392/0.01412/F30 3；相对 H 两真实域 `E_q*`/`E_t*`/`E_pose*` 点估计均更好，SL fail30 持平，状态 `mixed`。单 seed，不宣称显著、不锁定、不正式关闭；当前方法线基线仍为 `zznet_v2.2`；HIL 为开发域 |

## 当前开放决策（截至 2026-12-18）

- 锁定 D2-B 或继续 Stage 4 / 切换主假设；
- 是否进入 Stage 5 正式确认（主表、ablation、efficiency、rescued/new failure、hard cases、negative results）；
- 多深度特征融合暂降优先级（用户 12-19，非关闭）；是否正式关闭需用户后续确认；
- 深层整体几何表征方向的最小可证伪 pre-diagnosis 设计；
- Stage 6（Protocol B/C、SHIRT、第二目标）与投稿路线。
