# 基于热图的航天器位姿估计网络

本项目以 SPEED+ 为 benchmark，用热图做航天器位姿估计。主线是 **zznet**：当前已根据 SPNv3 论文复现其 SPNv3-S 模型架构，指标追平论文报告数字，现冻结为改进实验的固定对照。当前证据边界与风险见 [current-state.md](docs/zznet-knowledge/00_Index/current-state.md) 与 [evidence-boundaries.md](docs/zznet-knowledge/08_Protocol/evidence-boundaries.md)，完整研究口径见 [research-protocol.md](docs/zznet-knowledge/08_Protocol/research-protocol.md)，知识索引与方向状态见 [docs/zznet-knowledge/README.md](docs/zznet-knowledge/README.md)。

**研究问题**　给定已知三维结构和单张 RGB 图像，只用合成位姿数据训练，在单次前向、11 点热图解码与 plain EPnP 的推理契约下（Params / FLOPs / 时延如实报告），能否改善关键点定位，从而同时降低 Lightbox / Sunlamp 的平均旋转误差与严重失效率？

## 目标与主张

**阶段目标**（内部算力判据，不是投稿结论；看完 HIL 后不得倒推）：

| 量 | 冻结基线 | 第一阶段目标 | 进阶目标 |
| --- | ---: | ---: | ---: |
| `E_q*`（主） | 3.088° / 4.062° | ≤2.80° / 3.70° | ≤2.00° / 3.00° |
| `E_pose*`（并列） | 0.07147 / 0.09158 | ≤0.065 / 0.085 | ≤0.060 / 0.078 |
| `>30°` 失效率 | 0.964% / 1.433% | 各域降 20% | 各域降 35% |
| 推理规模 | 22.725M | 如实报 Params/FLOPs/时延 | ≤25M（仅小模型子组） |
| 同条件时延增幅 | 待测 | ≤15% | ≤5% |
| 协议 A 覆盖率 | 100% | 100% | 100% |
| 外部验证 | 未见 | SHIRT | SHIRT + 第二目标 |

（数值按 lightbox / sunlamp 排列。进阶目标 `E_q*` 于 2026-12-26 由用户上调为 ≤2.00° / ≤3.00°，其余指标不变；阈值不得看完 HIL 后倒推。）

**主张与证据**　每层主张独立取证，证据不足就收缩：

| 想说什么 | 必须比较什么 | 证据不足时 |
| --- | --- | --- |
| 多点失误与严重失效相关 | 全域交叉表、条件发生率、重复种子 | 只写共现，不写成因 |
| 关键点定位改善 | 同框、同 11 点、同解码，比 PCK / 逐帧 RMSE | 只报位姿收益 |
| 语义或几何监督提供额外信息 | 同骨干、同预算，比二分/普通分割/结构破坏对照 | 只主张辅助监督，或归容量收益 |
| 跨域精度与可靠性同时改善 | 两域全量、配对种子、两个主指标，逐域给区间 | 指明只有哪一域或哪一项有效 |
| 对框偏差更稳健 | 同权重在协议 B 的退化曲线 | 不称整图系统更强 |
| 可迁移到另一轨迹 | 冻结模型逐帧测 SHIRT ROE1/ROE2 | 只支持同目标迁移，不能称跨目标或在轨 |
| 推理更高效 | 同设备、同时延边界，含同预算替代 | 参数少只说明参数少，有取舍要写出代价 |

**数据职责与验证策略**　合成验证集用于方法开发、超参/收敛与合成机制诊断；合成压力集用于验证特定失效机制、解释模型行为，仅作辅助诊断，不具否决权；Lightbox / Sunlamp 用于评价实际跨域效果；SHIRT 是方法冻结后的独立外部验证。方法探索期每个 arm 用单模型（seed 2025）判方向；方法锁定后再统一做多 seed 确认（正式确认用相同 3 个种子，核心结论预排 5 个）。HIL 已用于探针，不是盲测；HIL 标签、图像与统计不进入训练，任何由 HIL 驱动的开发决定须披露。详见 [research-protocol.md](docs/zznet-knowledge/08_Protocol/research-protocol.md) §3。

## 当前状态

SPNv3-S 基线复现已结项（`model_final.pth.tar`，三域零拒识，种子 2025/2026/2027），记录见 [experiments/baseline_s/zznet-S_baseline_v1_261213/](experiments/baseline_s/zznet-S_baseline_v1_261213/)。冻结基线 `zznet_v1`（3.088°/4.062°）与方法线参考 `zznet_v1.1`（`noflip` + `shift`，E_q* 2.9423°/3.9679°、fail30 0.816%/1.230%）作为对照保留。

**当前方法线配方为 `zznet_v2`（MidGeom-B）**：`zznet_v1.9` D2-B + Block 10 训练专用 3D 方向中间层深监督（`configs/active/zznet-S-midgeom-camera.yaml`；辅助头只在训练执行，推理仍为原 Backbone + Heatmap Head，Params 22,725,003 / FLOPs 48,070,150,144，latency `missing`）。三 seed（2025/2026/2027，std 用 ddof=1）结果：E_q* **2.7444 ± 0.0232° / 3.4035 ± 0.0854°**，E_t* 0.01649 / 0.01860，E_pose* **0.06439 / 0.07800**，fail30 **0.712% (144) / 0.884% (74)**，synthetic 0.5969 ± 0.0112°、fail30 0.036% (13)。相对 v1.9 三 seed，Lightbox E_q* 逐 seed 均改善（均值 −0.116°，fail30 0.791%→0.712%）；Sunlamp 均值 −0.021° 但逐 seed 方向不一致（+0.043/+0.034/−0.140°）、E_pose* 均值 0.07800 vs 0.07721 略高；未做配对 bootstrap / 正式多 seed 确认，**不宣称两域稳定共同改善**。

阶段 4 其他已测臂：**D2-B**（v1.9，训练期表面局部曝光增强，三 seed 确认完成，E_q* 2.860 ± 0.043° / 3.425 ± 0.040°，E_pose* 0.06666 / 0.07721）保留为 `zznet_v2` 的 parent recipe 与对照；A（`midgeom_fixed`，固定方向同容量对照）仅 seed 2025 单模型：LB 2.8336°、SL 3.4509°、F30 55/28，未见跨域收益。C1/C2、N2/N3 为 `negative`，K1 为 `paused`，见 [docs/zznet-knowledge/07_Decisions/closed-directions.md](docs/zznet-knowledge/07_Decisions/closed-directions.md)。

| 域 | 样本数 | E_q* ↓（主） | E_t* ↓ | E_pose* ↓ | >30° 占比 | >10° 占比 | 中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 6,740 | **3.088 ± 0.106** | 0.01758 | 0.0715 ± 0.0029 | 0.964% | 3.86% | 1.39° |
| sunlamp | 2,791 | **4.062 ± 0.090** | 0.02070 | 0.0916 ± 0.0003 | 1.433% | 3.75% | 2.06° |
| synthetic（诊断） | 11,994 | 0.601 ± 0.005 | 0.00405 | 0.0145 | — | — | — |
| 论文 S（参照） | 6,740 / 2,791 | 3.044 / 4.371 | 0.016 / 0.020 | 0.069 / 0.097 | — | — | — |

- sunlamp 的 E_q 与 E_pose 均优于论文（−7.1%，t=−6.0）；lightbox 与论文统计上不可分（t=+0.72），点估计高 1.44%，记为「复现达成，lightbox 略高」。
- 均值几乎由尾部撑起：`>10°` 帧占 3.86% / 3.75%，却贡献 42.1% / 40.9% 的 E_q；严重失效事件 `>30°` 占 0.964% / 1.433%。
- 热图集成（仅诊断，不进主表）：lightbox 2.816 / sunlamp 3.725，相对单模型均值各降 8.8% / 8.3%。
- 方法线 `zznet_v1.1` 三 seed（2025/2026/2027，std 用 ddof=1）：lightbox 2.9423 ± 0.1173、sunlamp 3.9679 ± 0.1719、synthetic 0.5775 ± 0.0015；E_pose* 0.06709 / 0.08982。当前配方 `zznet_v2`（MidGeom-B）三 seed：lightbox 2.7444 ± 0.0232、sunlamp 3.4035 ± 0.0854、synthetic 0.5969 ± 0.0112；E_pose* 0.06439 / 0.07800；记录见 [current-state.md](docs/zznet-knowledge/00_Index/current-state.md)、[results-comparison.md](docs/zznet-knowledge/09_Paper/results-comparison.md) 及各 seed 的 `experiments/baseline_s/` 记录。
- 各版本成绩与关闭方向见 [docs/zznet-knowledge/](docs/zznet-knowledge/README.md)。

## 评测口径

主指标 `E_q*`（度）；`E_t*`（归一化平移）与 `E_pose* = e_q*[rad] + ē_t*`（无量纲）并列报告，位姿结论必须同时看平移与综合分数。GT RoI 由真值位姿构造，目标在裁剪框中的位置与尺度已被真值归一化；`E_t*` 仍由关键点定位经 EPnP 解出，并非由裁剪框恒定决定，但它不是全图平移定位能力的独立评测。全图平移能力只在协议 C 评价。HIL 角误差 <0.169° 归零、归一化平移 <0.002173 归零；合成域用原始值。

当前只实现协议 A（GT RoI）+ 标准解算：11 点全用、HIL 峰值 + UDP/DARK、plain EPnP、单次前向，不筛点、不拒识、不用 RANSAC。B（扰动 RoI）、C（预测 RoI）和扩展解算为保留方向，实施前先在实验记录中登记，数字不进主表。

## 架构与环境

DeiT III ViT-S/16（IN-22K→IN-1K），448 输入，11×112×112 热图（σ=2），22,725,003 参数；AdamW 1e-3 / wd 1e-4，30 轮，batch 32，BF16；增强为 RC_mix → DeepAugment CAE → 风格化 → 十选五。细节见 [baseline-s.md](docs/zznet-knowledge/05_Experiments/baseline-s.md)。

环境变量、依赖检查、训练/测试/后台命令与 TensorBoard 服务器启动统一维护在 [docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md](docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md)；此处不再重复 export 块。

依赖见 `requirements.txt`。SPEED+ 在仓库外 `/opt/data/private/SPEED+`，只允许训练/测试进程加载；agent 不直接打开图像、mask 和标签。

## 训练、测试与查看

先按 [server-and-tensorboard.md](docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md) §1 设置环境并以 §2 做导入检查。编排脚本默认只打印命令，加 `--execute` 才执行并写 `single_model.json`；不要直接复制打印出的子命令。

```bash
run_s train --seeds 2025            # 预览命令
run_s train --seeds 2025 --execute  # 正式训练
run_s test --domains lightbox --execute
run_s report                        # 只读汇总
run_s ensemble --execute            # 仅诊断，不进 report
```

直接训练/测试命令、后台包装、续训与 TensorBoard 命令见 [server-and-tensorboard.md](docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md) §3–§5。

- 单卡训练，`DIST.MULTIPROCESSING_DISTRIBUTED` 保持 `False`；续训保留原 `EXP_NAME` 并去掉 `AUTO_RESUME False`。
- zznet-S 权重固定末轮 `model_final.pth.tar`；历史 B 线用 `model_best.pth.tar`。
- 结果目录：`results/tensorboard/<category>/<EXP>/`、`results/tables/<category>/<EXP>/<域>/`；全量标量加 `TRAIN.TENSORBOARD_ALL True`。TensorBoard 标签与面板说明见 [docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md](docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md)。

## 目录

```
configs/active/     主线、诊断与外部评测配置
configs/archive/    已结项实验的 YAML 快照，按线路分组，只读
src/                模型、数据、训练、测试与工具
src/utils/experiment_paths.py   EXP_NAME → 实验/配置/结果目录的映射
experiments/        每次运行的 config.yaml、metrics.csv、notes.md
results/            逐帧结果（tables）、训练标量（tensorboard）、抽查（reference）
docs/zznet-knowledge/            长期知识库（中文正文 + metadata；00_Index … 10_Archive）
docs/zznet-knowledge/00_Index/current-state.md  当前状态、数字与证据边界
docs/zznet-knowledge/10_Archive/ 旧计划、审查、清单、路径对照与完整诊断报告，只读
```

`experiments/`、`configs/`、`results/` 的类别见各自 `INDEX.md`；旧→新路径见 [PATH-MAP_261214.md](docs/zznet-knowledge/10_Archive/history/PATH-MAP_261214.md)。`checkpoints/`、`logs/`、`results/` 不入库；阶段封存副本在 `/opt/data/private/zznet-baseline/`，不再修改。

## 历史

B 线（ViT-B/16）、SPNv2 与两条并入分支的成绩和结论见 [README-B-line_261213.md](docs/zznet-knowledge/10_Archive/history/README-B-line_261213.md) 与 [docs/zznet-knowledge/](docs/zznet-knowledge/README.md)，只作经验参考。旧配置在 `configs/archive/`；B 线权重已删除，无法重放。分割辅助关键点线与前景锁定增强线均为负或持平，原 worktree 已于 2026-12-14 删除。
