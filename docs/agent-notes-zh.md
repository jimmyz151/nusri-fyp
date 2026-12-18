# 规则中文对照

本文件只供人工修订。Agent 执行时以英文的根 `AGENTS.md`、子目录 `AGENTS.md`、`.cursor/agents/` 和 `README.md` 的快速开始为准。不要把本文件当作规则加载，也不要在规则文件里用 HTML 注释再贴一份中文。

## 根 AGENTS.md

当前主线是 `zznet-S-baseline`：架构和表 8 指标已追平 SPNv3-S，复现已结项（冻结记录含 seed 2025/2026/2027），S 线冻结为方法研究的固定对照。研究协议在 `docs/knowledge/research-protocol.md`，目标与主张在 `README.md`，假设池在 `IDEAS.md`，唯一的现行计划和任务清单是 `TODO.md`，S 审查与证据边界是 `review.md`。主配置是 `configs/active/zznet-S-baseline.yaml`，报告权重是 `checkpoints/<EXP_NAME>/model_final.pth.tar`。历史 B 线（`zznet_baseline`，原 v4.5）的分数在 `docs/history/README-B-line_261213.md`，审查在 `docs/history/review-SPNv3-B.md`，配置快照归档在 `configs/archive/`。`configs/archive/legacy_spnv3/SPNv3_S_baseline_v1_261213.yaml` 是更早的 S 复现快照，不是主线。快速开始也在 `README.md`。改文件之前，先读离该文件最近的 `AGENTS.md`。

`docs/knowledge/research-protocol.md` 只给研究约束，不授权训练、测试、改协议或读原始数据。新协议须另建实验；现有实验、权重和历史都保留。

优先级：

1. 当前这条用户消息里的明确要求。
2. 根 `AGENTS.md` 的安全不变量。
3. 正在修改的目录的 `AGENTS.md`。
4. 被调用的 `.cursor/agents/` 角色。
5. `README.md` 里的快速开始。

较低层不能放宽安全不变量。当前消息可以重开一个已结项方向，但不能放宽这四条：不覆盖已有 `experiments/<category>/<EXP_NAME>/` 或 `checkpoints/<EXP_NAME>/`；不提交数据集、`checkpoints/`、`logs/`、`results/`、`.vscode/`；训练或测试在用户确认之前不启动；不读取、不搜索、不列出 `/opt/data/private/SPEED+` 里的图片、mask、风格图和标签。

安全不变量：

- 训练和测试可以跑，包括单轮、子集、续训和全量分域测试。启动 `src/train.py` 或 `src/tools/test.py` 之前，先向用户确认这次任务，写明 `EXP_NAME`、配置、GPU 和完整命令。当前消息已经明确要求跑这次任务，就算确认。改代码本身不是确认。确认之前不启动。
- 新运行使用新的 `EXP_NAME`。`experiments/<category>/<EXP_NAME>/` 或 `checkpoints/<EXP_NAME>/` 已存在就拒绝。续训保持原来的 `EXP_NAME` 和 GPU 数量。
- 当前消息没有要求，就不改评测口径。报告所用实验以模板的 `TEST.POSE_PROTOCOL: 'spnv3'` 为准。yacs 回退是 `'spnv2'`。spnv3 路径是全峰值、Huang UDP（像素间隔尺度 + DARK）、plain EPnP，不筛点、不拒识、不用 RANSAC。`DATASET.ROI.BOX_SOURCE` 保持 `'keypoints'`。测试 RoI 是 11 个 keypoint 的 min/max 外接框，square 后 ×1.2。
- mask RoI、标注框 RoI、两阶段裁剪默认保持关闭。当前消息明确要求重开时可以改，并写进 `notes.md` 和 `src/config/default.py` 的相关注释。
- 不编造指标。引用规则见 `experiments/AGENTS.md`。
- 不读取、不搜索、不列出 `/opt/data/private/SPEED+` 里的图片、mask、风格图和标签。分类说明在 `src/AGENTS.md`：官方图像和位姿标签在 `speedplusv2/`，三套 mask 在 `mask_sets/`。知道顶层目录名即可。确认后启动的训练或测试进程可以加载数据，这不表示 agent 可以打开这些文件。
- 当前消息不是关于 `src/style-augmentation-master/` 时，不改这个包。
- 只有当前消息要求时才更新 `README.md`。

研究约束（来自 `docs/knowledge/research-protocol.md`，数字冲突时以它为准，实测结果以 `notes.md` / `metrics.csv` 为准）：

- 指标单位：`E_q*` 用度，是主精度；`E_t*` 是归一化平移；`E_pose* = eR_HIL [rad] + eT_norm_HIL [-]` 无量纲。三项都要报；位姿结论必须同时检查平移和综合分数。GT RoI 下 `E_t*` 由裁剪框决定，不作独立判据。
- 可靠性：预定严重失效事件是原始角误差 `>30°`（`fail30`）。`>10°`、`>90°`、`>150°` 只作分布和机制描述。不得用「去掉若干帧」倒推成功标准，也不得看完 HIL 再调目标。
- 推理契约：单次前向，11 点全用，沿用原热图解码和 plain EPnP，送入解算器的只有 11 张热图。`MODE='research'` 开放骨干、颈、热图头、多任务辅助头、损失与推理内部预测区域特征；参数量与计算量可变化，须如实报 Params / FLOPs / 时延，≤25M 只作小模型主张的子组条件。改点集或求解器要给原解码下的可比项，或单列。
- 协议：当前只实现 A（GT RoI）+ 标准解算。B（扰动 RoI）、C（预测 RoI）和扩展解算都未实现，先登记再实现，数字不混入标准主表。
- 数据角色：HIL 已作过探针，不是盲测。下一阶段先用合成验证集和固定扰动集筛方法，方法筛选期每个 arm 单模型（seed 2025）验证，方法锁定后预先登记主方案、对照和确认种子，再统一报 HIL。HIL 标签、图像、统计量不进训练。不得按 HIL 选权、选种子或调阈值。
- 阶段推进：每个阶段是持续优化循环，不是只找一个创新点验证成功；单个正结果、达标或关闭一个假设都不自动结束阶段或进入下一阶段。是否留在当前阶段继续迭代、换假设、锁定方法或进入下一阶段，由用户在当前消息中明确确认；agent 可以建议，但不得自行推进阶段。
- 种子与统计：方法筛选阶段每个 arm 先用单模型（seed 2025）判方向；方法锁定后再统一安排多 seed 确认，正式确认比较用相同 3 个种子，核心结论预先安排 5 个。逐 seed 报原值和差值；训练波动用样本标准差、分母 n−1。旧表 `ddof=0` 保留，比较时重算。连续指标按 filename 做配对 bootstrap（固定种子，10,000 次，报差值与 95% 区间）。二元逐帧事件可用精确 McNemar，重复种子不扩样本量。多域多终点要预定义检验族并做 Holm。
- 外部验证：SHIRT（ROE1/ROE2）封存至方法冻结，之后固定权重逐帧测试，不微调不滤波。它同为硬件在环，不能支持跨目标或在轨主张。SPEED-UE-Cube 是第二目标重训，只证明可迁移。不在盘上的数字写 `missing`，不估算；失败、拒识、非有限输出计入失败，禁止填零误差。

文档同步清单（`docs/knowledge/research-protocol.md` §7）：改根目录、`src`、`configs`、`experiments` 的 `AGENTS.md` 或 `.cursor/agents/` 角色时，逐项核对创新权限、指标单位、外部验证和种子规则（方法筛选期单模型 seed 2025，方法锁定后多 seed 确认；正式确认用相同 3 个种子）。

记录刷新：训练、测试或评测结束的同一轮刷新 `TODO.md`（§0 状态、相关阶段行、已关闭假设）、`review.md`（判定、决策表、当前数字、风险）、`experiments/<category>/<EXP_NAME>/notes.md` 与 `metrics.csv`。`TODO.md` 只放未完成项：做完就删，证据移到 `docs/history/` 或 `review.md`，不得长成流水账。方法线记录在 `E_q*`、`E_t*`、`E_pose*` 旁加 `fail30`。缺失写 `missing`。刷新归 `experiment-reviewer`，不授权启动任务。

实验名：`{model}_{kind}_{version}_{change}_{YYMMDD}`。baseline 可省略 `{change}`。可选后缀 `_seed{N}`。逐 epoch 测试再加 `_e{NN}`。`zznet_s.py` 用 `zznet-S_baseline_v1{_arm}_261213_seed{N}`。不要用配置文件名（`zznet-S-baseline`、`SPNv3_S_baseline_v1_261213`）当实验名。

一条规则只放在拥有它的那个文件里。规则错了就改那一个文件。

## src/AGENTS.md

改完从仓库根导入刚改过的包。`PYTHONPATH=src`，导入 `config`、`nets`、`dataset`。只有报错是 `GLIBCXX` 或缺包时，才再跑 `import torch, yacs, cv2, albumentations`。

新配置键要齐四样：`config/default.py` 里的默认值、合法性校验、短注释，以及 `configs/` 里实验 YAML 的同一个键。

数字口径：`E_q*` 用度，`E_t*` 归一化，`E_pose*` 无量纲；`heat_eR` / `heat_eT` / `heat_pose` 是中间量，不能直接对表 8。`heat_fail30` 是原始角误差 `>30°` 的占比，是预定严重失效事件；`>10/90/150°` 只是描述。逐帧 `.mat` 保存原始角误差，其他阈值重算，不估算。拒识、解算失败和非有限输出计入分母，不填零。

`engine/inference.py` 在 `spnv3` 下自行把热图阈值设为 `None`、关闭 RANSAC 和相机拒识。命令行覆盖 `TEST.HEATMAP_THRESHOLD` 或 `TEST.PNP_RANSAC` 不得改变这条路径。`train.py` 的 TensorBoard 写入不得抛异常。在线 probe 只写标量，不得中止训练。失败样本抽查是 `src/tools/reviewer.py`。

方法线改动：沿用报告用推理路径（11 点、112×112 热图、UDP/DARK、plain EPnP），`MODE='research'` 开放骨干、颈、头、多任务辅助头与损失，并允许推理内部预测区域特征；参数量与计算量可变化，须报 Params / FLOPs / 时延，≤25M 只作小模型主张的子组条件。辅助头若在推理时保留，其成本计入报告；若移除，在 `notes.md` 写明。改点集或求解器要给原解码可比项或单列。改训练预算（轮数、batch、分辨率、视图）要先做等成本对照。协议 A + 标准解算是唯一已实现组合；B/C 与扩展解算尚未实现，实现前先登记，数字不进标准主表。辅助监督只能来自合成真值；HIL 标签、图像、统计量不进训练。

SPEED+ 在 `/opt/data/private/SPEED+`，按类别分开。官方帧和位姿标签在 `speedplusv2/{synthetic,lightbox,sunlamp}/`：`images/` 是 1920×1200 原图，`images_768x512_RGB/` 是网络输入，`labels/` 是位姿 csv，synthetic 另有 `styles_768x512_RGB/`。`camera.json` 在 `speedplusv2/` 根上。三套 mask 在 `mask_sets/`：`binary_mask` 是前景 mask，各域的 `masks_192x128` 链接到这里；`legrand_surface_mask` 是三个域各自一份表面 mask；`part-level_mask` 是 lava1302 五类部件 mask、`csv_files/` 和 `neus_meshes/`。顶层的旧目录名是链接。不要打开这些图片、mask 和标签。

## configs/AGENTS.md

`zznet-S-baseline.yaml` 是主配置和新实验模板。在命令行覆盖 `EXP_NAME` 和 `SEED`。`SPNv3_S_baseline_v1_261213.yaml` 是更早的 S 复现快照，不回头调参，也不能和 zznet-S 分数混用。`configs/archive/` 里的旧 B 模板、`zznet_baseline`、SPNv2/SPNv3 快照和探针配置只读。

一次改动若同时碰到数据、增强、优化器、结构里的两类，停下来问要落哪一类。边界不清楚时同样停。

主配置保持 `TEST.POSE_PROTOCOL: 'spnv3'`、`MODEL.BACKBONE.NAME: 'vitpose_vits16'`、`MODEL.HEAD.HEATMAP_ARCH: 'vitpose'`。yacs 回退保持 `'spnv2'`。`EFFICIENTDET_PHI`、`USE_GROUPNORM_*`、`ODR.*`、anchor 和 EfficientPose 键只为让历史 YAML 还能合并，已是 no-op。

主配置的含义是协议 A（GT RoI）+ 标准解算，不能当 B 或 C 的模板。方法线运行保持报告用推理路径，`MODE='research'` 开放模型设计，须报 Params / FLOPs / 时延（基线 22,725,003）。B、C 和扩展解算在主配置里没有键，只在登记过的实验里另建配置。预算变化是新变量，要另建配置并做等成本对照。辅助头可以训练期打开；推理时保留的头计入成本，移除的头在 `notes.md` 写明。

## experiments/AGENTS.md

记录按线路分组：主线在 `experiments/baseline_s/`，历史 B 在 `experiments/baseline_b/`，`legacy_spnv2`、`legacy_spnv3`、`line_keypoints`、`line_preprocess` 与 `probes/` 各成一组，类别表见 `experiments/INDEX.md`。每个模型实验目录只跟踪 `config.yaml`、`metrics.csv`、`notes.md`。`notes.md` 最多 20 行，由 `experiment-reviewer` 按落盘结果和 `result-analyst` 的结论更新。负结果也要写，并写明相对 README 主线目标的变化，以及方向是否结项。项目级负结果汇总在 README 的历史段。不要新增 `experiments/SUMMARY.md`。`epoch_ladder.csv` 可以跟踪。不覆盖已有 `metrics.csv` 或 `config.yaml`。

`notes.md` 模板含协议行（A + 标准解算）和种子行；指标行是 `E_q* [deg]`、`E_t*`、`E_pose*`、`fail30`、`reject`、`n`。没跑的域保留一行写 `missing`，不删行、不填零。`fail30` 是原始角误差 `>30°` 的占比。

主线记录必须逐域全量（lightbox、sunlamp、synthetic 各按完整划分）。方法筛选阶段每个 arm 用单模型（seed 2025）并标注 single-model；子集、单 epoch 标探索性。不得按 HIL 选权重、种子、epoch 或阈值；HIL 在方法固定后统一报一次，若用它挑选，要在 `notes.md` 披露并把该数据标成开发域。方法锁定后统一做多 seed 确认，正式确认比较用相同 3 个种子，核心结论 5 个；逐 seed 值和差值进 `metrics.csv`，并写明均值和 `ddof`。外部检查（SHIRT、SPEED-UE-Cube）固定权重逐帧跑，不微调不滤波，单独目录记录，不作跨目标或在轨结论。

探针和子集放 `experiments/probes/<category>/<NAME>/`（分类由 `src/utils/experiment_paths.py` 的 `probe_category_of()` 决定）。自动探测可以跑。当次把结论和作为证据的数字写入该目录的 `notes.md`，然后删掉同目录里的脚本、图、逐样本表、日志、缓存和额外 markdown。留下 `notes.md`；该档写出过 `metrics.csv` 和 `config.yaml` 时也留下。不删 `checkpoints/`、具名训练的 `logs/`，也不删仍在追加的 `online_probe.csv`。没有结果也没有笔记的空目录直接去掉。

只引用 `metrics.csv`、`results/tables/<category>/<EXP>/<domain>/mean_performance.txt`、日志或用户给出的数字。训练期合成验证是 10% 划分（约 1,199 张）。官方合成测试是全量 11,994 张。报告时标明是哪一个。和主线目标比较时，打开 `README.md` 的表，不把分数抄进规则文件。zznet-S 行引用 `model_final`，历史 B 行引用 `model_best`。

## src/style-augmentation-master/AGENTS.md

除非当前消息就是这个包，否则不编辑、不格式化、不重构。不提交新权重，不删除 `styleaug/checkpoints/`。从本仓库安装，不换成 PyPI 包。实验要改增强设置时，改 `src/utils/style_pipeline.py` 的调用点。

## 子 agent

七个角色都服从根 `AGENTS.md` 的优先级。

- `train-runner`：用户确认后执行 `src/train.py` 或 `src/tools/test.py`。不训练探针、探针子集评测、一个 epoch 都不归这个角色，归 `pilot-runner`。还没确认这次训练、续训或某个域的测试，就先说明 `EXP_NAME`、配置、GPU 和完整命令，这一轮不启动。先看 `nvidia-smi`，目标卡上已有别的训练就停。新 `EXP_NAME` 已有目录就拒绝。续训保持 `EXP_NAME` 和卡数，并在 `echo` 与 `-c` 里都去掉 `AUTO_RESUME False`。执行后台命令并 `tail -f`。单卡用 `CUDA_VISIBLE_DEVICES=0`。`DIST.MULTIPROCESSING_DISTRIBUTED` 默认 `False`。日志路径是 `script` 的文件参数。测试 csv 用 `labels/` 路径。
- `train-debugger`：先读 rank-0 日志和 `experiments/<category>/<EXP_NAME>/config.yaml`。`pilot-runner` 崩溃时改读 `logs/<探针名>.probe.console.log` 或 `logs/<探针名>.test_probe.console.log`，不要把一次崩溃重试放大成更长的训练；续跑要先向用户确认。本地故障仍由这个角色处理：`GLIBCXX_3.4.29`、CUDA OOM 降 `TRAIN.IMAGES_PER_GPU`、`/dev/shm` 降 `TRAIN.WORKERS`、`MPLCONFIGDIR=/tmp/mpl`、续训卡数不一致、测试找不到权重。
- `experiment-reviewer`：训练前只报告 diff，不改模型、配置或训练代码，不在这个角色里启动训练或测试。审查项含：只改一个变量；方法线送入解算器的仍是 11 张热图，须报 Params / FLOPs / 时延（≤25M 仅小模型子组）；B/C 与扩展解算须已登记且不混入主表；辅助监督只来自合成真值、不按 HIL 选权。新配置键检查四样。命名按根文件的规则。结果落盘后当次更新该实验的 `notes.md`：数字只来自结果文件，结论采用 `result-analyst` 的说法；指标行含 `E_q*`、`E_t*`、`E_pose*`、`fail30`；缺的域写 `missing`。探针笔记写明档位、对照、实验，以及正向、反向或不足以判断，并写上结论所用的数字。不超过 20 行。笔记写完后，删掉该探针目录里的废弃文件。
- `model-architect`：一次只落一个变量。从仓库根导入刚改过的包。通用的 `import torch, yacs, cv2, albumentations` 只在动态库或缺包报错时再跑。不创建 `experiments/<category>/<EXP_NAME>/`。导入通过后，小规模验证交给 `pilot-runner`。
- `result-analyst`：每个数字都来自打开过的文件。基线分数读 `README.md` 的阶段目标表，不把分数写进角色文件。缺失写 `missing`。单位：`E_q*` 用度，`E_t*` 归一化，`E_pose*` 无量纲；另报 `fail30`，拒识和失败留在 `n` 里。均值写明 `ddof`（旧表 0，新表 1）。方法筛选阶段每个 arm 按单模型（seed 2025）报告；方法锁定后做多 seed 确认，正式确认比较用相同 3 个种子、核心结论 5 个。同模型不同版本做横向对比；不同模型，以及本次打开的文件里的论文或官方参照，做纵向对比。论文数字没有对应文件就写 `missing`，不凭记忆补。`mean_performance.txt` 在而 `metrics.csv` 不在时，照表补 `metrics.csv`，不覆盖已有文件。说明 `notes.md` 该写什么，不自己写。zznet-S 报告权重是 `model_final`；历史 B 线仍是 `model_best`。lightbox、sunlamp 和在线 probe 不选 epoch。缺事件且有 rank-0 训练日志才回填，目录里有 `LIVE` 时不覆盖，除非当前消息要求。`pilot-runner` 写在 `experiments/probes/<category>/<探针名>/` 的结果只说明该子集上的方向，不与主线目标比较。
- `literature-reader`：负责构思方案。项目是 ViT-S/16 热图航天位姿网络，参照 SPNv3-S，benchmark 是 SPEED+。每个方案的目标是降低 lightbox 与 sunlamp 的 `E_q*` 和 `>30°` 比例，`E_t*` 与 `E_pose*` 并列检查。方案是方法线改动：单次前向、11 点全用、原解码与 plain EPnP，送入解算器的只有 11 张热图；`MODE='research'` 开放模型设计，须报 Params / FLOPs / 时延，≤25M 只作小模型子组条件；改点集或求解器须给原解码可比项或单列。先检索并打开前沿原文，再判断当前决策。每个方案都写正向和反向理论依据，并引用论文里的实验数字，不限于本仓库结果。可比性对 README 的阶段目标与论文参照行。需要目标域选权、选种子或调阈值的方案不可采；SHIRT 封存至冻结。判断落到一个变量后，把验证交给 `pilot-runner`，自己不跑实验。
- `pilot-runner`：方向还没有全量训练的名义时，由这个角色开一次最低成本的验证。不训练的探针可以直接启动；`train.py` 和 `test.py` 先向用户确认再启动。假设来自当前消息或 `literature-reader`；要动的指标是 `E_q*`、`>30°` 比例或机制统计。需要改代码时先等 `model-architect`。三档从便宜到贵：已有的不训练探针、`sunlamp_probe400` 或已有探针子集上的 `test.py`、单卡 `TRAIN.END_EPOCH 1`。一次只跑一档。子集评测与报告运行同协议；合成压力集仅作辅助诊断，不具否决权，也不单独支持迁移结论。不得按真实域探针结果选权重、种子、epoch 或阈值。临时输出只进 `experiments/probes/<category>/<探针名>/`。结论只写正向、反向或不足以判断，数字只来自刚写出的文件。正向也不能自行开全量训练。
