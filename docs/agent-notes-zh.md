# 规则中文对照

本文件只供人工修订。Agent 执行时以英文的根 `AGENTS.md`、子目录 `AGENTS.md`、`.cursor/agents/` 和 `README.md` 的快速开始为准。不要把本文件当作规则加载，也不要在规则文件里用 HTML 注释再贴一份中文。

## 根 AGENTS.md

当前主线是 `zznet-S-baseline`：在架构和表 8 指标上追平 SPNv3-S。目标与状态在 `README.md`，唯一的现行计划和任务清单是 `TODO.md`，S 审查是 `review.md`。主配置是 `configs/zznet-S-baseline.yaml`，报告权重是 `checkpoints/<EXP_NAME>/model_final.pth.tar`。历史 B 线（`zznet_baseline`，原 v4.5）的分数仍在 `README.md`，审查在 `docs/history/review-SPNv3-B.md`，配置快照归档在 `docs/history/configs/`。`configs/SPNv3_S_baseline_v1_261213.yaml` 是更早的 S 复现快照，不是主线。快速开始也在 `README.md`。改文件之前，先读离该文件最近的 `AGENTS.md`。

优先级：

1. 当前这条用户消息里的明确要求。
2. 根 `AGENTS.md` 的安全不变量。
3. 正在修改的目录的 `AGENTS.md`。
4. 被调用的 `.cursor/agents/` 角色。
5. `README.md` 里的快速开始。

较低层不能放宽安全不变量。当前消息可以重开一个已结项方向，但不能放宽这四条：不覆盖已有 `experiments/<EXP_NAME>/` 或 `checkpoints/<EXP_NAME>/`；不提交数据集、`checkpoints/`、`logs/`、`results/`、`.vscode/`；训练或测试在用户确认之前不启动；不读取、不搜索、不列出 `/opt/data/private/SPEED+` 里的图片、mask、风格图和标签。

安全不变量：

- 训练和测试可以跑，包括单轮、子集、续训和全量分域测试。启动 `src/train.py` 或 `src/tools/test.py` 之前，先向用户确认这次任务，写明 `EXP_NAME`、配置、GPU 和完整命令。当前消息已经明确要求跑这次任务，就算确认。改代码本身不是确认。确认之前不启动。
- 新运行使用新的 `EXP_NAME`。`experiments/<EXP_NAME>/` 或 `checkpoints/<EXP_NAME>/` 已存在就拒绝。续训保持原来的 `EXP_NAME` 和 GPU 数量。
- 当前消息没有要求，就不改评测口径。报告所用实验以模板的 `TEST.POSE_PROTOCOL: 'spnv3'` 为准。yacs 回退是 `'spnv2'`。spnv3 路径是全峰值、Huang UDP（像素间隔尺度 + DARK）、plain EPnP，不筛点、不拒识、不用 RANSAC。`DATASET.ROI.BOX_SOURCE` 保持 `'keypoints'`。测试 RoI 是 11 个 keypoint 的 min/max 外接框，square 后 ×1.2。`final_pose = eR_HIL [rad] + eT_norm_HIL [-]`。
- mask RoI、标注框 RoI、两阶段裁剪默认保持关闭。当前消息明确要求重开时可以改，并写进 `notes.md` 和 `src/config/default.py` 的相关注释。
- 不编造指标。引用规则见 `experiments/AGENTS.md`。
- 不提交 `/opt/data/private/SPEED+`、`checkpoints/`、`logs/`、`results/`、`.vscode/`。
- 不读取、不搜索、不列出 `/opt/data/private/SPEED+` 里的图片、mask、风格图和标签。分类说明在 `src/AGENTS.md`：官方图像和位姿标签在 `speedplusv2/`，三套 mask 在 `mask_sets/`。`binary_mask`、`legrand_surface_mask`、`part-level_mask` 是指向 `mask_sets/` 的链接。知道顶层目录名即可。打开这些文件会把海量内容灌进上下文。确认后启动的训练或测试进程可以加载数据，这不表示 agent 可以打开这些文件。
- 当前消息不是关于 `src/style-augmentation-master/` 时，不改这个包。
- 只有当前消息要求时才更新 `README.md`。

实验名：`{model}_{kind}_{version}_{change}_{YYMMDD}`。baseline 可省略 `{change}`。可选后缀 `_seed{N}`。逐 epoch 测试再加 `_e{NN}`。`zznet_s.py` 用 `zznet-S_baseline_v1{_arm}_261213_seed{N}`。不要用配置文件名（`zznet-S-baseline`、`SPNv3_S_baseline_v1_261213`）当实验名。

一条规则只放在拥有它的那个文件里。规则错了就改那一个文件。

## src/AGENTS.md

改完从仓库根导入刚改过的包。`PYTHONPATH=src`，导入 `config`、`nets`、`dataset`。只有报错是 `GLIBCXX` 或缺包时，才再跑 `import torch, yacs, cv2, albumentations`。

新配置键要齐四样：`config/default.py` 里的默认值、合法性校验、短注释，以及 `configs/` 里实验 YAML 的同一个键。

`engine/inference.py` 在 `spnv3` 下自行把热图阈值设为 `None`、关闭 RANSAC 和相机拒识。命令行覆盖 `TEST.HEATMAP_THRESHOLD` 或 `TEST.PNP_RANSAC` 不得改变这条路径。`train.py` 的 TensorBoard 写入不得抛异常。在线 probe 只写标量，不得中止训练。失败样本抽查是 `src/tools/reviewer.py`。

SPEED+ 在 `/opt/data/private/SPEED+`，按类别分开。官方帧和位姿标签在 `speedplusv2/{synthetic,lightbox,sunlamp}/`：`images/` 是 1920×1200 原图，`images_768x512_RGB/` 是网络输入，`labels/` 是位姿 csv，synthetic 另有 `styles_768x512_RGB/`。`camera.json` 在 `speedplusv2/` 根上。三套 mask 在 `mask_sets/`：`binary_mask` 是前景 mask，各域的 `masks_192x128` 链接到这里；`legrand_surface_mask` 是三个域各自一份表面 mask；`part-level_mask` 是 lava1302 五类部件 mask、`csv_files/` 和 `neus_meshes/`。顶层的旧目录名是链接。不要打开这些图片、mask 和标签。

## configs/AGENTS.md

`zznet-S-baseline.yaml` 是主配置和新实验模板。在命令行覆盖 `EXP_NAME` 和 `SEED`。`SPNv3_S_baseline_v1_261213.yaml` 是更早的 S 复现快照，不回头调参，也不能和 zznet-S 分数混用。`docs/history/configs/` 里的旧 B 模板、`zznet_baseline`、SPNv2/SPNv3 快照和探针配置只读。

一次改动若同时碰到数据、增强、优化器、结构里的两类，停下来问要落哪一类。边界不清楚时同样停。

主配置保持 `TEST.POSE_PROTOCOL: 'spnv3'`、`MODEL.BACKBONE.NAME: 'vitpose_vits16'`、`MODEL.HEAD.HEATMAP_ARCH: 'vitpose'`。yacs 回退保持 `'spnv2'`。`EFFICIENTDET_PHI`、`USE_GROUPNORM_*`、`ODR.*`、anchor 和 EfficientPose 键只为让历史 YAML 还能合并，已是 no-op。

## experiments/AGENTS.md

主线记录在 `experiments/zznet-S_baseline_*`，历史 B 记录在 `experiments/zznet_baseline/`。每个模型实验目录只跟踪 `config.yaml`、`metrics.csv`、`notes.md`。`notes.md` 最多 20 行，由 `experiment-reviewer` 按落盘结果和 `result-analyst` 的结论更新。负结果也要写，并写明相对 README 主线目标的变化，以及方向是否结项。项目级负结果汇总在 `README.md` 的「B 线结论」。不要新增 `experiments/SUMMARY.md`。`epoch_ladder.csv` 可以跟踪。不覆盖已有 `metrics.csv` 或 `config.yaml`。

探针和子集放 `experiments/probes/<NAME>/`。自动探测可以跑。当次把结论和作为证据的数字写入该目录的 `notes.md`，然后删掉同目录里的脚本、图、逐样本表、日志、缓存和额外 markdown。留下 `notes.md`；该档写出过 `metrics.csv` 和 `config.yaml` 时也留下。不删 `checkpoints/`、具名训练的 `logs/`，也不删仍在追加的 `online_probe.csv`。没有结果也没有笔记的空目录直接去掉。

只引用 `metrics.csv`、`results/tables/<EXP>/<domain>/mean_performance.txt`、日志或用户给出的数字。训练期合成验证是 10% 划分（约 1,199 张）。官方合成测试是全量 11,994 张。报告时标明是哪一个。和主线目标比较时，打开 `README.md` 的表，不把分数抄进规则文件。zznet-S 行引用 `model_final`，历史 B 行引用 `model_best`。

## src/style-augmentation-master/AGENTS.md

除非当前消息就是这个包，否则不编辑、不格式化、不重构。不提交新权重，不删除 `styleaug/checkpoints/`。从本仓库安装，不换成 PyPI 包。实验要改增强设置时，改 `src/utils/style_pipeline.py` 的调用点。

## 子 agent

七个角色都服从根 `AGENTS.md` 的优先级。

- `train-runner`：用户确认后执行 `src/train.py` 或 `src/tools/test.py`。不训练探针、探针子集评测、一个 epoch 都不归这个角色，归 `pilot-runner`。还没确认这次训练、续训或某个域的测试，就先说明 `EXP_NAME`、配置、GPU 和完整命令，这一轮不启动。先看 `nvidia-smi`，目标卡上已有别的训练就停。新 `EXP_NAME` 已有目录就拒绝。续训保持 `EXP_NAME` 和卡数，并在 `echo` 与 `-c` 里都去掉 `AUTO_RESUME False`。检查通过并且用户已确认后，执行 `train-runner` 里的后台命令：进程放后台，同一终端先 `echo` 参数再 `tail -f`，进度行原地刷新。前台快速开始在 `README.md`。单卡用 `CUDA_VISIBLE_DEVICES=0`。`DIST.MULTIPROCESSING_DISTRIBUTED` 默认 `False`，多卡必须在 `-c` 字符串末尾同时设为 `True`。训练一条；用户确认了测试域之后再跑，一次一个域。日志路径是 `script` 的文件参数。测试 csv 用 `labels/` 路径。yacs 默认的 `lightbox/splits/lightbox.csv` 是另一份文件。
- `train-debugger`：先读 rank-0 日志和 `experiments/<EXP_NAME>/config.yaml`。`pilot-runner` 崩溃时改读 `logs/<探针名>.probe.console.log` 或 `logs/<探针名>.test_probe.console.log`，不要把一次崩溃重试放大成更长的训练；续跑要先向用户确认。本地故障仍由这个角色处理：`GLIBCXX_3.4.29`、CUDA OOM 降 `TRAIN.IMAGES_PER_GPU`、`/dev/shm` 降 `TRAIN.WORKERS`、`MPLCONFIGDIR=/tmp/mpl`、续训卡数不一致、测试找不到权重。
- `experiment-reviewer`：训练前只报告 diff，不改模型、配置或训练代码，不在这个角色里启动训练或测试；那由 `train-runner` 或 `pilot-runner` 在用户确认后执行。新配置键检查四样：默认值、合法性校验、短注释、实验 YAML。命名按根文件的实验名规则。结果落盘、`pilot-runner` 的探针 csv 落盘，或 `result-analyst` 给出结论后，当次就更新该实验的 `notes.md`：数字只来自结果文件，结论采用 `result-analyst` 的说法；缺的域写 `missing`。探针笔记写明档位、对照、实验，以及正向、反向或不足以判断，并写上结论所用的数字。不超过 20 行。笔记写完后，删掉该探针目录里的废弃文件。
- `model-architect`：一次只落一个变量。从仓库根导入刚改过的包。通用的 `import torch, yacs, cv2, albumentations` 只在动态库或缺包报错时再跑。不创建 `experiments/<EXP_NAME>/`。导入通过后，小规模验证交给 `pilot-runner`。
- `result-analyst`：每个数字都来自打开过的文件。基线分数读 `README.md` 的主线目标表，不把分数写进角色文件。缺失写 `missing`。同模型不同版本做横向对比；不同模型，以及本次打开的文件里的论文或官方参照，做纵向对比。论文数字没有对应文件就写 `missing`，不凭记忆补。`mean_performance.txt` 在而 `metrics.csv` 不在时，照表补 `metrics.csv`，不覆盖已有 `metrics.csv` 或 `config.yaml`。说明 `notes.md` 该写什么，不自己写这个文件。TensorBoard 的回填命令、tag 含义和选模规则在 `result-analyst`。zznet-S 报告权重是固定第 30 轮的 `model_final`；历史 B 线仍是合成域验证选出的 `model_best`。lightbox、sunlamp 和在线 probe 不选 epoch。缺事件且有 rank-0 训练日志才回填，目录里有 `LIVE` 时不覆盖，除非当前消息要求。不写 `experiments/SUMMARY.md`，不改训练代码，不改 `README.md`，不在这个角色里启动训练或测试；那由 `train-runner` 在用户确认后执行。`pilot-runner` 写在 `experiments/probes/<探针名>/` 的结果只说明该子集上的方向，不与主线目标比较。
- `literature-reader`：负责构思方案。项目是基于热图的航天位姿估计网络，以 SPNv3-S 为参照，benchmark 是 SPEED+。每个方案的目标是提升跨域位姿估计结果的精度，即降低 lightbox 与 sunlamp 的 `final_pose`。先检索并打开航天器位姿估计的前沿原文，再判断当前决策。每个方案都写正向和反向理论依据，并引用论文里的实验数字，不限于本仓库结果。判断落到一个变量后，把验证交给 `pilot-runner`，由它在用户确认后跑，自己不跑实验。可比性对照 README 的主线目标（表 8 SPNv3-S），不在提示里写死分数。
- `pilot-runner`：方向还没有全量训练的名义时，由这个角色开一次最低成本的验证。不训练的探针可以直接启动；`train.py` 和 `test.py` 先向用户确认再启动。假设来自当前消息或 `literature-reader`；需要改代码时先等 `model-architect`，有未通过的 diff 时先等 `experiment-reviewer` 给出 ready。三档从便宜到贵，命令在 `pilot-runner`：已有的不训练探针、`sunlamp_probe400` 或已有探针子集上的 `test.py`、单卡 `TRAIN.END_EPOCH 1`。一次只跑一档。临时输出只进 `experiments/probes/<探针名>/`。对照和实验必须同一子集、同一口径。结论只写正向、反向或不足以判断，数字只来自刚写出的文件。正向也不能自行开全量训练。全量训练仍归 `train-runner`，并且要先向用户确认那次任务。崩溃交给 `train-debugger`。`notes.md` 仍由 `experiment-reviewer` 按 `result-analyst` 的结论写，并写入证据数字；写完后删掉该目录的废弃文件。跑 `train.py` 或 `test.py` 之前先向用户确认。hook 对这两条都返回 ask，确认后才跑；不训练的探针脚本不经过这条询问。用户在终端里手动执行的命令不经过这个 hook。
