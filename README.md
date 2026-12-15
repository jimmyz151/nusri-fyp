# 基于热图的航天器位姿估计网络

本项目以 SPEED+ 为 benchmark，用热图做航天器位姿估计。主线是 **zznet-S-baseline**：以 SPNv3-S 为参照，架构与表 8 指标已对齐并复现完成，现冻结为改进实验的固定对照。后续研究问题、评测约定与阶段判据见 [instruction.md](instruction.md)，候选方法与反证实验见 [IDEAS.md](IDEAS.md)。

**当前研究问题**　给定已知三维结构的航天器和单张 RGB 图像，在约 23M 参数、只用合成位姿数据训练、单次前向且覆盖全部样本的条件下，能否让 11 个关键点的预测更符合刚体几何，从而减少跨域大角度失效，并维持常规样本精度？

当前决策：优先研究训练期方法，推理仍走原解码与 EPnP。`final_pose = eR_HIL [rad] + eT_norm_HIL [-]`，越小越好。协议固定 strict spnv3：全部热图峰值、Huang UDP（像素间隔尺度 + DARK）、plain EPnP，不筛点、不拒识、不用 RANSAC。

**验证策略**　方法筛选阶段以单模型（seed 2025）验证每个 arm，先看方向，不在每个方法臂上重复跑多 seed；方法锁定后再统一安排多 seed 确认（正式确认比较用相同 3 个种子，核心结论预先安排 5 个）。

## 当前状态

S 线复现已结项：固定第 30 轮 `model_final.pth.tar`，三域零拒识，正式登记完成（冻结记录含 seed 2025 / 2026 / 2027 的复现与汇总）。记录见 [experiments/baseline_s/zznet-S_baseline_v1_261213/](experiments/baseline_s/zznet-S_baseline_v1_261213/)。当前方法线版本为 **zznet_v1.1**（冻结基线 v1 + `noflip` + `shift`，单模型 seed 2025 定方向）；阶段 3 已于 2026-12-15 结项（记录见 [docs/history/TODO-zznet-S-stage3_261215.md](docs/history/TODO-zznet-S-stage3_261215.md)），诊断已按 v1.1 重跑，多 seed 确认待方法锁定后统一安排。

| 域 | 样本数 | E_q* ↓（主） | E_t* ↓ | E_pose* ↓ | >30° 占比 | >10° 占比 | 中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 6,740 | **3.088 ± 0.106** | 0.01758 | 0.0715 ± 0.0029 | 0.964% | 3.86% | 1.39° |
| sunlamp | 2,791 | **4.062 ± 0.090** | 0.02070 | 0.0916 ± 0.0003 | 1.433% | 3.75% | 2.06° |
| synthetic（诊断） | 11,994 | 0.601 ± 0.005 | 0.00405 | 0.0145 | — | — | — |
| 论文 S（参照） | 6,740 / 2,791 | 3.044 / 4.371 | 0.016 / 0.020 | 0.069 / 0.097 | — | — | — |

- **主指标 E_q\***（单位度）。E_t*（归一化）与 E_pose*（无量纲）并列报告；位姿级结论必须同时检查平移与综合分数。GT RoI 下平移在构造上由裁剪框决定，E_t* 不作独立判据，论文 §6.2.2 同样只报 E_q。
- 判定：**sunlamp 的 E_q 与 E_pose 都优于论文**（−7.1%，t=−6.0）。**lightbox 与论文统计上不可分**（t=+0.72），但点估计高 1.44%，严格 `≤` 判据不成立，记为「复刻达成，lightbox 略高」。「两域同时低于论文」的原判据未成立，已退役，不再作为后续目标。
- 可靠性主指标是原始角误差 `>30°` 的比例（0.964% / 1.433%）。`>10°` 与 `>150°` 只作分布和机制描述：`>10°` 帧占 3.86% / 3.75%，却贡献 42.1% / 40.9% 的 E_q；中位数仅 1.39° / 2.06°，均值几乎全部由尾部撑起。
- 热图集成（论文 †，仅诊断）已跑：lightbox E_q 2.816、sunlamp 3.725，比单模型均值各降 8.8% / 8.3%；命令是 `run_s ensemble --execute`，结果不进表 8 主口径。
- 方法线当前按单模型结果推进；跨 seed 波动与均值稳定性在方法锁定后统一多 seed 确认，不按目标域挑选种子或轮次。
- 训练期验证切片偏易 19–23%，只能横向比；验收数字一律来自全量测试。

## 当前阶段目标

取自 [instruction.md §6](instruction.md)，均为内部估算力投入的阈值，不是投稿结论。看完 HIL 后不得据此倒推成功标准。按 lightbox / sunlamp 排列。

| 量 | 基线（已冻结） | 第一阶段目标 | 进阶目标 |
| --- | ---: | ---: | ---: |
| `E_q*` | 3.088° / 4.062° | ≤2.80° / 3.70° | ≤2.60° / 3.40° |
| `E_pose*` | 0.07147 / 0.09158 | ≤0.065 / 0.085 | ≤0.060 / 0.078 |
| `>30°` 失效率 | 0.964% / 1.433% | 各域相对下降 20% | 各域相对下降 35% |
| 推理规模（参考） | 22.725M | 如实报告 Params/FLOPs/时延 | ≤25M（仅小模型子组） |
| 同条件时延增幅 | missing（绝对时延未测） | ≤15% | ≤5% |
| 协议 A 标准覆盖率 | 100% | 100% | 100% |
| 外部验证 | 当前快照未见 | SHIRT | SHIRT 加第二目标 |

## 评测协议

主表看 `E_q*`；位姿结论需同时检查 `E_t*` 与 `E_pose*`。单元固定：旋转用度，平移用米，归一化平移无量纲，`E_pose* = e_q*[rad] + ē_t*`。HIL 的角误差严格小于 0.169° 归零，归一化平移严格小于 0.002173 时独立归零；合成域用无星号原始值。实现见 [metrics.py](src/utils/metrics.py) 与 [inference.py](src/engine/inference.py)。

**当前只实现一种输入协议**：A（GT RoI）+ 标准解算，即 11 点全用、UDP/DARK、plain EPnP、单模型单次前向、覆盖全部样本。B（扰动 RoI）、C（预测 RoI）和扩展解算（多候选、加权求解、精化）是保留方向，尚未实现；启用前须在任务单登记，不能混入标准主表。

## 架构

| 组件 | 配置 |
| --- | --- |
| 骨干 | DeiT III ViT-S/16，IN-22K→IN-1K 224 权重，448 前向，28×28 patch token |
| 解码头 | ViTPose 风格：k4 / stride 2 / pad 1，128 mid 通道，无偏置，LayerNorm + GELU，1×1 输出 |
| 热图 | 11×112×112，σ=2，UDP 编码，DARK 亚像素解码 |
| 输入 | 448×448 keypoint RoI，训练 1–1.5× 加 ±10% 中心抖动，测试固定 1.2× |
| 参数量 | 22,725,003（骨干 21,674,496 + 头 1,050,507），对应论文约 22.7M |
| 训练 | AdamW 1e-3 / wd 1e-4 / ε 1e-4，warmup 1 + cosine，30 epoch，batch 32，BF16 |
| 增强 | RC_mix → DeepAugment CAE（p=0.5，按图重抽权重 p=0.05，shift-only 分支 8）→ Ghiasi 风格（p=0.5）→ 表 1 十选五 → ImageNet 归一化 |
| 监督 | 训练标签关闭 RoI 折返（`REFLECT_KEYPOINTS=False`）；σ=2 高斯，空间求和、点和 batch 平均 |

方法线索的约束：评测协议固定（11 点、UDP/DARK、plain EPnP、单模型单次前向，送入解算器的只有 11 张热图），`MODE='research'` 开放骨干、颈、热图头、多任务辅助头、分割与几何监督、自定义损失，推理内部也可使用自身预测的区域特征；参数量与计算量可变化，须如实报告 Params / FLOPs / 时延，≤25M 只作小模型主张的子组条件。若改动点集或求解器，要同时给出原解码下的可比项，无法兼容时单列。k4 是为了对齐论文 22.7M；k2 在相同无偏置配置下只有 21,938,571。头随机初始化由 `VITPOSE_INIT='vitpose'` 固定为 std=0.001。完整依据见 [review.md](review.md)。

## 环境

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
cd /opt/data/private/zznet
$PY -c "import torch, timm, cv2, albumentations; print(torch.__version__, torch.cuda.is_available())"
```

虚拟环境是 `/opt/data/private/venvs/zz_fyp`（`--system-site-packages`）。依赖见 `requirements.txt`。SPEED+ 在仓库外的 `/opt/data/private/SPEED+`，只允许训练/测试进程加载，agent 不直接打开图像、mask 和标签。

S 预训练权重默认用服务器已有的 `.pth`，代码校验 SHA-256；可选 timm `.safetensors`，两条路径不能混用：

```bash
sha256sum -c <<'EOF'
7936e7042985f488f71bc6ba469ce740886783ba13ca674fef5013786a14584f  checkpoints/pretrained/deit3_small_patch16_224_in22k_ft_in1k.pth
EOF
```

## 训练与测试

编排脚本默认只打印命令，加 `--execute` 才执行，并在每个测试目录写入 `single_model.json`。不要直接复制打印出来的子命令，否则会跳过记录步骤。

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
cd /opt/data/private/zznet
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/style-augmentation-master/style-augmentation-master"
run_s() { "$PY" src/tools/zznet_s.py "$@"; }

run_s train --seeds 2025            # 预览命令（方法筛选阶段单模型先跑 seed 2025）
run_s train --seeds 2025 --execute  # 正式训练
run_s test --domains lightbox --execute
run_s report                        # 只读汇总
run_s ensemble --execute            # 仅诊断：热图集成（论文 †），不进 report
```

直接调用入口也可以，但需要自己保证目录和记录：

```bash
$PY src/train.py --cfg configs/active/zznet-S-baseline.yaml \
  EXP_NAME zznet-S_baseline_v1_261213_seed2025 SEED 2025 AUTO_RESUME False VERBOSE True

$PY src/tools/test.py --cfg configs/active/zznet-S-baseline.yaml \
  EXP_NAME zznet-S_baseline_v1_261213_seed2025 VERBOSE True \
  TEST.MODEL_FILE zznet-S_baseline_v1_261213_seed2025/model_final.pth.tar \
  TEST.TEST_CSV lightbox/labels/lightbox.csv
```

- 测试默认权重：`vitpose_vits16` 是 `model_final.pth.tar`，历史 B 配置仍是 `model_best.pth.tar`。
- 单卡 `CUDA_VISIBLE_DEVICES=0`；`DIST.MULTIPROCESSING_DISTRIBUTED` 保持 `False`。续训保留原 `EXP_NAME` 并去掉 `AUTO_RESUME False`。
- 训练标量写在 `results/tensorboard/<category>/<EXP>/`；测试结果写在 `results/tables/<category>/<EXP>/<域>/`。
- TensorBoard 默认只写关键曲线；需要全部标量时在训练命令末尾加 `TRAIN.TENSORBOARD_ALL True`。

```bash
env -u LD_LIBRARY_PATH tensorboard --logdir results/tensorboard \
  --port 6006 --bind_all --reload_interval 5
```

端口 6006 被占用时换 `--port 6007`。只贴当前实验用
`--logdir_spec 当前:results/tensorboard/<EXP>`。服务器上先开 SSH 隧道再在本机看：
`ssh -L 6006:localhost:6006 <server>`，然后浏览器打开 `http://localhost:6006`。

## 目录

```
configs/active/     可用的配置：主线、集成诊断、SHIRT 评测
configs/archive/    已结项实验的 YAML 快照，按线路分组，只读
src/                模型、数据、训练、测试与工具
src/utils/experiment_paths.py   EXP_NAME → 实验/配置/结果目录的映射
experiments/        每次运行的 config.yaml、metrics.csv、notes.md，按线路分组
results/            逐帧结果（tables）、训练标量（tensorboard）、抽查（reference）
docs/knowledge/     各线路的经验归纳与已关闭方向
docs/history/       旧计划、审查、路径对照（PATH-MAP_261214.md），只读
instruction.md      研究路线、评测约定与阶段判据
IDEAS.md            研究假设与候选实验
TODO.md             唯一的现行任务单
review.md           S 线实现审查与证据边界
```

`experiments/`、`configs/`、`results/` 的类别见各自 `INDEX.md`；旧→新路径见
[docs/history/PATH-MAP_261214.md](docs/history/PATH-MAP_261214.md)。
`checkpoints/`、`logs/`、`results/` 不入库。

阶段封存副本在仓库外 `/opt/data/private/zznet-baseline/`：只含 S 线冻结基线权重、
结果、日志、配置与文档，目录结构与 2026-12-14 之前的布局一致，不再修改。

## 历史

B 线（ViT-B/16）、SPNv2 各方向和历史分支的成绩与结论已移到
[docs/history/README-B-line_261213.md](docs/history/README-B-line_261213.md)，
归纳见 [docs/knowledge/baseline-b.md](docs/knowledge/baseline-b.md)，只作经验参考，不是本主线的验收对象。
旧配置在 `configs/archive/`，旧 EfficientDet / ConvNeXt / 分割 / ODR 代码已删除。
B 线权重已于 2026-12-14 删除，`checkpoints/` 只留 S 线冻结基线权重与 `pretrained/`，B 线无法重放，只能按归档配置重训。

2026-12-14 并入的两条分支：

- 分割辅助关键点线（22 个实验、8 个探针，ViT-B/16）：普通分割、表面特征融合、
  布局排序、镜像重排、局部精修、换骨干、LoRA 全部为负或持平。归纳见
  [docs/knowledge/keypoints-line.md](docs/knowledge/keypoints-line.md)。
- 前景锁定增强线（FG_LOCK）：lightbox E_pose 0.65279，对照 0.06139，叫停。
  归纳见 [docs/knowledge/preprocess-line.md](docs/knowledge/preprocess-line.md)。

两条分支的权重未保留（原 `keypoints/`、`preprocess/` worktree 已于 2026-12-14 删除），本仓库只保存记录与结果，重评需重训。
