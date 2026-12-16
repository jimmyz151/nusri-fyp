# 基于热图的航天器位姿估计网络

本项目以 SPEED+ 为 benchmark，用热图做航天器位姿估计。主线是 **zznet**：当前已根据 SPNv3论文复现其 SPNv3-S 模型架构，指标追平论文报告数字，现冻结为改进实验的固定对照。候选假设见 [IDEAS.md](docs/IDEAS.md)，当前任务见 [TODO.md](docs/TODO.md)，证据边界见 [review.md](docs/review.md)，完整研究口径见 [research-protocol.md](docs/knowledge/research-protocol.md)。

**研究问题**　给定已知三维结构和单张 RGB 图像，在约 23M 参数、只用合成位姿数据训练、单次前向且覆盖全部样本的条件下，能否改善关键点定位，从而同时降低 Lightbox / Sunlamp 的平均旋转误差与严重失效率？

## 目标与主张

**阶段目标**（内部算力判据，不是投稿结论；看完 HIL 后不得倒推）：

| 量 | 冻结基线 | 第一阶段目标 | 进阶目标 |
| --- | ---: | ---: | ---: |
| `E_q*`（主） | 3.088° / 4.062° | ≤2.80° / 3.70° | ≤2.60° / 3.40° |
| `E_pose*`（并列） | 0.07147 / 0.09158 | ≤0.065 / 0.085 | ≤0.060 / 0.078 |
| `>30°` 失效率 | 0.964% / 1.433% | 各域降 20% | 各域降 35% |
| 推理规模 | 22.725M | 如实报 Params/FLOPs/时延 | ≤25M（仅小模型子组） |
| 同条件时延增幅 | 待测 | ≤15% | ≤5% |
| 协议 A 覆盖率 | 100% | 100% | 100% |
| 外部验证 | 未见 | SHIRT | SHIRT + 第二目标 |

（数值按 lightbox / sunlamp 排列。）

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

**验证策略**　方法筛选期每个 arm 用单模型（seed 2025）判方向；方法锁定后再统一做多 seed 确认（正式确认用相同 3 个种子，核心结论预排 5 个）。HIL 已用于探针，不是盲测；不得按 HIL 选权、选种子或调阈值。SHIRT 封存至方法冻结。详见 [research-protocol.md](docs/knowledge/research-protocol.md)。

## 当前状态

SPNv3-S 基线复现已结项（`model_final.pth.tar`，三域零拒识，种子 2025/2026/2027），记录见 [experiments/baseline_s/zznet-S_baseline_v1_261213/](experiments/baseline_s/zznet-S_baseline_v1_261213/)。当前方法线版本为 **zznet_v1.1**（冻结基线 v1 + `noflip` + `shift`，单模型 seed 2025 定方向）；seed 2026/2027 已补齐训练与三域测试（2026-12-16），三 seed 均值 E_q* 2.9423°/3.9679°、fail30 0.816%/1.230%，相对冻结基线 −4.7%/−2.3%，但逐 seed 方向不一致且两域仍高于第一阶段目标；阶段 4 表面一致性 C1/C2 已否决关闭，下一主假设待选。

| 域 | 样本数 | E_q* ↓（主） | E_t* ↓ | E_pose* ↓ | >30° 占比 | >10° 占比 | 中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 6,740 | **3.088 ± 0.106** | 0.01758 | 0.0715 ± 0.0029 | 0.964% | 3.86% | 1.39° |
| sunlamp | 2,791 | **4.062 ± 0.090** | 0.02070 | 0.0916 ± 0.0003 | 1.433% | 3.75% | 2.06° |
| synthetic（诊断） | 11,994 | 0.601 ± 0.005 | 0.00405 | 0.0145 | — | — | — |
| 论文 S（参照） | 6,740 / 2,791 | 3.044 / 4.371 | 0.016 / 0.020 | 0.069 / 0.097 | — | — | — |

- sunlamp 的 E_q 与 E_pose 均优于论文（−7.1%，t=−6.0）；lightbox 与论文统计上不可分（t=+0.72），点估计高 1.44%，记为「复现达成，lightbox 略高」。
- 均值几乎由尾部撑起：`>10°` 帧占 3.86% / 3.75%，却贡献 42.1% / 40.9% 的 E_q；严重失效事件 `>30°` 占 0.964% / 1.433%。
- 热图集成（仅诊断，不进主表）：lightbox 2.816 / sunlamp 3.725，相对单模型均值各降 8.8% / 8.3%。
- 方法线 `zznet_v1.1` 三 seed（2025/2026/2027，std 用 ddof=1）：lightbox 2.9423 ± 0.1173、sunlamp 3.9679 ± 0.1719、synthetic 0.5775 ± 0.0015；E_pose* 0.06709 / 0.08982。记录见 [review.md](docs/review.md) 阶段 5 及各 seed 的 `experiments/baseline_s/zznet-S_baseline_v1_noflip_shift_261213_seed*/notes.md`。
- 各版本成绩与关闭方向见 [docs/knowledge/](docs/knowledge/INDEX.md)。

## 评测口径

主指标 `E_q*`（度）；`E_t*`（归一化平移）与 `E_pose* = e_q*[rad] + ē_t*`（无量纲）并列报告，位姿结论必须同时看平移与综合分数；GT RoI 下 `E_t*` 由裁剪框决定，不作独立判据。HIL 角误差 <0.169° 归零、归一化平移 <0.002173 归零；合成域用原始值。

当前只实现协议 A（GT RoI）+ 标准解算：11 点全用、HIL 峰值 + UDP/DARK、plain EPnP、单次前向，不筛点、不拒识、不用 RANSAC。B（扰动 RoI）、C（预测 RoI）和扩展解算为保留方向，实施前先在 TODO 登记，数字不进主表。

## 架构与环境

DeiT III ViT-S/16（IN-22K→IN-1K），448 输入，11×112×112 热图（σ=2），22,725,003 参数；AdamW 1e-3 / wd 1e-4，30 轮，batch 32，BF16；增强为 RC_mix → DeepAugment CAE → 风格化 → 十选五。细节见 [baseline-s.md](docs/knowledge/baseline-s.md)。

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
cd /opt/data/private/zznet
$PY -c "import torch, timm, cv2, albumentations; print(torch.__version__, torch.cuda.is_available())"
```

依赖见 `requirements.txt`。SPEED+ 在仓库外 `/opt/data/private/SPEED+`，只允许训练/测试进程加载；agent 不直接打开图像、mask 和标签。预训练权重已校验 SHA-256：

```bash
sha256sum -c <<'EOF'
7936e7042985f488f71bc6ba469ce740886783ba13ca674fef5013786a14584f  checkpoints/pretrained/deit3_small_patch16_224_in22k_ft_in1k.pth
EOF
```

## 训练、测试与查看

编排脚本默认只打印命令，加 `--execute` 才执行并写 `single_model.json`；不要直接复制打印出的子命令。

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
cd /opt/data/private/zznet
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/style-augmentation-master/style-augmentation-master"
run_s() { "$PY" src/tools/zznet_s.py "$@"; }

run_s train --seeds 2025            # 预览命令
run_s train --seeds 2025 --execute  # 正式训练
run_s test --domains lightbox --execute
run_s report                        # 只读汇总
run_s ensemble --execute            # 仅诊断，不进 report
```

也可直接调用：

```bash
$PY src/train.py --cfg configs/active/zznet-S-baseline.yaml \
  EXP_NAME zznet-S_baseline_v1_261213_seed2025 SEED 2025 AUTO_RESUME False VERBOSE True

$PY src/tools/test.py --cfg configs/active/zznet-S-baseline.yaml \
  EXP_NAME zznet-S_baseline_v1_261213_seed2025 VERBOSE True \
  TEST.MODEL_FILE zznet-S_baseline_v1_261213_seed2025/model_final.pth.tar \
  TEST.TEST_CSV lightbox/labels/lightbox.csv
```

- 单卡训练，`DIST.MULTIPROCESSING_DISTRIBUTED` 保持 `False`；续训保留原 `EXP_NAME` 并去掉 `AUTO_RESUME False`。
- zznet-S 权重固定末轮 `model_final.pth.tar`；历史 B 线用 `model_best.pth.tar`。
- 结果目录：`results/tensorboard/<category>/<EXP>/`、`results/tables/<category>/<EXP>/<域>/`；全量标量加 `TRAIN.TENSORBOARD_ALL True`。

```bash
env -u LD_LIBRARY_PATH tensorboard --logdir results/tensorboard \
  --port 6006 --bind_all --reload_interval 5
```

端口占用换 `--port 6007`；只看当前实验加 `--logdir_spec 当前:results/tensorboard/<EXP>`。本机查看先 `ssh -L 6006:localhost:6006 <server>`。

## 目录

```
configs/active/     主线、诊断与外部评测配置
configs/archive/    已结项实验的 YAML 快照，按线路分组，只读
src/                模型、数据、训练、测试与工具
src/utils/experiment_paths.py   EXP_NAME → 实验/配置/结果目录的映射
experiments/        每次运行的 config.yaml、metrics.csv、notes.md
results/            逐帧结果（tables）、训练标量（tensorboard）、抽查（reference）
docs/knowledge/     各线路经验、关闭方向与研究协议（英文，agent 用）
docs/history/       旧计划、审查、路径对照，只读
IDEAS.md            假设池
TODO.md             当前任务单
review.md           S 线实现审查与证据边界
```

`experiments/`、`configs/`、`results/` 的类别见各自 `INDEX.md`；旧→新路径见 [PATH-MAP_261214.md](docs/history/PATH-MAP_261214.md)。`checkpoints/`、`logs/`、`results/` 不入库；阶段封存副本在 `/opt/data/private/zznet-baseline/`，不再修改。

## 历史

B 线（ViT-B/16）、SPNv2 与两条并入分支的成绩和结论见 [README-B-line_261213.md](docs/history/README-B-line_261213.md) 与 [docs/knowledge/](docs/knowledge/INDEX.md)，只作经验参考。旧配置在 `configs/archive/`；B 线权重已删除，无法重放。分割辅助关键点线与前景锁定增强线均为负或持平，原 worktree 已于 2026-12-14 删除。
