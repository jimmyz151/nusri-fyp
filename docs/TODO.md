# zznet-S 现行任务单

2026-12-15 · 只保留当前任务，完成即清出并归档到 [history/](history/)。研究协议见 [research-protocol.md](knowledge/research-protocol.md)，假设池见 [IDEAS.md](IDEAS.md)，实现审查与证据边界见 [review.md](review.md)。主配置 [../configs/active/zznet-S-baseline.yaml](../configs/active/zznet-S-baseline.yaml)，编排脚本 [../src/tools/zznet_s.py](../src/tools/zznet_s.py)。

> **当前版本 `zznet_v1.1`**：冻结基线 `v1`（`zznet-S_baseline_v1_261213` 三 seed）＋ `noflip`（`AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP=True`）＋ `shift`（`AUGMENT.DEEPAUGMENT.SHIFT_ONLY=False`），由单模型 `noflip_shift`（seed 2025）方向结果确定。阶段 0–3 已结项，记录见 [history/](history/)（[阶段 3 结项](history/TODO-zznet-S-stage3_261215.md)）。

## 0 · 状态

| 项目 | 状态 |
| --- | --- |
| 阶段 0–3 · 基线 / 协议 / 诊断 / 简单对照 | ✅ 已结项（[归档](history/INDEX.md)） |
| 阶段 4 · 核心方法 | 🟡 C1/C2、N2-A（v1.4）、N3-A（v1.5）已否决关闭；K1（L4 弱增强集成教师普通热图蒸馏）已代码登记，待前置诊断/训练确认 |
| 阶段 5 · 确认性比较 | 🟡 `zznet_v1.1` 三 seed 测试已补齐：E_q* 2.9423° / 3.9679°（F30 0.816% / 1.230%），相对冻结基线 −4.7% / −2.3%；方法未锁定，正式确认待阶段 4 选定主假设 |
| 阶段 6 · 泛化（协议 B、SHIRT、第二目标） | ⬜ |
| 阶段 7 · 投稿 | ⬜ |

## 1 · 当前任务：阶段 4 · K1 弱增强集成教师普通热图蒸馏（2026-12-17 登记）

当前方法线版本 `zznet_v1.1`；上一轮已关闭方向：C1/C2 表面一致性、N2-A `mdfuse`、N3-A `msfuse2`（记录见 [history/](history/INDEX.md)）。本轮从 P2（三 seed 集成在 clean、固定压力集、2048 过曝+阴影集上均降低平均误差，2048 压力集 F30 25–27→19）和 P4（集成教师在 clean/train_aug/overexpose_shadow 下平均角误差均优于单 seed 均值，但完整训练增强降低教师可靠性）出发，按 **L4** 做 K1：冻结 v1.1 seed 2025/2026/2027 教师，干净训练裁剪视图上的三热图算术均值监督完整 v1.1 增强视图的学生；`L_total = (L_gt + 0.1 L_kd)/1.1`，学生从官方 DeiT III-S/16 预训练初始化，架构/轮数/batch/优化器/学习率/增强不变，单模型 seed 2025 方向筛选；不引入自适应权重、门控、温度、特征蒸馏、EMA 或新结构，不改推理协议。假设、K0–K5 预留与否决条件见 [IDEAS.md](IDEAS.md#l4)。

- [ ] 先按用户确认运行 K1 前置诊断 `src/tools/diag_k1_precheck.py`（合成训练 512 帧固定抽样：随机训练 RoI 下教师/集成关键点误差与热图 MSE、裁剪比例/偏移分层、框外点监督、可见/遮挡/附件点误差、峰值/宽度分布、GT/KD 梯度范数/余弦/加权贡献、教师开销），不启动任何训练或 HIL 评测。
- [ ] 前置诊断通过后再按用户确认启动 K1 训练（`configs/active/zznet-S-k1-kd.yaml`，seed 2025，30 轮，单卡，`model_final`）；K0 对照为现有 `zznet-S_baseline_v1_noflip_shift_261213_seed2025` 同配方纯 GT；若 K1 正向，再补登记等训练成本纯 GT 对照与 K5 单教师对照后再归因，不通过 HIL 调参。
- [ ] 未确认前不启动训练、数据诊断或评测；不覆盖任何已有实验；不改 `README.md`。

**种子策略**　方法筛选阶段每个 arm 先做单模型（seed 2025）验证，按单模型结果判断方向，不提前补第二/第三个种子；方法锁定后再统一安排多 seed 确认（正式比较用相同 3 个种子，核心结论预先安排 5 个），届时补跑缺失种子，不覆盖已有单模型记录。

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/style-augmentation-master/style-augmentation-master"
unset LD_LIBRARY_PATH
run_s() { "$PY" src/tools/zznet_s.py "$@"; }

# K1 前置诊断（未启动；等待用户确认）
$PY src/tools/diag_k1_precheck.py --cfg configs/active/zznet-S-k1-kd.yaml \
  --frames 512 --grad-frames 32 --out results/diagnostics/k1_precheck

# K1 训练（未启动；等待用户确认；EXP_NAME 已在 config 中）
CUDA_VISIBLE_DEVICES=0 $PY src/train.py --cfg configs/active/zznet-S-k1-kd.yaml \
  AUTO_RESUME False VERBOSE True

# K1 测试（训练结束后另行确认；协议 A + 标准解算不变）
$PY src/tools/test.py --cfg configs/active/zznet-S-k1-kd.yaml \
  EXP_NAME zznet-S_baseline_v1.6_k1kd_261217_seed2025 VERBOSE True
```

## 2 · 后续阶段

阶段定义与完成条件见 [research-protocol.md](knowledge/research-protocol.md) §7。

| 阶段 | 工作 |
| --- | --- |
| 4 · 核心方法 | 从 IDEAS 选一个可证伪主假设，先做最小对照再决定是否全量 |
| 5 · 确认性比较 | 方法锁定并冻结版本后统一做多 seed 确认，再跑主表、消融、效率、修复与新增失败、困难案例与负结果 |
| 6 · 泛化 | 先协议 B 与 SHIRT，再按论文主张选择协议 C 与第二目标 |
| 7 · 投稿 | 航天应用方向补检测、轨迹与工程约束；视觉方向补跨目标、机制与同预算强对照 |

## 3 · 对照设计（阶段 4）

一次只改一个主变量。判读只看 `E_q*`，`E_pose*` 与 `E_t*` 同步记录；只改 E_t 不动 E_q 的 arm 直接记无效。已测过或已关闭的对照与理由见 [阶段 3 结项记录](history/TODO-zznet-S-stage3_261215.md)。

| 组 | 改动 | 需要排除的解释 |
| --- | --- | --- |
| C1 / C2 | 简单强对照、单项核心方法 | 额外参数、增加训练视图、普通难例加权是否足够 |
| C3 | 核心方法去除关键结构或置乱语义 | 几何先验是否真的参与改进 |
| C4 | 仅组合单独有效且作用互补的两项 | 2×2 交互，单独报告训练开销 |
| S | 固定权重，替换框来源或解算器 | 分离模型、检测与后处理的贡献，不混入标准主表 |

## 4 · 服务器速查

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/style-augmentation-master/style-augmentation-master"
unset LD_LIBRARY_PATH
run_s() { "$PY" src/tools/zznet_s.py "$@"; }
```

- 2 × RTX 5090 31.4 GiB，128 核 / 503 GB；训练 350–360 ms/batch（约 520 s/轮）。同条件时延按 [research-protocol.md](knowledge/research-protocol.md) §6 另行测量。
- 权重：S `.pth` 88,301,517 B / `7936e704…14584f`；CAE `ef321b18…a3e0250`。哈希核对与标签审计命令见 [README.md](../README.md) 与 [zznet_s_261213_manifest.txt](zznet_s_261213_manifest.txt)。
- 训练、测试命令与目录约定见 [README.md](../README.md)；`run_s` 默认只打印命令，正式执行加 `--execute`。
- SHIRT 外部验证（封存至方法冻结）：`preprocess` 已生成标签，`shirt_eval.py prepare/check/run` 分别做生成、几何核对与固定权重评测；`run --execute` 另需 `--frozen`。标签与哈希见 [清单](shirtv1_261214_manifest.md)。
- 统计与判读规则（配对 bootstrap、ddof、McNemar、Holm、不得按 HIL 筛选）见 [research-protocol.md](knowledge/research-protocol.md) §5。

## 5 · 已归档

阶段 0–3 的全部记录已移入 [history/INDEX.md](history/INDEX.md)；当前待补：`find src -name '*.py' | sha256sum` 的代码树 hash 尚未写进 [zznet_s_261213_manifest.txt](zznet_s_261213_manifest.txt)。
