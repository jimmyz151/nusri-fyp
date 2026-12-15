# zznet-S 现行任务单

2026-12-15 · 只保留当前任务，完成即清出并归档到 [history/](history/)。研究路线与评测约定见 [instruction.md](instruction.md)，假设池见 [IDEAS.md](IDEAS.md)，实现审查与证据边界见 [review.md](review.md)。主配置 [../configs/active/zznet-S-baseline.yaml](../configs/active/zznet-S-baseline.yaml)，编排脚本 [../src/tools/zznet_s.py](../src/tools/zznet_s.py)。

## 0 · 状态

| 项目 | 状态 |
| --- | --- |
| 阶段 0 · 基线冻结（复现结项） | ✅ 已结项，记录见 [复现结项记录](history/TODO-zznet-S-repro_261214.md) |
| 阶段 1 · 协议登记 | ✅ 已结项（[记录](history/TODO-zznet-S-stage1_261214.md)） |
| 阶段 2 · 诊断 | ✅ 2026-12-14 快照（对齐、压力集、S1、S2；近侧视复核见 [报告 §8](diagnostics/README.md)） |
| **阶段 3 · 简单对照（B0–B3）** | 🟡 **进行中 · 单模型验证：B1 `noflip`、B2 `keep`、A1 `shift`、组合 `noflip_shift` 已出单模型结果（两域 E_q* 优于 B0 及单项，F30 与 E_pose* 优于 B0、不劣于单项，方向为正）；GPU 1 运行 `attw`（权重 3.0）；轻量 `attw12`（权重 1.2）已备配置，待确认后启动** |
| 阶段 4 · 核心方法 | ⬜ |
| 阶段 5 · 确认性比较 | ⬜ |
| 阶段 6 · 泛化（协议 B、SHIRT、第二目标） | ⬜ |
| 阶段 7 · 投稿 | ⬜ |

## 1 · 当前任务：阶段 3 · 简单对照（B0–B3）

协议、终点、种子、预算与失败处理已登记，见 [阶段 1 结项记录](history/TODO-zznet-S-stage1_261214.md)。诊断结论：K1 不优先、S2 已关闭、背面点无结构性退化；下一步优先 A1（`shift`）与附件点定向 S1。补充近侧视复核（[报告 §8](diagnostics/README.md)）：全量干净近侧视零 F30，固定 2,048 帧 `overexpose_shadow` 上近侧视图像级 F30 7.81% vs 其余 1.56%（RR 5.0，Fisher p=1.09e-4），但失败均为多点共同失败（18 次事件中 16 次 J6，另 2 次 5 点 >10 px）。

**种子策略**　方法筛选阶段每个 arm 先做单模型（seed 2025）验证，按单模型结果判断方向，不提前补第二/第三个种子；方法锁定后再统一安排多 seed 确认（正式比较用相同 3 个种子，核心结论预先安排 5 个），届时补跑缺失种子，不覆盖已有单模型记录。

- [x] 协议登记：A 主表冻结；B 扰动清单与 C 检测器/缓存框规则已登记，未实现，数字不进主表。
- [ ] B1 `noflip`：单模型（seed 2025）已训练并测试（记录见 experiments）；方向为正，不提前补种子，留待方法锁定后统一多 seed 确认；记录真实触发率与出界率。
- [ ] B2 `keep`：单模型（seed 2025）已训练并测试；两域方向不一致，暂不推进，不补种子。
- [ ] B3 `noflip_keep`：仅在单项有效或交互假设成立时跑；先单模型。
- [x] 组合 `noflip_shift`（B1+A1）：单模型（seed 2025）已训练并测试；lightbox E_q* 2.8151°/sunlamp 3.7980°，F30 50/29，两域均优于 B0 与单项但 sunlamp 未达加性叠加，记录见 `experiments/baseline_s/zznet-S_baseline_v1_noflip_shift_261213_seed2025/`；不提前补种子。
- [ ] A1 `shift`：`SHIFT_ONLY=False` 单变量诊断，单模型（seed 2025）已训练并测试；判读只看 `E_q*` / `fail30`，`E_t*` 与 `E_pose*` 同步记录；不提前补种子。
- [x] 近侧视失效复核：全量干净 `.mat` 分层 + 固定 2,048 帧 `overexpose_shadow` 压力复核 → [报告 §8](diagnostics/README.md)。
- [ ] 附件重加权 `attw`（Attachment Reweighting，S1-Attachment 第一组简单对照）：单模型（seed 2025）训练中（GPU 1，PID 255727）。配置 `configs/active/zznet-S-attw.yaml`；唯一方法变量 `MODE research` + `MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT 3.0`（附件点 8–10 相对 MSE 权重 3×，按权重和归一化保持整体损失尺度）。假设：附件点压力下定位最弱，提高其监督权重可缩小附件组误差并改善位姿；否决：附件组误差不降，或可见点/位姿 `E_q*`、`fail30` 退化。只作简单对照，不是结构方法主张。
- [ ] 轻量附件重加权 `attw12`：配置 `configs/active/zznet-S-attw12.yaml`，唯一方法变量 `MODE research` + `MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT 1.2`（附件点 8–10 = 1.2，其余 = 1.0，按权重均值归一化；seed 2025、数据增强、评测协议与 baseline 完全一致）。待确认后启动单模型训练。重点比较附件点 8–10 与机身点 0–7 的 DARK/峰定位均值、PCK@10、整体 J6、F30 与 `E_q*`。预注册否决：附件点改善但整体位姿性能未改善，或机身点出现明显退化，则暂停并重审策略与诊断结论的匹配性，暂不继续增大权重（3.0 仅作强权重参照，不支持因附件改善而继续上调）。
- [ ] 记录：每个 arm 落盘 `notes.md`、`metrics.csv`，带协议行、种子行、`fail30` 列，不覆盖已有目录。

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/style-augmentation-master/style-augmentation-master"
unset LD_LIBRARY_PATH
run_s() { "$PY" src/tools/zznet_s.py "$@"; }

# 单模型阶段命令示例：每个 arm 只跑 seed 2025
run_s train --arm noflip --seeds 2025 --execute
run_s test --arm noflip --domains lightbox sunlamp synthetic --execute
run_s report --arm noflip
```

## 2 · 后续阶段

阶段定义与完成条件见 [instruction.md](instruction.md) 第 7 节。

| 阶段 | 工作 |
| --- | --- |
| 2 · 诊断 | 复核逐帧证据：区分多点冲突、近翻转与候选缺失；先在合成压力集重现 |
| 3 · 简单对照 | B0 原线、B1 `noflip`、B2 `keep`、B3 组合；记录真实触发率与出界率 |
| 4 · 核心方法 | 从 IDEAS 选一个可证伪主假设，先做最小对照再决定是否全量 |
| 5 · 确认性比较 | 方法锁定并冻结版本后统一做多 seed 确认，再跑主表、消融、效率、修复与新增失败、困难案例与负结果 |
| 6 · 泛化 | 先协议 B 与 SHIRT，再按论文主张选择协议 C 与第二目标 |
| 7 · 投稿 | 航天应用方向补检测、轨迹与工程约束；视觉方向补跨目标、机制与同预算强对照 |

## 3 · 对照设计（阶段 3–4）

一次只改一个主变量。判读只看 `E_q*`，`E_pose*` 与 `E_t*` 同步记录；只改 E_t 不动 E_q 的 arm 直接记无效。

| 组 | 改动 | 需要排除的解释 |
| --- | --- | --- |
| B0 | 原 S 线 | 对齐已有结果 |
| B1 / B2 / B3 | `noflip`、`keep`、两者组合 | CAE 潜变量全局翻转、框外点或交互效应 |
| C1 / C2 | 简单强对照、单项核心方法 | 额外参数、增加训练视图、普通难例加权是否足够 |
| C3 | 核心方法去除关键结构或置乱语义 | 几何先验是否真的参与改进 |
| C4 | 仅组合单独有效且作用互补的两项 | 2×2 交互，单独报告训练开销 |
| S | 固定权重，替换框来源或解算器 | 分离模型、检测与后处理的贡献，不混入标准主表 |

已测过的单变量（`bias` −0.037°、`eps` +0.114°，均 ≤1σ）不作为「贴近论文」的对照；论文对二者未表述，两种取值同等合规。

```bash
# 方法筛选阶段只跑 seed 2025；方法锁定后再统一多 seed 确认
run_s train --arm noflip --seeds 2025 --execute
run_s test --arm noflip --domains lightbox sunlamp synthetic --execute
run_s report --arm noflip
```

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

- 2 × RTX 5090 31.4 GiB，128 核 / 503 GB；训练 350–360 ms/batch（约 520 s/轮）。同条件时延按 [instruction.md](../instruction.md) §6 另行测量。
- 权重：S `.pth` 88,301,517 B / `7936e704…14584f`；CAE `ef321b18…a3e0250`。哈希核对与标签审计命令见 [README.md](../README.md) 与 [zznet_s_261213_manifest.txt](zznet_s_261213_manifest.txt)。
- 训练、测试命令与目录约定见 [README.md](../README.md)；`run_s` 默认只打印命令，正式执行加 `--execute`。
- SHIRT 外部验证（封存至方法冻结）：`preprocess` 已生成标签，`shirt_eval.py prepare/check/run` 分别做生成、几何核对与固定权重评测；`run --execute` 另需 `--frozen`。标签与哈希见 [清单](shirtv1_261214_manifest.md)。
- 统计与判读规则（配对 bootstrap、ddof、McNemar、Holm、不得按 HIL 筛选）见 [instruction.md](instruction.md) §5。

## 5 · 已完成与归档

- 阶段 1 协议登记结项：协议 A/B/C、解算条件、终点、种子与 arm、预算、失败处理、固定压力集、外部留出 → [history/TODO-zznet-S-stage1_261214.md](history/TODO-zznet-S-stage1_261214.md)。
- 阶段 2 诊断快照：对齐审计、固定压力集、S1、S2、误差分解、异常与近侧视复核 → [diagnostics/README.md](diagnostics/README.md)。
- 复现阶段全部内容：基线复现记录（含三 seed 训练）、三域正式登记、旋转口径判定、尾部归因、平移分解诊断、热图集成、代码漂移说明 → [history/TODO-zznet-S-repro_261214.md](history/TODO-zznet-S-repro_261214.md)。
- 更早的服务器预检、日志与单 seed 推导 → [history/TODO-zznet-S-full_261213.md](history/TODO-zznet-S-full_261213.md)。
- B 线与 SPNv2/SPNv3 历史 → [history/INDEX.md](history/INDEX.md)。
- 2026-12-14 阶段封存与归并：S 线冻结基线自包含快照在 `/opt/data/private/zznet-baseline/`；`keypoints` 与 `preprocess` 两条分支的记录、配置、结果并入本仓库，经验归纳在 [knowledge/INDEX.md](knowledge/INDEX.md)；`experiments/`、`configs/`、`results/` 按线路分类，旧→新路径见 [history/PATH-MAP_261214.md](history/PATH-MAP_261214.md)。
- 待补：`find src -name '*.py' | sha256sum` 的代码树 hash 尚未写进 [zznet_s_261213_manifest.txt](zznet_s_261213_manifest.txt)（本轮 `zznet_s.py` 与 `experiment_paths.py` 已改）。
