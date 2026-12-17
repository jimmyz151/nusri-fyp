# zznet-S 现行任务单

2026-12-15 · 只保留当前任务，完成即清出并归档到 [history/](history/)。研究协议见 [research-protocol.md](knowledge/research-protocol.md)，假设池见 [IDEAS.md](IDEAS.md)，实现审查与证据边界见 [review.md](review.md)。主配置 [../configs/active/zznet-S-baseline.yaml](../configs/active/zznet-S-baseline.yaml)，编排脚本 [../src/tools/zznet_s.py](../src/tools/zznet_s.py)。

> **当前版本 `zznet_v1.1`**：冻结基线 `v1`（`zznet-S_baseline_v1_261213` 三 seed）＋ `noflip`（`AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP=True`）＋ `shift`（`AUGMENT.DEEPAUGMENT.SHIFT_ONLY=False`），由单模型 `noflip_shift`（seed 2025）方向结果确定。阶段 0–3 已结项，记录见 [history/](history/)（[阶段 3 结项](history/TODO-zznet-S-stage3_261215.md)）。

## 0 · 状态

| 项目 | 状态 |
| --- | --- |
| 阶段 0–3 · 基线 / 协议 / 诊断 / 简单对照 | ✅ 已结项（[归档](history/INDEX.md)） |
| 阶段 4 · 核心方法 | 🟡 C1/C2、N2-A（v1.4）、N3-A（v1.5）已否决关闭；K1-A（λ=0.1，v1.6）与 K1-B（λ=0.3，v1.7）训练及三域测试已完成：两臂 HIL 两域较 K0 退化，合成 `E_q*` 仅微幅改善、F30 持平，固定压力集 `missing`，暂记待判定 |
| 阶段 5 · 确认性比较 | 🟡 `zznet_v1.1` 三 seed 测试已补齐：E_q* 2.9423° / 3.9679°（F30 0.816% / 1.230%），相对冻结基线 −4.7% / −2.3%；方法未锁定，正式确认待阶段 4 选定主假设 |
| 阶段 6 · 泛化（协议 B、SHIRT、第二目标） | ⬜ |
| 阶段 7 · 投稿 | ⬜ |

## 1 · 当前任务：阶段 4 · L4 K1 弱增强集成教师普通热图蒸馏（两臂已测，待判定）

当前方法线版本 `zznet_v1.1`；上一轮已关闭方向：C1/C2 表面一致性、N2-A `mdfuse`、N3-A `msfuse2`（记录见 [history/](history/INDEX.md)）。K1 前置诊断与 λ 敏感性诊断已完成（结果见 `results/diagnostics/k1_precheck/`、`results/diagnostics/k1_lambda_sensitivity/`）；K1-A / K1-B 两臂已训练并完成三域全量测试（2026-12-17，结果见 [review.md](review.md) §阶段 4 L4 与各实验 `notes.md`）。

- 结果摘要（单模型 seed 2025，协议 A + 标准解算，`model_final`）：K1-A（v1.6）lightbox 3.0904° / sunlamp 4.2196° / synthetic 0.5667°，F30 68/44/3；K1-B（v1.7）3.0093° / 3.8824° / 0.5685°，F30 61/39/3；K0（v1.1 seed 2025）2.8151° / 3.7980° / 0.5787°，F30 50/29/3。
- 两臂 HIL 两域较 K0 均退化（`E_pose*`/`E_t*`/`F30` 同步变差），干净合成 `E_q*` 仅微幅改善（−0.012° / −0.010°）、`fail30` 持平；相对 v1.1 三 seed 均值 K1-B lightbox +0.067°、sunlamp −0.086°，方向不一致。两臂推理成本与 v1.1 相同（22,725,003 / 48.070G，时延 `missing`）。
- 固定压力集（`diag_s1.py` / `diag_nearside.py`）未跑：`missing`。按预登记否决条件“合成验证集或固定合成压力集的 `E_q*`/`fail30` 无改善或劣于 K0”与“只改善干净合成而未改善固定压力集”，当前证据不支持推进 K1；待用户确认关闭 K1，或补跑固定压力集后再判定，不调 λ 重试、不推进多 seed。

本轮按已确认设置两组**同时训练**（单卡独立进程，DDP 关闭，seed 2025，30 epochs，batch 32，`model_final`，协议 A + 标准解算不变）：

| 臂 | 配置 | EXP_NAME | λ | GPU | 角色 |
| --- | --- | --- | ---: | ---: | --- |
| K1-A | `configs/active/zznet-S-k1-kd.yaml` | `zznet-S_baseline_v1.6_k1kd_261217_seed2025` | 0.1 | 0 | 蒸馏强度对照 |
| K1-B | `configs/active/zznet-S-k1-kd03.yaml` | `zznet-S_baseline_v1.7_k1kd03_261217_seed2025` | 0.3 | 1 | **主实验** |

两臂除 `λ`、EXP_NAME 与各自配置/输出路径外完全相同：同学生初始化（官方 DeiT III-S/16，seed 2025）、三教师 v1.1 seed 2025/2026/2027、完整 v1.1 增强、优化器/学习率/轮数/batch 一致；不增加动态 λ、warmup 蒸馏、门控或其他变量；不追加其他 λ 扫描。训练记录 GT/KD loss、有效梯度变化（epoch 1/2/30 固定 batch）、梯度裁剪比例、峰值显存、时延与增强计数。固定合成压力集入口已登记：`src/tools/diag_lib.py --arm k1kd`（K1-A）与 `--arm k1kd03`（K1-B，别名 `k1b`）。

- [x] K1-A / K1-B 训练完成并保留 `model_final.pth.tar`；三域全量测试已完成（2026-12-17，按用户要求两臂并行跑完三域，HIL 两域属开发域、不作为调参依据）。
- [ ] 固定压力集未跑（`missing`）：待用户确认是补跑 `diag_s1.py` / `diag_nearside.py` 后再判定，还是直接关闭 K1。
- [ ] 若判定 K1 正向，再补登记并执行等训练成本纯 GT 对照与 K5 单教师对照后再归因，不通过 HIL 调参；当前不推进多 seed、不调 λ。
- [ ] 不覆盖任何已有实验；不改 `README.md`。

**种子策略**　方法筛选阶段每个 arm 先做单模型（seed 2025）验证，按单模型结果判断方向，不提前补第二/第三个种子；方法锁定后再统一安排多 seed 确认（正式比较用相同 3 个种子，核心结论预先安排 5 个），届时补跑缺失种子，不覆盖已有单模型记录。

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/style-augmentation-master/style-augmentation-master"
unset LD_LIBRARY_PATH
run_s() { "$PY" src/tools/zznet_s.py "$@"; }

# K1 前置诊断与 λ 敏感性诊断（已完成，仅作命令参考）
$PY src/tools/diag_k1_precheck.py --cfg configs/active/zznet-S-k1-kd.yaml \
  --frames 512 --grad-frames 32 --out results/diagnostics/k1_precheck
$PY src/tools/diag_k1_lambda.py --cfg configs/active/zznet-S-k1-kd.yaml \
  --precheck-dir results/diagnostics/k1_precheck \
  --out results/diagnostics/k1_lambda_sensitivity

# K1-A（GPU 0，λ=0.1，强度对照；已启动）
CUDA_VISIBLE_DEVICES=0 $PY src/train.py --cfg configs/active/zznet-S-k1-kd.yaml \
  AUTO_RESUME False VERBOSE True

# K1-B（GPU 1，λ=0.3，主实验；已启动）
CUDA_VISIBLE_DEVICES=1 $PY src/train.py --cfg configs/active/zznet-S-k1-kd03.yaml \
  AUTO_RESUME False VERBOSE True

# 三域测试（已完成：v1.6 / v1.7 × lightbox / sunlamp / synthetic 全量，单卡独立进程并行）
# 命令形式：$PY src/tools/test.py --cfg <cfg> EXP_NAME <EXP> VERBOSE True TEST.TEST_CSV <domain csv>

# 固定压力集（未跑；待确认后执行，cuda:0 / cuda:1 并行）
$PY src/tools/diag_s1.py --seed 2025 --arm k1kd --out results/diagnostics/s1_k1a
$PY src/tools/diag_s1.py --seed 2025 --arm k1kd03 --out results/diagnostics/s1_k1b
$PY src/tools/diag_nearside.py stress --seeds 2025 --arm k1kd \
  --manifest results/diagnostics/nearside_stress/manifest.json \
  --condition overexpose_shadow --frames 2048 --device cuda:0 \
  --out results/diagnostics/nearside_stress_k1a
$PY src/tools/diag_nearside.py stress --seeds 2025 --arm k1kd03 \
  --manifest results/diagnostics/nearside_stress/manifest.json \
  --condition overexpose_shadow --frames 2048 --device cuda:1 \
  --out results/diagnostics/nearside_stress_k1b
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
