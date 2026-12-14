# zznet-S 现行任务单

2026-12-14 · 只保留当前任务，完成即清出并归档到 [docs/history/](docs/history/)。研究路线与评测约定见 [instruction.md](instruction.md)，假设池见 [IDEAS.md](IDEAS.md)，实现审查与证据边界见 [review.md](review.md)。主配置 [configs/active/zznet-S-baseline.yaml](configs/active/zznet-S-baseline.yaml)，编排脚本 [src/tools/zznet_s.py](src/tools/zznet_s.py)。

## 0 · 状态

| 项目 | 状态 |
| --- | --- |
| 阶段 0 · 基线冻结（三 seed 复现） | ✅ 已结项，记录见 [复现结项记录](docs/history/TODO-zznet-S-repro_261214.md) |
| **阶段 1 · 协议登记** | ⬜ **当前任务** |
| 阶段 2 · 诊断 | ⬜ 待阶段 1 |
| 阶段 3 · 简单对照（B0–B3） | ⬜ 待阶段 2 |
| 阶段 4 · 核心方法 | ⬜ |
| 阶段 5 · 确认性比较 | ⬜ |
| 阶段 6 · 泛化（协议 B、SHIRT、第二目标） | ⬜ |
| 阶段 7 · 投稿 | ⬜ |

## 1 · 当前任务：阶段 1 · 协议登记

完成条件：任务单与配置一一对应，合成验证集与固定压力集冻结。缺一不可。

- [ ] 输入协议：确认以 A（GT RoI）+ 标准解算开局；B 的扰动清单（中心 5/10/15%，边长 0.8/0.9/1.1/1.2，方向固定上下左右）与 C 的检测器、缓存框规则写进任务单后再实现。
- [ ] 解算条件：标准（11 点全用 + plain EPnP）进主表；扩展（多候选、加权求解、精化）单列。
- [ ] 终点：`E_q*` 与 `>30°` 失败率为预定重点，另报 `E_t*`、`E_pose*`、覆盖率与分母。
- [ ] 种子：登记本阶段 arm、对照与种子组合（正式比较同 3 seed，核心结论 5 个）。
- [ ] 训练预算：沿用 30 轮 / batch 32 / 448 输入；预算变化另立等成本对照。
- [ ] 失败处理：漏检、解算失败、非有限输出计入失败，禁止填零误差；异常帧保留在分母。
- [ ] 固定压力集：在 Synthetic Validation 上定义局部饱和、暗区、模糊、框扰动，保留干净对照；不得按 HIL 失败名单构造采样器。
- [x] 外部留出：SHIRT（ROE1/ROE2）适配器就绪，相机、坐标、点序、畸变与图像投影已核对（[清单](docs/shirtv1_261214_manifest.md)）；方法冻结前不跑推理。SPEED-UE-Cube 作第二目标单列。
- [ ] 记录口径：新实验的 `notes.md` 与 `metrics.csv` 带协议行、种子行与 `fail30` 列。

**下一项决策**　先确认训练监督是否错位、正确候选是否存在。若多点同时错位且正确次峰仍在，优先 K1；若正确峰已消失，优先 A1 或 S1；若问题只在求解阶段暴露，再进入 P1。判别实验见 [IDEAS.md §2](IDEAS.md)。

## 2 · 后续阶段

阶段定义与完成条件见 [instruction.md](instruction.md) 第 7 节。

| 阶段 | 工作 |
| --- | --- |
| 2 · 诊断 | 复核[逐帧证据](IDEAS.md#evidence)：区分多点冲突、近翻转与候选缺失；先在合成压力集重现 |
| 3 · 简单对照 | B0 原线、B1 `noflip`、B2 `keep`、B3 组合；记录真实触发率与出界率 |
| 4 · 核心方法 | 从 IDEAS 选一个可证伪主假设，先最小对照再决定是否全量 |
| 5 · 确认性比较 | 冻结版本后统一跑主表、消融、效率、修复与新增失败、困难案例与负结果 |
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
run_s train --arm noflip --seeds 2025 --execute      # 单 seed 先看方向
run_s test --arm noflip --domains lightbox sunlamp --execute
run_s train --arm noflip --seeds 2026 --execute      # 方向明确后再补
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

- 2 × RTX 5090 31.4 GiB，128 核 / 503 GB；训练 350–360 ms/batch（约 520 s/轮）。同条件时延按 [instruction.md §6](instruction.md) 另行测量。
- 权重：S `.pth` 88,301,517 B / `7936e704…14584f`；CAE `ef321b18…a3e0250`。哈希核对与标签审计命令见 [README.md](README.md) 与 [docs/zznet_s_261213_manifest.txt](docs/zznet_s_261213_manifest.txt)。
- 训练、测试命令与目录约定见 [README.md](README.md)；`run_s` 默认只打印命令，正式执行加 `--execute`。
- SHIRT 外部验证（封存至方法冻结）：`preprocess` 已生成标签，`shirt_eval.py prepare/check/run` 分别做生成、几何核对与固定权重评测；`run --execute` 另需 `--frozen`。标签与哈希见 [清单](docs/shirtv1_261214_manifest.md)。
- 统计与判读规则（配对 bootstrap、ddof、McNemar、Holm、不得按 HIL 筛选）见 [instruction.md §5](instruction.md)。

## 5 · 已完成与归档

- 复现阶段全部内容：三 seed 训练、三域正式登记、旋转口径判定、尾部归因、平移分解诊断、三 seed 热图集成、代码漂移说明 → [docs/history/TODO-zznet-S-repro_261214.md](docs/history/TODO-zznet-S-repro_261214.md)。
- 更早的服务器预检、日志与单 seed 推导 → [docs/history/TODO-zznet-S-full_261213.md](docs/history/TODO-zznet-S-full_261213.md)。
- B 线与 SPNv2/SPNv3 历史 → [docs/history/INDEX.md](docs/history/INDEX.md)。
- 2026-12-14 阶段封存与归并：S 线三 seed 自包含快照在 `/opt/data/private/zznet-baseline/`；`keypoints` 与 `preprocess` 两条分支的记录、配置、结果并入本仓库，经验归纳在 [docs/knowledge/INDEX.md](docs/knowledge/INDEX.md)；`experiments/`、`configs/`、`results/` 按线路分类，旧→新路径见 [docs/history/PATH-MAP_261214.md](docs/history/PATH-MAP_261214.md)。
- 待补：`find src -name '*.py' | sha256sum` 的代码树 hash 尚未写进 [docs/zznet_s_261213_manifest.txt](docs/zznet_s_261213_manifest.txt)（本轮 `zznet_s.py` 与 `experiment_paths.py` 已改）。
