# zznet-S 现行任务单

2026-12-15 · 只保留当前任务，完成即清出并归档到 [history/](history/)。研究协议见 [research-protocol.md](knowledge/research-protocol.md)，假设池见 [IDEAS.md](IDEAS.md)，实现审查与证据边界见 [review.md](review.md)。主配置 [../configs/active/zznet-S-baseline.yaml](../configs/active/zznet-S-baseline.yaml)，编排脚本 [../src/tools/zznet_s.py](../src/tools/zznet_s.py)。

> **当前版本 `zznet_v1.1`**：冻结基线 `v1`（`zznet-S_baseline_v1_261213` 三 seed）＋ `noflip`（`AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP=True`）＋ `shift`（`AUGMENT.DEEPAUGMENT.SHIFT_ONLY=False`），由单模型 `noflip_shift`（seed 2025）方向结果确定。阶段 0–3 已结项，记录见 [history/](history/)（[阶段 3 结项](history/TODO-zznet-S-stage3_261215.md)）。

## 0 · 状态

| 项目 | 状态 |
| --- | --- |
| 阶段 0–3 · 基线 / 协议 / 诊断 / 简单对照 | ✅ 已结项（[归档](history/INDEX.md)） |
| 阶段 4 · 核心方法 | 🟡 表面一致性 C1/C2 已测，C2 否决关闭（[记录](history/TODO-zznet-S-stage4-consistency_261216.md)）；N2-A（v1.4）否决关闭（[记录](history/TODO-zznet-S-stage4-structure_261216.md)）；N3-A（v1.5）已测完并否决关闭（[记录](history/TODO-zznet-S-stage4-n3a_261217.md)）；结构融合 N2/N3 方向全部测负，下一主假设待选 |
| 阶段 5 · 确认性比较 | 🟡 `zznet_v1.1` 三 seed 测试已补齐：E_q* 2.9423° / 3.9679°（F30 0.816% / 1.230%），相对冻结基线 −4.7% / −2.3%；方法未锁定，正式确认待阶段 4 选定主假设 |
| 阶段 6 · 泛化（协议 B、SHIRT、第二目标） | ⬜ |
| 阶段 7 · 投稿 | ⬜ |

## 1 · 当前任务：阶段 4 · 下一主假设待选定（2026-12-17 登记）

当前方法线版本 `zznet_v1.1`；表面引导跨光照一致性已否决关闭（C1 / v1.2 2.8853 / 3.8497 / 0.5842，C2 / v1.3 2.8993 / 3.9584 / 0.5845，F30 61/42/4，[记录](history/TODO-zznet-S-stage4-consistency_261216.md)）；N2-A（v1.4）否决关闭（2.9608° / 3.9978° / 0.5940°，F30 56/36/4，[记录](history/TODO-zznet-S-stage4-structure_261216.md)）；N3-A（v1.5，`msfuse2` 修订版）已测完并否决关闭（lightbox 3.1212° / sunlamp 3.7296° / synthetic 0.6047°，F30 68/31/3；两域方向不一致且干净合成退化，[记录](history/TODO-zznet-S-stage4-n3a_261217.md)）。不补 C3 / N2-C / N2-D / N3-B–E，不推进多 seed，不追加扫描。结构融合方向（N2/N3）至此全部测负。

**本轮基线**：`zznet_v1.1` seed 2025（lightbox 2.8151° / sunlamp 3.7980° / synthetic 0.5787°，F30 50/29/3）；协议 A（GT RoI）+ 标准解算，单模型 seed 2025，30 轮同配方（含 `noflip` + `shift`），不改 loss / 增强 / 学习率，不按 HIL 选权/种子/阈值。

- [ ] 从 `IDEAS.md` 另选一个可证伪主假设（当前 N1/N4 为条件候选；L1 须先完成前置离线诊断；D1 需新可证伪形式），登记后先做最小对照再决定是否全量训练。
- [ ] 重开表面一致性方向需新可证伪假设（例如不同监督对象或强度），不能沿用本轮 λ=0.1 / purity 0.75 直接调参重试。

**种子策略**　方法筛选阶段每个 arm 先做单模型（seed 2025）验证，按单模型结果判断方向，不提前补第二/第三个种子；方法锁定后再统一安排多 seed 确认（正式比较用相同 3 个种子，核心结论预先安排 5 个），届时补跑缺失种子，不覆盖已有单模型记录。

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/style-augmentation-master/style-augmentation-master"
unset LD_LIBRARY_PATH
run_s() { "$PY" src/tools/zznet_s.py "$@"; }

# 阶段 4 已测臂复现（表面一致性 C1/C2，单模型 seed 2025；已结项，仅作命令参考）
$PY src/train.py --cfg configs/active/zznet-S-consist-uniform.yaml \
  EXP_NAME zznet-S_baseline_v1.2_c1_uniform_261215_seed2025 AUTO_RESUME False VERBOSE True
$PY src/train.py --cfg configs/active/zznet-S-consist-surface.yaml \
  EXP_NAME zznet-S_baseline_v1.3_c2_surface_261215_seed2025 AUTO_RESUME False VERBOSE True
$PY src/tools/test.py --cfg configs/active/zznet-S-consist-uniform.yaml \
  EXP_NAME zznet-S_baseline_v1.2_c1_uniform_261215_seed2025 VERBOSE True
$PY src/tools/test.py --cfg configs/active/zznet-S-consist-surface.yaml \
  EXP_NAME zznet-S_baseline_v1.3_c2_surface_261215_seed2025 VERBOSE True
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
