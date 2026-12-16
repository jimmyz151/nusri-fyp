# zznet-S 现行任务单

2026-12-15 · 只保留当前任务，完成即清出并归档到 [history/](history/)。研究协议见 [research-protocol.md](knowledge/research-protocol.md)，假设池见 [IDEAS.md](IDEAS.md)，实现审查与证据边界见 [review.md](review.md)。主配置 [../configs/active/zznet-S-baseline.yaml](../configs/active/zznet-S-baseline.yaml)，编排脚本 [../src/tools/zznet_s.py](../src/tools/zznet_s.py)。

> **当前版本 `zznet_v1.1`**：冻结基线 `v1`（`zznet-S_baseline_v1_261213` 三 seed）＋ `noflip`（`AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP=True`）＋ `shift`（`AUGMENT.DEEPAUGMENT.SHIFT_ONLY=False`），由单模型 `noflip_shift`（seed 2025）方向结果确定。阶段 0–3 已结项，记录见 [history/](history/)（[阶段 3 结项](history/TODO-zznet-S-stage3_261215.md)）。

## 0 · 状态

| 项目 | 状态 |
| --- | --- |
| 阶段 0–3 · 基线 / 协议 / 诊断 / 简单对照 | ✅ 已结项（[归档](history/INDEX.md)） |
| 阶段 4 · 核心方法 | 🟡 表面一致性 C1/C2 已测，C2 否决关闭（[记录](history/TODO-zznet-S-stage4-consistency_261216.md)）；N2-A（v1.4）训练中；N3-A（v1.5）实现审查后已按修订版（`msfuse2`）重新启动训练（2026-12-16），静态检查通过 |
| 阶段 5 · 确认性比较 | 🟡 `zznet_v1.1` 三 seed 测试已补齐：E_q* 2.9423° / 3.9679°（F30 0.816% / 1.230%），相对冻结基线 −4.7% / −2.3%；方法未锁定，正式确认待阶段 4 选定主假设 |
| 阶段 6 · 泛化（协议 B、SHIRT、第二目标） | ⬜ |
| 阶段 7 · 投稿 | ⬜ |

## 1 · 当前任务：阶段 4 · N2-A / N3-A 并行方向筛选（2026-12-16 登记）

当前方法线版本 `zznet_v1.1`；表面引导跨光照一致性已按预登记结项：**C1 / v1.2 `uniform` 2.8853 / 3.8497 / 0.5842，C2 / v1.3 `surface` 2.8993 / 3.9584 / 0.5845（F30 61/42/4）**，C2 相对 C1 两域 E_q* 均略高、F30 更差，否决关闭（[结项记录](history/TODO-zznet-S-stage4-consistency_261216.md)）。不补 C3，不推进多 seed；不追加 λ 扫描或阈值回改。诊断证据仍指向实际遮挡主导的尾部误差、附件局部地标、L3 多峰余量小。

**本轮基线**：`zznet_v1.1` seed 2025（lightbox 2.8151° / sunlamp 3.7980° / synthetic 0.5787°，F30 50/29/3）；协议 A（GT RoI）+ 标准解算，单模型 seed 2025，30 轮同配方（含 `noflip` + `shift`），不改 loss / 增强 / 学习率，不按 HIL 选权/种子/阈值。

- [ ] **N2-A（GPU 0）**：配置 `configs/active/zznet-S-n2a-mdfuse.yaml`，`EXP_NAME zznet-S_baseline_v1.4_n2a_mdfuse_261216_seed2025`。唯一主变量：`MODE research` + `MODEL.HEAD.HEATMAP_FUSE mdfuse` + `MODEL.BACKBONE.OUT_INDICES [3, 7]`，保留 v1.1 两层反卷积主路径，Block 4/8 经 1×1 384→128、双线性上采样与零初始化标量残差 α=0 分别并入 112/56 两级。预期副作用：Params 22,725,003→22,823,309（+98,306）、FLOPs 48.070G→48.224G（+0.32%），以 `cost.json` 实测。否决：干净合成验证集与固定合成压力集 `E_q*`、`fail30` 均无改善；或收益被容量/归一化因素解释；不扫 α 或层号。
- [ ] **N3-A（GPU 1，v1.5 修订版）**：配置 `configs/active/zznet-S-n3a-msfuse.yaml`，`EXP_NAME zznet-S_baseline_v1.5_n3a_msfuse_261216_seed2025`。唯一主变量：`MODE research` + `MODEL.HEAD.HEATMAP_FUSE msfuse2` + `MODEL.BACKBONE.OUT_INDICES [2, 5, 8]`；28/56/112 三级（删除 14×14 往返），Block 12 用预训练 final norm 作深层残差主路径，Block 3/6/9 原始输出先经独立 LayerNorm2d 再作为局部修正；深层上采样用 PixelShuffle 可学习重采样；内部卷积 Xavier/Kaiming，最终 1×1 64→11 保留 ViTPose std=0.001；`check_spnv3.py` 增补各投影/融合模块/深层骨干梯度及特征幅值、融合分支贡献检查；`diag_lib.py` 已注册 `n2a_mdfuse` / `n3a_msfuse` 压力诊断配置与权重加载。预期副作用：Params 21,971,467（相对 v1.1 −753,536）、FLOPs 46.172G（相对 v1.1 −3.95%），以 `cost.json` 实测；时延待测。否决：干净合成验证集与固定合成压力集 `E_q*`、`fail30` 均无改善；或收益不能归因于多深度/多尺度（本轮无 N2-B/N3-B 等容量对照，若为正须下一轮补对照，不直接宣称机制）。
- [ ] 两臂静态检查已过（`check_spnv3.py` 16 项，含新增 `test_fuse_heads`；N2-A α=0 与 v1.1 逐位一致；N3-A 各层梯度与特征幅值/融合分支贡献检查通过）；不跑 pilot，N3-A 修订版训练已确认启动，完成后三域测试并刷新 `notes.md`、`metrics.csv`、`review.md`。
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
