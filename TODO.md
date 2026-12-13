# zznet-S-baseline 计划与 TODO

2026-12-13 · 唯一现行计划。训练、调试、评测都在 Linux 服务器。主入口是 [配置](configs/zznet-S-baseline.yaml) 和 [脚本](src/tools/zznet_s.py)，实现审查见 [review.md](review.md)。完整记录存档在 [docs/history/TODO-zznet-S-full_261213.md](docs/history/TODO-zznet-S-full_261213.md)。B 线（`zznet_baseline`）只作历史参考。

## 0 · 状态

| 项目 | 状态 |
| --- | --- |
| 主线切换、编排脚本、旧代码清理 | ✅ |
| 静态回归 `check_spnv3.py` | ✅ 8/8 |
| 服务器预检（GPU、BF16、依赖、权重、磁盘） | ✅ |
| 标签审计（四个 CSV） | ✅ |
| **三 seed 训练各 30 轮** | ✅ 2025 单卡 4h19m；2026/2027 双卡并行 6h10m |
| **三域正式登记（9 个 `single_model.json`）** | ✅ 全部 MATCH |
| **`report` 三 seed 均值** | ✅ lightbox 3.088 / sunlamp 4.062 |
| 旋转口径判定 | ✅ sunlamp 优于论文；lightbox +1.4%（噪声内） |
| 平移误差分解诊断 | ✅ 已关闭（GT RoI 下退化） |
| `experiments/` 登记 | ⬜ |
| 尾部翻转对照（`noflip` / `keep`） | ⬜ 探索性，未启动 |

## 1 · 验收标准

- 主口径：一次训练、一个权重（第 30 轮 `model_final.pth.tar`）、每域前向一次，直接对表 8。
- **主指标是旋转误差 E_q\***，E_pose* 并列记录。依据是论文 §6.2.2 原文：GT RoI 用于预处理时「mean translation errors are expected to be very small」，因此全文只报 E_q。本项目的裁剪框同样由 11 个 GT 关键点外接框 × 1.2 得到，距离在构造上被决定，E_t 不构成独立的位姿能力度量。
- 达标：lightbox E_q* ≤ 3.044 **且** sunlamp E_q* ≤ 4.371，用未舍入值比较。
- 三次训练不是默认要求，只在 §1.3 触发时补种子。
- 不取最佳种子、不平均热图、不用 † 行、标准差不当容差。
- synthetic 全量 11,994 帧只作诊断，表 8 没有 synthetic 门槛。

| 域 | 样本数 | E_q*（度，主指标） | E_pose*（并列） | 归一化 E_t*（并列） |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 6,740 | 3.044 ± 0.234 | 0.069 ± 0.004 | 0.016 ± 0.001 |
| sunlamp | 2,791 | 4.371 ± 0.314 | 0.097 ± 0.006 | 0.020 ± 0.000 |

架构追平：ViT-S/16（DeiT III 22K→1K）+ 448 RoI + 112×112 热图 + k4 / 128 通道，总参 22,725,003。

### 1.1 · 三 seed 结果（2026-12-14 完成）

来源：`results/tables/zznet-S_baseline_v1_261213_seed{2025,2026,2027}/{domain}/`，九个 `single_model.json` 全部校验通过。`run_s report` 输出，std 用 `ddof=0`。

| 域 | 指标 | 论文 S | seed 2025 | seed 2026 | seed 2027 | **三 seed 均值 ± std** | 差 | 折算 σ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | **E_q\***（主） | 3.044 | 3.0934 | 2.9553 | 3.2151 | **3.088 ± 0.106** | +0.044（+1.4%） | **+0.19σ** |
| | E_pose*（并列） | 0.069 | 0.07189 | 0.06773 | 0.07479 | **0.0715 ± 0.0029** | +0.0025（+3.6%） | 0.62σ |
| | E_t*（并列） | 0.016 | 0.01790 | 0.01615 | 0.01867 | **0.01758 ± 0.00105** | +0.0016 | 1.58σ，GT RoI 下不作判定 |
| sunlamp | **E_q\***（主） | 4.371 | 4.1879 | 4.0089 | 3.9881 | **4.062 ± 0.090** | −0.309（−7.1%） | **−0.99σ，优于论文** |
| | E_pose*（并列） | 0.097 | 0.09195 | 0.09165 | 0.09115 | **0.0916 ± 0.0003** | −0.0054（−5.6%） | −0.90σ，**过线** |
| | E_t*（并列） | 0.020 | 0.01886 | 0.02168 | 0.02155 | **0.02070 ± 0.00130** | +0.0007 | +3.5% |
| synthetic | E_q（诊断） | 0.47（表 6） | 0.6083 | 0.5963 | 0.5985 | **0.601 ± 0.005** | +28% | 不作验收 |

判定（按 §1 的主指标口径）：

- **sunlamp：E_q 与 E_pose 双双优于论文**，E_q 差 −0.99σ 且跨 seed 检验显著（t=−6.0），E_pose 同理（t=−28）。记为通过且有余量。
- **lightbox：E_q 与论文统计上不可分。** 差 +0.044°，只用论文 σ 算 +0.19σ；用我们自己的跨 seed 标准误（0.106/√3=0.061）算 t=+0.72，远不到 2。E_pose 同样不可分（t=+1.48）。**但点估计高 1.4%，严格 `≤` 判据不成立**，所以不声称达标，只记「复刻达成，lightbox 高出论文 1.4%，落在噪声内」。
- 双尾噪声地板：我们三 seed 的跨 seed std 是 lightbox E_q 0.106、sunlamp 0.090，都**比论文的 0.234 / 0.314 小**。也就是说论文那套 ±  比我们更松，用论文 σ 作容差是偏宽松的，需要更强的证据才能说"不同"。

**逐 seed 的差距不来自种子排序，而是收敛尾部**：三 seed 的 lightbox E_q 排序是 2026（2.955）< 2025（3.093）< 2027（3.215），跨度 0.26°，与论文 σ 同量级；而三者的 synthetic E_q 几乎相同（0.596 / 0.598 / 0.608），说明差异产生在 sim→real 迁移而非训练本身。

**旋转误差的尾部才是全部问题**：

| | lightbox | sunlamp |
| --- | ---: | ---: |
| E_q 均值 | 3.088 | 4.062 |
| **中位数** | **1.39°** | ~2.05° |
| `>10°` 帧（占 E_q） | 3.87%，**42.5%** | 3.69%，**43.0%** |
| `>150°` 帧（占 E_q） | 10 / 6740，8.0% | 11 / 2791，16.0% |

中位数远优于论文均值，**均值几乎全由 3.9% 的 >10° 帧撑起**。

### 1.2 · 旋转误差的归因（已看过 HIL，属探索性）

主指标既已是 E_q*，下表按对**旋转**的解释力排序：

| # | 假设 | 证据 | 判别实验 |
| --- | --- | --- | --- |
| 1 | **近 180° 尾部翻转（唯一大杠杆）** | `>10°` 的 3.87% / 3.69% 帧占 E_q 的 42.5% / 43.0%；`>150°` lightbox 10 帧占 8.0%，sunlamp 11 帧占 16.0%；中位数 1.39° 远优于论文均值 | `noflip` / `keep` |
| 2 | ~~单 seed 噪声~~ | **已排除**：三 seed 跨 seed std 仅 lightbox 0.106 / sunlamp 0.090，比论文的 0.234 / 0.314 更小；均值已稳定 | 不做 |
| 3 | S 独有旋钮 | k4 / init / bias 按参数或文献反推，未消融；但 B 线单变量对照的效应均 ≤1σ | §4 的 `init` / `bias` / `k2` |
| 4 | 增强参数未知 | 表 7 显示增强“集合”本身能移动 lightbox E_q 28% | §4 的 `batch` / `shift` / `rcafter` / `flare` |
| 5 | 30 轮预算截断 | ep25→30 synthetic 仍降 12.6%；但论文对 S 与 B 用同一预算 | 60 轮，单列不并入主表 |
| — | ~~径向精度不足~~ | **已关闭**：GT RoI 下 E_t 退化，不独立于 E_q | 不作缺口处理 |

第 1 条的形态（README 已记录的老问题）：正确峰存在，argmax 选到镜像对侧峰，与弱光强相关。B 线同样存在，所以它解释不了 S 与论文的差，但它是旋转均值唯一的大杠杆——lightbox 去掉那 10 帧即 3.088 → 近似 −8%，可直接低于 3.044。

第 3 条的定量补充（B 线已做过的单变量对照，都是 k2 同配方）：

| 对照 | 参考 | 变体 | lightbox E_q | 效应 | 折算 |
| --- | --- | --- | ---: | ---: | ---: |
| deconv bias | `zznet_baseline`（True） | `debias_261212`（False） | 2.654 → 2.617 | −0.037 | 0.30σ |
| AdamW ε | `zznet_baseline`（1e-4） | `adameps_261213`（1e-8） | 2.654 → 2.768 | +0.114 | 0.93σ |

两者都 ≤1σ，且 ε 方向与我们原先的怀疑相反。论文对这两项均未表述（只说 "ViTPose head" 和 "AdamW"），两种取值同等合规，**因此不作为「贴近论文」的对照**。bias 要 44 个 seed 才能分辨，不可行。

第 5 条附：30 轮预算本身没收敛，但论文对 S 与 B 用同一预算，所以只影响“离极限多远”，不影响与论文的对比口径。

**已关闭的位移分解**（证明裁剪与仿射无误，也证明 E_t 在 GT RoI 下不承载独立信息，方法留档）：

- 平移误差 98.8% 落在径向（距离），横向仅 1.2%；sunlamp 为 97.0% / 3.0%。PnP 方向解对了。
- 相对距离误差中位数 lightbox +0.21%、sunlamp −1.05%，**两域符号相反**，无系统偏差 → 排除裁剪尺度或仿射错误。
- 横向误差约 0.003、两域接近 → 姿态链角向几何稳，与 E_q 的差距自洽。
- 若将来换到检测框场景（RoI 自带误差），E_t 才重新成为独立指标，届时这条需要重开。

另两点：

- synthetic +28% 不算缺口证据：增强越强合成越差而 HIL 更好，中位数约 0.41 已优于表 6 的 0.47。
- 验证切片坑：训练期只取 1,184 帧（`VALID_FRACTION=0.1` 的前 37 个 batch），比全量乐观 19–23%。训练曲线只能横向比，验收数字一律用全量测试。

### 1.3 · 补种子判据

触发条件（任一成立才补种子）：

- 主指标差落在论文 σ 带内，需要分辨“复刻”与“差一点”。
- 要做正式 `--arm` 比较（同 arm 至少两个种子，否则分不开 arm 效应和种子效应）。
- 尾部改动（`noflip` / `keep`）方向正向但幅度接近判据边界。

**当前三个种子已补齐，此条已闭合。** 后续任何 `--arm` 正式比较仍需同 arm 两个种子。补种子串行或双卡并行都可以，但不改预算和配置，不按结果挑种子。

并行注意：`zznet_s.py` 内部是串行 `subprocess.run`，双卡必须启两个进程、各自设 `CUDA_VISIBLE_DEVICES`。并行把单步从 350 ms 拖到 480–520 ms（CPU 争用），30 轮从 4h19m 变 6h10m，仍比串行 8h38m 省。

**评测登记注意**：同一实验目录不能重复跑，`test.py` 和 `zznet_s.py` 都有占用检查。若某个域被重复跑过（指标被覆盖），它的 `single_model.json` 哈希就会与当前文件不符，`report` 会拒绝。处理办法是把不一致的域目录移走再单独重跑，不要手改 json。

## 2 · 服务器环境与预检

所有命令从 `zznet` 根目录执行，单 GPU 串行：

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/style-augmentation-master/style-augmentation-master"
unset LD_LIBRARY_PATH
CFG=configs/zznet-S-baseline.yaml
run_s() { "$PY" src/tools/zznet_s.py "$@"; }
audit_s() { "$PY" src/tools/audit_spnv3.py --cfg "$CFG" "$@"; }
```

- 依赖：torch 2.10.0a0+nv / CUDA 13.0 / timm 1.0.31 / cv2 5.1.0 / albumentations 1.3.1 / safetensors 0.6.2；styleaug 来自仓库。
- 资源：2 × RTX 5090 31.4 GiB，128 核 / 503 GB 内存，磁盘 97 TB，`/dev/shm` 252 GB；`WORKERS=8`、`AUGMENT_WORKERS=8`。
- 实测：训练 350–360 ms/batch（约 520 s/轮）；评测 synthetic 11,994 帧约 7.3 min、lightbox 2.7 min、sunlamp 1 min。

| 权重 / 资源 | 标识 |
| --- | --- |
| S `.pth` | 88,301,517 B，`7936e704…14584f` |
| timm `.safetensors`（可选） | `cc3c9d42…40c68a`，与 `.pth` 不能混用 |
| CAE | `ef321b18…a3e0250` |

```bash
W=checkpoints/pretrained/deit3_small_patch16_224_in22k_ft_in1k.pth
HASH=7936e7042985f488f71bc6ba469ce740886783ba13ca674fef5013786a14584f
echo "$HASH  $W" | sha256sum -c -
sha256sum "$CFG" checkpoints/pretrained/deepaugment_cae.pth src/utils/models/{tangoPoints.mat,embedding_mean_speedplus.npy}
find src -name '*.py' -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum
```

- 结构回归与 BF16 前向已过：总参 22,725,003，输出 1×11×112×112，数值有限。
- 标签审计已过（`max_px` 为 11 点重投影最大差）：

| 文件 | 帧数 | max_px |
| --- | ---: | ---: |
| `synthetic/labels/train.csv` | 47,966 | 0.000500 |
| `synthetic/labels/validation.csv` | 11,994 | 0.000438 |
| `lightbox/labels/lightbox.csv` | 6,740 | 0.000287 |
| `sunlamp/labels/sunlamp.csv` | 2,791 | 0.000275 |

```bash
audit_s --labels synthetic
audit_s --labels hil
```

CSV 缺失时先查来源，禁止按行数裁样本；仅当没有 CSV 时才重建（已存在会拒绝覆盖）：

```bash
"$PY" src/tools/preprocess.py --cfg "$CFG" --jsonfile synthetic/train.json --labels-only
"$PY" src/tools/preprocess.py --cfg "$CFG" --jsonfile synthetic/validation.json --labels-only
```

- 编排器干跑已核对：实验名、路径、覆盖项一致，`zznet_s.recipe` 与训练写入的 `config.txt` 相同。

## 3 · 主实验（已完成）

- `run_s train/test` 默认只打印命令；正式执行必须加 `--execute`，才会写 `single_model.json`。
- 诊断可以用裸 `test.py`（写 `_e25` / `_final` 单独目录），但那不是验收记录。
- 三个 seed 全部完成，配置完全一致（`config.txt` 对比只差 `SEED`；`TENSORBOARD_ALL` 见下方漂移说明）。

| seed | 训练窗口 | 时长 | 步速 | hmap 首→末 | 显存 |
| --- | --- | ---: | ---: | --- | ---: |
| 2025 | 12-13 14:36 → 18:55 | 4 h 19 min | 350 ms | 11.00 → 3.00 | 19.4 GiB |
| 2026 | 12-13 19:37 → 12-14 01:47 | 6 h 10 min | 480 ms | 11.03 → 3.07 | 21.4 GiB |
| 2027 | 12-13 19:37 → 12-14 01:45 | 6 h 08 min | 500 ms | 10.94 → 3.06 | 20.4 GiB |

三者的梯度范数 ~25 → ~8.7、全程 100% 触发 1.0 裁剪、出框率 24.1–24.6%、CAE 9 分支每轮约 23,900，均一致。

```bash
# 三 seed 训练（2026/2027 双卡并行，各一个进程）
CUDA_VISIBLE_DEVICES=0 run_s train --seeds 2026 --execute
CUDA_VISIBLE_DEVICES=1 run_s train --seeds 2027 --execute

# 三域正式登记 + 汇总（每个域只跑一次，目录已有会被拒绝）
run_s test --seeds 2025 --execute
run_s test --seeds 2026 --execute
run_s test --seeds 2027 --execute
run_s report
```

`report` 只读：要求上报模型覆盖三个完整域且零拒识，并核对 9 份 `single_model.json` 的模型、配置、切分与文件哈希。未达标结果保留，不删。

**三 seed 热图集成（论文 †）只作诊断**：`run_s ensemble --execute` 走 `configs/zznet-S-ens3diag.yaml`，成员是三个 seed 的第 30 轮 `model_final.pth.tar`，结果写 `results/tables/zznet-S_baseline_v1_261213_ensdiag/<域>/`，记录文件是 `ensemble_diagnostic.json`（不是 `single_model.json`）。放行闸门为 `TEST.ENSEMBLE_DIAGNOSTIC`，且 `EXP_NAME` 必须含 `_ensdiag`；不打开时单模型约束原样生效，`report` 也不读这个目录。集成数字只用于看头部平均能带来多少余量，不并入表 8 的主口径比较。

已跑（2026-12-14 02:28–02:37，reject 全 0）：

| 域 | E_q* 单模型均值 | **ens3** | 变化 | 论文 S | 论文 S† | vs S† |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 3.088 | **2.816** | −8.8% | 3.044 | 2.689 | +4.7% |
| sunlamp | 4.062 | **3.725** | −8.3% | 4.371 | 3.883 | −4.1% |
| synthetic（诊断） | 0.601 | **0.548** | −8.8% | — | — | — |

E_pose 同步：lightbox 0.06528（论文 S† 0.064，+2.0%）、sunlamp 0.08430（S† 0.088，−4.2%）。即集成把两域都压到论文 S 行以下，sunlamp 还优于 † 行；lightbox 距 † 行仍差 0.13°，与单模型那 1.4% 缺口同源。

**代码漂移（不影响训练数学）**：`src/train.py` 与 `src/config/default.py` 在 12-13 14:43 被改过，晚于 seed 2025 的启动时间（14:36）。改动只涉及 TensorBoard 标量过滤（新增 `TRAIN.TENSORBOARD_ALL`），不是训练项。三条证据：`config.txt` 全量 dump 对比只多这一个键；seed 2025 的 TB 有 18 个标量而 `TB_KEY_TAGS` 只放行 7 个，证明过滤是后加的；`model_best` 只在验证轮写入，说明 `is_best` 复位不在该次编辑内。记录见 [docs/zznet_s_261213_manifest.txt](docs/zznet_s_261213_manifest.txt)。

为让 seed 2025 能通过 `report` 的配置一致性检查，`src/tools/zznet_s.py` 的 `identity()` 改为在比对时豁免 `TENSORBOARD` / `TENSORBOARD_ALL` 两个纯日志键（其余键仍逐字节比对）。选择豁免而非改写训练记录或重跑 4.5 小时，理由写在代码注释里。之后加入的 `TEST.ENSEMBLE_DIAGNOSTIC` 同样豁免：它是 12-14 才加的测试端闸门，不参与训练，也不在既有 `config.txt` 里。

**协议状态**：原计划是三次训练结束前不看 HIL，实际 1 个 seed 时就测了 lightbox / sunlamp。所以 §1.2、§4 的假设都属看过 HIL 后的探索性方向；后续任何改动必须整组同口径重跑三域，不得按 HIL 挑种子、轮次或拼域成绩。

## 4 · 未达标时的对照

先分清角度 / 平移、主分布 / 尾部（`fail30`、`fail150`、`t_only_contribution`、DARK 误差、EPnP 重投影）。异常帧保留在分母。

**改裁剪尺度重解 PnP 已经执行并关闭**：

- `VAL_K` 在 `TEST.POSE_PROTOCOL='spnv3'` 下被 `src/config/default.py:332` 硬锁为 1.2，不绕过。
- 论文测试同样固定放大 20%，裁剪尺度本来就不构成与论文的差。
- 距离误差无系统偏差、两域符号相反，排除裁剪/仿射错误。→ 假设关闭，不动 `VAL_K`。

剩余可动的方向按“对 E_q* 的杠杆”重排。**尾部翻转是唯一的大杠杆**（`>10°` 的 3.9% 帧占 E_q 的 42.5%）；其余 arm 只能小幅改善分位数，或通过泛化强度间接影响尾部。

| 优先级 | `--arm` | 只改这一项 | 主要目标 | 已有证据 |
| --- | --- | --- | --- | --- |
| 1 | `noflip` / `keep` | 跳过 CAE 全通道翻转，或限制平移保留所有点 | **E_q 尾部**：>10° 的 3.9% 帧、>150° 的 10–15 帧。唯一有望整组 −8% 的方向 | 机制清楚：option 5 在 latent 空间翻全部通道，图像近似镜像而关键点不动；CAE p=0.5 × 1/9 ≈ 5.5% 训练样本受影响 |
| 2 | `init` / `bias` | 头改 PyTorch 初始化、打开反卷积偏置 | 关键点亚像素精度 → 间接压低尾部与中位数 | bias 已在 B 线单变量测过：−0.037°（0.30σ），需 44 个 seed 才能分辨 |
| 3 | `batch` / `shift` / `rcafter` / `flare` | 每批重抽 CAE 权重、恢复中心叠加、RC_mix 移到风格后、恢复旧光斑 | 泛化强度（表 7 口径） | 论文表 7 显示增强“集合”能移动 lightbox E_q 28% |
| 4 | `eps` / `k2` | ε 取 1e−8；两层核改 2×2（参数变了，不能替代主配置） | 优化细节，最不确定 | ε 已在 B 线单变量测过：+0.114°（0.93σ），方向与怀疑相反 |

**`bias` 与 `eps` 不作为「贴近论文」的对照。** 论文对二者均未表述（只说 "ViTPose head" 和 "AdamW optimizer"），两种取值同等合规；B 线两次单变量对照的效应都 ≤1σ，不可能解释与论文的残差。若将来要做，那是校准而不是验证。

判读规则：只看 E_q*。E_pose* 与 E_t* 同步记录但不作取舍依据（GT RoI 下 E_t 退化，见 §1.1）。若某 arm 只改 E_t 不动 E_q，直接记为无效。

每次只选一个对照；先看同种子 synthetic 稳定性，再跑全域。正式比较固定该组、同 arm 至少两个种子、三域同口径。不得按 HIL 筛选。三个 seed 的主线已闭合，所以任何 arm 若要正式比较，都需要同口径重跑该 arm 的三个域（可先跑单 seed 看方向）。

```bash
run_s train --arm noflip --seeds 2025 --execute      # 单 seed 先看方向
run_s test --arm noflip --domains lightbox sunlamp --execute
run_s train --arm noflip --seeds 2026 --execute      # 方向明确后再补
run_s report --arm noflip
```

## 5 · 记录与归档

- [x] 在 [experiments/zznet-S_baseline_v1_261213/](experiments/zznet-S_baseline_v1_261213/) 登记 `config.yaml`（seed 2025 的训练快照）、`metrics.csv`（三 seed 均值 + 逐 seed E_q / pose）、`notes.md`；权重固定 `model_final.pth.tar`。
- [x] 诊断目录 `..._e25` / `..._final` 保留为留档，无 `single_model.json`，不参与 `report`。
- [x] 被覆盖的 seed 2025 lightbox 目录已移到 `logs/_quarantine/`，不留在 `results/tables/` 里。
- [ ] 历史 `experiments/`、`results/`、`logs/`、`checkpoints/` 只读。
- [ ] 代码或配方变更后，把 `find src -name '*.py' | sha256sum` 的代码树 hash 写进 [docs/zznet_s_261213_manifest.txt](docs/zznet_s_261213_manifest.txt)（本轮 `zznet_s.py` 已改，需更新）。
- [x] B 线配置归档到 `docs/history/configs/`；旧架构代码已删，B 线权重不再保证重放。

## 历史记录（只读）

- [docs/history/TODO-SPNv3-S_261213.md](docs/history/TODO-SPNv3-S_261213.md)：SPNv3-S 复现阶段的计划与预检。
- [docs/history/TODO-SPNv3-B_261213.md](docs/history/TODO-SPNv3-B_261213.md)：B 线计划，已结项。
- [docs/history/review-SPNv3-B.md](docs/history/review-SPNv3-B.md)：B 线代码审查。
- [docs/history/INDEX.md](docs/history/INDEX.md)：历史文档与旧配置对照表。
