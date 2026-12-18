---
id: KB-10-HIST-TODO-zznet-S-full-261213
title: "zznet-S-baseline 实验计划与 TODO"
category: 10_Archive
type: archive
status: archived
language: zh
created: 2026-12-18
updated: 2026-12-18
audience: [human, agent]
tags: [history, archive, legacy-plan]
sources:
  - docs/history/TODO-zznet-S-full_261213.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

# zznet-S-baseline 实验计划与 TODO

2026-12-13 · 本文件是唯一现行计划，同时承担任务清单。全部训练、调试和数据集评测留在 Linux 服务器。主入口为 [zznet-S 配置](configs/zznet-S-baseline.yaml) 和 [实验脚本](src/tools/zznet_s.py)。实现依据见 [review.md](review.md)。B 线（`zznet_baseline`、旧 B 模板、`plan_spnv3.py`）只作历史经验参考，记录在 [docs/history/review-SPNv3-B.md](docs/history/review-SPNv3-B.md) 和 [docs/history/](docs/history/INDEX.md)，不进入本次统计。

## 0 · 当前状态

- [x] 主线切换与仓库清理：新增 `configs/zznet-S-baseline.yaml`、`src/tools/zznet_s.py`；删除旧架构代码；旧配置归档到 `docs/history/configs/`。
- [x] 静态回归：`check_spnv3.py` 8 项全过（S 结构、22,725,003 参数、k4 无 bias、ViTPose 初始化、CAE option 8、权重解析、几何、增强、预处理、守卫）。
- [x] 服务器核对：2 × RTX 5090 31.4 GiB 空闲、BF16 可用、依赖与权重齐全、四个标签 CSV 在位、`zznet-S_baseline_*` 名称空间未占用。
- [x] `.pth` 严格加载：总参 22,725,003，骨干 21,674,496，448 前向输出 1×11×112×112。
- [x] 标签审计：synthetic 47,966 / 11,994 与 HIL 6,740 / 2,791 全部通过，文件名唯一不交叉，重投影最大差 < 0.001 原图像素（见第 2 节）。
- [x] **单模型复刻（seed 2025）**：`zznet-S_baseline_v1_261213_seed2025` 30 轮完成（2026-12-13 14:36–18:55，日志 `logs/zznet-S_baseline_v1_261213_seed2025/train_20261213_14_36_28/train_rank0.log`），权重固定 `model_final.pth.tar`（第 30 轮）。三个域已测、reject 全 0：lightbox 6,740 帧 / sunlamp 2,791 帧 / synthetic 全量 11,994 帧。对照见 §1.1，归因见 §1.2。
- [x] 评测目录隔离：诊断输出写在 `results/tables/zznet-S_baseline_v1_261213_seed2025_{e25,final}/`，主目录 `results/tables/zznet-S_baseline_v1_261213_seed2025/` 保持空缺，留给 `run_s test --execute` 写 `single_model.json`。
- [ ] 按判据决定是否补 seed 2026 / 2027（§1.3），并把三域结果登记到 `experiments/`（§5）。

## 1 · 验收标准

按 [Park 与 D’Amico 表 8 的 SPNv3-S 行](https://arxiv.org/html/2409.11661v2#S6.T8) 预登记，**主口径是单模型**：一次训练、一个权重（固定第 30 轮 `model_final.pth.tar`）、每个域只前向一次，与该域公布值直接比较。三次独立训练不是默认要求；只有在 §1.3 的判据触发时才补种子，用于区分"与论文的差"和"自身随机性"。论文的 ± 值是它自己三个种子的跨种子标准差：有多次结果时照它算（脚本用 `ddof=0`，论文未指明分母），只有一次时仅引用论文自身 σ 作参照带，不把自己的单次结果冒充标准差。

| 域 | 样本数 | 主指标 E_pose* | E_q*（度） | 归一化 E_t* |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 6,740 | 0.069 ± 0.004 | 3.044 ± 0.234 | 0.016 ± 0.001 |
| sunlamp | 2,791 | 0.097 ± 0.006 | 4.371 ± 0.314 | 0.020 ± 0.000 |

**单模型追平**要求该次实测均值同时满足 lightbox ≤ 0.069、sunlamp ≤ 0.097，用未舍入的实测值比较。同步列出两个分量的差值和各自折算成论文 σ 的倍数，有分量落后要明确注明；主指标合格但分量越带，必须写出来。判定阈值本身不改：标准差不作容差，不取最佳种子，不平均热图，不用 † 行。synthetic 全量 11,994 帧只作诊断，表 6 同分辨率的 0.47° 仅作软参照（该轴对增强强度敏感，见 §1.2），表 8 没有 synthetic 门槛。

架构追平指：ViT-S/16（DeiT III 22K→1K）、448×448 keypoint RoI、112×112 热图、k4/pad1、128 mid 通道、LayerNorm + GELU，总参数量 22,725,003，对应论文约 22.7M。k2 只有 21,938,571，对不上论文参数口径，不能作为主配置。

### 1.1 · 单模型对比（seed 2025，`model_final`，2026-12-13）

来源：`results/tables/zznet-S_baseline_v1_261213_seed2025_final/{lightbox,sunlamp,synthetic}/mean_performance.txt`。reject 全 0，样本数与论文一致。

| 域 | 指标 | 论文 SPNv3-S | 本次单模型 | 差 | 折算论文 σ |
| --- | --- | ---: | ---: | ---: | ---: |
| lightbox | E_pose* | 0.069 | **0.07189** | +0.00289（+4.2%） | **0.72σ**，带内 |
| | E_q* | 3.044 | 3.0934 | +0.049（+1.6%） | 0.21σ |
| | 归一化 E_t* | 0.016 | **0.01790** | +0.0019（+11.8%） | **1.90σ**，越带 |
| sunlamp | E_pose* | 0.097 | **0.09195** | −0.0051（−5.2%） | −0.84σ，**过线** |
| | E_q* | 4.371 | 4.1879 | −0.183（−4.2%） | −0.58σ |
| | 归一化 E_t* | 0.020 | 0.01886 | −0.0011（−5.7%） | 优于论文 |
| synthetic | E_q（诊断） | 0.47（表 6，非表 8） | 0.6083，中位数 0.4104 | +29% | 不作验收 |

判定：**sunlamp 单模型过线，三个分量全部优于论文；lightbox 主指标在论文自身 ±1σ 带内（0.0719 < 0.073），但相对平移分量越 1.9σ。** 按 §1 口径记为 lightbox 待定、sunlamp 通过。

帧级分解（`per_sample_performance.mat`，按帧自助重采样 4,000 次的 95% 区间，只反映这一批帧的抽样噪声，不含跨种子噪声）：

| 域 | E_pose* 95% 区间 | 论文值是否在区间内 |
| --- | --- | --- |
| lightbox | 0.0667–0.0775 | 是（0.069） |
| sunlamp | 0.0828–0.1019 | 是（0.097） |

lightbox 缺口构成：+0.00289 = 旋转 +0.00086（30%）+ 相对平移 +0.0020（70%）。**旋转基本复刻（+1.6%），缺口几乎全在相对平移。**

### 1.2 · 差距归因（截至 2026-12-13，单 seed）

按证据强度排序，每条给出可判别实验。**本组是在已看过 HIL 之后写的，属探索性，不再算预注册。**

1. **单 seed 噪声，目前无法排除。** 论文 lightbox σ(pose)=0.004，本次差 0.0029 = 0.72σ；sunlamp 差 −0.84σ。两个域的主指标都落在论文自身波动带内，单模型无法区分"复刻成功"与"差 4%"。判据：补 seed 2026 / 2027 看均值是否收敛到同一侧（§1.3）。
2. **lightbox 相对平移是"距离方向精度不够"，不是 PnP 或裁剪尺度算错。** 用已保存的逐帧预测做位移分解（不需要标签：由 `e_t`、`ē_t`、`‖t_pred‖` 三个标量定出预测与真值平移向量夹角，再把误差正交拆成径向与横向），结果：

   - 平移误差 **98.8% 落在径向（距离）方向**，横向只占 1.2%。lightbox 径向 0.0198、横向 0.0031；sunlamp 径向 0.0190、横向 0.0033（97.0% / 3.0%）。→ PnP 把方向解对了，深度不准。
   - 距离误差**无系统性偏差**：相对距离误差中位数 lightbox +0.21%、sunlamp −1.05%，**两域符号相反**；均值 ±0.8%，scatter（std）4–8%。裁剪尺度或仿射若算错，必然是两域同号的常数偏移，因此可排除（详见 §4 首条）。
   - 结论：缺口来自"投影线框表观尺寸的定位精度"，即关键点亚像素精度（DARK 后 1.983 px @448）。`E_t` 与该像素误差近似同比例，要补 11.8% 需要关键点精度再提约 12%（1.98 → 1.75 px）。
   - 横向误差只有 0.003，且两域接近，说明姿态链路的角向几何是稳的；这解释了为什么 `E_q` 能复刻到 +1.6% 而 `E_t` 落后 11.8%。
3. **30 轮固定预算截断。** synthetic 上 S 从 ep25 到 ep30 仍降 12.6%，B 降 16%，两者都远未收敛；论文对 S 和 B 用同一预算，收敛更慢的一方吃亏更多。判据：60 轮单 seed，属口径外，必须单独登记、不并入主表。
4. **S 独有的三个未验证旋钮。** `VITPOSE_INIT='vitpose'`（std=0.001）、`VITPOSE_DECONV_BIAS=False`、k4 都是按参数量或文献反推的，从未单独消融。判据：§4 的 `init` / `bias` / `k2`。
5. **增强参数未知。** p=0.5、顺序、十选五集合、CAE 512 / resample 0.05 全是猜的。论文表 7 显示增强**集合**本身就能移动 lightbox E_q 28%（6.49→4.68），参数是另一层完全没被约束的自由度。判据：§4 的 `batch` / `shift` / `rcafter` / `flare`。
6. **尾部翻转。** lightbox 中 `eR>30° 且 E_t>0.05` 的 62 帧（0.92%）占 E_pose 的 25.9%；`eR>150°` 仅 10 帧占 7.0%，与 README 记录的镜像峰问题一致。B 线同样存在，所以它解释不了 S 与论文的差，但它是单点收益最大的位置（去掉 10 帧即 0.0719→约 0.0669，直接进线）。判据：`noflip` / `keep`。

**synthetic 的 +29% 不作为缺口证据。** 论文表 7 显示增强越强，synthetic 与 prisma25 误差越高而 HIL 更好；我们 S 相对自身 B 的合成比 1.43、lightbox 1.17、sunlamp 1.12，在真实域上的相对落后比论文自身的 S/B 比（1.353 / 1.228）还小。中位数 0.4104 已优于表 6 的 0.47。

**训练期验证读数的坑（必读）。** `VALID_FRACTION=0.1` 取的是 `validation.csv` 前 37 个 batch 共 1,184 帧（`engine/inference.py:101`），而这段切片不是随机样本：ep30 日志写 `heat_eR 0.468`，与全量前 1,184 帧完全一致，但全量 11,994 帧是 0.6083（ep25 为 0.5647 对 0.6957）。切片比全量乐观 19–23%，且落在 4,000 次随机 1,184 帧重采样的第 0 百分位。→ **训练曲线和 `model_best` 只能横向比较，绝对数值一律不能当结论；任何验收数字必须来自全量测试。** 这个切片偏易的效应对 S 和 B 相同，所以 S/B 比仍可用。

### 1.3 · 何时才补种子

只在下列任一情况成立时补 seed 2026 / 2027，否则单模型结果即为记录口径：

- 主指标差落在论文自身 σ 带内（当前 lightbox 就是这种情况：0.72σ）。
- 某一分量越带（当前 lightbox E_t 是 1.9σ），需要判断是系统性还是该 seed 的偶然。
- 要做 `--arm` 对照的正式比较：同 arm 至少两个种子才能把 arm 效应和种子效应分开。

补充种子仍按 §3 的命令串行跑，不改预算、不改配置、不按结果挑种子。

## 2 · 服务器预检

环境固定为下列会话设置。所有命令从 `zznet` 根目录执行，单 GPU 串行。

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

- [x] 依赖与 GPU：`nvidia-smi` 两块卡空闲；`torch 2.10.0a0+nv / CUDA 13.0 / timm 1.0.31 / cv2 5.1.0 / albumentations 1.3.1 / safetensors 0.6.2`，styleaug 来自仓库；`CUDA_VISIBLE_DEVICES=0` 下 `device_count()==1` 且 BF16 可用。`safetensors` 只有改用 timm `.safetensors` 时才需要，默认 `.pth` 路径不依赖它。
- [x] 权重 hash：S `.pth` 88,301,517 B、`7936e704…14584f`；可选 timm `.safetensors` 为 `cc3c9d42…40c68a`；CAE `ef321b18…a3e0250`。两者不能混用。

```bash
W=checkpoints/pretrained/deit3_small_patch16_224_in22k_ft_in1k.pth
HASH=7936e7042985f488f71bc6ba469ce740886783ba13ca674fef5013786a14584f
echo "$HASH  $W" | sha256sum -c -
sha256sum "$CFG" checkpoints/pretrained/deepaugment_cae.pth src/utils/models/{tangoPoints.mat,embedding_mean_speedplus.npy}
find src -name '*.py' -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum
```

- [x] 结构回归与 BF16 前向：

```bash
CUDA_VISIBLE_DEVICES="" "$PY" src/tools/check_spnv3.py
"$PY" - <<'PY'
from types import SimpleNamespace
import torch
from config import cfg, update_config
from nets import build_spnv2
update_config(cfg, SimpleNamespace(cfg="configs/zznet-S-baseline.yaml", opts=[]))
m = build_spnv2(cfg).cuda().eval()
assert sum(p.numel() for p in m.parameters()) == 22725003
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    hm, = m(torch.rand(1, 3, 448, 448, device="cuda"), gpu=torch.device("cuda"))
assert hm.shape == (1, 11, 112, 112) and torch.isfinite(hm).all()
PY
```

- [x] 标签审计，两条都已通过：

```bash
audit_s --labels synthetic
audit_s --labels hil
```

结果（2026-12-13 14:3x，`max_px` 为 11 点独立重投影最大差）：

| 文件 | 帧数 | max_px | sha256 |
| --- | ---: | ---: | --- |
| `synthetic/labels/train.csv` | 47,966 | 0.000500 | `af652e56…66acba3` |
| `synthetic/labels/validation.csv` | 11,994 | 0.000438 | `40f8e8de…38aadb2` |
| `lightbox/labels/lightbox.csv` | 6,740 | 0.000287 | `98009ccc…7b39b8b2` |
| `sunlamp/labels/sunlamp.csv` | 2,791 | 0.000275 | `b9411ce2…f76a55534e` |

行数与 JSON 记录数一致，文件名唯一且训练与验证不交叉，CSV 36 列、位姿与 JSON 一致，`camera.json` 尺寸与 `DATASET.IMAGE_SIZE` 一致。0.05 是工程排错容差，实测最大差比它小两个数量级。若某文件缺失，先查来源和 JSON 版本，禁止按行数裁样本；仅当缺 CSV 时才用下列命令新建，已有文件会拒绝覆盖：

```bash
"$PY" src/tools/preprocess.py --cfg "$CFG" --jsonfile synthetic/train.json --labels-only
"$PY" src/tools/preprocess.py --cfg "$CFG" --jsonfile synthetic/validation.json --labels-only
```

- [x] 编排器干跑：`run_s train --seeds 2025` 与 `run_s test --domains lightbox` 只打印命令，实验名、路径和覆盖项已核对，`zznet_s.recipe` 的有效配置与训练进程写入的 `config.txt` 字符串完全一致。

## 3 · 主实验

`run_s train` 和 `run_s test` 默认只打印命令。正式执行必须用 `--execute` 包装，确保每个测试目录写入 `single_model.json`；直接复制打印出的子命令会跳过记录步骤。诊断（单独 `_e25` / `_final` 目录、非上报权重）可以用裸 `test.py`，但那是诊断，不是验收记录。

- [x] 种子 2025，实验名 `zznet-S_baseline_v1_261213_seed2025`，2026-12-13 14:36–18:55 完成 30 轮（4 h 19 min），每轮 1,498 个 batch、约 520 秒/轮（首轮 521 s，最快 495 s），约 350–360 ms/batch。首轮 hmap 11.0 → 末轮 3.00；梯度范数 25.3 → 8.7，全程 100% 触发 1.0 裁剪；出框率稳定 24.1–24.6%；CAE 9 分支计数每轮约 23,900，第 5 号约 2,660，`skip_global_flip=False`。总参 22,725,003，权重严格加载。无非有限数、无尺寸异常。
- [x] 三个域已测，reject 全 0：synthetic 全量 11,994（`_final`）、lightbox 6,740、sunlamp 2,791。数字见 §1.1。
- [ ] 用 `run_s test --execute` 把 seed 2025 的三个域写进正式目录 `results/tables/zznet-S_baseline_v1_261213_seed2025/`（含 `single_model.json`）。当前该目录为空，因为这三个域是诊断用的裸 `test.py` 跑的，没有走 `--execute` 的登记步骤。
- [ ] 按 §1.3 的判据决定是否补 seed 2026 / 2027。所有模型固定第 30 轮 `model_final.pth.tar`；训练目录里的 `model_best` 仅供诊断，不用于上报。
- [ ] 三域结果与权重路径登记到 `experiments/`（§5）。

```bash
# 已完成（训练）
run_s train --seeds 2025 --execute

# 待执行（正式三域记录；目录为空才会通过 zznet-S 的占用检查）
run_s test --domains synthetic lightbox sunlamp --execute
run_s report

# 仅在 §1.3 触发时
run_s train --seeds 2026 --execute
run_s report
```

`results/tables/<EXP>/<domain>/` 保留均值、逐帧 MAT、预测和哈希记录。`report` 只读，要求参与上报的每个模型覆盖三个完整域且零拒识。按 [experiments/AGENTS.md](experiments/AGENTS.md) 在新目录登记有效配置、三域指标、权重路径和判定。保留未达标结果。中断续训没有完整增强随机流，另行留档，不并入主表。

**协议状态说明**：原计划是三次训练结束前不看 HIL，实际在只有 1 个 seed 时已测过 lightbox / sunlamp（2026-12-13 19:07–19:10）。因此 §1.2、§4 里的全部假设和对照都属于看过 HIL 之后的探索性方向，不能声称是预注册。补救方式不是删记录，而是：后续任何改动都必须整组同口径重跑三个域，且不得按 HIL 结果挑选种子、轮次或拼域成绩。

## 4 · 未达标时的单因素对照

先从 `report` 分清角度与相对平移、主分布与尾部。检查 `fail30`、`fail150`、`t_only_contribution`、峰值和 DARK 误差、EPnP 重投影及最差文件名。异常帧保留在分母。多个种子在同一帧异常时，优先复核投影、标注、坐标反变换和输入裁剪。任何协议或数据错误都先更正并重跑主线。

按 §1.2 的证据，原本排第一的"改裁剪尺度重解 PnP"**已在 2026-12-13 执行完毕并关闭**：

- `DATASET.ROI.VAL_K` 在 `TEST.POSE_PROTOCOL='spnv3'` 下被 `src/config/default.py:332` 硬锁为 1.2，非 1.2 直接 `ValueError`。这是有意保护协议，**不绕过**。
- 论文 §6.2.1 测试时同样"放大固定 20%"，与本项目一致，所以裁剪尺度本来就不构成与论文的差。
- 更直接的判据已拿到：距离误差无系统偏差，且 lightbox / sunlamp **符号相反**（+0.21% / −1.05% 中位数）。裁剪尺度或仿射错误一定表现为两域同号的常数偏移。→ **假设关闭，不改协议，不动 `VAL_K`。**

因此剩余可动的只有径向精度本身：亚像素解码、σ、输入分辨率、训练轮数，以及头部的初始化和偏置。下面的 arm 顺序按"改动从最小到最大、收益从最确定到最不确定"排列。

| 优先级 | 独立的 `--arm` 值 | 各自相对 base 仅变动一项 |
| --- | --- | --- |
| 1 | `noflip`、`keep` | 跳过 CAE 全通道翻转，或限制训练平移以保留所有点。检查训练图像与监督错位。同时针对 §1.2 第 6 条的尾部（lightbox 10 帧 >150° 占 E_pose 7%） |
| 2 | `init`、`bias` | 头用 PyTorch 初始化、打开反卷积偏置。S 独有的未验证旋钮（§1.2 第 4 条），只影响合成与 HIL 的头部行为，改动最小 |
| 3 | `batch`、`shift`、`rcafter`、`flare` | 每批重抽 CAE 权重、恢复旧中心叠加、将 RC_mix 移至风格化后、恢复旧光斑，各自单跑。针对 §1.2 第 5 条 |
| 4 | `eps`、`k2` | AdamW ε 取 1e−8；两层核改为 2×2。k2 参数量变化，不能替代主配置 |

每次只选一个对照。先看同种子 synthetic 训练稳定性，再跑全域判断方向。进入正式比较时固定该组，同 arm 至少两个种子（§1.3），同口径跑三个完整域，与 base 逐种子对照。不得按 HIL 筛选种子、轮次或拼接不同实验的域成绩。看过 HIL 后提出的方案标记为探索性。

各优先级针对的指标不同，不要混着读：

| 优先级 | 主要目标 |
| --- | --- |
| 1 | E_pose 的尾部（`eR>150°` 那 10 帧占 7.0%），均值收益最大但不确定能否整组复现 |
| 2 | 径向精度（§1.2 第 2 条），直接对 E_t 的 1.9σ 缺口 |
| 3 | 泛化强度（§1.2 第 5 条），影响 lightbox 均值与合成域 |
| 4 | 优化细节，最不确定，放最后 |

```bash
run_s train --arm noflip --seeds 2025 --execute      # 单 seed 先看方向
run_s test --arm noflip --domains lightbox sunlamp --execute
# 方向明确后再补第二个种子，才谈正式比较
run_s train --arm noflip --seeds 2026 --execute
run_s report --arm noflip
```

## 5 · 记录与归档

- [ ] 新实验在 `experiments/<EXP_NAME>/` 登记 `config.yaml`、`metrics.csv`、`notes.md`；报告权重固定写 `model_final.pth.tar`。seed 2025 的三域数字取自 §1.1，`notes.md` 要写明是单 seed、且 lightbox 相对平移越 1.9σ。
- [ ] 诊断目录 `results/tables/zznet-S_baseline_v1_261213_seed2025_e25/`（ep25 权重）和 `..._final/`（第 30 轮权重）只作留档，不写 `single_model.json`，不与主线 `report` 混用。
- [ ] 历史实验目录、`results/`、`logs/`、`checkpoints/` 只读，不覆盖、不并入新表。
- [x] B 线配置已归档到 `docs/history/configs/`；旧 EfficientDet / ConvNeXt / 分割 / ODR 代码已删除，B 线权重不再保证可重放，只保留指标与审查记录。
- [ ] 每次代码或配方变更后重新记录 `find src -name '*.py' | sha256sum` 的代码树 hash，写进 [docs/zznet_s_261213_manifest.txt](docs/zznet_s_261213_manifest.txt) 的续页。

## 6 · 服务器核对明细（开训前，2026-12-13）

本节是 2026-12-13 开训前的只读核对记录，保留原样；实测开销一行已按 seed 2025 的真实结果更新。

| 项目 | 结果 |
| --- | --- |
| GPU | 2 × RTX 5090 31.4 GiB，sm_120，两块均 0 MiB / 0%，无进程 |
| BF16 | `torch.cuda.is_bf16_supported()` True；`CUDA_VISIBLE_DEVICES=0` 下 `device_count()==1` |
| 依赖 | torch 2.10.0a0+nv / CUDA 13.0 / timm 1.0.31 / cv2 5.1.0 / albumentations 1.3.1 / safetensors 0.6.2 / styleaug 来自仓库 |
| 预训练 | `deit3_small_patch16_224_in22k_ft_in1k.pth` 88,301,517 B，sha256 `7936e704…14584f`；严格加载后总参 22,725,003，骨干 21,674,496；`.safetensors` 不存在，可选 |
| CAE / 资源 | `deepaugment_cae.pth` sha256 `ef321b18…a3e0250`；`tangoPoints.mat`、`embedding_mean_speedplus.npy` 在位 |
| 标签 CSV | 四个 CSV 均已审计：47,966 / 11,994 / 6,740 / 2,791 帧，重投影最大差 0.0005 / 0.0004 / 0.0003 / 0.0003 原图像素 |
| 目录 | 每域均有 `images/`、`labels/`、JSON；RoI 读原图 `images/`，不依赖 `images_768x512_RGB` |
| 名称冲突 | `checkpoints/`、`experiments/`、`logs/`、`results/tables/` 下均无 `zznet-S_baseline_*` |
| 磁盘 | 97 TB 可用；`/dev/shm` 252 GB；128 核 / 503 GB 内存，`WORKERS=8`、`AUGMENT_WORKERS=8` 无压力 |
| 实测开销 | 开训前 140 批曾测到 478 ms/batch；seed 2025 全程实测 **350–360 ms/batch、约 520 秒/轮、30 轮 4 h 19 min**（14:36–18:55），显存 19.4 GiB。纯模型 step 只要 53 ms，其余是 RC_mix + CAE + 风格 + 8 进程像素增强 |
| 评测开销 | synthetic 全量 11,994 帧（375 批）约 7.3 min（765–1,173 ms/batch）；lightbox 6,740 帧（211 批）约 2.7 min；sunlamp 2,791 帧（88 批）约 1 min |

开训前确认 `CUDA_VISIBLE_DEVICES=0`、`LD_LIBRARY_PATH` 未设置、`MPLCONFIGDIR=/tmp/mpl`，并已通过第 2 节的标签审计。第 2 节全部预检项已通过，主实验于 2026-12-13 14:36 开跑，seed 2025 结果见 §1.1。

## 历史记录（只读）

- [docs/history/TODO-SPNv3-S_261213.md](docs/history/TODO-SPNv3-S_261213.md)：SPNv3-S 复现阶段的服务器计划与预检结论。
- [docs/history/TODO-SPNv3-B_261213.md](docs/history/TODO-SPNv3-B_261213.md)：SPNv3-B 线的服务器计划，已结项。
- [docs/history/review-SPNv3-B.md](docs/history/review-SPNv3-B.md)：B 线代码审查与历史指标。
- [docs/history/INDEX.md](docs/history/INDEX.md)：历史文档、旧配置和实验记录的对照表。
- [docs/history/r2_261213_manifest.txt](docs/history/r2_261213_manifest.txt)：r2 归档的代码锁定记录。
