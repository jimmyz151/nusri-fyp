---
id: KB-08-004
title: 服务器环境、运行命令与 TensorBoard 指南
category: 08_Protocol
type: protocol
status: active
language: zh
created: 2026-12-18
updated: 2027-01-01
audience: [human, agent]
tags: [server, environment, commands, logs, tensorboard, backfill, annotation]
sources:
  - src/AGENTS.md
  - src/train.py
  - src/tools/export_tensorboard.py
related:
  - 04_Diagnostics/README.md
  - 08_Protocol/research-protocol.md
  - 00_Index/project-overview.md
evidence_level: summary
---

# 服务器环境、运行命令与 TensorBoard 指南

> 本页合并旧版 server 与 tensorboard 两篇文档（旧路径已删除）。训练/test 命令仅展示；**启动前需用户确认并说明 EXP_NAME/config/GPU/command**（AGENTS 安全不变量 3）。

## 1. 环境

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/src/tools/diagnostics:$PWD/src/style-augmentation-master/style-augmentation-master"
run_s() { "$PY" src/tools/zznet_s.py "$@"; }
```

- 默认单 GPU；`DIST.MULTIPROCESSING_DISTRIBUTED` 保持 `False`；仅当前消息要求时用多 GPU。
- `unset LD_LIBRARY_PATH` 避免 `GLIBCXX_3.4.29` 失败；使用 venv python；`MPLCONFIGDIR=/tmp/mpl` 避免 Matplotlib cache warning。
- **以后所有训练和正式测试都必须带上述四个线程上限。** 它们不改模型、损失、增强定义或随机流，只避免 CPU 调度把 GPU 饿死。`src/train.py` 与 `src/tools/test.py` 启动时也会强制写成 `1`，防止漏 export。
- 启动后立刻核对日志：`Thread env: OMP=1 MKL=1 OPENBLAS=1 NUMEXPR=1 torch_threads=1`。若看到 `OMP=` 为空且 `torch_threads=64`，或增强 worker 线程数到几百，立即停止并按原 `EXP_NAME` 续训，不要让阻塞继续跑完。
- 2027-01-01 反例：LayerDecay / BackboneLR 首次双卡未带线程上限，每个增强 worker 256 线程，两路合计约 4434 线程 / 128 核，GPU 利用率反复掉到 0%，step 从约 300 ms 升到 1200–1600 ms/batch。带上限续训后回到约 280–340 ms/batch。
- Server：2 × RTX 5090 31.4 GiB，128 cores，503 GB RAM；ViT-S/16 在线程上限下双卡约 280–360 ms/batch，30 epochs batch 32。
- Dataset root `/opt/data/private/SPEED+`；Agent 工具不得打开其 image/mask/style/label 文件，仅确认的训练/test 进程可加载（类别见 `src/AGENTS.md` §7–§8 / `03_Benchmarks/speed-plus.md`）。
- Pretrained weight check：

```bash
sha256sum -c <<'EOF'
7936e7042985f488f71bc6ba469ce740886783ba13ca674fef5013786a14584f  checkpoints/pretrained/deit3_small_patch16_224_in22k_ft_in1k.pth
EOF
```

## 2. Import check

```bash
PYTHONPATH=src "$PY" -c "from config import cfg; from nets import build_spnv2; from dataset import get_dataloader"
```

`python src/train.py` 会把 `src/` 放进 `sys.path`；tools 通过 `_init_paths.py`（诊断脚本用 `src/tools/diagnostics/_init_paths.py`）。

## 3. 训练与测试

`zznet_s.py` 默认只打印命令；加 `--execute` 才运行并写 `single_model.json`。不要直接复制其打印的子命令。

```bash
run_s train --seeds 2025            # preview
run_s train --seeds 2025 --execute  # run
run_s test --domains lightbox --execute
run_s report                        # read-only summary
run_s ensemble --execute            # diagnostic only, excluded from report
```

Direct calls:

```bash
$PY src/train.py --cfg configs/active/zznet-S-baseline.yaml \
  EXP_NAME zznet-S_baseline_v1_261213_seed2025 SEED 2025 AUTO_RESUME False VERBOSE True

$PY src/tools/test.py --cfg configs/active/zznet-S-baseline.yaml \
  EXP_NAME zznet-S_baseline_v1_261213_seed2025 VERBOSE True \
  TEST.MODEL_FILE zznet-S_baseline_v1_261213_seed2025/model_final.pth.tar \
  TEST.TEST_CSV lightbox/labels/lightbox.csv
```

上述命令默认继承 §1 的四个线程上限。直接调用前必须先 `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`。

- Test CSVs 用 `labels/` 路径：`lightbox/labels/lightbox.csv`、`sunlamp/labels/sunlamp.csv`、`synthetic/labels/validation.csv`；yacs 默认 `lightbox/splits/lightbox.csv` 是不同文件。
- Reported weight：zznet-S `model_final.pth.tar`；历史 B `model_best.pth.tar`。Resume 保留原 EXP_NAME。YAML 若写了 `AUTO_RESUME: False`，续训命令必须显式给 `AUTO_RESUME True`。
- 单 seed 探索 / 多 seed 确认规则见 `08_Protocol/evaluation-and-statistics.md`；新 `EXP_NAME` 规则见 `experiments/AGENTS.md`。

## 4. 后台运行包装

`setsid` 必需：交互 shell 里 `nohup script &` 可能立刻被 signal，log 以 `COMMAND_EXIT_CODE="143"` 结束。`script` 让进度行原地刷新；Ctrl-C 只停 tail。

### 4.1 单 GPU 训练

```bash
export CFG=configs/active/zznet-S-baseline.yaml
export EXP=<YOUR_EXP>
export GPUS=0
mkdir -p logs

echo "EXP=$EXP CFG=$CFG GPUS=$GPUS"
echo "cmd: $PY src/train.py --cfg $CFG EXP_NAME $EXP AUTO_RESUME False VERBOSE True"

setsid script -q -f -c \
  "CUDA_VISIBLE_DEVICES=$GPUS OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl $PY src/train.py --cfg $CFG EXP_NAME $EXP AUTO_RESUME False VERBOSE True" \
  "logs/${EXP}.console.log" </dev/null >/dev/null 2>&1 &
echo "pid $!"
while [ ! -f "logs/${EXP}.console.log" ]; do sleep 0.2; done
tail -f "logs/${EXP}.console.log"
```

Resume：保持 EXP_NAME、GPU count 和四个线程上限。YAML 若为 `AUTO_RESUME: False`，命令行改传 `AUTO_RESUME True`。多 GPU 需 `DIST.MULTIPROCESSING_DISTRIBUTED True` in `-c` + `CUDA_VISIBLE_DEVICES=0,1`，仅在用户要求时。

### 4.2 Domain test

```bash
export CFG=configs/active/zznet-S-baseline.yaml
export EXP=<YOUR_EXP>
export GPUS=0
mkdir -p logs

echo "EXP=$EXP CFG=$CFG GPUS=$GPUS"
echo "cmd: $PY src/tools/test.py --cfg $CFG EXP_NAME $EXP VERBOSE True TEST.TEST_CSV lightbox/labels/lightbox.csv"
setsid script -q -f -c \
  "CUDA_VISIBLE_DEVICES=$GPUS OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl $PY src/tools/test.py --cfg $CFG EXP_NAME $EXP VERBOSE True TEST.TEST_CSV lightbox/labels/lightbox.csv" \
  "logs/${EXP}.test_lightbox.console.log" </dev/null >/dev/null 2>&1 &
echo "pid $!"
while [ ! -f "logs/${EXP}.test_lightbox.console.log" ]; do sleep 0.2; done
tail -f "logs/${EXP}.test_lightbox.console.log"
```

Sunlamp：`sunlamp/labels/sunlamp.csv` / `logs/${EXP}.test_sunlamp.console.log`；synthetic validation：`synthetic/labels/validation.csv` / `logs/${EXP}.test_synthetic.console.log`；epoch weights：`EXP_NAME ${EXP}_eNN` + absolute `TEST.MODEL_FILE`。

### 4.3 Cheap probe / one-epoch pilot

No-training probe（不启动 `train.py`/`test.py`）：

```bash
mkdir -p logs "experiments/probes/$EXP"
echo "EXP=$EXP GPUS=$GPUS"
echo "cmd: $PY src/tools/diagnostics/<probe>.py --cfg <cfg> --ckpt <ckpt> --out experiments/probes/$EXP/<name>.csv"
CUDA_VISIBLE_DEVICES=$GPUS OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl \
    nohup $PY src/tools/diagnostics/<probe>.py --cfg <cfg> --ckpt <ckpt> --out "experiments/probes/$EXP/<name>.csv" \
  > "logs/${EXP}.probe.console.log" 2>&1 &
echo "pid $!"
```

Subset eval：同 §4.2，`TEST.TEST_CSV sunlamp/labels/sunlamp_probe400.csv` 或已有 subset CSV；log `.test_probe.console.log`。
One-epoch pilot：`src/train.py` + `TRAIN.END_EPOCH 1`，仅在用户确认后；log `.console.log`。

### 4.4 Optional tokens

```text
TRAIN.IMAGES_PER_GPU 4
TRAIN.WORKERS 2
TRAIN.END_EPOCH 40
TRAIN.VALID_FREQ 5
TRAIN.SAVE_LAST_EPOCHS 10
TRAIN.TENSORBOARD False
DIST.MULTIPROCESSING_DISTRIBUTED True
--dist-url tcp://127.0.0.1:29577
```

Test 可用 `TEST.IMAGES_PER_GPU 32`（448×448 SPNv3）；memory pressure 降 `TRAIN.IMAGES_PER_GPU`；small `/dev/shm` 降 `TRAIN.WORKERS`。

## 5. TensorBoard server

```bash
env -u LD_LIBRARY_PATH tensorboard --logdir results/tensorboard \
  --port 6006 --bind_all --reload_interval 5
```

Port 6006 busy 用 6007；单实验加 `--logdir_spec name:results/tensorboard/<category>/<EXP>`；本地 `ssh -L 6006:localhost:6006 <server>`。仅在当前消息要求时启动。

## 6. TensorBoard 写入与 tags

- `src/train.py` rank 0 写 scalar 到 `results/tensorboard/<category>/<EXP_NAME>/`；写入失败必须 warn，不能停训练（`utils.tb_figures.safe_write`）。
- `TB_KEY_TAGS` 默认集合：`val/heat_eR`（`E_q*`）、`val/final_pose`（`E_pose*`）、`val/heat_eT*`、可靠性（`val/heat_fail30`、`val/heat_median_eR`、`val/reject`）、优化/数据计数（`train/hmap`、`train/geom_dir`、`train/geom_pos`、`train/geom_ori`、`train/grad_norm`、`train/clip_fraction`、`train/roi_outside`、`augment/*`）、`probe/*`、`perf/*`。`TRAIN.TENSORBOARD_ALL True` 恢复全部 scalar；keep `TB_KEY_TAGS` 与 `tools/export_tensorboard.py:KEY_TAGS` 一致。
- 启动时写一次 panels：`add_custom_scalars` 分组（Accuracy / Reliability / Optimization / Data / Performance / Reference）、`panel/metrics_guide`、HPARAMS（通过 hparams plugin protos 写入 run 自己的 event file）、constant `ref/*`（frozen baseline / Stage-1 target；annotations 非 measurements）。
- `val/*` 是 synthetic convergence；`probe/*` 是 training monitor，不是三域结果；报告数字来自三域测试与磁盘记录，**不来自** `val/*`、`probe/*`、`ref/*`。

### Scalar tags

| Tag | Meaning |
| --- | --- |
| `train/hmap` | training heatmap loss（MSE） |
| `train/geom_dir` | training geometry-direction auxiliary loss `L_aux`（未乘 0.1；v1.9 `midgeom_fixed` / `midgeom_camera`） |
| `train/cad_coord_loss`, `train/cad_depth_loss`, `train/cad_read_weighted` | MiDGeom-CADFeedback / CADReadout readout loss components（coord / depth / 0.1-weighted `L_read`；detached） |
| `train/cad_readout` | MiDGeom-CADReadout independent Block 8 readout loss `L_read`（raw `L_coord + L_depth`；detached） |
| `train/rotation_ce`, `train/rotation_weighted`, `train/rotation_top1`, `train/rotation_gamma_abs` | MiDGeom-RotationCompetition 24 候选姿态判别 CE、加权项（`0.05 * L_comp`）、GT 分数严格最高的比例与 `mean(abs(gamma))`（detached） |
| `train/cad_discrepancy_rms`, `train/cad_injection_rms`, `train/cad_feature_rms`, `train/cad_min_relative_depth` | MiDGeom-CADFeedback detached geometry diagnostics（D RMS / injection RMS / F8 RMS / min relative depth） |
| `train/geom_pos` | auxiliary position term `L_pos`（v1.9 `midgeom_fixed` / `midgeom_camera`） |
| `train/geom_ori` | auxiliary direction term `L_dir`（A/B/D 为 Gaussian-modulated MSE；C/E 为 spatially weighted `G^2 ||V - d||^2`） |
| `val/heat_eR` | synthetic validation `E_q*`，deg ↓ |
| `val/heat_eT_norm_HIL` | synthetic validation normalized `E_t*` |
| `val/heat_pose` | synthetic validation raw `eR + eT` combination（rad + normalized） |
| `val/final_pose` | synthetic validation `E_pose*` |
| `val/heat_fail30` | validation raw angular >30° share |
| `val/heat_median_eR`, `val/reject` | median raw angular error / rejected count（strict spnv3 0） |
| `train/grad_norm`, `train/clip_fraction`, `train/roi_outside` | optimization / target quality |
| `augment/cae_images`, `augment/cae_option5` | images through CAE / latent option 5 count |
| `opt/lr`, `perf/ms_per_batch`, `perf/epoch_seconds` | schedule / cost |
| `probe/final_pose`, `probe/heat_eR`, `probe/heat_fail30` | in-training target-domain subset monitor |

### Image panels

- Gate：`TRAIN.TB_IMAGES`（default False；active configs off）与 `TRAIN.TB_IMAGE_SAMPLES`；图像不影响报告 metrics / weight selection。
- `viz/augment_stages`：startup 首个 val crop 的一次流水线；`pipeline/stages`、`pipeline/inference/{points,heatmaps,errors}`：首个 val epoch 写入（原图→GT RoI→448 input→11 heatmaps→UDP peaks+EPnP；inference 拆成四层点、11 个热图切片、逐点误差三张大图）；`viz/val/sampleNN` 每 val epoch 重写同 fixed crops；`viz/final/sampleNN` 由 `tb_annotate.py` 从 reported weight 写 step 0。
- 图像只来自 synthetic validation；绝不读 HIL 图像做 panel；不得让 panel 选权重/改指标；`TRAIN.TB_IMAGE_SAMPLES` 不超过 `TEST.IMAGES_PER_GPU`；关闭 images 不能禁用 scalar path。

### Panel tags

| Tag | Meaning |
| --- | --- |
| `ref/baseline/<domain>/{Eq,Epose,fail30}` | frozen baseline constant line（3.088/4.062 deg） |
| `ref/target/<domain>/{Eq,fail30}` | Stage-1 target constant line（2.80/3.70 deg） |
| `panel/metrics_guide` | unit/direction/protocol for every tag |
| `panel/run_summary` | full-test table copied from `metrics.csv` |
| HPARAMS | backbone/input/head/sigma/lr/scheduler/epochs/batch/seed/protocol |
| `pipeline/stages` | 同一样本原图（GT 点+框+1.2×裁剪+放大窗）→448→11 heatmaps→UDP peaks+EPnP |
| `pipeline/inference/points` | GT/argmax/DARK/EPnP reprojection 四层点 |
| `pipeline/inference/heatmaps` | 11 heatmap 25×25 邻域 |
| `pipeline/inference/errors` | per-point peak / DARK / reprojection errors |
| `viz/val/sampleNN` | fixed val samples across epochs |
| `viz/augment_stages` | one crop through RC_mix→CAE→style→Table1→normalization |
| `viz/final/sampleNN` | final weight samples written by `tb_annotate.py` at step 0 |

`ref/*` 是 annotation，不是 measurement，不能当结果引用。

### Backfill / annotation

```bash
$PY src/tools/export_tensorboard.py
$PY src/tools/export_tensorboard.py --exp <EXP>
$PY src/tools/export_tensorboard.py --exp <EXP> --force
$PY src/tools/tb_annotate.py --exp <EXP> --samples 6 --force
```

`tb_annotate.py` 写 `pipeline/*`、`viz/augment_stages`、`viz/final/sampleNN`（step 0）、custom-scalar groups、panel metadata、HPARAMS；只 append event dir，不写 table/checkpoint，只读 synthetic validation。没有 `LIVE` 时勿 skip，不删除 event files；不提交 `results/`。

## 7. 日志与路径

- Console：`logs/<EXP_NAME>.console.log`；tests `logs/<EXP_NAME>.test_<domain>.console.log`；probes `logs/<EXP_NAME>.probe.console.log` / `.test_probe.console.log`。
- Rank-0 log：`logs/<EXP_NAME>/train_*/train_rank0.log`；resolved config：`logs/<EXP_NAME>/train_*/config.txt`。
- Checkpoints：`checkpoints/<EXP_NAME>/{checkpoint,model_best,model_final}.pth.tar`；epoch archive `model_e{NN}.pth.tar` when `TRAIN.SAVE_LAST_EPOCHS > 0`（ViT-S/16 ~90 MB each）。
- Tables：`results/tables/<category>/<EXP_NAME>/<domain>/mean_performance.txt`。
- TensorBoard events：`results/tensorboard/<category>/<EXP_NAME>/`。
- Visualizations：`results/visualizations/<EXP_NAME>/`。
- Online probe monitor：`experiments/probes/<category>/<EXP_NAME>/online_probe.csv`。
- Experiment record：`experiments/<category>/<EXP_NAME>/{config.yaml,metrics.csv,notes.md}`。
- Path helper：`src/utils/experiment_paths.py`（`category_of`、`table_dir`、`tensorboard_dir`、`record_dir`、`probe_dir`、`config_path`）；不要手猜 category 目录。
- Reported weight/model_best：zznet-S `model_final`；`model_best` 由 synthetic validation（`VALID_FRACTION:0.1` → 1,184 frames）选出，仅诊断；只在其 `final_pose` 严格更好时重写；HIL/sunlamp/online probe 从不选 epoch。历史 B 线报 `model_best`。

## 8. 诊断脚本路径更新

诊断/探针/审计脚本已从 `src/tools/` 迁移到 `src/tools/diagnostics/`（详见 `04_Diagnostics/README.md`）。旧命令中的 `src/tools/diag_*.py`、`probe_*.py`、`audit_consistency.py`、`audit_d2.py` 应改为 `src/tools/diagnostics/<name>.py`；`_init_paths.py` shim 位于 diagnostics 目录，仍把 `src/` 加入 sys.path。
