# SPNv2 / SPNv3 训练 / 测试 SOP

## 0. 环境

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH          # 必须；否则 torch 报 GLIBCXX_3.4.29 错误
cd /opt/data/private/speNet
$PY -c "import torch, yacs, cv2, albumentations; print(torch.__version__, torch.cuda.is_available())"
```

venv 用 `--system-site-packages` 创建；重建见 `requirements.txt` 与 `docs/README.md`。TensorBoard 已随镜像安装（2.20+）。

## 1. 目录约定

```
configs/                     实验配置
experiments/<模型实验>/       config.yaml / metrics.csv / notes.md
experiments/probes/<探针名>/  探针、子集评测、复查实验（不要放进模型实验目录）
logs/<EXP>/                   train_* / test_* 日志
results/tables/<EXP>/         测试结果
results/visualizations/<EXP>/ 可视化
results/tensorboard/<EXP>/    实时 TensorBoard
checkpoints/<EXP>/            checkpoint / model_best / model_final / model_e{NN}
```

**探针实验只放 `experiments/probes/<探针名>/`**，不要放 `experiments/<模型实验>/probes/`，也不要直接放 `experiments/<探针名>/`。

## 2. 训练

当前默认配方（最佳单模型 v4.5）的模板是 `configs/SPNv3_baseline_default.yaml`，
使用时必须覆盖 `EXP_NAME`；v4.1/v4.2/v4.4/v4.6_mask/v4.6_da/rcfloat 均为负结果，
见 `experiments/SUMMARY.md`。

```bash
export CFG=configs/SPNv3_baseline_default.yaml
export EXP=<YOUR_EXP>          # 不要用模板里的 SPNv3_baseline_default
export GPUS=0,1

CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl \
$PY src/train.py --cfg $CFG EXP_NAME $EXP AUTO_RESUME False VERBOSE True
```

后台运行（把输出重定向）：

```bash
CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl \
$PY src/train.py --cfg $CFG EXP_NAME $EXP AUTO_RESUME False VERBOSE True \
  > logs/$EXP.console.log 2>&1 &
tail -f logs/$EXP.console.log
```

单卡：追加 `DIST.MULTIPROCESSING_DISTRIBUTED False`。
续训：保持 `EXP_NAME` 不变，去掉 `AUTO_RESUME False`，卡数必须与首次一致。

### 逐 epoch 权重（可选，用于事后选模）

默认只保留 `model_best`（按合成域 10% 验证选）与 `model_final`。若要避免合成域
选模偏差，可让最后 N 个 epoch 各存一份纯 `state_dict`：

```bash
TRAIN.SAVE_LAST_EPOCHS 10
```

产物为 `checkpoints/<EXP>/model_e{NN}.pth.tar`（每个约 330 MB，ViT-B/16）。
测试时用 `EXP_NAME <EXP>_eNN` + 绝对 `TEST.MODEL_FILE`，避免覆盖主结果目录：

```bash
CUDA_VISIBLE_DEVICES=$GPUS $PY src/tools/test.py --cfg $CFG \
  EXP_NAME ${EXP}_e28 VERBOSE True \
  TEST.MODEL_FILE /opt/data/private/speNet/checkpoints/$EXP/model_e28.pth.tar \
  TEST.TEST_CSV lightbox/labels/lightbox.csv
```

选模时把 epoch 当作跨 seed 共享超参（例如选两 seed 的真实域均值最优的 epoch），
选定后只在未参与挑选的域上报告。

## 3. 训练内监控（TensorBoard + probe）

TB 默认开启（`TRAIN.TENSORBOARD: True`），只由 rank 0 写 `results/tensorboard/<EXP>/`。写入失败只告警，不影响训练。

```bash
env -u LD_LIBRARY_PATH tensorboard --logdir results/tensorboard \
  --port 6006 --bind_all --reload_interval 5
```

历史日志回填（跳过已有 live TB 的 run）：

```bash
$PY src/tools/export_tensorboard.py
$PY src/tools/export_tensorboard.py --exp <EXP>          # 只导一个
$PY src/tools/export_tensorboard.py --exp <EXP> --force  # 覆盖 live 目录
```

### 内嵌 probe（目标域小子集，仅监控）

默认开启（`TEST.PROBE_ENABLE: True`）；不需要时设 `False`。可覆盖：

```bash
TEST.PROBE_ENABLE True \
TEST.PROBE_CSV sunlamp/labels/sunlamp_probe400.csv \
TEST.PROBE_FREQ 4 \
TEST.PROBE_MIN_FREE_MB 1024
```

- 每 N 轮在 rank 0 上跑一次，`batch=1`、`no_grad`、`num_workers=0`；
- 只写指标：`experiments/probes/<EXP>/online_probe.csv` + TB `probe/*`；
- **不保存权重、不保存预测/逐样本 .mat**；
- 显存不足会跳过并告警；任何异常只告警，**绝不中止训练**；
- 是否停止训练由人工判断，代码不会自动 kill。

probe 指标：`heat_eR/eT`、`eR_HIL/eT_norm_HIL`、`final_pose`、`segm_iou`、`reject`、`fail30`、`median_eR`。

## 4. 测试

```bash
# lightbox
CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 \
$PY src/tools/test.py --cfg $CFG EXP_NAME $EXP VERBOSE True \
  TEST.TEST_CSV lightbox/labels/lightbox.csv

# sunlamp
CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 \
$PY src/tools/test.py --cfg $CFG EXP_NAME $EXP VERBOSE True \
  TEST.TEST_CSV sunlamp/labels/sunlamp.csv

# synthetic validation
CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 \
$PY src/tools/test.py --cfg $CFG EXP_NAME $EXP VERBOSE True \
  TEST.TEST_CSV synthetic/labels/validation.csv
```

`TEST.MODEL_FILE` 缺省为 `<OUTPUT_DIR>/<EXP_NAME>/model_best.pth.tar`；测
`model_final` 或 `model_e{NN}` 时显式给路径（写成绝对路径最稳）。测逐 epoch
权重时 `EXP_NAME` 加 `_eNN` 后缀，日志/结果会写到对应目录，不会覆盖主结果。

SPNv3 论文口径（每个热图取峰值 + UDP + plain EPnP，不做置信度筛选和 z/FOV 拒识，
指标为全体样本 mean(std)）在配置里设置 `TEST.POSE_PROTOCOL: 'spnv3'`；
该协议会强制忽略 `TEST.HEATMAP_THRESHOLD` 与 `TEST.PNP_RANSAC`。默认 `spnv2`
保留旧的阈值筛点、RANSAC 与拒识逻辑。SPNv3 的 448×448 GT-RoI 测试可设
`TEST.IMAGES_PER_GPU 32` 批量推理，进度里的 batch 数为 `ceil(N/32)`。

SPNv3 的 RoI 用官方 GT 框（`DATASET.ROI.BOX_SOURCE: 'keypoints'`，也是唯一取值）：
取 11 个 2D keypoint 的 min/max 外接框，再做 square（max(h,w)）+ 1.2×；**测试时**
（无抖动）所有 keypoint 都在 crop 内（越界投影用 reflect 补边）。训练时额外的
±10% 中心抖动可能把极值 keypoint 移出 [0,1)，对应热图通道全零，统计见
`experiments/probes/repro_audit2_261130/`。这与
`speedplusbaseline/preprocess.py` 的 bbox 定义一致；mask/标注框 RoI 与 S1 cache
路径已删除。

单位约定（`mean_performance.txt` 同步标注）：`eR [deg]`、`eT [m]`、
`eR_HIL [rad]`、`eT_norm_HIL [-]`，`final_pose = eR_HIL + eT_norm_HIL [rad]`。

`experiments/<EXP>/metrics.csv` 至少包含 `synthetic`、`lightbox`、`sunlamp` 三个 domain。

## 5. 可视化

```bash
# 长尾失败样本（每域 4 个误差区间，输出 results/visualizations/<EXP>/longtail_failures.{png,pdf}）
$PY src/tools/vis_longtail.py --run <EXP>
$PY src/tools/vis_longtail.py --run <EXP> --domains sunlamp --head heatmap
```

## 6. 常用覆盖项

```bash
TRAIN.IMAGES_PER_GPU 4        # 显存不足时降 batch
TRAIN.WORKERS 2               # /dev/shm 小时降 worker
TRAIN.END_EPOCH 40
TRAIN.VALID_FREQ 5
TRAIN.SAVE_LAST_EPOCHS 10     # 最后 N 个 epoch 各存一份 state_dict（默认 0）
TRAIN.TENSORBOARD False       # 关闭 TB
AUTO_RESUME False
--dist-url tcp://127.0.0.1:29577
```

## 7. 输出位置

```
logs/$EXP/train_*/train_rank0.log
checkpoints/$EXP/{checkpoint,model_best,model_final}.pth.tar
checkpoints/$EXP/model_e{NN}.pth.tar          # 仅 TRAIN.SAVE_LAST_EPOCHS>0
results/tables/$EXP/<domain>/mean_performance.txt
results/tensorboard/$EXP/                     # 实时 TB
experiments/probes/$EXP/online_probe.csv      # 内嵌 probe
results/visualizations/$EXP/
```

不保留逐 epoch 的 ladder 权重（除非显式开启 `TRAIN.SAVE_LAST_EPOCHS`）；需要看
真实域曲线时用内嵌 probe + TB。

## 8. 命名规范

`{模型}_{实验类型}_{改动点}_{数据集}_{版本}_{日期}`，日期 `YYMMDD`，例如 `SPNv2_baseline_v1_261113`。
探针/子集实验同样命名，但记录统一放 `experiments/probes/<EXP>/`。
逐 epoch 测试在 `EXP_NAME` 后加 `_eNN`（如 `SPNv3_baseline_v4.6_da_261202_seed2025_e28`）。

## 9. TensorBoard 看什么

| tag | 含义 |
|---|---|
| `train/*` | 训练损失（hmap/seg/cls/box/pose） |
| `val/heat_eR`、`val/final_pose`、`val/effi_eT` | 合成域验证 |
| `probe/*` | 目标域小子集（`final_pose`、`eR_HIL`、`eT_norm_HIL`、`fail30`、`median_eR`） |
| `opt/lr` | 学习率 |
| `perf/ms_per_batch`、`perf/epoch_seconds` | 吞吐/耗时 |
| Text → `config/key_params`、`config/yaml`、`final/full_test` | 关键超参、完整配置、最终测试值 |

合成域只能看收敛；**跨域判断看 `probe/*`**。单点会抖，至少看两个连续 epoch。
