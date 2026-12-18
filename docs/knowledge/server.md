# Server commands and environment (single source)

Agent-facing reference (English). This is the only place that owns the server environment variables, launch commands, background wrappers, and the TensorBoard server command. Do not copy these export blocks into other rule files; link here instead.

## 1. Environment

```bash
set -euo pipefail
cd /opt/data/private/zznet
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$PWD/src:$PWD/src/style-augmentation-master/style-augmentation-master"
run_s() { "$PY" src/tools/zznet_s.py "$@"; }
```

- One GPU by default; `DIST.MULTIPROCESSING_DISTRIBUTED` stays `False`. Use more than one GPU only when the current message asks.
- `unset LD_LIBRARY_PATH` avoids the local `GLIBCXX_3.4.29` failure. Use `/opt/data/private/venvs/zz_fyp/bin/python`.
- `MPLCONFIGDIR=/tmp/mpl` silences the Matplotlib cache warning.
- Server: 2 × RTX 5090 31.4 GiB, 128 cores, 503 GB RAM. Training is about 350–360 ms/batch (about 520 s/epoch) for ViT-S/16, 30 epochs, batch 32.
- Dataset root is `/opt/data/private/SPEED+`. Agent tools must not open its image, mask, style, or label files; only confirmed training or test processes load them. Category layout is in `src/AGENTS.md` §7–§8.
- Pretrained weight check:

```bash
sha256sum -c <<'EOF'
7936e7042985f488f71bc6ba469ce740886783ba13ca674fef5013786a14584f  checkpoints/pretrained/deit3_small_patch16_224_in22k_ft_in1k.pth
EOF
```

## 2. Import check

```bash
PYTHONPATH=src "$PY" -c "from config import cfg; from nets import build_spnv2; from dataset import get_dataloader"
```

`python src/train.py` puts `src/` on `sys.path`; tools use `src/tools/_init_paths.py`. Import `config`, `nets`, or `dataset` alone when only that package changed. Run `import torch, yacs, cv2, albumentations` only when the failure is `GLIBCXX` or a missing package.

## 3. Training and testing (foreground)

The `zznet_s.py` orchestrator prints the commands by default; add `--execute` to run and write `single_model.json`. Do not copy its printed subcommands.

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

Test CSVs use the `labels/` paths (`lightbox/labels/lightbox.csv`, `sunlamp/labels/sunlamp.csv`, `synthetic/labels/validation.csv`); the yacs default `lightbox/splits/lightbox.csv` is a different file. Reported weight is `model_final.pth.tar` for zznet-S runs and `model_best.pth.tar` for historical B runs. Resume keeps the original `EXP_NAME` and GPU count and omits `AUTO_RESUME False`.

## 4. Background wrappers

`setsid` is required: in an interactive shell `nohup script &` is signaled immediately and the log ends with `COMMAND_EXIT_CODE="143"`. `script` keeps the progress line refreshing in place. Ctrl-C stops only `tail`.

### 4.1 Single-GPU training

```bash
export CFG=configs/active/zznet-S-baseline.yaml
export EXP=<YOUR_EXP>
export GPUS=0
mkdir -p logs

echo "EXP=$EXP CFG=$CFG GPUS=$GPUS"
echo "cmd: $PY src/train.py --cfg $CFG EXP_NAME $EXP AUTO_RESUME False VERBOSE True"

setsid script -q -f -c \
  "CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl $PY src/train.py --cfg $CFG EXP_NAME $EXP AUTO_RESUME False VERBOSE True" \
  "logs/${EXP}.console.log" </dev/null >/dev/null 2>&1 &
echo "pid $!"
while [ ! -f "logs/${EXP}.console.log" ]; do sleep 0.2; done
tail -f "logs/${EXP}.console.log"
```

Resume: keep the same `EXP_NAME` and GPU count, omit `AUTO_RESUME False` from both the `echo` line and the `-c` string. Multi-GPU needs `DIST.MULTIPROCESSING_DISTRIBUTED True` inside `-c` and `CUDA_VISIBLE_DEVICES=0,1`; use it only when the current message asks.

### 4.2 Domain test

One domain at a time, with its own log:

```bash
export CFG=configs/active/zznet-S-baseline.yaml
export EXP=<YOUR_EXP>
export GPUS=0
mkdir -p logs

echo "EXP=$EXP CFG=$CFG GPUS=$GPUS"
echo "cmd: $PY src/tools/test.py --cfg $CFG EXP_NAME $EXP VERBOSE True TEST.TEST_CSV lightbox/labels/lightbox.csv"
setsid script -q -f -c \
  "CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl $PY src/tools/test.py --cfg $CFG EXP_NAME $EXP VERBOSE True TEST.TEST_CSV lightbox/labels/lightbox.csv" \
  "logs/${EXP}.test_lightbox.console.log" </dev/null >/dev/null 2>&1 &
echo "pid $!"
while [ ! -f "logs/${EXP}.test_lightbox.console.log" ]; do sleep 0.2; done
tail -f "logs/${EXP}.test_lightbox.console.log"
```

Sunlamp uses `sunlamp/labels/sunlamp.csv` and `logs/${EXP}.test_sunlamp.console.log`; synthetic validation uses `synthetic/labels/validation.csv` and `logs/${EXP}.test_synthetic.console.log`. Epoch weights use `EXP_NAME ${EXP}_eNN` and an absolute `TEST.MODEL_FILE`.

### 4.3 Cheap probe or one-epoch pilot

No-training probe scripts (do not launch `train.py` or `test.py`):

```bash
mkdir -p logs "experiments/probes/$EXP"
echo "EXP=$EXP GPUS=$GPUS"
echo "cmd: $PY src/tools/diagnostics/<probe>.py --cfg <cfg> --ckpt <ckpt> --out experiments/probes/$EXP/<name>.csv"
CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl \
nohup $PY src/tools/diagnostics/<probe>.py --cfg <cfg> --ckpt <ckpt> --out "experiments/probes/$EXP/<name>.csv" \
  > "logs/${EXP}.probe.console.log" 2>&1 &
echo "pid $!"
```

Subset eval: same as §4.2 with `TEST.TEST_CSV sunlamp/labels/sunlamp_probe400.csv` or an existing subset CSV; log `logs/${EXP}.test_probe.console.log`.

One-epoch pilot: `src/train.py` plus `TRAIN.END_EPOCH 1`, only when the user confirms this job; log `logs/${EXP}.console.log`.

### 4.4 Optional tokens

Put overrides on the python command inside `-c`:

```bash
TRAIN.IMAGES_PER_GPU 4
TRAIN.WORKERS 2
TRAIN.END_EPOCH 40
TRAIN.VALID_FREQ 5
TRAIN.SAVE_LAST_EPOCHS 10
TRAIN.TENSORBOARD False
DIST.MULTIPROCESSING_DISTRIBUTED True
--dist-url tcp://127.0.0.1:29577
```

Test runs may set `TEST.IMAGES_PER_GPU 32` for a 448×448 SPNv3 test. Memory pressure: lower `TRAIN.IMAGES_PER_GPU`. Small `/dev/shm`: lower `TRAIN.WORKERS`.

## 5. TensorBoard server

```bash
env -u LD_LIBRARY_PATH tensorboard --logdir results/tensorboard \
  --port 6006 --bind_all --reload_interval 5
```

If port 6006 is busy use `6007`; for one experiment add `--logdir_spec name:results/tensorboard/<category>/<EXP>`. Local view: `ssh -L 6006:localhost:6006 <server>`. Tag, panel, and backfill details are in [tensorboard.md](tensorboard.md).

## 6. Logs and result paths

- Console follow: `logs/<EXP_NAME>.console.log`; tests: `logs/<EXP_NAME>.test_<domain>.console.log`; probes: `logs/<EXP_NAME>.probe.console.log` / `.test_probe.console.log`.
- Rank-0 log: `logs/<EXP_NAME>/train_*/train_rank0.log`; resolved config: `logs/<EXP_NAME>/train_*/config.txt`.
- Checkpoints: `checkpoints/<EXP_NAME>/{checkpoint,model_best,model_final}.pth.tar`; epoch archive `model_e{NN}.pth.tar` when `TRAIN.SAVE_LAST_EPOCHS > 0` (about 90 MB each for ViT-S/16).
- Tables: `results/tables/<category>/<EXP_NAME>/<domain>/mean_performance.txt`.
- TensorBoard events: `results/tensorboard/<category>/<EXP_NAME>/`.
- Visualizations: `results/visualizations/<EXP_NAME>/`.
- Online probe monitor: `experiments/probes/<category>/<EXP_NAME>/online_probe.csv`.
- Experiment record: `experiments/<category>/<EXP_NAME>/{config.yaml,metrics.csv,notes.md}`.

Path mapping helper: `src/utils/experiment_paths.py` (`category_of`, `table_dir`, `tensorboard_dir`, `record_dir`, `probe_dir`, `config_path`). Do not guess category directories by hand.
