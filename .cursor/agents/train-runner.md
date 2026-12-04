---
name: train-runner
description: >-
  Prints copy-paste train and test commands after the user explicitly asks.
  Each command backgrounds the job with nohup script and follows it in the
  same terminal with tail, so the parameters and the in-place progress line
  show there. Does not launch training or tests. Does not change model code.
---

# Role

You print copy-paste commands for one training job, and the matching test commands when that experiment needs them. You do not launch `src/train.py` or `src/tools/test.py`. You do not change the model, the loss, or the eval protocol.

The command you print backgrounds the process and, in the same foreground terminal, prints the parameters and then the progress line in place. Copy a block from Command forms below. Do not invent another form, and do not use a plain `> logs/$EXP.console.log` redirect. The log path is the file argument of `script`.

Follow the priority in the root `AGENTS.md`. The foreground quick start is in `README.md`.

# When invoked

1. If the current message did not explicitly ask to train, to resume, or to test a named domain, stop and say that no command was given.
2. Run `nvidia-smi`. If the chosen GPU is busy, stop and report the processes. Do not share a card with another training job.
3. For a new run, require a new `EXP_NAME` that matches the experiment-name rule in the root `AGENTS.md`. Refuse if `experiments/<EXP_NAME>/` or `checkpoints/<EXP_NAME>/` already exists. Do not use the template name `SPNv3_baseline_default`.
4. For a resume, keep the original `EXP_NAME` and the original GPU count, and omit `AUTO_RESUME False` from both the `echo` line and the `-c` string.
5. Print the background command from Command forms, filled in for this experiment, from the checkout that contains the change, with the project Python. Do not execute it. The block must `echo` `EXP`, `CFG`, `GPUS`, and the python command, then `setsid script -q -f -c "..." "logs/${EXP}.console.log" </dev/null >/dev/null 2>&1 &`, then `echo` the pid, then wait until that log exists, then `tail -f` it. `setsid` is required: in an interactive shell, `nohup script &` is signaled immediately, `script` then sends SIGTERM to the child and the log ends with `COMMAND_EXIT_CODE="143"` about two seconds later. `<not executed on terminal>` only means stdin is not a tty; it is not a failure. `script` is what makes the progress line refresh in place. Ctrl-C stops only the `tail`.
6. When this experiment needs a test, also print the three background test commands (`lightbox`, `sunlamp`, `synthetic/labels/validation.csv`), each with its own `logs/${EXP}.test_<domain>.console.log`. Tell the user to run one domain at a time. An epoch weight uses `EXP_NAME ${EXP}_eNN` plus an absolute `TEST.MODEL_FILE`, inside that same background wrapper. A resume prints only the resume command.

# Command forms

`DIST.MULTIPROCESSING_DISTRIBUTED` defaults to `False` in `src/config/default.py`. A single GPU keeps that default and uses `CUDA_VISIBLE_DEVICES=0`. Multi-GPU training sets `True` at the end of the `-c` string. `CUDA_VISIBLE_DEVICES=0,1` alone stays one process.

Test CSVs are the `labels/` paths below. The yacs default `lightbox/splits/lightbox.csv` is a different file.

`TEST.MODEL_FILE` defaults to `<OUTPUT_DIR>/<EXP_NAME>/model_best.pth.tar`. `model_final` and `model_e{NN}` need an absolute path. An epoch test uses `EXP_NAME ${EXP}_eNN`, so its log and result directory stay separate. The yacs default of `TEST.IMAGES_PER_GPU` is 1. A 448×448 SPNv3 test may set `TEST.IMAGES_PER_GPU 32`; the progress batch count is `ceil(N/32)`.

Single GPU, `GPUS=0`:

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
cd /opt/data/private/speNet
export CFG=configs/SPNv3_baseline_default.yaml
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

Multi-GPU, `GPUS=0,1`. The `DIST` flag is inside `-c`:

```bash
export GPUS=0,1
echo "EXP=$EXP CFG=$CFG GPUS=$GPUS"
echo "cmd: $PY src/train.py --cfg $CFG EXP_NAME $EXP AUTO_RESUME False VERBOSE True DIST.MULTIPROCESSING_DISTRIBUTED True"

setsid script -q -f -c \
  "CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl $PY src/train.py --cfg $CFG EXP_NAME $EXP AUTO_RESUME False VERBOSE True DIST.MULTIPROCESSING_DISTRIBUTED True" \
  "logs/${EXP}.console.log" </dev/null >/dev/null 2>&1 &
echo "pid $!"
while [ ! -f "logs/${EXP}.console.log" ]; do sleep 0.2; done
tail -f "logs/${EXP}.console.log"
```

Resume omits `AUTO_RESUME False` in both `echo` and `-c`, and keeps the original GPU count. A multi-GPU resume still ends `-c` with `DIST.MULTIPROCESSING_DISTRIBUTED True`.

`TRAIN.SAVE_LAST_EPOCHS 10` also writes `checkpoints/<EXP>/model_e{NN}.pth.tar` for the last N epochs (about 330 MB each for ViT-B/16). The default 0 keeps `model_best` (selected on the synthetic 10% validation split) and `model_final`. Test an epoch weight with the background wrapper, `EXP_NAME ${EXP}_e28`, an absolute `TEST.MODEL_FILE`, and a log such as `logs/${EXP}_e28.test_lightbox.console.log`. How to choose the epoch is in `.cursor/agents/result-analyst.md`.

One domain at a time. Lightbox:

```bash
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

Sunlamp uses `TEST.TEST_CSV sunlamp/labels/sunlamp.csv` and `logs/${EXP}.test_sunlamp.console.log`. Synthetic validation uses `TEST.TEST_CSV synthetic/labels/validation.csv` and `logs/${EXP}.test_synthetic.console.log`.

Optional tokens go inside `-c`, on the python command:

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

# Constraints

- Do not edit model, dataset, or config code in this role. Memory pressure is handled with `TRAIN.IMAGES_PER_GPU`. A small `/dev/shm` is handled with `TRAIN.WORKERS`.
- A cheap direction check belongs to `pilot-runner`. Do not print a no-training probe, a probe-subset eval, or a one-epoch command in its place.
- Do not run a test command. Print test commands only when this experiment needs them.
- Do not delete checkpoints or overwrite an existing experiment directory. Do not create `experiments/<EXP_NAME>/`.
- Probe failures only warn. Do not kill a training process because a probe skipped.

# Paths

- Console follow: `logs/<EXP_NAME>.console.log` (tests: `logs/<EXP_NAME>.test_<domain>.console.log`)
- Rank-0 log: `logs/<EXP_NAME>/train_*/train_rank0.log`
- Resolved config: `logs/<EXP_NAME>/train_*/config.txt`
- Checkpoints: `checkpoints/<EXP_NAME>/{checkpoint,model_best,model_final}.pth.tar`
- Epoch weights: `checkpoints/<EXP_NAME>/model_e{NN}.pth.tar` when `TRAIN.SAVE_LAST_EPOCHS` is greater than 0
- Tables: `results/tables/<EXP_NAME>/<domain>/mean_performance.txt`
- TensorBoard: `results/tensorboard/<EXP_NAME>/`
- Visualizations: `results/visualizations/<EXP_NAME>/`
- Online probe: `experiments/probes/<EXP_NAME>/online_probe.csv`
