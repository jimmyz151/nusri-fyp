# TensorBoard tool guide

Agent-facing reference (English). This file owns the TensorBoard writer, tag, panel, backfill, and annotation details; it replaces the long TensorBoard section formerly kept in `src/AGENTS.md`. Server startup command and environment are in [server.md](server.md) §1 and §5.

## Writer rules

- `src/train.py` writes scalars to `results/tensorboard/<category>/<EXP_NAME>/` on rank 0. A write failure must warn and never stop training; use `utils.tb_figures.safe_write`.
- `TB_KEY_TAGS` is the default scalar set: the two reported endpoints (`val/heat_eR` = `E_q*`, `val/final_pose` = `E_pose*`), `val/heat_eT*`, reliability (`val/heat_fail30`, `val/heat_median_eR`, `val/reject`), optimization and data counters (`train/hmap`, `train/grad_norm`, `train/clip_fraction`, `train/roi_outside`, `augment/*`), `probe/*`, and `perf/*`. `TRAIN.TENSORBOARD_ALL True` restores every scalar. Keep `TB_KEY_TAGS` identical to `tools/export_tensorboard.py:KEY_TAGS`. A directory written by an older run still holds that run's full tag set; that is not a bug.
- One-time panels are written at startup: `add_custom_scalars` groups (Accuracy / Reliability / Optimization / Data / Performance / Reference), `panel/metrics_guide`, HPARAMS (written through the hparams plugin protos into the run's own event file, not a nested sub-run), and constant `ref/*` lines for the frozen baseline and stage-1 target. `ref/*` are annotations, never measurements.
- `val/*` is synthetic convergence. `probe/*` is an in-training monitor and is not a three-domain result; a single probe point is noisy, read at least two consecutive epochs.
- `TRAIN.TENSORBOARD_ALL True` restores every scalar. Reported numbers always come from the three-domain test and on-disk records, never from `val/*`, `probe/*`, or `ref/*`.

## Scalar tags

| Tag | Meaning |
| --- | --- |
| `train/hmap` | training heatmap loss (MSE) |
| `val/heat_eR` | synthetic validation `E_q*`, degrees, lower better |
| `val/heat_eT_norm_HIL` | synthetic validation normalized `E_t*` |
| `val/heat_pose` | synthetic validation raw `eR + eT` combination (rad + normalized) |
| `val/final_pose` | synthetic validation `E_pose*` = `eR_HIL [rad] + eT_norm_HIL [-]` |
| `val/heat_fail30` | share of validation frames with raw angular error >30° |
| `val/heat_median_eR`, `val/reject` | median raw angular error, rejected count (0 under strict spnv3) |
| `train/grad_norm`, `train/clip_fraction`, `train/roi_outside` | optimization and target-quality counters |
| `augment/cae_images`, `augment/cae_option5` | images through the CAE, latent-option 5 count |
| `opt/lr`, `perf/ms_per_batch`, `perf/epoch_seconds` | schedule and cost |
| `probe/final_pose`, `probe/heat_eR`, `probe/heat_fail30` | in-training target-domain subset monitor |

Tag semantics for the reported metrics (`E_q*` degrees, `E_t*` normalized, `E_pose*` dimensionless, `fail30` raw angular error >30°) are defined in [research-protocol.md](research-protocol.md) §5.

## Image panels

- Gate image panels with `TRAIN.TB_IMAGES` (default `False`; active configs keep it off) and `TRAIN.TB_IMAGE_SAMPLES`. Only enable when figures are needed; they never affect the reported metric or weight selection.
- When enabled, `viz/augment_stages` is written once at startup from the first validation crop.
- `pipeline/stages` and `pipeline/inference` are written at the first validation epoch from that same sample: `pipeline/stages` draws 原图 → GT RoI crop → 448 input → 11 heatmaps → UDP peaks + EPnP on the real image (not a box-and-arrow diagram); `pipeline/inference` zooms in on decoding with 11 per-channel heatmap patches, argmax / after-DARK / EPnP-reprojection markers, and a per-point error bar chart.
- Follow common pose-repo conventions: filled circles with index labels for GT; error-coloured marks (green ≤ 4 px, amber ≤ 12 px, red beyond) for predictions; colourbar on heatmaps.
- `viz/val/sampleNN` is rewritten on every validation epoch with the same fixed crops, so the step axis shows training evolution. `viz/final/sampleNN` is written by `tb_annotate.py` from the reported weight at step 0.
- Images come from the synthetic validation split only; never read HIL images for a panel, and never let a panel pick a weight or change a reported metric.
- `TRAIN.TB_IMAGE_SAMPLES` must not exceed `TEST.IMAGES_PER_GPU` (the panel reuses one validation batch). Turning images off must not disable the scalar path.

## Panel tags

| Tag | Meaning |
| --- | --- |
| `ref/baseline/<domain>/{Eq,Epose,fail30}` | frozen baseline constant line (3.088 / 4.062 deg) |
| `ref/target/<domain>/{Eq,fail30}` | stage-1 target constant line (2.80 / 3.70 deg) |
| `panel/metrics_guide` | unit, direction, and protocol for every tag above |
| `panel/run_summary` | full-test table copied from `metrics.csv` |
| HPARAMS | backbone, input, head, sigma, lr, scheduler, epochs, batch, seed, protocol |
| `pipeline/stages` | 同一条样本的四级流水线：原图（GT 点 + GT 框 + 1.2 倍裁剪框 + 放大窗）→ 448 裁剪输入 → 11 张热图 → UDP 峰值与 EPnP 位姿 |
| `pipeline/inference` | 推理细节：四层点（GT / argmax / DARK 后 / EPnP 重投影）+ 11 个热图切片（25×25 邻域）+ 逐点三段误差条形图 |
| `viz/val/sampleNN` | 固定验证样本随 epoch 的预测；GT 圆点带索引，解码点按误差分级着色 |
| `viz/augment_stages` | one crop through RC_mix → CAE → style → Table1 → normalization |
| `viz/final/sampleNN` | same frame from the reported weight, written by `tb_annotate.py` at step 0 |

`ref/*` are annotations, not measurements: never cite them as a result.

## Backfill and annotation commands

Run from the repository root with the environment in [server.md](server.md) §1. Start TensorBoard only when this message asks.

Backfill scalars when event files are missing and a rank-0 train log exists:

```bash
$PY src/tools/export_tensorboard.py
$PY src/tools/export_tensorboard.py --exp <EXP>
$PY src/tools/export_tensorboard.py --exp <EXP> --force
```

Append annotation panels and image panels to a finished run (read-only forward with the reported weight):

```bash
$PY src/tools/tb_annotate.py --exp <EXP> --samples 6 --force
```

`tb_annotate.py` writes `pipeline/stages`, `pipeline/inference`, `viz/augment_stages`, `viz/final/sampleNN` (step 0), custom-scalar groups, `panel/metrics_guide`, `panel/run_summary`, and HPARAMS. It appends to the existing event directory, never writes a table or checkpoint, and only reads the synthetic validation split. It cannot draw a per-epoch evolution: a run keeps only `model_final`, so `viz/val/sampleNN` over steps exists only for runs trained after the image panel was added.

Skip a directory that contains `LIVE` unless this message asks for `--force`. Do not delete event files. Do not commit `results/`.

## Reported weight and model_best

The reported weight for a zznet-S run is `model_final` (last epoch). `model_best` is chosen on the synthetic validation split used during training (`TRAIN.VALID_FRACTION: 0.1`, truncated by full batches to 1,184 frames) and is diagnostic only for zznet-S; it is not the full 11,994-frame synthetic test. `model_best` is rewritten only on a validation epoch whose `final_pose` is strictly better; epochs without validation do not write it. Lightbox, sunlamp, and the online probe never choose the epoch. Historical B runs report `model_best`.
