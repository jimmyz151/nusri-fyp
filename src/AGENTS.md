# AGENTS Guidelines for src/

`src/` is the training and test library. `python src/train.py` puts this directory on `sys.path`. Tools do the same through `src/tools/_init_paths.py`.

## 1. Import the module you changed

Before editing training, inference, RoI, or loss code, read `README.md`, the main config `configs/active/zznet-S-baseline.yaml`, and the file you are about to edit.

Experiment paths come from `src/utils/experiment_paths.py` (`category_of`, `table_dir`, `tensorboard_dir`, `record_dir`, `probe_dir`, `config_path`). Use those helpers instead of joining `results/tables/<EXP>` by hand; the categories are listed in `experiments/INDEX.md`. The historical B snapshot `zznet_baseline.yaml` is archived under `configs/archive/`; do not retune it. After the edit, import that module from the repository root. Environment setup and the canonical import check are in [server-and-tensorboard.md](../docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md) §1–§2; do not copy the export block here.

Import the package you edited when the check does not cover it: `config`, `nets`, or `dataset`. Run `import torch, yacs, cv2, albumentations` only when the failure is `GLIBCXX` or a missing package.

## 2. Put new code in the package that already owns it

| Path | Owns |
| --- | --- |
| `train.py` | Training entry, TensorBoard scalars, online probe CSV |
| `tools/test.py` | Test entry. Other one-off operating tools also live in `tools/` |
| `tools/diagnostics/` | All diagnostic, probe and audit scripts (`diag_*`, `probe_*`, `audit_consistency`, `audit_d2`); unified location, see its `README.md` and `docs/zznet-knowledge/04_Diagnostics/README.md` |
| `tools/tb_annotate.py` | Read-only backfill of TensorBoard panels for a finished run: pipeline diagram, augmentation stages, final predictions |
| `tools/shirt_eval.py` | SHIRT external adapter: label prepare, geometry check, fixed-weight ROE1/ROE2 run |
| `config/default.py` | yacs defaults, validity checks, and the short comment on each key |
| `dataset/` | SPEED+ loading, RoI, augmentation, heatmap targets |
| `nets/` | ViT backbone (`backbones/vitpose.py`), ViTPose heatmap head (`heads/vitpose.py`), loss, and heatmap ensemble |
| `engine/` | `trainer.py` and `inference.py` |
| `solver/` | Optimizer, learning-rate schedule, GradScaler |
| `utils/` | Checkpoints, metrics, postprocess, shared RoI helpers |
| `utils/tb_figures.py` | TensorBoard figures and panels: pipeline diagram, metric guide, augmentation stages, prediction frames. Side-effect free; `train.py` and `tools/tb_annotate.py` decide when to write |

A new config key needs a default, a validity check, and a short comment in `config/default.py`. The experiment YAML sets that same key; see `configs/AGENTS.md`. `nets/build.py:build_spnv2` is the model factory. `dataset/build.py:build_dataset` builds `ROISPEEDPLUSDataset`; the non-RoI branch is gone. The old EfficientDet / EfficientNet / BiFPN / ConvNeXt backbones, EfficientPose / segmentation heads, anchor and CIOU / focal / SPEED / transformation losses, and the ODR adapter were removed on 2026-12-13. Do not reintroduce them as a side effect; historical YAML under `configs/archive/` is read-only.

Match the surrounding style. Newer files in this tree use short Chinese comments. Edit only files that belong to the task. Leave the existing SLAB copyright headers in place.

## 3. Keep the strict spnv3 path inside these files

Reported runs use `TEST.POSE_PROTOCOL: 'spnv3'`. The yacs fallback in `config/default.py` is `'spnv2'`. `final_pose = eR_HIL [rad] + eT_norm_HIL [-]`. zznet-S runs report the last epoch, `model_final.pth.tar`; `model_best` is diagnostic only. Historical B runs keep `model_best`.

- `engine/inference.py`: when `TEST.POSE_PROTOCOL == 'spnv3'`, heatmap threshold is `None`, RANSAC is off, and camera rejection is off. The protocol sets those values itself. A command-line override of `TEST.HEATMAP_THRESHOLD` or `TEST.PNP_RANSAC` must not change this path.
- `nets/ensemble.py` uses that same postprocess: all peaks, Huang UDP (unit-length scale and DARK), plain EPnP, no point filtering, no rejection, and no RANSAC.
- `config/default.py` rejects any `MODE=baseline` run that is not the single fully fine-tuned heatmap model: synthetic train/val CSVs, strict spnv3, no HIL probe, no ensemble, no ODR, no `PRETRAIN_FILE`, no frozen backbone, one `heatmap` head, `LOSS_FACTORS [1.0]`, `NECK.NAME 'none'`, `HEATMAP_LOSS 'mse'`. Do not weaken that block so a probe can pass; probes use their own subset and leave the reported protocol untouched. The one documented exception is `TEST.ENSEMBLE_DIAGNOSTIC`, which only opens when `EXP_NAME` carries `_ensdiag` and the members are the three seed runs: `configs/active/zznet-S-ens3diag.yaml` plus `zznet_s.py ensemble` are the paper-† heatmap ensemble for diagnostics. They write `ensemble_diagnostic.json`, never `single_model.json`, and `report` ignores them.
- `MODE=research` is the only place model design opens: generic `vitpose_vit` backbone (architecture in `VIT_MODEL_NAME`), `NECK.NAME`, extra heads from `nets.heads.HEADS`, registry losses from `nets.loss.LOSSES`, inference-internal predicted region features through the shared `context`. It does not relax the evaluation protocol: `spnv3`, `TEST.HEAD ['heatmap']`, single model, no probe, no ensemble, UDP, 11 points, RoI x1.2 and the SPEED+ thresholds are still required. Only the 11 heatmaps reach the solver. `tools/test.py` always writes `cost.json` with Params and FLOPs; `TEST.REPORT_COST True` adds latency, and `src/tools/cost_report.py` is the standalone measurement.
- `DATASET.ROI.BOX_SOURCE` stays `'keypoints'`. The check is in `config/default.py` and `dataset/ROISPEEDPLUSDataset.py`. The test RoI is the min/max box of the 11 keypoints, made square, then scaled by 1.2.
- Mask RoI, annotation-box RoI, and two-stage crop inference stay removed unless the current message reopens that direction. Record the reopen in the `default.py` comment and in `notes.md`.
- TensorBoard writer rules, scalar tags, panel designs, image gating, and backfill/annotation details are in [server-and-tensorboard.md](../docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md) §6. Keep `TB_KEY_TAGS` identical to `tools/export_tensorboard.py:KEY_TAGS`; a write failure warns and must not stop training; `ref/*` are annotations, never measurements. The server command and environment are in the same file §1 and §5.
- The online probe defaults to on (`TEST.PROBE_ENABLE`). A zznet-S run sets it False and must stay False. Overrides are `TEST.PROBE_CSV` (`sunlamp/labels/sunlamp_probe400.csv`), `TEST.PROBE_FREQ` (4), and `TEST.PROBE_MIN_FREE_MB` (1024). Every N epochs, rank 0 runs it at batch 1, `no_grad`, `num_workers` 0. It writes scalar metrics to `experiments/probes/<category>/<EXP>/online_probe.csv` and TensorBoard `probe/*`. It does not save weights, predictions, or per-sample mats. Low memory or any other probe error warns and must not stop training.

### 3.1 · What a reported number means

- Units. `E_q*` is degrees; `E_t*` is normalized and dimensionless; `E_pose* = eR_HIL [rad] + eT_norm_HIL [-]` is dimensionless. `heat_eR`, `heat_eT`, and `heat_pose` are intermediate values and cannot be compared with Table 8 directly.
- `heat_fail30` is the share of frames whose raw angular error is above 30 degrees. It is the pre-registered severe-failure event; the above-10, above-90, and above-150 counts are descriptors only.
- `inference.py` already writes `heat_fail30` per run. A per-sample `.mat` keeps the raw angular error, so any other threshold is recomputed, never estimated.
- Rejections, failed solves, and non-finite outputs stay in the denominator as failures. Never fill a failed sample with zero error.

## 4. Method-line changes

The research protocol is `docs/zznet-knowledge/08_Protocol/research-protocol.md`; current evidence and status are in `docs/zznet-knowledge/00_Index/current-state.md`. A method-line experiment records its hypothesis, design, controls/ablation plan, and expected side effects in its experiment record. Exploration may design and validate a complete method with coupled changes; single-variable controls mainly serve attribution and ablation. Pre-diagnosis runs only when it clearly reduces uncertainty. A negative result is a status-tagged record, not an automatic closure; formal closing, method lock, stage advance, and launching jobs need user confirmation.

- `MODE=research` opens model design: backbone (generic `vitpose_vit`), optional `MODEL.NECK`, extra heads (`heatmap_ds`, `segmentation`, `geometry` or a registered head), registered losses and inference-internal predicted region features. A new head/loss/neck/backbone is added by registering it in `nets.heads`, `nets.loss`, `nets.necks` or `nets.backbones`; the factory checks the registry name.
- `MODE=baseline` is appropriate for data, augmentation, or optimizer changes that keep the single heatmap model (D2-A/B `LOCAL_EXPOSURE` is an example); it still enforces the strict single-model baseline checks.
- Keep the reported evaluation path. All 11 points, the `112×112` heatmap, UDP/DARK, and plain EPnP stay; the solver receives only `TEST.HEAD ['heatmap']`. Parameter count and FLOPs may change, but Params / FLOPs / latency must be reported (`TEST.REPORT_COST` or `src/tools/cost_report.py`). `≤25M` is a target for a small-model claim, not a gate.
- An auxiliary head may be removable at inference or may stay inside the forward pass (predicted region features). If it stays, its cost is part of the reported inference cost; say which in `notes.md`.
- Changing the point set or the solver needs a comparable row under the original decode, or a separate row. Do not swap them inside the standard main table.
- Changing the training budget (epochs, batch, resolution, views) needs an equal-cost control before the change is credited.
- Protocols B (perturbed RoI) and C (predicted RoI) and the expanded solver do not exist in this tree yet. Implement one only after it is registered, and keep its numbers out of the standard main table.
- Only synthetic ground truth may derive training-side auxiliary supervision. HIL labels, images, and statistics never enter training; test-time ground truth only scores or diagnoses offline.
- A new protocol or a reopened direction needs its own experiment and a `notes.md` note. Existing experiments, weights, and history stay; a reopened direction records why the earlier negative result may not apply.
- Mechanism metrics (PCK@5/10/20 px and @0.02/@0.05, per-frame RMSE, J6, J6×F30) are additive diagnostics derived from `peak_error_px` / `dark_error_px`; they never change `E_q*`, `E_t*`, `E_pose*` or `F30`.

## 5. Vendored style augmentor

`style-augmentation-master/AGENTS.md`.

## 6. Failure review

`src/tools/reviewer.py` picks one frame per rotation-error band (30–60°, 60–90°, 90–150°, ≥150°) in each domain. It copies those frames unchanged into `results/reference/<EXP>/<domain>/<band>/` and writes their metrics to `results/reference/<EXP>/samples.csv`. The frames stay as stored; the tool does not draw on them.

```bash
$PY src/tools/reviewer.py --run <EXP>
$PY src/tools/reviewer.py --run <EXP> --domains sunlamp
```

Set the environment from [server-and-tensorboard.md](../docs/zznet-knowledge/08_Protocol/server-and-tensorboard.md) §1 first.

## 7. SPEED+ categories

The dataset root is `/opt/data/private/SPEED+` (`DATASET.ROOT`). This section is the category map.

### Official frames and pose labels — `speedplusv2/`

The loader root is `DATASET.ROOT/speedplusv2`. Each of `synthetic`, `lightbox`, and `sunlamp` keeps its own frames and labels. `synthetic` is the training domain. `lightbox` and `sunlamp` are the real HIL test domains.

| Path | Category |
| --- | --- |
| `<domain>/images/` | Original 1920×1200 frames |
| `<domain>/images_768x512_RGB/` | 768×512 network input. `SPEEDPLUSDataset` reads this folder |
| `<domain>/labels/` | Pose CSV. Test commands pass these `labels/` paths |
| `<domain>/styles_768x512_RGB/` | Synthetic only. Pre-rendered texture-randomization frames |
| `synthetic/train.json`, `synthetic/validation.json` | Synthetic pose JSON |
| `lightbox/test.json`, `sunlamp/test.json` | HIL pose JSON |
| `camera.json`, `LICENSE.md` | Camera parameters and license, at the `speedplusv2/` root |

`<domain>/masks` and `<domain>/masks_192x128` are symlinks into the binary-mask category. The loader reads `masks_192x128`.

### Mask collections — `mask_sets/`

These three collections sit beside the official frames. The old top-level names are symlinks into this directory, so `binary_mask/`, `legrand_surface_mask/`, and `part-level_mask/` still resolve.

| Category | Canonical path | Holds |
| --- | --- | --- |
| Binary foreground | `mask_sets/binary_mask/<domain>/` | `masks/` and `masks_192x128/`. Training reads the 192×128 set through the domain symlink |
| Legrand surface | `mask_sets/legrand_surface_mask/` | Surface masks, one folder per domain: `synthetic`, `lightbox`, `sunlamp` |
| Part level | `mask_sets/part-level_mask/` | lava1302 five-class masks in `synthetic_mask/`, `synthetic_mask_color/`, and `synthetic_mask_norm/`; pose csv in `csv_files/`; NeuS meshes in `neus_meshes/`. Classes are 0 background, 1 body, 2 solar panel, 3 antenna 1, 4 antenna 2, 5 antenna 3. `src/tools/generate_surface_labels.py` reads `neus_meshes/mesh20000.obj` and `synthetic_mask/` |

## 8. SHIRT external data

Root `/opt/data/private/SHIRT/shirtv1`, separate from SPEED+. Each `roeN/` holds one pose JSON `roeN.json` (2,371 scalar-first `q_vbs2tango_true` / metre `r_Vo2To_vbs_true`) shared by `roeN/lightbox/images` (hardware-in-the-loop) and `roeN/synthetic/images` (renderer companion, diagnostic). `camera.json` at the dataset root carries K and `[k1,k2,p1,p2,k3]` distortion.

- Labels are `<traj>/<domain>/labels/<domain>.csv`, written by `preprocess.py --jsonfile roeN/roeN.json --labels-only`; the loader resolves the image folder as the parent of `labels/`. Never train on SHIRT.
- The adapter is `configs/active/zznet-S-shirt-eval.yaml` plus `src/tools/shirt_eval.py prepare|check|run`. `run --execute` requires `--frozen`; SHIRT stays sealed until the method is frozen.
- SHIRT reports raw `E_q`, `E_t`, `E_pose` (SPEED+ star thresholds do not apply) per trajectory. `synthetic` is not HIL evidence. Its scores never enter the main table and support only same-target trajectory transfer, never cross-target or on-orbit claims. Details: `docs/zznet-knowledge/03_Benchmarks/shirt-and-other-datasets.md`.
