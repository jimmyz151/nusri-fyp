# AGENTS Guidelines for src/

`src/` is the training and test library. `python src/train.py` puts this directory on `sys.path`. Tools do the same through `src/tools/_init_paths.py`.

## 1. Import the module you changed

Before editing training, inference, RoI, or loss code, read `README.md`, the main config `configs/zznet-S-baseline.yaml`, and the file you are about to edit. The historical B snapshot `zznet_baseline.yaml` is archived under `docs/history/configs/`; do not retune it. After the edit, import that module from the repository root.

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
unset LD_LIBRARY_PATH
cd /opt/data/private/zznet
PYTHONPATH=src $PY -c "from config import cfg; from nets import build_spnv2; from dataset import get_dataloader"
```

Import the package you edited when that line does not cover it: `config`, `nets`, or `dataset`. Run `import torch, yacs, cv2, albumentations` only when the failure is `GLIBCXX` or a missing package.

## 2. Put new code in the package that already owns it

| Path | Owns |
| --- | --- |
| `train.py` | Training entry, TensorBoard scalars, online probe CSV |
| `tools/test.py` | Test entry. Other one-off tools also live in `tools/` |
| `config/default.py` | yacs defaults, validity checks, and the short comment on each key |
| `dataset/` | SPEED+ loading, RoI, augmentation, heatmap targets |
| `nets/` | ViT backbone (`backbones/vitpose.py`), ViTPose heatmap head (`heads/vitpose.py`), loss, and heatmap ensemble |
| `engine/` | `trainer.py` and `inference.py` |
| `solver/` | Optimizer, learning-rate schedule, GradScaler |
| `utils/` | Checkpoints, metrics, postprocess, shared RoI helpers |

A new config key needs a default, a validity check, and a short comment in `config/default.py`. The experiment YAML sets that same key; see `configs/AGENTS.md`. `nets/build.py:build_spnv2` is the model factory. `dataset/build.py:build_dataset` builds `ROISPEEDPLUSDataset`; the non-RoI branch is gone. The old EfficientDet / EfficientNet / BiFPN / ConvNeXt backbones, EfficientPose / segmentation heads, anchor and CIOU / focal / SPEED / transformation losses, and the ODR adapter were removed on 2026-12-13. Do not reintroduce them as a side effect; historical YAML under `docs/history/configs/` is read-only.

Match the surrounding style. Newer files in this tree use short Chinese comments. Edit only files that belong to the task. Leave the existing SLAB copyright headers in place.

## 3. Keep the strict spnv3 path inside these files

Reported runs use `TEST.POSE_PROTOCOL: 'spnv3'`. The yacs fallback in `config/default.py` is `'spnv2'`. `final_pose = eR_HIL [rad] + eT_norm_HIL [-]`. zznet-S runs report the last epoch, `model_final.pth.tar`; `model_best` is diagnostic only. Historical B runs keep `model_best`.

- `engine/inference.py`: when `TEST.POSE_PROTOCOL == 'spnv3'`, heatmap threshold is `None`, RANSAC is off, and camera rejection is off. The protocol sets those values itself. A command-line override of `TEST.HEATMAP_THRESHOLD` or `TEST.PNP_RANSAC` must not change this path.
- `nets/ensemble.py` uses that same postprocess: all peaks, Huang UDP (unit-length scale and DARK), plain EPnP, no point filtering, no rejection, and no RANSAC.
- `config/default.py` rejects any `vitpose_vits16` run that is not the single fully fine-tuned heatmap model: synthetic train/val CSVs, strict spnv3, no HIL probe, no ensemble, no ODR, no `PRETRAIN_FILE`, no frozen backbone. Do not weaken that block so a probe can pass; probes use their own subset and leave the reported protocol untouched. The one documented exception is `TEST.ENSEMBLE_DIAGNOSTIC`, which only opens when `EXP_NAME` carries `_ensdiag` and the members are the three seed runs: `configs/zznet-S-ens3diag.yaml` plus `zznet_s.py ensemble` are the paper-† heatmap ensemble for diagnostics. They write `ensemble_diagnostic.json`, never `single_model.json`, and `report` ignores them.
- `DATASET.ROI.BOX_SOURCE` stays `'keypoints'`. The check is in `config/default.py` and `dataset/ROISPEEDPLUSDataset.py`. The test RoI is the min/max box of the 11 keypoints, made square, then scaled by 1.2.
- Mask RoI, annotation-box RoI, and two-stage crop inference stay removed unless the current message reopens that direction. Record the reopen in the `default.py` comment and in `notes.md`.
- TensorBoard writes in `train.py` must not raise. Rank 0 writes `results/tensorboard/<EXP>/`. A write failure warns and training continues. Only `TB_KEY_TAGS` are written by default; `TRAIN.TENSORBOARD_ALL True` logs every scalar. Tag meanings are in `.cursor/agents/result-analyst.md`. The server command is in `README.md`.
- The online probe defaults to on (`TEST.PROBE_ENABLE`). A zznet-S run sets it False and must stay False. Overrides are `TEST.PROBE_CSV` (`sunlamp/labels/sunlamp_probe400.csv`), `TEST.PROBE_FREQ` (4), and `TEST.PROBE_MIN_FREE_MB` (1024). Every N epochs, rank 0 runs it at batch 1, `no_grad`, `num_workers` 0. It writes scalar metrics to `experiments/probes/<EXP>/online_probe.csv` and TensorBoard `probe/*`. It does not save weights, predictions, or per-sample mats. Low memory or any other probe error warns and must not stop training.

## 4. Vendored style augmentor

`style-augmentation-master/AGENTS.md`.

## 5. Failure review

`src/tools/reviewer.py` picks one frame per rotation-error band (30–60°, 60–90°, 90–150°, ≥150°) in each domain. It copies those frames unchanged into `results/review/<EXP>/<domain>/<band>/` and writes their metrics to `results/review/<EXP>/samples.csv`. The frames stay as stored; the tool does not draw on them.

```bash
export PY=/opt/data/private/venvs/zz_fyp/bin/python
$PY src/tools/reviewer.py --run <EXP>
$PY src/tools/reviewer.py --run <EXP> --domains sunlamp
```

## 6. SPEED+ categories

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
