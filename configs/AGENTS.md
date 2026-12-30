# AGENTS Guidelines for configs/

`configs/` holds experiment YAML in two groups. The quick start stays in `README.md`.

- `configs/active/`: the only configs a new run may pass to `--cfg`. It holds the main line, the ensemble diagnostic, and the sealed SHIRT evaluation.
- `configs/archive/<category>/`: read-only snapshots of closed experiments, grouped like `experiments/`. Categories are `baseline_s`, `baseline_b`, `legacy_spnv2`, `legacy_spnv3`, `line_keypoints`, `line_preprocess`, `misc`; the index is `configs/INDEX.md`.
- `utils.experiment_paths.config_path(root, name)` resolves a name to `active/` first and falls back to `archive/<category>/`. Do not hard-code a path in a script.
- From 2026-12-23, a new active config is named `zznet-S-{series}-{mechanism}.yaml` (method series + mechanism description). Do not add a new single-letter suffix (`-h`, `-r`, `-c`). Existing files keep their historical names. Naming rule: `experiments/AGENTS.md` §5.

## 1. Treat closed experiments as snapshots

- `active/zznet-S-baseline.yaml` is the main-line config and the template for a new zznet-S run. Override `EXP_NAME` and `SEED` on the command line with `src/tools/zznet_s.py` or directly. Do not turn it into one experiment's identity.
- `archive/legacy_spnv3/SPNv3_S_baseline_v1_261213.yaml` is the earlier S-reproduction snapshot. It is kept for history and is not the main line; do not retune it or mix its scores with zznet-S.
- `active/zznet-S-ens3diag.yaml` is test-only: the three-seed heatmap ensemble (paper †) for diagnostics. It changes `EXP_NAME`, `SEED` and three `TEST` keys, keeps every training field byte-equal to the main config, and its results never feed `report`. Do not copy its numbers into the reported table.
- `active/zznet-S-shirt-eval.yaml` is SHIRT external-trajectory evaluation only: fixed weights, ROE1/ROE2, raw metrics, no SPEED+ star thresholds, and no row in the standard main table. Run it only after the method is frozen; `src/tools/shirt_eval.py` owns prepare/check/run.
- `configs/archive/` holds archived YAML: the old B template, `zznet_baseline`, SPNv2/SPNv3 experiment snapshots, the merged `zznet_keypoints_*` and `zznet_preprocess_*` configs, and probe configs. Read-only. Do not retune an archived negative experiment or delete an archived file.
- Single-variable changes are for attribution and ablation. Exploratory method design may bundle coupled changes (for example a complete architecture plus its loss) in one experiment; record the design and plan ablation controls for causal claims. Split or ask only when unrelated dataset, augmentation, optimizer, or architecture changes were mixed accidentally.

## 2. Point a new key at default.py

The experiment YAML sets a key that `src/config/default.py` already defines: its default, its validity check, and a short comment. A key that exists in only one of the two files is incomplete.

## 3. Template protocol keys

The baseline template keeps `TEST.POSE_PROTOCOL: 'spnv3'`, `DATASET.ROI.BOX_SOURCE: 'keypoints'`, `MODEL.BACKBONE.NAME: 'vitpose_vits16'`, and `MODEL.HEAD.HEATMAP_ARCH: 'vitpose'`. Active research configs may use the generic `vitpose_vit` backbone with `VIT_MODEL_NAME` (or another registered backbone) under `MODE=research`; they still keep `TEST.POSE_PROTOCOL: 'spnv3'`, `TEST.HEAD ['heatmap']`, 11-point decode, GT RoI source, and the reported evaluation path. There is no requirement that every active config keep ViT-S/16. The protocol and direction records are in `src/AGENTS.md` and `docs/zznet-knowledge/08_Protocol/research-protocol.md`.

Copy `active/zznet-S-baseline.yaml` for a new recipe or complete-method design. Legacy keys (`EFFICIENTDET_PHI`, `USE_GROUPNORM_*`, `ODR.*`, anchor and EfficientPose keys) exist only so archived YAML still merges; they are no-ops.

## 4. What the main config means

The main config is protocol A (GT RoI) plus the standard solver: 11 points, `112×112` heatmap, UDP/DARK, plain EPnP, single model, one forward pass, full coverage. Do not read it as a template for B or C.

- `MODE: 'research'` is required when changing model structure: backbone (generic `vitpose_vit` with `VIT_MODEL_NAME`), `MODEL.NECK`, extra heads, registry losses, or inference-internal predicted region features. Data/augmentation/optimizer changes that keep the single heatmap model can stay `MODE: 'baseline'` (D2-A/B `LOCAL_EXPOSURE` are examples). The reported evaluation path is unchanged either way: `spnv3`, `TEST.HEAD ['heatmap']`, single model, 11 points and the SPEED+ thresholds.
- A research run reports Params, FLOPs and latency. `tools/test.py` always writes Params/FLOPs to `cost.json`; `TEST.REPORT_COST True` adds latency, and `src/tools/cost_report.py` is the standalone measurement. `≤25M` is a small-model target, not a hard gate.
- The baseline is 22,725,003 parameters. Protocol B (perturbed RoI), protocol C (predicted RoI), and the expanded solver have no keys in the main config. Add them only for a registered experiment, as their own config, and keep their numbers out of the standard main table.
- A budget change (epochs, batch, resolution, views) is a new variable: it needs an equal-cost control and its own config, not an edit to the template.
- A removable auxiliary head may be enabled for training. A head kept at inference must count in the reported cost, and `notes.md` must say which case it is.
- A new key is incomplete until `src/config/default.py` has its default, validity check, and short comment, and the YAML sets it.
