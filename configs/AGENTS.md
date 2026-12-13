# AGENTS Guidelines for configs/

`configs/` holds experiment YAML. The quick start stays in `README.md`.

## 1. Treat closed experiments as snapshots

- `zznet-S-baseline.yaml` is the main-line config and the template for a new zznet-S run. Override `EXP_NAME` and `SEED` on the command line with `src/tools/zznet_s.py` or directly. Do not turn it into one experiment's identity.
- `SPNv3_S_baseline_v1_261213.yaml` is the earlier S-reproduction snapshot. It is kept for history and is not the main line; do not retune it or mix its scores with zznet-S.
- `zznet-S-ens3diag.yaml` is test-only: the three-seed heatmap ensemble (paper †) for diagnostics. It changes `EXP_NAME`, `SEED` and three `TEST` keys, keeps every training field byte-equal to the main config, and its results never feed `report`. Do not copy its numbers into the reported table.
- `docs/history/configs/` holds archived YAML: the old B template, `zznet_baseline`, SPNv2/SPNv3 experiment snapshots, and probe configs. Read-only. Do not retune a closed negative result or delete an archived file.
- If one edit touches more than one of dataset, augmentation, optimizer, and architecture, stop and ask which one to land.

## 2. Point a new key at default.py

The experiment YAML sets a key that `src/config/default.py` already defines: its default, its validity check, and a short comment. A key that exists in only one of the two files is incomplete.

## 3. Template protocol keys

The main config keeps `TEST.POSE_PROTOCOL: 'spnv3'`, `DATASET.ROI.BOX_SOURCE: 'keypoints'`, `MODEL.BACKBONE.NAME: 'vitpose_vits16'`, and `MODEL.HEAD.HEATMAP_ARCH: 'vitpose'`. The protocol and the closed directions are in `src/AGENTS.md`.

Copy `zznet-S-baseline.yaml` and change one field. Legacy keys (`EFFICIENTDET_PHI`, `USE_GROUPNORM_*`, `ODR.*`, anchor and EfficientPose keys) exist only so archived YAML still merges; they are no-ops.
