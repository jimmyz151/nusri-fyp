# AGENTS Guidelines for configs/

`configs/` holds experiment YAML. The quick start stays in `README.md`.

## 1. Treat closed experiments as snapshots

- `SPNv3_baseline_default.yaml` is the template for a new run. Override `EXP_NAME` on the command line. Do not turn the template into one experiment's identity.
- `zznet_baseline.yaml` is the current release snapshot. Do not retune it.
- A YAML under a finished experiment name is a snapshot. Do not retune it, and do not rewrite a closed negative result to match a later default.
- If one edit touches more than one of dataset, augmentation, optimizer, and architecture, stop and ask which one to land.

## 2. Point a new key at default.py

The experiment YAML sets a key that `src/config/default.py` already defines: its default, its validity check, and a short comment. A key that exists in only one of the two files is incomplete.

## 3. Template protocol keys

The template keeps `TEST.POSE_PROTOCOL: 'spnv3'` and `DATASET.ROI.BOX_SOURCE: 'keypoints'`. The protocol and the closed directions are in `src/AGENTS.md`.

Copy `SPNv3_baseline_default.yaml` and change one field.
