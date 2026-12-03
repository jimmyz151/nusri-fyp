# AGENTS Guidelines for configs/

`configs/` holds experiment YAML. Repository invariants stay in the root `AGENTS.md`. The quick start stays in `README.md`.

## 1. Treat closed experiments as snapshots

- `SPNv3_baseline_default.yaml` is the template for a new run. Override `EXP_NAME` on the command line. Do not turn the template into one experiment's identity.
- A YAML under a finished experiment name is a snapshot. Do not retune it, and do not rewrite a closed negative result to match a later default.
- If one edit touches more than one of dataset, augmentation, optimizer, and architecture, stop and ask which one to land. Stop when the boundary is unclear.

## 2. Keep a new key in both places

A new config key is complete only when `src/config/default.py` has its default, its validity check, and a short comment, and the experiment YAML in this directory sets the same key. Do not add a key that exists in only one of those files.

## 3. Keep the strict spnv3 keys

- The template keeps `TEST.POSE_PROTOCOL: 'spnv3'`. The yacs fallback in `src/config/default.py` is `'spnv2'`. Do not change the template value unless the current message changes the protocol.
- `DATASET.ROI.BOX_SOURCE` stays `'keypoints'`.
- Do not put mask RoI, annotation-box RoI, or two-stage crop inference back into a config unless the current message reopens that direction.

Copy `SPNv3_baseline_default.yaml` and change one field.
