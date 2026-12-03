# Agent rules

The current release, its scores, and the branch table live in `README.md`. The quick start lives in `README.md`. Before editing a file, read the nearest `AGENTS.md` above it.

## Priority

1. An explicit instruction in the current user message.
2. The safety invariants in this file.
3. The `AGENTS.md` in the directory being edited.
4. The invoked role under `.cursor/agents/`.
5. The quick start in `README.md`.

A lower source cannot weaken a safety invariant. The current message may reopen a closed direction. It cannot override these four: do not overwrite an existing `experiments/<EXP_NAME>/` or `checkpoints/<EXP_NAME>/`; do not commit the dataset, `checkpoints/`, `logs/`, `results/`, or `.vscode/`; do not start a full training run or a full-domain test unless this message names that job; do not read or list the image, mask, style, or label files under `/opt/data/private/SPEED+`.

## Safety

- Do not start full training or a full-domain test unless the current message names the job. A code edit is not a request to train.
- A new run needs a new `EXP_NAME`. Refuse when `experiments/<EXP_NAME>/` or `checkpoints/<EXP_NAME>/` already exists. A resume keeps the original `EXP_NAME` and the original GPU count.
- Do not change the evaluation protocol unless this message asks. Reported runs use the template setting `TEST.POSE_PROTOCOL: 'spnv3'`. The yacs fallback is `'spnv2'`. The spnv3 path is full heatmap peak, per-axis parabola (UDP in code), plain EPnP, no point filtering, no rejection, and no RANSAC. `DATASET.ROI.BOX_SOURCE` stays `'keypoints'`. The test RoI is the min/max box of the 11 keypoints, made square, then scaled by 1.2. `final_pose = eR_HIL [rad] + eT_norm_HIL [-]`.
- Mask RoI, annotation-box RoI, and two-stage crop inference stay closed unless this message reopens that direction. Record the reopen in `notes.md` and in the related comment in `src/config/default.py`.
- Do not invent metrics. Follow `experiments/AGENTS.md`.
- Do not commit `/opt/data/private/SPEED+`, `checkpoints/`, `logs/`, `results/`, or `.vscode/`.
- Do not read, search, or list the image, mask, style, or label files under `/opt/data/private/SPEED+`. The category map is in `src/AGENTS.md`: official frames and pose labels in `speedplusv2/`, mask collections in `mask_sets/`. `binary_mask`, `legrand_surface_mask`, and `part-level_mask` are symlinks into `mask_sets/`. A top-level directory name is enough. Opening those files floods the context. A named training or test process may load the data; that does not permit the agent to open the files.
- Do not edit `src/style-augmentation-master/` unless this message is about that package.
- Update `README.md` only when this message asks.

## Experiment name

`{model}_{kind}_{version}_{change}_{YYMMDD}`. A baseline may omit `{change}`. Optional suffix `_seed{N}`. An epoch test appends `_e{NN}`. Do not use the template name `SPNv3_baseline_default`.

## Owners

- Code: `src/AGENTS.md`. YAML: `configs/AGENTS.md`. Records: `experiments/AGENTS.md`. Vendored styleaug: `src/style-augmentation-master/AGENTS.md`.
- Commands: `.cursor/agents/train-runner.md`. Cheap direction check: `.cursor/agents/pilot-runner.md`. Diagnosis: `.cursor/agents/train-debugger.md`. Pre-train review and experiment notes: `.cursor/agents/experiment-reviewer.md`. One model change: `.cursor/agents/model-architect.md`. Finished numbers, cross-run comparison, and TensorBoard records: `.cursor/agents/result-analyst.md`. Papers: `.cursor/agents/literature-reader.md`. Before judging a decision, that role opens frontier spacecraft-pose papers and uses both supporting and opposing evidence, not only this repo's results. The cheap check runs one rung from `.cursor/agents/pilot-runner.md` and hands the verdict to those roles. It does not start a full training run or a full-domain test.

One rule lives in the file that owns it. When a rule is wrong, edit that file.
