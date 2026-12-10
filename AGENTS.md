# Agent rules

The current release is `SPNv3_baseline` (formerly `SPNv3_baseline_v4.5_gelu_261201`). Its scores and the branch table live in `README.md`. Weights are `checkpoints/SPNv3_baseline/model_best.pth.tar`. `checkpoints/SPNv3_baseline_v4.5_gelu_261201` is a symlink to that directory. `configs/SPNv3_baseline.yaml` is the snapshot. `configs/SPNv3_baseline_default.yaml` is the template, not an experiment name. The quick start lives in `README.md`. Before editing a file, read the nearest `AGENTS.md` above it.

## Priority

1. An explicit instruction in the current user message.
2. The safety invariants in this file.
3. The `AGENTS.md` in the directory being edited.
4. The invoked role under `.cursor/agents/`.
5. The quick start in `README.md`.

A lower source cannot weaken a safety invariant. The current message may reopen a closed direction. It cannot override these four: do not overwrite an existing `experiments/<EXP_NAME>/` or `checkpoints/<EXP_NAME>/`; do not commit the dataset, `checkpoints/`, `logs/`, `results/`, or `.vscode/`; do not start a full training run or a full-domain test unless this message names that job; do not read or list the image, mask, style, or label files under `/opt/data/private/SPEED+`.

A code edit is not a request to train. A new run needs a new `EXP_NAME`. A resume keeps the original `EXP_NAME`.

Do not change the evaluation protocol unless this message asks. The protocol is in `src/AGENTS.md`. Closed directions are in `src/AGENTS.md`.

Update `README.md` only when this message asks.

## Worktree

This checkout is the `speNet` worktree on branch `main`.

## Experiment name

`{model}_{kind}_{version}_{change}_{YYMMDD}`. A baseline may omit `{change}`. Optional suffix `_seed{N}`. An epoch test appends `_e{NN}`. Do not use the template name `SPNv3_baseline_default`.

## GPU

Training and testing use one GPU. `DIST.MULTIPROCESSING_DISTRIBUTED` stays `False`. Use more than one GPU only when this message asks.

## Owners

- Code: `src/AGENTS.md`. YAML: `configs/AGENTS.md`. Records: `experiments/AGENTS.md`. Vendored styleaug: `src/style-augmentation-master/AGENTS.md`.
- Launch: `.cursor/agents/train-runner.md`. Cheap check: `.cursor/agents/pilot-runner.md`. Diagnosis: `.cursor/agents/train-debugger.md`. Review and notes: `.cursor/agents/experiment-reviewer.md`. One model change: `.cursor/agents/model-architect.md`. Finished numbers: `.cursor/agents/result-analyst.md`. Papers: `.cursor/agents/literature-reader.md`.

One rule lives in the file that owns it. When a rule is wrong, edit that file.
