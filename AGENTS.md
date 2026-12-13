# Agent rules

The main line is `zznet-S-baseline`: match SPNv3-S in architecture and in the Table 8 metrics. The target and status live in `README.md`; the single current plan and task list is `TODO.md`; the S review is `review.md`. The main config is `configs/zznet-S-baseline.yaml`; the reported weight is `checkpoints/<EXP_NAME>/model_final.pth.tar`. The historical B line (`zznet_baseline`, formerly v4.5) keeps its scores in `README.md` and its review in `docs/history/review-SPNv3-B.md`; its config snapshot is archived in `docs/history/configs/`. `configs/SPNv3_S_baseline_v1_261213.yaml` is the earlier S-reproduction snapshot, not the main line. The quick start lives in `README.md`. Before editing a file, read the nearest `AGENTS.md` above it.

## Priority

1. An explicit instruction in the current user message.
2. The safety invariants in this file.
3. The `AGENTS.md` in the directory being edited.
4. The invoked role under `.cursor/agents/`.
5. The quick start in `README.md`.

A lower source cannot weaken a safety invariant. The current message may reopen a closed direction. It cannot override these four: do not overwrite an existing `experiments/<EXP_NAME>/` or `checkpoints/<EXP_NAME>/`; do not commit the dataset, `checkpoints/`, `logs/`, `results/`, or `.vscode/`; do not start training or a test until the user has confirmed that job; do not read or list the image, mask, style, or label files under `/opt/data/private/SPEED+`.

Agents may launch `src/train.py` and `src/tools/test.py`, including one epoch, a subset eval, a resume, and a full-domain test. Before launching, state the `EXP_NAME`, config, GPU, and exact command. The current message explicitly asking to run that job is confirmation. A code edit is not. Do not launch in the same turn you ask. A new run needs a new `EXP_NAME`. A resume keeps the original `EXP_NAME`.

Do not change the evaluation protocol unless this message asks. The protocol is in `src/AGENTS.md`. Closed directions are in `src/AGENTS.md`. zznet-S runs report `model_final.pth.tar`; historical B runs keep `model_best.pth.tar`.

Update `README.md` only when this message asks. `TODO.md`, `review.md`, and the experiment records are the exception: keep them current automatically, as below.

## Records after a run

A training, test, or eval run is not finished until its records are refreshed in the same turn, without waiting for a request. Update:

1. `TODO.md`: §0 status, the touched result table, and any closed hypothesis. One current plan only.
2. `review.md`: the verdict, the decision table, the current numbers, and the known risks.
3. `experiments/<EXP_NAME>/notes.md` and `metrics.csv`: once result files exist, per `experiments/AGENTS.md`.

These records are for the user to approve, so write them to be skimmed:

- Conclusion first, then only the numbers that support it.
- One line per fact; short tables; cite the evidence path once.
- Replace stale numbers and superseded conclusions; do not append a changelog.
- No logs, raw dumps, config restatement, or repeated background. Full detail goes to `docs/history/`.
- If a number is not on disk, write `missing`. Never estimate or invent one.

`experiment-reviewer` owns this refresh. This bookkeeping is not permission to launch a job and does not relax the confirmation invariant.

## Worktree

This checkout is the `zznet` worktree on branch `main`.

## Experiment name

`{model}_{kind}_{version}_{change}_{YYMMDD}`. A baseline may omit `{change}`. Optional suffix `_seed{N}`. An epoch test appends `_e{NN}`. The `zznet_s.py` orchestrator uses `zznet-S_baseline_v1{_arm}_261213_seed{N}`. Do not use a config file name (`zznet-S-baseline`, `SPNv3_S_baseline_v1_261213`) as an experiment name.

## GPU

Training and testing use one GPU. `DIST.MULTIPROCESSING_DISTRIBUTED` stays `False`. Use more than one GPU only when this message asks.

## Owners

- Code: `src/AGENTS.md`. YAML: `configs/AGENTS.md`. Records: `experiments/AGENTS.md`. Vendored styleaug: `src/style-augmentation-master/AGENTS.md`.
- Launch: `.cursor/agents/train-runner.md`. Cheap check: `.cursor/agents/pilot-runner.md`. Diagnosis: `.cursor/agents/train-debugger.md`. Review and notes: `.cursor/agents/experiment-reviewer.md`. One model change: `.cursor/agents/model-architect.md`. Finished numbers: `.cursor/agents/result-analyst.md`. Papers: `.cursor/agents/literature-reader.md`.

One rule lives in the file that owns it. When a rule is wrong, edit that file.
