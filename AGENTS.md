# Agent rules

The main line is `zznet-S-baseline`. Its architecture and Table 8 metrics match SPNv3-S, the reproduction is closed (the frozen record includes seed 2025/2026/2027), and the line is now the frozen control for method work. The research protocol rules are in `docs/knowledge/research-protocol.md`; the goals and claims are in `README.md`. The hypothesis pool is `IDEAS.md`. The single current plan and task list is `TODO.md`. The S review and evidence boundary is `review.md`. The main config is `configs/active/zznet-S-baseline.yaml`; the reported weight is `checkpoints/<EXP_NAME>/model_final.pth.tar`. The historical B line (`zznet_baseline`, formerly v4.5) keeps its scores in `docs/history/README-B-line_261213.md` and its review in `docs/history/review-SPNv3-B.md`; its config snapshot is archived in `configs/archive/`. `configs/archive/legacy_spnv3/SPNv3_S_baseline_v1_261213.yaml` is the earlier S-reproduction snapshot, not the main line. The quick start lives in `README.md`. Before editing a file, read the nearest `AGENTS.md` above it.

Layout since 2026-12-14: `experiments/`, `configs/`, and `results/` are grouped by line (`baseline_s`, `baseline_b`, `legacy_spnv2`, `legacy_spnv3`, `line_keypoints`, `line_preprocess`, `probes`). The index files are `experiments/INDEX.md`, `configs/INDEX.md`, and `results/INDEX.md`; the name-to-directory mapping is `src/utils/experiment_paths.py`; the old-to-new table is `docs/history/PATH-MAP_261214.md`. Line-level lessons and closed directions are in `docs/knowledge/INDEX.md`; read it before proposing work that the merged `keypoints` or `preprocess` lines already closed. A frozen copy of the S baseline lives at `/opt/data/private/zznet-baseline/` and is not edited.

`docs/knowledge/research-protocol.md` states the research constraints. It is not permission to train, test, change the protocol, or read the raw data. A new protocol needs a new experiment; existing experiments, weights, and history stay.

## Priority

1. An explicit instruction in the current user message.
2. The safety invariants in this file.
3. The `AGENTS.md` in the directory being edited.
4. The invoked role under `.cursor/agents/`.
5. The quick start in `README.md`.

A lower source cannot weaken a safety invariant. The current message may reopen a closed direction. It cannot override these four: do not overwrite an existing `experiments/<category>/<EXP_NAME>/` or `checkpoints/<EXP_NAME>/`; do not commit the dataset, `checkpoints/`, `logs/`, `results/`, or `.vscode/`; do not start training or a test until the user has confirmed that job; do not read or list the image, mask, style, or label files under `/opt/data/private/SPEED+`.

Agents may launch `src/train.py` and `src/tools/test.py`, including one epoch, a subset eval, a resume, and a full-domain test. Before launching, state the `EXP_NAME`, config, GPU, and exact command. The current message explicitly asking to run that job is confirmation. A code edit is not. Do not launch in the same turn you ask. A new run needs a new `EXP_NAME`. A resume keeps the original `EXP_NAME`.

Do not change the evaluation protocol unless this message asks. The protocol is in `src/AGENTS.md`. Closed directions are in `src/AGENTS.md`. zznet-S runs report `model_final.pth.tar`; historical B runs keep `model_best.pth.tar`.

Update `README.md` only when this message asks. `TODO.md`, `review.md`, and the experiment records are the exception: keep them current automatically, as below.

## Research constraints

These come from `docs/knowledge/research-protocol.md`. When a number here and a number there disagree, `docs/knowledge/research-protocol.md` wins for research planning and `notes.md` / `metrics.csv` win for measured results.

- Metric units. `E_q*` in degrees is the primary accuracy figure. `E_t*` is normalized translation and `E_pose* = eR_HIL [rad] + eT_norm_HIL [-]` is dimensionless. Report all three. A pose-level claim must check translation and the combined score together. Under GT RoI, `E_t*` is fixed by the crop box and is not an independent measure; do not read a pose conclusion from it alone.
- Reliability. The pre-registered severe-failure event is the raw angular error above 30 degrees (`fail30`). The above-10, above-90, and above-150 counts are distribution and mechanism descriptors. Do not turn "drop the worst frames" into a success criterion, and do not retune targets after seeing HIL.
- Inference contract. The reported path stays one forward pass, all 11 points, the existing heatmap decode (UDP/DARK) and plain EPnP; the solver still receives exactly the 11 heatmaps. `MODE=research` may change the backbone, neck, heatmap head, auxiliary tasks and losses, and may keep predicted region features inside inference; parameters and FLOPs may change, but the run must report Params, FLOPs and same-condition latency truthfully. `≤25M` remains the target for a small-model claim, not a hard gate. Changing the point set or the solver needs a comparable item under the original decode, or a separate row.
- Protocol. Only protocol A (GT RoI) plus the standard solver is implemented today. B (perturbed RoI), C (predicted RoI), and the expanded solver are reserved directions: register them in the task list before implementing, and never mix them into the standard main table.
- Data roles. HIL was already used as a probe, so the pipeline is not blind to the target domain. Select methods on the synthetic validation set; fixed synthetic perturbation and stress sets are auxiliary diagnostic tools only and have no veto or mandatory gate (single-model seed 2025 screening per arm; pre-register the main scheme, controls, and confirmation seeds for the locked method), then report HIL once. HIL labels, images, and statistics never enter training. Do not pick weights, seeds, or thresholds by HIL. The research goal is cross-domain spacecraft pose generalization, not fitting artificial highlight or shadow distributions.
- Stage progression. Each stage is continuous optimization over hypotheses, controls and diagnostics, not a single-innovation check. A positive arm, a met threshold, or a closed hypothesis never ends a stage or advances to the next stage by itself. Whether to continue in the current stage, switch hypothesis, lock the method, or enter the next stage is confirmed explicitly by the user in the current message; agents may recommend, but must not advance the stage on their own.
- Seeds and statistics. Method screening uses one model (seed 2025) per arm to judge direction; multi-seed confirmation is scheduled after the method is locked. A formal confirmation comparison then uses the same 3 seeds; a core claim should pre-plan 5. Report per-seed values and differences; training variation uses the sample standard deviation with n-1. Old tables keep `ddof=0`; recompute before comparing. Pair continuous metrics by filename with a paired bootstrap (fixed seed, 10,000 resamples, difference and 95% interval). Binary per-frame events may use exact McNemar; repeated seeds do not add independent samples. Pre-define the test family and apply Holm for multi-domain or multi-endpoint claims.
- External validation. SHIRT (ROE1/ROE2) is sealed until the method is frozen, then tested frame by frame with fixed weights, no finetune, no filtering. SHIRT is the same hardware-in-the-loop family, so it cannot support a cross-target or on-orbit claim. SPEED-UE-Cube is a second-target retrain and shows transferability only. Record a cell as `missing` when it is not on disk; never estimate it. Failures, rejections, and non-finite outputs count as failures and are never filled with zero error.

## Doc sync checklist

The doc sync checklist requires the root, `src`, `configs`, and `experiments` `AGENTS.md`, and the role notes, to be checked together (protocol: `docs/knowledge/research-protocol.md`). When you edit one of those files or a role under `.cursor/agents/`, check four things in the text you touch:

1. Innovation permission: which change is allowed on the method line, and which needs a new protocol or row.
2. Metric units: degrees for `E_q*`, normalized for `E_t*`, dimensionless for `E_pose*`, and `fail30` as the severe-failure event.
3. External validation: SHIRT sealed until freeze, second target separate, no cross-target claim from HIL.
4. Seed rules: single-model (seed 2025) screening per arm during method search; multi-seed confirmation after the method is locked; same 3 seeds for a formal confirmation comparison, `ddof` split, paired bootstrap, no HIL-based selection.

## Records after a run

A training, test, or eval run is not finished until its records are refreshed in the same turn, without waiting for a request. Update:

1. `TODO.md`: section 0 status, the touched stage row, and any closed hypothesis. One current plan only. Keep it a task list: delete a finished item when it lands, and move its evidence to `docs/history/` or `review.md`. Do not let it grow into a log.
2. `review.md`: the verdict, the decision table, the current numbers, and the known risks.
3. `experiments/<category>/<EXP_NAME>/notes.md` and `metrics.csv`: once result files exist, per `experiments/AGENTS.md`.

A method-line record also carries `fail30` (the above-30-degree share) beside `E_q*`, `E_t*`, and `E_pose*`.

These records are for the user to approve, so write them to be skimmed:

- Conclusion first, then only the numbers that support it.
- One line per fact; short tables; cite the evidence path once.
- Replace stale numbers and superseded conclusions; do not append a changelog.
- No logs, raw dumps, config restatement, or repeated background. Full detail goes to `docs/history/`.
- If a number is not on disk, write `missing`. Never estimate or invent one.

`experiment-reviewer` owns this refresh. This bookkeeping is not permission to launch a job and does not relax the confirmation invariant.

## Language and audience

Two audiences, two styles:

- **User-facing docs** (`README.md`, `IDEAS.md`, `TODO.md`, `review.md`, `docs/history/`, `experiments/**/notes.md`): write in concise, plain Chinese. Conclusion first, short sentences, one fact per line. Explain any symbol or metric the first time it appears in a file.
- **Agent-facing knowledge base** (`docs/knowledge/`, `docs/diagnostics/`, rule files): may be English and detailed. Write so an agent can act on it without guessing: exact numbers, paths, and the reason a direction was closed.

Do not translate a measurement when moving between the two; the number and its evidence path stay identical. When an agent-facing note changes a conclusion, update the matching user-facing line in the same turn.

## Worktree

This checkout is the `zznet` worktree on branch `main`.

## Experiment name

`{model}_{kind}_{version}_{change}_{YYMMDD}`. A baseline may omit `{change}`. Optional suffix `_seed{N}`. An epoch test appends `_e{NN}`. The `zznet_s.py` orchestrator uses `zznet-S_baseline_v1{_arm}_261213_seed{N}`. Do not use a config file name (`zznet-S-baseline`, `SPNv3_S_baseline_v1_261213`) as an experiment name.

## GPU

Training and testing use one GPU. `DIST.MULTIPROCESSING_DISTRIBUTED` stays `False`. Use more than one GPU only when this message asks.

## Owners

- Code: `src/AGENTS.md`. YAML: `configs/AGENTS.md`. Records: `experiments/AGENTS.md`. Vendored styleaug: `src/style-augmentation-master/AGENTS.md`.
- Launch: `.cursor/agents/train-runner.md`. Cheap check: `.cursor/agents/pilot-runner.md`. Diagnosis: `.cursor/agents/train-debugger.md`. Review and notes: `.cursor/agents/experiment-reviewer.md`. One model change: `.cursor/agents/model-architect.md`. Finished numbers: `.cursor/agents/result-analyst.md`. Papers and hypotheses: `.cursor/agents/literature-reader.md`.

One rule lives in the file that owns it. When a rule is wrong, edit that file.
