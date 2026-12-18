# Agent rules

This file is the quick entry point. Detailed rules live in the owning docs linked below; do not duplicate them here.

## Current research goal

Make a paper-ready method on top of the frozen `zznet-S-baseline` control for cross-domain spacecraft pose estimation on SPEED+. The target is lower Lightbox / Sunlamp `E_q*` and `fail30` under the same single-forward, 11-point heatmap decode and plain EPnP path, with `E_t*`, `E_pose*`, Params, FLOPs, and latency reported truthfully. The goal is cross-domain generalization, not fitting synthetic stress or artificial highlight/shadow distributions. Goals, claims, and current numbers: `README.md`; evidence boundary: `docs/review.md`; research protocol: `docs/knowledge/research-protocol.md`.

## Current experiment comparison

- Frozen control: `zznet-S-baseline` (`zznet-S_baseline_v1_261213`, seeds 2025/2026/2027), main config `configs/active/zznet-S-baseline.yaml`, reported weight `checkpoints/<EXP_NAME>/model_final.pth.tar`.
- Current method-line reference: `zznet_v1.1` = frozen baseline + `noflip` + `shift` (three seeds 2025/2026/2027; `E_q*` 2.9423° / 3.9679°, `fail30` 0.816% / 1.230%).
- Latest tested method arm: `D2-B` (`zznet_v1.9`, three seeds; `E_q*` 2.860° / 3.425°, `fail30` 0.791% / 0.896%, Sunlamp improvement confirmed across three seeds, Lightbox CI includes 0, synthetic degraded; pending user lock decision).
- Stage: 4 (core method). Whether to continue, switch hypothesis, lock a method, or enter the next stage is confirmed by the user; agents recommend and may not advance on their own.
- Experiment naming: see `experiments/AGENTS.md`. Historical B line: `docs/knowledge/baseline-b.md`. Path migration: `docs/history/PATH-MAP_261214.md`.

## Four safety invariants

1. Do not overwrite an existing `experiments/<category>/<EXP_NAME>/` or `checkpoints/<EXP_NAME>/`.
2. Do not commit the dataset, `checkpoints/`, `logs/`, `results/`, or `.vscode/`.
3. Do not start training or a test until the user has confirmed that job. Before launching, state the `EXP_NAME`, config, GPU, and exact command; the current message explicitly asking for that job is confirmation, and a code edit is not. Do not launch in the same turn you ask. A new run needs a new `EXP_NAME`; a resume keeps the original `EXP_NAME`.
4. Do not read or list the image, mask, style, or label files under `/opt/data/private/SPEED+`. Only confirmed training or test processes may load them.

A lower-priority source cannot weaken these four. The current user message may reopen a direction but cannot override them.

## Research permission boundaries

Priority: current user message > these four safety invariants > directory `AGENTS.md` > invoked role under `.cursor/agents/` > `README.md` quick start.

| Action | Permission |
| --- | --- |
| Read code and inspect historical data | Autonomous |
| Re-analyze existing experiment results | Autonomous |
| Search papers and propose new hypotheses | Autonomous |
| Question existing conclusions and find alternative explanations | Autonomous |
| Refine implementation design inside an authorized method | Autonomous |
| Start training or a test | User confirmation |
| Change the evaluation protocol | User confirmation |
| Formally close a research direction | User confirmation |
| Lock the final method or enter the next stage | User confirmation |

- No-training analysis or diagnostic scripts may run autonomously; `src/train.py` and `src/tools/test.py` (including one epoch, subset eval, resume, and full-domain test) always need the job confirmation in safety invariant 3 above.
- Research rules (hypothesis origins, prior-art search and novelty assessment, data roles, inference contract, seeds/statistics, external validation, ablation and stage rules) are owned by `docs/knowledge/research-protocol.md`. They are not permission to start a job, change the protocol, or read raw data.
- `README.md` is updated only when the current message asks. Records (`docs/review.md` and experiment notes) are refreshed automatically after runs.

## Document navigation

| File | Owns |
| --- | --- |
| `README.md` | User-facing goal, claims, current state, quick start |
| `docs/zznet-knowledge/README.md` | Long-term Markdown knowledge base (Chinese body + YAML metadata + English terms): 00_Index … 10_Archive; start at `00_Index/current-state.md` and `04_Diagnostics/README.md` |
| `docs/knowledge/research-protocol.md` | Research protocol: prior-art search and novelty, claims, data roles, protocols, metrics, statistics, goals, cost, stages |
| `docs/knowledge/INDEX.md` | Knowledge base index and line summaries |
| `docs/knowledge/closed-directions.md` | Direction records by status (negative / null / paused / closed), not permanent vetoes |
| `docs/knowledge/server.md` | Single source for environment variables, launch commands, GPU/server facts, TensorBoard command |
| `docs/knowledge/tensorboard.md` | TensorBoard tags, panels, backfill/annotation |
| `docs/review.md` | Current verdict, evidence boundary, numbers, risks |
| `docs/diagnostics/README.md` | Synthetic diagnostics and mechanism reports (full original report; topic notes in `docs/zznet-knowledge/04_Diagnostics/`) |
| `src/tools/diagnostics/` | All diagnostic, probe, and audit scripts (unified location; `_init_paths.py` shim adds `src/`) |
| `docs/history/` | Archived plans, reviews, path map (read-only; archive copy in `docs/zznet-knowledge/10_Archive/history/`) |
| `src/AGENTS.md`, `configs/AGENTS.md`, `experiments/AGENTS.md` | Code, YAML, and experiment-record rules |
| `experiments/INDEX.md`, `configs/INDEX.md`, `results/INDEX.md` | Directory categories and mappings |
| `.cursor/agents/` | Merged roles: `research-scientist.md`, `research-engineer.md`, `independent-reviewer.md` |

Before editing a file, read the nearest `AGENTS.md` above it. Language/audience conventions are in `docs/knowledge/INDEX.md`; experiment naming examples are in `experiments/AGENTS.md`.

## Experiment record principles

- A training, test, or eval run is not finished until its records are refreshed in the same turn, without waiting for a request: `experiments/<category>/<EXP_NAME>/notes.md` and `metrics.csv` from on-disk results, and `docs/review.md` verdict/current numbers/risks. `independent-reviewer` owns this refresh.
- A method-line record carries `fail30` (raw angular error >30° share) beside `E_q*` (degrees), `E_t*` (normalized), and `E_pose*` (dimensionless). Write `missing` for any number not on disk; never estimate or invent one. Rejections, failed solves, and non-finite outputs stay in `n`.
- Write to be skimmed: conclusion first, one fact per line, short tables, cite the evidence path once, replace stale numbers rather than appending a changelog. Full detail goes to `docs/history/`.
- Diagnostic code with reproducibility value is kept (prefer `src/tools/diagnostics/`; record its path in the probe note). Temporary logs, caches, and large per-sample scratch may be cleaned; do not force-delete reproducible diagnostic scripts.
