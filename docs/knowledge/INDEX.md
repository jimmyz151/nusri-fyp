# docs/knowledge index

> Canonical long-term knowledge base (Chinese body + YAML metadata + English terms): [docs/zznet-knowledge/README.md](../zznet-knowledge/README.md). This directory is kept as the legacy agent-facing English summary/compatibility entry.

Established 2026-12-14. After the `keypoints` and `preprocess` worktrees were merged into `zznet`, the files here answer: what each line tried, why it stopped, and what that means for the next step on the main line. Raw records stay in `experiments/` and `results/`; this directory only summarizes and never rewrites a number.

This directory is written for agents and stays in English. User-facing docs (`README.md`, `docs/review.md`, `docs/history/`, `experiments/**/notes.md`) stay in concise Chinese; `docs/` owns `review.md` and `history/`.

| File | Content |
| --- | --- |
| [baseline-s.md](baseline-s.md) | zznet-S main line: frozen baseline, reliability, ensemble diagnostic; the current fixed control |
| [baseline-b.md](baseline-b.md) | Historical B line (`zznet_baseline`, formerly v4.5): why S replaced it and which lessons still hold |
| [keypoints-line.md](keypoints-line.md) | Segmentation-aided keypoint line v1–v9.2: 22 experiments + 8 probes |
| [preprocess-line.md](preprocess-line.md) | Foreground-locked augmentation line: FG_LOCK result and why it was stopped |
| [closed-directions.md](closed-directions.md) | Direction records by status (negative / null / paused / closed); evidence and lessons, not permanent vetoes |
| [legacy-spnv2.md](legacy-spnv2.md) | SPNv2 UDP / ConvNeXt / SegROI / GTBBox directions, history only |
| [research-protocol.md](research-protocol.md) | Research protocol: hypothesis origins, prior-art search and novelty assessment, claim boundaries, data roles, protocols A/B/C, metrics and statistics, goals, cost rules, stage route, rule sync |
| [server.md](server.md) | Single source for environment variables, server facts, launch/test/TensorBoard commands, logs and paths |
| [tensorboard.md](tensorboard.md) | TensorBoard scalar tags, panels, image gating, backfill/annotation |

Diagnostic snapshots (2026-12-14 v1 three seeds; 2026-12-15 v1.1 seed 2025 rerun, see section 10) are in [../diagnostics/README.md](../diagnostics/README.md): alignment audit, fixed stress set, S1 visible/back/attachment, S2 attachment occlusion. Stage 3 controls and closed directions are in [../history/TODO-zznet-S-stage3_261215.md](../history/TODO-zznet-S-stage3_261215.md).

## How the lines relate

```mermaid
flowchart LR
    SPNv2[SPNv2 direction<br/>abandoned] --> SPNv3[SPNv3 ViT-B<br/>v1-v5]
    SPNv3 --> Bline[B line zznet_baseline<br/>lightbox 0.06139 / sunlamp 0.08228]
    Bline --> Pre[preprocess<br/>FG_LOCK negative result]
    Bline --> Key[keypoints seg-aided<br/>v1-v9.2 all negative or flat]
    Bline --> Sline[S line ViT-S<br/>frozen control]
    Key --> Sline
    Pre --> Sline
```

`zznet-S-baseline` uses only the heatmap head, ViT-S/16, 22.73M params. The B line and keypoints line are both ViT-B/16, above the 25M small-model reference; Params/FLOPs are reported truthfully, and `≤25M` is only an independent subgroup condition for a small-model claim, not a hard method-line gate. Their scores are experience/mechanism evidence and cannot enter the S main table directly.

## How to use

- Propose a method: read the status-tagged records in [keypoints-line.md](keypoints-line.md), [preprocess-line.md](preprocess-line.md), and [closed-directions.md](closed-directions.md) for prior evidence. A negative record is a status (often `negative`, `null`, or `paused`), not a permanent ban; reopening with a new mechanism or falsifiable form is allowed. Formally closing a direction needs user confirmation.
- Data roles: synthetic validation develops methods and tracks convergence; synthetic stress sets verify specific failure mechanisms and explain model behavior; Lightbox / Sunlamp evaluate actual cross-domain effect; SHIRT is independent external validation after method freeze. Details in [research-protocol.md](research-protocol.md) §3.
- Read numbers: every claim cites `experiments/<category>/<EXP>/metrics.csv` or `results/tables/<category>/<EXP>/<domain>/mean_performance.txt`. History uses `model_best` and `final_pose`; the S main line uses `model_final` and `E_q*`. Units and statistics: [research-protocol.md](research-protocol.md) §5.
- Paths: since 2026-12-14 all experiments, configs, and results are grouped by line. Old-to-new mapping: [../history/PATH-MAP_261214.md](../history/PATH-MAP_261214.md).
- Server environment and commands: [server.md](server.md). TensorBoard details: [tensorboard.md](tensorboard.md).

## Language and audience

Two audiences, two styles:

- **User-facing docs** (`README.md`, `docs/review.md`, `docs/history/`, `experiments/**/notes.md`): concise, plain Chinese; conclusion first, short sentences, one fact per line; explain any symbol or metric on first use in a file.
- **Agent-facing knowledge base** (`docs/knowledge/`, `docs/diagnostics/`, rule files, `.cursor/agents/`): English and detailed; write so an agent can act without guessing: exact numbers, paths, and the reason a direction stopped.

Do not translate a measurement when moving between the two; the number and its evidence path stay identical. When an agent-facing note changes a conclusion, update the matching user-facing line in the same turn.
