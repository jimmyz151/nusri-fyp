# docs/knowledge index

Established 2026-12-14. After the `keypoints` and `preprocess` worktrees were merged into `zznet`, the files here answer: what each line tried, why it stopped, and what that means for the next step on the main line. Raw records stay in `experiments/` and `results/`; this directory only summarizes and never rewrites a number.

This directory is written for agents and stays in English. User-facing docs (`IDEAS.md`, `TODO.md`, `review.md`, `docs/history/`) stay in concise Chinese.

| File | Content |
| --- | --- |
| [baseline-s.md](baseline-s.md) | zznet-S main line: frozen baseline, reliability, ensemble diagnostic; the current fixed control |
| [baseline-b.md](baseline-b.md) | Historical B line (`zznet_baseline`, formerly v4.5): why S replaced it and which lessons still hold |
| [keypoints-line.md](keypoints-line.md) | Segmentation-aided keypoint line v1–v9.2: 22 experiments + 8 probes |
| [preprocess-line.md](preprocess-line.md) | Foreground-locked augmentation line: FG_LOCK result and why it was stopped |
| [closed-directions.md](closed-directions.md) | Closed or paused IDEAS entries: N2/N3 structure fusion and L4 K1 distillation; exact numbers, verdicts and lessons |
| [legacy-spnv2.md](legacy-spnv2.md) | SPNv2 UDP / ConvNeXt / SegROI / GTBBox directions, history only |
| [research-protocol.md](research-protocol.md) | Research protocol: claim boundaries, data roles, protocols A/B/C, metrics and statistics, goals, cost rules, stage route |

Diagnostic snapshots (2026-12-14 v1 three seeds; 2026-12-15 v1.1 seed 2025 rerun, see section 10) are in [../diagnostics/README.md](../diagnostics/README.md): alignment audit, fixed stress set, S1 visible/back/attachment, S2 attachment occlusion. Stage 3 controls and closed directions are in [../history/TODO-zznet-S-stage3_261215.md](../history/TODO-zznet-S-stage3_261215.md).

## How the three lines relate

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

`zznet-S-baseline` uses only the heatmap head, ViT-S/16, 22.73M params. The B line and keypoints line are both ViT-B/16, far above the method-line ≤25M budget, so their scores are experience only and cannot enter the main table directly.

## How to use

- Pick a method: read the "closed" sections of [keypoints-line.md](keypoints-line.md), [preprocess-line.md](preprocess-line.md), and [closed-directions.md](closed-directions.md) first so a disproved direction is not reopened.
- Read numbers: every claim cites `experiments/<category>/<EXP>/metrics.csv` or `results/tables/<category>/<EXP>/<domain>/mean_performance.txt`. History uses `model_best` and `final_pose`; the S main line uses `model_final` and `E_q*`.
- Paths: since 2026-12-14 all experiments, configs, and results are grouped by line. Old-to-new mapping: [../history/PATH-MAP_261214.md](../history/PATH-MAP_261214.md).
