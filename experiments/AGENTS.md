# AGENTS Guidelines for experiments/

`experiments/` is the tracked record of a run. Main-line records are `experiments/zznet-S_baseline_*`; the historical B record is `experiments/zznet_baseline/`. The quick start stays in `README.md`.

## 1. One directory, three tracked files

Each model experiment lives in `experiments/<EXP_NAME>/` and keeps only:

1. `config.yaml`: snapshot of the training config.
2. `metrics.csv`: at least synthetic, lightbox, and sunlamp.
3. `notes.md`: at most 20 lines. Record the config path, date, checkpoint path, the three domain metrics, and 1–3 conclusions. Record a negative result too, including the change relative to the main-line target in `README.md` and whether the direction is closed. Project-level negative results are summarized in the 「B 线结论」 section of `README.md`. Do not add `experiments/SUMMARY.md`.

`epoch_ladder.csv` may also be tracked. Large CSVs, images, logs, and per-sample artifacts stay untracked.

A missing `metrics.csv` may be added by copying fields from `results/tables/<EXP_NAME>/<domain>/mean_performance.txt`. Do not replace an existing `metrics.csv` or `config.yaml`. `experiment-reviewer` writes `notes.md`, and `metrics.csv` when it needs creating or refreshing.

Once a run has on-disk results, refresh `notes.md` and `metrics.csv` in the same turn, without waiting for a request. Create `metrics.csv` when absent; when present, refresh only that experiment's domain rows from its latest result and never touch another experiment's file. Keep both files skimmable: one row per domain, `notes.md` within 20 lines, conclusion first, and `missing` for any number not on disk.

`notes.md` matches this shape and stays within 20 lines:

```markdown
# <EXP_NAME>

- 配置：`configs/zznet-S-baseline.yaml`（或历史归档路径）
- 日期：YYYY-MM-DD
- 权重：`checkpoints/<EXP>/model_final.pth.tar`（zznet-S）；历史 B 线写 `model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | ... | ... | ... | ... |
| sunlamp | ... | ... | ... | ... |
| synthetic | ... | ... | ... | ... |

## 结论

- 收益或退化、相对 README 主线目标的变化、方向是否结项。
```

## 2. Put probes in the probe tree

Probes and subset runs go in `experiments/probes/<NAME>/`, not in `experiments/<NAME>/` and not in `experiments/<model-experiment>/probes/`. The same three-file limit applies there.

Files that may remain: `notes.md`, and `metrics.csv` and `config.yaml` when that rung wrote them. `online_probe.csv` stays while that run can still append to it. Scripts, figures, per-sample tables, logs, caches, and extra markdown or json are scratch. `experiment-reviewer` removes the scratch after `notes.md` holds the evidence. A directory with no result and no note is removed rather than left empty.

## 3. Copy metrics. Do not invent them

Cite only `metrics.csv`, `results/tables/<EXP>/<domain>/mean_performance.txt`, logs, numbers the user supplied, or the evidence lines in `experiments/probes/<NAME>/notes.md` after that probe's scratch files have been removed. Name the experiment, domain, protocol, weight, and `final_pose`. Compare with the current target only by reading `README.md`. Cross-version and cross-model comparison stays in the result-analyst report. Do not mix the zznet-S main line with the historical B-line table.

The synthetic split used during training is the 10% split (about 1,199 images). The official synthetic test is the full set of 11,994 images. Name which one you cited.
