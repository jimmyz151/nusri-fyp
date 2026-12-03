# AGENTS Guidelines for experiments/

`experiments/` is the tracked record of a run. Repository invariants stay in the root `AGENTS.md`. The quick start stays in `README.md`.

## 1. One directory, three tracked files

Each model experiment lives in `experiments/<EXP_NAME>/` and keeps only:

1. `config.yaml`: snapshot of the training config.
2. `metrics.csv`: at least synthetic, lightbox, and sunlamp.
3. `notes.md`: at most 20 lines. Record the config path, date, checkpoint path, the three domain metrics, and 1–3 conclusions. Record a negative result too, including the change relative to the current release in `README.md` and whether the direction is closed. Project-level negative results are summarized in the 「结论」 section of `README.md`. Do not add `experiments/SUMMARY.md`.

`epoch_ladder.csv` may also be tracked. Large CSVs, images, logs, and per-sample artifacts stay untracked.

Do not overwrite an existing experiment directory. A new run needs a new `EXP_NAME`. A missing `metrics.csv` may be added by copying fields from `results/tables/<EXP_NAME>/<domain>/mean_performance.txt`. Do not replace an existing `metrics.csv` or `config.yaml`. `experiment-reviewer` may refresh `notes.md` from the on-disk results and from `result-analyst`'s conclusions.

`notes.md` matches this shape and stays within 20 lines:

```markdown
# <EXP_NAME>

- 配置：`configs/<cfg>.yaml`
- 日期：YYYY-MM-DD
- 权重：`checkpoints/<EXP>/model_best.pth.tar`

## 指标

| domain | eR [deg] | eT [m] | final_pose | reject |
| --- | ---: | ---: | ---: | ---: |
| lightbox | ... | ... | ... | ... |
| sunlamp | ... | ... | ... | ... |
| synthetic | ... | ... | ... | ... |

## 结论

- 收益或退化、相对 README 当前发布版本的变化、方向是否结项。
```

## 2. Put probes in the probe tree

Probes and subset runs go in `experiments/probes/<NAME>/`, not in `experiments/<NAME>/` and not in `experiments/<model-experiment>/probes/`. The same three-file limit applies there.

## 3. Copy metrics. Do not invent them

Cite only `metrics.csv`, `results/tables/<EXP>/<domain>/mean_performance.txt`, logs, or numbers the user supplied. Name the experiment, domain, protocol, and `final_pose`. Compare with the current release only by reading the table in `README.md`. Cross-version and cross-model comparison stays in the result-analyst report.

The synthetic split used during training is the 10% split (about 1,199 images). The official synthetic test is the full set of 11,994 images. Name which one you cited.

Match an existing `notes.md` and stay inside 20 lines. `experiment-reviewer` is the role that writes it, from the on-disk results and from `result-analyst`'s conclusions. Do not start a training run from this directory.
