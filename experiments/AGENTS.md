# AGENTS Guidelines for experiments/

`experiments/` is the tracked record of a run, grouped by line. The quick start stays in `README.md`; the category table is `experiments/INDEX.md`.

| Category | `EXP_NAME` prefix |
| --- | --- |
| `baseline_s/` | `zznet-S_` (the frozen S-line control and method-line arms) |
| `baseline_b/` | `zznet_baseline` (historical ViT-B line) |
| `legacy_spnv2/`, `legacy_spnv3/` | `SPNv2_`, `SPNv3_` |
| `reference/` | `official_offline` |
| `line_keypoints/`, `line_preprocess/` | `zznet_keypoints_`, `zznet_preprocess_` (merged 2026-12-14) |
| `probes/baseline_s/`, `probes/line_keypoints/`, `probes/legacy_spnv3/` | `zznet_probe_`, `zznet_keypoints_` / `seg_ap_`, or the SPNv3-era names |

`src/utils/experiment_paths.py` maps a name to its directory; do not guess a path by hand.

## 1. One directory, three tracked files

Each model experiment lives in `experiments/<category>/<EXP_NAME>/` and keeps only:

1. `config.yaml`: snapshot of the training config.
2. `metrics.csv`: at least synthetic, lightbox, and sunlamp.
3. `notes.md`: at most 20 lines. Record the config path, date, checkpoint path, protocol, seeds, the three domain metrics with `fail30`, and 1–3 conclusions. Record a negative result too, including the change relative to the stage target in `README.md` and whether the direction is closed. Project-level history is summarized in the `README.md` history section and `docs/history/`. Do not add `experiments/SUMMARY.md`.

`epoch_ladder.csv` may also be tracked. Large CSVs, images, logs, and per-sample artifacts stay untracked.

A missing `metrics.csv` may be added by copying fields from `results/tables/<category>/<EXP_NAME>/<domain>/mean_performance.txt`. Do not replace an existing `metrics.csv` or `config.yaml`. `experiment-reviewer` writes `notes.md`, and `metrics.csv` when it needs creating or refreshing.

Once a run has on-disk results, refresh `notes.md` and `metrics.csv` in the same turn, without waiting for a request. Create `metrics.csv` when absent; when present, refresh only that experiment's domain rows from its latest result and never touch another experiment's file. Keep both files skimmable: one row per domain, `notes.md` within 20 lines, conclusion first, and `missing` for any number not on disk.

`notes.md` matches this shape and stays within 20 lines:

```markdown
# <EXP_NAME>

- 配置：`configs/active/zznet-S-baseline.yaml`（或历史归档路径）
- 日期：YYYY-MM-DD
- 权重：`checkpoints/<EXP>/model_final.pth.tar`（zznet-S）；历史 B 线写 `model_best.pth.tar`
- 协议：A（GT RoI）+ 标准解算；种子：<seeds>

## 指标

| domain | E_q* [deg] | E_t* | E_pose* | fail30 | reject | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | ... | ... | ... | ... | ... | ... |
| sunlamp | ... | ... | ... | ... | ... | ... |
| synthetic | ... | ... | ... | ... | ... | ... |

## 结论

- 收益或退化、相对 README 主线目标的变化、方向是否结项。
```

`E_q*` is degrees, `E_t*` normalized, `E_pose*` dimensionless. `fail30` is the share of raw angular error above 30 degrees and is the severe-failure figure; the above-10 and above-150 counts stay in the full detail, not in this table. A domain that was not run keeps the row with `missing`, never an omitted row and never a zero.

## 2. Put probes in the probe tree

Probes and subset runs go in `experiments/probes/<category>/<NAME>/`, not in `experiments/<category>/<NAME>/` and not in `experiments/<model-experiment>/probes/`. The same three-file limit applies there.

Files that may remain: `notes.md`, and `metrics.csv` and `config.yaml` when that rung wrote them. `online_probe.csv` stays while that run can still append to it. Scripts, figures, per-sample tables, logs, caches, and extra markdown or json are scratch. `experiment-reviewer` removes the scratch after `notes.md` holds the evidence. A directory with no result and no note is removed rather than left empty.

## 3. Copy metrics. Do not invent them

Cite only `metrics.csv`, `results/tables/<category>/<EXP>/<domain>/mean_performance.txt`, logs, numbers the user supplied, or the evidence lines in `experiments/probes/<category>/<NAME>/notes.md` after that probe's scratch files have been removed. Name the experiment, domain, protocol, weight, and `final_pose`. Compare with the current target only by reading `README.md`. Cross-version and cross-model comparison stays in the result-analyst report. Do not mix the zznet-S main line with the historical B-line table.

The synthetic split used during training is the 10% split (about 1,199 images). The official synthetic test is the full set of 11,994 images. Name which one you cited.

## 4. Main-line rules for a record

- Report every domain in full. A main-line record is lightbox, sunlamp, and synthetic, each on its whole split. Method screening uses a single model (seed 2025) per arm and labels the row as single-model; a subset or an epoch is exploratory and says so.
- Never choose a weight, a seed, an epoch, or a threshold by HIL results. HIL is reported once after the method is fixed; using it to pick is disclosed in `notes.md` and makes that data a development domain.
- Multi-seed confirmation runs after the method is locked. The formal confirmation comparison uses the same 3 seeds; a core claim plans 5. Per-seed values and differences go in `metrics.csv`; the mean and the `ddof` used are stated.
- `fail30` is reported beside `E_q*`, `E_t*`, and `E_pose*`. Rejections, failed solves, and non-finite outputs count as failures and stay in `n`.
- A method-line record also reports Params, FLOPs and same-condition latency (median / P95) from `cost.json`; an auxiliary head kept at inference is included in that cost. `missing` when it was not measured.
- An external check (SHIRT, SPEED-UE-Cube) runs fixed weights frame by frame, no finetune and no filtering, and is recorded in its own experiment directory. Do not present it as a cross-target or on-orbit result.
- When a direction closes with a negative result, say so and state the change relative to the target in `README.md`. Do not delete the record.
