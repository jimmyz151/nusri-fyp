# baseline_s · zznet-S main line (frozen control)

2026-12-14 · Baseline reproduction closed. Record: [experiments/baseline_s/zznet-S_baseline_v1_261213/](../../experiments/baseline_s/zznet-S_baseline_v1_261213/); per-frame results: [results/tables/baseline_s/](../../results/tables/baseline_s/); config: [configs/active/zznet-S-baseline.yaml](../../configs/active/zznet-S-baseline.yaml).

> The method line validates each new arm with one model (seed 2025); multi-seed confirmation is scheduled after the method is locked. `zznet_v1.1` already has three seeds (see the method-line section below). The three-seed summary below stays as the frozen baseline reproduction record; other method arms do not have to run three seeds.

## Recipe

| Component | Value |
| --- | --- |
| Backbone | DeiT III ViT-S/16, IN-22K→IN-1K 224 weights, 448 forward, 28×28 tokens |
| Decode head | ViTPose style, k4 / stride 2 / pad 1, 128 mid, LayerNorm + GELU, 1×1 output |
| Heatmap | 11×112×112, σ=2, UDP encoding, DARK subpixel |
| Input | 448×448 keypoint RoI; train 1–1.5× + 10% center jitter, test 1.2× |
| Params | 22,725,003 (backbone 21,674,496 + head 1,050,507) |
| Training | AdamW 1e-3 / wd 1e-4 / ε 1e-4, warmup 1 + cosine, 30 epochs, batch 32, BF16 |
| Inference | Strict spnv3: all peaks + UDP/DARK + plain EPnP, no point filtering, no rejection |

## Baseline reproduction (`model_final`, strict spnv3, reject 0)

Source: `results/tables/baseline_s/<EXP>/<domain>/mean_performance.txt`. Matches `zznet_s.py report`.

| Domain | n | E_q* [deg] | E_t* | E_pose* | fail30 | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lightbox | 6,740 | 3.088 ± 0.106 | 0.01758 | 0.0715 ± 0.0029 | 0.964% | 1.39° |
| sunlamp | 2,791 | 4.062 ± 0.090 | 0.02070 | 0.0916 ± 0.0003 | 1.433% | 2.06° |
| synthetic (diagnostic) | 11,994 | 0.601 ± 0.005 | 0.00405 | 0.0145 | — | — |

Per-seed E_q*: lightbox 3.0934 / 2.9553 / 3.2151; sunlamp 4.1879 / 4.0089 / 3.9881; synthetic 0.6083 / 0.5963 / 0.5985 (seeds 2025 / 2026 / 2027).

Against paper Table 8: lightbox 3.044 (+1.44%, t=+0.72, statistically indistinguishable); sunlamp 4.371 (−7.1%, t=−6.0, better than the paper). Cross-seed std 0.106 / 0.090, smaller than the paper's 0.234 / 0.314.

## Reliability

- The tail drives the mean: `>10°` frames are 3.86% / 3.75%, yet contribute 42.1% / 40.9% of E_q; the median is only 1.39° / 2.06°.
- After pooling the frozen baseline, `>30°` share is 0.964% / 1.433%; `>150°` frames are 10/15/12 and 11/10/7.
- Key fact: 88.72% / 91.67% of severe-failure frames also have ≥6 points with error >10 px, but only 17.60% / 12.87% of multi-point-miss frames become severe failures. Per-frame diagnostics are in [diagnostics/README.md](../diagnostics/README.md).

## Ensemble (diagnostic only, not in Table 8)

Heatmap ensemble (diagnostic only), `run_s ensemble --execute`: lightbox 2.816 (−8.8%), sunlamp 3.725 (−8.3%), E_pose 0.06528 / 0.08430. Recorded in `experiments/baseline_s/zznet-S_baseline_v1_261213/`; results dir `..._ensdiag`.

## Method line: `zznet_v1.1` (three seeds)

`zznet_v1.1` = frozen baseline + `AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP=True` + `AUGMENT.DEEPAUGMENT.SHIFT_ONLY=False`. Seeds 2025/2026/2027 trained and tested 2026-12-15/16 with the same recipe, protocol A, `model_final`; per-seed records in `experiments/baseline_s/zznet-S_baseline_v1_noflip_shift_261213_seed{2025,2026,2027}/`.

| Domain | E_q* [deg] mean ± std (ddof=1) | E_t* | E_pose* | fail30 (pooled) |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.9423 ± 0.1173 | 0.01573 | 0.06709 ± 0.00246 | 0.816% (165/20220) |
| sunlamp | 3.9679 ± 0.1719 | 0.02057 | 0.08982 ± 0.00478 | 1.230% (103/8373) |
| synthetic | 0.5775 ± 0.0015 | 0.00388 | 0.01396 ± 0.00004 | 0.031% (11/35982) |

Per-seed `E_q*` lightbox 2.8151 / 3.0462 / 2.9656, sunlamp 3.7980 / 3.9642 / 4.1417 (seeds 2025/2026/2027). Mean delta vs frozen baseline 3.0879 / 4.0616 is −4.72% / −2.31%, but per-seed differences are −0.2784 / +0.0909 / −0.2495° (lightbox) and −0.3899 / −0.0447 / +0.1536° (sunlamp), so the two HIL domains do not improve consistently across seeds. Synthetic improves on all three seeds (−3.92% mean). Stage-1 targets (2.80° / 3.70°, E_pose* 0.065 / 0.085, F30 0.772% / 1.147%) are not met. Against paper Table 8, all three-seed means are below the paper on both HIL domains (`zznet_s.py report --arm noflip_shift`: both HIL pose targets met).

## Closed hypotheses

| Hypothesis | Verdict |
| --- | --- |
| Single-seed noise | Cross-seed std 0.106 / 0.090; mean is stable |
| Radial accuracy lacking | Under GT RoI, 98.8% of translation change is radial; `E_t*` is still solved by EPnP but is not an independent full-image translation measure because the crop is GT-derived |
| Crop scale / affine bug | `VAL_K` is hard-locked to 1.2 under spnv3, matching the paper |
| Deconv bias, AdamW ε, | −0.037° and +0.114° respectively, both ≤1σ; dozens of seeds would be needed to tell |

## Usage

- Every new method is compared against this table: `E_q*` and fail30 are primary; `E_t*` / `E_pose*` are checked alongside.
- Inference contract: one forward pass, 11 points, original decode and solver, only 11 heatmaps reach the solver. `MODE='research'` opens model design and must report Params / FLOPs / latency; ≤25M is only a subgroup condition for a small-model claim, and any auxiliary head kept at inference pays its cost.
- Weights: `checkpoints/zznet-S_baseline_v1_261213_seed{2025,2026,2027}/model_final.pth.tar`; a sealed copy is at `/opt/data/private/zznet-baseline/`.
