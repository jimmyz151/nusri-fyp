# preprocess-line · foreground-locked augmentation (2026-12-03 → 12-04)

Merged from the `preprocess` worktree, original branch `preprocess` (commit `d6cc05a`). One training run: `zznet_preprocess_v1_fgstyle_261203`. Record: [experiments/line_preprocess/zznet_preprocess_v1_fgstyle_261203/](../../experiments/line_preprocess/zznet_preprocess_v1_fgstyle_261203/); config: [configs/archive/line_preprocess/](../../configs/archive/line_preprocess/); results: [results/tables/line_preprocess/](../../results/tables/line_preprocess/); log: `logs/zznet_preprocess_v1_fgstyle_261203/`. Weights were not copied; the original worktree was deleted on 2026-12-14, so re-evaluation needs retraining.

## Hypothesis

The B-line default applies DeepAugment, stylization, RandConv, and RandAugment-5 on the 448 tight crop. If those perturbations also rewrite background texture, the network may learn spacecraft-irrelevant clues. So a binary foreground mask confines those augmentations to the silhouette (`AUGMENT.FG_LOCK True`); outside the silhouette, the original pixels of the same RoI crop stay: no random background swap, no seg head, no inference change.

Everything else matches `zznet_baseline` (formerly v4.5, ViT-B/16): AdamW 1e-3 / wd 1e-4 / ε 1e-4, 30 epochs, batch 32, bf16, strict spnv3. Single seed 2025.

## Result

Only lightbox was run. `results/tables/line_preprocess/zznet_preprocess_v1_fgstyle_261203/lightbox/`, n=6740, reject 0.

| Domain | E_q* [deg] | E_t* | E_pose* | fail30 | n |
| --- | ---: | ---: | ---: | ---: | ---: |
| lightbox | 28.88738 | 0.14863 | 0.65279 | 26.62% | 6740 |
| sunlamp | missing | missing | missing | missing | missing |
| synthetic | missing | missing | missing | missing | missing |

Against B-line default lightbox E_pose 0.06139, this is 0.65279, about 10× worse; median angular error 8.39°. `fail30` was recomputed from the raw angular error in `per_sample_performance.mat`.

## Verdict

- Negative. Locking augmentation inside the silhouette leaves only interior appearance variation and removes the cross-domain texture diversity needed, so lightbox collapses.
- Training synthetic validation last-epoch final_pose was 0.02 rad and did not warn of this collapse; judging by synthetic validation alone would mislead.
- FG_LOCK is recorded as `negative` and does not enter the default recipe. Single seed, single domain, experience only; not a permanent ban on foreground-aware augmentation in other forms.
- Lesson worth keeping: synthetic validation alone can miss a real-domain collapse. Use synthetic validation for development and convergence, synthetic stress sets to verify specific mechanisms (auxiliary diagnostics, no veto), Lightbox / Sunlamp to evaluate actual cross-domain effect, and SHIRT only after method freeze.

## Related

- D2 local exposure (2026-12-17, stage-4 arm tested and awaiting lock decision) is distinct from FG_LOCK: it keeps all background/global augmentations and only adds pair-wise local exposure on selected physical surfaces (D2-B) or area-matched random regions inside the visible body (D2-A). See [review.md](../review.md) §阶段 4 · D2 and [research-protocol.md](research-protocol.md) §3; its pre-training diagnostics are `src/tools/diagnostics/audit_d2.py`, `diag_p5_illumination.py`, `diag_d2_stress.py`.
