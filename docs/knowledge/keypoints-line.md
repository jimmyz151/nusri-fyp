# keypoints-line · segmentation-aided keypoints (2026-12-03 → 12-10)

Merged from the `keypoints` worktree, original branch `keypoints` (commit `d6cc05a`). 22 model experiments + 8 probes. Records: [experiments/line_keypoints/](../../experiments/line_keypoints/); configs: [configs/archive/line_keypoints/](../../configs/archive/line_keypoints/); per-frame results: [results/tables/line_keypoints/](../../results/tables/line_keypoints/). Weights and source were not copied; the original worktree was deleted on 2026-12-14 (including a 121M snapshot zip). Only records, configs, and results remain; rerunning this line means rewriting the code from archived configs and retraining.

**Premise**: the whole line uses ViT-B/16 (~86M), above the 25M small-model reference. Model scale is reported truthfully and is not a hard method-line gate; its scores answer "does this mechanism have signal" and cannot enter the S main table directly because the backbone, scale, and recipe differ. All experiments use a single seed, train on synthetic only, and evaluate under strict spnv3. Negative results here are bounded records, not permanent vetoes.

Control baseline is the B-line default `zznet_baseline` ([experiments/baseline_b/zznet_baseline](../../experiments/baseline_b/zznet_baseline/)): lightbox 0.06139 / sunlamp 0.08228 / synthetic 0.01062.

## Version ladder

`final_pose`, taken from the `final,final_pose` row of each `metrics.csv`.

| Experiment | Main variable vs previous | lightbox | sunlamp | synthetic | Status |
| --- | --- | ---: | ---: | ---: | --- |
| v1_partseg | Add 6-class part segmentation auxiliary head (factor 0.1) | 0.06314 | missing | missing | lightbox only |
| v2_surfaces | Switch to 7-class surface labels | 0.06180 | 0.08393 | 0.01020 | Starting point |
| v2.1_segfeat | Zero-init add of surface features into heatmap head | 0.06264 | 0.08759 | 0.01018 | Negative, closed |
| v2.2_pair | Keypoint-to-surface-feature cross attention | 0.06450 | 0.08259 | 0.01018 | Negative, closed |
| v3_uniformce | Uniform class weights | 0.06260 | 0.08669 | 0.01015 | Control |
| v4_sqrtce | sqrt class weights | 0.06231 | 0.08186 | 0.01005 | Control |
| v5_boundary | Supervise face boundaries only + inverse weights | 0.06283 | **0.08009** | 0.01036 | Best sunlamp, lightbox worse |
| v5.1_band2 | Dilate boundary by 2 px | 0.06251 | 0.08193 | 0.01020 | Negative, closed |
| v5.2_loss1 | Seg loss 0.1 → 1.0 | 0.06282 | 0.08729 | 0.01002 | Negative, closed |
| v6_dist | Mirror-position ranking, distance gate only (δ=p01=0.4193, λ=31.731) | 0.06922 | 0.10334 | 0.01311 | Negative |
| v6_layout | Ranking weight × part/surface total variation, α=1.844 | 0.06504 | 0.10125 | 0.01405 | Negative |
| v7_conv | Layer-8 conv residual | 0.07275 | 0.09211 | 0.01057 | Negative, closed |
| v7.1_boundary | Layer 8 + boundary supervision | 0.07008 | 0.09254 | 0.01070 | Negative, closed |
| v9_dinouni | DINOv3 ViT-B backbone + uniform consistency sampling | 0.06128 | 0.08415 | 0.00973 | Reference arm |
| v9_dinosurf | Same, consistency sampling set to surface | **0.05902** | 0.08254 | 0.00974 | Best lightbox (epoch 29) |
| v9_dinosurf_e30 | Same, same-epoch control at epoch 30 | 0.06035 | 0.08152 | 0.00965 | Better than dinouni at same epoch |
| v9_dinosurf_save20 | Epoch ladder 20–30 | see `epoch_ladder.csv` | same | — | Post-hoc model selection only |
| v9_hmap | Consistency off, backbone LR 1e-4 | 0.12585 | 0.12310 | 0.01330 | Negative |
| v9_surf | Consistency on, backbone LR 1e-4 | 0.11284 | 0.11471 | 0.01315 | Negative |
| v9.1.1_lora16 | Full finetune → frozen base + LoRA r16 | 0.18167 | 0.15254 | 0.01576 | Negative, closed |
| v9.1.2_lora3e4 | LoRA r16, peak LR 3e-4 | 0.23310 | 0.21075 | 0.02382 | Negative |
| v9.2.1_bb5e4 | Backbone LR 5e-4 | 0.10548 | 0.12301 | 0.01202 | Negative |
| v9.2_dinos16 | DINOv3 ViT-S/16 | source dir cleaned before merge; config only | missing | missing | missing |

Best epoch in the `v9_dinosurf_save20` ladder is epoch 25 lightbox 0.05991; epoch 30 is 0.06172. Picking an epoch on the real domain violates the selection rule; recorded here as unusable evidence, not reported.

## Probe verdicts

Records in [experiments/probes/line_keypoints/](../../experiments/probes/line_keypoints/):

| Probe | Verdict |
| --- | --- |
| seg_ap_paper_261208 | Under GT-box crop, seg AP 87.84 / 84.29 (lightbox / sunlamp): the seg head itself works |
| seg_ap_fullframe_261208 | Full-frame drops to 30.47 / 19.81: a tight-crop seg head is not a full-frame segmenter |
| zznet_keypoints_v6_delta_261207 | δ = synthetic full-set peak-diff p01 = 0.4193; 120/11991 frames below δ; δ, λ from synthetic only |
| zznet_keypoints_v6_gate_261207 | Layout gate α=1.844 (<5); discriminates point pairs but not enough for pose gain |
| zznet_keypoints_v8_layprior_261208 | Negative: predicted layout is closer on fewer than half of large-error points, and fusion adds 4–9 px to accurate points |
| zznet_keypoints_v91_hilcf_261209 | Failure frames have ~6 points with no candidate within 8 px at once; replacing in-window points with GT rescues only 4/62 and 1/38 |
| zznet_keypoints_v91_peak_261209 | Clean synthetic error within 8 px; missing peaks appear only under whiteout; Top-3 recovers only 16 points |
| zznet_keypoints_v91_resid_261209 | Negative: local heatmap + RGB patch cannot predict a correction that improves real-domain pose |

## Closed routes (most important for the S line)

| Route | Evidence | Implication for new hypotheses |
| --- | --- | --- |
| Surface/part semantic auxiliary supervision (plain seg, face-level, part-level, dual-task) | v1–v5.2 none beat the B-line default; best was sunlamp-only 0.08009 | Covers MF / MP / MFP: plain multi-task regularization does not improve cross-domain localization; do not reopen alone |
| Surface feature fusion (add / keypoint cross attention) | v2.1 +0.00084 lightbox, v2.2 +0.00270 lightbox | Lightweight precursor of N1 "keep predicted region inside inference" already failed |
| Structure/layout prior as ranking or coarse heatmap | v6_dist, v6_layout, v8 layprior all degrade | L2 and L1 need a new falsifiable form, not just a weight change |
| Mirror-peak reranking and single-point voting | hilcf: failure frames average only 1.69–1.79 near candidates; even GT peak choice leaves 35/19 frames >30° | L3's premise (the correct peak exists) fails on some B-line frames; diagnose on a synthetic stress set first |
| Local high-resolution refinement (small head) | v91_resid: B 55186 params, C 45848; no stable gain on synthetic or real | Local-window-only correction does not hold |
| Backbone swap (DINOv3 ViT-B / ViT-S, ConvNeXt) | DINOv3 best 0.05902 is at best B-line level; low backbone LR collapses | Not a drop-in gain in this recipe; report Params/FLOPs/latency truthfully if revisited, ≤25M is only a small-model subgroup condition |
| Frozen base + LoRA instead of full finetune | v9.1.1 0.18167, v9.1.2 0.23310 | Rejected outright: frozen base degrades badly cross-domain |

## Still-useful assets

- `zznet_keypoints_v*` configs remain in `configs/archive/line_keypoints/` and reproduce the recipes; the seg-head and face/part label loading code lived only in the old `keypoints/src` (`partseg.py`, `segmentation.py`, `mirror_pair.py`, `mirror_rank.py`, `surface_consistency.py`, `lora.py`, etc.), was never merged here, and was deleted with the worktree on 2026-12-14. Rerun requires rewriting it from the configs.
- The 8 probe definitions (R@1/R@3, J6, F30, in-window pixels, GT-peak upper bound) are defined in [diagnostics/README.md](../diagnostics/README.md) and reused by S-line diagnostics.
- `epoch_ladder.csv` gives real-domain fluctuation for the same recipe across epochs; useful for estimating the seed/epoch noise floor.
