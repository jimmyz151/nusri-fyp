# Closed and paused directions (moved out of IDEAS.md)

Agent-facing reference (English). On 2026-12-18, terminated or paused entries were removed from [IDEAS.md](../IDEAS.md) and archived here so they keep their numbers (`N2`, `N3`, `L4`) and cannot be silently reopened. Numbers are not reused; a new hypothesis needs a new number. Raw records stay in `experiments/`, `results/`, and `docs/history/`; this page only summarizes the verdict and the lesson.

## N2 · Multi-depth residual fusion (closed 2026-12-16)

**Verdict**　Negative. All three domains degraded; no follow-up arms (`N2-C`, `N2-D`), no α retry, no multi-seed.

**Recipe**　On `zznet_v1.1`, add `MODE=research`, `MODEL.HEAD.HEATMAP_FUSE: 'mdfuse'`, `MODEL.BACKBONE.OUT_INDICES: [3, 7]`: Block 4/8 features projected 384→128 (bias-free, std=0.001) and bilinearly upsampled into the 112/56 levels with a zero-initialized scalar residual α. Final 1×1 heatmap head unchanged. Config `configs/active/zznet-S-n2a-mdfuse.yaml`, EXP_NAME `zznet-S_baseline_v1.4_n2a_mdfuse_261216_seed2025`.

**Result** (single seed 2025, protocol A, `model_final`; control is v1.1 seed 2025)

| Domain | E_q* [deg] control → N2-A | Δ | fail30 control → N2-A | E_pose* control → N2-A |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.8151 → 2.9608 | +0.1457 | 50 → 56 | 0.06441 → 0.06711 |
| sunlamp | 3.7980 → 3.9978 | +0.1998 | 29 → 36 | 0.08511 → 0.09051 |
| synthetic | 0.5787 → 0.5940 | +0.0153 | 3 → 4 | 0.01399 → 0.01434 |

- Costs: Params 22,725,003 → 22,823,309 (+98,306); FLOPs 48.070G → 48.224G (+0.32%); latency `missing`.
- Records: [TODO-zznet-S-stage4-structure_261216.md](../history/TODO-zznet-S-stage4-structure_261216.md), `experiments/baseline_s/zznet-S_baseline_v1.4_n2a_mdfuse_261216_seed2025/`, `results/tables/baseline_s/zznet-S_baseline_v1.4_n2a_mdfuse_261216_seed2025/`, [review.md](../review.md) §阶段 4 · N2-A.

**Lesson**　Under the frozen ViTPose head and 30-epoch budget, zero-initialized residual injection of intermediate-block features does not help and degrades clean synthetic too. Consistent with earlier keypoints-line negative results for multi-depth / local residual heads. Reopening needs a new falsifiable form, not an initialization or α search.

## N3 · MonSter-style lightweight multi-scale fusion (closed 2026-12-17)

**Verdict**　Negative. Domains disagreed (lightbox clearly worse, sunlamp slightly better), clean synthetic degraded and fail30 flat; the pre-registered veto condition held. No `N3-B/C/D/E`, no multi-seed, no ablation scan.

**Recipe**　On `zznet_v1.1`, replace the two-deconv head with Block 3/6/9/12 features at 28/56/112 targets: Block 12 through the pretrained final norm as the deep residual backbone, Block 3/6/9 with independent LayerNorm2d as local corrections; PixelShuffle upsampling for the deep path; 1×1 reduce → 5×5 depthwise conv → LayerNorm2d + GELU → 1×1 per fusion block; final 1×1 64→11 keeps ViTPose std=0.001 and zero bias. Config `configs/active/zznet-S-n3a-msfuse.yaml`, EXP_NAME `zznet-S_baseline_v1.5_n3a_msfuse_261216_seed2025` (`msfuse2`, revised implementation).

**Result** (single seed 2025, protocol A, `model_final`; control is v1.1 seed 2025)

| Domain | E_q* [deg] control → N3-A | Δ | fail30 control → N3-A | E_pose* control → N3-A |
| --- | ---: | ---: | ---: | ---: |
| lightbox | 2.8151 → 3.1212 | +0.3061 | 50 → 68 | 0.06441 → 0.07253 |
| sunlamp | 3.7980 → 3.7296 | −0.0684 | 29 → 31 | 0.08511 → 0.08676 |
| synthetic | 0.5787 → 0.6047 | +0.0261 | 3 → 3 | 0.01399 → 0.01452 |

- Costs: Params 22,725,003 → 21,971,467 (−753,536); FLOPs 48.070G → 46.172G (−3.95%); latency `missing`.
- Records: [TODO-zznet-S-stage4-n3a_261217.md](../history/TODO-zznet-S-stage4-n3a_261217.md), `experiments/baseline_s/zznet-S_baseline_v1.5_n3a_msfuse_261216_seed2025/`, `results/tables/baseline_s/zznet-S_baseline_v1.5_n3a_msfuse_261216_seed2025/`, [review.md](../review.md) §阶段 4 · N3-A.

**Lesson**　ViT-S/16 blocks are all 28×28 natively, so a “multi-scale” head is only a resampled pyramid and cannot recover patch-embedding detail. Together with N2 and the old keypoints-line residual negatives, further multi-depth head stacking has low expected value under the v1.1 recipe.

## L4 · K1 weak-augmentation ensemble teacher heatmap distillation (paused 2026-12-17)

**Verdict**　Paused by user decision on 2026-12-17, not promoted: HIL domains both degraded vs K0, synthetic `E_q*` only marginally improved (~−2%) with fail30 flat; fixed stress set `missing`. No multi-seed, no λ tuning, no K2–K5 variants; existing records and weights are retained.

**Recipe**　Teachers are the frozen `zznet_v1.1` seeds 2025/2026/2027 `model_final` averaging 11×112×112 heatmaps on the clean crop view; student is `zznet_v1.1` with full augmentation. Loss `L_total = (L_gt + λ L_kd)/(1+λ)` with ordinary heatmap MSE, `L_kd` against stop-gradient teacher mean. `K1-A` (v1.6, `zznet-S_baseline_v1.6_k1kd_261217_seed2025`, config `configs/active/zznet-S-k1-kd.yaml`) uses λ=0.1; `K1-B` (v1.7, `zznet-S_baseline_v1.7_k1kd03_261217_seed2025`, config `configs/active/zznet-S-k1-kd03.yaml`) uses λ=0.3. Inference path unchanged (Params 22,725,003, FLOPs 48,070,150,144; latency `missing`).

**Result** (single seed 2025, protocol A, `model_final`; K0 = v1.1 seed 2025)

| Arm | lightbox E_q* | sunlamp E_q* | synthetic E_q* | fail30 (LB/SL/SY) | E_pose* (LB/SL) |
| --- | ---: | ---: | ---: | ---: | ---: |
| K0 / v1.1 seed 2025 | 2.8151° | 3.7980° | 0.5787° | 50 / 29 / 3 | 0.06441 / 0.08511 |
| K1-A / v1.6 λ=0.1 | 3.0904° | 4.2196° | 0.5667° | 68 / 44 / 3 | 0.07019 / 0.09629 |
| K1-B / v1.7 λ=0.3 | 3.0093° | 3.8824° | 0.5685° | 61 / 39 / 3 | 0.06856 / 0.08895 |

- Records: `experiments/baseline_s/zznet-S_baseline_v1.{6_k1kd,7_k1kd03}_261217_seed2025/`, [review.md](../review.md) §阶段 4 · L4 K1, [TODO.md](../TODO.md) §0.

**Lesson**　Weak teacher / strong student MSE distillation improved only clean synthetic and degraded both HIL domains; earlier P4 diagnostics showed the teacher itself is less reliable under full training augmentation. Do not reopen K1 or scan λ without a new mechanism and a fixed stress-set result.
