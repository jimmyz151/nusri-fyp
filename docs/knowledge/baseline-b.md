# baseline_b · historical ViT-B line (zznet_baseline, formerly v4.5)

Replaced by the zznet-S main line on 2026-12-13. Full score table: [../history/README-B-line_261213.md](../history/README-B-line_261213.md); code review: [../history/review-SPNv3-B.md](../history/review-SPNv3-B.md). The merge only moved records to [experiments/baseline_b/](../../experiments/baseline_b/) and [results/tables/baseline_b/](../../results/tables/baseline_b/); numbers are unchanged.

## Why it still matters

- The B line is a mature ViT-B/16 recipe. The S line inherited its augmentation sequence, σ=2, per-sample gating, and UDP/DARK decode.
- The B line ran many single-variable controls. Reuse those verdicts so the S line does not pay for them again.

## Default recipe and score

`zznet_baseline` (only change: head activation ReLU → GELU), strict spnv3, `model_best`:

| Domain | lightbox | sunlamp | synthetic |
| --- | ---: | ---: | ---: |
| final_pose | 0.06139 | 0.08228 | 0.01062 |

Versus v4: −3.7% / −4.5% on the two domains, a broad small gain within same-recipe seed noise.

## Closed directions

| Direction | Verdict |
| --- | --- |
| 384 pretrain @448 (v4.1) | lightbox 0.07264, negative |
| GELU + eps 1e-8 + CAE p=0.05 bundle (v4.2) | sunlamp 0.13024, negative |
| eps=1e-8 only (v4.4) | no three-domain table; direction closed |
| Out-of-bounds channel mask (v4.6_mask) | startup log only, no usable metric |
| Official DeepAugment setting (v4.6_da) | lightbox 0.06616 / 0.06311 vs 0.06139 control; more tail flips |
| Upstream float RandConv (v4_rcfloat) | negative |
| SPNv2 UDP / ConvNeXt / SegROI / GTBBox | closed or abandoned; see [legacy-spnv2.md](legacy-spnv2.md) |
