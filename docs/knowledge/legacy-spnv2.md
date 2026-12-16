# legacy_spnv2 · SPNv2 direction (abandoned)

The SPNv2 branch from 2026-11 to early 2026-12 (EfficientDet / BiFPN / ConvNeXt / UDP / SegROI / GTBBox). All closed or abandoned; lessons only. Records: [experiments/legacy_spnv2/](../../experiments/legacy_spnv2/); configs: [configs/archive/legacy_spnv2/](../../configs/archive/legacy_spnv2/). `results/tables/` has no SPNv2 per-frame results; scores come only from the notes of each run.

| Experiment | lightbox | sunlamp | synthetic | Status |
| --- | ---: | ---: | ---: | --- |
| SPNv2_baseline_v1 | 0.1528 | 0.2698 | — | Self-trained baseline |
| SPNv2 GTBBox v1 | 0.069 | 0.158 | 0.007 | GT-box upper bound, no detector, not deployable |
| SPNv2 UDP v1 | 0.279 | 0.309 | 0.020 | BN definition mismatch, kept as record only |
| SPNv2 UDP v2 (261121) | — | — | — | Training diverged, void |
| SPNv2 UDP v2 (261123) | 0.174 | 0.291 | 0.02 | Clean control, negative, closed |
| SPNv2 BiFPNConvNeXt v1 | 0.174 | 0.254 | 0.016 | Backbone swap, not a candidate |
| SPNv2 BiFPNConvNeXt v2 | 0.183 | 0.386 | 0.024 | Negative |
| SPNv2 BiFPNConvNeXt v3 | 0.212 | 0.348 | 0.020 | Negative |
| SPNv2 SegROI v1 | — | — | — | Abandoned, no results |

## Reusable lessons

- The GT-box upper bound (0.069 / 0.158) shows detector box quality was the main bottleneck then, not heatmap accuracy; directly supports the S line's fixed protocol A (GT RoI) for method research first.
- Rewriting UDP with a mismatched BN definition gives a completely wrong direction (v1 0.279); any encoding/decoding comparison must use the same recipe.
- Swapping EfficientDet-style backbones to ConvNeXt gave no gain; stacking backbones is not a productive direction.
- Two-stage (SegROI) never worked; the gain of adding a segmentation ROI on a 448 tight crop is unclear.
