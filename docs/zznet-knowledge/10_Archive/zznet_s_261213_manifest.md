---
id: KB-10-MAN-S-261213
title: "zznet-S-baseline 工作区锁定记录（2026-12-13）"
category: 10_Archive
type: archive
status: archived
language: en
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [history, archive, manifest, code-pin, zznet-S-baseline]
sources:
  - docs/zznet_s_261213_manifest.txt
  - 10_Archive/r2_261213_manifest.md
related:
  - 10_Archive/README.md
evidence_level: historical
---

> 原始位置 `docs/zznet_s_261213_manifest.txt`（非 Markdown 原始证据）。旧 `docs/` 下该文件已删除，本页为原样归档。

```text
# zznet-S-baseline workspace pin (2026-12-13)

Purpose
-------
Record the code state that the zznet-S-baseline main line starts from. This
round was not committed to git (user decision); this file plus the hashes below
identify the tree. The previous B/S reproduction pin is
`docs/history/r2_261213_manifest.txt`.

## Code tree

    src/**/*.py, sorted, sha256 of the sha256sum listing
    023ee86ec2d4849c43c7b28ae0e65a569f48ec174a39a3f235460449e950c65c

Key files

    03784dd17d4245c8fd0c77f01c0cb70e22dc5986051a9680b25e37595b64a562  configs/zznet-S-baseline.yaml
    0a2fd3a2eb2e9b3e9ba05e0af34221b6fc33fb6290e61e3f300883a32516514f  configs/SPNv3_S_baseline_v1_261213.yaml
    700caec382b0e6f4834dd9d07387f65d2742003349ee3cbf8a358a7f1126dd9a  src/train.py
    a0ecb931e24fd3497e984c3f37f3b9d5bf601cfec88e18b4cc45a5ce7279054b  src/tools/zznet_s.py
    26471e0da5316ea9f7f1bc5b81482c0d2e8195056abf8a5627850d729f93e5dc  src/config/default.py
    e7d07e0ed95e55b0ec5d4042774c74aeb0ae6dbcd6c4a27a8edecb22207883b4  src/nets/build.py
    e985dc15f570a211a6fe0b3d323519d3b69003d641676eb598e59b08cee9ac9c  src/nets/backbones/vitpose.py
    00720532d12d810b7a3a1f679f100256e3dc6bb8ab3ef5a808737c308701d161  src/nets/heads/vitpose.py
    d5995d50e88d6c8494247e1c8f4ba41965970299ad487e93ac93312144e5a469  src/utils/deepaugment.py

Pinned weights

    7936e7042985f488f71bc6ba469ce740886783ba13ca674fef5013786a14584f
      checkpoints/pretrained/deit3_small_patch16_224_in22k_ft_in1k.pth
      DeiT III Small 22K->1K, 224, loaded strictly at 448.
    cc3c9d42e1c3ede9731d1c0f3fcc5e3523322e2243e29e2cfe7519673e40c68a
      optional timm .safetensors copy of the same weights.
    deepaugment_cae.pth: see docs/history/r2_261213_manifest.txt.

## What changed on 2026-12-13

- Main line is zznet-S-baseline (`configs/zznet-S-baseline.yaml`,
  `src/tools/zznet_s.py`). Target: Table 8 SPNv3-S single model, three seeds,
  `model_final`, strict spnv3.
- Adopted the stricter S implementation: ViT-S structure check, SHA-256 on the
  local seed file for `.pth` and `.safetensors`, strict state-dict load,
  ViTPose head init (`VITPOSE_INIT`), CAE option 8 shift-only switch,
  `model_final` default for `vitpose_vits16`, and refusal to overwrite an
  existing evaluation domain.
- Removed the EfficientDet / EfficientNet / BiFPN / ConvNeXt backbones,
  EfficientPose / segmentation / EfficientDet-heatmap heads, anchor and
  CIoU / focal / SPEED / transformation losses, the ODR adapter, and the
  surface-label tool. `nets/build.py`, `engine/inference.py`,
  `engine/trainer.py`, `dataset/build.py`, `dataset/SPEEDPLUSDataset.py`
  were narrowed to the single heatmap path.
- Archived the old B template, `zznet_baseline` and all other historical YAML
  under `docs/history/configs/`. Archived the old server plans and the B-line
  code review under `docs/history/`; `review.md` and `TODO.md` at the
  repository root are the current documents. See `docs/history/INDEX.md`.

## Verification run locally (CPU only)

- `python -m compileall -q src`: OK.
- Core imports (`config`, `nets`, `dataset`, `engine`, `solver`): OK.
- `src/tools/check_spnv3.py`: 8 tests OK (S structure, 22,725,003 parameters,
  k4 no-bias head, ViTPose init, CAE option 8, weights resolution, geometry,
  augmentation, preprocessing, guards).
- `zznet_s.py train --seeds 2025` and `test --domains lightbox`: print the
  expected commands only; no job launched.
- Strict load of `deit3_small_patch16_224_in22k_ft_in1k.pth` at 448:
  total 22,725,003, backbone 21,674,496, heatmap 1x11x112x112.

## Server readiness check (2026-12-13 14:2x, same host)

- GPUs: 2 x RTX 5090 31.4 GiB, sm_120, both idle (0 MiB, 0%); BF16 supported.
- Env: torch 2.10.0a0+nv / CUDA 13.0 / timm 1.0.31 / cv2 5.1.0 /
  albumentations 1.3.1 / safetensors 0.6.2 / repo styleaug.
- Weights: S .pth 88,301,517 B, sha256 7936e704...14584f, strict load OK;
  deepaugment_cae.pth ef321b18...a3e0250.
- Label CSVs present for all four splits (sizes recorded in `TODO.md` section 6).
- No `zznet-S_baseline_*` directory in checkpoints, experiments, logs or
  results/tables, so the three preset names are free.
- GPU BF16 forward at 448: 1x11x112x112. One training step, batch 32:
  about 53 ms, peak 5.9 GiB. CAE 32x512 156 ms/batch, style 32x448 83 ms/batch.
- Label audit done on 2026-12-13: synthetic train 47,966 max_px 0.000500,
  validation 11,994 max_px 0.000438; lightbox 6,740 max_px 0.000287;
  sunlamp 2,791 max_px 0.000275. Filenames unique, no train/val overlap.
  Hashes are recorded in `TODO.md` section 2.

Not run locally: training, dataset evaluation. Those stay on the server per
`TODO.md`.

## Drift after the pin: TensorBoard-only (2026-12-13 14:43)

`src/train.py` and `src/config/default.py` were edited at 14:43, i.e. after the
seed-2025 training started at 14:36. The running seed-2025 process had already
imported the modules, so it used the pinned versions. Seeds 2026/2027 use the
current versions. Verified that the difference cannot affect training:

- `TRAIN.TENSORBOARD_ALL` is the only config key added. `config.txt` is a full
  dump of the effective config, and the diff between the seed-2025 and
  seed-2026 dumps contains exactly two lines: `SEED` and `TENSORBOARD_ALL`.
- The seed-2025 TensorBoard has 18 scalar tags; `TB_KEY_TAGS` admits only 7.
  The running process therefore did not have the `_KeyScalarWriter` filter,
  which confirms the filter is the 14:43 addition.
- `model_best` was written only at validation epochs 5/10/15/20/25/30, so the
  per-epoch `is_best` reset was already present at 14:36 and is not part of
  this edit.

Consequence: training math, data pipeline, loss and optimizer are identical
across the three seeds. Only TensorBoard tag coverage differs (18 vs 7).
`model_final` weights are directly comparable.

Current hashes after the drift (replaces the `src/train.py`,
`src/config/default.py` and tree hashes above for any run started after 14:43):

    49d3b4a9748b9c428e70f92d140aa4f4f5066c3f0446fa5dbc5a4b0f149fe306  src/train.py
    837a2c4398d6bc6ed358fdc98bb647914b504b71cd05a9ff411fc63b0e15f700  src/config/default.py
    29e08a8073b1a99cabb0d72d2ecef663ec8ec0bcf86596aadb7c81094ecba86f  src tree

## Main results (three seeds, 2026-12-14)

All three seeds finished; `run_s report` produced the means below (std ddof=0).
Nine `single_model.json` records verified against the weight, config and split
hashes. Weights are `model_final.pth.tar` (epoch 30) for every seed.

| domain | E_q* [deg] | E_pose* | E_t* |
| --- | ---: | ---: | ---: |
| lightbox | 3.088 ± 0.106 | 0.0715 ± 0.0029 | 0.01758 ± 0.00105 |
| sunlamp | 4.062 ± 0.090 | 0.0916 ± 0.0003 | 0.02070 ± 0.00130 |
| synthetic | 0.601 ± 0.005 | 0.01454 | 0.00405 |

Against Table 8 SPNv3-S: sunlamp is better on E_q (-7.1%, t=-6.0) and on pose
(0.0916 < 0.097). Lightbox E_q is +1.4% (t=+0.72), i.e. indistinguishable from
the paper but not strictly below it. The record lives in
`experiments/zznet-S_baseline_v1_261213/`.

## zznet_s.py identity() exemption (2026-12-14 02:12)

`identity()` compared the saved `config.txt` byte-for-byte with the current
config, so seed 2025 (trained before `TRAIN.TENSORBOARD_ALL` existed) failed the
check and blocked both `test --execute` and `report`. Changed `identity()` to
drop `TENSORBOARD` and `TENSORBOARD_ALL` from both sides before comparing. Those
two keys only select which scalars get written. Every other key is still
compared exactly, so a real recipe change still fails.

    53f5ab1c73671329cdad3c879850b1b17d08fc7a04559d6c451517d625ac2b0c  src/tools/zznet_s.py
    88c32c1a8e6c0f7a4fdbfb9fe7e899b3557d05d83d6204311fc678be93dfdb79  src tree
    03784dd17d4245c8fd0c77f01c0cb70e22dc5986051a9680b25e37595b64a562  configs/zznet-S-baseline.yaml (unchanged)

## Corrected hashes after the 02:25 concurrent edit (2026-12-14 02:26)

`src/config/default.py` gained `TEST.ENSEMBLE_DIAGNOSTIC` (a test-only gate for
heatmap ensembling) and `src/tools/zznet_s.py` gained the matching diagnostic
path. Neither reaches training. The same edit also added
`ENSEMBLE_DIAGNOSTIC` to the `identity()` exemption set, so the check still
passes for the three finished seeds. These values supersede the tree and
`zznet_s.py` hashes above.

    0aab04341b0fca6f4f50d40a61dc8f12ee695de466d79c97c568e764cb283519  src/tools/zznet_s.py
    2543065725fc098e742ae84bc0d43b5e2d358888eabd6acf6abb81260fc9158b  src tree
    03784dd17d4245c8fd0c77f01c0cb70e22dc5986051a9680b25e37595b64a562  configs/zznet-S-baseline.yaml (unchanged)
```
