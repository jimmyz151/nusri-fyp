---
id: KB-10-MAN-R2-261213
title: "r2 归档代码锁定记录（2026-12-13）"
category: 10_Archive
type: archive
status: archived
language: en
created: 2026-12-18
updated: 2026-12-19
audience: [human, agent]
tags: [history, archive, manifest, code-pin, r2]
sources:
  - docs/history/r2_261213_manifest.txt
related:
  - 10_Archive/README.md
  - 10_Archive/history/PATH-MAP_261214.md
evidence_level: historical
---

> 原始位置 `docs/history/r2_261213_manifest.txt`（非 Markdown 原始证据）。旧 `docs/history/` 已删除，本页为原样归档。

```text
SPNv3 r2 workspace — server code pin (2026-12-13)
==================================================

Purpose
-------
Record the exact server code state that the TODO.md experiments start from.
No git commit or tag was made for this round (user decision); this file plus
the hashes below identify the code.

Source archive
--------------
  /opt/data/private/speNet_SPnv3_server_261213_r2.zip
  sha256 7c798bb8063a07f897607368a5c958445d51218f690ce56fa8b330ae5e2f2fd1

Merge
-----
  opened    2026-12-13 12:35 (zip mtime)
  merged    2026-12-13 12:56 (Asia/Shanghai)
  target    /opt/data/private/zznet  (branch main, worktree, NOT committed; renamed from speNet 2026-12-14)
  policy    overwrite src/ and configs/SPNv3_baseline_default.yaml, add
            TODO.md and review.md, keep checkpoints/ logs/ results/
            experiments/ README.md AGENTS.md and all historical YAML.
  backup    /opt/data/private/_r2_pre_merge_backup/speNet/<relative path>
            (16 pre-merge files + old src/tools listing)
            /opt/data/private/_r2_pre_merge_backup/duplicates/
            (the unzipped root copies after they were verified identical)

Files changed by the merge
--------------------------
  modified: configs/SPNv3_baseline_default.yaml
  modified: src/config/default.py
  modified: src/dataset/ROISPEEDPLUSDataset.py
  modified: src/dataset/build.py
  modified: src/dataset/target_generators/heatmap_generator.py
  modified: src/dataset/transforms/build.py
  modified: src/engine/inference.py
  modified: src/engine/trainer.py
  modified: src/nets/backbones/vitpose.py
  modified: src/nets/build.py
  modified: src/tools/preprocess.py
  modified: src/tools/test.py
  modified: src/train.py
  modified: src/utils/deepaugment.py
  modified: src/utils/postprocess.py
  modified: src/utils/style_augment.py
  added:    src/tools/plan_spnv3.py
  added:    src/tools/audit_spnv3.py
  added:    src/tools/check_spnv3.py
  added:    TODO.md, review.md (repo root)

Local-only fix (not in the archive)
-----------------------------------
  added: src/tools/__init__.py
  Reason: dist-packages ships an unrelated NVIDIA `tools` package
  (/usr/local/lib/python3.12/dist-packages/tools). Without this file src/tools
  was a namespace package and lost the lookup, so `from tools import preprocess`
  in check_spnv3.py raised ModuleNotFoundError. Adding the regular package
  marker makes PYTHONPATH=src win. No import statement was changed.

Hashes
------
  configs/SPNv3_baseline_default.yaml
      404144ba5abe34f435c6dc8b2c4540f1e9f4c8157ddc7f3e77d4fc1861565894
  src/utils/models/tangoPoints.mat
      6d6a57f353ceb3691117deeab921debb29a68cfed60653cebf07a001da9c1725
  src/utils/models/embedding_mean_speedplus.npy
      590ff2c5ec7c796af7f83aeac7ad6c512e2c216078ccc2c589796d338e59c58b
  checkpoints/pretrained/deit3_base_patch16_224_in22k_ft_in1k.pth
      79d5ec0c4ae73dc6810aff18efae8cb50de05523d16ca904bf42975a65b39271
  checkpoints/pretrained/deepaugment_cae.pth
      ef321b1830a95de94f0bc833f8ef578d90fa09a7213b4e070e6763cc8a3e0250
  code tree (find src -name '*.py' | sort | xargs sha256sum | sha256sum)
      2ef095ef8cd76284f555d32c1b8cd75c7f1092879bf1a3c0c4110cd6d6ca92c2

Pretrained provenance cross-check
---------------------------------
  deit3_base_patch16_224_in1k.pth
      92d4e4ac874725a51c703dce67379d90df4af3805a8b27ec44546e580152003c
  The two files are different payloads, so the _in22k_ft_in1k name is not a
  rename of the in1k file. The checkpoint itself contains head.weight
  (1000, 768), pos_embed (1, 196, 768) and patch_embed.proj.weight
  (768, 3, 16, 16): a 224-input, patch-16, 768-wide ViT with a 1000-class
  head, i.e. DeiT III B/16 after IN-22K -> IN-1K fine-tuning. Loading it into
  the model reports no missing keys outside head.*.

Environment
-----------
  python        /opt/data/private/venvs/zz_fyp/bin/python 3.12.3
  torch         2.10.0a0+b558c986e8.nv25.11, CUDA 13.0, bf16 supported
  timm          1.0.31
  opencv        5.1.0
  albumentations 1.3.1
  styleaug      src/style-augmentation-master/style-augmentation-master/styleaug
  GPU           NVIDIA GeForce RTX 5090, 32760 MiB, driver 580.105.08 (2 cards,
                CUDA_VISIBLE_DEVICES=0 for every job)
  reference env from review.md was python 3.10 / torch 2.5.1 / cv2 4.10.

Dataset label state (read-only check, 2026-12-13)
-------------------------------------------------
  synthetic/train.csv       47966  max_px 0.00050
  synthetic/validation.csv  11994  max_px 0.00044
  lightbox/lightbox.csv      6740  max_px 0.00029
  sunlamp/sunlamp.csv        2791  max_px 0.00027
  JSON record counts match, filenames unique, train/validation do not overlap,
  every row has 36 columns. The 0.05 px tolerance is a debugging limit, the
  observed maxima are ~1e-4 px.

Files intentionally NOT touched
-------------------------------
  checkpoints/ (all historical runs), logs/, results/, experiments/, README.md,
  AGENTS.md, src/AGENTS.md, configs/AGENTS.md, every historical YAML,
  src/style-augmentation-master/** (vendored, including AGENTS.md, mug.png and
  styleaug.egg-info), src/AGENTS.md.

Step 0 verification (independent re-run, 2026-12-13 13:10-13:25)
----------------------------------------------------------------
  Sync   tree == r2 zip except the documented local src/tools/__init__.py and
         pre-existing server extras (src/AGENTS.md, styleaug AGENTS.md,
         .gitignore, mug.png, styleaug.egg-info). TODO.md, review.md and the
         template are byte-identical to the zip.
  Pin    every hash above re-computed and identical (template 404144ba, code
         tree 2ef095ef, DeiT 79d5ec0c, CAE ef321b18, tango 6d6a57f3, embedding
         590ff2c5). Nothing changed on the server after the 12:56 merge.
  Env    python 3.12.3, torch 2.10.0a0+b558c986e8.nv25.11 + CUDA 13.0,
         bf16 True, device_count()==1 under CUDA_VISIBLE_DEVICES=0, timm
         1.0.31, cv2 5.1.0, albumentations 1.3.1,
         styleaug src/style-augmentation-master/style-augmentation-master/styleaug.
  Checks check_spnv3.py: 7/7 OK, 12.1 s (augment, model, preprocessing,
         warmup+clip, geometry+scoring, pose breakdown, guards).
  Labels audit --labels synthetic:
           train.csv       47966  max_px 0.000500  sha256 af652e5661dccbfb667468eaac13f5c97dd7ce1308a1ca95d908cc02b66acba3
           validation.csv  11994  max_px 0.000438  sha256 40f8e8de435a50a112a5fc41c56202ab627752518fe203442580a148b38aadb2
         audit --labels hil (read-only, for later use):
           lightbox.csv     6740  max_px 0.000287  sha256 98009ccc4853a564bcd922f8070f718617505430d32cc30e4d67885a7b39b8b2
           sunlamp.csv      2791  max_px 0.000275  sha256 b9411ce2da0df47349646726839a88cfa16567ea0fb51df2c03ef7f76a55534e
  JSON   synthetic/train.json 47966 unique names, validation.json 11994 unique,
         intersection 0; lightbox/test.json 6740, sunlamp/test.json 2791.
         59960 synthetic images on disk = 47966 + 11994; sampled images are
         1920x1200, camera.json Nu/Nv = 1920/1200 = DATASET.IMAGE_SIZE.
         CSV rows have 36 columns, q/t match JSON, scalar-first quaternion.
  Pretrained  checkpoint payload: head.weight (1000,768), pos_embed (1,196,768),
         patch_embed.proj.weight (768,3,16,16), 176 keys -> 224-input, patch-16,
         768-wide DeiT III B/16 with IN-1K head. Different payload from
         deit3_base_patch16_224_in1k.pth (92d4e4ac...). _load_local_weights on
         the built backbone (86,277,259 params) reports zero missing keys
         outside head.*, so the project loader accepts it unchanged.
         Limitation: this host has no network and no HF cache, so the HF LFS
         sha256 of the in22k_ft_in1k tag could not be cross-checked; identity of
         the IN-22K -> IN-1K stage rests on the file source, the distinct
         payload from the in1k sibling, and the architecture/load checks.
  CSVs   all four already existed (synthetic 2026-11-06, HIL 2026-11-12);
         preprocess --labels-only opens with mode 'x' and refuses to overwrite,
         so nothing was regenerated. TODO's conditional step was skipped.
  Note   no git commit was made (user decision); this file is the code pin.

2026-12-13 direction switch (post-r2, after 13:25)
--------------------------------------------------
  Decision  Reproduce SPNv3-S (ViT-S/16) with the k4 head, not B or M.
            Paper v3: the default 448 recipe, Table 6 resolution/sigma and
            Table 7 augmentation ablations are all on S; Table 8 has S/S+,
            and the conclusion calls S the final mid-size model. B appears
            only in Table 8 and one sentence that its gain does not justify
            the ~4x size; M only in the 224 tables and Table 8.
  New files configs/SPNv3_S_baseline_v1_261213.yaml
            sha256 0a2fd3a2eb2e9b3e9ba05e0af34221b6fc33fb6290e61e3f300883a32516514f
            checkpoints/pretrained/deit3_small_patch16_224_in22k_ft_in1k.pth
            sha256 7936e7042985f488f71bc6ba469ce740886783ba13ca674fef5013786a14584f
            size 88,301,517 B; payload head.weight (1000,384),
            pos_embed (1,196,384), patch_embed (384,3,16,16);
            22,059,496 params including the 1000-class head, 21,674,496
            backbone. _load_local_weights: zero missing keys outside head.*.
            Source: hf-mirror (direct HF reset by peer); B's in22k_ft_in1k
            HF LFS cross-check limitation still applies.
  Code      src/tools/plan_spnv3.py: TEMPLATE -> S config,
            prefix -> SPNv3_S_baseline_v1.
            code tree (same command as above) now
            a7c5b2e8606b8bbce08b3fd6c70643c71bdcd50a3a7dea2c9d18f10f556789f5
            (the r2 tree 2ef095ef... above remains the historical pin;
            this line is the current lock).
  Unchanged configs/SPNv3_baseline_default.yaml still 404144ba... (B line).
            src/*.py other than plan_spnv3.py unchanged.
  Verify    model build 22,725,259 params; 448 input -> 11x112x112;
            check_spnv3.py 7/7 OK after the plan-tool edit;
            plan train base --seeds 2025 prints the S command.
  Params    The paper's 22.7M/39.6M only reconcile with k=4/pad1 (128 mid);
            86.3M only reconciles with k=2. This is a paper-internal
            inconsistency; S uses k4 so its count matches 22.7M.
  Note      The r2 merge record above is unchanged; this addendum only
            covers the post-merge direction switch.
```
