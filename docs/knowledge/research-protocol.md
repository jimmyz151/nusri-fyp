# Research protocol: claims, data roles, evaluation, goals, stages

Agent-facing reference (English). Replaces the former `docs/instruction.md` (merged into `README.md` for user-facing goals/claims and into this file for rules). If a number here and a number in `README.md` disagree, this file governs research planning and `notes.md` / `metrics.csv` govern measured results. Nothing here is permission to train, test, change the protocol, or read raw data.

## 1. Frozen comparison point

- Main config: `configs/active/zznet-S-baseline.yaml`. Frozen baseline `zznet-S_baseline_v1_261213` (30 epochs, report `model_final.pth.tar`; full reproduction record has seeds 2025/2026/2027; heatmap ensemble is diagnostic only). Details: [baseline-s.md](baseline-s.md).
- Current method-line version: `zznet_v1.1` (frozen baseline v1 + `noflip` + `shift`, direction set on single model seed 2025). Stage 3 closed 2026-12-15 ([record](../history/TODO-zznet-S-stage3_261215.md)); diagnostics rerun on v1.1 ([report](../diagnostics/README.md) §10). Seeds 2026/2027 were added and tested 2026-12-16 (same recipe, protocol A, `model_final`): three-seed `E_q*` 2.9423° / 3.9679° (lightbox / sunlamp, `ddof=1` std 0.1173 / 0.1719), `E_pose*` 0.06709 / 0.08982, pooled `fail30` 0.816% (165/20220) / 1.230% (103/8373). Difference vs the frozen baseline is −4.72% / −2.31% on `E_q*`, but per-seed signs disagree (lightbox 2026 +0.0909°, sunlamp 2027 +0.1536°); only synthetic improves on all three seeds (−3.92%). Stage-1 targets are not met on either domain; the v1.1 record is in [review.md](../review.md) §阶段 5.
- This repo is an independent reproduction of paper S: rotation mean is +1.44% higher on Lightbox and −7.08% lower on Sunlamp; "both domains below the paper" did not hold, so it is the fixed control for controlled improvement.
- Paper S star values: 3.044° / 4.371° rotation, 0.016 / 0.020 translation, 0.069 / 0.097 E_pose*.
- Reproduction: DeiT III ViT-S/16 (IN-22K → IN-1K), 22,725,003 params, 448 input, AdamW, batch 32, BF16, 30-epoch cosine. Deconv kernel, head init, augmentation params, and weight selection are inferred items; see [review-zznet-S-full_261213.md](../history/review-zznet-S-full_261213.md).
- Decode: min/max box of the 11 GT projected points → square → ×1.2; all-channel peaks, UDP/DARK mapped back to the original image, plain EPnP; no point filtering, no RANSAC, no rejection, no test-time augmentation. External means are descriptive only.
- Public anchors (lightbox / sunlamp, degrees, original authors' convention):
  - SPNv3-S / M / B Table 8 ([link](https://arxiv.org/html/2409.11661v2), GT RoI star values, mean of three single-model trainings): 22.7M 3.044 / 4.371; 39.6M 2.595 / 4.158; 86.3M 2.183 / 3.612.
  - Church & Nikolian Tables II, III ([link](https://arxiv.org/html/2609.26561v1)): DeiT3 22M 3.60 / 5.19; EUPE-S + LoRA 22M 7.99 / 8.93 (single seed); DINOv3-H+ LoRA r64 840M 1.37 / 1.82 (three seeds). HIL was used for inference setup comparison (authors disclose).
  - PRG-GDRNet Table 5 ([link](https://arxiv.org/html/2612.07141v1)): GT box 18.62 / 26.65; FCOS 25.20 / 27.05, seed 42. Protocol design reference only (dense representation and solver differ).
  - Background: SPNv2, EagerNet, fine-grained segmentation, visible-face augmentation, graph-structure works (see neighbouring work in [IDEAS.md](../IDEAS.md)); borrow metrics and mechanisms only, never mix cross-dataset numbers.
- Source phrasing: may write "under GT crop, lightbox / sunlamp rotation mean is 0.044° higher / 0.309° lower than SPNv3-S"; may not write "beats both domains".

## 2. Claim-to-evidence boundaries

Each claim needs independent evidence; if evidence is insufficient, shrink to the right column.

| What the paper wants to say | What must be compared | How to shrink if evidence is weak |
| --- | --- | --- |
| Multi-point miss correlates with severe pose error | Full-domain cross table, conditional rates, repeated seeds and independent perturbations, stratified by distance and projection size | Report co-occurrence only; pose is solved from these points, so correlation does not establish cause |
| Keypoint localization improved | Same crop, same 11 points, same resolution and decode; compare PCK, per-frame RMSE and point-group error | If only pose score improves, claim pose gain only |
| Face/part semantics add information | Same backbone, pixel supervision scope and view budget; controls: binary seg, plain semantic seg, structure transfer, broken correspondence | If plain seg suffices, claim auxiliary supervision only; if only larger models work, attribute to capacity |
| Cross-domain accuracy and reliability both improve under given RoI | A standard group, paired seeds, full both domains, two common primary endpoints, per-domain diff + uncertainty | Name the single domain/endpoint improved; disclose translation degradation |
| More robust to detection-box bias | Same weights on B degradation curve and same-frame diff | Do not claim a stronger full-image detection + pose system |
| Transfers to another trajectory | Frozen weights frame-by-frame on SHIRT ROE1/ROE2 vs same-condition baseline | Supports same-target trajectory transfer only; cross-target/on-orbit needs extra data |
| More efficient inference or better accuracy/cost | Same device, same measurement boundary; compare error, failure rate, P95 latency and memory; include same-budget alternatives | Fewer params is just fewer params; give trade-off cost, not "dominates on all axes" |
| Full-image system leads (optional) | Full-image input, one detector or separately fully billed, all samples covered | No C group, no system-level claim |

**Lines and scope.** Reproduction line is audit only. Method line fixes 448 input, 11-point decode and GT box; opens backbone, neck, heatmap head, multi-task auxiliary heads, segmentation and geometry supervision, custom losses, and inference-internal use of the model's own predicted region features. System line fixes detector and failure definition; may change predicted box, robust solver and multi-hypothesis. Model structure is decoupled from evaluation protocol: params and FLOPs may change but Params, FLOPs and same-condition latency must be reported truthfully; ≤25M is only an independent subgroup condition for a small-model lead claim, not a hard gate. Training-budget changes need a separate equal-cost control.

## 3. Data roles and independence

| Data | Use | Constraint |
| --- | --- | --- |
| Synthetic Train, 47,966 frames | Training and auxiliary label construction | Record pretraining, generator, CAD and mask provenance; HIL labels, images, statistics never enter training |
| Synthetic Validation, 11,994 frames | Development, hyperparameters, full validation | Official validation; the old first 37 batches (1,184 frames) only track curves; acceleration needs a pre-fixed stratified subset |
| Lightbox / Sunlamp | Two public HIL test domains | Full per-domain report; historical results were viewed and used for failure analysis, disclose this; never select weights, seeds, or thresholds by HIL |
| SHIRT, ROE1 / ROE2 | First-choice external trajectory validation | Sealed until method freeze; verify camera, coordinates, time, geometry; fixed weights frame-by-frame, no finetune, no filtering |
| SPEED-UE-Cube | Second spacecraft structure | 3U CubeSat; redefine point set, retrain baseline and method; shows transferability only |
| SPE3R / PRISMA25 | Optional extension | SPE3R has 64 synthetic targets, divisible by target; PRISMA25 is a small on-orbit case only with legal labels, listed separately, no extrapolation |

**Provenance registry.** Pretraining is not real pose supervision; list data, backbone, frozen scope, finetune method. Binary, face-level and part-level masks from the same synthetic batch are main-group stronger supervision: state provenance and label cost, do not claim equivalence to keypoint-only labels. Extra simulators, reconstructed geometry, external teachers or generated data are separate data increments and must be checked for target-domain contact. Unlabeled HIL used for self-training, calibration or test-time update belongs to the target-domain adaptation group; labeled HIL or real pose masks belong to the real-supervision group; using HIL only to select configs is target-domain development.

**Development boundary.** The S line can only be described as trained on synthetic pose data. Public HIL was already used as a probe, so the pipeline is not blind: never claim no target-domain contact. Subsequent screening is on the synthetic validation set; fixed synthetic perturbation and stress sets are auxiliary diagnostic tools only, with no veto or mandatory gate, and never support a transfer claim alone. The research goal is cross-domain spacecraft pose generalization, so do not steer method selection toward optimizing artificial highlight or shadow distributions. Single model (seed 2025) per arm during method search; after method lock, arrange multi-seed confirmation and pre-register main scheme, controls and confirmation seeds before unified HIL reporting.

**Data audit.** Use [audit_spnv3.py](../../src/tools/audit_spnv3.py) for splits, projection and sample counts. New data needs manifest hashes, units, quaternion order, distortion, point order, crop inverse transform and label provenance; test ground truth only scores or diagnoses offline.

## 4. Input protocols and solver conditions

A (GT RoI) is frozen and is the main table (see §1 and §5); no new variant. Reserved protocols:

| Protocol | Operation | Conclusion supported |
| --- | --- | --- |
| B · perturbed RoI | On the A box: center shifted 5%, 10%, 15% of original side in each of up/down/left/right; side ×0.8, 0.9, 1.1, 1.2; also 10% shift combined with 0.9/1.1 sides; keep zero perturbation | Sensitivity to box error |
| C · predicted RoI | Full image through one frozen detector trained on synthetic only; one cached predicted box shared by all methods | System performance from full image to pose |

Same original image uses the same perturbation set; key = (domain, image ID, perturbation ID); save original box, perturbed box and actual affine; zero perturbation must exactly match A. Unified boundary padding, camera restoration and perturbation list; repeated perturbations of one image grouped in statistics; B/C always score with the original GT long side.

**Solver conditions.** Standard = all 11 points + plain EPnP, enters the main table. Extensions (multi-candidate, weighted solve, refinement) are listed separately. C must not use GT box, fill boxes, or drop misses; report detection recall, valid-pose coverage, valid-frame error and full-sample task failure rate. Misses, solve failures and non-finite outputs count as failures; never fill zero error.

## 5. Metrics and statistics

Normalize each quaternion first; translation in metres; double-cover angular distance takes absolute inner product clamped to [0,1].

$$
e_q=2\arccos(\min(1,|\langle\hat q,q\rangle|)),\qquad
e_t=\|\hat t-t\|_2,\qquad \bar e_t=e_t/\|t\|_2 .
$$

SPEED+ HIL zeroes angular error strictly below 0.169° and normalized translation strictly below 0.002173 independently; per-frame $e_{pose}^*=e_q^*[\mathrm{rad}]+\bar e_t^*$, then mean. Synthetic and SHIRT report raw values without HIL thresholds. Implementation: [metrics.py](../../src/utils/metrics.py) and [inference.py](../../src/engine/inference.py).

| Metric | Statistics and interpretation |
| --- | --- |
| Primary endpoint 1: mean rotation error | Full valid A group takes $E_q^*$; also report unstarred $E_q$. Star aligns with SPNv3, raw aligns with base-model papers; domains are never merged to cancel |
| Primary endpoint 2: F30 | Count of raw angular error strictly >30° / full-domain N; give count, share, percentage-point change and relative drop. Aligns with Church's Flip%; angle alone cannot identify mirror |
| Pose completeness and distribution | $\bar E_t^*$, $E_pose^*$, raw $E_t$, coverage; median, P95, P99, mean of worst 5%, counts >10° / >90° / >150°. Any pose claim checks translation and combined score together; per seed take largest ceil(0.05N) frames, plus paired degradation on the fixed baseline ≤30° set |
| Localization evidence | PCK with $d_{ij}/L_i\le0.05$, also 0.02 and curve; per-frame point-set RMSE. Denominator 11N points per domain, including self-occlusion and out-of-crop points; peak and post-DARK listed separately |

**Mechanism and segmentation.** A group also reports PCK@5/10/20 px, J6 (≥6 points with error >10 px in 448 coordinates), J6×F30 2×2 counts and candidate-peak spacing, for mechanism analysis only. On a legitimately labeled synthetic validation set report per-class IoU, foreground mIoU and valid fraction; segmentation score cannot replace pose gain; PCK@0.05 and @0.02 shown together.

Main table requires 100% validity; invalid samples listed separately, never zero-filled or dropped; if coverage is insufficient also report valid-frame conditional mean, conditional F30 and full-sample task failure rate (invalid or >30° / N).

**Locked judgment rules**

1. Staged seed strategy: method screening uses one model (seed 2025) per arm to judge direction; no need to repeat seeds per arm. After method lock, unified multi-seed confirmation: a formal confirmation comparison uses the same 3 seeds; a core claim pre-plans 5. Report per-seed raw values and differences; training variation uses sample std (n−1); old tables keep ddof=0 and are recomputed before comparison.
2. Align per domain by filename; continuous metrics use paired bootstrap on the same frames (fixed seed, 10,000 resamples, difference and 95% interval); method, seed and same-image perturbations sampled together; compute per-seed diff first, then average.
3. Report rescued and newly failed counts per seed; independent-frame binary events use exact McNemar; repeated seeds do not add independent samples. SHIRT reports by trajectory and continuous time blocks, stating block length.
4. Call common improvement only when all four domain × primary-endpoint diffs are negative. For a per-endpoint statistical-improvement claim, first fix one main method and one main control, paired permutation test swapping method labels synchronously by image, Holm-correct the four endpoints (family-wise error 0.05).
5. Never compare a median against someone else's mean, never use paper std as tolerance, never pick best seed or epoch; single-model mean, ensemble, test-time augmentation and target-domain adaptation are listed in separate groups; external papers get descriptive diffs only.

## 6. Goals, cost and ablations

Ordered lightbox / sunlamp. Thresholds are internal checkpoints for whether compute is worth it, never reverse-engineered after seeing HIL.

| Quantity | This repo baseline | Stage-1 goal | Advanced goal |
| --- | ---: | ---: | ---: |
| `E_q*` | 3.088° / 4.062° | ≤2.80° / 3.70° | ≤2.60° / 3.40° |
| `E_pose*` | 0.07147 / 0.09158 | ≤0.065 / 0.085 | ≤0.060 / 0.078 |
| F30 | 0.964% / 1.433% | each domain ≥20% relative drop (≤0.772% / 1.147%) | each domain ≥35% relative drop |
| Inference scale (ref) | 22.725M | report Params / FLOPs / latency truthfully | ≤25M (small-model subgroup only) |
| Same-condition latency increase | untested | ≤15% | ≤5% |
| A standard coverage | 100% | 100% | 100% |
| External validation | not in current snapshot | SHIRT | SHIRT + second target |

If localization primary evidence does not improve, pose gain cannot be attributed to better localization. Model scale and compute are no longer hard constraints; method-line results always report Params, FLOPs and same-condition P95 latency; ≤25M only for an independent small-model-claim subgroup.

**Cost and lead-claim rules**

1. Distinguish total training params, trainable params and total inference params; frozen weights still count at inference, training teachers and removed heads count as training cost, retained internal segmentation counts as inference cost.
2. One RTX 5090, same CPU, precision, software stack and batch=1; after warmup measure synchronously at least 500 frames, 3 repeats; report median, P95, peak memory, forward and solve counts, MACs, training GPU·h and annotation cost; paper latencies on different hardware get no speed ranking.
3. Bill network forward and image-to-pose total latency separately; the latter starts from the decoded original image in memory, includes crop, transfer, auxiliary branches, decode, PnP and return; C adds detection. Cached-box timing cannot stand in for system latency.
4. Plot per-domain accuracy vs P95 latency, failure rate vs inference params, and mark memory. If another method is no worse on both-domain error, F30 and declared cost and better on at least one, the current method is dominated; otherwise state the cost paid for the gain.
5. "Local SOTA" remains to be verified. Before submission register search cutoff date, version, task, input, data use, coverage, forward count and ranking metric. For a small-model lead, predefine ≤25M total inference params as an independent subgroup and show adjacent larger models; never post-hoc exclude strong methods by backbone, mask type or favorable budget. Without F30, timing or supervision info, make no lead claim on that axis.

**Ablations.** Arm design and interpretation (B0–B3, C0–C4, S group; one main variable at a time) in [TODO.md](../TODO.md) §3. Single-factor formal ablations are not yet executed and must not be cited as completed results.

## 7. Stage route and deliverables

**Stage progression rule.** A stage is a continuous optimization loop over hypotheses, controls and diagnostics, not a single-innovation check. One positive arm, a met threshold, or a closed hypothesis never ends a stage or advances to the next one by itself. Whether to keep iterating inside the current stage, switch to another hypothesis, lock the method, or enter the next stage is confirmed explicitly by the user; an agent may recommend a transition but must not advance the stage on its own. The conditions below are evidence to prepare before proposing a transition, not an automatic trigger.

| Stage | Work and evidence to prepare before proposing the next stage |
| --- | --- |
| 0 · Baseline | Keep frozen baseline reproduction records (nine); before next stage check environment, commit, config, weights, splits and prediction hashes |
| 1 · Protocol | Register input protocol, endpoints, paired seeds, training budget, perturbations, failure handling and external hold-out in the task list |
| 2 · Diagnostics | Recheck per-frame evidence, separate multi-point conflict, near-flip and missing candidate; first check reproducibility on a synthetic stress set; v1 three-seed snapshot + S1 recheck (§9) + `zznet_v1.1` seed 2025 rerun (§10) done |
| 3 · Simple controls | Complete B0–B3 in order; if supervision fixes already solve it, re-identify remaining error source |
| 4 · Core method | Continuously iterate on falsifiable main hypotheses from IDEAS (one main variable per arm); minimal control first, then decide on full training; a successful arm is a checkpoint for further optimization, not the end of the stage |
| 5 · Confirmatory comparison | Enter only after explicit user confirmation; freeze version, then run main table, ablations, efficiency, rescued/new failure, hard cases and negative results |
| 6 · Generalization | Protocol B and SHIRT first; then protocol C and second target per claim; keep degraded domains and failure cases |
| 7 · Submission | Space track: add detection, trajectory and engineering constraints; vision track: add cross-target, mechanism and same-budget strong controls |

**Record ownership.** README owns research scope, goals, claims and frozen baseline; TODO owns current tasks; review owns evidence boundaries; IDEAS owns hypotheses; this file owns protocol rules. When editing AGENTS files and role notes, check innovation permission, metric units, external validation and seed rules. Unrecorded data is written `missing`.

**Next-decision guide.** First confirm whether training supervision is misaligned and whether the correct candidate exists. If multi-point simultaneous misalignment with correct secondary peaks present, prefer L3; if correct peaks are gone, prefer D1 or L2; if the problem only appears at solving, enter S1. Current selection is in [TODO.md](../TODO.md) and [IDEAS.md](../IDEAS.md).
