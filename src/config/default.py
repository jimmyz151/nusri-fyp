'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math
import re
from os.path import join
from pathlib import Path
from yacs.config import CfgNode as CN

_C = CN()

# ------------------------------------------------------------------------------ #
# Basic settings
# ------------------------------------------------------------------------------ #
_C.ROOT       = str(Path(__file__).resolve().parents[2])  # Project root
_C.OUTPUT_DIR = 'checkpoints'                       # Name of the folder to save model weights
_C.LOG_DIR    = 'logs'                              # Name of the folder to save trainings logs
_C.RESULT_DIR = 'results'                           # Name of the folder to save evaluation results
_C.EXP_NAME   = 'exp1'                              # Current experiment name

# Run mode.  Model-design permission is decided here, not by the test protocol.
#   'baseline': frozen zznet-S reproduction. Single DeiT III ViT-S/16, one
#               heatmap head, one loss weight, no auxiliary branch.
#   'research': method line. Opens the backbone family (vitpose_vit), optional
#               neck, extra heads (multi-task / segmentation / geometry),
#               custom losses and inference-internal predicted region features.
#               The evaluation protocol is identical to 'baseline'.
_C.MODE = 'baseline'

# Basic settings
_C.CUDA        = True                               # Single-GPU training; verify CUDA on server
_C.FP16        = False                              # Use mixed precision?
_C.AUTO_RESUME = True                               # Pick up from the last available training session?
_C.PIN_MEMORY  = True
_C.SEED        = None                               # Random seed. If None, seed is determined based on computer time
_C.VERBOSE     = False

# cudNN related params
_C.CUDNN = CN()
_C.CUDNN.BENCHMARK = True
_C.CUDNN.DETERMINISTIC = False
_C.CUDNN.ENABLED = True

# Distributed training
_C.DIST = CN()
_C.DIST.RANK = 0
_C.DIST.BACKEND = 'nccl'
_C.DIST.MULTIPROCESSING_DISTRIBUTED = False

# ------------------------------------------------------------------------------ #
# Dataset-related parameters
# ------------------------------------------------------------------------------ #
_C.DATASET = CN()

# - Basic directory & files
_C.DATASET.ROOT      = '/opt/data/private/SPEED+'  # Parent of speedplusv2/
_C.DATASET.DATANAME  = 'speedplusv2'                         # Dataset name
_C.DATASET.CAMERA    = 'camera.json'                        # .json file containing camera parameters
_C.DATASET.KEYPOINTS = '/opt/data/private/zznet/src/utils/models/tangoPoints.mat'  # [3 x N] keypoints (m)
_C.DATASET.CADMODEL  = 'models/tango.ply'                   # Legacy: CAD model path, unused by the heatmap path

# - Dataset characteristics
_C.DATASET.NUM_KEYPOINTS   = 11                             # Number of keypoints to detect
_C.DATASET.NUM_ANCHORS     = 9                              # Legacy anchor count, unused after the 2026-12-13 cleanup
_C.DATASET.MAX_NUM_OBJECTS = 1                              # Legacy single-object count

# - I/O
_C.DATASET.IMAGE_SIZE  = [1920, 1200]                       # Original image size [W, H]
_C.DATASET.INPUT_SIZE  = [768, 512]                         # Input size to CNN [W, H]
_C.DATASET.OUTPUT_SIZE = [4]                                # Stride of the heatmap target w.r.t. input

# - Head-specific
_C.DATASET.SIGMA = 2                                        # Heatmap Gaussian kernel parameter
_C.DATASET.UDP   = False                                    # Huang UDP: unit-length scale (size-1)
                                                            # and DARK on the log-heatmap.
                                                            # False keeps integer heatmap peaks.

# - ROI crops (official GT RoI: min/max box of the 11 projected keypoints)
_C.DATASET.ROI = CN()
_C.DATASET.ROI.ENABLE       = False                         # Use ROI-cropped samples instead of full frames
_C.DATASET.ROI.BOX_SOURCE   = 'keypoints'                   # Official GT bbox = 11-keypoint min/max (mask / annotation-box RoI removed)
_C.DATASET.ROI.K_MIN        = 1.0                           # Training expand factor, lower bound
_C.DATASET.ROI.K_MAX        = 1.5                           # Training expand factor, upper bound
_C.DATASET.ROI.VAL_K        = 1.2                           # Deterministic expand factor for validation
_C.DATASET.ROI.CENTER_JITTER = 0.0                          # Training center shift, fraction of box side
_C.DATASET.ROI.KEEP_KEYPOINTS = False                      # 训练平移只用可容纳全部点的余量
_C.DATASET.ROI.REFLECT_KEYPOINTS = True                     # Fold out-of-RoI points with reflect-101.
                                                            # False keeps the Gaussian center outside
                                                            # and writes only the overlapping tail.
_C.DATASET.ROI.CROP_BORDER  = 'reflect101'                  # crop_resize pad: 'reflect101' or
                                                            # 'constant' (fill 0). Labels stay on
                                                            # REFLECT_KEYPOINTS. Ignored when
                                                            # CROP_MODE is 'krn'.
_C.DATASET.ROI.CROP_MODE    = 'warp'                        # 'warp': affine pad. 'krn': int(),
                                                            # clamp into the frame, resized_crop.
_C.DATASET.ROI.MIN_SIDE     = 64                            # Minimum ROI side in original pixels
_C.DATASET.ROI.IMAGE_DIR    = 'images'                      # Original-resolution images
_C.DATASET.ROI.MASK_DIR     = 'masks'                       # Legacy mask folder, unused by the heatmap path
_C.DATASET.SURFACE_MASK_DIR = 'mask_sets/legrand_surface_mask/synthetic/train/faces'  # Legrand surface PNGs for training-only consistency sampling

# ------------------------------------------------------------------------------ #
# Training-related parameters
# ------------------------------------------------------------------------------ #
_C.TRAIN = CN()

# - Learning rate & scheduler
_C.TRAIN.LR        = 0.001
_C.TRAIN.SCHEDULER = 'step'
_C.TRAIN.LR_FACTOR = 0.1
_C.TRAIN.LR_STEP   = [90, 110]
_C.TRAIN.WARMUP_EPOCHS = 0                                  # Linear per-iteration warmup (cosine scheduler)

# - Optimizer
_C.TRAIN.OPTIMIZER = 'SGD'                                  # Optimizer name. Must be same as PyTorch optimizer name
_C.TRAIN.WD        = 0.0001                                 # Weight decay factor
_C.TRAIN.GAMMA1    = 0.9                                    # Momentum factor
_C.TRAIN.GAMMA2    = 0.0                                    # Secondary momentum factor for Adam optimizers
_C.TRAIN.ADAM_EPS  = None                                   # Adam/AdamW eps; None keeps the legacy 1e-4 when FP16
_C.TRAIN.CLIP_GRAD_NORM = 1.0                               # 全局梯度范数上限，0.0 仅记录
_C.TRAIN.BACKBONE_LR_MODE = 'off'                            # 'off' 保持统一 LR；'layer_decay' / 'uniform' 只改骨干倍率
_C.TRAIN.LAYER_DECAY = 0.90                                 # layer_decay: Block l 倍率 decay**(12-l)；uniform 用它核对均值
_C.TRAIN.BACKBONE_LR_SCALE = 1.0                            # uniform: 整个预训练骨干的统一倍率；off / layer_decay 保持 1.0

# - Epochs
_C.TRAIN.BEGIN_EPOCH = 0
_C.TRAIN.END_EPOCH   = 100
_C.TRAIN.VALID_FREQ  = 20
_C.TRAIN.VALID_FRACTION = None                              # Fraction of validation set on which inference is conducted
_C.TRAIN.SAVE_LAST_EPOCHS = 0                               # 0: only best/final; N>0: also archive model_e{NN}.pth.tar for the last N epochs. Does not select the reported weight.

# - Batches
_C.TRAIN.IMAGES_PER_GPU = 32                                # Batch size PER GPU, NOT across all GPUs!
_C.TRAIN.SHUFFLE        = True
_C.TRAIN.WORKERS        = 4
_C.TRAIN.AUGMENT_WORKERS = 4                                # 进程数，用于 style-first 的像素增强
_C.TRAIN.AUGMENT_PREFETCH = 1                               # 预取 batch 数：>1 时下一批的 GPU 增强与当前批的像素增强重叠
_C.TRAIN.FREEZE_BACKBONE = False                            # 微调探针：冻结骨干特征，只训练 head（ViT 路径不支持）
# 训练效率开关：默认全关，旧 YAML / 旧路径行为不变。不得靠 EXP_NAME 打开。
_C.TRAIN.EFFICIENCY = CN()
_C.TRAIN.EFFICIENCY.TIMING = False                          # True: 单调时钟 + CUDA Event 分段计时；关闭时不建事件
_C.TRAIN.EFFICIENCY.LIMIT_WORKER_THREADS = False            # True: DataLoader worker 内 cv2.setNumThreads(1)；不改设种
_C.TRAIN.EFFICIENCY.RC_KEEP_GPU = False                     # True: RC_mix 后留在 GPU 再进 CAE/Style，去掉一次 D2H/H2D
_C.TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS = False              # True: heatmap+geom_dir 共用一份 GPU 标签，forward 结束释放

# - TensorBoard (rank 0 only, results/tensorboard/<category>/<EXP_NAME>; failure never stops training)
_C.TRAIN.TENSORBOARD = True
_C.TRAIN.TENSORBOARD_ALL = False                             # False: 只写关键曲线（见 train.py TB_KEY_TAGS）；True: 记录全部标量
_C.TRAIN.TB_IMAGES = False                                   # 图像面板默认关闭，避免冗余图干扰训练监督；只在需要时显式打开
_C.TRAIN.TB_IMAGE_SAMPLES = 4                                # 图像面板使用前 N 张固定验证样本；0 或 TB_IMAGES False 时不记录

# - Mixed precision
_C.TRAIN.AMP_DTYPE = 'fp16'                                  # 'fp16' or 'bf16'

# - CSV files
_C.TRAIN.TRAIN_CSV  = 'synthetic/splits/train.csv'
_C.TRAIN.VAL_CSV    = 'synthetic/splits/validation.csv'

# ------------------------------------------------------------------------------ #
# Data augmentation
# ------------------------------------------------------------------------------ #
_C.AUGMENT = CN()

# - Basic augmentations (besides resizing)
_C.AUGMENT.P = 0.5
_C.AUGMENT.ADJUST_BRIGHTNESS_CONTRAST = False
_C.AUGMENT.APPLY_BLUR                 = False
_C.AUGMENT.APPLY_SOLAR_FLARE          = False
_C.AUGMENT.APPLY_NOISE                = False
_C.AUGMENT.APPLY_RANDOM_ERASE         = False

# - Texture randomization (pre-generated `styles_<W>x<H>_RGB`, see tools/preprocess.py)
_C.AUGMENT.APPLY_TEXTURE_RANDOMIZATION = True
_C.AUGMENT.RANDOM_TEXTURE = CN()
_C.AUGMENT.RANDOM_TEXTURE.ALPHA = 0.5                       # Degree of texture randomization
_C.AUGMENT.RANDOM_TEXTURE.PROB  = 0.5                       # Probability of applying texture randomization

# - Online style randomization (per batch, new style every iteration; see utils/style_augment.py)
#   ALPHA 控制风格插值强度，PROB 是每个 batch 施加风格化的概率（与 SPEED+ baseline 一致）。
#   与上面的离线 styles 方案相互独立，同时打开会叠加两次风格化。
_C.AUGMENT.ONLINE_TEXTURE = False
# Keep the exp4 order reproducible; enable for style -> pixel augmentations.
_C.AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT = False
_C.AUGMENT.FORCE_GRAYSCALE_INPUT = False

# - RandAugment-style random operation subset (SPNv3)
_C.AUGMENT.RANDAUGMENT   = False                            # Use N random operations from the SPNv3 table
_C.AUGMENT.RANDAUGMENT_N = 5                                # Number of operations per training sample
_C.AUGMENT.DEFAULT_FLARE = False                            # 表 1 原生光斑参数，仅将中心限制在框内

# - RandConv (random convolution blending, SPNv3)
_C.AUGMENT.APPLY_RANDOM_CONV = False
_C.AUGMENT.RANDOM_CONV_PROB  = 0.5
_C.AUGMENT.RANDCONV_FIRST    = False                    # True: RandConv before DeepAugment and Style.
                                                        # Kernel stays RandomConv. Default keeps
                                                        # DeepAugment -> Style -> RandConv.
_C.AUGMENT.RANDCONV_MIX      = False                    # True: Xu RC_mix (kxk x 3x3, N(0, 1/(3k^2)),
                                                        # alpha ~ U(0,1), no whitening).
                                                        # After style on [0, 1], unless RANDCONV_FIRST
                                                        # (then on the original uint8 frame).
_C.AUGMENT.RANDCONV_ZERO_MOMENT = False                 # True: remove x/y first spatial moments from each
                                                        # RC_mix [out,in,k,k] kernel (triggered, k>1);
                                                        # keeps kernel sum and sum of squares. Requires
                                                        # APPLY_RANDOM_CONV + RANDCONV_FIRST + RANDCONV_MIX.
_C.AUGMENT.RANDCONV_ALPHA_DIST = 'uniform'              # RC_mix blend: 'uniform' keeps alpha ~ U(0,1);
                                                        # 'beta22' maps the same U(0,1) draw through the
                                                        # Beta(2,2) inverse CDF. Requires APPLY_RANDOM_CONV
                                                        # + RANDCONV_FIRST + RANDCONV_MIX when not uniform.

# - Fourier Amplitude Mix (MiDGeom-FourierMix, training only)
#   448x448 RoI 裁剪后、RC_mix 前：从同 batch 另选一张图做供体，保留源图相位，
#   按 A_mix = (1-lambda)|F_i| + lambda|F_j| 混合幅度，lambda ~ U(LAMBDA_MIN, LAMBDA_MAX)。
_C.AUGMENT.FOURIER_MIX = CN()
_C.AUGMENT.FOURIER_MIX.ENABLE = False
_C.AUGMENT.FOURIER_MIX.PROB = 0.5                       # 每张图执行概率
_C.AUGMENT.FOURIER_MIX.LAMBDA_MIN = 0.0                 # 供体幅度权重下界
_C.AUGMENT.FOURIER_MIX.LAMBDA_MAX = 0.5                 # 供体幅度权重上界

# - DeepAugment (CAE weight perturbation, SPNv3)
_C.AUGMENT.DEEPAUGMENT = CN()
_C.AUGMENT.DEEPAUGMENT.ENABLE     = False
_C.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP = False             # option 5 保留二值化，跳过全通道翻转
_C.AUGMENT.DEEPAUGMENT.SHIFT_ONLY = False                   # option 8 仅平移，旧实验另叠加中心值
_C.AUGMENT.DEEPAUGMENT.PROB       = 0.5
_C.AUGMENT.DEEPAUGMENT.WEIGHTS    = 'checkpoints/pretrained/deepaugment_cae.pth'
_C.AUGMENT.DEEPAUGMENT.INPUT_SIZE = 512                     # CAE was trained at 512x512
_C.AUGMENT.DEEPAUGMENT.RESAMPLE_PROB = 1.0                  # Per-image probability of redrawing the
                                                            # CAE weight perturbation. 1.0 = redraw for
                                                            # every image (v5 semantics); the official
                                                            # DeepAugment script uses 0.05 (paper-faithful)
_C.AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE = 'image'             # 'image': resample per image (with
                                                            # RESAMPLE_PROB); 'batch': redraw once per
                                                            # batch and share it (v4 semantics)

# ------------------------------------------------------------------------------ #
# Training-only cross-lighting feature consistency (research only, off by default)
# ------------------------------------------------------------------------------ #
_C.CONSISTENCY = CN()
_C.CONSISTENCY.ENABLE = False                               # False keeps the baseline path bit-identical
_C.CONSISTENCY.SAMPLE = 'uniform'                           # 'uniform' or 'surface' (equal slots per surface)
_C.CONSISTENCY.FEATURE = 'backbone_final'                   # 28x28x384 feature before the heatmap head
_C.CONSISTENCY.NUM_POINTS = 64                              # Sampled valid tokens per image
_C.CONSISTENCY.WEIGHT = 0.1                                 # L_total = L_heatmap + WEIGHT * L_cons
_C.CONSISTENCY.PATCH_PURITY = 0.75                          # Single-surface share required in a 16x16 patch
_C.CONSISTENCY.SURFACE_BALANCED = False                     # Per-surface mean before averaging surfaces
_C.CONSISTENCY.GAMMA_MIN = 0.5                              # View B gamma range, per sample
_C.CONSISTENCY.GAMMA_MAX = 2.0
_C.CONSISTENCY.GAIN_MIN = 0.7                               # View B gain range, per sample
_C.CONSISTENCY.GAIN_MAX = 1.4
_C.CONSISTENCY.EPS = 1e-6                                   # Cosine-normalization epsilon

# ------------------------------------------------------------------------------ #
# D2 local exposure augmentation (training only, off by default)
# ------------------------------------------------------------------------------ #
# Simulates extreme illumination differences between visible physical surfaces
# (D2-B, Legrand mask aligned to the RoI crop) or area-matched random regions
# inside the visible body (D2-A, low-frequency random field).  The two arms
# share independent region/exposure RNG substreams for paired fairness.
_C.LOCAL_EXPOSURE = CN()
_C.LOCAL_EXPOSURE.ENABLE = False                            # False keeps the v1.1 path bit-identical
_C.LOCAL_EXPOSURE.REGION = 'surface'                        # 'surface' = D2-B; 'random' = D2-A
_C.LOCAL_EXPOSURE.PROB = 0.3                                # Per-image trigger probability
_C.LOCAL_EXPOSURE.MIN_REGIONS = 1                           # Minimum perturbed regions per triggered image
_C.LOCAL_EXPOSURE.MAX_REGIONS = 2                           # Maximum perturbed regions per triggered image
_C.LOCAL_EXPOSURE.MIN_AREA = 0.02                           # Minimum valid surface area / RoI area
_C.LOCAL_EXPOSURE.SHADOW_GAIN_MIN = 0.25                    # Shadow gain g: I' = clip(g I^gamma + b, 0, 1)
_C.LOCAL_EXPOSURE.SHADOW_GAIN_MAX = 0.65
_C.LOCAL_EXPOSURE.HIGHLIGHT_GAIN_MIN = 1.4                   # Highlight gain range
_C.LOCAL_EXPOSURE.HIGHLIGHT_GAIN_MAX = 2.5
_C.LOCAL_EXPOSURE.HIGHLIGHT_BIAS_MIN = 0.05                 # Highlight bias range
_C.LOCAL_EXPOSURE.HIGHLIGHT_BIAS_MAX = 0.20
_C.LOCAL_EXPOSURE.GAMMA_MIN = 0.8                           # Exposure gamma range
_C.LOCAL_EXPOSURE.GAMMA_MAX = 1.2
_C.LOCAL_EXPOSURE.SIGMA_MIN = 3.0                           # Soft mask boundary Gaussian sigma [px]
_C.LOCAL_EXPOSURE.SIGMA_MAX = 6.0
_C.LOCAL_EXPOSURE.DIRECTION_RAMP = 0.25                     # Directional weighting inside each soft mask [0, 1)
_C.LOCAL_EXPOSURE.FIELD_SIGMA_MIN = 24.0                    # D2-A low-frequency random field sigma [px]
_C.LOCAL_EXPOSURE.FIELD_SIGMA_MAX = 64.0
_C.LOCAL_EXPOSURE.SATURATION_THRESHOLD = 0.98               # Pixel value >= threshold counts as saturated
_C.LOCAL_EXPOSURE.UNDEREXPOSURE_THRESHOLD = 0.02            # Pixel value <= threshold counts as under-exposed
_C.LOCAL_EXPOSURE.KEYPOINT_RADIUS = 8.0                     # Keypoint neighbourhood radius [crop px]
_C.LOCAL_EXPOSURE.KEYPOINT_DAMAGE_SHARE = 0.5               # Saturated/under-exposed share that marks a damaged neighbourhood
_C.LOCAL_EXPOSURE.GRADIENT_DAMAGE_RATIO = 0.5               # Gradient energy retention below this marks a damaged neighbourhood
_C.LOCAL_EXPOSURE.SURFACE_PAIR_MODE = 'off'                 # 'off' keeps H; 'mean'/'robust' expand two-surface D2 samples to 4 views
_C.LOCAL_EXPOSURE.SURFACE_PAIR_MAX_VIEWS = 32               # Max views in one GPU forward; original groups stay intact
_C.LOCAL_EXPOSURE.SURFACE_REFLECTANCE = False               # True: highlight-only directional microsurface residual; default keeps D2 bit-identical
_C.LOCAL_EXPOSURE.ALLOCATION = 'off'                        # 'off' keeps independent D2 gates; 'subset_swap' reallocates D2 inside adjacent pairs

# ------------------------------------------------------------------------------ #
# K1 weak-teacher / strong-student heatmap distillation (research only, off by default)
# ------------------------------------------------------------------------------ #
_C.DISTILL = CN()
_C.DISTILL.ENABLE = False                                   # True: frozen teacher ensemble on clean crop -> student augmented view
_C.DISTILL.LAMBDA = 0.1                                     # L_total = (L_gt + LAMBDA * L_kd) / (1 + LAMBDA)
_C.DISTILL.TEACHER_MODELS = []                              # Frozen teacher state dicts (relative to ROOT or absolute)
                                                            # K1 uses the three zznet_v1.1 seed model_final.pth.tar

# ------------------------------------------------------------------------------ #
# Geometry-aware middle-layer supervision (research only, training only, off by default)
# ------------------------------------------------------------------------------ #
# A separate branch on a transformer block's direct output (default Block 10,
# 0-based index 9) predicts 4K channels [position K, dx K, dy K, dz K] mapped
# as G_i and G_i * d_i.  The auxiliary head ('geom_dir') is registered in
# MODEL.HEAD.NAMES and trained through MODEL.HEAD.LOSS_FACTORS (0.1 in A/B).
_C.MIDDLE_SUPERVISION = CN()
_C.MIDDLE_SUPERVISION.ENABLE = False                        # False keeps the baseline path bit-identical
_C.MIDDLE_SUPERVISION.MODE = 'single'                       # 'single' = A/B/C/D fixed Block_INDEX;
                                                            # 'balanced' = MiDGeom-F batch-balanced sampling over BLOCK_INDICES;
                                                            # 'learnable_fusion' = MiDGeom-G softmax-weighted depth fusion;
                                                            # 'multi_layer_projection' = MiDGeom-H 12 independent 384->32 projections + concat;
                                                            # 'deepest_projection' = MiDGeom-I 12 independent projections of Block 12;
                                                            # 'mean_delta_projection' = MiDGeom-M mean feature + 11 adjacent-layer deltas
                                                            # through the same 12 independent projections
_C.MIDDLE_SUPERVISION.GRAD_PROJECTION = False               # MiDGeom-N training-only per-block gradient conflict projection
                                                            # (only with MODE 'multi_layer_projection'; default False
                                                            # keeps the historical backward path bit-identical)
_C.MIDDLE_SUPERVISION.BLOCK_INDEX = 9                       # 0-based ViT block index: Block 10 = 9
_C.MIDDLE_SUPERVISION.BLOCK_INDICES = []                    # Multi-depth modes: strictly increasing 0-based block indices
                                                            # (direct block outputs before the final LayerNorm); H uses
                                                            # [0..11], I uses [11] (replicated inside the auxiliary head)
_C.MIDDLE_SUPERVISION.DIRECTION_FRAME = 'camera'            # 'fixed' = object-frame unit directions (A);
                                                            # 'camera' = GT camera-frame R_object_to_camera @ u_i (B/C);
                                                            # 'viewpoint' = Q @ R_object_to_camera @ u_i, Q maps the
                                                            # target-center viewing direction to +e_z (D/E)
_C.MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION = False         # MiDGeom-Structural: position path decodes raw Z, direction
                                                            # path decodes parameter-free local self-similarity R(Z);
                                                            # only research + ENABLE True + multi_layer_projection +
                                                            # BLOCK_INDICES [0..11] + camera + gaussian_target
_C.MIDDLE_SUPERVISION.BODY_ROTATION = False                 # MiDGeom-BodyRotation: train-only camera-frame target
                                                            # R @ C @ u_i, C = +90 deg about object +Z; default False
                                                            # keeps H camera directions bit-identical
_C.MIDDLE_SUPERVISION.COARSE_AUX = False                    # MiDGeom-CoarseAux: train-only energy-matched sigma=4
                                                            # heatmap for geom_dir; main head and DARK stay sigma=2.
                                                            # Default False keeps the H path bit-identical
_C.MIDDLE_SUPERVISION.DIRECTION_LOSS = 'gaussian_target'    # 'gaussian_target' = ||V - G*d||^2 (A/B/D/E);
                                                            # 'spatially_weighted' = G^2 ||V - d||^2 (C/E);
                                                            # 'gaussian_target_global' = H gaussian_target + 0.2 *
                                                            #   scaled sample-level global direction outer product (O;
                                                            #   only camera + multi_layer_projection);
                                                            # 'edge_extended' = H camera target with body-keypoint
                                                            #   spatial support extended along adjacent structure
                                                            #   edges, energy-matched to G_i (MiDGeom-Edge; only
                                                            #   research + camera + multi_layer_projection + 12 layers);
                                                            # 'pair_geometry' = 28-channel pair-position + pair-direction
                                                            #   + attachment geometry (MiDGeom-PairGeometry /
                                                            #   Pair-PairGeometry; only research + camera +
                                                            #   multi_layer_projection + 12 layers)

# ------------------------------------------------------------------------------ #
# MiDGeom-CADFeedback: backbone-internal CAD geometry feedback (research only)
# ------------------------------------------------------------------------------ #
# A single coarse readout after Block 8 (index 7) predicts continuous keypoint
# token coordinates and a bounded relative-depth direction.  A fixed FP64 CAD
# leave-one-out matrix yields perspective-corrected coordinates; the Gaussian
# discrepancy is injected into the patch tokens through a zero-initialised 1x1
# convolution before Block 9.  Training adds 0.1 * L_read to L_main + 0.1 * L_geo.
_C.CAD_FEEDBACK = CN()
_C.CAD_FEEDBACK.ENABLE = False                             # False keeps the baseline/H path unchanged
_C.CAD_FEEDBACK.DECOUPLE_READOUT = False                   # True: L_read reads R(F8.detach()); feedback path unchanged
_C.CAD_FEEDBACK.READOUT = 'fc'                             # 'fc' = original Linear q readout; 'voting' = 2D spatial voting from Z
_C.CAD_FEEDBACK.READOUT_GRAD_SCALE = 1.0                   # Direct L_read->F8 gradient scale lambda in [0, 1]; 1.0 = original CADFeedback, 0.5 = MiDGeom-CADPartial; non-default requires ENABLE, READOUT 'fc' and DECOUPLE_READOUT False

# ------------------------------------------------------------------------------ #
# MiDGeom-CADReadout: independent training-only Block 8 CAD readout head (research only)
# ------------------------------------------------------------------------------ #
# Reuses CADFeedback's Block 8 coarse readout as a training-only auxiliary head:
# raw CLS-free F8 [B,384,28,28] -> LayerNorm2d -> 1x1 Conv 384->32 -> GELU ->
# AvgPool2d(4,4) -> Linear(1568,25), predicting continuous keypoint token
# coordinates q and bounded relative-depth direction g.  No reconstruction,
# discrepancy map or feedback injection; Blocks 9-12 inputs are unchanged.
# Training adds 0.1 * L_read to L_main + 0.1 * L_geo; inference strips it.
_C.CAD_READOUT = CN()
_C.CAD_READOUT.ENABLE = False                              # False keeps the baseline/H/CADFeedback paths unchanged

# ------------------------------------------------------------------------------ #
# MiDGeom-CrossMatch: training-only cross-view keypoint retrieval KL (research)
# ------------------------------------------------------------------------------ #
# Keeps MiDGeom-H unchanged and adds one parameter-free loss on the main
# heatmap decoder feature (after the second GELU).  For each source image a in
# the batch, its partner b is the valid other sample with the largest cosine
# between object-frame camera viewing directions v = normalize(-M t), where
# M = rotationmatrix and object-to-camera R = M^T.  The same-index keypoint
# feature at the source's continuous GT coordinate is matched against all
# target feature positions; KL(T_b || P_a->b) uses the normalized original GT
# Gaussian target of b.  L_total = L_main + 0.1 * L_geo + WEIGHT * L_match.
_C.CROSS_MATCH = CN()
_C.CROSS_MATCH.ENABLE = False                              # False keeps the baseline/H path bit-identical
_C.CROSS_MATCH.TEMPERATURE = 0.07                          # Softmax temperature; finite and positive
_C.CROSS_MATCH.WEIGHT = 0.03                               # L_match weight; finite and positive

# ------------------------------------------------------------------------------ #
# MiDGeom-RotationCompetition: image-conditioned orientation discrimination and
# main heatmap-head channel modulation (research only, off by default)
# ------------------------------------------------------------------------------ #
# The main head reads the globally pooled final backbone feature x [B,384] and
# maps it to a bounded 3x3 orientation preference A.  A zero-initialised gate
# maps A to 128 multiplicative channel gains before the final 1x1 heatmap Conv;
# there is no spatial offset and no second heatmap.  In training A scores 24
# fixed SO(3) candidate poses against R = rotationmatrix.T with a fixed
# identity-class label; L_total = L_main + 0.1 * L_geo + WEIGHT * L_comp.
# Requires the MiDGeom-H layout and original MSE.  Mutually exclusive with
# CrossMatch (CROSS_MATCH.ENABLE); both default off.
_C.ROTATION_COMPETITION = CN()
_C.ROTATION_COMPETITION.ENABLE = False                     # False keeps the baseline/H path bit-identical
_C.ROTATION_COMPETITION.TEMPERATURE = 0.15                 # Candidate logit temperature tau; finite and positive
_C.ROTATION_COMPETITION.WEIGHT = 0.05                      # L_comp weight; finite and positive

# ------------------------------------------------------------------------------ #
# Dense P surface-fragment front end (MODE=dense only, separate from MiDGeom)
# ------------------------------------------------------------------------------ #
# Fixed mesh -> deterministic anchors/radii asset, dense training labels and
# the explicit dense_pnp solver extension.  None of these keys alters the
# baseline / research heatmap paths; MESH is resolved relative to
# DATASET.ROOT at runtime without mutating the config.
_C.DENSE = CN()
_C.DENSE.MESH = 'mask_sets/part-level_mask/neus_meshes/mesh20000.obj'  # verified NeuS mesh; do not use legacy CADMODEL
_C.DENSE.MESH_SHA256 = '8d4b46c77bdd5b5cfa7964ff7500deb016a0c97371c0505813e0e4ff07f839ab'
_C.DENSE.NUM_ANCHORS = 64                                   # F fragments / anchors
_C.DENSE.SAMPLE_POINTS = 65536                              # area-weighted surface samples for asset build
_C.DENSE.ASSET_SEED = 20261222                              # fixed sampling seed (shared by train/inference)
_C.DENSE.MIN_RADIUS = 1.0e-3                                # positive lower bound on r_f [m]
_C.DENSE.HEAD_CHANNELS = 128                                # two-step upsampling width (ViTPose-style)
_C.DENSE.LOSS_BETA = 1.0                                    # SmoothL1 beta for local xyz offsets
_C.DENSE.FG_THRESHOLD = 0.5                                 # candidate foreground probability threshold
_C.DENSE.MAX_CANDIDATES = 1024                              # max distinct grid pixels entering PnP
_C.DENSE.TOPK = 2                                           # reserve top-k interface; solver uses rank-0 only
_C.DENSE.RANSAC_ITERS = 256                                 # solvePnPRansac iterations
_C.DENSE.RANSAC_CONFIDENCE = 0.99
_C.DENSE.REPROJ_PX = 4.0                                    # reprojection threshold in 448 crop pixels
_C.DENSE.MIN_CORRESPONDENCES = 6                            # minimum unique candidates
_C.DENSE.MIN_INLIERS = 6                                    # minimum RANSAC inliers
_C.DENSE.LM_MAX_ITERS = 10                                  # single LM refinement budget

# ------------------------------------------------------------------------------ #
# Testing-related parameters
# ------------------------------------------------------------------------------ #
_C.TEST = CN()
_C.TEST.MODEL_FILE = ''                                     # Location of model weights (.pth.tar) w.r.t. OUTPUT_DIR
                                                            # If not provided: model_final.pth.tar for zznet-S
                                                            #       (vitpose_vits16), model_best.pth.tar otherwise
_C.TEST.ENSEMBLE_MODELS = []                                # 多 session 热图集成（论文 †）：权重列表；非空时忽略 MODEL_FILE
_C.TEST.ENSEMBLE_DIAGNOSTIC = False                         # 仅诊断：为 zznet-S 放行热图集成。要求 EXP_NAME 含
                                                            # '_ensdiag'、POSE_PROTOCOL=spnv3 且其余仍是单模型口径；
                                                            # 结果写入同名诊断目录，不进 report 的上报口径
_C.TEST.IMAGES_PER_GPU = 1                                  # Batch size (only 1 is supported)
_C.TEST.HEAD = ['heatmap']                                  # Which prediction heads to evaluate?
_C.TEST.HEATMAP_THRESHOLD = 0.5                             # Keypoints detection threshold
_C.TEST.PNP_RANSAC = False                                  # Robust PnP (RANSAC); False = official SPNv2 protocol (plain EPnP)
_C.TEST.POSE_PROTOCOL = 'spnv2'                             # 'spnv2': 阈值筛点 + z/FOV 拒识（旧口径）
                                                            # 'spnv3': 论文口径（全热图峰值 + Huang UDP + EPnP，不拒识）
_C.TEST.BBOX_THRESHOLD    = 0.5                             # Legacy bbox threshold, unused after the cleanup
_C.TEST.TEST_CSV = 'lightbox/splits/lightbox.csv'           # CSV file to containing images to test on
_C.TEST.PAIR_DIAGNOSTIC = False                             # Offline diagnostic only: also save fixed/swap body-pair costs from existing crop refined/gt; R enables it automatically; never changes prediction or solve

# - Thresholds for SPEED metric (SPEED+ lightbox, sunlamp)
_C.TEST.SPEED_THRESHOLD_Q = 0.169    # [deg]
_C.TEST.SPEED_THRESHOLD_T = 2.173e-3 # [m/m]

# - Inference cost report (Params / FLOPs / latency). Off by default so the strict
#   baseline evaluation path and its timing are untouched. A method-line run turns
#   it on and reports the numbers; cost is measured at batch 1, one forward pass.
_C.TEST.REPORT_COST = False
_C.TEST.COST_WARMUP = 20             # warm-up frames before timing
_C.TEST.COST_ITERS  = 500            # timed frames per repeat (instruction §6)
_C.TEST.COST_REPEATS = 3

# - In-training probe on a target-domain subset (monitoring only; never stops training)
_C.TEST.PROBE_ENABLE = True
_C.TEST.PROBE_CSV = 'sunlamp/labels/sunlamp_probe400.csv'   # w.r.t. DATASET.ROOT/DATANAME
_C.TEST.PROBE_FREQ = 4                                      # run every N epochs
_C.TEST.PROBE_MIN_FREE_MB = 1024                            # skip probe if GPU free memory is below this

# ------------------------------------------------------------------------------ #
# Legacy ODR parameters (the adapter was removed on 2026-12-13)
# ------------------------------------------------------------------------------ #
_C.ODR = CN()
_C.ODR.MIN_ENTROPY       = False                            # Legacy, no-op
_C.ODR.NUM_TRAIN_SAMPLES = 1024                             # Legacy, no-op
_C.ODR.IMAGES_PER_BATCH  = 4                                # Legacy, no-op

# ------------------------------------------------------------------------------ #
# Model-related parameters
# ------------------------------------------------------------------------------ #
_C.MODEL = CN()
_C.MODEL.PRETRAIN_FILE     = None                           # Path to pre-trained model to load
_C.MODEL.PRETRAIN_STRICT   = True                           # 是否严格匹配 PRETRAIN_FILE 的 state_dict
_C.MODEL.PRETRAIN_HEAD_NAMES = None                         # 源权重的头顺序，用于按名字重排 heads.<i>
_C.MODEL.EFFICIENTDET_PHI  = 0                              # Legacy, no-op
_C.MODEL.FIND_UNUSED_PARAM = False                          # See find_unused_parameters argument of
                                                            # torch.nn.parallel.DistributedDataParallel

# - Normalization layers (legacy, no-op on the ViT path)
_C.MODEL.USE_GROUPNORM_BACKBONE = False                     # Legacy, no-op
_C.MODEL.USE_GROUPNORM_HEADS    = False                     # Legacy, no-op
_C.MODEL.GROUPNORM_SIZE = 16                                # Legacy, no-op

# - Backbone
_C.MODEL.BACKBONE = CN()
_C.MODEL.BACKBONE.NAME = 'vitpose_vits16'                   # 'vitpose_vits16' (main) / 'vitpose_vitb16' (history);
                                                            # research may also use 'vitpose_vit' with any timm ViT.
_C.MODEL.BACKBONE.PRETRAINED = None                         # Local checkpoint (.pth/.safetensors) or timm tag
_C.MODEL.BACKBONE.USE_OUTPUT_LN = True                      # Legacy, no-op
_C.MODEL.BACKBONE.VIT_BACKEND = 'timm'                      # ViTPose: 'timm' or 'torchvision'
_C.MODEL.BACKBONE.VIT_MODEL_NAME = 'deit3_small_patch16_224' # timm architecture name
_C.MODEL.BACKBONE.POS_EMBED_ANTIALIAS = True                # timm bicubic 14x14 -> 28x28 antialias.
                                                            # False is the DeiT resize without antialias.
_C.MODEL.BACKBONE.OUT_INDICES = []                          # Research only: 0-based block indices whose
                                                            # outputs follow the final feature map in the
                                                            # backbone return list (strictly increasing).
_C.MODEL.BACKBONE.EXTRA = CN(new_allowed=True)              # Legacy, unused after the cleanup

# - Neck between backbone and heads (research only; baseline is 'none')
_C.MODEL.NECK = CN()
_C.MODEL.NECK.NAME = 'none'                                 # 'none' / 'conv' or a registered neck
_C.MODEL.NECK.CHANNELS = 128                                # ConvNeck output width

# - Heads
_C.MODEL.HEAD = CN()
_C.MODEL.HEAD.NAMES = ['heatmap']                           # Prediction heads to BUILD
_C.MODEL.HEAD.LOSS_HEADS = ['heatmap']                      # Prediction heads to TRAIN and compute loss
_C.MODEL.HEAD.LOSS_FACTORS = [1.0]                          # Scaling factors for losses from each prediction heads
_C.MODEL.HEAD.LOSS_NUMS = [2]                               # Number of loss items per each prediction head
_C.MODEL.HEAD.HEATMAP_ARCH = 'vitpose'                      # Only 'vitpose' after the 2026-12-13 cleanup
_C.MODEL.HEAD.HEATMAP_FUSE = 'none'                         # Research heatmap-head variant: 'none' (frozen
                                                            # ViTPose head), 'mdfuse' (N2 multi-depth residual),
                                                            # 'msfuse' (N3 multi-scale pyramid, v1.5) or
                                                            # 'msfuse2' (N3 revised deep-main path, v1.6).
_C.MODEL.HEAD.HEATMAP_LOSS = 'mse'                          # Heatmap loss registry name (research: any registered loss)
_C.MODEL.HEAD.Q_MARGIN = 0.20                               # Joint-Q interval margin m [linear heatmap units]; mse_joint_q only
_C.MODEL.HEAD.Q_RADIUS_SIGMA = 3.0                          # Joint-Q far-competition radius in sigma; radius = Q_RADIUS_SIGMA * SIGMA
_C.MODEL.HEAD.Q_WEIGHT = 1.0                                # Joint-Q loss weight; 0 = original MSE fallback (no extra term)
_C.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT = 1.0                  # Research: relative MSE weight for attachment keypoints 8-10; mean-preserving, 1.0 = baseline
_C.MODEL.HEAD.DETAIL_ENABLE = False                         # MiDGeom-Detail: RGB detail residual branch before the final 1x1 heatmap Conv;
                                                            # research only with the original H layout; False keeps the frozen head
_C.MODEL.HEAD.R_ENABLE = False                              # Research only: approximate-symmetric pair R head (shared S[4] + assignment D0[4] + A[3]); False keeps the original ViTPose head path
_C.MODEL.HEAD.R_PAIR_WEIGHT = 0.10                          # R: weight of shared-position L_pair; finite and nonnegative
_C.MODEL.HEAD.R_ASSIGN_WEIGHT = 0.25                        # R: weight of soft-label identity L_assign; finite and nonnegative
_C.MODEL.HEAD.R_CONTEXT_DIM = 32                            # R: per-pair context width (first version fixed to 32; 4*32=128)
_C.MODEL.HEAD.R_WITH_MIDGEOM_H = False                      # Pair-T / Pair-PairGeometry: allow original Pair-R + MiDGeom auxiliary; False keeps R isolated from middle supervision
_C.MODEL.HEAD.R_DYNAMIC_POSITION = False                    # Pair-S: context-conditioned shared position S = S0 + delta_S; requires R_ENABLE; False keeps original R
_C.MODEL.HEAD.R_DIRECTION_ENABLE = False                    # Pair-Direction: supervise original Pair-R identity vectors U with camera-frame pair directions; False keeps original R
_C.MODEL.HEAD.R_TRANSPORT_ENABLE = False                    # Pair-Transport: unordered-pair midpoint distribution + bidirectional evidence transport on shared S0; requires R_ENABLE; False keeps original R
_C.MODEL.HEAD.R_TRANSPORT_WEIGHT = 0.25                     # Pair-Transport: alpha in delta_S = relu(alpha*M - relu(S0)); finite nonnegative
_C.MODEL.HEAD.R_MIDPOINT_WEIGHT = 0.10                      # Pair-Transport: weight of midpoint KL loss L_mid; finite nonnegative
_C.MODEL.HEAD.R_MIDPOINT_SIGMA = 1.0                        # Pair-Transport / Pair-Midpoint: sigma_q of Gaussian C_gt over the 223x223 q grid; finite positive
_C.MODEL.HEAD.R_MIDPOINT_ONLY = False                       # Pair-Midpoint: training-only unordered pair midpoint KL head reading original Pair-R F_map; requires R_ENABLE; no transport at train or inference
_C.MODEL.HEAD.R_COMPLEMENT_ENABLE = False                   # Pair-Complement: carry source endpoint identity with transported evidence and reassign only new positive gain; requires R_ENABLE+R_TRANSPORT_ENABLE; False keeps original Pair-Transport
_C.MODEL.HEAD.R_MIDPOINT_ONLY = False                       # Pair-Midpoint: training-only unordered pair midpoint KL head on Pair-R decoded F_map (no inference change); requires R_ENABLE; False keeps original Pair-R
_C.MODEL.HEAD.PAIR_VARIANT = 'none'                         # Pair series identity predictor: 'none' (historical path), 'split' (independent identity decoder) or 'affine' (affine assignment); research only
_C.MODEL.HEAD.PAIR_RESIDUAL = False                         # MiDGeom-PairResidual: keep H independent 11-channel heatmaps and add context-conditioned pairwise residual correction; False keeps the original ViTPose head
_C.MODEL.HEAD.ROTATION_PROJECTION_ENABLE = False            # MiDGeom-RotationProjection: add GT-Jacobian rotation residual term on the main heatmap loss; False keeps original MSE
_C.MODEL.HEAD.ROTATION_PROJECTION_WEIGHT = 1.0              # Rotation-projection loss weight; finite and nonnegative; unused when the switch is False
_C.MODEL.HEAD.VITPOSE_ACT = 'gelu'                          # ViTPose head activation: 'relu' or 'gelu'
_C.MODEL.HEAD.VITPOSE_DECONV_KERNEL = 4                     # transposed-conv kernel: 2 (pad 0) or 4 (pad 1)
                                                            # 4 matches the paper's 22.7M parameter count
_C.MODEL.HEAD.VITPOSE_DECONV_BIAS = False                   # ConvTranspose2d bias, before LayerNorm.
                                                            # False matches the ViTPose head.
_C.MODEL.HEAD.VITPOSE_INIT = 'torch'                        # 'torch' or 'vitpose' (normal std=0.001)
_C.MODEL.HEAD.AUX_CHANNELS = 128                            # Research auxiliary-head width
_C.MODEL.HEAD.AUX_CLASSES = 1                               # Research auxiliary-head output channels
_C.MODEL.HEAD.EFFICIENTPOSE_LOSS_FACTOR = None              # Legacy, no-op
_C.MODEL.HEAD.ANCHOR_SCALE = None                           # Legacy, no-op
_C.MODEL.HEAD.ANCHOR_RATIO = None                           # Legacy, no-op
_C.MODEL.HEAD.POSE_REGRESSION_LOSS = 'transformation'       # Legacy, no-op


# Snapshot of the shipped defaults, captured at import before any run mutates
# the shared config.  `tools/zznet_s.py` uses it to accept a training record
# written before a key existed (the missing key takes its shipped default).
DEFAULT_CONFIG_TEXT = str(_C)


def _reject_retired_arms(cfg):
    """Fail closed on method arms removed from the zznet_v2.2 tree."""
    retired = []
    rh = cfg.MODEL.HEAD
    if cfg.CONSISTENCY.ENABLE:
        retired.append('CONSISTENCY.ENABLE')
    if cfg.DISTILL.ENABLE:
        retired.append('DISTILL.ENABLE')
    if str(rh.HEATMAP_FUSE) != 'none':
        retired.append('HEATMAP_FUSE')
    if str(rh.HEATMAP_LOSS) not in ('mse',):
        retired.append(f'HEATMAP_LOSS={rh.HEATMAP_LOSS}')
    for key in (
            'R_ENABLE', 'PAIR_RESIDUAL', 'DETAIL_ENABLE',
            'ROTATION_PROJECTION_ENABLE', 'R_DIRECTION_ENABLE',
            'R_TRANSPORT_ENABLE', 'R_MIDPOINT_ONLY', 'R_COMPLEMENT_ENABLE',
            'R_DYNAMIC_POSITION', 'R_WITH_MIDGEOM_H'):
        if bool(getattr(rh, key, False)):
            retired.append(key)
    if str(getattr(rh, 'PAIR_VARIANT', 'none')) != 'none':
        retired.append('PAIR_VARIANT')
    if float(getattr(rh, 'ATTACHMENT_LOSS_WEIGHT', 1.0)) != 1.0:
        retired.append('ATTACHMENT_LOSS_WEIGHT')
    if bool(getattr(cfg.MIDDLE_SUPERVISION, 'GRAD_PROJECTION', False)):
        retired.append('GRAD_PROJECTION')
    if bool(getattr(cfg.MIDDLE_SUPERVISION, 'STRUCTURAL_DIRECTION', False)):
        retired.append('STRUCTURAL_DIRECTION')
    if str(getattr(cfg.MIDDLE_SUPERVISION, 'MODE', 'single')) not in (
            'single', 'multi_layer_projection'):
        retired.append('MIDDLE_SUPERVISION.MODE')
    if str(getattr(cfg.MIDDLE_SUPERVISION, 'DIRECTION_LOSS', 'gaussian_target')) != 'gaussian_target':
        retired.append('DIRECTION_LOSS')
    if str(getattr(cfg.MIDDLE_SUPERVISION, 'DIRECTION_FRAME', 'camera')) not in (
            'fixed', 'camera'):
        retired.append('DIRECTION_FRAME')
    if bool(getattr(getattr(cfg, 'CAD_FEEDBACK', None), 'ENABLE', False)):
        retired.append('CAD_FEEDBACK')
    if bool(getattr(getattr(cfg, 'CAD_READOUT', None), 'ENABLE', False)):
        retired.append('CAD_READOUT')
    if bool(getattr(getattr(cfg, 'CROSS_MATCH', None), 'ENABLE', False)):
        retired.append('CROSS_MATCH')
    if bool(getattr(getattr(cfg, 'ROTATION_COMPETITION', None), 'ENABLE', False)):
        retired.append('ROTATION_COMPETITION')
    if bool(getattr(getattr(cfg.AUGMENT, 'FOURIER_MIX', None), 'ENABLE', False)):
        retired.append('FOURIER_MIX')
    if bool(getattr(cfg.AUGMENT, 'RANDCONV_ZERO_MOMENT', False)):
        retired.append('RANDCONV_ZERO_MOMENT')
    if retired:
        raise ValueError(
            'retired method arm is not in the zznet_v2.2 tree: '
            + ', '.join(retired)
            + '; records remain under experiments/ and docs/zznet-knowledge/')


def _finite_number(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError('{} must be a finite number'.format(name))
    if not math.isfinite(number):
        raise ValueError('{} must be a finite number'.format(name))
    return number


def _check_backbone_lr(cfg):
    mode = str(cfg.TRAIN.BACKBONE_LR_MODE)
    if mode not in ('off', 'layer_decay', 'uniform'):
        raise ValueError(
            "TRAIN.BACKBONE_LR_MODE must be 'off', 'layer_decay' or 'uniform'")
    decay = _finite_number(cfg.TRAIN.LAYER_DECAY, 'TRAIN.LAYER_DECAY')
    scale = _finite_number(cfg.TRAIN.BACKBONE_LR_SCALE, 'TRAIN.BACKBONE_LR_SCALE')
    if not 0.0 < decay <= 1.0:
        raise ValueError('TRAIN.LAYER_DECAY must be in (0, 1]')
    if scale <= 0.0:
        raise ValueError('TRAIN.BACKBONE_LR_SCALE must be positive')
    if mode == 'off':
        if decay != 0.90 or scale != 1.0:
            raise ValueError(
                'TRAIN.BACKBONE_LR_MODE off keeps LAYER_DECAY 0.90 and '
                'BACKBONE_LR_SCALE 1.0')
        return
    if cfg.MODE != 'research':
        raise ValueError(
            'TRAIN.BACKBONE_LR_MODE layer_decay/uniform requires MODE research')
    if cfg.TRAIN.FREEZE_BACKBONE:
        raise ValueError(
            'TRAIN.BACKBONE_LR_MODE layer_decay/uniform cannot freeze the backbone')
    if mode == 'layer_decay' and scale != 1.0:
        raise ValueError(
            'TRAIN.BACKBONE_LR_MODE layer_decay keeps BACKBONE_LR_SCALE 1.0')
    if mode == 'uniform':
        expected = sum(decay ** i for i in range(12)) / 12.0
        if abs(scale - expected) > 1e-15:
            raise ValueError(
                'TRAIN.BACKBONE_LR_SCALE must equal the 12-block layer-decay '
                'mean {:.16f} for LAYER_DECAY {}'.format(expected, decay))


def update_config(cfg, args):
    cfg.defrost()
    cfg.merge_from_file(args.cfg)
    cfg.merge_from_list(args.opts)

    # ------------------------------------------------------------------ #
    # Run mode.  Model-design permission is decided here; the evaluation
    # protocol below is the same in both modes.
    # ------------------------------------------------------------------ #
    if cfg.MODE not in ('baseline', 'research'):
        raise ValueError("MODE must be 'baseline' or 'research'")
    _reject_retired_arms(cfg)

    # The 2026-12-13 cleanup leaves a single ViT + heatmap path.  Research may
    # choose the generic 'vitpose_vit' entry, or any backbone registered in
    # nets.backbones (the factory is the authority on what can be built).
    if cfg.MODE == 'baseline' and 'vitpose' not in cfg.MODEL.BACKBONE.NAME:
        raise AssertionError(
            "Only the vitpose backbone family is supported in MODE=baseline; the "
            "EfficientDet / ConvNeXt / BiFPN backbones were removed.")

    # Full paths to auxiliary files
    cfg.DATASET.CAMERA    = join(cfg.DATASET.ROOT, cfg.DATASET.DATANAME, cfg.DATASET.CAMERA)
    cfg.DATASET.KEYPOINTS = join(cfg.DATASET.ROOT, cfg.DATASET.KEYPOINTS)
    cfg.DATASET.CADMODEL  = join(cfg.DATASET.ROOT, cfg.DATASET.CADMODEL)

    # DeepAugment CAE weights are relative to the project root by default
    deepaug_path = cfg.AUGMENT.DEEPAUGMENT.WEIGHTS
    if deepaug_path and not Path(deepaug_path).is_absolute():
        cfg.AUGMENT.DEEPAUGMENT.WEIGHTS = join(cfg.ROOT, deepaug_path)

    if not 0.0 < float(cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_PROB) <= 1.0:
        raise ValueError(
            'AUGMENT.DEEPAUGMENT.RESAMPLE_PROB must be in (0, 1]')
    if str(cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE).lower() not in ('image', 'batch'):
        raise ValueError(
            "AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE must be 'image' or 'batch'")

    # Assert types
    roi = cfg.DATASET.ROI
    for name, value in (
        ('KEEP_KEYPOINTS', roi.KEEP_KEYPOINTS),
        ('DEFAULT_FLARE', cfg.AUGMENT.DEFAULT_FLARE),
        ('SKIP_GLOBAL_FLIP', cfg.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP),
        ('SHIFT_ONLY', cfg.AUGMENT.DEEPAUGMENT.SHIFT_ONLY),
    ):
        if not isinstance(value, bool):
            raise ValueError(f'{name} must be boolean')
    if roi.KEEP_KEYPOINTS and not (roi.ENABLE and roi.CROP_MODE == 'warp'
                                   and 1 <= roi.K_MIN <= roi.K_MAX and roi.CENTER_JITTER > 0):
        raise ValueError('KEEP_KEYPOINTS requires warp RoI, jitter and K_MAX >= K_MIN >= 1')
    if cfg.AUGMENT.DEFAULT_FLARE and not cfg.AUGMENT.RANDAUGMENT:
        raise ValueError('DEFAULT_FLARE requires RANDAUGMENT')
    if cfg.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP and not cfg.AUGMENT.DEEPAUGMENT.ENABLE:
        raise ValueError('SKIP_GLOBAL_FLIP requires DEEPAUGMENT')
    if cfg.AUGMENT.DEEPAUGMENT.SHIFT_ONLY and not cfg.AUGMENT.DEEPAUGMENT.ENABLE:
        raise ValueError('SHIFT_ONLY requires DEEPAUGMENT')
    if not 0 <= cfg.TRAIN.CLIP_GRAD_NORM < float('inf'):
        raise ValueError('CLIP_GRAD_NORM must be finite and nonnegative')
    if cfg.TEST.POSE_PROTOCOL not in ('spnv2', 'spnv3', 'dense_pnp'):
        raise ValueError('Unknown TEST.POSE_PROTOCOL')
    if cfg.TEST.POSE_PROTOCOL == 'dense_pnp' and cfg.MODE != 'dense':
        raise ValueError("TEST.POSE_PROTOCOL 'dense_pnp' requires MODE=dense")
    if cfg.TEST.POSE_PROTOCOL == 'spnv3':
        if not (cfg.DATASET.UDP and roi.ENABLE and roi.VAL_K == 1.2
                and cfg.TEST.HEAD == ['heatmap'] and cfg.DATASET.NUM_KEYPOINTS == 11):
            raise ValueError('spnv3 requires UDP, 11 keypoints, heatmap only and RoI x1.2')
        if list(cfg.DATASET.INPUT_SIZE) != [448, 448]:
            raise ValueError('spnv3 requires the 448x448 input')
        if (cfg.TEST.SPEED_THRESHOLD_Q, cfg.TEST.SPEED_THRESHOLD_T) != (0.169, 0.002173):
            raise ValueError('spnv3 requires the SPEED+ HIL thresholds from Eq. 4')
        if cfg.DATASET.SIGMA <= 0:
            raise ValueError('Heatmap sigma must be positive')
    if not isinstance(cfg.DATASET.OUTPUT_SIZE, (list, tuple)):
        cfg.DATASET.OUTPUT_SIZE = [cfg.DATASET.OUTPUT_SIZE]
    for key in ('NAMES', 'LOSS_HEADS', 'LOSS_FACTORS', 'LOSS_NUMS'):
        value = getattr(cfg.MODEL.HEAD, key)
        if isinstance(value, (list, tuple)):
            setattr(cfg.MODEL.HEAD, key, list(value))
        else:
            setattr(cfg.MODEL.HEAD, key, [value])

    if cfg.DATASET.ROI.BOX_SOURCE != 'keypoints':
        raise ValueError(
            "DATASET.ROI.BOX_SOURCE must be 'keypoints' (official GT bbox = "
            "11-keypoint min/max); the mask / annotation-box RoI has been removed")
    if not isinstance(cfg.DATASET.ROI.REFLECT_KEYPOINTS, bool):
        raise ValueError('DATASET.ROI.REFLECT_KEYPOINTS must be True or False')
    if str(cfg.DATASET.ROI.CROP_BORDER) not in ('reflect101', 'constant'):
        raise ValueError(
            "DATASET.ROI.CROP_BORDER must be 'reflect101' or 'constant'")
    if str(cfg.DATASET.ROI.CROP_MODE) not in ('warp', 'krn'):
        raise ValueError("DATASET.ROI.CROP_MODE must be 'warp' or 'krn'")
    if str(cfg.DATASET.ROI.CROP_MODE) == 'krn' and cfg.DATASET.ROI.REFLECT_KEYPOINTS:
        raise ValueError(
            "DATASET.ROI.CROP_MODE 'krn' keeps out-of-frame axes outside "
            "[0, 1]; set DATASET.ROI.REFLECT_KEYPOINTS False")

    if float(cfg.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT) <= 0:
        raise ValueError('MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT must be positive')

    rh = cfg.MODEL.HEAD
    if not isinstance(rh.R_ENABLE, bool):
        raise ValueError('MODEL.HEAD.R_ENABLE must be boolean')
    if not isinstance(rh.R_WITH_MIDGEOM_H, bool):
        raise ValueError('MODEL.HEAD.R_WITH_MIDGEOM_H must be boolean')
    if not isinstance(rh.R_DYNAMIC_POSITION, bool):
        raise ValueError('MODEL.HEAD.R_DYNAMIC_POSITION must be boolean')
    if not isinstance(getattr(rh, 'R_DIRECTION_ENABLE', False), bool):
        raise ValueError('MODEL.HEAD.R_DIRECTION_ENABLE must be boolean')
    if not isinstance(getattr(rh, 'R_TRANSPORT_ENABLE', False), bool):
        raise ValueError('MODEL.HEAD.R_TRANSPORT_ENABLE must be boolean')
    if not isinstance(getattr(rh, 'R_COMPLEMENT_ENABLE', False), bool):
        raise ValueError('MODEL.HEAD.R_COMPLEMENT_ENABLE must be boolean')
    if not isinstance(getattr(rh, 'R_MIDPOINT_ONLY', False), bool):
        raise ValueError('MODEL.HEAD.R_MIDPOINT_ONLY must be boolean')
    for key in ('R_TRANSPORT_WEIGHT', 'R_MIDPOINT_WEIGHT'):
        value = getattr(rh, key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(
                f'MODEL.HEAD.{key} must be a finite nonnegative number')
    midpoint_sigma = getattr(rh, 'R_MIDPOINT_SIGMA', 1.0)
    if isinstance(midpoint_sigma, bool) \
            or not isinstance(midpoint_sigma, (int, float)) \
            or not math.isfinite(float(midpoint_sigma)) \
            or float(midpoint_sigma) <= 0.0:
        raise ValueError(
            'MODEL.HEAD.R_MIDPOINT_SIGMA must be a finite positive number')
    if not isinstance(getattr(rh, 'ROTATION_PROJECTION_ENABLE', False), bool):
        raise ValueError('MODEL.HEAD.ROTATION_PROJECTION_ENABLE must be boolean')
    if not isinstance(getattr(rh, 'DETAIL_ENABLE', False), bool):
        raise ValueError('MODEL.HEAD.DETAIL_ENABLE must be boolean')
    rot_weight = getattr(rh, 'ROTATION_PROJECTION_WEIGHT', 1.0)
    if isinstance(rot_weight, bool) or not isinstance(rot_weight, (int, float)) \
            or not math.isfinite(float(rot_weight)) or float(rot_weight) < 0.0:
        raise ValueError(
            'MODEL.HEAD.ROTATION_PROJECTION_WEIGHT must be a finite '
            'nonnegative number')
    if not isinstance(getattr(rh, 'PAIR_RESIDUAL', False), bool):
        raise ValueError('MODEL.HEAD.PAIR_RESIDUAL must be boolean')
    if not isinstance(cfg.TEST.PAIR_DIAGNOSTIC, bool):
        raise ValueError('TEST.PAIR_DIAGNOSTIC must be boolean')
    for key in ('R_PAIR_WEIGHT', 'R_ASSIGN_WEIGHT'):
        value = getattr(rh, key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(
                f'MODEL.HEAD.{key} must be a finite nonnegative number')
    if isinstance(rh.R_CONTEXT_DIM, bool) or not isinstance(rh.R_CONTEXT_DIM, int):
        raise ValueError('MODEL.HEAD.R_CONTEXT_DIM must be the fixed integer 32')
    if int(rh.R_CONTEXT_DIM) != 32:
        raise ValueError('MODEL.HEAD.R_CONTEXT_DIM is fixed to 32 for the first R version')
    if rh.R_WITH_MIDGEOM_H and not rh.R_ENABLE:
        raise ValueError(
            'MODEL.HEAD.R_WITH_MIDGEOM_H requires MODEL.HEAD.R_ENABLE True')
    if rh.R_DYNAMIC_POSITION and not rh.R_ENABLE:
        raise ValueError(
            'MODEL.HEAD.R_DYNAMIC_POSITION requires MODEL.HEAD.R_ENABLE True')
    if rh.R_DYNAMIC_POSITION and rh.R_WITH_MIDGEOM_H:
        raise ValueError(
            'MODEL.HEAD.R_DYNAMIC_POSITION (Pair-S) cannot be stacked with '
            'MODEL.HEAD.R_WITH_MIDGEOM_H (Pair-T)')
    if bool(getattr(rh, 'R_DIRECTION_ENABLE', False)) and not rh.R_ENABLE:
        raise ValueError(
            'MODEL.HEAD.R_DIRECTION_ENABLE requires MODEL.HEAD.R_ENABLE True')
    if bool(getattr(rh, 'R_DIRECTION_ENABLE', False)) and rh.R_WITH_MIDGEOM_H:
        raise ValueError(
            'MODEL.HEAD.R_DIRECTION_ENABLE (Pair-Direction) cannot be stacked '
            'with MODEL.HEAD.R_WITH_MIDGEOM_H (Pair-T)')
    if bool(getattr(rh, 'R_DIRECTION_ENABLE', False)) and rh.R_DYNAMIC_POSITION:
        raise ValueError(
            'MODEL.HEAD.R_DIRECTION_ENABLE (Pair-Direction) cannot be stacked '
            'with MODEL.HEAD.R_DYNAMIC_POSITION (Pair-S)')
    transport = bool(getattr(rh, 'R_TRANSPORT_ENABLE', False))
    if transport and not rh.R_ENABLE:
        raise ValueError(
            'MODEL.HEAD.R_TRANSPORT_ENABLE requires MODEL.HEAD.R_ENABLE True')
    complement = bool(getattr(rh, 'R_COMPLEMENT_ENABLE', False))
    if complement and not rh.R_ENABLE:
        raise ValueError(
            'MODEL.HEAD.R_COMPLEMENT_ENABLE requires MODEL.HEAD.R_ENABLE True')
    if complement and not transport:
        raise ValueError(
            'MODEL.HEAD.R_COMPLEMENT_ENABLE requires '
            'MODEL.HEAD.R_TRANSPORT_ENABLE True')
    midpoint_only = bool(getattr(rh, 'R_MIDPOINT_ONLY', False))
    if midpoint_only and not rh.R_ENABLE:
        raise ValueError(
            'MODEL.HEAD.R_MIDPOINT_ONLY requires MODEL.HEAD.R_ENABLE True')
    if midpoint_only and transport:
        raise ValueError(
            'MODEL.HEAD.R_MIDPOINT_ONLY (Pair-Midpoint) cannot be stacked '
            'with MODEL.HEAD.R_TRANSPORT_ENABLE (Pair-Transport)')
    if midpoint_only and complement:
        raise ValueError(
            'MODEL.HEAD.R_MIDPOINT_ONLY cannot be stacked with '
            'MODEL.HEAD.R_COMPLEMENT_ENABLE')
    if midpoint_only and rh.R_DYNAMIC_POSITION:
        raise ValueError(
            'MODEL.HEAD.R_MIDPOINT_ONLY cannot be stacked with '
            'MODEL.HEAD.R_DYNAMIC_POSITION (Pair-S)')
    if midpoint_only and rh.R_WITH_MIDGEOM_H:
        raise ValueError(
            'MODEL.HEAD.R_MIDPOINT_ONLY cannot be stacked with '
            'MODEL.HEAD.R_WITH_MIDGEOM_H (Pair-T)')
    if midpoint_only and bool(getattr(rh, 'R_DIRECTION_ENABLE', False)):
        raise ValueError(
            'MODEL.HEAD.R_MIDPOINT_ONLY cannot be stacked with '
            'MODEL.HEAD.R_DIRECTION_ENABLE (Pair-Direction)')
    if midpoint_only and str(getattr(rh, 'PAIR_VARIANT', 'none')) != 'none':
        raise ValueError(
            'MODEL.HEAD.R_MIDPOINT_ONLY cannot be stacked with PAIR_VARIANT')
    if midpoint_only and bool(getattr(rh, 'PAIR_RESIDUAL', False)):
        raise ValueError(
            'MODEL.HEAD.R_MIDPOINT_ONLY cannot be stacked with PAIR_RESIDUAL')
    if transport and rh.R_DYNAMIC_POSITION:
        raise ValueError(
            'MODEL.HEAD.R_TRANSPORT_ENABLE (Pair-Transport) cannot be stacked '
            'with MODEL.HEAD.R_DYNAMIC_POSITION (Pair-S)')
    if transport and rh.R_WITH_MIDGEOM_H:
        raise ValueError(
            'MODEL.HEAD.R_TRANSPORT_ENABLE (Pair-Transport) cannot be stacked '
            'with MODEL.HEAD.R_WITH_MIDGEOM_H (Pair-T)')
    if transport and bool(getattr(rh, 'R_DIRECTION_ENABLE', False)):
        raise ValueError(
            'MODEL.HEAD.R_TRANSPORT_ENABLE (Pair-Transport) cannot be stacked '
            'with MODEL.HEAD.R_DIRECTION_ENABLE (Pair-Direction)')
    if transport and bool(getattr(rh, 'PAIR_RESIDUAL', False)):
        raise ValueError(
            'MODEL.HEAD.R_TRANSPORT_ENABLE cannot be stacked with PAIR_RESIDUAL')
    if transport and str(getattr(rh, 'PAIR_VARIANT', 'none')) != 'none':
        raise ValueError(
            'MODEL.HEAD.R_TRANSPORT_ENABLE cannot be stacked with PAIR_VARIANT')
    if rh.R_ENABLE and bool(getattr(rh, 'PAIR_RESIDUAL', False)):
        raise ValueError('MODEL.HEAD.R_ENABLE cannot be stacked with PAIR_RESIDUAL')
    if rh.R_ENABLE:
        # R replaces only the D2-B heatmap-head output representation under the
        # strict protocol.  The original isolation from middle supervision is
        # kept unless the explicit Pair-T combination switch is on.
        combo_h = bool(rh.R_WITH_MIDGEOM_H)
        combo_dir = bool(getattr(rh, 'R_DIRECTION_ENABLE', False))
        combo_mid = bool(getattr(rh, 'R_MIDPOINT_ONLY', False))
        if cfg.MODE != 'research':
            raise ValueError('MODEL.HEAD.R_ENABLE requires MODE research')
        if cfg.DATASET.NUM_KEYPOINTS != 11:
            raise ValueError('R head expects the 11-keypoint set')
        if list(cfg.DATASET.INPUT_SIZE) != [448, 448] or cfg.DATASET.OUTPUT_SIZE[0] != 4:
            raise ValueError('R head expects 448x448 input and stride-4 targets')
        if combo_h:
            if rh.NAMES != ['heatmap', 'geom_dir'] or rh.LOSS_HEADS != ['heatmap', 'geom_dir']:
                raise ValueError(
                    "Pair-T requires HEAD.NAMES/LOSS_HEADS ['heatmap', 'geom_dir']")
            if [float(v) for v in rh.LOSS_FACTORS] != [1.0, 0.1]:
                raise ValueError('Pair-T requires LOSS_FACTORS [1.0, 0.1]')
            if [int(v) for v in rh.LOSS_NUMS] != [1, 1]:
                raise ValueError('Pair-T requires LOSS_NUMS [1, 1]')
        elif combo_dir:
            if (rh.NAMES != ['heatmap', 'pair_direction']
                    or rh.LOSS_HEADS != ['heatmap', 'pair_direction']):
                raise ValueError(
                    "Pair-Direction requires HEAD.NAMES/LOSS_HEADS "
                    "['heatmap', 'pair_direction']")
            if [float(v) for v in rh.LOSS_FACTORS] != [1.0, 0.1]:
                raise ValueError('Pair-Direction requires LOSS_FACTORS [1.0, 0.1]')
            if [int(v) for v in rh.LOSS_NUMS] != [1, 1]:
                raise ValueError('Pair-Direction requires LOSS_NUMS [1, 1]')
        elif combo_mid:
            if (rh.NAMES != ['heatmap', 'pair_midpoint']
                    or rh.LOSS_HEADS != ['heatmap', 'pair_midpoint']):
                raise ValueError(
                    "Pair-Midpoint requires HEAD.NAMES/LOSS_HEADS "
                    "['heatmap', 'pair_midpoint']")
            mid_weight = float(getattr(rh, 'R_MIDPOINT_WEIGHT', 0.10))
            if mid_weight <= 0.0:
                raise ValueError(
                    'Pair-Midpoint requires positive MODEL.HEAD.R_MIDPOINT_WEIGHT')
            if [float(v) for v in rh.LOSS_FACTORS] != [1.0, mid_weight]:
                raise ValueError(
                    'Pair-Midpoint requires LOSS_FACTORS [1.0, '
                    'R_MIDPOINT_WEIGHT]')
            if [int(v) for v in rh.LOSS_NUMS] != [1, 1]:
                raise ValueError('Pair-Midpoint requires LOSS_NUMS [1, 1]')
        else:
            if rh.NAMES != ['heatmap'] or rh.LOSS_HEADS != ['heatmap']:
                raise ValueError('R keeps the single heatmap head')
            if rh.LOSS_FACTORS != [1.0] or rh.LOSS_NUMS != [1]:
                raise ValueError('R keeps LOSS_FACTORS [1.0] and LOSS_NUMS [1]')
        if cfg.TEST.HEAD != ['heatmap']:
            raise ValueError("R keeps TEST.HEAD ['heatmap']")
        if rh.HEATMAP_ARCH != 'vitpose' or rh.HEATMAP_FUSE != 'none':
            raise ValueError("R keeps HEATMAP_ARCH 'vitpose' and HEATMAP_FUSE 'none'")
        if rh.HEATMAP_LOSS != 'mse':
            raise ValueError("R keeps HEATMAP_LOSS 'mse' (LossHeatmapMSE)")
        if float(rh.ATTACHMENT_LOSS_WEIGHT) != 1.0:
            raise ValueError('R keeps ATTACHMENT_LOSS_WEIGHT 1.0')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError("R keeps MODEL.NECK.NAME 'none'")
        if cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16':
            raise ValueError('R keeps the DeiT III ViT-S/16 backbone (vitpose_vits16)')
        if (cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError('R requires timm deit3_small_patch16_224')
        if cfg.TRAIN.FREEZE_BACKBONE:
            raise ValueError('R fine-tunes the full backbone')
        if cfg.MODEL.PRETRAIN_FILE:
            raise ValueError('R trains from the original pretrained backbone, not a full-model checkpoint')
        if combo_h:
            ms = cfg.MIDDLE_SUPERVISION
            if (not ms.ENABLE
                    or str(ms.MODE) != 'multi_layer_projection'
                    or list(ms.BLOCK_INDICES) != list(range(12))
                    or str(ms.DIRECTION_FRAME) != 'camera'
                    or str(ms.DIRECTION_LOSS) not in (
                        'gaussian_target', 'pair_geometry')
                    or bool(ms.GRAD_PROJECTION)):
                raise ValueError(
                    'Pair-T / Pair-PairGeometry allow only original MiDGeom-H '
                    "layout: ENABLE True, MODE 'multi_layer_projection', "
                    "BLOCK_INDICES [0..11], DIRECTION_FRAME 'camera', "
                    "DIRECTION_LOSS 'gaussian_target' or 'pair_geometry', "
                    'GRAD_PROJECTION False')
            if cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
                raise ValueError(
                    'Pair-T cannot be stacked with consistency or distillation')
        elif (cfg.MIDDLE_SUPERVISION.ENABLE or cfg.CONSISTENCY.ENABLE
                or cfg.DISTILL.ENABLE):
            raise ValueError('R cannot be stacked with middle supervision, consistency or distillation')
        if combo_dir and (cfg.MIDDLE_SUPERVISION.ENABLE
                          or cfg.MIDDLE_SUPERVISION.GRAD_PROJECTION
                          or cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE):
            raise ValueError(
                'Pair-Direction cannot be stacked with middle supervision, '
                'gradient projection, consistency or distillation')
        if bool(getattr(rh, 'ROTATION_PROJECTION_ENABLE', False)):
            raise ValueError(
                'R cannot be stacked with ROTATION_PROJECTION_ENABLE')
        if cfg.ODR.MIN_ENTROPY:
            raise ValueError('R does not use the legacy ODR switch')
        if cfg.TEST.ENSEMBLE_MODELS or cfg.TEST.ENSEMBLE_DIAGNOSTIC:
            raise ValueError('R is single-model, single-forward; no ensemble or TTA')
        if cfg.TEST.PROBE_ENABLE:
            raise ValueError('R keeps TEST.PROBE_ENABLE False')
        if cfg.TEST.PNP_RANSAC:
            raise ValueError('R keeps plain EPnP (TEST.PNP_RANSAC False)')
        if cfg.TEST.POSE_PROTOCOL != 'spnv3':
            raise ValueError('R keeps the strict spnv3 evaluation protocol')
        if (not cfg.DATASET.UDP or not cfg.DATASET.ROI.ENABLE
                or cfg.DATASET.ROI.VAL_K != 1.2
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError('R keeps UDP, GT RoI x1.2 and REFLECT_KEYPOINTS False')
        if cfg.MODEL.HEAD.VITPOSE_INIT not in ('vitpose', 'torch'):
            raise ValueError('MODEL.HEAD.VITPOSE_INIT must be vitpose or torch')
    pair_variant = str(getattr(rh, 'PAIR_VARIANT', 'none'))
    if pair_variant not in ('none', 'split', 'affine'):
        raise ValueError(
            "MODEL.HEAD.PAIR_VARIANT must be 'none', 'split' or 'affine'")
    if pair_variant != 'none':
        # Pair-Split / Pair-Affine share the Pair-R losses and protocol, but
        # replace the original R identity path.  They stay isolated from R/S/T.
        if cfg.MODE != 'research':
            raise ValueError('MODEL.HEAD.PAIR_VARIANT split/affine requires MODE research')
        if (rh.R_ENABLE or rh.R_DYNAMIC_POSITION or rh.R_WITH_MIDGEOM_H
                or bool(getattr(rh, 'R_DIRECTION_ENABLE', False))):
            raise ValueError(
                'PAIR_VARIANT cannot be stacked with R_ENABLE, Pair-S, Pair-T '
                'or Pair-Direction')
        if bool(getattr(rh, 'PAIR_RESIDUAL', False)):
            raise ValueError('PAIR_VARIANT cannot be stacked with PAIR_RESIDUAL')
        if cfg.DATASET.NUM_KEYPOINTS != 11:
            raise ValueError('Pair head expects the 11-keypoint set')
        if list(cfg.DATASET.INPUT_SIZE) != [448, 448] or cfg.DATASET.OUTPUT_SIZE[0] != 4:
            raise ValueError('Pair head expects 448x448 input and stride-4 targets')
        if rh.NAMES != ['heatmap'] or rh.LOSS_HEADS != ['heatmap']:
            raise ValueError('Pair head keeps the single heatmap head')
        if rh.LOSS_FACTORS != [1.0] or rh.LOSS_NUMS != [1]:
            raise ValueError('Pair head keeps LOSS_FACTORS [1.0] and LOSS_NUMS [1]')
        if cfg.TEST.HEAD != ['heatmap']:
            raise ValueError("Pair head keeps TEST.HEAD ['heatmap']")
        if rh.HEATMAP_ARCH != 'vitpose' or rh.HEATMAP_FUSE != 'none':
            raise ValueError(
                "Pair head keeps HEATMAP_ARCH 'vitpose' and HEATMAP_FUSE 'none'")
        if rh.HEATMAP_LOSS != 'mse':
            raise ValueError("Pair head keeps HEATMAP_LOSS 'mse' (LossHeatmapMSE)")
        if float(rh.ATTACHMENT_LOSS_WEIGHT) != 1.0:
            raise ValueError('Pair head keeps ATTACHMENT_LOSS_WEIGHT 1.0')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError("Pair head keeps MODEL.NECK.NAME 'none'")
        if cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16':
            raise ValueError(
                'Pair head keeps the DeiT III ViT-S/16 backbone (vitpose_vits16)')
        if (cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError('Pair head requires timm deit3_small_patch16_224')
        if cfg.TRAIN.FREEZE_BACKBONE:
            raise ValueError('Pair head fine-tunes the full backbone')
        if cfg.MODEL.PRETRAIN_FILE:
            raise ValueError(
                'Pair head trains from the original pretrained backbone, '
                'not a full-model checkpoint')
        if (cfg.MIDDLE_SUPERVISION.ENABLE
                or cfg.MIDDLE_SUPERVISION.GRAD_PROJECTION
                or cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE):
            raise ValueError(
                'Pair head cannot be stacked with middle supervision, '
                'gradient projection, consistency or distillation')
        if cfg.ODR.MIN_ENTROPY:
            raise ValueError('Pair head does not use the legacy ODR switch')
        if cfg.TEST.ENSEMBLE_MODELS or cfg.TEST.ENSEMBLE_DIAGNOSTIC:
            raise ValueError(
                'Pair head is single-model, single-forward; no ensemble or TTA')
        if cfg.TEST.PROBE_ENABLE:
            raise ValueError('Pair head keeps TEST.PROBE_ENABLE False')
        if cfg.TEST.PNP_RANSAC:
            raise ValueError('Pair head keeps plain EPnP (TEST.PNP_RANSAC False)')
        if cfg.TEST.POSE_PROTOCOL != 'spnv3':
            raise ValueError('Pair head keeps the strict spnv3 evaluation protocol')
        if (not cfg.DATASET.UDP or not cfg.DATASET.ROI.ENABLE
                or cfg.DATASET.ROI.VAL_K != 1.2
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'Pair head keeps UDP, GT RoI x1.2 and REFLECT_KEYPOINTS False')
        if cfg.MODEL.HEAD.VITPOSE_INIT not in ('vitpose', 'torch'):
            raise ValueError('MODEL.HEAD.VITPOSE_INIT must be vitpose or torch')
        if int(cfg.MODEL.HEAD.VITPOSE_DECONV_KERNEL) != 4:
            raise ValueError('Pair head keeps VITPOSE_DECONV_KERNEL 4')
        if str(cfg.MODEL.HEAD.VITPOSE_ACT) != 'gelu':
            raise ValueError("Pair head keeps VITPOSE_ACT 'gelu'")
        if bool(cfg.MODEL.HEAD.VITPOSE_DECONV_BIAS):
            raise ValueError('Pair head keeps VITPOSE_DECONV_BIAS False')
    pair_residual = bool(getattr(rh, 'PAIR_RESIDUAL', False))
    if pair_residual:
        # Keep MiDGeom-H independent heatmaps; only add pairwise residual
        # correction.  Do not reuse R_ENABLE or PAIR_VARIANT to open this path.
        if cfg.MODE != 'research':
            raise ValueError('MODEL.HEAD.PAIR_RESIDUAL requires MODE research')
        if (rh.R_ENABLE or rh.R_DYNAMIC_POSITION or rh.R_WITH_MIDGEOM_H
                or bool(getattr(rh, 'R_DIRECTION_ENABLE', False))):
            raise ValueError(
                'PAIR_RESIDUAL cannot be stacked with R_ENABLE, Pair-S, Pair-T '
                'or Pair-Direction')
        if pair_variant != 'none':
            raise ValueError(
                'PAIR_RESIDUAL cannot be stacked with PAIR_VARIANT split/affine')
        if cfg.DATASET.NUM_KEYPOINTS != 11:
            raise ValueError('PairResidual head expects the 11-keypoint set')
        if list(cfg.DATASET.INPUT_SIZE) != [448, 448] or cfg.DATASET.OUTPUT_SIZE[0] != 4:
            raise ValueError('PairResidual head expects 448x448 input and stride-4 targets')
        if rh.NAMES != ['heatmap', 'geom_dir'] or rh.LOSS_HEADS != ['heatmap', 'geom_dir']:
            raise ValueError(
                "PairResidual requires HEAD.NAMES/LOSS_HEADS ['heatmap', 'geom_dir']")
        if [float(v) for v in rh.LOSS_FACTORS] != [1.0, 0.1]:
            raise ValueError('PairResidual requires LOSS_FACTORS [1.0, 0.1]')
        if [int(v) for v in rh.LOSS_NUMS] != [1, 1]:
            raise ValueError('PairResidual requires LOSS_NUMS [1, 1]')
        if cfg.TEST.HEAD != ['heatmap']:
            raise ValueError("PairResidual keeps TEST.HEAD ['heatmap']")
        if rh.HEATMAP_ARCH != 'vitpose' or rh.HEATMAP_FUSE != 'none':
            raise ValueError(
                "PairResidual keeps HEATMAP_ARCH 'vitpose' and HEATMAP_FUSE 'none'")
        if rh.HEATMAP_LOSS != 'mse':
            raise ValueError("PairResidual keeps HEATMAP_LOSS 'mse' (LossHeatmapMSE)")
        if float(rh.ATTACHMENT_LOSS_WEIGHT) != 1.0:
            raise ValueError('PairResidual keeps ATTACHMENT_LOSS_WEIGHT 1.0')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError("PairResidual keeps MODEL.NECK.NAME 'none'")
        if cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16':
            raise ValueError(
                'PairResidual keeps the DeiT III ViT-S/16 backbone (vitpose_vits16)')
        if (cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError('PairResidual requires timm deit3_small_patch16_224')
        if cfg.TRAIN.FREEZE_BACKBONE:
            raise ValueError('PairResidual fine-tunes the full backbone')
        if cfg.MODEL.PRETRAIN_FILE:
            raise ValueError(
                'PairResidual trains from the original pretrained backbone, '
                'not a full-model checkpoint')
        ms = cfg.MIDDLE_SUPERVISION
        if (not ms.ENABLE
                or str(ms.MODE) != 'multi_layer_projection'
                or list(ms.BLOCK_INDICES) != list(range(12))
                or str(ms.DIRECTION_FRAME) != 'camera'
                or str(ms.DIRECTION_LOSS) != 'gaussian_target'
                or bool(ms.GRAD_PROJECTION)):
            raise ValueError(
                'PairResidual allows only original MiDGeom-H: ENABLE True, '
                "MODE 'multi_layer_projection', BLOCK_INDICES [0..11], "
                "DIRECTION_FRAME 'camera', DIRECTION_LOSS 'gaussian_target', "
                'GRAD_PROJECTION False')
        if cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
            raise ValueError(
                'PairResidual cannot be stacked with consistency or distillation')
        if cfg.ODR.MIN_ENTROPY:
            raise ValueError('PairResidual does not use the legacy ODR switch')
        if cfg.TEST.ENSEMBLE_MODELS or cfg.TEST.ENSEMBLE_DIAGNOSTIC:
            raise ValueError(
                'PairResidual is single-model, single-forward; no ensemble or TTA')
        if cfg.TEST.PROBE_ENABLE:
            raise ValueError('PairResidual keeps TEST.PROBE_ENABLE False')
        if cfg.TEST.PNP_RANSAC:
            raise ValueError('PairResidual keeps plain EPnP (TEST.PNP_RANSAC False)')
        if cfg.TEST.POSE_PROTOCOL != 'spnv3':
            raise ValueError('PairResidual keeps the strict spnv3 evaluation protocol')
        if (not cfg.DATASET.UDP or not cfg.DATASET.ROI.ENABLE
                or cfg.DATASET.ROI.VAL_K != 1.2
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'PairResidual keeps UDP, GT RoI x1.2 and REFLECT_KEYPOINTS False')
        if cfg.MODEL.HEAD.VITPOSE_INIT not in ('vitpose', 'torch'):
            raise ValueError('MODEL.HEAD.VITPOSE_INIT must be vitpose or torch')
        if int(cfg.MODEL.HEAD.VITPOSE_DECONV_KERNEL) != 4:
            raise ValueError('PairResidual keeps VITPOSE_DECONV_KERNEL 4')
        if str(cfg.MODEL.HEAD.VITPOSE_ACT) != 'gelu':
            raise ValueError("PairResidual keeps VITPOSE_ACT 'gelu'")
        if bool(cfg.MODEL.HEAD.VITPOSE_DECONV_BIAS):
            raise ValueError('PairResidual keeps VITPOSE_DECONV_BIAS False')
        if int(cfg.MODEL.HEAD.R_CONTEXT_DIM) != 32:
            raise ValueError('PairResidual keeps R_CONTEXT_DIM 32')
    # Joint-Q hyperparameters are validated for every mode (defaults are valid)
    # so a malformed explicit value always fails loudly.
    for key in ('Q_MARGIN', 'Q_RADIUS_SIGMA', 'Q_WEIGHT'):
        value = getattr(cfg.MODEL.HEAD, key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'MODEL.HEAD.{key} must be a finite number')
        if not math.isfinite(float(value)):
            raise ValueError(f'MODEL.HEAD.{key} must be finite')
    if float(cfg.MODEL.HEAD.Q_MARGIN) < 0.0:
        raise ValueError('MODEL.HEAD.Q_MARGIN must be >= 0')
    if float(cfg.MODEL.HEAD.Q_RADIUS_SIGMA) <= 0.0:
        raise ValueError('MODEL.HEAD.Q_RADIUS_SIGMA must be > 0')
    if float(cfg.MODEL.HEAD.Q_WEIGHT) < 0.0:
        raise ValueError('MODEL.HEAD.Q_WEIGHT must be >= 0')

    cons = cfg.CONSISTENCY
    if not isinstance(cons.ENABLE, bool) or not isinstance(cons.SURFACE_BALANCED, bool):
        raise ValueError('CONSISTENCY.ENABLE and CONSISTENCY.SURFACE_BALANCED must be boolean')
    if str(cons.SAMPLE) not in ('uniform', 'surface'):
        raise ValueError("CONSISTENCY.SAMPLE must be 'uniform' or 'surface'")
    if str(cons.FEATURE) != 'backbone_final':
        raise ValueError("CONSISTENCY.FEATURE must be 'backbone_final'")
    if int(cons.NUM_POINTS) <= 0:
        raise ValueError('CONSISTENCY.NUM_POINTS must be positive')
    if float(cons.WEIGHT) < 0:
        raise ValueError('CONSISTENCY.WEIGHT must be nonnegative')
    if not 0 < float(cons.PATCH_PURITY) <= 1:
        raise ValueError('CONSISTENCY.PATCH_PURITY must be in (0, 1]')
    if not 0 < float(cons.GAMMA_MIN) <= float(cons.GAMMA_MAX):
        raise ValueError('CONSISTENCY gamma range must satisfy 0 < MIN <= MAX')
    if not 0 < float(cons.GAIN_MIN) <= float(cons.GAIN_MAX):
        raise ValueError('CONSISTENCY gain range must satisfy 0 < MIN <= MAX')
    if float(cons.EPS) <= 0:
        raise ValueError('CONSISTENCY.EPS must be positive')
    if cons.ENABLE and cfg.MODE != 'research':
        raise ValueError('CONSISTENCY.ENABLE requires MODE research')
    if cons.ENABLE and not str(cfg.DATASET.SURFACE_MASK_DIR):
        raise ValueError('CONSISTENCY.ENABLE requires DATASET.SURFACE_MASK_DIR')

    le = cfg.LOCAL_EXPOSURE
    if not isinstance(le.ENABLE, bool):
        raise ValueError('LOCAL_EXPOSURE.ENABLE must be boolean')
    if str(le.REGION) not in ('surface', 'random'):
        raise ValueError("LOCAL_EXPOSURE.REGION must be 'surface' or 'random'")
    if not 0.0 <= float(le.PROB) <= 1.0:
        raise ValueError('LOCAL_EXPOSURE.PROB must be in [0, 1]')
    min_regions, max_regions = int(le.MIN_REGIONS), int(le.MAX_REGIONS)
    if not 1 <= min_regions <= max_regions <= 2:
        raise ValueError('LOCAL_EXPOSURE requires 1 <= MIN_REGIONS <= MAX_REGIONS <= 2')
    if not 0.0 < float(le.MIN_AREA) < 1.0:
        raise ValueError('LOCAL_EXPOSURE.MIN_AREA must be in (0, 1)')
    if not 0.0 < float(le.SHADOW_GAIN_MIN) <= float(le.SHADOW_GAIN_MAX) <= 1.0:
        raise ValueError('LOCAL_EXPOSURE shadow gain must satisfy 0 < MIN <= MAX <= 1')
    if not 1.0 <= float(le.HIGHLIGHT_GAIN_MIN) <= float(le.HIGHLIGHT_GAIN_MAX):
        raise ValueError('LOCAL_EXPOSURE highlight gain must satisfy 1 <= MIN <= MAX')
    if not 0.0 <= float(le.HIGHLIGHT_BIAS_MIN) <= float(le.HIGHLIGHT_BIAS_MAX) <= 1.0:
        raise ValueError('LOCAL_EXPOSURE highlight bias must satisfy 0 <= MIN <= MAX <= 1')
    if not 0.0 < float(le.GAMMA_MIN) <= float(le.GAMMA_MAX):
        raise ValueError('LOCAL_EXPOSURE gamma must satisfy 0 < MIN <= MAX')
    if not 0.0 < float(le.SIGMA_MIN) <= float(le.SIGMA_MAX):
        raise ValueError('LOCAL_EXPOSURE sigma must satisfy 0 < MIN <= MAX')
    if not 0.0 <= float(le.DIRECTION_RAMP) < 1.0:
        raise ValueError('LOCAL_EXPOSURE.DIRECTION_RAMP must be in [0, 1)')
    if not 0.0 < float(le.FIELD_SIGMA_MIN) <= float(le.FIELD_SIGMA_MAX):
        raise ValueError('LOCAL_EXPOSURE field sigma must satisfy 0 < MIN <= MAX')
    if not 0.0 < float(le.SATURATION_THRESHOLD) <= 1.0:
        raise ValueError('LOCAL_EXPOSURE.SATURATION_THRESHOLD must be in (0, 1]')
    if not 0.0 <= float(le.UNDEREXPOSURE_THRESHOLD) < 1.0:
        raise ValueError('LOCAL_EXPOSURE.UNDEREXPOSURE_THRESHOLD must be in [0, 1)')
    if float(le.UNDEREXPOSURE_THRESHOLD) >= float(le.SATURATION_THRESHOLD):
        raise ValueError('LOCAL_EXPOSURE thresholds must satisfy UNDEREXPOSURE < SATURATION')
    if not 0.0 < float(le.KEYPOINT_RADIUS) <= 64.0:
        raise ValueError('LOCAL_EXPOSURE.KEYPOINT_RADIUS must be in (0, 64]')
    if not 0.0 < float(le.KEYPOINT_DAMAGE_SHARE) <= 1.0:
        raise ValueError('LOCAL_EXPOSURE.KEYPOINT_DAMAGE_SHARE must be in (0, 1]')
    if not 0.0 < float(le.GRADIENT_DAMAGE_RATIO) <= 1.0:
        raise ValueError('LOCAL_EXPOSURE.GRADIENT_DAMAGE_RATIO must be in (0, 1]')
    if le.ENABLE and not str(cfg.DATASET.SURFACE_MASK_DIR):
        raise ValueError('LOCAL_EXPOSURE.ENABLE requires DATASET.SURFACE_MASK_DIR')
    pair_mode = str(getattr(le, 'SURFACE_PAIR_MODE', 'off'))
    if pair_mode not in ('off', 'mean', 'robust'):
        raise ValueError(
            "LOCAL_EXPOSURE.SURFACE_PAIR_MODE must be 'off', 'mean' or 'robust'")
    pair_max_views = int(getattr(le, 'SURFACE_PAIR_MAX_VIEWS', 32))
    if pair_max_views < 4:
        raise ValueError('LOCAL_EXPOSURE.SURFACE_PAIR_MAX_VIEWS must be >= 4')
    if pair_mode != 'off':
        if not le.ENABLE:
            raise ValueError(
                'LOCAL_EXPOSURE.SURFACE_PAIR_MODE mean/robust requires '
                'LOCAL_EXPOSURE.ENABLE True')
        if str(le.REGION) != 'surface':
            raise ValueError(
                'LOCAL_EXPOSURE.SURFACE_PAIR_MODE mean/robust requires '
                "LOCAL_EXPOSURE.REGION 'surface'")
        if cfg.MODE != 'research':
            raise ValueError(
                'LOCAL_EXPOSURE.SURFACE_PAIR_MODE mean/robust requires MODE research')
        if not cfg.MIDDLE_SUPERVISION.ENABLE:
            raise ValueError(
                'LOCAL_EXPOSURE.SURFACE_PAIR_MODE mean/robust requires '
                'MIDDLE_SUPERVISION.ENABLE True')
        if list(cfg.MODEL.HEAD.LOSS_HEADS) != ['heatmap', 'geom_dir']:
            raise ValueError(
                'LOCAL_EXPOSURE.SURFACE_PAIR_MODE mean/robust requires '
                "LOSS_HEADS ['heatmap', 'geom_dir']")
    reflectance = getattr(le, 'SURFACE_REFLECTANCE', False)
    if not isinstance(reflectance, bool):
        raise ValueError('LOCAL_EXPOSURE.SURFACE_REFLECTANCE must be boolean')
    allocation = str(getattr(le, 'ALLOCATION', 'off'))
    if allocation not in ('off', 'subset_swap'):
        raise ValueError(
            "LOCAL_EXPOSURE.ALLOCATION must be 'off' or 'subset_swap'")
    if allocation != 'off':
        if cfg.MODE != 'research':
            raise ValueError(
                'LOCAL_EXPOSURE.ALLOCATION subset_swap requires MODE research')
        if not le.ENABLE:
            raise ValueError(
                'LOCAL_EXPOSURE.ALLOCATION subset_swap requires '
                'LOCAL_EXPOSURE.ENABLE True')
        if str(le.REGION) != 'surface':
            raise ValueError(
                'LOCAL_EXPOSURE.ALLOCATION subset_swap requires '
                "LOCAL_EXPOSURE.REGION 'surface'")
        if pair_mode != 'off':
            raise ValueError(
                'LOCAL_EXPOSURE.ALLOCATION subset_swap requires '
                "LOCAL_EXPOSURE.SURFACE_PAIR_MODE 'off'")
        if not cfg.AUGMENT.RANDCONV_FIRST:
            raise ValueError(
                'LOCAL_EXPOSURE.ALLOCATION subset_swap requires '
                'AUGMENT.RANDCONV_FIRST True')
        if not cfg.AUGMENT.RANDCONV_MIX:
            raise ValueError(
                'LOCAL_EXPOSURE.ALLOCATION subset_swap requires '
                'AUGMENT.RANDCONV_MIX True')
        if not (cfg.AUGMENT.ONLINE_TEXTURE
                and cfg.AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT):
            raise ValueError(
                'LOCAL_EXPOSURE.ALLOCATION subset_swap requires the '
                'StyleBeforeAugment online pipeline')
        if bool(getattr(le, 'SURFACE_REFLECTANCE', False)):
            raise ValueError(
                'LOCAL_EXPOSURE.ALLOCATION subset_swap cannot combine with '
                'LOCAL_EXPOSURE.SURFACE_REFLECTANCE')
        reflectance_node = getattr(cfg, 'SURFACE_REFLECTANCE', None)
        if reflectance_node is not None and bool(
                getattr(reflectance_node, 'ENABLE', False)):
            raise ValueError(
                'LOCAL_EXPOSURE.ALLOCATION subset_swap cannot combine with '
                'SurfaceReflectance')
    if reflectance:
        if cfg.MODE != 'research':
            raise ValueError(
                'LOCAL_EXPOSURE.SURFACE_REFLECTANCE requires MODE research')
        if not le.ENABLE:
            raise ValueError(
                'LOCAL_EXPOSURE.SURFACE_REFLECTANCE requires '
                'LOCAL_EXPOSURE.ENABLE True')
        if str(le.REGION) != 'surface':
            raise ValueError(
                'LOCAL_EXPOSURE.SURFACE_REFLECTANCE requires '
                "LOCAL_EXPOSURE.REGION 'surface'")
        if pair_mode != 'off':
            raise ValueError(
                'LOCAL_EXPOSURE.SURFACE_REFLECTANCE requires '
                "LOCAL_EXPOSURE.SURFACE_PAIR_MODE 'off'")
        if allocation != 'off':
            raise ValueError(
                'LOCAL_EXPOSURE.SURFACE_REFLECTANCE requires '
                "LOCAL_EXPOSURE.ALLOCATION 'off'")

    dist = cfg.DISTILL
    if not isinstance(dist.ENABLE, bool):
        raise ValueError('DISTILL.ENABLE must be boolean')
    if not isinstance(dist.LAMBDA, (int, float)) or isinstance(dist.LAMBDA, bool):
        raise ValueError('DISTILL.LAMBDA must be a number')
    if not 0.0 <= float(dist.LAMBDA) <= 1.0:
        raise ValueError('DISTILL.LAMBDA must be in [0, 1]')
    models = dist.TEACHER_MODELS
    if not isinstance(models, (list, tuple)) or any(
            not isinstance(item, str) or not item.strip() for item in models):
        raise ValueError('DISTILL.TEACHER_MODELS must be a list of non-empty paths')
    if str(cfg.MODEL.HEAD.HEATMAP_LOSS) == 'mse_kd' and not dist.ENABLE:
        raise ValueError("HEATMAP_LOSS 'mse_kd' requires DISTILL.ENABLE True")
    if dist.ENABLE:
        if cfg.MODE != 'research':
            raise ValueError('DISTILL.ENABLE requires MODE research')
        if not models:
            raise ValueError('DISTILL.ENABLE requires DISTILL.TEACHER_MODELS')
        if len(models) != 3:
            raise ValueError('K1 DISTILL.ENABLE requires exactly three teacher models')
        resolved = [str(Path(join(cfg.ROOT, str(item))).resolve())
                    for item in models]
        if len(set(resolved)) != len(resolved):
            raise ValueError('DISTILL.TEACHER_MODELS contains duplicate teacher weights')
        for item, seed in zip(models, (2025, 2026, 2027)):
            if not re.search(rf'(?<!\d)seed{seed}(?!\d)', str(item)):
                raise ValueError(
                    f'DISTILL.TEACHER_MODELS order must be seed2025, seed2026, '
                    f'seed2027; entry {item!r} does not name seed{seed}')
        if cfg.MODEL.HEAD.HEATMAP_LOSS != 'mse_kd':
            raise ValueError("DISTILL.ENABLE requires MODEL.HEAD.HEATMAP_LOSS 'mse_kd'")
        if cfg.MODEL.HEAD.HEATMAP_FUSE != 'none':
            raise ValueError('K1 DISTILL.ENABLE supports HEATMAP_FUSE none only')
        if not (cfg.AUGMENT.DEEPAUGMENT.ENABLE
                and cfg.AUGMENT.ONLINE_TEXTURE
                and cfg.AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT):
            raise ValueError('DISTILL.ENABLE requires the style-first v1.1 pipeline '
                             '(DEEPAUGMENT + ONLINE_TEXTURE + ONLINE_TEXTURE_BEFORE_AUGMENT) '
                             'so the teacher view shares the student crop')
    if cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose':
        raise ValueError("MODEL.HEAD.HEATMAP_ARCH must be 'vitpose'")
    if cfg.MODEL.HEAD.VITPOSE_ACT not in ['relu', 'gelu']:
        raise ValueError("MODEL.HEAD.VITPOSE_ACT must be 'relu' or 'gelu'")
    if int(cfg.MODEL.HEAD.VITPOSE_DECONV_KERNEL) not in (2, 4):
        raise ValueError('MODEL.HEAD.VITPOSE_DECONV_KERNEL must be 2 or 4')
    if not isinstance(cfg.MODEL.HEAD.VITPOSE_DECONV_BIAS, bool):
        raise ValueError('MODEL.HEAD.VITPOSE_DECONV_BIAS must be True or False')
    if cfg.MODEL.HEAD.VITPOSE_INIT not in ('torch', 'vitpose'):
        raise ValueError("MODEL.HEAD.VITPOSE_INIT must be 'torch' or 'vitpose'")
    if cfg.TRAIN.ADAM_EPS is not None and float(cfg.TRAIN.ADAM_EPS) <= 0:
        raise ValueError('TRAIN.ADAM_EPS must be positive or None')
    _check_backbone_lr(cfg)

    ms = cfg.MIDDLE_SUPERVISION
    if not isinstance(ms.ENABLE, bool):
        raise ValueError('MIDDLE_SUPERVISION.ENABLE must be boolean')
    if (isinstance(ms.BLOCK_INDEX, bool)
            or not isinstance(ms.BLOCK_INDEX, int)
            or ms.BLOCK_INDEX < 0):
        raise ValueError('MIDDLE_SUPERVISION.BLOCK_INDEX must be a nonnegative integer')
    if str(ms.MODE) not in ('single', 'balanced', 'learnable_fusion',
                            'multi_layer_projection', 'deepest_projection',
                            'mean_delta_projection'):
        raise ValueError(
            "MIDDLE_SUPERVISION.MODE must be 'single', 'balanced', "
            "'learnable_fusion', 'multi_layer_projection', "
            "'deepest_projection' or 'mean_delta_projection'")
    if not isinstance(ms.GRAD_PROJECTION, bool):
        raise ValueError('MIDDLE_SUPERVISION.GRAD_PROJECTION must be boolean')
    if not isinstance(getattr(ms, 'STRUCTURAL_DIRECTION', False), bool):
        raise ValueError(
            'MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION must be boolean')
    if not isinstance(getattr(ms, 'BODY_ROTATION', False), bool):
        raise ValueError('MIDDLE_SUPERVISION.BODY_ROTATION must be boolean')
    if not isinstance(getattr(ms, 'COARSE_AUX', False), bool):
        raise ValueError('MIDDLE_SUPERVISION.COARSE_AUX must be boolean')
    raw_indices = ms.BLOCK_INDICES
    if (not isinstance(raw_indices, (list, tuple))
            or any(isinstance(i, bool) or not isinstance(i, int) for i in raw_indices)
            or any(i < 0 for i in raw_indices)
            or any(a >= b for a, b in zip(raw_indices, raw_indices[1:]))):
        raise ValueError(
            'MIDDLE_SUPERVISION.BLOCK_INDICES must be strictly increasing '
            'nonnegative integers')
    ms.BLOCK_INDICES = [int(i) for i in raw_indices]
    if str(ms.MODE) == 'single':
        if ms.BLOCK_INDICES:
            raise ValueError(
                "MIDDLE_SUPERVISION.MODE 'single' uses BLOCK_INDEX; "
                'BLOCK_INDICES must be empty')
    elif not ms.BLOCK_INDICES:
        raise ValueError(
            f"MIDDLE_SUPERVISION.MODE {ms.MODE!r} requires non-empty BLOCK_INDICES")
    if str(ms.MODE) in ('multi_layer_projection',
                        'mean_delta_projection') and len(ms.BLOCK_INDICES) != 12:
        raise ValueError(
            f"MIDDLE_SUPERVISION.MODE {ms.MODE!r} requires 12 "
            'strictly increasing BLOCK_INDICES (Blocks 1-12)')
    if str(ms.MODE) == 'deepest_projection' and len(ms.BLOCK_INDICES) != 1:
        raise ValueError(
            "MIDDLE_SUPERVISION.MODE 'deepest_projection' requires exactly one "
            'BLOCK_INDICES entry (Block 12); the head replicates it internally')
    if str(ms.DIRECTION_FRAME) not in ('fixed', 'camera', 'viewpoint'):
        raise ValueError(
            "MIDDLE_SUPERVISION.DIRECTION_FRAME must be 'fixed', 'camera' or 'viewpoint'")
    if str(ms.DIRECTION_LOSS) not in ('gaussian_target', 'spatially_weighted',
                                      'gaussian_target_global',
                                      'edge_extended', 'pair_geometry'):
        raise ValueError(
            "MIDDLE_SUPERVISION.DIRECTION_LOSS must be 'gaussian_target', "
            "'spatially_weighted', 'gaussian_target_global', "
            "'edge_extended' or 'pair_geometry'")
    if str(ms.DIRECTION_LOSS) == 'gaussian_target_global':
        if not ms.ENABLE:
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'gaussian_target_global' "
                'requires MIDDLE_SUPERVISION.ENABLE True')
        if str(ms.DIRECTION_FRAME) != 'camera':
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'gaussian_target_global' "
                "requires DIRECTION_FRAME 'camera' (MiDGeom-O)")
        if str(ms.MODE) != 'multi_layer_projection':
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'gaussian_target_global' "
                "requires MODE 'multi_layer_projection' (MiDGeom-O)")
    if str(ms.DIRECTION_LOSS) == 'edge_extended':
        # MiDGeom-Edge: only the original H recipe may change the direction
        # spatial target.  Historical gaussian_target / spatially_weighted /
        # gaussian_target_global checks above stay unchanged.
        if not ms.ENABLE:
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'edge_extended' "
                'requires MIDDLE_SUPERVISION.ENABLE True')
        if cfg.MODE != 'research':
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'edge_extended' "
                'requires MODE research')
        if str(ms.DIRECTION_FRAME) != 'camera':
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'edge_extended' "
                "requires DIRECTION_FRAME 'camera' (MiDGeom-Edge)")
        if str(ms.MODE) != 'multi_layer_projection':
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'edge_extended' "
                "requires MODE 'multi_layer_projection' (MiDGeom-Edge)")
        if list(ms.BLOCK_INDICES) != list(range(12)):
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'edge_extended' "
                'requires BLOCK_INDICES [0..11] (MiDGeom-H layout)')
        if bool(ms.GRAD_PROJECTION):
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'edge_extended' "
                'cannot be stacked with GRAD_PROJECTION')
        if (cfg.MODEL.HEAD.NAMES != ['heatmap', 'geom_dir']
                or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap', 'geom_dir']):
            raise ValueError(
                "edge_extended expects MAIN/aux heads ['heatmap', 'geom_dir']")
        if [float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS] != [1.0, 0.1]:
            raise ValueError('edge_extended expects LOSS_FACTORS [1.0, 0.1]')
        if (cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose'
                or str(cfg.MODEL.HEAD.HEATMAP_FUSE) != 'none'
                or str(cfg.MODEL.HEAD.HEATMAP_LOSS) != 'mse'):
            raise ValueError(
                "edge_extended keeps the original ViTPose heatmap head "
                "(HEATMAP_ARCH vitpose, HEATMAP_FUSE none, HEATMAP_LOSS mse)")
        if (bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_DYNAMIC_POSITION', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_WITH_MIDGEOM_H', False))
                or bool(getattr(cfg.MODEL.HEAD, 'PAIR_RESIDUAL', False))
                or str(getattr(cfg.MODEL.HEAD, 'PAIR_VARIANT', 'none')) != 'none'):
            raise ValueError(
                'edge_extended cannot be stacked with Pair-R, Pair-S, Pair-T, '
                'PairResidual, Pair-Split or Pair-Affine')
        if cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
            raise ValueError(
                'edge_extended cannot be stacked with consistency or distillation')
        if (cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16'
                or cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError(
                'edge_extended keeps the DeiT III ViT-S/16 backbone')
        if (not cfg.DATASET.UDP or cfg.DATASET.NUM_KEYPOINTS != 11
                or list(cfg.DATASET.INPUT_SIZE) != [448, 448]
                or float(cfg.DATASET.SIGMA) != 2.0
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'edge_extended requires UDP, 11 keypoints, 448x448 input, '
                'SIGMA 2 and REFLECT_KEYPOINTS False')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError("edge_extended keeps MODEL.NECK.NAME 'none'")
    if str(ms.DIRECTION_LOSS) == 'pair_geometry':
        # PairGeometry: H layout with a 28-channel pair/attachment target.
        # Historical gaussian_target / edge_extended checks stay unchanged.
        if not ms.ENABLE:
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'pair_geometry' "
                'requires MIDDLE_SUPERVISION.ENABLE True')
        if cfg.MODE != 'research':
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'pair_geometry' "
                'requires MODE research')
        if str(ms.DIRECTION_FRAME) != 'camera':
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'pair_geometry' "
                "requires DIRECTION_FRAME 'camera'")
        if str(ms.MODE) != 'multi_layer_projection':
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'pair_geometry' "
                "requires MODE 'multi_layer_projection'")
        if list(ms.BLOCK_INDICES) != list(range(12)):
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'pair_geometry' "
                'requires BLOCK_INDICES [0..11] (MiDGeom-H layout)')
        if bool(ms.GRAD_PROJECTION):
            raise ValueError(
                "MIDDLE_SUPERVISION.DIRECTION_LOSS 'pair_geometry' "
                'cannot be stacked with GRAD_PROJECTION')
        if (cfg.MODEL.HEAD.NAMES != ['heatmap', 'geom_dir']
                or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap', 'geom_dir']):
            raise ValueError(
                "pair_geometry expects MAIN/aux heads ['heatmap', 'geom_dir']")
        if [float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS] != [1.0, 0.1]:
            raise ValueError('pair_geometry expects LOSS_FACTORS [1.0, 0.1]')
        if [int(v) for v in cfg.MODEL.HEAD.LOSS_NUMS] != [1, 1]:
            raise ValueError('pair_geometry expects LOSS_NUMS [1, 1]')
        if (cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose'
                or str(cfg.MODEL.HEAD.HEATMAP_FUSE) != 'none'
                or str(cfg.MODEL.HEAD.HEATMAP_LOSS) != 'mse'):
            raise ValueError(
                "pair_geometry keeps HEATMAP_ARCH vitpose, HEATMAP_FUSE none "
                "and HEATMAP_LOSS mse")
        r_enable = bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False))
        combo_h = bool(getattr(cfg.MODEL.HEAD, 'R_WITH_MIDGEOM_H', False))
        if r_enable:
            if not combo_h:
                raise ValueError(
                    'pair_geometry with Pair-R requires R_WITH_MIDGEOM_H True')
            if bool(getattr(cfg.MODEL.HEAD, 'R_DYNAMIC_POSITION', False)):
                raise ValueError(
                    'pair_geometry cannot be stacked with Pair-S '
                    'R_DYNAMIC_POSITION')
        elif combo_h:
            raise ValueError(
                'R_WITH_MIDGEOM_H requires MODEL.HEAD.R_ENABLE True')
        if (bool(getattr(cfg.MODEL.HEAD, 'PAIR_RESIDUAL', False))
                or str(getattr(cfg.MODEL.HEAD, 'PAIR_VARIANT', 'none')) != 'none'):
            raise ValueError(
                'pair_geometry cannot be stacked with PairResidual, '
                'Pair-Split or Pair-Affine')
        if cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
            raise ValueError(
                'pair_geometry cannot be stacked with consistency or distillation')
        if (cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16'
                or cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError(
                'pair_geometry keeps the DeiT III ViT-S/16 backbone')
        heatmap_hw = [
            int(s / cfg.DATASET.OUTPUT_SIZE[0]) for s in cfg.DATASET.INPUT_SIZE]
        if (not cfg.DATASET.UDP or cfg.DATASET.NUM_KEYPOINTS != 11
                or list(cfg.DATASET.INPUT_SIZE) != [448, 448]
                or heatmap_hw != [112, 112]
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'pair_geometry requires UDP, 11 keypoints, 448x448 input, '
                '112x112 heatmaps and REFLECT_KEYPOINTS False')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError("pair_geometry keeps MODEL.NECK.NAME 'none'")
        if cfg.TRAIN.FREEZE_BACKBONE:
            raise ValueError('pair_geometry fine-tunes the full backbone')
        if cfg.MODEL.PRETRAIN_FILE:
            raise ValueError(
                'pair_geometry trains from the original pretrained backbone, '
                'not a full-model checkpoint')
    if bool(getattr(ms, 'STRUCTURAL_DIRECTION', False)):
        # MiDGeom-Structural: direction path reads parameter-free local
        # self-similarity R(Z) while position path keeps raw Z.  Allowed only
        # on the original MiDGeom-H layout and isolated from other mechanisms.
        if cfg.MODE != 'research':
            raise ValueError(
                'MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION requires MODE research')
        if not ms.ENABLE:
            raise ValueError(
                'MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION requires '
                'MIDDLE_SUPERVISION.ENABLE True')
        if str(ms.MODE) != 'multi_layer_projection':
            raise ValueError(
                'MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION requires MODE '
                "'multi_layer_projection'")
        if list(ms.BLOCK_INDICES) != list(range(12)):
            raise ValueError(
                'MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION requires '
                'BLOCK_INDICES [0..11] (MiDGeom-H layout)')
        if str(ms.DIRECTION_FRAME) != 'camera':
            raise ValueError(
                'MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION requires '
                "DIRECTION_FRAME 'camera'")
        if str(ms.DIRECTION_LOSS) != 'gaussian_target':
            raise ValueError(
                'MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION requires '
                "DIRECTION_LOSS 'gaussian_target'")
        if bool(ms.GRAD_PROJECTION):
            raise ValueError(
                'MIDDLE_SUPERVISION.STRUCTURAL_DIRECTION cannot be stacked '
                'with GRAD_PROJECTION')
        if (cfg.MODEL.HEAD.NAMES != ['heatmap', 'geom_dir']
                or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap', 'geom_dir']):
            raise ValueError(
                'Structural direction expects MAIN/aux heads '
                "['heatmap', 'geom_dir']")
        if [float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS] != [1.0, 0.1]:
            raise ValueError(
                'Structural direction expects LOSS_FACTORS [1.0, 0.1]')
        if [int(v) for v in cfg.MODEL.HEAD.LOSS_NUMS] != [1, 1]:
            raise ValueError('Structural direction expects LOSS_NUMS [1, 1]')
        if (cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose'
                or str(cfg.MODEL.HEAD.HEATMAP_FUSE) != 'none'
                or str(cfg.MODEL.HEAD.HEATMAP_LOSS) != 'mse'):
            raise ValueError(
                'Structural direction keeps HEATMAP_ARCH vitpose, '
                'HEATMAP_FUSE none and HEATMAP_LOSS mse')
        if (bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_DIRECTION_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_DYNAMIC_POSITION', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_WITH_MIDGEOM_H', False))
                or bool(getattr(cfg.MODEL.HEAD, 'PAIR_RESIDUAL', False))
                or bool(getattr(cfg.MODEL.HEAD, 'ROTATION_PROJECTION_ENABLE', False))
                or str(getattr(cfg.MODEL.HEAD, 'PAIR_VARIANT', 'none')) != 'none'):
            raise ValueError(
                'STRUCTURAL_DIRECTION cannot be stacked with Pair-R, '
                'Pair-Direction, Pair-S, Pair-T, PairResidual, Pair-Split, '
                'Pair-Affine or RotationProjection')
        if cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
            raise ValueError(
                'STRUCTURAL_DIRECTION cannot be stacked with consistency or '
                'distillation')
        if cfg.ODR.MIN_ENTROPY:
            raise ValueError(
                'STRUCTURAL_DIRECTION does not use the legacy ODR switch')
        if cfg.TEST.ENSEMBLE_MODELS or cfg.TEST.ENSEMBLE_DIAGNOSTIC:
            raise ValueError(
                'STRUCTURAL_DIRECTION is single-model, single-forward; '
                'no ensemble or TTA')
        if cfg.TEST.PROBE_ENABLE:
            raise ValueError(
                'STRUCTURAL_DIRECTION keeps TEST.PROBE_ENABLE False')
        if cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16':
            raise ValueError(
                'STRUCTURAL_DIRECTION keeps the DeiT III ViT-S/16 backbone '
                '(vitpose_vits16)')
        if (cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError(
                'STRUCTURAL_DIRECTION requires timm deit3_small_patch16_224')
        heatmap_hw = [
            int(s / cfg.DATASET.OUTPUT_SIZE[0]) for s in cfg.DATASET.INPUT_SIZE]
        if (not cfg.DATASET.UDP or cfg.DATASET.NUM_KEYPOINTS != 11
                or list(cfg.DATASET.INPUT_SIZE) != [448, 448]
                or heatmap_hw != [112, 112]
                or float(cfg.DATASET.SIGMA) != 2.0
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'STRUCTURAL_DIRECTION requires UDP, 11 keypoints, 448x448 '
                'input, 112x112 heatmaps, SIGMA 2 and REFLECT_KEYPOINTS False')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError(
                "STRUCTURAL_DIRECTION keeps MODEL.NECK.NAME 'none'")
        if cfg.TRAIN.FREEZE_BACKBONE:
            raise ValueError(
                'STRUCTURAL_DIRECTION fine-tunes the full backbone')
        if cfg.MODEL.PRETRAIN_FILE:
            raise ValueError(
                'STRUCTURAL_DIRECTION trains from the original pretrained '
                'backbone, not a full-model checkpoint')
        if cfg.TEST.HEAD != ['heatmap']:
            raise ValueError(
                "STRUCTURAL_DIRECTION keeps TEST.HEAD ['heatmap']")
        if cfg.TEST.POSE_PROTOCOL != 'spnv3' or cfg.TEST.PNP_RANSAC:
            raise ValueError(
                'STRUCTURAL_DIRECTION keeps strict spnv3 and plain EPnP')
    if bool(getattr(rh, 'DETAIL_ENABLE', False)):
        # MiDGeom-Detail keeps the original H recipe and adds only the main
        # heatmap head's RGB detail residual branch.
        if cfg.MODE != 'research':
            raise ValueError('MODEL.HEAD.DETAIL_ENABLE requires MODE research')
        if not ms.ENABLE:
            raise ValueError(
                'DETAIL_ENABLE requires MIDDLE_SUPERVISION.ENABLE True')
        if str(ms.MODE) != 'multi_layer_projection':
            raise ValueError(
                "DETAIL_ENABLE requires MIDDLE_SUPERVISION.MODE "
                "'multi_layer_projection' (MiDGeom-H layout)")
        if list(ms.BLOCK_INDICES) != list(range(12)):
            raise ValueError(
                'DETAIL_ENABLE requires BLOCK_INDICES [0..11] (MiDGeom-H layout)')
        if str(ms.DIRECTION_FRAME) != 'camera':
            raise ValueError("DETAIL_ENABLE requires DIRECTION_FRAME 'camera'")
        if str(ms.DIRECTION_LOSS) != 'gaussian_target':
            raise ValueError(
                "DETAIL_ENABLE requires DIRECTION_LOSS 'gaussian_target'")
        if bool(ms.GRAD_PROJECTION) or bool(
                getattr(ms, 'STRUCTURAL_DIRECTION', False)):
            raise ValueError(
                'DETAIL_ENABLE cannot be stacked with GRAD_PROJECTION or '
                'STRUCTURAL_DIRECTION')
        if (cfg.MODEL.HEAD.NAMES != ['heatmap', 'geom_dir']
                or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap', 'geom_dir']):
            raise ValueError(
                "DETAIL_ENABLE expects MAIN/aux heads ['heatmap', 'geom_dir']")
        if [float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS] != [1.0, 0.1]:
            raise ValueError('DETAIL_ENABLE expects LOSS_FACTORS [1.0, 0.1]')
        if [int(v) for v in cfg.MODEL.HEAD.LOSS_NUMS] != [1, 1]:
            raise ValueError('DETAIL_ENABLE expects LOSS_NUMS [1, 1]')
        if (cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose'
                or str(cfg.MODEL.HEAD.HEATMAP_FUSE) != 'none'
                or str(cfg.MODEL.HEAD.HEATMAP_LOSS) != 'mse'
                or float(cfg.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT) != 1.0):
            raise ValueError(
                'DETAIL_ENABLE keeps HEATMAP_ARCH vitpose, HEATMAP_FUSE none, '
                'HEATMAP_LOSS mse and ATTACHMENT_LOSS_WEIGHT 1.0')
        if (bool(getattr(rh, 'R_ENABLE', False))
                or bool(getattr(rh, 'R_DIRECTION_ENABLE', False))
                or bool(getattr(rh, 'R_DYNAMIC_POSITION', False))
                or bool(getattr(rh, 'R_WITH_MIDGEOM_H', False))
                or bool(getattr(rh, 'PAIR_RESIDUAL', False))
                or bool(getattr(rh, 'ROTATION_PROJECTION_ENABLE', False))
                or str(getattr(rh, 'PAIR_VARIANT', 'none')) != 'none'):
            raise ValueError(
                'DETAIL_ENABLE cannot be stacked with Pair-R, Pair-Direction, '
                'Pair-S, Pair-T, PairResidual, Pair-Split, Pair-Affine or '
                'RotationProjection')
        if cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
            raise ValueError(
                'DETAIL_ENABLE cannot be stacked with consistency or distillation')
        if cfg.ODR.MIN_ENTROPY:
            raise ValueError('DETAIL_ENABLE does not use the legacy ODR switch')
        if cfg.TEST.ENSEMBLE_MODELS or cfg.TEST.ENSEMBLE_DIAGNOSTIC:
            raise ValueError(
                'DETAIL_ENABLE is single-model, single-forward; no ensemble or TTA')
        if cfg.TEST.PROBE_ENABLE:
            raise ValueError('DETAIL_ENABLE keeps TEST.PROBE_ENABLE False')
        if cfg.TEST.HEAD != ['heatmap']:
            raise ValueError("DETAIL_ENABLE keeps TEST.HEAD ['heatmap']")
        if cfg.TEST.POSE_PROTOCOL != 'spnv3' or cfg.TEST.PNP_RANSAC:
            raise ValueError(
                'DETAIL_ENABLE keeps strict spnv3 and plain EPnP')
        if (cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16'
                or cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError(
                'DETAIL_ENABLE keeps the DeiT III ViT-S/16 backbone')
        heatmap_hw = [
            int(s / cfg.DATASET.OUTPUT_SIZE[0]) for s in cfg.DATASET.INPUT_SIZE]
        if (not cfg.DATASET.UDP or cfg.DATASET.NUM_KEYPOINTS != 11
                or list(cfg.DATASET.INPUT_SIZE) != [448, 448]
                or heatmap_hw != [112, 112]
                or float(cfg.DATASET.SIGMA) != 2.0
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'DETAIL_ENABLE requires UDP, 11 keypoints, 448x448 input, '
                '112x112 heatmaps, SIGMA 2 and REFLECT_KEYPOINTS False')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError("DETAIL_ENABLE keeps MODEL.NECK.NAME 'none'")
        if cfg.TRAIN.FREEZE_BACKBONE:
            raise ValueError('DETAIL_ENABLE fine-tunes the full backbone')
        if cfg.MODEL.PRETRAIN_FILE:
            raise ValueError(
                'DETAIL_ENABLE trains from the original pretrained backbone, '
                'not a full-model checkpoint')
    if ms.ENABLE:
        if cfg.MODE != 'research':
            raise ValueError('MIDDLE_SUPERVISION.ENABLE requires MODE research')
        if (cfg.MODEL.HEAD.NAMES.count('geom_dir') != 1
                or 'geom_dir' not in cfg.MODEL.HEAD.LOSS_HEADS):
            raise ValueError(
                "MIDDLE_SUPERVISION.ENABLE requires exactly one 'geom_dir' head "
                'in MODEL.HEAD.NAMES and MODEL.HEAD.LOSS_HEADS')
        geo_idx = cfg.MODEL.HEAD.LOSS_HEADS.index('geom_dir')
        if float(cfg.MODEL.HEAD.LOSS_FACTORS[geo_idx]) <= 0:
            raise ValueError('geom_dir loss factor must be positive (auxiliary loss weight)')
        if ms.GRAD_PROJECTION:
            if str(ms.MODE) != 'multi_layer_projection':
                raise ValueError(
                    'MIDDLE_SUPERVISION.GRAD_PROJECTION requires MODE '
                    "'multi_layer_projection' (MiDGeom-N)")
            if (cfg.MODEL.HEAD.NAMES != ['heatmap', 'geom_dir']
                    or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap', 'geom_dir']):
                raise ValueError(
                    'MIDDLE_SUPERVISION.GRAD_PROJECTION expects MAIN/aux heads '
                    "['heatmap', 'geom_dir']")
            if ([float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS]
                    != [1.0, 0.1]):
                raise ValueError(
                    'MIDDLE_SUPERVISION.GRAD_PROJECTION expects LOSS_FACTORS '
                    '[1.0, 0.1]')
            if cfg.DIST.MULTIPROCESSING_DISTRIBUTED:
                raise ValueError(
                    'MIDDLE_SUPERVISION.GRAD_PROJECTION is single-process only '
                    '(DDP gradient sync path is not verified)')
            if cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
                raise ValueError(
                    'MIDDLE_SUPERVISION.GRAD_PROJECTION is isolated from '
                    'CONSISTENCY and DISTILL')
        if ('vitpose' not in cfg.MODEL.BACKBONE.NAME
                or cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'):
            raise ValueError('MIDDLE_SUPERVISION requires a timm ViT backbone')
        if cfg.MODEL.NECK.NAME not in ('none', 'identity'):
            raise ValueError('MIDDLE_SUPERVISION requires the identity neck')
        if int(cfg.MODEL.HEAD.AUX_CHANNELS) <= 0:
            raise ValueError('MODEL.HEAD.AUX_CHANNELS must be positive')
    else:
        if ('geom_dir' in cfg.MODEL.HEAD.NAMES
                or 'geom_dir' in cfg.MODEL.HEAD.LOSS_HEADS):
            raise ValueError(
                "head 'geom_dir' requires MIDDLE_SUPERVISION.ENABLE True")
        if ms.GRAD_PROJECTION:
            raise ValueError(
                'MIDDLE_SUPERVISION.GRAD_PROJECTION requires MIDDLE_SUPERVISION.ENABLE True')

    if bool(getattr(ms, 'BODY_ROTATION', False)):
        # MiDGeom-BodyRotation: only the original H recipe may replace the
        # camera-frame radial with R @ C @ u_i.  Dual-open with COARSE_AUX
        # is rejected.
        if cfg.MODE != 'research':
            raise ValueError(
                'MIDDLE_SUPERVISION.BODY_ROTATION requires MODE research')
        if not ms.ENABLE:
            raise ValueError(
                'MIDDLE_SUPERVISION.BODY_ROTATION requires '
                'MIDDLE_SUPERVISION.ENABLE True')
        if str(ms.MODE) != 'multi_layer_projection':
            raise ValueError(
                'MIDDLE_SUPERVISION.BODY_ROTATION requires MODE '
                "'multi_layer_projection'")
        if list(ms.BLOCK_INDICES) != list(range(12)):
            raise ValueError(
                'MIDDLE_SUPERVISION.BODY_ROTATION requires '
                'BLOCK_INDICES [0..11] (MiDGeom-H layout)')
        if str(ms.DIRECTION_FRAME) != 'camera':
            raise ValueError(
                'MIDDLE_SUPERVISION.BODY_ROTATION requires '
                "DIRECTION_FRAME 'camera'")
        if str(ms.DIRECTION_LOSS) != 'gaussian_target':
            raise ValueError(
                'MIDDLE_SUPERVISION.BODY_ROTATION requires '
                "DIRECTION_LOSS 'gaussian_target'")
        if bool(ms.GRAD_PROJECTION):
            raise ValueError(
                'MIDDLE_SUPERVISION.BODY_ROTATION cannot be stacked '
                'with GRAD_PROJECTION')
        if bool(getattr(ms, 'COARSE_AUX', False)):
            raise ValueError(
                'MIDDLE_SUPERVISION.BODY_ROTATION cannot be stacked '
                'with MIDDLE_SUPERVISION.COARSE_AUX')
        if (cfg.MODEL.HEAD.NAMES != ['heatmap', 'geom_dir']
                or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap', 'geom_dir']):
            raise ValueError(
                'BODY_ROTATION expects MAIN/aux heads '
                "['heatmap', 'geom_dir']")
        if [float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS] != [1.0, 0.1]:
            raise ValueError(
                'BODY_ROTATION expects LOSS_FACTORS [1.0, 0.1]')
        if [int(v) for v in cfg.MODEL.HEAD.LOSS_NUMS] != [1, 1]:
            raise ValueError('BODY_ROTATION expects LOSS_NUMS [1, 1]')
        if (float(cfg.DATASET.SIGMA) != 2.0
                or not cfg.DATASET.UDP
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'BODY_ROTATION keeps SIGMA 2, UDP and '
                'REFLECT_KEYPOINTS False')

    if bool(getattr(ms, 'COARSE_AUX', False)):
        # MiDGeom-CoarseAux: only the original H recipe may replace the
        # geom_dir position/direction support with an energy-matched sigma=4
        # map.  Main heatmap, DARK and inference stay sigma=2.
        if cfg.MODE != 'research':
            raise ValueError(
                'MIDDLE_SUPERVISION.COARSE_AUX requires MODE research')
        if not ms.ENABLE:
            raise ValueError(
                'MIDDLE_SUPERVISION.COARSE_AUX requires '
                'MIDDLE_SUPERVISION.ENABLE True')
        if str(ms.MODE) != 'multi_layer_projection':
            raise ValueError(
                'MIDDLE_SUPERVISION.COARSE_AUX requires MODE '
                "'multi_layer_projection'")
        if list(ms.BLOCK_INDICES) != list(range(12)):
            raise ValueError(
                'MIDDLE_SUPERVISION.COARSE_AUX requires '
                'BLOCK_INDICES [0..11] (MiDGeom-H layout)')
        if str(ms.DIRECTION_FRAME) != 'camera':
            raise ValueError(
                'MIDDLE_SUPERVISION.COARSE_AUX requires '
                "DIRECTION_FRAME 'camera'")
        if str(ms.DIRECTION_LOSS) != 'gaussian_target':
            raise ValueError(
                'MIDDLE_SUPERVISION.COARSE_AUX requires '
                "DIRECTION_LOSS 'gaussian_target'")
        if bool(ms.GRAD_PROJECTION):
            raise ValueError(
                'MIDDLE_SUPERVISION.COARSE_AUX cannot be stacked '
                'with GRAD_PROJECTION')
        if bool(getattr(ms, 'BODY_ROTATION', False)):
            raise ValueError(
                'MIDDLE_SUPERVISION.COARSE_AUX cannot be stacked '
                'with MIDDLE_SUPERVISION.BODY_ROTATION')
        if (cfg.MODEL.HEAD.NAMES != ['heatmap', 'geom_dir']
                or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap', 'geom_dir']):
            raise ValueError(
                'COARSE_AUX expects MAIN/aux heads '
                "['heatmap', 'geom_dir']")
        if [float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS] != [1.0, 0.1]:
            raise ValueError(
                'COARSE_AUX expects LOSS_FACTORS [1.0, 0.1]')
        if [int(v) for v in cfg.MODEL.HEAD.LOSS_NUMS] != [1, 1]:
            raise ValueError('COARSE_AUX expects LOSS_NUMS [1, 1]')
        if (float(cfg.DATASET.SIGMA) != 2.0
                or not cfg.DATASET.UDP
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'COARSE_AUX keeps SIGMA 2, UDP and '
                'REFLECT_KEYPOINTS False')
        if (cfg.TRAIN.EFFICIENCY.TIMING
                or cfg.TRAIN.EFFICIENCY.LIMIT_WORKER_THREADS
                or cfg.TRAIN.EFFICIENCY.RC_KEEP_GPU
                or cfg.TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS):
            raise ValueError(
                'COARSE_AUX keeps TRAIN.EFFICIENCY TIMING, '
                'LIMIT_WORKER_THREADS, RC_KEEP_GPU and '
                'REUSE_HEAD_TARGETS False')

    if bool(getattr(cfg.MODEL.HEAD, 'R_DIRECTION_ENABLE', False)):
        if ('pair_direction' not in cfg.MODEL.HEAD.NAMES
                or 'pair_direction' not in cfg.MODEL.HEAD.LOSS_HEADS):
            raise ValueError(
                "R_DIRECTION_ENABLE requires head 'pair_direction' in "
                'MODEL.HEAD.NAMES and MODEL.HEAD.LOSS_HEADS')
    elif ('pair_direction' in cfg.MODEL.HEAD.NAMES
          or 'pair_direction' in cfg.MODEL.HEAD.LOSS_HEADS):
        raise ValueError(
            "head 'pair_direction' requires MODEL.HEAD.R_DIRECTION_ENABLE True")

    if bool(getattr(cfg.MODEL.HEAD, 'R_MIDPOINT_ONLY', False)):
        if ('pair_midpoint' not in cfg.MODEL.HEAD.NAMES
                or 'pair_midpoint' not in cfg.MODEL.HEAD.LOSS_HEADS):
            raise ValueError(
                "R_MIDPOINT_ONLY requires head 'pair_midpoint' in "
                'MODEL.HEAD.NAMES and MODEL.HEAD.LOSS_HEADS')
    elif ('pair_midpoint' in cfg.MODEL.HEAD.NAMES
          or 'pair_midpoint' in cfg.MODEL.HEAD.LOSS_HEADS):
        raise ValueError(
            "head 'pair_midpoint' requires MODEL.HEAD.R_MIDPOINT_ONLY True")

    if bool(getattr(cfg.MODEL.HEAD, 'ROTATION_PROJECTION_ENABLE', False)):
        # MiDGeom-RotationProjection keeps the original H recipe and only
        # changes the main heatmap training loss.
        if cfg.MODE != 'research':
            raise ValueError(
                'MODEL.HEAD.ROTATION_PROJECTION_ENABLE requires MODE research')
        if not ms.ENABLE:
            raise ValueError(
                'ROTATION_PROJECTION_ENABLE requires MIDDLE_SUPERVISION.ENABLE True')
        if str(ms.MODE) != 'multi_layer_projection':
            raise ValueError(
                "ROTATION_PROJECTION_ENABLE requires MODE "
                "'multi_layer_projection' (MiDGeom-H layout)")
        if list(ms.BLOCK_INDICES) != list(range(12)):
            raise ValueError(
                'ROTATION_PROJECTION_ENABLE requires BLOCK_INDICES [0..11]')
        if str(ms.DIRECTION_FRAME) != 'camera':
            raise ValueError(
                "ROTATION_PROJECTION_ENABLE requires DIRECTION_FRAME 'camera'")
        if str(ms.DIRECTION_LOSS) != 'gaussian_target':
            raise ValueError(
                "ROTATION_PROJECTION_ENABLE requires DIRECTION_LOSS "
                "'gaussian_target'")
        if bool(ms.GRAD_PROJECTION):
            raise ValueError(
                'ROTATION_PROJECTION_ENABLE cannot be stacked with '
                'GRAD_PROJECTION')
        if (cfg.MODEL.HEAD.NAMES != ['heatmap', 'geom_dir']
                or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap', 'geom_dir']):
            raise ValueError(
                "RotationProjection expects MAIN/aux heads "
                "['heatmap', 'geom_dir']")
        if [float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS] != [1.0, 0.1]:
            raise ValueError(
                'RotationProjection expects LOSS_FACTORS [1.0, 0.1]')
        if [int(v) for v in cfg.MODEL.HEAD.LOSS_NUMS] != [1, 1]:
            raise ValueError('RotationProjection expects LOSS_NUMS [1, 1]')
        if (cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose'
                or str(cfg.MODEL.HEAD.HEATMAP_FUSE) != 'none'
                or str(cfg.MODEL.HEAD.HEATMAP_LOSS) != 'mse'):
            raise ValueError(
                'RotationProjection keeps HEATMAP_ARCH vitpose, HEATMAP_FUSE '
                "none and HEATMAP_LOSS mse")
        if (bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_DIRECTION_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_DYNAMIC_POSITION', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_WITH_MIDGEOM_H', False))
                or bool(getattr(cfg.MODEL.HEAD, 'PAIR_RESIDUAL', False))
                or str(getattr(cfg.MODEL.HEAD, 'PAIR_VARIANT', 'none')) != 'none'):
            raise ValueError(
                'RotationProjection cannot be stacked with Pair-R, '
                'Pair-Direction, Pair-S, Pair-T, PairResidual, Pair-Split '
                'or Pair-Affine')
        if cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
            raise ValueError(
                'RotationProjection cannot be stacked with consistency or '
                'distillation')
        if (cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16'
                or cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError(
                'RotationProjection keeps the DeiT III ViT-S/16 backbone')
        heatmap_hw = [
            int(s / cfg.DATASET.OUTPUT_SIZE[0]) for s in cfg.DATASET.INPUT_SIZE]
        if (not cfg.DATASET.UDP or cfg.DATASET.NUM_KEYPOINTS != 11
                or list(cfg.DATASET.INPUT_SIZE) != [448, 448]
                or heatmap_hw != [112, 112]
                or float(cfg.DATASET.SIGMA) != 2.0
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'RotationProjection requires UDP, 11 keypoints, 448x448 input, '
                '112x112 heatmaps, SIGMA 2 and REFLECT_KEYPOINTS False')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError("RotationProjection keeps MODEL.NECK.NAME 'none'")
        if cfg.TRAIN.FREEZE_BACKBONE:
            raise ValueError('RotationProjection fine-tunes the full backbone')
        if cfg.MODEL.PRETRAIN_FILE:
            raise ValueError(
                'RotationProjection trains from the original pretrained '
                'backbone, not a full-model checkpoint')
        if cfg.TEST.HEAD != ['heatmap']:
            raise ValueError("RotationProjection keeps TEST.HEAD ['heatmap']")
        if cfg.TEST.POSE_PROTOCOL != 'spnv3' or cfg.TEST.PNP_RANSAC:
            raise ValueError(
                'RotationProjection keeps strict spnv3 and plain EPnP')

    cm = cfg.CROSS_MATCH
    if not isinstance(cm.ENABLE, bool):
        raise ValueError('CROSS_MATCH.ENABLE must be boolean')
    for key in ('TEMPERATURE', 'WEIGHT'):
        value = getattr(cm, key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(
                f'CROSS_MATCH.{key} must be a finite positive number')
    if cm.ENABLE:
        # MiDGeom-CrossMatch keeps the original MiDGeom-H recipe and adds only
        # the training-time cross-view matching loss on the main heatmap head.
        if cfg.MODE != 'research':
            raise ValueError('CROSS_MATCH.ENABLE requires MODE research')
        if 'ROTATION_COMPETITION' in cfg and bool(
                getattr(cfg.ROTATION_COMPETITION, 'ENABLE', False)):
            raise ValueError(
                'CROSS_MATCH.ENABLE cannot be stacked with '
                'ROTATION_COMPETITION.ENABLE')
        if not ms.ENABLE:
            raise ValueError(
                'CROSS_MATCH.ENABLE requires MIDDLE_SUPERVISION.ENABLE True')
        if str(ms.MODE) != 'multi_layer_projection':
            raise ValueError(
                "CROSS_MATCH.ENABLE requires MIDDLE_SUPERVISION.MODE "
                "'multi_layer_projection' (MiDGeom-H layout)")
        if list(ms.BLOCK_INDICES) != list(range(12)):
            raise ValueError(
                'CROSS_MATCH.ENABLE requires BLOCK_INDICES [0..11] '
                '(MiDGeom-H layout)')
        if str(ms.DIRECTION_FRAME) != 'camera':
            raise ValueError(
                "CROSS_MATCH.ENABLE requires DIRECTION_FRAME 'camera'")
        if str(ms.DIRECTION_LOSS) != 'gaussian_target':
            raise ValueError(
                "CROSS_MATCH.ENABLE requires DIRECTION_LOSS 'gaussian_target'")
        if bool(ms.GRAD_PROJECTION) or bool(
                getattr(ms, 'STRUCTURAL_DIRECTION', False)):
            raise ValueError(
                'CROSS_MATCH.ENABLE cannot be stacked with GRAD_PROJECTION or '
                'STRUCTURAL_DIRECTION')
        if (cfg.MODEL.HEAD.NAMES != ['heatmap', 'geom_dir']
                or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap', 'geom_dir']):
            raise ValueError(
                "CROSS_MATCH.ENABLE expects MAIN/aux heads "
                "['heatmap', 'geom_dir']")
        if [float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS] != [1.0, 0.1]:
            raise ValueError('CROSS_MATCH.ENABLE expects LOSS_FACTORS [1.0, 0.1]')
        if [int(v) for v in cfg.MODEL.HEAD.LOSS_NUMS] != [1, 1]:
            raise ValueError('CROSS_MATCH.ENABLE expects LOSS_NUMS [1, 1]')
        if (cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose'
                or str(cfg.MODEL.HEAD.HEATMAP_FUSE) != 'none'
                or str(cfg.MODEL.HEAD.HEATMAP_LOSS) != 'mse'
                or float(cfg.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT) != 1.0):
            raise ValueError(
                'CROSS_MATCH.ENABLE keeps the original ViTPose main head '
                '(HEATMAP_ARCH vitpose, HEATMAP_FUSE none, HEATMAP_LOSS mse, '
                'ATTACHMENT_LOSS_WEIGHT 1.0)')
        if (bool(getattr(rh, 'R_ENABLE', False))
                or bool(getattr(rh, 'R_DIRECTION_ENABLE', False))
                or bool(getattr(rh, 'R_DYNAMIC_POSITION', False))
                or bool(getattr(rh, 'R_WITH_MIDGEOM_H', False))
                or bool(getattr(rh, 'R_TRANSPORT_ENABLE', False))
                or bool(getattr(rh, 'R_COMPLEMENT_ENABLE', False))
                or bool(getattr(rh, 'R_MIDPOINT_ONLY', False))
                or bool(getattr(rh, 'PAIR_RESIDUAL', False))
                or bool(getattr(rh, 'DETAIL_ENABLE', False))
                or bool(getattr(rh, 'ROTATION_PROJECTION_ENABLE', False))
                or str(getattr(rh, 'PAIR_VARIANT', 'none')) != 'none'):
            raise ValueError(
                'CROSS_MATCH.ENABLE cannot be stacked with Pair-R / Pair-S / '
                'Pair-T / Pair-Direction / PairResidual / Pair-Split / '
                'Pair-Affine / Detail / RotationProjection')
        if bool(getattr(cfg.CAD_FEEDBACK, 'ENABLE', False)) \
                or bool(getattr(cfg.CAD_READOUT, 'ENABLE', False)):
            raise ValueError(
                'CROSS_MATCH.ENABLE cannot be stacked with CAD_FEEDBACK or '
                'CAD_READOUT')
        if cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
            raise ValueError(
                'CROSS_MATCH.ENABLE cannot be stacked with consistency or '
                'distillation')
        if bool(getattr(cfg.AUGMENT.FOURIER_MIX, 'ENABLE', False)):
            raise ValueError(
                'CROSS_MATCH.ENABLE cannot be stacked with FOURIER_MIX')
        if cfg.ODR.MIN_ENTROPY:
            raise ValueError('CROSS_MATCH.ENABLE does not use the legacy ODR switch')
        if (cfg.TEST.ENSEMBLE_MODELS or cfg.TEST.ENSEMBLE_DIAGNOSTIC
                or cfg.TEST.PROBE_ENABLE):
            raise ValueError(
                'CROSS_MATCH.ENABLE is single-model, single-forward; no '
                'ensemble, probe or TTA')
        if (cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16'
                or cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError(
                'CROSS_MATCH.ENABLE keeps the DeiT III ViT-S/16 backbone')
        heatmap_hw = [
            int(s / cfg.DATASET.OUTPUT_SIZE[0]) for s in cfg.DATASET.INPUT_SIZE]
        if (not cfg.DATASET.UDP or cfg.DATASET.NUM_KEYPOINTS != 11
                or list(cfg.DATASET.INPUT_SIZE) != [448, 448]
                or list(cfg.DATASET.OUTPUT_SIZE) != [4]
                or heatmap_hw != [112, 112]
                or float(cfg.DATASET.SIGMA) != 2.0
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'CROSS_MATCH.ENABLE requires UDP, 11 keypoints, 448x448 input, '
                'stride-4 112x112 targets, SIGMA 2 and REFLECT_KEYPOINTS False')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError("CROSS_MATCH.ENABLE keeps MODEL.NECK.NAME 'none'")
        if cfg.TRAIN.FREEZE_BACKBONE:
            raise ValueError('CROSS_MATCH.ENABLE fine-tunes the full backbone')
        if cfg.MODEL.PRETRAIN_FILE:
            raise ValueError(
                'CROSS_MATCH.ENABLE trains from the original pretrained '
                'backbone, not a full-model checkpoint')
        if cfg.TEST.HEAD != ['heatmap']:
            raise ValueError("CROSS_MATCH.ENABLE keeps TEST.HEAD ['heatmap']")
        if cfg.TEST.POSE_PROTOCOL != 'spnv3' or cfg.TEST.PNP_RANSAC:
            raise ValueError(
                'CROSS_MATCH.ENABLE keeps strict spnv3 and plain EPnP')

    rc = cfg.ROTATION_COMPETITION
    if not isinstance(rc.ENABLE, bool):
        raise ValueError('ROTATION_COMPETITION.ENABLE must be boolean')
    for key in ('TEMPERATURE', 'WEIGHT'):
        value = getattr(rc, key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(
                f'ROTATION_COMPETITION.{key} must be a finite positive number')
    if rc.ENABLE:
        # MiDGeom-RotationCompetition keeps the original MiDGeom-H recipe and
        # only changes the main heatmap head (image-conditioned orientation
        # discrimination + multiplicative channel modulation).
        if cfg.MODE != 'research':
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE requires MODE research')
        if (getattr(cfg, 'CROSS_MATCH', None) is not None
                and bool(getattr(cfg.CROSS_MATCH, 'ENABLE', False))):
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE cannot be stacked with '
                'CROSS_MATCH.ENABLE')
        if not ms.ENABLE:
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE requires '
                'MIDDLE_SUPERVISION.ENABLE True')
        if str(ms.MODE) != 'multi_layer_projection':
            raise ValueError(
                "ROTATION_COMPETITION.ENABLE requires MIDDLE_SUPERVISION.MODE "
                "'multi_layer_projection' (MiDGeom-H layout)")
        if list(ms.BLOCK_INDICES) != list(range(12)):
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE requires BLOCK_INDICES [0..11] '
                '(MiDGeom-H layout)')
        if str(ms.DIRECTION_FRAME) != 'camera':
            raise ValueError(
                "ROTATION_COMPETITION.ENABLE requires DIRECTION_FRAME 'camera'")
        if str(ms.DIRECTION_LOSS) != 'gaussian_target':
            raise ValueError(
                "ROTATION_COMPETITION.ENABLE requires DIRECTION_LOSS "
                "'gaussian_target'")
        if bool(ms.GRAD_PROJECTION) or bool(
                getattr(ms, 'STRUCTURAL_DIRECTION', False)):
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE cannot be stacked with '
                'GRAD_PROJECTION or STRUCTURAL_DIRECTION')
        if (cfg.MODEL.HEAD.NAMES != ['heatmap', 'geom_dir']
                or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap', 'geom_dir']):
            raise ValueError(
                "ROTATION_COMPETITION.ENABLE expects MAIN/aux heads "
                "['heatmap', 'geom_dir']")
        if [float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS] != [1.0, 0.1]:
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE expects LOSS_FACTORS [1.0, 0.1]')
        if [int(v) for v in cfg.MODEL.HEAD.LOSS_NUMS] != [1, 1]:
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE expects LOSS_NUMS [1, 1]')
        if (cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose'
                or str(cfg.MODEL.HEAD.HEATMAP_FUSE) != 'none'
                or str(cfg.MODEL.HEAD.HEATMAP_LOSS) != 'mse'
                or float(cfg.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT) != 1.0):
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE keeps the original ViTPose main '
                'head (HEATMAP_ARCH vitpose, HEATMAP_FUSE none, '
                'HEATMAP_LOSS mse, ATTACHMENT_LOSS_WEIGHT 1.0)')
        if (bool(getattr(rh, 'R_ENABLE', False))
                or bool(getattr(rh, 'R_DIRECTION_ENABLE', False))
                or bool(getattr(rh, 'R_DYNAMIC_POSITION', False))
                or bool(getattr(rh, 'R_WITH_MIDGEOM_H', False))
                or bool(getattr(rh, 'R_TRANSPORT_ENABLE', False))
                or bool(getattr(rh, 'R_COMPLEMENT_ENABLE', False))
                or bool(getattr(rh, 'R_MIDPOINT_ONLY', False))
                or bool(getattr(rh, 'PAIR_RESIDUAL', False))
                or bool(getattr(rh, 'DETAIL_ENABLE', False))
                or bool(getattr(rh, 'ROTATION_PROJECTION_ENABLE', False))
                or str(getattr(rh, 'PAIR_VARIANT', 'none')) != 'none'):
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE cannot be stacked with Pair-R / '
                'Pair-S / Pair-T / Pair-Direction / PairResidual / Pair-Split / '
                'Pair-Affine / Detail / RotationProjection')
        if bool(getattr(cfg.CAD_FEEDBACK, 'ENABLE', False)) \
                or bool(getattr(cfg.CAD_READOUT, 'ENABLE', False)):
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE cannot be stacked with '
                'CAD_FEEDBACK or CAD_READOUT')
        if cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE cannot be stacked with '
                'consistency or distillation')
        if bool(getattr(cfg.AUGMENT.FOURIER_MIX, 'ENABLE', False)):
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE cannot be stacked with FOURIER_MIX')
        if cfg.ODR.MIN_ENTROPY:
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE does not use the legacy ODR switch')
        if (cfg.TEST.ENSEMBLE_MODELS or cfg.TEST.ENSEMBLE_DIAGNOSTIC
                or cfg.TEST.PROBE_ENABLE):
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE is single-model, single-forward; '
                'no ensemble, probe or TTA')
        if (cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16'
                or cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE keeps the DeiT III ViT-S/16 '
                'backbone')
        heatmap_hw = [
            int(s / cfg.DATASET.OUTPUT_SIZE[0]) for s in cfg.DATASET.INPUT_SIZE]
        if (not cfg.DATASET.UDP or cfg.DATASET.NUM_KEYPOINTS != 11
                or list(cfg.DATASET.INPUT_SIZE) != [448, 448]
                or list(cfg.DATASET.OUTPUT_SIZE) != [4]
                or heatmap_hw != [112, 112]
                or float(cfg.DATASET.SIGMA) != 2.0
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE requires UDP, 11 keypoints, '
                '448x448 input, stride-4 112x112 targets, SIGMA 2 and '
                'REFLECT_KEYPOINTS False')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError(
                "ROTATION_COMPETITION.ENABLE keeps MODEL.NECK.NAME 'none'")
        if cfg.TRAIN.FREEZE_BACKBONE:
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE fine-tunes the full backbone')
        if cfg.MODEL.PRETRAIN_FILE:
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE trains from the original '
                'pretrained backbone, not a full-model checkpoint')
        if cfg.TEST.HEAD != ['heatmap']:
            raise ValueError(
                "ROTATION_COMPETITION.ENABLE keeps TEST.HEAD ['heatmap']")
        if cfg.TEST.POSE_PROTOCOL != 'spnv3' or cfg.TEST.PNP_RANSAC:
            raise ValueError(
                'ROTATION_COMPETITION.ENABLE keeps strict spnv3 and plain EPnP')

    cad = cfg.CAD_FEEDBACK
    if not isinstance(cad.ENABLE, bool):
        raise ValueError('CAD_FEEDBACK.ENABLE must be boolean')
    if not isinstance(cad.DECOUPLE_READOUT, bool):
        raise ValueError('CAD_FEEDBACK.DECOUPLE_READOUT must be boolean')
    if cad.DECOUPLE_READOUT and not cad.ENABLE:
        raise ValueError(
            'CAD_FEEDBACK.DECOUPLE_READOUT requires CAD_FEEDBACK.ENABLE True')
    if not isinstance(cad.READOUT, str) or cad.READOUT not in ('fc', 'voting'):
        raise ValueError("CAD_FEEDBACK.READOUT must be 'fc' or 'voting'")
    if cad.READOUT != 'fc' and not cad.ENABLE:
        raise ValueError(
            "CAD_FEEDBACK.READOUT 'voting' requires CAD_FEEDBACK.ENABLE True")
    if cad.READOUT == 'voting' and cad.DECOUPLE_READOUT:
        raise ValueError(
            'CAD_FEEDBACK.READOUT voting cannot be stacked with '
            'DECOUPLE_READOUT')
    if isinstance(cad.READOUT_GRAD_SCALE, bool):
        raise ValueError(
            'CAD_FEEDBACK.READOUT_GRAD_SCALE must be a finite float in [0, 1]')
    try:
        readout_grad_scale = float(cad.READOUT_GRAD_SCALE)
    except (TypeError, ValueError):
        raise ValueError(
            'CAD_FEEDBACK.READOUT_GRAD_SCALE must be a finite float in [0, 1]')
    if (not math.isfinite(readout_grad_scale)
            or not 0.0 <= readout_grad_scale <= 1.0):
        raise ValueError(
            'CAD_FEEDBACK.READOUT_GRAD_SCALE must be a finite float in [0, 1]')
    if readout_grad_scale != 1.0:
        if not cad.ENABLE:
            raise ValueError(
                'CAD_FEEDBACK.READOUT_GRAD_SCALE != 1.0 requires '
                'CAD_FEEDBACK.ENABLE True')
        if cad.READOUT != 'fc':
            raise ValueError(
                'CAD_FEEDBACK.READOUT_GRAD_SCALE != 1.0 requires '
                "CAD_FEEDBACK.READOUT 'fc'")
        if cad.DECOUPLE_READOUT:
            raise ValueError(
                'CAD_FEEDBACK.READOUT_GRAD_SCALE != 1.0 cannot be stacked '
                'with CAD_FEEDBACK.DECOUPLE_READOUT True')
    if cad.ENABLE:
        # MiDGeom-CADFeedback: only the original MiDGeom-H layout plus the
        # single inter-block feedback module; no other research branch stacks.
        if cfg.MODE != 'research':
            raise ValueError('CAD_FEEDBACK.ENABLE requires MODE research')
        if not ms.ENABLE:
            raise ValueError('CAD_FEEDBACK.ENABLE requires MIDDLE_SUPERVISION.ENABLE True')
        if str(ms.MODE) != 'multi_layer_projection':
            raise ValueError(
                "CAD_FEEDBACK.ENABLE requires MIDDLE_SUPERVISION.MODE "
                "'multi_layer_projection'")
        if list(ms.BLOCK_INDICES) != list(range(12)):
            raise ValueError(
                'CAD_FEEDBACK.ENABLE requires MIDDLE_SUPERVISION.BLOCK_INDICES [0..11]')
        if str(ms.DIRECTION_FRAME) != 'camera':
            raise ValueError(
                "CAD_FEEDBACK.ENABLE requires DIRECTION_FRAME 'camera'")
        if str(ms.DIRECTION_LOSS) != 'gaussian_target':
            raise ValueError(
                "CAD_FEEDBACK.ENABLE requires DIRECTION_LOSS 'gaussian_target'")
        if bool(ms.GRAD_PROJECTION):
            raise ValueError(
                'CAD_FEEDBACK.ENABLE cannot be stacked with GRAD_PROJECTION')
        if (cfg.MODEL.HEAD.NAMES != ['heatmap', 'geom_dir']
                or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap', 'geom_dir']):
            raise ValueError(
                "CAD_FEEDBACK expects MAIN/aux heads ['heatmap', 'geom_dir']")
        if [float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS] != [1.0, 0.1]:
            raise ValueError('CAD_FEEDBACK expects LOSS_FACTORS [1.0, 0.1]')
        if [int(v) for v in cfg.MODEL.HEAD.LOSS_NUMS] != [1, 1]:
            raise ValueError('CAD_FEEDBACK expects LOSS_NUMS [1, 1]')
        if (cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose'
                or str(cfg.MODEL.HEAD.HEATMAP_FUSE) != 'none'
                or str(cfg.MODEL.HEAD.HEATMAP_LOSS) != 'mse'
                or float(cfg.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT) != 1.0):
            raise ValueError(
                'CAD_FEEDBACK keeps HEATMAP_ARCH vitpose, HEATMAP_FUSE none, '
                'HEATMAP_LOSS mse and ATTACHMENT_LOSS_WEIGHT 1.0')
        if (bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_DIRECTION_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_TRANSPORT_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_COMPLEMENT_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_MIDPOINT_ONLY', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_DYNAMIC_POSITION', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_WITH_MIDGEOM_H', False))
                or bool(getattr(cfg.MODEL.HEAD, 'PAIR_RESIDUAL', False))
                or bool(getattr(cfg.MODEL.HEAD, 'ROTATION_PROJECTION_ENABLE', False))
                or str(getattr(cfg.MODEL.HEAD, 'PAIR_VARIANT', 'none')) != 'none'):
            raise ValueError(
                'CAD_FEEDBACK cannot be stacked with Pair-R / Pair-S / Pair-T / '
                'Pair-Direction / PairResidual / Pair-Split / Pair-Affine / '
                'RotationProjection')
        if cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
            raise ValueError(
                'CAD_FEEDBACK cannot be stacked with consistency or distillation')
        if (cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16'
                or cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError('CAD_FEEDBACK keeps the DeiT III ViT-S/16 backbone')
        if (not cfg.DATASET.UDP or cfg.DATASET.NUM_KEYPOINTS != 11
                or list(cfg.DATASET.INPUT_SIZE) != [448, 448]
                or list(cfg.DATASET.OUTPUT_SIZE) != [4]
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'CAD_FEEDBACK requires UDP, 11 keypoints, 448x448 input, '
                'stride-4 targets and REFLECT_KEYPOINTS False')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError("CAD_FEEDBACK keeps MODEL.NECK.NAME 'none'")
        if cfg.TRAIN.FREEZE_BACKBONE:
            raise ValueError('CAD_FEEDBACK fine-tunes the full backbone')
        if cfg.MODEL.PRETRAIN_FILE:
            raise ValueError(
                'CAD_FEEDBACK trains from the original pretrained backbone, '
                'not a full-model checkpoint')
        if cfg.TEST.HEAD != ['heatmap']:
            raise ValueError("CAD_FEEDBACK keeps TEST.HEAD ['heatmap']")
        if cfg.TEST.POSE_PROTOCOL != 'spnv3' or cfg.TEST.PNP_RANSAC:
            raise ValueError('CAD_FEEDBACK keeps strict spnv3 and plain EPnP')

    cad_readout = cfg.CAD_READOUT
    if not isinstance(cad_readout.ENABLE, bool):
        raise ValueError('CAD_READOUT.ENABLE must be boolean')
    if cad_readout.ENABLE:
        # MiDGeom-CADReadout: MiDGeom-H plus one independent training-only
        # Block 8 readout head; no other research branch stacks.
        if cfg.MODE != 'research':
            raise ValueError('CAD_READOUT.ENABLE requires MODE research')
        if not ms.ENABLE:
            raise ValueError(
                'CAD_READOUT.ENABLE requires MIDDLE_SUPERVISION.ENABLE True')
        if str(ms.MODE) != 'multi_layer_projection':
            raise ValueError(
                "CAD_READOUT.ENABLE requires MIDDLE_SUPERVISION.MODE "
                "'multi_layer_projection' (MiDGeom-H layout)")
        if list(ms.BLOCK_INDICES) != list(range(12)):
            raise ValueError(
                'CAD_READOUT.ENABLE requires MIDDLE_SUPERVISION.BLOCK_INDICES '
                '[0..11] (MiDGeom-H layout)')
        if str(ms.DIRECTION_FRAME) != 'camera':
            raise ValueError(
                "CAD_READOUT.ENABLE requires DIRECTION_FRAME 'camera'")
        if str(ms.DIRECTION_LOSS) != 'gaussian_target':
            raise ValueError(
                "CAD_READOUT.ENABLE requires DIRECTION_LOSS 'gaussian_target'")
        if bool(ms.GRAD_PROJECTION) or bool(
                getattr(ms, 'STRUCTURAL_DIRECTION', False)):
            raise ValueError(
                'CAD_READOUT.ENABLE cannot be stacked with GRAD_PROJECTION or '
                'STRUCTURAL_DIRECTION')
        if cad.ENABLE:
            raise ValueError(
                'CAD_READOUT.ENABLE cannot be stacked with CAD_FEEDBACK.ENABLE')
        if (cfg.MODEL.HEAD.NAMES != ['heatmap', 'geom_dir', 'cad_readout']
                or cfg.MODEL.HEAD.LOSS_HEADS
                != ['heatmap', 'geom_dir', 'cad_readout']):
            raise ValueError(
                "CAD_READOUT.ENABLE expects MAIN/aux heads "
                "['heatmap', 'geom_dir', 'cad_readout']")
        if ([float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS]
                != [1.0, 0.1, 0.1]):
            raise ValueError(
                'CAD_READOUT.ENABLE expects LOSS_FACTORS [1.0, 0.1, 0.1]')
        if [int(v) for v in cfg.MODEL.HEAD.LOSS_NUMS] != [1, 1, 1]:
            raise ValueError(
                'CAD_READOUT.ENABLE expects LOSS_NUMS [1, 1, 1]')
        if (cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose'
                or str(cfg.MODEL.HEAD.HEATMAP_FUSE) != 'none'
                or str(cfg.MODEL.HEAD.HEATMAP_LOSS) != 'mse'
                or float(cfg.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT) != 1.0):
            raise ValueError(
                'CAD_READOUT keeps HEATMAP_ARCH vitpose, HEATMAP_FUSE none, '
                'HEATMAP_LOSS mse and ATTACHMENT_LOSS_WEIGHT 1.0')
        if (bool(getattr(rh, 'R_ENABLE', False))
                or bool(getattr(rh, 'R_DIRECTION_ENABLE', False))
                or bool(getattr(rh, 'R_TRANSPORT_ENABLE', False))
                or bool(getattr(rh, 'R_COMPLEMENT_ENABLE', False))
                or bool(getattr(rh, 'R_MIDPOINT_ONLY', False))
                or bool(getattr(rh, 'R_DYNAMIC_POSITION', False))
                or bool(getattr(rh, 'R_WITH_MIDGEOM_H', False))
                or bool(getattr(rh, 'PAIR_RESIDUAL', False))
                or bool(getattr(rh, 'ROTATION_PROJECTION_ENABLE', False))
                or bool(getattr(rh, 'DETAIL_ENABLE', False))
                or str(getattr(rh, 'PAIR_VARIANT', 'none')) != 'none'):
            raise ValueError(
                'CAD_READOUT cannot be stacked with Pair-R / Pair-S / Pair-T / '
                'Pair-Direction / PairMidpoint / PairResidual / Pair-Split / '
                'Pair-Affine / RotationProjection / Detail')
        if cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
            raise ValueError(
                'CAD_READOUT cannot be stacked with consistency or distillation')
        if (cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16'
                or cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError(
                'CAD_READOUT keeps the DeiT III ViT-S/16 backbone')
        if (not cfg.DATASET.UDP or cfg.DATASET.NUM_KEYPOINTS != 11
                or list(cfg.DATASET.INPUT_SIZE) != [448, 448]
                or list(cfg.DATASET.OUTPUT_SIZE) != [4]
                or cfg.DATASET.ROI.REFLECT_KEYPOINTS):
            raise ValueError(
                'CAD_READOUT requires UDP, 11 keypoints, 448x448 input, '
                'stride-4 targets and REFLECT_KEYPOINTS False')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError("CAD_READOUT keeps MODEL.NECK.NAME 'none'")
        if cfg.TRAIN.FREEZE_BACKBONE:
            raise ValueError('CAD_READOUT fine-tunes the full backbone')
        if cfg.MODEL.PRETRAIN_FILE:
            raise ValueError(
                'CAD_READOUT trains from the original pretrained backbone, '
                'not a full-model checkpoint')
        if cfg.TEST.HEAD != ['heatmap']:
            raise ValueError("CAD_READOUT keeps TEST.HEAD ['heatmap']")
        if cfg.TEST.POSE_PROTOCOL != 'spnv3' or cfg.TEST.PNP_RANSAC:
            raise ValueError(
                'CAD_READOUT keeps strict spnv3 and plain EPnP')
    else:
        if ('cad_readout' in cfg.MODEL.HEAD.NAMES
                or 'cad_readout' in cfg.MODEL.HEAD.LOSS_HEADS):
            raise ValueError(
                "head 'cad_readout' requires CAD_READOUT.ENABLE True")

    # Dense P block checks (defaults must stay valid for every historical config).
    dense = cfg.DENSE
    if not isinstance(dense.MESH, str) or not dense.MESH.strip():
        raise ValueError('DENSE.MESH must be a non-empty path')
    if dense.MESH_SHA256:
        sha = str(dense.MESH_SHA256).strip().lower()
        if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
            raise ValueError('DENSE.MESH_SHA256 must be a 64-character hex digest or empty')
    if isinstance(dense.NUM_ANCHORS, bool) or not isinstance(dense.NUM_ANCHORS, int) or dense.NUM_ANCHORS < 1:
        raise ValueError('DENSE.NUM_ANCHORS must be a positive integer')
    if isinstance(dense.SAMPLE_POINTS, bool) or not isinstance(dense.SAMPLE_POINTS, int) or dense.SAMPLE_POINTS < dense.NUM_ANCHORS:
        raise ValueError('DENSE.SAMPLE_POINTS must be an integer >= NUM_ANCHORS')
    if isinstance(dense.ASSET_SEED, bool) or not isinstance(dense.ASSET_SEED, int):
        raise ValueError('DENSE.ASSET_SEED must be an integer')
    if not 0.0 < float(dense.MIN_RADIUS) < 1.0:
        raise ValueError('DENSE.MIN_RADIUS must be in (0, 1) metres')
    if int(dense.HEAD_CHANNELS) < 1:
        raise ValueError('DENSE.HEAD_CHANNELS must be positive')
    if float(dense.LOSS_BETA) <= 0.0:
        raise ValueError('DENSE.LOSS_BETA must be positive')
    if not 0.0 < float(dense.FG_THRESHOLD) < 1.0:
        raise ValueError('DENSE.FG_THRESHOLD must be in (0, 1)')
    if int(dense.MAX_CANDIDATES) < 1:
        raise ValueError('DENSE.MAX_CANDIDATES must be positive')
    if int(dense.TOPK) < 1:
        raise ValueError('DENSE.TOPK must be positive')
    if int(dense.RANSAC_ITERS) < 1:
        raise ValueError('DENSE.RANSAC_ITERS must be positive')
    if not 0.0 < float(dense.RANSAC_CONFIDENCE) < 1.0:
        raise ValueError('DENSE.RANSAC_CONFIDENCE must be in (0, 1)')
    if float(dense.REPROJ_PX) <= 0.0:
        raise ValueError('DENSE.REPROJ_PX must be positive')
    if int(dense.MIN_CORRESPONDENCES) < 6:
        raise ValueError('DENSE.MIN_CORRESPONDENCES must be >= 6')
    if int(dense.MIN_INLIERS) < 6:
        raise ValueError('DENSE.MIN_INLIERS must be >= 6')
    if int(dense.LM_MAX_ITERS) < 1:
        raise ValueError('DENSE.LM_MAX_ITERS must be positive')

    # Model-design permission.  The registry names are imported lazily so the
    # config module stays importable without torch.
    from nets import BACKBONES, BASELINE_BACKBONES, HEADS, NECKS, LOSSES

    if cfg.MODE == 'baseline':
        # Frozen zznet-S recipe: one DeiT III ViT-S/16, one heatmap head, one
        # loss weight, no neck and the pinned 'mse' loss.
        if cfg.MODEL.BACKBONE.NAME not in BASELINE_BACKBONES:
            raise ValueError('MODE=baseline keeps the pinned ViT-S/16 or ViT-B/16 backbone')
        if cfg.MODEL.HEAD.NAMES != ['heatmap'] or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap']:
            raise ValueError('Only a single heatmap head is supported in MODE=baseline')
        if cfg.MODEL.HEAD.LOSS_FACTORS != [1.0]:
            raise ValueError('MODE=baseline uses a single heatmap loss weight')
        if cfg.MODEL.HEAD.HEATMAP_LOSS != 'mse':
            raise ValueError("MODE=baseline uses the 'mse' heatmap loss")
        if float(cfg.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT) != 1.0:
            raise ValueError('MODE=baseline uses ATTACHMENT_LOSS_WEIGHT 1.0')
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError("MODE=baseline has no neck (MODEL.NECK.NAME must be 'none')")
        if (cfg.MODEL.HEAD.AUX_CHANNELS, cfg.MODEL.HEAD.AUX_CLASSES) != (128, 1):
            raise ValueError('MODE=baseline has no auxiliary heads')
        if str(getattr(cfg.MODEL.HEAD, 'PAIR_VARIANT', 'none')) != 'none':
            raise ValueError("MODE=baseline keeps MODEL.HEAD.PAIR_VARIANT 'none'")
        if bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False)):
            raise ValueError('MODE=baseline keeps MODEL.HEAD.R_ENABLE False')
        if bool(getattr(cfg.MODEL.HEAD, 'R_DIRECTION_ENABLE', False)):
            raise ValueError('MODE=baseline keeps MODEL.HEAD.R_DIRECTION_ENABLE False')
        if bool(getattr(cfg.MODEL.HEAD, 'R_TRANSPORT_ENABLE', False)):
            raise ValueError('MODE=baseline keeps MODEL.HEAD.R_TRANSPORT_ENABLE False')
        if bool(getattr(cfg.MODEL.HEAD, 'R_COMPLEMENT_ENABLE', False)):
            raise ValueError('MODE=baseline keeps MODEL.HEAD.R_COMPLEMENT_ENABLE False')
        if bool(getattr(cfg.MODEL.HEAD, 'R_MIDPOINT_ONLY', False)):
            raise ValueError('MODE=baseline keeps MODEL.HEAD.R_MIDPOINT_ONLY False')
        if bool(getattr(cfg.MODEL.HEAD, 'ROTATION_PROJECTION_ENABLE', False)):
            raise ValueError(
                'MODE=baseline keeps MODEL.HEAD.ROTATION_PROJECTION_ENABLE False')
        if bool(getattr(cfg.MODEL.HEAD, 'PAIR_RESIDUAL', False)):
            raise ValueError('MODE=baseline keeps MODEL.HEAD.PAIR_RESIDUAL False')
    elif cfg.MODE == 'research':
        # Research: open model and training design, keep the evaluation protocol.
        if cfg.TEST.POSE_PROTOCOL != 'spnv3':
            raise ValueError('MODE=research keeps the strict spnv3 evaluation protocol')
        if cfg.TEST.ENSEMBLE_MODELS or cfg.TEST.ENSEMBLE_DIAGNOSTIC:
            raise ValueError('MODE=research reports single-model results; '
                             'heatmap ensembles stay a baseline diagnostic')
        if cfg.TEST.PROBE_ENABLE:
            raise ValueError('MODE=research reported runs keep TEST.PROBE_ENABLE False; '
                             'HIL is not a probe for method selection')
        if cfg.ODR.MIN_ENTROPY:
            raise ValueError('MODE=research does not use the legacy ODR switch')
        if (cfg.TRAIN.TRAIN_CSV != 'synthetic/labels/train.csv'
                or cfg.TRAIN.VAL_CSV != 'synthetic/labels/validation.csv'):
            raise ValueError('MODE=research trains and validates on the synthetic splits')
        if cfg.MODEL.BACKBONE.NAME not in BACKBONES:
            raise ValueError(
                f'unknown backbone; registered: {sorted(BACKBONES)}. Add a new '
                'backbone with nets.backbones.register_backbone.')
        if cfg.MODEL.NECK.NAME not in NECKS:
            raise ValueError(f'unknown MODEL.NECK.NAME; available: {sorted(NECKS)}')
        if 'dense' in cfg.MODEL.HEAD.NAMES or 'dense' in cfg.MODEL.HEAD.LOSS_HEADS:
            raise ValueError("head 'dense' requires MODE=dense")
        if cfg.MODEL.HEAD.NAMES.count('heatmap') != 1:
            raise ValueError('MODE=research needs exactly one heatmap head')
        if len(set(cfg.MODEL.HEAD.NAMES)) != len(cfg.MODEL.HEAD.NAMES):
            raise ValueError('MODE=research head names must be unique')
        unknown = [h for h in cfg.MODEL.HEAD.NAMES if h not in HEADS]
        if unknown:
            raise ValueError(f'unknown heads {unknown}; available: {sorted(HEADS)}')
        unknown = [h for h in cfg.MODEL.HEAD.LOSS_HEADS if h not in HEADS]
        if unknown:
            raise ValueError(f'unknown supervised heads {unknown}; available: {sorted(HEADS)}')
        missing = [h for h in cfg.MODEL.HEAD.LOSS_HEADS if h not in cfg.MODEL.HEAD.NAMES]
        if missing:
            raise ValueError(f'supervised heads not built: {missing}')
        if 'heatmap' not in cfg.MODEL.HEAD.LOSS_HEADS:
            raise ValueError('the heatmap head must be supervised')
        if len(cfg.MODEL.HEAD.LOSS_FACTORS) != len(cfg.MODEL.HEAD.LOSS_HEADS):
            raise ValueError('LOSS_FACTORS must align with LOSS_HEADS')
        if len(cfg.MODEL.HEAD.LOSS_NUMS) != len(cfg.MODEL.HEAD.LOSS_HEADS):
            raise ValueError('LOSS_NUMS must align with LOSS_HEADS')
        if cfg.MODEL.HEAD.HEATMAP_LOSS not in LOSSES:
            raise ValueError(f'unknown heatmap loss; available: {sorted(LOSSES)}')
        if (cfg.MODEL.BACKBONE.NAME == 'vitpose_vits16'
                and cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError(
                'vitpose_vits16 stays the pinned DeiT III S; use the generic '
                "'vitpose_vit' entry for another timm ViT")
    else:
        # Dense P: separate single-head surface-fragment front end and solver
        # extension under the same GT RoI; the spnv3 main table is untouched.
        if cfg.TEST.POSE_PROTOCOL != 'dense_pnp':
            raise ValueError("MODE=dense requires TEST.POSE_PROTOCOL 'dense_pnp'")
        if cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16':
            raise ValueError('MODE=dense keeps the pinned DeiT III ViT-S/16 backbone')
        if (cfg.MODEL.BACKBONE.VIT_BACKEND != 'timm'
                or cfg.MODEL.BACKBONE.VIT_MODEL_NAME != 'deit3_small_patch16_224'):
            raise ValueError('MODE=dense requires timm deit3_small_patch16_224')
        if not str(cfg.MODEL.BACKBONE.PRETRAINED) or not str(
                cfg.MODEL.BACKBONE.PRETRAINED).endswith(('.pth', '.safetensors')):
            raise ValueError('MODE=dense requires the pinned DeiT III S pretrained file')
        if cfg.MODEL.HEAD.NAMES != ['dense'] or cfg.MODEL.HEAD.LOSS_HEADS != ['dense']:
            raise ValueError("MODE=dense uses exactly one 'dense' head")
        if cfg.MODEL.HEAD.LOSS_FACTORS != [1.0] or cfg.MODEL.HEAD.LOSS_NUMS != [1]:
            raise ValueError('MODE=dense uses LOSS_FACTORS [1.0] and LOSS_NUMS [1]')
        if 'dense' not in HEADS or 'dense_surface' not in LOSSES:
            raise ValueError('dense head/loss registry entry missing')
        if cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose':
            raise ValueError("MODE=dense keeps MODEL.HEAD.HEATMAP_ARCH 'vitpose' (unused by dense head)")
        if cfg.MODEL.HEAD.HEATMAP_FUSE != 'none' or list(cfg.MODEL.BACKBONE.OUT_INDICES):
            raise ValueError("MODE=dense has no heatmap feature fusion")
        if cfg.MODEL.NECK.NAME != 'none':
            raise ValueError("MODE=dense has no neck (MODEL.NECK.NAME must be 'none')")
        if cfg.MODEL.PRETRAIN_FILE:
            raise ValueError('MODE=dense trains from the original pretrained backbone only')
        if cfg.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT != 1.0:
            raise ValueError('MODE=dense uses ATTACHMENT_LOSS_WEIGHT 1.0')
        if cfg.MIDDLE_SUPERVISION.ENABLE or cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE:
            raise ValueError('MODE=dense keeps MIDDLE_SUPERVISION, CONSISTENCY and DISTILL off')
        if cfg.TEST.ENSEMBLE_MODELS or cfg.TEST.ENSEMBLE_DIAGNOSTIC or cfg.TEST.PROBE_ENABLE:
            raise ValueError('MODE=dense reports single-model results with no probe')
        if cfg.ODR.MIN_ENTROPY:
            raise ValueError('MODE=dense does not use the legacy ODR switch')
        if cfg.TEST.HEAD != ['dense']:
            raise ValueError("MODE=dense requires TEST.HEAD ['dense']")
        if (not cfg.DATASET.UDP or not cfg.DATASET.ROI.ENABLE
                or cfg.DATASET.ROI.VAL_K != 1.2 or cfg.DATASET.NUM_KEYPOINTS != 11):
            raise ValueError('MODE=dense requires UDP, 11 keypoints, GT RoI and VAL_K 1.2')
        if list(cfg.DATASET.INPUT_SIZE) != [448, 448]:
            raise ValueError('MODE=dense requires the 448x448 input')
        if (cfg.TEST.SPEED_THRESHOLD_Q, cfg.TEST.SPEED_THRESHOLD_T) != (0.169, 0.002173):
            raise ValueError('MODE=dense keeps the SPEED+ HIL thresholds from Eq. 4')
        if (cfg.TRAIN.TRAIN_CSV != 'synthetic/labels/train.csv'
                or cfg.TRAIN.VAL_CSV != 'synthetic/labels/validation.csv'):
            raise ValueError('MODE=dense trains and validates on the synthetic splits')
        if cfg.DIST.MULTIPROCESSING_DISTRIBUTED:
            raise ValueError('MODE=dense is single-GPU / single-process')

    # Joint-Q: only an explicitly enabled research config may enter this path.
    # Keep it isolated from every other research branch and the frozen protocol.
    if str(cfg.MODEL.HEAD.HEATMAP_LOSS) == 'mse_joint_q':
        if cfg.MODE != 'research':
            raise ValueError("HEATMAP_LOSS 'mse_joint_q' requires MODE research")
        if (cfg.MODEL.HEAD.NAMES != ['heatmap']
                or cfg.MODEL.HEAD.LOSS_HEADS != ['heatmap']):
            raise ValueError("HEATMAP_LOSS 'mse_joint_q' uses exactly one heatmap head")
        if [float(v) for v in cfg.MODEL.HEAD.LOSS_FACTORS] != [1.0]:
            raise ValueError("HEATMAP_LOSS 'mse_joint_q' requires LOSS_FACTORS [1.0]")
        if [int(v) for v in cfg.MODEL.HEAD.LOSS_NUMS] != [1]:
            raise ValueError("HEATMAP_LOSS 'mse_joint_q' requires LOSS_NUMS [1]")
        if str(cfg.MODEL.HEAD.HEATMAP_FUSE) != 'none':
            raise ValueError("HEATMAP_LOSS 'mse_joint_q' requires HEATMAP_FUSE 'none'")
        if str(cfg.MODEL.NECK.NAME) != 'none':
            raise ValueError("HEATMAP_LOSS 'mse_joint_q' requires NECK.NAME 'none'")
        if float(cfg.MODEL.HEAD.ATTACHMENT_LOSS_WEIGHT) != 1.0:
            raise ValueError(
                "HEATMAP_LOSS 'mse_joint_q' requires ATTACHMENT_LOSS_WEIGHT 1.0")
        if int(cfg.DATASET.NUM_KEYPOINTS) != 11:
            raise ValueError("HEATMAP_LOSS 'mse_joint_q' requires 11 keypoints")
        if list(cfg.DATASET.OUTPUT_SIZE) != [4]:
            raise ValueError("HEATMAP_LOSS 'mse_joint_q' requires stride 4 targets")
        if list(cfg.DATASET.INPUT_SIZE) != [448, 448]:
            raise ValueError("HEATMAP_LOSS 'mse_joint_q' requires 448x448 input")
        if cfg.TEST.HEAD != ['heatmap']:
            raise ValueError("HEATMAP_LOSS 'mse_joint_q' requires TEST.HEAD ['heatmap']")
        if (cfg.MIDDLE_SUPERVISION.ENABLE or cfg.MIDDLE_SUPERVISION.GRAD_PROJECTION
                or cfg.CONSISTENCY.ENABLE or cfg.DISTILL.ENABLE
                or cfg.ODR.MIN_ENTROPY or cfg.TEST.ENSEMBLE_MODELS
                or cfg.TEST.ENSEMBLE_DIAGNOSTIC or cfg.TEST.PROBE_ENABLE
                or bool(getattr(cfg.MODEL.HEAD, 'R_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'R_DIRECTION_ENABLE', False))
                or bool(getattr(cfg.MODEL.HEAD, 'ROTATION_PROJECTION_ENABLE', False))
                or str(getattr(cfg.MODEL.HEAD, 'PAIR_VARIANT', 'none')) != 'none'
                or bool(getattr(cfg.MODEL.HEAD, 'PAIR_RESIDUAL', False))):
            raise ValueError(
                "HEATMAP_LOSS 'mse_joint_q' is isolated from middle supervision, "
                'gradient projection, KD, consistency, ODR, ensemble, probe, R, '
                'Pair-Split/Pair-Affine, PairResidual, Pair-Direction and '
                'RotationProjection')

    if cfg.MODE == 'baseline' and cfg.MODEL.HEAD.HEATMAP_ARCH == 'vitpose' and \
            'vitpose' not in cfg.MODEL.BACKBONE.NAME:
        raise ValueError('HEATMAP_ARCH=vitpose requires a vitpose backbone')

    if 'vitpose' in cfg.MODEL.BACKBONE.NAME:
        if cfg.DATASET.OUTPUT_SIZE[0] != 4 or any(s <= 0 or s % 16 for s in cfg.DATASET.INPUT_SIZE):
            raise ValueError('ViTPose requires stride 4 targets and inputs divisible by 16')
        if cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose':
            raise ValueError('vitpose backbone requires HEATMAP_ARCH=vitpose')
        if cfg.MODEL.BACKBONE.VIT_BACKEND not in ['timm', 'torchvision']:
            raise ValueError("MODEL.BACKBONE.VIT_BACKEND must be 'timm' or 'torchvision'")

    if cfg.MODE == 'research' and 'vitpose' not in cfg.MODEL.BACKBONE.NAME:
        # A registered non-ViT backbone must still feed the stride-4 heatmap grid.
        if cfg.DATASET.OUTPUT_SIZE[0] != 4 or any(
                s <= 0 or s % 16 for s in cfg.DATASET.INPUT_SIZE):
            raise ValueError('heatmap head requires stride 4 targets and inputs divisible by 16')

    if cfg.TEST.ENSEMBLE_DIAGNOSTIC:
        # 诊断闸门：显式打开才放行 zznet-S 的热图集成；名称带标记，保证与上报目录可区分。
        # 这不是放宽上报口径——不打开此键时，下面的单模型约束完全不变。
        if cfg.MODEL.BACKBONE.NAME != 'vitpose_vits16':
            raise ValueError('ENSEMBLE_DIAGNOSTIC is for zznet-S only; '
                             'B runs use plain ENSEMBLE_MODELS')
        if not cfg.TEST.ENSEMBLE_MODELS:
            raise ValueError('ENSEMBLE_DIAGNOSTIC requires ENSEMBLE_MODELS')
        if '_ensdiag' not in cfg.EXP_NAME:
            raise ValueError("ENSEMBLE_DIAGNOSTIC requires '_ensdiag' in EXP_NAME; "
                             'reported runs stay single-model')

    fuse = str(cfg.MODEL.HEAD.HEATMAP_FUSE)
    if fuse not in ('none', 'mdfuse', 'msfuse', 'msfuse2'):
        raise ValueError(
            "MODEL.HEAD.HEATMAP_FUSE must be 'none', 'mdfuse', 'msfuse' or 'msfuse2'")
    raw_indices = cfg.MODEL.BACKBONE.OUT_INDICES
    if not isinstance(raw_indices, (list, tuple)) or any(
            isinstance(i, bool) or not isinstance(i, int) for i in raw_indices):
        raise ValueError('MODEL.BACKBONE.OUT_INDICES must be a list of integer block indices')
    out_indices = [int(i) for i in raw_indices]
    if any(i < 0 for i in out_indices) or any(
            a >= b for a, b in zip(out_indices, out_indices[1:])):
        raise ValueError('MODEL.BACKBONE.OUT_INDICES must be nonnegative and strictly increasing')
    cfg.MODEL.BACKBONE.OUT_INDICES = out_indices
    if cfg.MODE == 'baseline':
        if fuse != 'none' or out_indices:
            raise ValueError("MODE=baseline has no feature fusion "
                             "(HEATMAP_FUSE 'none', OUT_INDICES [])")
    else:
        if fuse == 'mdfuse':
            if out_indices != [3, 7]:
                raise ValueError('HEATMAP_FUSE mdfuse requires OUT_INDICES [3, 7] (Blocks 4 and 8)')
            if cfg.MODEL.NECK.NAME not in ('none', 'identity'):
                raise ValueError('HEATMAP_FUSE mdfuse requires the identity neck')
        elif fuse == 'msfuse':
            if out_indices != [2, 5, 8, 11]:
                raise ValueError('HEATMAP_FUSE msfuse requires OUT_INDICES [2, 5, 8, 11] '
                                 '(Blocks 3, 6, 9 and 12)')
            if cfg.MODEL.NECK.NAME not in ('none', 'identity'):
                raise ValueError('HEATMAP_FUSE msfuse requires the identity neck')
        elif fuse == 'msfuse2':
            if out_indices != [2, 5, 8]:
                raise ValueError('HEATMAP_FUSE msfuse2 requires OUT_INDICES [2, 5, 8] '
                                 '(Blocks 3, 6 and 9; Block 12 comes from the final norm)')
            if cfg.MODEL.NECK.NAME not in ('none', 'identity'):
                raise ValueError('HEATMAP_FUSE msfuse2 requires the identity neck')
        elif out_indices:
            raise ValueError('MODEL.BACKBONE.OUT_INDICES requires a registered '
                             'HEATMAP_FUSE variant')

    if cfg.MODE == 'baseline' and cfg.MODEL.BACKBONE.NAME == 'vitpose_vits16':
        bb, head = cfg.MODEL.BACKBONE, cfg.MODEL.HEAD
        if bb.VIT_BACKEND != 'timm' or bb.VIT_MODEL_NAME != 'deit3_small_patch16_224':
            raise ValueError('vitpose_vits16 requires timm deit3_small_patch16_224')
        if bb.PRETRAINED and not str(bb.PRETRAINED).endswith(('.pth', '.safetensors')):
            raise ValueError('Use the pinned DeiT III S .pth or .safetensors file')
        if (cfg.TEST.POSE_PROTOCOL != 'spnv3'
                or (cfg.TEST.ENSEMBLE_MODELS and not cfg.TEST.ENSEMBLE_DIAGNOSTIC)
                or cfg.TEST.PROBE_ENABLE or cfg.ODR.MIN_ENTROPY
                or head.NAMES != ['heatmap'] or head.LOSS_HEADS != ['heatmap']
                or head.LOSS_FACTORS != [1.0] or cfg.MODEL.PRETRAIN_FILE
                or cfg.TRAIN.FREEZE_BACKBONE):
            raise ValueError('zznet-S requires a single fully fine-tuned heatmap model, '
                             'strict spnv3, no HIL probe, ODR or ensemble')
        if (cfg.TRAIN.TRAIN_CSV != 'synthetic/labels/train.csv'
                or cfg.TRAIN.VAL_CSV != 'synthetic/labels/validation.csv'):
            raise ValueError('zznet-S training and validation require synthetic splits')

    if cfg.TRAIN.AMP_DTYPE not in ['fp16', 'bf16']:
        raise ValueError("TRAIN.AMP_DTYPE must be 'fp16' or 'bf16'")

    if not isinstance(cfg.AUGMENT.RANDCONV_FIRST, bool):
        raise ValueError('AUGMENT.RANDCONV_FIRST must be True or False')
    if cfg.AUGMENT.RANDCONV_FIRST:
        if not cfg.AUGMENT.APPLY_RANDOM_CONV:
            raise ValueError('RANDCONV_FIRST requires APPLY_RANDOM_CONV')
        if not (cfg.AUGMENT.DEEPAUGMENT.ENABLE or
                cfg.AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT):
            raise ValueError(
                'RANDCONV_FIRST requires DeepAugment or style-before augment')
    if not isinstance(cfg.AUGMENT.RANDCONV_MIX, bool):
        raise ValueError('AUGMENT.RANDCONV_MIX must be True or False')
    if cfg.AUGMENT.RANDCONV_MIX:
        if not cfg.AUGMENT.APPLY_RANDOM_CONV:
            raise ValueError('RANDCONV_MIX requires APPLY_RANDOM_CONV')
        if not (cfg.AUGMENT.DEEPAUGMENT.ENABLE or
                cfg.AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT):
            raise ValueError(
                'RANDCONV_MIX requires DeepAugment or style-before augment')
    if not isinstance(cfg.AUGMENT.RANDCONV_ZERO_MOMENT, bool):
        raise ValueError('AUGMENT.RANDCONV_ZERO_MOMENT must be True or False')
    if cfg.AUGMENT.RANDCONV_ZERO_MOMENT:
        if not (cfg.AUGMENT.APPLY_RANDOM_CONV
                and cfg.AUGMENT.RANDCONV_FIRST
                and cfg.AUGMENT.RANDCONV_MIX):
            raise ValueError(
                'RANDCONV_ZERO_MOMENT requires APPLY_RANDOM_CONV, '
                'RANDCONV_FIRST and RANDCONV_MIX')
    alpha_dist = str(cfg.AUGMENT.RANDCONV_ALPHA_DIST)
    if alpha_dist not in ('uniform', 'beta22'):
        raise ValueError(
            "AUGMENT.RANDCONV_ALPHA_DIST must be 'uniform' or 'beta22'")
    if alpha_dist != 'uniform':
        if not (cfg.AUGMENT.APPLY_RANDOM_CONV
                and cfg.AUGMENT.RANDCONV_FIRST
                and cfg.AUGMENT.RANDCONV_MIX):
            raise ValueError(
                'RANDCONV_ALPHA_DIST beta22 requires APPLY_RANDOM_CONV, '
                'RANDCONV_FIRST and RANDCONV_MIX')
    if not isinstance(cfg.AUGMENT.FOURIER_MIX.ENABLE, bool):
        raise ValueError('AUGMENT.FOURIER_MIX.ENABLE must be True or False')
    if not 0.0 <= float(cfg.AUGMENT.FOURIER_MIX.PROB) <= 1.0:
        raise ValueError('AUGMENT.FOURIER_MIX.PROB must be in [0, 1]')
    if not (0.0 <= float(cfg.AUGMENT.FOURIER_MIX.LAMBDA_MIN)
            <= float(cfg.AUGMENT.FOURIER_MIX.LAMBDA_MAX) <= 1.0):
        raise ValueError(
            'AUGMENT.FOURIER_MIX requires 0 <= LAMBDA_MIN <= LAMBDA_MAX <= 1')
    if cfg.AUGMENT.FOURIER_MIX.ENABLE and not (
            cfg.AUGMENT.DEEPAUGMENT.ENABLE or (
                cfg.AUGMENT.ONLINE_TEXTURE
                and cfg.AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT)):
        raise ValueError(
            'FOURIER_MIX requires the style-first pipeline '
            '(DeepAugment or ONLINE_TEXTURE_BEFORE_AUGMENT)')
    if not isinstance(cfg.MODEL.BACKBONE.POS_EMBED_ANTIALIAS, bool):
        raise ValueError('MODEL.BACKBONE.POS_EMBED_ANTIALIAS must be True or False')

    if cfg.AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT:
        if not cfg.AUGMENT.ONLINE_TEXTURE:
            raise ValueError('ONLINE_TEXTURE_BEFORE_AUGMENT requires ONLINE_TEXTURE')
        if cfg.AUGMENT.APPLY_TEXTURE_RANDOMIZATION:
            raise ValueError('Disable offline texture randomization for the style-first pipeline')

    if int(cfg.TRAIN.TB_IMAGE_SAMPLES) < 0:
        raise ValueError('TRAIN.TB_IMAGE_SAMPLES must be >= 0')
    if cfg.TRAIN.TB_IMAGES and cfg.TRAIN.TB_IMAGE_SAMPLES > cfg.TEST.IMAGES_PER_GPU:
        raise ValueError('TRAIN.TB_IMAGE_SAMPLES must not exceed TEST.IMAGES_PER_GPU '
                         '(the panel reuses one validation batch)')

    eff = cfg.TRAIN.EFFICIENCY
    for name in ('TIMING', 'LIMIT_WORKER_THREADS', 'RC_KEEP_GPU',
                 'REUSE_HEAD_TARGETS'):
        if not isinstance(getattr(eff, name), bool):
            raise ValueError(f'TRAIN.EFFICIENCY.{name} must be True or False')
    if eff.RC_KEEP_GPU:
        if not (cfg.AUGMENT.APPLY_RANDOM_CONV
                and cfg.AUGMENT.RANDCONV_FIRST
                and cfg.AUGMENT.RANDCONV_MIX):
            raise ValueError(
                'TRAIN.EFFICIENCY.RC_KEEP_GPU requires APPLY_RANDOM_CONV, '
                'RANDCONV_FIRST and RANDCONV_MIX')
        if not (cfg.AUGMENT.DEEPAUGMENT.ENABLE
                or (cfg.AUGMENT.ONLINE_TEXTURE
                    and cfg.AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT)):
            raise ValueError(
                'TRAIN.EFFICIENCY.RC_KEEP_GPU requires DeepAugment or '
                'style-before augment as the downstream consumer')
        if bool(getattr(cfg.AUGMENT.FOURIER_MIX, 'ENABLE', False)):
            raise ValueError(
                'TRAIN.EFFICIENCY.RC_KEEP_GPU cannot be stacked with FOURIER_MIX')
        if cfg.DISTILL.ENABLE:
            raise ValueError(
                'TRAIN.EFFICIENCY.RC_KEEP_GPU cannot be stacked with DISTILL')
        if not cfg.CUDA:
            raise ValueError('TRAIN.EFFICIENCY.RC_KEEP_GPU requires CUDA')
        if cfg.MODE != 'research':
            raise ValueError(
                'TRAIN.EFFICIENCY.RC_KEEP_GPU is only reviewed for MODE research')
        if list(cfg.MODEL.HEAD.NAMES) != ['heatmap', 'geom_dir']:
            raise ValueError(
                'TRAIN.EFFICIENCY.RC_KEEP_GPU is only reviewed for '
                "HEADS ['heatmap', 'geom_dir']")
    if eff.REUSE_HEAD_TARGETS:
        if cfg.MODE != 'research':
            raise ValueError(
                'TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS requires MODE research')
        if list(cfg.MODEL.HEAD.LOSS_HEADS) != ['heatmap', 'geom_dir']:
            raise ValueError(
                'TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS is only for the '
                'heatmap + geom_dir consumers')
        if list(cfg.MODEL.HEAD.NAMES) != ['heatmap', 'geom_dir']:
            raise ValueError(
                'TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS requires HEADS '
                "['heatmap', 'geom_dir']")
        if bool(getattr(cfg.MIDDLE_SUPERVISION, 'COARSE_AUX', False)):
            raise ValueError(
                'TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS cannot be stacked '
                'with MIDDLE_SUPERVISION.COARSE_AUX')

    # TODO: There may be other useful checks to include

    cfg.freeze()

if __name__ == '__main__':
    import sys
    with open(sys.argv[1], 'w') as f:
        print(_C, file=f)
