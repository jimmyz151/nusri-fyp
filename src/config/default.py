'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from os.path import join
from pathlib import Path
from yacs.config import CfgNode as CN

from .efficientdet import EFFICIENTDET_EXTRAS

_C = CN()

# ------------------------------------------------------------------------------ #
# Basic settings
# ------------------------------------------------------------------------------ #
_C.ROOT       = str(Path(__file__).resolve().parents[2])  # Project root
_C.OUTPUT_DIR = 'checkpoints'                       # Name of the folder to save model weights
_C.LOG_DIR    = 'logs'                              # Name of the folder to save trainings logs
_C.RESULT_DIR = 'results'                           # Name of the folder to save evaluation results
_C.EXP_NAME   = 'exp1'                              # Current experiment name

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
_C.DATASET.KEYPOINTS = '/opt/data/private/speNet/utils/models/tangoPoints.mat'  # [3 x N] keypoints (m)
_C.DATASET.CADMODEL  = 'models/tango.ply'                   # .ply file containing target 3D model

# - Dataset characteristics
_C.DATASET.NUM_KEYPOINTS   = 11                             # Number of keypoints to detect
_C.DATASET.NUM_ANCHORS     = 9                              # Number of anchors for bounding box
_C.DATASET.MAX_NUM_OBJECTS = 1                              # Duh

# - I/O
_C.DATASET.IMAGE_SIZE  = [1920, 1200]                       # Original image size [W, H]
_C.DATASET.INPUT_SIZE  = [768, 512]                         # Input size to CNN [W, H]
_C.DATASET.OUTPUT_SIZE = [4, 8, 16, 32]                     # Reduce factor w.r.t. input_size at each feature level

# - Head-specific
_C.DATASET.SIGMA = 2                                        # Heatmap Gaussian kernel parameter
_C.DATASET.UDP   = False                                    # Unbiased data processing: sub-pixel
                                                            # heatmap target & parabola decoding

# - ROI crops (official GT RoI: min/max box of the 11 projected keypoints)
_C.DATASET.ROI = CN()
_C.DATASET.ROI.ENABLE       = False                         # Use ROI-cropped samples instead of full frames
_C.DATASET.ROI.BOX_SOURCE   = 'keypoints'                   # Official GT bbox = 11-keypoint min/max (mask / annotation-box RoI removed)
_C.DATASET.ROI.K_MIN        = 1.0                           # Training expand factor, lower bound
_C.DATASET.ROI.K_MAX        = 1.5                           # Training expand factor, upper bound
_C.DATASET.ROI.VAL_K        = 1.2                           # Deterministic expand factor for validation
_C.DATASET.ROI.CENTER_JITTER = 0.0                          # Training center shift, fraction of box side
_C.DATASET.ROI.MIN_SIDE     = 64                            # Minimum ROI side in original pixels
_C.DATASET.ROI.IMAGE_DIR    = 'images'                      # Original-resolution images
_C.DATASET.ROI.MASK_DIR     = 'masks'                       # Original-resolution masks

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

# - Epochs
_C.TRAIN.BEGIN_EPOCH = 0
_C.TRAIN.END_EPOCH   = 100
_C.TRAIN.VALID_FREQ  = 20
_C.TRAIN.VALID_FRACTION = None                              # Fraction of validation set on which inference is conducted
_C.TRAIN.SAVE_LAST_EPOCHS = 0                               # 0: only best/final; N>0: also save model_e{NN}.pth.tar for the last N epochs

# - Batches
_C.TRAIN.IMAGES_PER_GPU = 32                                # Batch size PER GPU, NOT across all GPUs!
_C.TRAIN.SHUFFLE        = True
_C.TRAIN.WORKERS        = 4
_C.TRAIN.AUGMENT_WORKERS = 4                                # 进程数，用于 style-first 的像素增强
_C.TRAIN.AUGMENT_PREFETCH = 1                               # 预取 batch 数：>1 时下一批的 GPU 增强与当前批的像素增强重叠
_C.TRAIN.FREEZE_BACKBONE = False                            # 微调探针：冻结骨干特征，只训练 neck/heads

# - TensorBoard (rank 0 only, results/tensorboard/<EXP_NAME>; failure never stops training)
_C.TRAIN.TENSORBOARD = True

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

# - RandConv (random convolution blending, SPNv3)
_C.AUGMENT.APPLY_RANDOM_CONV = False
_C.AUGMENT.RANDOM_CONV_PROB  = 0.5

# - DeepAugment (CAE weight perturbation, SPNv3)
_C.AUGMENT.DEEPAUGMENT = CN()
_C.AUGMENT.DEEPAUGMENT.ENABLE     = False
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
# Testing-related parameters
# ------------------------------------------------------------------------------ #
_C.TEST = CN()
_C.TEST.MODEL_FILE = ''                                     # Location of model weights (.pth.tar) w.r.t. OUTPUT_DIR
                                                            # If not provided, the default path is constructed according to
                                                            #       EXP_NAME/model_best.pth.tar
_C.TEST.ENSEMBLE_MODELS = []                                # 多 session 热图集成（论文 †）：权重列表；非空时忽略 MODEL_FILE
_C.TEST.IMAGES_PER_GPU = 1                                  # Batch size (only 1 is supported)
_C.TEST.HEAD = ['heatmap']                                  # Which prediction heads to evaluate?
_C.TEST.HEATMAP_THRESHOLD = 0.5                             # Keypoints detection threshold
_C.TEST.PNP_RANSAC = False                                  # Robust PnP (RANSAC); False = official SPNv2 protocol (plain EPnP)
_C.TEST.POSE_PROTOCOL = 'spnv2'                             # 'spnv2': 阈值筛点 + z/FOV 拒识（旧口径）
                                                            # 'spnv3': 论文口径（全热图峰值 + UDP + EPnP，不拒识）
_C.TEST.BBOX_THRESHOLD    = 0.5                             # Bounding box detection threshold
_C.TEST.TEST_CSV = 'lightbox/splits/lightbox.csv'           # CSV file to containing images to test on

# - Thresholds for SPEED metric (SPEED+ lightbox, sunlamp)
_C.TEST.SPEED_THRESHOLD_Q = 0.169    # [deg]
_C.TEST.SPEED_THRESHOLD_T = 2.173e-3 # [m/m]

# - In-training probe on a target-domain subset (monitoring only; never stops training)
_C.TEST.PROBE_ENABLE = True
_C.TEST.PROBE_CSV = 'sunlamp/labels/sunlamp_probe400.csv'   # w.r.t. DATASET.ROOT/DATANAME
_C.TEST.PROBE_FREQ = 4                                      # run every N epochs
_C.TEST.PROBE_MIN_FREE_MB = 1024                            # skip probe if GPU free memory is below this

# ------------------------------------------------------------------------------ #
# ODR-related parameters
# ------------------------------------------------------------------------------ #
_C.ODR = CN()
_C.ODR.MIN_ENTROPY       = False                            # Perform ODR?
_C.ODR.NUM_TRAIN_SAMPLES = 1024                             # Total number of samples to observe
_C.ODR.IMAGES_PER_BATCH  = 4                                # Batch size for updating BN layer statistics

# ------------------------------------------------------------------------------ #
# Model-related parameters
# ------------------------------------------------------------------------------ #
_C.MODEL = CN()
_C.MODEL.PRETRAIN_FILE     = None                           # Path to pre-trained model to load
_C.MODEL.PRETRAIN_STRICT   = True                           # 是否严格匹配 PRETRAIN_FILE 的 state_dict
_C.MODEL.PRETRAIN_HEAD_NAMES = None                         # 源权重的头顺序，用于按名字重排 heads.<i>
_C.MODEL.EFFICIENTDET_PHI  = 0                              # EfficientNet scaling parameter
_C.MODEL.FIND_UNUSED_PARAM = False                          # See find_unused_parameters argument of
                                                            # torch.nn.parallel.DistributedDataParallel

# - Normalization layers
_C.MODEL.USE_GROUPNORM_BACKBONE = False                     # Use GroupNorm in the backbone?
_C.MODEL.USE_GROUPNORM_HEADS    = False                     # Use GroupNorm in the prediction heads?
_C.MODEL.GROUPNORM_SIZE = 16                                # Group size in the prediction heads
                                                            # - For backbone, size is fixed depending on PHI

# - Backbone
_C.MODEL.BACKBONE = CN()
_C.MODEL.BACKBONE.NAME = 'efficientdet_d3'                  # Name of the backbone: 'efficientdet_d#'
_C.MODEL.BACKBONE.PRETRAINED = None                         # Pre-trained model for the backbone only
_C.MODEL.BACKBONE.USE_OUTPUT_LN = True                      # ConvNeXt: 是否在各级输出后加 LN 再送 BiFPN
_C.MODEL.BACKBONE.VIT_BACKEND = 'timm'                      # ViTPose: 'timm' or 'torchvision'
_C.MODEL.BACKBONE.VIT_MODEL_NAME = 'deit3_base_patch16_224' # timm architecture name
_C.MODEL.BACKBONE.EXTRA = CN(new_allowed=True)

# - Heads
_C.MODEL.HEAD = CN()
_C.MODEL.HEAD.NAMES = ['heatmap']                           # Prediction heads to BUILD
_C.MODEL.HEAD.LOSS_HEADS = ['heatmap']                      # Prediction heads to TRAIN and compute loss
_C.MODEL.HEAD.LOSS_FACTORS = [1.0]                          # Scaling factors for losses from each prediction heads
_C.MODEL.HEAD.LOSS_NUMS = [2]                               # Number of loss items per each prediction head
_C.MODEL.HEAD.HEATMAP_ARCH = 'efficientdet'                 # 'efficientdet' or 'vitpose'
_C.MODEL.HEAD.VITPOSE_ACT = 'gelu'                          # ViTPose head activation: 'relu' or 'gelu'
                                                            # default follows SPNv3_baseline_v4.5 (2026-12-01)
_C.MODEL.HEAD.EFFICIENTPOSE_LOSS_FACTOR = None              # Loss scaling factors for EfficientPose head: [cls, bbox, pose]
_C.MODEL.HEAD.ANCHOR_SCALE = None
_C.MODEL.HEAD.ANCHOR_RATIO = None
_C.MODEL.HEAD.POSE_REGRESSION_LOSS = 'transformation'       # Pose regression loss -- 'transformation' or 'speed'


def update_config(cfg, args):
    cfg.defrost()
    cfg.merge_from_file(args.cfg)
    cfg.merge_from_list(args.opts)

    # Load backbone model extras
    if 'efficientdet' in cfg.MODEL.BACKBONE.NAME:
        assert 'efficientdet_d' in cfg.MODEL.BACKBONE.NAME, \
            "Only efficientdet's are supported at the moment."
        cfg.MODEL.BACKBONE.EXTRA = EFFICIENTDET_EXTRAS[cfg.MODEL.BACKBONE.NAME]
    elif 'convnext_bifpn' in cfg.MODEL.BACKBONE.NAME:
        # ConvNeXt-T 自带 96/192/384/768 通道表，无需 EXTRA
        pass
    elif 'vitpose' in cfg.MODEL.BACKBONE.NAME:
        # ViT-B/16 的通道表在 backbone 内部固定
        pass
    else:
        raise AssertionError(
            "Only efficientdet / convnext_bifpn / vitpose backbones are supported at the moment.")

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
    if not isinstance(cfg.DATASET.OUTPUT_SIZE, (list, tuple)):
        cfg.DATASET.OUTPUT_SIZE = [cfg.DATASET.OUTPUT_SIZE]
    if not isinstance(cfg.MODEL.HEAD.NAMES, (list, tuple)):
        cfg.MODEL.HEAD.NAMES = [cfg.MODEL.HEAD.NAMES]
    if not isinstance(cfg.MODEL.HEAD.LOSS_FACTORS, (list, tuple)):
        cfg.MODEL.HEAD.LOSS_FACTORS = [cfg.MODEL.HEAD.LOSS_FACTORS]

    if cfg.MODEL.HEAD.POSE_REGRESSION_LOSS not in ['speed', 'transformation']:
        raise ValueError('Pose regression loss must be either transformation or speed')

    if cfg.DATASET.ROI.BOX_SOURCE != 'keypoints':
        raise ValueError(
            "DATASET.ROI.BOX_SOURCE must be 'keypoints' (official GT bbox = "
            "11-keypoint min/max); the mask / annotation-box RoI has been removed")

    if cfg.MODEL.HEAD.HEATMAP_ARCH not in ['efficientdet', 'vitpose']:
        raise ValueError("MODEL.HEAD.HEATMAP_ARCH must be 'efficientdet' or 'vitpose'")
    if cfg.MODEL.HEAD.VITPOSE_ACT not in ['relu', 'gelu']:
        raise ValueError("MODEL.HEAD.VITPOSE_ACT must be 'relu' or 'gelu'")
    if cfg.TRAIN.ADAM_EPS is not None and float(cfg.TRAIN.ADAM_EPS) <= 0:
        raise ValueError('TRAIN.ADAM_EPS must be positive or None')

    if cfg.MODEL.HEAD.HEATMAP_ARCH == 'vitpose' and \
            'vitpose' not in cfg.MODEL.BACKBONE.NAME:
        raise ValueError('HEATMAP_ARCH=vitpose requires a vitpose backbone')

    if 'vitpose' in cfg.MODEL.BACKBONE.NAME:
        if cfg.MODEL.HEAD.HEATMAP_ARCH != 'vitpose':
            raise ValueError('vitpose backbone requires HEATMAP_ARCH=vitpose')
        if cfg.MODEL.BACKBONE.VIT_BACKEND not in ['timm', 'torchvision']:
            raise ValueError("MODEL.BACKBONE.VIT_BACKEND must be 'timm' or 'torchvision'")

    if cfg.TRAIN.AMP_DTYPE not in ['fp16', 'bf16']:
        raise ValueError("TRAIN.AMP_DTYPE must be 'fp16' or 'bf16'")

    if cfg.AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT:
        if not cfg.AUGMENT.ONLINE_TEXTURE:
            raise ValueError('ONLINE_TEXTURE_BEFORE_AUGMENT requires ONLINE_TEXTURE')
        if cfg.AUGMENT.APPLY_TEXTURE_RANDOMIZATION:
            raise ValueError('Disable offline texture randomization for the style-first pipeline')

    # TODO: There may be other useful checks to include

    cfg.freeze()

if __name__ == '__main__':
    import sys
    with open(sys.argv[1], 'w') as f:
        print(_C, file=f)
