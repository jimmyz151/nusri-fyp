'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import os.path as osp
import argparse
import csv
import time
import warnings

from utils.thread_env import enforce_single_thread_cpu_runtime
enforce_single_thread_cpu_runtime()

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # tensorboard 未安装时也不影响训练
    SummaryWriter = None

from config import cfg, update_config
from nets import build_spnv2
from dataset import get_dataloader
from solver import (
    get_optimizer, adjust_learning_rate, get_scaler,
    backbone_lr_checkpoint_metadata, capture_backbone_init_snapshot,
    compute_backbone_drift, current_base_lr, grouped_backbone_lr,
    log_backbone_drift, log_epoch_group_lrs, snapshot_from_checkpoint,
    snapshot_to_checkpoint)
from engine.trainer import do_train
from engine.inference import do_valid
from utils.checkpoints import load_checkpoint, save_checkpoint, save_epoch_state
from utils.experiment_paths import probe_dir, tensorboard_dir
from utils import tb_figures
from utils.utils import (
    set_seeds_cudnn, setup_logger, create_logger_directories,
    write_model_info, load_camera_intrinsics, load_tango_3d_keypoints,
    install_warning_hygiene,
)

# 已知无害告警去重/过滤：DDP 梯度 stride 提示、DataLoader/进程池退出提示、
# torch.load 的 weights_only FutureWarning 等（详见 utils.install_warning_hygiene）
install_warning_hygiene()

PROBE_FIELDS = [
    'epoch', 'heat_eR', 'heat_eT', 'heat_eR_HIL', 'heat_eT_norm_HIL', 'heat_pose',
    'effi_eR', 'effi_eT', 'effi_pose', 'segm_iou', 'reject', 'heat_fail30',
    'heat_median_eR', 'final_pose',
]


# TensorBoard 的默认曲线集合：两项共同主指标（heat_eR = E_q*，final_pose = E_pose*）、
# 平移 E_t*、可靠性 fail30 与中位数、收敛与调度、数据与增强计数、耗时。
# 其余标量（effi/*、grad_norm 之外的引擎指标等）默认不写，需要时把
# TRAIN.TENSORBOARD_ALL 设 True。src/tools/export_tensorboard.py 的 KEY_TAGS 必须与这里一致。
TB_KEY_TAGS = frozenset({
    # 精度
    'train/hmap',
    'train/hmap_gt',
    'train/hmap_kd',
    'train/r_main',
    'train/r_pair',
    'train/r_assign',
    'train/r_pair_weighted',
    'train/r_assign_weighted',
    'train/r_valid_pairs',
    'train/r_empty_pool_ratio',
    'train/r_assign_entropy',
    'train/r_midpoint',
    'train/r_midpoint_weighted',
    'train/r_midpoint_valid_pairs',
    'train/r_transport_delta_rms',
    'train/r_transport_source_rms',
    'train/r_transport_valid_pairs',
    'train/r_complement_positive_gain_rms',
    'train/r_complement_identity_change',
    'train/r_complement_conservation_error',
    'train/pair_main',
    'train/pair_position',
    'train/pair_assignment',
    'train/pair_position_weighted',
    'train/pair_assignment_weighted',
    'train/pair_valid_count',
    'train/pair_assignment_entropy',
    'train/affine_slope_norm',
    'train/s_base_rms',
    'train/s_delta_rms',
    'train/s_delta_over_base',
    'train/q_mse',
    'train/q_joint',
    'train/q_joint_weighted',
    'train/q_active_points',
    'train/q_valid_points',
    'train/q_multi_rate',
    'train/q_joint_over_mse',
    'train/dense',
    'train/dense_fg',
    'train/dense_frag',
    'train/dense_xyz',
    'train/dense_label_ms',
    'train/dense_raycast_ms',
    'train/dense_valid_count',
    'train/dense_fg_valid_count',
    'train/dense_frag_valid_count',
    'train/dense_xyz_valid_count',
    'train/dense_sample_count',
    'train/dense_empty_sample_ratio',
    'train/dense_empty_valid_sample_ratio',
    'train/dense_valid_pixel_ratio',
    'train/detail_feature_rms',
    'train/detail_gate_mean',
    'train/detail_gate_std',
    'train/detail_highpass_rms',
    'train/detail_injection_rms',
    'train/detail_decoder_rms',
    'train/detail_injection_ratio',
    'train/detail_projection_weight_norm',
    'train/geom_dir',
    'train/geom_pos',
    'train/geom_ori',
    'train/geom_weighted',
    'train/geom_over_r',
    'train/geom_global',
    'train/geom_global_weighted',
    'train/geom_ori_mixed',
    'train/geom_net_delta',
    'train/rot_main',
    'train/rot_projection',
    'train/rot_projection_over_main',
    'train/rot_effective_rank',
    'train/cad_readout',
    'train/cad_coord_loss',
    'train/cad_depth_loss',
    'train/cad_read_weighted',
    'train/cad_discrepancy_rms',
    'train/cad_injection_rms',
    'train/cad_feature_rms',
    'train/cad_min_relative_depth',
    'train/pair_direction_loss',
    'train/pair_direction_weighted',
    'train/pair_direction_cosine',
    'train/pair_direction_pred_norm',
    'train/rotation_ce',
    'train/rotation_weighted',
    'train/rotation_top1',
    'train/rotation_gamma_abs',
    'train/match_kl',
    'train/match_weighted',
    'train/match_valid_fraction',
    'train/match_pair_deg',
    'train/distill_eff_grad',
    'train/distill_teacher_share',
    'train/distill_grad_cos',
    'train/distill_grad_norm_gt',
    'train/distill_grad_norm_kd',
    'train/peak_memory_mb',
    'train/peak_memory_reserved_mb',
    'val/final_pose',
    'val/heat_eR',
    'val/heat_eT',
    'val/heat_eT_norm_HIL',
    'val/heat_pose',
    # 可靠性
    'val/heat_fail30',
    'val/heat_median_eR',
    'val/reject',
    'val/n',
    'val/n_valid',
    'val/coverage',
    'val/invalid_solve',
    'val/fail30_conditional_valid',
    'val/full_failure_rate',
    'val/dense_solver_accept_rate',
    # 优化与数据
    'opt/lr',
    'opt/lr_base',
    'opt/lr_patch_embed',
    'opt/lr_block01',
    'opt/lr_block04',
    'opt/lr_block08',
    'opt/lr_block12',
    'opt/lr_norm',
    'opt/lr_heatmap',
    'opt/lr_geom_dir',
    'drift/patch_embed',
    'drift/block01',
    'drift/block02',
    'drift/block03',
    'drift/block04',
    'drift/block05',
    'drift/block06',
    'drift/block07',
    'drift/block08',
    'drift/block09',
    'drift/block10',
    'drift/block11',
    'drift/block12',
    'train/grad_norm',
    'train/clip_fraction',
    'train/roi_outside',
    'augment/cae_images',
    'augment/cae_option5',
    'augment/d2_trigger_rate',
    'augment/d2_saturation_rate',
    'augment/d2_underexposure_rate',
    'augment/d2_gradient_retention',
    'augment/d2_keypoint_damage',
    'augment/d2_keypoint_original_damage',
    'augment/d2_keypoint_new_damage',
    'augment/d2_keypoint_touched',
    'augment/d2_weighted_area_px',
    'augment/d2_brightness_abs_mean_support',
    'augment/d2_outside_foreground_weight_share',
    'augment/d2_region_area_frac',
    'augment/d2_region_compactness',
    'augment/d2_region_components',
    'augment/d2_stack_style_rate',
    'augment/d2_stack_deepaug_rate',
    'augment/d2_stack_rcmix_rate',
    'augment/d2_stack_any_rate',
    'augment/d2_direction_violation_rate',
    'augment/d2_outside_support_changed_px',
    'augment/d2_highlight_count',
    'augment/d2_reflectance_nonzero_rate',
    'augment/d2_reflectance_rms',
    'augment/d2_reflectance_abs_mean',
    'augment/d2_reflectance_conservation_error',
    'augment/d2_highlight_saturation_rate',
    'augment/d2_reflectance_A_mean',
    # 训练内 target-domain probe（只在开启时出现，属监控值）
    'probe/final_pose',
    'probe/heat_eR',
    'probe/heat_fail30',
    # 中间层几何辅助分支监控（MiDGeom-F/G；仅观察训练行为）
    'midgeom/sample_count/block01',
    'midgeom/sample_count/block02',
    'midgeom/sample_count/block03',
    'midgeom/sample_count/block04',
    'midgeom/sample_count/block05',
    'midgeom/sample_count/block06',
    'midgeom/sample_count/block07',
    'midgeom/sample_count/block08',
    'midgeom/sample_count/block09',
    'midgeom/sample_count/block10',
    'midgeom/sample_count/block11',
    'midgeom/sample_count/block12',
    'midgeom/weight/block01',
    'midgeom/weight/block02',
    'midgeom/weight/block03',
    'midgeom/weight/block04',
    'midgeom/weight/block05',
    'midgeom/weight/block06',
    'midgeom/weight/block07',
    'midgeom/weight/block08',
    'midgeom/weight/block09',
    'midgeom/weight/block10',
    'midgeom/weight/block11',
    'midgeom/weight/block12',
    'midgeom/weight_entropy',
    # 性能
    'perf/ms_per_batch',
    'perf/epoch_seconds',
    'perf/samples_per_s',
    'perf/data_wait_ms',
    'perf/data_wait_ratio',
    'perf/timing_samples',
    'perf/batch_ms_median',
    'perf/batch_ms_p95',
    'perf/peak_memory_mb',
    'perf/peak_memory_reserved_mb',
})


class _KeyScalarWriter:
    """SummaryWriter 代理：只放行 TB_KEY_TAGS 的标量，其余 tag 直接丢弃。

    add_text / flush / close 原样转发，所以 key_params 等文本仍会写入。
    """

    def __init__(self, writer):
        self._writer = writer

    def add_scalar(self, tag, *args, **kwargs):
        if tag in TB_KEY_TAGS:
            self._writer.add_scalar(tag, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._writer, name)


def _tb_add(writer, tag, value, step):
    """TensorBoard 写入必须永远不抛出异常，避免监控影响训练。"""
    if writer is None or value is None:
        return
    try:
        writer.add_scalar(tag, float(value), int(step))
    except Exception:
        pass


def _tb_config_text(cfg):
    heads = cfg.MODEL.HEAD.NAMES
    return '\n'.join([
        f'backbone: {cfg.MODEL.BACKBONE.NAME}',
        f'heads: {heads}',
        f'head_init: {cfg.MODEL.HEAD.VITPOSE_INIT}',
        f'lr: {cfg.TRAIN.LR}',
        f'lr_step: {cfg.TRAIN.LR_STEP}',
        f'epochs: {cfg.TRAIN.END_EPOCH}',
        f'batch_per_gpu: {cfg.TRAIN.IMAGES_PER_GPU}',
        f'seed: {cfg.SEED}',
    ])


def _tb_startup(writer, cfg, logger):
    """一次性面板：分组、指标说明、超参与参考线；任何失败只告警。"""
    if writer is None:
        return
    # 外层再兜一层：这里抛出去会走到创建 writer 的 except，把整个 TB 关掉。
    try:
        tb_figures.safe_write(logger, 'custom_scalars', writer.add_custom_scalars,
                              tb_figures.custom_scalars_layout())
        tb_figures.safe_write(logger, 'panel/metrics_guide', writer.add_text,
                              'panel/metrics_guide', tb_figures.metrics_guide_text())
        tb_figures.write_hparams(writer, cfg, logger=logger)
        tb_figures.write_reference_lines(writer, (1, int(cfg.TRAIN.END_EPOCH)), logger)
    except Exception as exc:  # noqa: BLE001 - 监控不能影响训练
        logger.warning(f'TensorBoard startup panels skipped: {exc}')


def _tb_viz_batch(loader, cfg, logger):
    """固定一组验证样本供图像面板复用；失败只关掉图像面板。"""
    if not cfg.TRAIN.TB_IMAGES or int(cfg.TRAIN.TB_IMAGE_SAMPLES) <= 0:
        return None
    try:
        # 构造 DataLoader 迭代器也会消费全局 torch RNG；出图不能改变训练随机流。
        with tb_figures.preserve_rng():
            images, targets = next(iter(loader))
    except Exception as exc:
        logger.warning(f'TensorBoard images disabled: {exc}')
        return None
    n = min(int(cfg.TRAIN.TB_IMAGE_SAMPLES), images.shape[0])
    viz = {
        'images': images[:n].clone(),
        'keypoints': targets['keypoints'][:n].clone(),
        'titles': [osp.basename(p) for p in targets['imgpath'][:n]],
        'quats': targets['quaternion'][:n].clone(),
        'trans': targets['translation'][:n].clone(),
        'rois': targets['roi_affine'][:n].clone(),
        # 原图只用于 pipeline 第 1 级；读不到时该级写 unavailable，不影响其余面板
        'frame': tb_figures.read_frame(
            tb_figures.frame_path(loader.dataset, targets['imgpath'][0])),
    }
    return viz


def _tb_log_viz(writer, cfg, model, viz, device, step, logger, camera=None,
                xyz=None, pipeline_written=False):
    """固定验证样本在当前权重下的预测；step=epoch，拖动即看训练演变。

    首次调用（第一个验证轮）额外写一次 pipeline 四级图；之后只写样本帧。
    """
    if writer is None or viz is None:
        return pipeline_written
    try:
        pred = tb_figures.predict_batch(
            model, viz['images'], cfg, device=device, camera=camera, xyz=xyz,
            quats=viz['quats'], trans=viz['trans'], rois=viz['rois'])
    except Exception as exc:
        logger.warning(f'TensorBoard sample figures skipped at epoch {step}: {exc}')
        return pipeline_written

    if not pipeline_written:
        pipeline_written = tb_figures.write_pipeline(
            writer, cfg, logger, viz['frame'], viz['images'],
            {'keypoints': viz['keypoints'], 'roi_affine': viz['rois'],
             'imgpath': viz['titles']},
            pred=pred, step=step)
        tb_figures.write_inference(
            writer, cfg, logger, viz['images'],
            {'keypoints': viz['keypoints'], 'imgpath': viz['titles']},
            pred=pred, step=step)
        if pipeline_written:
            logger.info('   - TensorBoard pipeline figure written at epoch %d', step)

    for tag, fig in tb_figures.prediction_figures(
            pred, viz['images'], viz['keypoints'], viz['titles'], cfg, step):
        tb_figures.safe_write(logger, tag, writer.add_figure, tag, fig, step)
    return pipeline_written


def _append_probe_csv(path, epoch, metrics):
    """只写标量指标，不保存权重/预测/逐样本文件；失败静默。"""
    try:
        os.makedirs(osp.dirname(path), exist_ok=True)
        done = set()
        if osp.exists(path):
            with open(path, newline='') as f:
                for row in csv.DictReader(f):
                    try:
                        done.add(int(row.get('epoch', -1)))
                    except (TypeError, ValueError):
                        pass
        if epoch in done:
            return
        exists = osp.exists(path)
        with open(path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=PROBE_FIELDS)
            if not exists:
                writer.writeheader()
            row = {k: metrics.get(k, '') for k in PROBE_FIELDS}
            row['epoch'] = epoch
            writer.writerow(row)
    except Exception:
        pass

def parse_args():
    parser = argparse.ArgumentParser(description='Train SPNv2')

    # general
    parser.add_argument('--cfg',
                        help='experiment configure file name',
                        required=True,
                        type=str)

    parser.add_argument('opts',
                        help="Modify config options using the command-line",
                        default=None,
                        nargs=argparse.REMAINDER)

    # distributed training
    parser.add_argument('--gpu', default=None, type=int,
                        help='GPU id to use.')
    parser.add_argument('--world-size', default=1, type=int,
                        help='number of nodes for distributed training (default: 1)')
    parser.add_argument('--rank', default=0, type=int,
                        help='node rank for distributed training (default: 0)')
    parser.add_argument('--dist-url',
                        default='tcp://127.0.0.1:23456',
                        type=str,
                        help='url used to set up distributed training')

    args = parser.parse_args()

    return args

def main(cfg):
    args = parse_args()
    update_config(cfg, args)

    if bool(cfg.MIDDLE_SUPERVISION.ENABLE
            and getattr(cfg.MIDDLE_SUPERVISION, 'GRAD_PROJECTION', False)):
        if args.world_size > 1 or cfg.DIST.MULTIPROCESSING_DISTRIBUTED:
            raise RuntimeError(
                'MIDDLE_SUPERVISION.GRAD_PROJECTION is verified on a single '
                'process / single GPU only')

    if cfg.MODEL.BACKBONE.NAME == 'vitpose_vits16':
        if not cfg.MODEL.BACKBONE.PRETRAINED:
            raise ValueError('zznet-S training requires the verified pretrained backbone')
        if not (cfg.CUDA and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                and cfg.FP16 and cfg.TRAIN.AMP_DTYPE == 'bf16'):
            raise RuntimeError('zznet-S training requires BF16 autocast on a BF16-capable GPU')

    # Reported runs (the frozen zznet-S path and every research run) cannot
    # reuse an existing experiment directory or resume without a checkpoint.
    if cfg.MODE == 'research' or cfg.MODEL.BACKBONE.NAME == 'vitpose_vits16':
        if cfg.AUTO_RESUME:
            resume = osp.join(cfg.OUTPUT_DIR, cfg.EXP_NAME, 'checkpoint.pth.tar')
            if not osp.isfile(resume):
                raise FileNotFoundError(f'Cannot resume zznet-S without {resume}')
        else:
            from utils.experiment_paths import record_dir, table_dir
            for path in (osp.join(cfg.OUTPUT_DIR, cfg.EXP_NAME),
                         record_dir(cfg.ROOT, cfg.EXP_NAME),
                         osp.join(cfg.LOG_DIR, cfg.EXP_NAME),
                         table_dir(cfg.RESULT_DIR, cfg.EXP_NAME),
                         tensorboard_dir(cfg.ROOT, cfg.EXP_NAME)):
                if osp.lexists(path):
                    raise FileExistsError(f'Choose a fresh zznet-S experiment name: {path}')

    cfg.defrost()
    cfg.DIST.RANK = args.rank
    cfg.freeze()

    _, output_dir, log_dir = \
        create_logger_directories(cfg, phase='train', write_cfg_to_file=True)

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])

    args.multiprocessing_distributed = cfg.DIST.MULTIPROCESSING_DISTRIBUTED
    args.distributed = args.world_size > 1 or args.multiprocessing_distributed

    ngpus_per_node = torch.cuda.device_count() if cfg.CUDA else 0

    if args.multiprocessing_distributed:
        # Adjust world_size
        args.world_size = ngpus_per_node * args.world_size

        # 子进程退出时 multiprocessing 会打印一条无害的泄漏信号量提示，这里通过环境变量静默它
        os.environ.setdefault(
            'PYTHONWARNINGS', 'ignore::UserWarning:multiprocessing.resource_tracker')

        # Spawn distributed processes
        mp.spawn(
            main_worker,
            nprocs=ngpus_per_node,
            args=(ngpus_per_node, args, output_dir, log_dir)
        )
    else:
        main_worker(
            args.gpu,
            ngpus_per_node,
            args,
            output_dir,
            log_dir
        )

def main_worker(gpu, ngpus_per_node, args, output_dir, log_dir):

    # 单进程已在 main 合并参数，spawn 子进程需在设种子前读取配置。
    if args.multiprocessing_distributed:
        update_config(cfg, args)

    # Set all seeds & cudNN
    set_seeds_cudnn(cfg, seed=cfg.SEED)

    # GPU?
    args.gpu = gpu
    if args.gpu is not None:
        print(f'Use GPU: {args.gpu} for training')

    # Distributed?
    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])

        if args.multiprocessing_distributed:
            # For multiprocessing distributed training, rank needs to be the
            # global rank among all the processes
            args.rank = args.rank * ngpus_per_node + gpu

        print('Init process group: dist_url: {}, world_size: {}, rank: {}'.
              format(args.dist_url, args.world_size, args.rank))

        dist.init_process_group(
            backend=cfg.DIST.BACKEND,
            init_method=args.dist_url,
            world_size=args.world_size,
            rank=args.rank
        )

    # setup logger
    logger = setup_logger(log_dir, args.rank, 'train', to_console=args.distributed)

    # build network
    model = build_spnv2(cfg)

    # GPU device
    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        device = torch.device('cuda', args.gpu)
    elif cfg.CUDA and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    if args.distributed:
        # SyncBN (no-op on the ViT path, kept for the distributed wrapper)
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        logger.info('   - SyncBN activated for distributed training')

        # For multiprocessing distributed, DistributedDataParallel constructor
        # should always set the single device scope, otherwise,
        # DistributedDataParallel will use all available devices.
        if args.gpu is not None:
            model = torch.nn.parallel.DistributedDataParallel(
                model.to(device), device_ids=[args.gpu],
                find_unused_parameters=cfg.MODEL.FIND_UNUSED_PARAM
            )
            logger.info('   - Model wrapped to nn.parallel.DistributedDataParallel')
        else:
            # DistributedDataParallel will divide and allocate batch_size to all
            # available GPUs if device_ids are not set
            model = torch.nn.parallel.DistributedDataParallel(model.to(device))
    else:
        model = model.to(device)

    # write model summary to file
    if args.rank == 0:
        write_model_info(model.module if args.distributed else model, log_dir)

    # TensorBoard：仅 rank 0；任何失败都只告警，不影响训练
    tb_writer = None
    if args.rank == 0 and cfg.TRAIN.TENSORBOARD:
        if SummaryWriter is None:
            logger.warning('TensorBoard disabled: tensorboard is not installed')
        else:
            try:
                tb_dir = tensorboard_dir(cfg.ROOT, cfg.EXP_NAME)
                os.makedirs(tb_dir, exist_ok=True)
                open(osp.join(tb_dir, 'LIVE'), 'w').close()
                tb_writer = SummaryWriter(tb_dir)
                if not cfg.TRAIN.TENSORBOARD_ALL:
                    tb_writer = _KeyScalarWriter(tb_writer)
                tb_writer.add_text('config/key_params', _tb_config_text(cfg))
                _tb_startup(tb_writer, cfg, logger)
                logger.info(f'   - TensorBoard logging to {tb_dir}')
            except Exception as e:
                logger.warning(f'TensorBoard disabled: {e}')
                tb_writer = None

    # Dataloaders
    train_loader = get_dataloader(cfg,
                                  split='train',
                                  distributed=args.distributed,
                                  load_labels=True)
    val_loader   = get_dataloader(cfg,
                                  split='val',
                                  distributed=args.distributed,
                                  load_labels=True)

    # 训练内 probe（目标域小子集，仅监控；失败不影响训练）
    probe_loader = None
    probe_cfg = None
    if cfg.TEST.PROBE_ENABLE and args.rank == 0:
        try:
            probe_cfg = cfg.clone()
            probe_cfg.defrost()
            probe_cfg.TEST.TEST_CSV = cfg.TEST.PROBE_CSV
            probe_cfg.TEST.IMAGES_PER_GPU = 1
            probe_cfg.freeze()
            probe_loader = get_dataloader(probe_cfg, split='test',
                                          distributed=False, load_labels=True)
            logger.info('   - Probe enabled: {} (every {} epoch(s))'
                        .format(cfg.TEST.PROBE_CSV, cfg.TEST.PROBE_FREQ))
        except Exception as e:
            logger.warning(f'Probe disabled: {e}')
            probe_loader = None

    # Optimizer & scaler for mixed-precision training
    optimizer = get_optimizer(cfg, model)
    scaler    = get_scaler(cfg) # None if cfg.FP16 = False, cfg.CUDA = False

    # Online augmentations: DeepAugment / style randomization
    style_augmentor = None
    deepaugment = None
    style_pipeline  = None
    # 图像面板要单独展示风格化阶段；style_before 时训练循环把它置 None，
    # 这里先留一份引用（只用于出图，不参与训练路径）。
    tb_style_aug = None

    if cfg.AUGMENT.ONLINE_TEXTURE:
        from utils.style_augment import OnlineStyleAugmentor
        style_augmentor = OnlineStyleAugmentor(cfg.AUGMENT.RANDOM_TEXTURE.ALPHA, device)
        tb_style_aug = style_augmentor
        logger.info('   - Online texture randomization: alpha {:.2f}, per-sample prob {:.2f}'
                    .format(cfg.AUGMENT.RANDOM_TEXTURE.ALPHA, cfg.AUGMENT.RANDOM_TEXTURE.PROB))

    if cfg.AUGMENT.DEEPAUGMENT.ENABLE:
        from utils.deepaugment import OnlineDeepAugmentor
        # 门控在 StyleBeforeAugment 中逐样本完成；这里固定 prob=1.0，
        # 避免与 pipeline 概率相乘（旧实现实际只有 0.25 的 batch 生效）。
        deepaugment = OnlineDeepAugmentor(
            cfg.AUGMENT.DEEPAUGMENT.WEIGHTS,
            prob=1.0,
            device=device,
            input_size=cfg.AUGMENT.DEEPAUGMENT.INPUT_SIZE,
            resample_prob=cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_PROB,
            resample_scope=cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE,
            skip_global_flip=cfg.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP,
            shift_only=cfg.AUGMENT.DEEPAUGMENT.SHIFT_ONLY,
        )
        logger.info('   - DeepAugment (CAE): per-sample prob {:.2f}, CAE input {}, '
                    'weight resample {} (p={:.2f})'
                    .format(cfg.AUGMENT.DEEPAUGMENT.PROB,
                            cfg.AUGMENT.DEEPAUGMENT.INPUT_SIZE,
                            cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE,
                            cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_PROB))

    style_before = style_augmentor is not None and \
        cfg.AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT
    if style_before or deepaugment is not None:
        from utils.style_pipeline import StyleBeforeAugment
        style_pipeline = StyleBeforeAugment(
            cfg,
            style_augmentor if style_before else None,
            deepaugment,
            workers=cfg.TRAIN.AUGMENT_WORKERS,
            prefetch=cfg.TRAIN.AUGMENT_PREFETCH,
            device=device,
            seed=cfg.SEED,
        )
        train_loader = style_pipeline.wrap(train_loader)
        if style_before:
            # 风格化已包含在 loader 中，训练循环不再重复施加
            style_augmentor = None
        order = []
        fourier_cfg = getattr(cfg.AUGMENT, 'FOURIER_MIX', None)
        if fourier_cfg is not None and fourier_cfg.ENABLE:
            order.append('Fourier Amplitude Mix')
        if cfg.AUGMENT.RANDCONV_FIRST:
            order.append('RC_mix' if cfg.AUGMENT.RANDCONV_MIX else 'RandConv')
        if deepaugment is not None:
            order.append('DeepAugment')
        if style_before:
            order.append('online style')
        if cfg.AUGMENT.APPLY_RANDOM_CONV and not cfg.AUGMENT.RANDCONV_FIRST:
            order.append('RC_mix' if cfg.AUGMENT.RANDCONV_MIX else 'RandConv')
        order.append('pixel augmentations')
        if getattr(getattr(cfg, 'LOCAL_EXPOSURE', None), 'ENABLE', False):
            order.append('local exposure ({})'.format(cfg.LOCAL_EXPOSURE.REGION))
        order.append('normalization')
        if style_augmentor is not None:
            order.append('online style')
        logger.info('   - Augmentation order: ' + ' -> '.join(order))
        logger.info('   - Pixel augmentations run in {} worker processes'.format(
            cfg.TRAIN.AUGMENT_WORKERS))
    elif style_augmentor is not None:
        logger.info('   - Augmentation order: pixel augmentations -> online style (exp4)')
    eff = getattr(cfg.TRAIN, 'EFFICIENCY', None)
    if eff is not None:
        logger.info(
            '   - Efficiency switches: TIMING=%s LIMIT_WORKER_THREADS=%s '
            'RC_KEEP_GPU=%s REUSE_HEAD_TARGETS=%s',
            bool(eff.TIMING), bool(eff.LIMIT_WORKER_THREADS),
            bool(eff.RC_KEEP_GPU), bool(eff.REUSE_HEAD_TARGETS))
        logger.info(
            '   - Thread env: OMP=%s MKL=%s OPENBLAS=%s NUMEXPR=%s '
            'torch_threads=%s',
            os.environ.get('OMP_NUM_THREADS', ''),
            os.environ.get('MKL_NUM_THREADS', ''),
            os.environ.get('OPENBLAS_NUM_THREADS', ''),
            os.environ.get('NUMEXPR_NUM_THREADS', ''),
            torch.get_num_threads())

    # K1 distillation: frozen teacher ensemble is a separate object.  Building
    # it preserves the global RNG state, so student init / DataLoader shuffle /
    # augmentation streams stay identical to the pure-supervision run.
    distill_teacher = None
    if cfg.DISTILL.ENABLE and float(cfg.DISTILL.LAMBDA) > 0.0:
        from utils.distill import build_teacher_ensemble
        distill_teacher = build_teacher_ensemble(cfg, device=device)
        teacher_bytes = sum(p.numel() * p.element_size()
                            for t in distill_teacher.teachers
                            for p in t.parameters())
        logger.info('   - Distillation teacher ensemble: %d frozen models, '
                    '%s params total, %.1f MB weights, lambda=%.3g',
                    distill_teacher.num_teachers,
                    format(distill_teacher.teacher_params, ',d'),
                    teacher_bytes / (1024.0 ** 2), float(cfg.DISTILL.LAMBDA))
    elif cfg.DISTILL.ENABLE:
        logger.info('   - Distillation enabled with lambda=0: teacher forward '
                    'skipped, loss equals pure GT supervision')

    # TensorBoard 图像面板：固定一组验证样本，启动时写增强阶段图，
    # 首个验证轮写 pipeline 四级图，之后每轮写同一批样本的预测。
    # 只影响监控，不参与选权。
    viz_batch = None
    tb_pipeline_written = False
    if args.rank == 0 and tb_writer is not None:
        viz_batch = _tb_viz_batch(val_loader, cfg, logger)
        if viz_batch is not None:
            tb_figures.write_augment_stages(
                tb_writer, cfg, viz_batch['images'],
                {'imgpath': viz_batch['titles']},
                style_aug=tb_style_aug, deepaug=deepaugment,
                device=device, logger=logger)
            logger.info('   - TensorBoard image panel: %d fixed validation samples',
                        len(viz_batch['titles']))

    # Observe-only drift uses the pretrained/build init, never a resume weight.
    drift_snapshot = None
    if grouped_backbone_lr(cfg):
        drift_snapshot = capture_backbone_init_snapshot(model)
        drift_snapshot['source'] = 'pretrained_or_build_init'

    # Load checkpoints
    checkpoint_file = osp.join(output_dir, f'checkpoint.pth.tar')
    if cfg.AUTO_RESUME and osp.exists(checkpoint_file):
        last_epoch, best_score = load_checkpoint(
                        checkpoint_file,
                        model,
                        optimizer,
                        scaler,
                        device,
                        cfg=cfg)
        begin_epoch = last_epoch
        if grouped_backbone_lr(cfg):
            load_dict = torch.load(
                checkpoint_file, map_location='cpu', weights_only=False)
            restored = snapshot_from_checkpoint(
                load_dict.get('backbone_init_snapshot'))
            if restored is not None:
                drift_snapshot = restored
                logger.info(
                    '   - Restored backbone init snapshot from checkpoint '
                    '(source=%s); resume weights are not theta(0)',
                    drift_snapshot.get('source'))
            else:
                logger.info(
                    '   - Resume checkpoint has no init snapshot; keeping the '
                    'pretrained/build snapshot captured before load')
    else:
        begin_epoch = cfg.TRAIN.BEGIN_EPOCH
        last_epoch  = -1
        best_score  = 1e20

    # For validation
    camera = load_camera_intrinsics(cfg.DATASET.CAMERA)
    keypts_true_3D = load_tango_3d_keypoints(cfg.DATASET.KEYPOINTS)

    # ---------------------------------------
    # Main loop
    # ---------------------------------------
    score   = best_score
    probe_csv = osp.join(probe_dir(cfg.ROOT, cfg.EXP_NAME), 'online_probe.csv')
    for epoch in range(begin_epoch, cfg.TRAIN.END_EPOCH):
        # 每轮重新判定。VALID_FREQ>1 时，非验证轮不能沿用上一轮的 is_best，
        # 否则未验证的权重会连续覆盖 model_best。
        is_best = False
        # Learning rate adjustment
        adjust_learning_rate(optimizer, epoch, cfg)
        _tb_add(tb_writer, 'opt/lr', current_base_lr(optimizer, cfg), epoch+1)
        log_epoch_group_lrs(
            optimizer, cfg, epoch+1, tb_add=_tb_add, writer=tb_writer)

        # Single epoch training
        t_epoch = time.time()
        train_losses, ms_per_batch = do_train(epoch,
                 cfg,
                 model,
                 train_loader,
                 optimizer,
                 log_dir=log_dir,
                 device=device,
                 scaler=scaler,
                 rank=args.rank,
                 style_augmentor=style_augmentor,
                 teacher=distill_teacher)
        epoch_seconds = time.time() - t_epoch
        _tb_add(tb_writer, 'perf/epoch_seconds', epoch_seconds, epoch+1)
        _tb_add(tb_writer, 'perf/ms_per_batch', ms_per_batch, epoch+1)
        if (drift_snapshot is not None
                and (epoch + 1) in (1, 5, 10, 20, 30)):
            drifts = compute_backbone_drift(model, drift_snapshot)
            log_backbone_drift(
                drifts, epoch+1, tb_add=_tb_add, writer=tb_writer)
        if 'original_samples' in train_losses and epoch_seconds > 0:
            orig_n = float(train_losses['original_samples'])
            view_n = float(train_losses.get('expanded_views', orig_n))
            train_losses['original_images_per_s'] = orig_n / epoch_seconds
            train_losses['expanded_views_per_s'] = view_n / epoch_seconds
            logger.info(
                'Surface-pair coverage: original %d, views %d, four-view %d '
                '(%.3f), views/sample %.3f, microbatches/step %.2f, '
                '%.2f orig/s, %.2f views/s, epoch %.1fs',
                int(orig_n), int(view_n),
                int(train_losses.get('four_view_samples', 0)),
                float(train_losses.get('four_view_fraction', 0.0)),
                float(train_losses.get('mean_views_per_sample', 1.0)),
                float(train_losses.get('microbatches_per_step', 1.0)),
                float(train_losses['original_images_per_s']),
                float(train_losses['expanded_views_per_s']),
                epoch_seconds)
            logger.info(
                'Surface-pair combos: L++ %.4g L+- %.4g L-+ %.4g L-- %.4g '
                'R_same %.4g R_opp %.4g |I| %.4g robust-mean %.4g '
                'select same/opp/tie %.3f/%.3f/%.3f '
                'sat ++/+-/-+/-- %.4f/%.4f/%.4f/%.4f '
                'under ++/+-/-+/-- %.4f/%.4f/%.4f/%.4f',
                float(train_losses.get('mean_loss_pp', 0.0)),
                float(train_losses.get('mean_loss_pn', 0.0)),
                float(train_losses.get('mean_loss_np', 0.0)),
                float(train_losses.get('mean_loss_nn', 0.0)),
                float(train_losses.get('R_same', 0.0)),
                float(train_losses.get('R_opposite', 0.0)),
                float(train_losses.get('mean_abs_interaction', 0.0)),
                float(train_losses.get('robust_minus_mean', 0.0)),
                float(train_losses.get('same_selected_fraction', 0.0)),
                float(train_losses.get('opposite_selected_fraction', 0.0)),
                float(train_losses.get('tie_fraction', 0.0)),
                float(train_losses.get('sat_pp', 0.0)),
                float(train_losses.get('sat_pn', 0.0)),
                float(train_losses.get('sat_np', 0.0)),
                float(train_losses.get('sat_nn', 0.0)),
                float(train_losses.get('under_pp', 0.0)),
                float(train_losses.get('under_pn', 0.0)),
                float(train_losses.get('under_np', 0.0)),
                float(train_losses.get('under_nn', 0.0)))
        if getattr(getattr(cfg.TRAIN, 'EFFICIENCY', None), 'TIMING', False):
            for tag, key in (
                ('perf/samples_per_s', 'samples_per_s'),
                ('perf/data_wait_ms', 'data_wait_ms'),
                ('perf/data_wait_ratio', 'data_wait_ratio'),
                ('perf/timing_samples', 'timing_samples'),
                ('perf/batch_ms_median', 'batch_ms_median'),
                ('perf/batch_ms_p95', 'batch_ms_p95'),
                ('perf/peak_memory_mb', 'peak_memory_mb'),
                ('perf/peak_memory_reserved_mb', 'peak_memory_reserved_mb'),
            ):
                if key in train_losses:
                    _tb_add(tb_writer, tag, train_losses[key], epoch+1)
        if deepaugment is not None:
            # 预取队列已排空，计数来自实际进入 CAE 的图像。
            counts = deepaugment.latent_counts
            logger.info('CAE latent counts %s, skip_global_flip=%s',
                        counts.tolist(), deepaugment.skip_global_flip)
            _tb_add(tb_writer, 'augment/cae_images', counts.sum(), epoch+1)
            _tb_add(tb_writer, 'augment/cae_option5', counts[5], epoch+1)
            counts.fill(0)
        if style_pipeline is not None and hasattr(style_pipeline, 'stats_since_reset'):
            d2_stats = style_pipeline.stats_since_reset()
            if d2_stats:
                logger.info(
                    'D2 local exposure: triggered %d/%d (%.3f), sat %.4f, '
                    'under %.4f, grad_ret %.4f, kp new/orig/damaged %.3f/%.3f/%.3f, '
                    'brightness_abs %.4f, outside_weight %.4f, stack(any) %.3f',
                    d2_stats['triggered'], d2_stats['images'],
                    d2_stats['trigger_rate'], d2_stats['saturation_rate'],
                    d2_stats['underexposure_rate'],
                    d2_stats['gradient_energy_retention'],
                    d2_stats['keypoint_new_damage_count'],
                    d2_stats['keypoint_original_damage_count'],
                    d2_stats['keypoint_damage_count'],
                    d2_stats['brightness_change_abs_mean_support'],
                    d2_stats['outside_foreground_weight_share'],
                    d2_stats['stack_any_rate'])
                logger.info(
                    'D2 surface reflectance: highlight %d, nonzero %d (%.3f), '
                    'rms %.6f, abs %.6f, conserve %.3e, highlight_sat %.4f, '
                    'A %.6f',
                    int(d2_stats.get('highlight_count', 0)),
                    int(d2_stats.get('reflectance_nonzero_count', 0)),
                    float(d2_stats.get('reflectance_nonzero_rate', 0.0)),
                    float(d2_stats.get('reflectance_rms', 0.0)),
                    float(d2_stats.get('reflectance_abs_mean', 0.0)),
                    float(d2_stats.get('reflectance_conservation_error', 0.0)),
                    float(d2_stats.get('highlight_saturation_rate', 0.0)),
                    float(d2_stats.get('reflectance_A_mean', 0.0)))
                if d2_stats.get('allocation') not in (None, 'off'):
                    original_valid = int(d2_stats.get('original_valid_d2', 0))
                    actual_valid = int(d2_stats.get('actual_valid_d2', 0))
                    worker_triggered = int(d2_stats.get('triggered', 0))
                    logger.info(
                        'D2 allocation %s: original_valid %d, actual_valid %d, '
                        'worker_triggered %d, swap_pairs %d, match %s, '
                        'hist_before %s, hist_after %s, '
                        'co(RC/CAE/Style) %d/%d/%d',
                        d2_stats.get('allocation'), original_valid, actual_valid,
                        worker_triggered, int(d2_stats.get('swap_pairs', 0)),
                        bool(original_valid == actual_valid
                             and actual_valid == worker_triggered),
                        d2_stats.get('aug_count_hist_before'),
                        d2_stats.get('aug_count_hist_after'),
                        int(d2_stats.get('d2_randconv_count', 0)),
                        int(d2_stats.get('d2_cae_count', 0)),
                        int(d2_stats.get('d2_style_count', 0)))
                    if original_valid != actual_valid:
                        logger.error(
                            'D2 allocation valid-count mismatch: '
                            'original %d vs actual %d',
                            original_valid, actual_valid)
                    if actual_valid != worker_triggered:
                        logger.error(
                            'D2 allocation worker trigger mismatch: '
                            'planned valid %d vs worker triggered %d',
                            actual_valid, worker_triggered)
                for tag, key in (
                    ('augment/d2_trigger_rate', 'trigger_rate'),
                    ('augment/d2_saturation_rate', 'saturation_rate'),
                    ('augment/d2_underexposure_rate', 'underexposure_rate'),
                    ('augment/d2_gradient_retention', 'gradient_energy_retention'),
                    ('augment/d2_keypoint_damage', 'keypoint_damage_count'),
                    ('augment/d2_keypoint_original_damage',
                     'keypoint_original_damage_count'),
                    ('augment/d2_keypoint_new_damage',
                     'keypoint_new_damage_count'),
                    ('augment/d2_keypoint_touched', 'keypoint_touched_count'),
                    ('augment/d2_weighted_area_px', 'weighted_area_px'),
                    ('augment/d2_brightness_abs_mean_support',
                     'brightness_change_abs_mean_support'),
                    ('augment/d2_outside_foreground_weight_share',
                     'outside_foreground_weight_share'),
                    ('augment/d2_region_area_frac', 'region_area_frac'),
                    ('augment/d2_region_compactness', 'region_compactness'),
                    ('augment/d2_region_components', 'region_components'),
                    ('augment/d2_stack_style_rate', 'stack_style_rate'),
                    ('augment/d2_stack_deepaug_rate', 'stack_deepaug_rate'),
                    ('augment/d2_stack_rcmix_rate', 'stack_rcmix_rate'),
                    ('augment/d2_stack_any_rate', 'stack_any_rate'),
                    ('augment/d2_direction_violation_rate',
                     'direction_violation_rate'),
                    ('augment/d2_outside_support_changed_px',
                     'outside_support_changed_px'),
                    ('augment/d2_highlight_count', 'highlight_count'),
                    ('augment/d2_reflectance_nonzero_rate',
                     'reflectance_nonzero_rate'),
                    ('augment/d2_reflectance_rms', 'reflectance_rms'),
                    ('augment/d2_reflectance_abs_mean',
                     'reflectance_abs_mean'),
                    ('augment/d2_reflectance_conservation_error',
                     'reflectance_conservation_error'),
                    ('augment/d2_highlight_saturation_rate',
                     'highlight_saturation_rate'),
                    ('augment/d2_reflectance_A_mean', 'reflectance_A_mean'),
                ):
                    _tb_add(tb_writer, tag, d2_stats.get(key, 0.0), epoch+1)
        for name, value in train_losses.items():
            _tb_add(tb_writer, f'train/{name}', value, epoch+1)
        # 训练专用中间层几何头的逐 epoch 监控（F: 各层样本数；G: 融合权重与熵）
        base_model = model.module if hasattr(model, 'module') else model
        for head in getattr(base_model, 'heads', []):
            pop_metrics = getattr(head, 'pop_epoch_tb_metrics', None)
            if pop_metrics is None:
                continue
            try:
                metrics = pop_metrics()
                for tag, value in metrics.items():
                    _tb_add(tb_writer, tag, value, epoch+1)
                if getattr(head, 'is_dense_head', False):
                    logger.info(
                        'Dense epoch stats: valid %d fg %d xyz %d samples %d '
                        'empty_fg_ratio %.4f empty_valid_ratio %.4f valid_pixel_ratio %.4f',
                        metrics.get('train/dense_valid_count', 0),
                        metrics.get('train/dense_fg_valid_count', 0),
                        metrics.get('train/dense_xyz_valid_count', 0),
                        metrics.get('train/dense_sample_count', 0),
                        metrics.get('train/dense_empty_sample_ratio', 0.0),
                        metrics.get('train/dense_empty_valid_sample_ratio', 0.0),
                        metrics.get('train/dense_valid_pixel_ratio', 0.0))
            except Exception:
                pass

        if not args.distributed or (args.distributed and args.rank == 0):
            # Validate on the fraction of dataset
            if (epoch+1) % cfg.TRAIN.VALID_FREQ == 0:
                score, val_metrics = do_valid(epoch,
                                 cfg,
                                 model,
                                 val_loader,
                                 camera,
                                 keypts_true_3D,
                                 valid_fraction=cfg.TRAIN.VALID_FRACTION,
                                 log_dir=None,
                                 device=device,
                                 save_artifacts=False,
                                 return_metrics=True)
                for name, value in val_metrics.items():
                    _tb_add(tb_writer, f'val/{name}', value, epoch+1)

                # 同一批固定样本随 epoch 的预测演变（只追加图像，不改指标）
                tb_pipeline_written = _tb_log_viz(
                    tb_writer, cfg, model, viz_batch, device, epoch+1, logger,
                    camera=camera, xyz=keypts_true_3D,
                    pipeline_written=tb_pipeline_written)

                if score < best_score:
                    best_score = score
                    is_best = True
                else:
                    is_best = False

            # 训练内 probe：只记录指标，不保存权重/预测；失败不影响训练，也不自动中止
            if probe_loader is not None and (epoch+1) % max(1, cfg.TEST.PROBE_FREQ) == 0:
                try:
                    free_mb = (torch.cuda.mem_get_info(device)[0] / (1024 ** 2)
                               if device.type == 'cuda' else float('inf'))
                    if free_mb < cfg.TEST.PROBE_MIN_FREE_MB:
                        logger.warning('Probe skipped at epoch %d: only %.0f MB free',
                                       epoch+1, free_mb)
                    else:
                        _, probe_metrics = do_valid(epoch,
                                                    probe_cfg,
                                                    model,
                                                    probe_loader,
                                                    camera,
                                                    keypts_true_3D,
                                                    valid_fraction=None,
                                                    log_dir=None,
                                                    device=device,
                                                    phase='Probe',
                                                    save_artifacts=False,
                                                    return_metrics=True,
                                                    show_progress=False)
                        _append_probe_csv(probe_csv, epoch+1, probe_metrics)
                        for name, value in probe_metrics.items():
                            _tb_add(tb_writer, f'probe/{name}', value, epoch+1)
                        logger.info('Probe %02d: final_pose %.4f | eR %.2f deg | eT %.3f m',
                                    epoch+1,
                                    probe_metrics.get('final_pose', float('nan')),
                                    probe_metrics.get('heat_eR', float('nan')),
                                    probe_metrics.get('heat_eT', float('nan')))
                except Exception as e:
                    logger.warning('Probe failed at epoch %d: %s', epoch+1, e)
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                finally:
                    model.train()

            # Save
            save_checkpoint({
                'epoch': epoch+1,
                'backbone': cfg.MODEL.BACKBONE.NAME,
                'heads': cfg.MODEL.HEAD.NAMES,
                'state_dict': model.state_dict(),
                'best_state_dict': model.module.state_dict() if args.distributed else model.state_dict(),
                'best_score': best_score,
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict() if scaler is not None else None,
                'backbone_lr': backbone_lr_checkpoint_metadata(cfg, optimizer),
                'backbone_init_snapshot': snapshot_to_checkpoint(drift_snapshot),
            }, is_best, epoch+1==cfg.TRAIN.END_EPOCH, output_dir)

            # 最后 N 个 epoch 另存纯 state_dict，只作留档。zznet-S 主实验固定 model_final。
            keep_last = int(cfg.TRAIN.SAVE_LAST_EPOCHS)
            if keep_last > 0 and epoch + 1 > cfg.TRAIN.END_EPOCH - keep_last:
                save_epoch_state(
                    model.module.state_dict() if args.distributed else model.state_dict(),
                    epoch + 1, output_dir)

    if tb_writer is not None:
        try:
            tb_writer.flush()
            tb_writer.close()
        except Exception:
            pass

    # 训练结束后显式关闭增强进程池：其子进程是非 daemon，解释器退出时会一直 join，
    # 导致训练跑完后进程不退出并继续占用显存
    if style_pipeline is not None:
        style_pipeline.close()

if __name__=='__main__':
    main(cfg)
