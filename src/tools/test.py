'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import json
import os
import os.path as osp
import argparse

import _init_paths
from utils.thread_env import enforce_single_thread_cpu_runtime
enforce_single_thread_cpu_runtime()

import torch

from config import cfg, update_config
from nets   import build_spnv2, HeadEnsemble
from dataset import get_dataloader
from engine.inference  import do_valid
from utils.utils import set_seeds_cudnn, create_logger_directories, \
                        load_camera_intrinsics, load_tango_3d_keypoints, \
                        install_warning_hygiene
from utils.experiment_paths import table_dir

install_warning_hygiene()

def parse_args():
    parser = argparse.ArgumentParser(description='Test on SPNv2')

    # general
    parser.add_argument('--cfg',
                        help='experiment configure file name',
                        required=True,
                        type=str)

    parser.add_argument('opts',
                        help="Modify config options using the command-line",
                        default=None,
                        nargs=argparse.REMAINDER)

    args = parser.parse_args()

    return args

def csv_domain(csvfile):
    """Image-domain relative path of a label CSV (parent of its `labels/`)."""
    parts = str(csvfile).split('/')
    if 'labels' in parts:
        domain = '/'.join(parts[:parts.index('labels')])
        if domain:
            return domain
    return parts[0]


def resolve_weights(cfg):
    """显式指定的文件必须存在，不允许把拼错的 epoch 偷换为 best。"""
    if cfg.TEST.ENSEMBLE_MODELS:
        if cfg.TEST.MODEL_FILE:
            raise ValueError('Specify either MODEL_FILE or ENSEMBLE_MODELS')
        paths = [osp.join(cfg.ROOT, p) for p in cfg.TEST.ENSEMBLE_MODELS]
        if len(set(map(osp.realpath, paths))) != len(paths):
            raise ValueError('Duplicate ensemble member')
    else:
        # Method-line runs (research) report model_final like the main line;
        # the historical ViT-B protocol keeps model_best.
        reported_final = (cfg.MODE == 'research'
                          or cfg.MODEL.BACKBONE.NAME == 'vitpose_vits16')
        default = 'model_final.pth.tar' if reported_final else 'model_best.pth.tar'
        relative = cfg.TEST.MODEL_FILE or osp.join(cfg.EXP_NAME, default)
        paths = [osp.join(cfg.OUTPUT_DIR, relative)]
    for path in paths:
        if not osp.isfile(path):
            raise FileNotFoundError(path)
    return paths


def main(cfg):
    args = parse_args()
    update_config(cfg, args)

    # Load model(s) to test
    weights = resolve_weights(cfg)
    ensemble_files = weights if cfg.TEST.ENSEMBLE_MODELS else []
    if not ensemble_files:
        cfg.defrost()
        cfg.TEST.MODEL_FILE = weights[0]
        cfg.freeze()

    # Logger & directories
    logger, output_dir, _ = create_logger_directories(cfg, 'test')
    result_dir = table_dir(cfg.RESULT_DIR, cfg.EXP_NAME)
    if cfg.MODE == 'research' or cfg.MODEL.BACKBONE.NAME == 'vitpose_vits16':
        domain_dir = osp.join(result_dir, csv_domain(cfg.TEST.TEST_CSV))
        if osp.lexists(domain_dir):
            raise FileExistsError(f'Existing reported evaluation: {domain_dir}')

    # Set all seeds & cudNN
    set_seeds_cudnn(cfg, seed=cfg.SEED)

    # GPU?  CUDA False 可强制 CPU；CUDA True 但初始化失败时给出明确告警，
    # 避免静默退回 CPU 后长时间卡住。
    use_cuda = cfg.CUDA and torch.cuda.is_available()
    device = torch.device('cuda:0') if use_cuda else torch.device('cpu')
    logger.info(f'   - Device: {device}')
    if cfg.CUDA and not use_cuda:
        logger.warning('CUDA requested but unavailable; running on CPU (slow)')

    # Complete network
    # 全模型严格加载，推理无需再读取预训练权重或联网。
    init_cfg = cfg.clone()
    init_cfg.defrost()
    if 'vitpose' in cfg.MODEL.BACKBONE.NAME:
        init_cfg.MODEL.BACKBONE.PRETRAINED = None
    init_cfg.MODEL.PRETRAIN_FILE = None
    init_cfg.freeze()
    if ensemble_files:
        members = []
        for path in ensemble_files:
            member = build_spnv2(init_cfg)
            member.load_state_dict(torch.load(path, map_location='cpu'), strict=True)
            members.append(member)
            logger.info('   - Ensemble member loaded from {}'.format(path))
        model = HeadEnsemble(members)
        logger.info('   - Ensemble: per-head mean over {} sessions (paper †)'
                    .format(len(members)))
    else:
        model = build_spnv2(init_cfg)

        # Load checkpoint
        if cfg.TEST.MODEL_FILE:
            model.load_state_dict(torch.load(cfg.TEST.MODEL_FILE, map_location='cpu'), strict=True)
            logger.info('   - Model loaded from {}'.format(cfg.TEST.MODEL_FILE))
    model = model.to(device)

    # Inference cost (Params / FLOPs; latency when TEST.REPORT_COST is on).
    # Never part of the accuracy path. Written to
    # results/tables/<category>/<EXP>/cost.json next to the domain folders.
    if not ensemble_files:
        from utils.cost import measure_cost
        try:
            cost = measure_cost(model, cfg, device,
                                with_latency=bool(cfg.TEST.REPORT_COST))
            cost['latency_measured'] = bool(cfg.TEST.REPORT_COST)
            os.makedirs(result_dir, exist_ok=True)
            with open(osp.join(result_dir, 'cost.json'), 'w') as handle:
                json.dump(cost, handle, indent=2)
            logger.info('   - Inference cost: %s', json.dumps(cost))
        except Exception as exc:  # noqa: BLE001 - a cost report must not stop the eval
            logger.warning('Inference cost report skipped: %s', exc)

    # Dataloaders
    test_loader = get_dataloader(cfg, split='test', load_labels=True)

    # For validation
    camera = load_camera_intrinsics(cfg.DATASET.CAMERA)
    keypts_true_3D = load_tango_3d_keypoints(cfg.DATASET.KEYPOINTS)

    # ---------------------------------------
    # Main Test
    # ---------------------------------------
    score = do_valid(0,
                     cfg,
                     model,
                     test_loader,
                     camera,
                     keypts_true_3D,
                     valid_fraction=None,
                     log_dir=result_dir,
                     device=device,
                     phase='Testing')

if __name__=='__main__':
    main(cfg)
