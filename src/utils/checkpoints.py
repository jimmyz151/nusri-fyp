'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import logging
from os.path import join

import torch

logger = logging.getLogger(__name__)

''' Utility functions for handling model checkpoints '''

def save_checkpoint(states, is_best, is_final, output_dir, filename='checkpoint.pth.tar'):
    torch.save(states, join(output_dir, filename))
    logger.info('   - Checkpoint saved to {}'.format(join(output_dir, filename)))

    if is_best and 'state_dict' in states:
        torch.save(
            states['best_state_dict'],
            join(output_dir, 'model_best.pth.tar')
        )
        logger.info('   - Best model saved to {} (epoch {})'.format(
            join(output_dir, 'model_best.pth.tar'), states.get('epoch')))

    if is_final:
        torch.save(
            states['best_state_dict'],
            join(output_dir, 'model_final.pth.tar')
        )
        logger.info('   - Final model saved to {}'.format(join(output_dir, 'model_final.pth.tar')))

def save_epoch_state(state_dict, epoch, output_dir):
    """Save a plain state_dict for one epoch (loadable by tools/test.py).

    Used by TRAIN.SAVE_LAST_EPOCHS to keep the last N epochs on disk.
    The reported weight is model_final for zznet-S and model_best for the
    historical B line.
    """
    path = join(output_dir, 'model_e{:02d}.pth.tar'.format(epoch))
    torch.save(state_dict, path)
    logger.info('   - Epoch model saved to {}'.format(path))

def load_checkpoint(checkpoint_file, model, optimizer=None, scaler=None, device=torch.device('cpu'), cfg=None):
    # Load checkpoint if it exists.
    # PyTorch >= 2.6 默认 weights_only=True，会拒绝加载含 numpy 标量的旧 checkpoint，
    # 这里显式设为 False（仅加载本项目自己保存的 checkpoint）。
    # 整份先放在 CPU。模型已经在 device 上，load_state_dict 会把权重复制过去；
    # 优化器的动量也按各参数当前设备恢复。device 不再当作 map_location：
    # 默认 AdamW 的 step 留在 CPU。搬到 GPU 后，偏差校正会逐参数 .item()，每步都同步。
    load_dict = torch.load(checkpoint_file, map_location='cpu', weights_only=False)

    # Load model checkpoint
    model.load_state_dict(load_dict['state_dict'], strict=True)

    # Load optimizer checkpoint
    if optimizer is not None:
        if cfg is not None:
            from solver.backbone_lr import validate_resume_optimizer
            validate_resume_optimizer(load_dict, cfg, optimizer)
        optimizer.load_state_dict(load_dict['optimizer'])

    # Load scaler
    if scaler is not None:
        scaler.load_state_dict(load_dict['scaler'])

    epoch = load_dict['epoch']
    logger.info(f'Checkpoint loaded from {checkpoint_file} at epoch {epoch}')

    return epoch, load_dict['best_score']