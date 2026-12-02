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
        logger.info('   - Best model saved to {}'.format(join(output_dir, 'model_best.pth.tar')))

    if is_final:
        torch.save(
            states['best_state_dict'],
            join(output_dir, 'model_final.pth.tar')
        )
        logger.info('   - Final model saved to {}'.format(join(output_dir, 'model_final.pth.tar')))

def save_epoch_state(state_dict, epoch, output_dir):
    """Save a plain state_dict for one epoch (loadable by tools/test.py).

    Used by TRAIN.SAVE_LAST_EPOCHS to keep the last N epochs for offline
    model selection on the target domain.
    """
    path = join(output_dir, 'model_e{:02d}.pth.tar'.format(epoch))
    torch.save(state_dict, path)
    logger.info('   - Epoch model saved to {}'.format(path))

def load_checkpoint(checkpoint_file, model, optimizer=None, scaler=None, device=torch.device('cpu')):
    # Load checkpoint if it exists
    # PyTorch >= 2.6 默认 weights_only=True，会拒绝加载含 numpy 标量的旧 checkpoint，
    # 这里显式设为 False（仅加载本项目自己保存的 checkpoint）。
    load_dict = torch.load(checkpoint_file, map_location=device, weights_only=False)

    # Load model checkpoint
    model.load_state_dict(load_dict['state_dict'], strict=True)

    # Load optimizer checkpoint
    if optimizer is not None:
        optimizer.load_state_dict(load_dict['optimizer'])

        # Load manually to CUDA
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)

    # Load scaler
    if scaler is not None:
        scaler.load_state_dict(load_dict['scaler'])

    epoch = load_dict['epoch']
    logger.info(f'Checkpoint loaded from {checkpoint_file} at epoch {epoch}')

    return epoch, load_dict['best_score']