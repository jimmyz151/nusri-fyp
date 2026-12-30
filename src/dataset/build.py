'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import numpy as np
import random

from .ROISPEEDPLUSDataset import ROISPEEDPLUSDataset
from .transforms        import *
from .target_generators import (
    HeatmapGenerator, DirectionGenerator, PairGeometryDirectionGenerator,
    PairDirectionGenerator, DenseTargetGenerator)
from utils.utils        import load_tango_3d_keypoints

# Optional path only. Default False keeps historical worker init unchanged.
_LIMIT_WORKER_THREADS = False


def _seed_worker(worker_id):
    """ Set seeds for dataloader workers. For more information, see below

    https://pytorch.org/docs/stable/notes/randomness.html#dataloader
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    if _LIMIT_WORKER_THREADS:
        import cv2
        cv2.setNumThreads(1)

def build_dataset(cfg, split='train', load_labels=True):

    transforms = build_transforms(cfg, is_train=(split=='train'), load_labels=load_labels)

    # Specify target generators only if loading labels
    if load_labels:
        target_generators = []
        direction_generator = None
        for h in cfg.MODEL.HEAD.LOSS_HEADS:
            if h in ('heatmap', 'heatmap_ds'):
                # Deep-supervision heatmap head shares the 11-keypoint target.
                g = HeatmapGenerator(
                    [int(in_size/cfg.DATASET.OUTPUT_SIZE[0])
                     for in_size in cfg.DATASET.INPUT_SIZE],
                    cfg.DATASET.NUM_KEYPOINTS, cfg.DATASET.SIGMA,
                    udp=cfg.DATASET.UDP,
                    input_size=cfg.DATASET.INPUT_SIZE,
                    reflect_roi=cfg.DATASET.ROI.REFLECT_KEYPOINTS,
                )
            elif h == 'geom_dir':
                if not cfg.MIDDLE_SUPERVISION.ENABLE:
                    raise ValueError(
                        'geom_dir supervision requires MIDDLE_SUPERVISION.ENABLE True')
                if direction_generator is None:
                    keypoints_3d = load_tango_3d_keypoints(cfg.DATASET.KEYPOINTS)
                    if str(cfg.MIDDLE_SUPERVISION.DIRECTION_LOSS) == 'pair_geometry':
                        # PairGeometry returns [7, 3]; historical H/B/Edge/Pair-T
                        # keep the original [11, 3] radial directions.
                        direction_generator = PairGeometryDirectionGenerator(
                            keypoints_3d,
                            frame=str(cfg.MIDDLE_SUPERVISION.DIRECTION_FRAME))
                    else:
                        direction_generator = DirectionGenerator(
                            keypoints_3d,
                            frame=str(cfg.MIDDLE_SUPERVISION.DIRECTION_FRAME))
                g = direction_generator
            elif h == 'pair_direction':
                if not bool(getattr(cfg.MODEL.HEAD, 'R_DIRECTION_ENABLE', False)):
                    raise ValueError(
                        'pair_direction supervision requires '
                        'MODEL.HEAD.R_DIRECTION_ENABLE True')
                keypoints_3d = load_tango_3d_keypoints(cfg.DATASET.KEYPOINTS)
                g = PairDirectionGenerator(keypoints_3d, frame='camera')
            elif h == 'pair_midpoint':
                if not bool(getattr(cfg.MODEL.HEAD, 'R_MIDPOINT_ONLY', False)):
                    raise ValueError(
                        'pair_midpoint supervision requires '
                        'MODEL.HEAD.R_MIDPOINT_ONLY True')
                # Reuses the existing heatmap/keypoints targets; no new field.
                g = None
            elif h == 'cad_readout':
                if not bool(getattr(getattr(cfg, 'CAD_READOUT', None),
                                    'ENABLE', False)):
                    raise ValueError(
                        'cad_readout supervision requires '
                        'CAD_READOUT.ENABLE True')
                # Reuses keypoints / rotationmatrix / translation targets.
                g = None
            elif h == 'dense':
                if cfg.MODE != 'dense':
                    raise ValueError("head 'dense' requires MODE=dense")
                # Only the synthetic training split builds the mutable dense
                # labels; validation/test keep the static asset for decoding
                # and never generate GT dense labels.
                g = DenseTargetGenerator(cfg, build_asset=(split == 'train'))
            else:
                raise ValueError(
                    f'{h} supervision needs a registered data adapter; only the '
                    'heatmap / heatmap_ds / geom_dir / pair_direction / '
                    'pair_midpoint / cad_readout / dense targets exist in this tree')

            target_generators.append(g)
    else:
        target_generators = None

    if not cfg.DATASET.ROI.ENABLE:
        raise ValueError('The heatmap path requires DATASET.ROI.ENABLE')
    dataset = ROISPEEDPLUSDataset(cfg, split, transforms, target_generators)

    return dataset

def get_dataloader(cfg, split='train', distributed=False, load_labels=True):

    if split=='train':
        images_per_gpu = cfg.TRAIN.IMAGES_PER_GPU
        shuffle = cfg.TRAIN.SHUFFLE
        num_workers = min(cfg.TRAIN.IMAGES_PER_GPU, cfg.TRAIN.WORKERS)
    else:
        images_per_gpu = cfg.TEST.IMAGES_PER_GPU
        shuffle = False
        num_workers = 0

    dataset = build_dataset(cfg,
                            split=split,
                            load_labels=load_labels)

    global _LIMIT_WORKER_THREADS
    _LIMIT_WORKER_THREADS = bool(
        split == 'train'
        and getattr(getattr(cfg.TRAIN, 'EFFICIENCY', None),
                    'LIMIT_WORKER_THREADS', False))

    if split=='train' and distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            dataset,
            shuffle=True,
            drop_last=True
        )
        shuffle = False # Shuffling done by sampler
    else:
        train_sampler = None

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=images_per_gpu,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=cfg.PIN_MEMORY,
        drop_last=(split == 'train'),
        worker_init_fn=_seed_worker,
        sampler=train_sampler
    )

    return data_loader
