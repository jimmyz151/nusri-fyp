"""Keep BLAS / OpenMP / torch CPU pools at one thread per process.

The 2027-01-01 dual-GPU LayerDecay / BackboneLR launch omitted these limits.
Each augment worker then opened 256 threads, the machine held ~4434 threads on
128 cores, GPU util repeatedly fell to 0%, and train steps slowed from ~300 ms
to 1200–1600 ms/batch.  Resume with the four limits restored ~280–340 ms/batch.

Set the environment before importing numpy / torch / OpenCV in the parent so
DataLoader and augment workers inherit it.  This does not change the model,
loss, augmentation definition, or random stream.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os

THREAD_ENV_KEYS = (
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
)


def enforce_single_thread_cpu_runtime():
    """Force one CPU thread per process for training and official tests."""
    for key in THREAD_ENV_KEYS:
        os.environ[key] = '1'
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass
