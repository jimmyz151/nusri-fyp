'''
Geometry-aware middle-layer supervision targets.

Builds per-keypoint unit 3D directions from the Tango 3D keypoints.  The
camera-frame target follows the repository convention: the dataset stores
``rotationmatrix = quat2dcm(q_gt)`` and ``project_keypoints`` applies
``rotationmatrix.T`` to map object coordinates into the camera frame.
Therefore the object-to-camera rotation is ``rotationmatrix.T`` and
``d_i = rotationmatrix.T @ u_i``.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np


class DirectionGenerator(object):
    """Per-keypoint 3D unit direction target ``[K, 3]``.

    Args:
        keypoints_3d: [K, 3] object-frame keypoint coordinates.
        frame: 'fixed' = object-frame unit directions (experiment A);
               'camera' = GT camera-frame directions (experiment B).
    """

    def __init__(self, keypoints_3d, frame='camera'):
        points = np.asarray(keypoints_3d, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('keypoints_3d must be [K, 3]')
        self.frame = str(frame)
        if self.frame not in ('fixed', 'camera'):
            raise ValueError("direction frame must be 'fixed' or 'camera'")
        center = points.mean(axis=0, keepdims=True)
        vectors = points - center
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 0.0):
            raise ValueError('keypoint coincides with the keypoint center')
        self.unit_directions = (vectors / norms).astype(np.float32)

    def __call__(self, rotationmatrix=None):
        if self.frame == 'fixed':
            return self.unit_directions.copy()
        if rotationmatrix is None:
            raise ValueError('camera-frame directions require rotationmatrix')
        rotation = np.asarray(rotationmatrix, dtype=np.float32)
        if rotation.shape != (3, 3):
            raise ValueError(f'rotationmatrix must be [3, 3], got {rotation.shape}')
        # Row form of R_object_to_camera @ u_i, with R_object_to_camera = R.T.
        return (self.unit_directions @ rotation).astype(np.float32)
