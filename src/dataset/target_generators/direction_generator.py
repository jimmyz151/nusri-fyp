'''
Geometry-aware middle-layer supervision targets.

Builds per-keypoint unit 3D directions from the Tango 3D keypoints.  The
camera-frame target follows the repository convention: the dataset stores
``rotationmatrix = quat2dcm(q_gt)`` and ``project_keypoints`` applies
``rotationmatrix.T`` to map object coordinates into the camera frame.
Therefore the object-to-camera rotation is ``rotationmatrix.T`` and:

* ``fixed``:    d_i = u_i (object-frame unit direction, experiment A)
* ``camera``:   d_i = rotationmatrix.T @ u_i (experiment B / MidGeom-C)
* ``viewpoint``: d_i = Q @ rotationmatrix.T @ u_i, where Q is the minimal
  rotation mapping the unit target-center viewing direction v to the camera
  optical axis e_z (experiment D / MiDGeom-D).

Optional ``body_rotation`` (MiDGeom-BodyRotation) keeps ``unit_directions``
and, only when enabled with ``frame='camera'``, replaces the camera-frame
radial with ``R @ C @ u_i``.  ``C`` is a fixed +90 deg rotation about object
+Z.  The generator rejects ``body_rotation`` with any non-camera frame.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np


def _unit(v):
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n <= 1e-12:
        raise ValueError('cannot normalize a zero or non-finite vector')
    return v / n


def _skew(v):
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]], dtype=np.float64)


def minimal_rotation(src, dst):
    """Return a proper rotation matrix Q with ``Q @ src = dst``.

    Both inputs are normalized internally.  When the vectors are antiparallel
    the 180-degree rotation about a deterministic axis orthogonal to ``src``
    is used, so the mapping remains proper (det(Q) = +1).
    """
    s = _unit(src)
    t = _unit(dst)
    cross = np.cross(s, t)
    sin_norm = float(np.linalg.norm(cross))
    dot = float(np.dot(s, t))
    if sin_norm <= 1e-8:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(s[0])) > 0.9:
            axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = axis - float(np.dot(axis, s)) * s
        axis = _unit(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    axis = cross / sin_norm
    angle = np.arctan2(sin_norm, dot)
    k = _skew(axis)
    return (np.eye(3, dtype=np.float64)
            + np.sin(angle) * k
            + (1.0 - np.cos(angle)) * (k @ k))


class DirectionGenerator(object):
    """Per-keypoint 3D unit direction target ``[K, 3]``.

    Args:
        keypoints_3d: [K, 3] object-frame keypoint coordinates.
        frame: 'fixed' = object-frame unit directions (experiment A);
               'camera' = GT camera-frame directions (experiment B);
               'viewpoint' = GT camera directions rotated by the minimal
               rotation mapping the target-center viewing direction to e_z
               (experiment D / MiDGeom-D).
        body_rotation: if True, camera-frame targets become
               rotationmatrix.T @ C @ u_i with C a +90 deg rotation about
               object +Z.  Rejected unless frame is 'camera'.
    """

    def __init__(self, keypoints_3d, frame='camera', body_rotation=False):
        points = np.asarray(keypoints_3d, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('keypoints_3d must be [K, 3]')
        self.frame = str(frame)
        if self.frame not in ('fixed', 'camera', 'viewpoint'):
            raise ValueError(
                "direction frame must be 'fixed', 'camera' or 'viewpoint'")
        self.body_rotation = bool(body_rotation)
        if self.body_rotation and self.frame != 'camera':
            raise ValueError(
                'body_rotation requires camera-frame directions')
        self.center = points.mean(axis=0)
        vectors = points - self.center[None, :]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 0.0):
            raise ValueError('keypoint coincides with the keypoint center')
        self.unit_directions = (vectors / norms).astype(np.float32)
        self.body_directions = None
        if self.body_rotation:
            # Object-frame +90 deg about +Z: C @ [x, y, z] = [-y, x, z].
            rot_z90 = np.array([[0., -1., 0.],
                                [1.,  0., 0.],
                                [0.,  0., 1.]], dtype=np.float64)
            self.body_directions = (
                self.unit_directions.astype(np.float64) @ rot_z90.T)

    def __call__(self, rotationmatrix=None, translation=None):
        if self.frame == 'fixed':
            return self.unit_directions.copy()
        if rotationmatrix is None:
            raise ValueError(f'{self.frame}-frame directions require rotationmatrix')
        rotation = np.asarray(rotationmatrix, dtype=np.float64)
        if rotation.shape != (3, 3):
            raise ValueError(f'rotationmatrix must be [3, 3], got {rotation.shape}')
        if self.body_rotation:
            # Row form of R_object_to_camera @ C @ u_i, R = rotationmatrix.T.
            return (self.body_directions @ rotation).astype(np.float32)
        # Row form of R_object_to_camera @ u_i, with R_object_to_camera = R.T.
        d_cam = (self.unit_directions.astype(np.float64) @ rotation)
        if self.frame == 'camera':
            return d_cam.astype(np.float32)
        # Viewpoint-aligned frame (experiment D): c is the target center in
        # the camera frame; Q rotates the target viewing direction onto +e_z.
        if translation is None:
            raise ValueError('viewpoint-frame directions require translation')
        t = np.asarray(translation, dtype=np.float64).reshape(-1)
        if t.shape != (3,):
            raise ValueError(f'translation must be [3], got {tuple(t.shape)}')
        center_cam = rotation.T @ self.center + t
        v = _unit(center_cam)
        q = minimal_rotation(v, np.array([0.0, 0.0, 1.0]))
        return (d_cam @ q.T).astype(np.float32)
