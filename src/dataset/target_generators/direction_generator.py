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
    """

    def __init__(self, keypoints_3d, frame='camera'):
        points = np.asarray(keypoints_3d, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('keypoints_3d must be [K, 3]')
        self.frame = str(frame)
        if self.frame not in ('fixed', 'camera', 'viewpoint'):
            raise ValueError(
                "direction frame must be 'fixed', 'camera' or 'viewpoint'")
        self.center = points.mean(axis=0)
        vectors = points - self.center[None, :]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 0.0):
            raise ValueError('keypoint coincides with the keypoint center')
        self.unit_directions = (vectors / norms).astype(np.float32)

    def __call__(self, rotationmatrix=None, translation=None):
        if self.frame == 'fixed':
            return self.unit_directions.copy()
        if rotationmatrix is None:
            raise ValueError(f'{self.frame}-frame directions require rotationmatrix')
        rotation = np.asarray(rotationmatrix, dtype=np.float64)
        if rotation.shape != (3, 3):
            raise ValueError(f'rotationmatrix must be [3, 3], got {rotation.shape}')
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


# PairGeometry uses the same Pair-R body pairs and attachments.
PAIR_GEOMETRY_I = (0, 1, 4, 5)
PAIR_GEOMETRY_J = (2, 3, 6, 7)
PAIR_GEOMETRY_ATTACHMENTS = (8, 9, 10)
PAIR_GEOMETRY_UNITS = 7


class PairGeometryDirectionGenerator(object):
    """Paired-geometry 3D unit directions ``[7, 3]``.

    Body pairs use the raw CAD difference ``u_k = (X_i - X_j) / ||X_i - X_j||``.
    Attachments keep the original MiDGeom-H radial definition
    ``u_a = (X_a - C) / ||X_a - C||`` with ``C`` the mean of all 11 keypoints.
    Camera-frame directions follow the repository convention
    ``d = rotationmatrix.T @ u`` (row form ``u @ rotationmatrix``).
    """

    def __init__(self, keypoints_3d, frame='camera'):
        points = np.asarray(keypoints_3d, dtype=np.float64)
        if points.shape != (11, 3):
            raise ValueError(
                f'PairGeometryDirectionGenerator expects [11, 3] CAD points, '
                f'got {points.shape}')
        self.frame = str(frame)
        if self.frame != 'camera':
            raise ValueError(
                "PairGeometryDirectionGenerator only supports frame 'camera'")
        self.pair_i = tuple(PAIR_GEOMETRY_I)
        self.pair_j = tuple(PAIR_GEOMETRY_J)
        self.attachments = tuple(PAIR_GEOMETRY_ATTACHMENTS)
        all_indices = self.pair_i + self.pair_j + self.attachments
        if (len(all_indices) != 11 or len(set(all_indices)) != 11
                or sorted(all_indices) != list(range(11))):
            raise ValueError(
                'PairGeometry indices must cover 11 unique keypoints')

        units = []
        for idx_i, idx_j in zip(self.pair_i, self.pair_j):
            delta = points[idx_i] - points[idx_j]
            units.append(_unit(delta))
        self.center = points.mean(axis=0)
        for idx_a in self.attachments:
            units.append(_unit(points[idx_a] - self.center))
        self.unit_directions = np.stack(units, axis=0).astype(np.float32)
        if self.unit_directions.shape != (PAIR_GEOMETRY_UNITS, 3):
            raise ValueError('PairGeometry unit directions must be [7, 3]')

    def __call__(self, rotationmatrix=None, translation=None):
        del translation  # PairGeometry directions never use translation.
        if rotationmatrix is None:
            raise ValueError('camera-frame pair-geometry directions require '
                             'rotationmatrix')
        rotation = np.asarray(rotationmatrix, dtype=np.float64)
        if rotation.shape != (3, 3):
            raise ValueError(
                f'rotationmatrix must be [3, 3], got {rotation.shape}')
        d_cam = self.unit_directions.astype(np.float64) @ rotation
        return d_cam.astype(np.float32)


class PairDirectionGenerator(object):
    """Camera-frame body-pair directions ``[4, 3]``.

    Reuses the first four labels of ``PairGeometryDirectionGenerator``:
    ``u_k = (X_i - X_j) / ||X_i - X_j||`` for pairs ``(0,2)(1,3)(4,6)(5,7)``,
    then ``d_k = rotationmatrix.T @ u_k``.  Attachment radial directions are
    not returned.
    """

    def __init__(self, keypoints_3d, frame='camera'):
        self.inner = PairGeometryDirectionGenerator(keypoints_3d, frame=frame)

    def __call__(self, rotationmatrix=None, translation=None):
        directions = self.inner(rotationmatrix, translation)
        if directions.shape != (PAIR_GEOMETRY_UNITS, 3):
            raise ValueError(
                f'PairGeometry directions must be [7, 3], got {directions.shape}')
        return np.ascontiguousarray(directions[:4], dtype=np.float32)
