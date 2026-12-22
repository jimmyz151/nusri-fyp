"""Shared geometry helpers for the dense (EPOS-style) surface front end.

The dense head predicts on a fixed 112x112 output grid.  The grid uses the same
endpoint convention as UDP heatmaps:

    crop_pixel = grid_index * (448 - 1) / (112 - 1) = grid_index * 447 / 111

The RoI affine from ``utils.roi.crop_resize`` is ``(sx, sy, ox, oy)`` with

    original_pixel = crop_pixel / (sx, sy) + (ox, oy)

Labels, inference decoding and the synthetic geometry tests all use the helpers
in this module so there is one definition of the output grid.

Camera convention (same as ``utils.postprocess.project_keypoints`` and the
dataset): the dataset stores ``rotationmatrix = quat2dcm(q_gt)`` and the
object-to-camera rotation is ``R = rotationmatrix.T``:

    X_cam = R @ X_obj + t
    camera centre in object frame: C = -R.T @ t
    ray direction in object frame: d = R.T @ [x_n, y_n, 1]

where ``[x_n, y_n, 1]`` is the undistorted normalized camera ray.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import cv2
import numpy as np

DENSE_INPUT_SIZE = 448
DENSE_GRID_SIZE = 112
DENSE_GRID_SPAN = DENSE_INPUT_SIZE - 1  # 447, UDP endpoint convention


def grid_to_crop_points(grid_size=DENSE_GRID_SIZE, input_size=DENSE_INPUT_SIZE):
    """Return ``[H, W, 2]`` crop-pixel coordinates for every output grid cell."""
    grid_size = int(grid_size)
    input_size = int(input_size)
    if grid_size <= 1 or input_size <= 1:
        raise ValueError('grid and input sizes must be > 1')
    axis = np.arange(grid_size, dtype=np.float64) * (
        float(input_size - 1) / float(grid_size - 1))
    xx, yy = np.meshgrid(axis, axis)  # x: columns, y: rows
    return np.stack((xx, yy), axis=-1)


def grid_to_crop_coords(grid_points, grid_size=DENSE_GRID_SIZE,
                        input_size=DENSE_INPUT_SIZE):
    """Alias for documentation clarity: grid indices -> crop pixels.

    `grid_points` has grid-index coordinates [..., 2] in [0, grid_size-1].
    """
    arr = np.asarray(grid_points, dtype=np.float64)
    return arr * (float(int(input_size) - 1) / float(int(grid_size) - 1))


def crop_to_original_points(points_crop, affine):
    """Map crop pixels to original-frame pixels via ``affine=(sx,sy,ox,oy)``."""
    sx, sy, ox, oy = [float(v) for v in np.asarray(affine, dtype=np.float64).reshape(4)]
    pts = np.asarray(points_crop, dtype=np.float64)
    if not np.isfinite([sx, sy, ox, oy]).all() or sx == 0.0 or sy == 0.0:
        raise ValueError(f'invalid RoI affine: {affine!r}')
    return np.stack((pts[..., 0] / sx + ox, pts[..., 1] / sy + oy), axis=-1)


def original_to_crop_points(points_orig, affine):
    """Inverse of ``crop_to_original_points``."""
    sx, sy, ox, oy = [float(v) for v in np.asarray(affine, dtype=np.float64).reshape(4)]
    pts = np.asarray(points_orig, dtype=np.float64)
    return np.stack(((pts[..., 0] - ox) * sx, (pts[..., 1] - oy) * sy), axis=-1)


def grid_to_original_points(affine, grid_size=DENSE_GRID_SIZE,
                            input_size=DENSE_INPUT_SIZE):
    """Grid cell centres -> original-frame pixel coordinates ``[H, W, 2]``."""
    return crop_to_original_points(
        grid_to_crop_points(grid_size, input_size), affine)


def original_in_image(points_orig, image_size):
    """True inside the original pixel grid: ``0 <= x <= W-1`` and ``0 <= y <= H-1``.

    Reflected-padding cells outside this region are excluded from labels,
    candidate selection and evaluation.
    """
    pts = np.asarray(points_orig, dtype=np.float64)
    width, height = int(image_size[0]), int(image_size[1])
    finite = np.isfinite(pts).all(axis=-1)
    inside = ((pts[..., 0] >= 0.0) & (pts[..., 0] <= float(width - 1)) &
              (pts[..., 1] >= 0.0) & (pts[..., 1] <= float(height - 1)))
    return finite & inside


def undistort_pixels_to_normalized(points_orig, camera_matrix, dist_coeffs):
    """Original distorted pixels -> undistorted normalized camera coordinates.

    Uses the original ``K`` and ``distCoeffs`` directly.  In the dense solver
    the 2D prediction is always restored to original pixels before PnP, so no
    second undistortion is applied there.
    """
    pts = np.asarray(points_orig, dtype=np.float64).reshape(-1, 2)
    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    out = cv2.undistortPoints(
        pts.reshape(-1, 1, 2), K, dist, None, None).reshape(-1, 2)
    return out.astype(np.float64)


def normalized_to_camera_rays(normalized_xy):
    """``[N, 2]`` normalized coordinates -> unnormalized ``[N, 3]`` rays."""
    xy = np.asarray(normalized_xy, dtype=np.float64).reshape(-1, 2)
    return np.concatenate((xy, np.ones((xy.shape[0], 1), dtype=np.float64)), axis=1)


def object_pose_from_dataset(rotationmatrix, translation):
    """Return object-to-camera ``R``, translation ``t`` and object-frame centre.

    ``rotationmatrix`` is the dataset's stored ``quat2dcm(q_gt)``.  The
    object-to-camera rotation is its transpose.
    """
    R_store = np.asarray(rotationmatrix, dtype=np.float64).reshape(3, 3)
    t = np.asarray(translation, dtype=np.float64).reshape(3)
    R_obj_cam = R_store.T
    centre_obj = -R_obj_cam.T @ t
    return R_obj_cam, t, centre_obj


def rays_object_frame(rotationmatrix, translation, normalized_xy):
    """Object-frame ray origins/directions for normalized camera coordinates.

    Returns ``(origin_obj, directions_obj, R_obj_cam, t)`` where all rays share
    one origin and directions are unit length.
    """
    R_obj_cam, t, centre_obj = object_pose_from_dataset(
        rotationmatrix, translation)
    cam_rays = normalized_to_camera_rays(normalized_xy)
    dirs_obj = cam_rays @ R_obj_cam  # row form of R.T @ [x_n, y_n, 1]
    norms = np.linalg.norm(dirs_obj, axis=1, keepdims=True)
    dirs_obj = dirs_obj / np.maximum(norms, 1e-15)
    return centre_obj, dirs_obj, R_obj_cam, t


def depth_cam(points_obj, rotationmatrix, translation):
    """Camera-frame z depth for object-frame points."""
    R_obj_cam, t, _ = object_pose_from_dataset(rotationmatrix, translation)
    pts = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
    X_cam = pts @ R_obj_cam.T + t[None, :]
    return X_cam[:, 2]


def valid_grid_geometry(affine, camera, image_size,
                        grid_size=DENSE_GRID_SIZE,
                        input_size=DENSE_INPUT_SIZE):
    """Per-grid valid mask and undistorted normalized rays (no GT pose involved).

    A grid cell is valid iff its original-frame pixel is inside the original
    image and ``cv2.undistortPoints`` returns finite normalized coordinates.
    This function is shared by the training labeler and inference decoding; it
    only uses the RoI affine, camera calibration and image size.
    """
    grid_px = grid_to_crop_points(grid_size, input_size)
    orig_px = crop_to_original_points(grid_px, affine)
    inside = original_in_image(orig_px, image_size)
    K = camera['cameraMatrix']
    dist = camera['distCoeffs']
    normalized = np.full((grid_size, grid_size, 2), np.nan, dtype=np.float64)
    flat_inside = inside.reshape(-1)
    if np.any(flat_inside):
        pts = orig_px.reshape(-1, 2)[flat_inside]
        norm = undistort_pixels_to_normalized(pts, K, dist)
        valid_norm = np.isfinite(norm).all(axis=1)
        full = np.full((flat_inside.sum(), 2), np.nan, dtype=np.float64)
        full[valid_norm] = norm[valid_norm]
        normalized.reshape(-1, 2)[flat_inside] = full
        valid_flat = np.zeros(flat_inside.size, dtype=bool)
        idx = np.flatnonzero(flat_inside)
        valid_flat[idx[valid_norm]] = True
        valid = valid_flat.reshape(grid_size, grid_size)
    else:
        valid = np.zeros((grid_size, grid_size), dtype=bool)
    return {
        'valid': valid,
        'grid_px': grid_px,
        'orig_px': orig_px,
        'normalized': normalized,
    }


def project_object_points_original(points_obj, rotationmatrix, translation,
                                   camera):
    """Project object-frame points to original distorted pixels.

    Uses the repository convention (``rotationmatrix.T`` as object->camera).
    """
    from utils.postprocess import project_keypoints
    pts = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
    R_obj_cam, t, _ = object_pose_from_dataset(rotationmatrix, translation)
    # Build a quaternion matching the stored rotationmatrix via quat2dcm.
    from scipy.spatial.transform import Rotation as Rot
    q_scipy = Rot.from_matrix(R_obj_cam).as_quat()  # [x, y, z, w]
    q_repo = np.array([q_scipy[3], q_scipy[0], q_scipy[1], q_scipy[2]])
    return project_keypoints(
        q_repo, t, np.asarray(camera['cameraMatrix'], dtype=np.float64),
        np.asarray(camera['distCoeffs'], dtype=np.float64), pts).T
