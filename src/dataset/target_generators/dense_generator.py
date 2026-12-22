"""Dense P training labels: ray-cast the fixed mesh with the sample GT pose.

Only the synthetic training split may call the label generator.  Validation
and inference use the same static mesh asset but never generate GT dense
labels; their only GT inputs are the sanctioned GT RoI crop and offline scoring.

Per sample the generator:

1. Maps the fixed 112x112 output grid to crop/original pixels with the shared
   UDP-endpoint convention from ``utils.dense_geometry``.
2. Excludes cells outside the original image (reflected padding) and cells
   whose distortion inversion is non-finite.
3. Casts the undistorted camera rays into the object frame using the GT pose
   (object->camera rotation = ``rotationmatrix.T``), finds the nearest positive
   mesh intersection, and keeps the hit surface point (self-occlusion is kept).
4. Assigns the hit point to its nearest fixed anchor, producing the fragment
   label and the unclamped local target ``(X - a_f) / r_f``.
5. Valid original pixels with no ray hit are background; out-of-image cells
   and invalid rays are ignored.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import time

import numpy as np
import torch

from utils.dense_geometry import (
    DENSE_GRID_SIZE,
    DENSE_INPUT_SIZE,
    rays_object_frame,
    valid_grid_geometry,
)
from utils.dense_surface import assign_fragments, raycast_mesh

EMPTY_FRAGMENT = 0


class DenseSurfaceLabeler(object):
    def __init__(self, asset, camera, image_size, grid_size=DENSE_GRID_SIZE,
                 input_size=DENSE_INPUT_SIZE):
        self.asset = asset
        self.camera = {
            'cameraMatrix': np.asarray(camera['cameraMatrix'], dtype=np.float64),
            'distCoeffs': np.asarray(camera['distCoeffs'], dtype=np.float64),
        }
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.grid_size = int(grid_size)
        self.input_size = int(input_size)
        self.anchors = np.ascontiguousarray(asset['anchors'], dtype=np.float64)
        self.radii = np.ascontiguousarray(asset['radii'], dtype=np.float64)
        if self.anchors.shape != (asset['num_anchors'], 3):
            raise ValueError('Surface asset anchor shape mismatch')

    def build_targets(self, affine, rotationmatrix, translation):
        start = time.perf_counter()
        geom = valid_grid_geometry(
            affine, self.camera, self.image_size,
            grid_size=self.grid_size, input_size=self.input_size)
        valid = geom['valid']
        normalized = geom['normalized']
        g = self.grid_size
        fg = np.zeros((g, g), dtype=bool)
        frag = np.full((g, g), EMPTY_FRAGMENT, dtype=np.int64)
        xyz = np.zeros((3, g, g), dtype=np.float32)

        flat_valid = valid.reshape(-1)
        raycast_ms = 0.0
        hit_count = 0
        if np.any(flat_valid):
            xy = normalized.reshape(-1, 2)[flat_valid]
            origin, dirs, R_obj_cam, t = rays_object_frame(
                rotationmatrix, translation, xy)
            ray_start = time.perf_counter()
            hit_t, hit_face = raycast_mesh(self.asset, origin, dirs)
            raycast_ms = (time.perf_counter() - ray_start) * 1000.0
            hit = np.isfinite(hit_t) & (hit_t > 0.0) & (hit_face >= 0)
            if np.any(hit):
                points_obj = origin[None, :] + hit_t[hit, None] * dirs[hit]
                # Positive camera depth is required; rays point forward by
                # construction, but verify explicitly.
                X_cam = points_obj @ R_obj_cam.T + t[None, :]
                depth_ok = np.isfinite(points_obj).all(axis=1) & \
                    np.isfinite(X_cam).all(axis=1) & (X_cam[:, 2] > 0.0)
                hit_indices = np.flatnonzero(hit)
                good = hit_indices[depth_ok]
                if good.size:
                    pts_good = origin[None, :] + hit_t[good, None] * dirs[good]
                    assignment, _ = assign_fragments(pts_good, self.anchors)
                    local = (pts_good - self.anchors[assignment]) / \
                        self.radii[assignment, None]
                    flat_fg = fg.reshape(-1)
                    flat_frag = frag.reshape(-1)
                    flat_fg[good] = True
                    flat_frag[good] = assignment
                    # Store as [3, H, W] float32 for channel-wise loss gather.
                    flat_xyz = xyz.reshape(3, -1)
                    flat_xyz[:, good] = local.T.astype(np.float32)
                    hit_count = int(good.size)
        total_ms = (time.perf_counter() - start) * 1000.0
        return {
            'valid': valid,
            'fg': fg,
            'frag': frag,
            'xyz': xyz,
            'fg_count': hit_count,
            'valid_count': int(valid.sum()),
            'raycast_ms': float(raycast_ms),
            'label_ms': float(total_ms),
        }


class DenseTargetGenerator(object):
    """Dataset adapter producing dense tensors from the actual GT pose/ROI."""

    def __init__(self, cfg, camera=None, asset=None, build_asset=True,
                 load_camera=True):
        self.cfg = cfg
        self.labeler = None
        self._pending_camera = camera
        if build_asset:
            from utils.dense_surface import get_dense_asset
            if camera is None and load_camera:
                from utils.utils import load_camera_intrinsics
                camera = load_camera_intrinsics(cfg.DATASET.CAMERA)
            if asset is None:
                asset = get_dense_asset(cfg)
            self._init_labeler(asset, camera)
        elif asset is not None and camera is not None:
            self._init_labeler(asset, camera)

    def _init_labeler(self, asset, camera):
        if asset is None or camera is None:
            return
        self.labeler = DenseSurfaceLabeler(
            asset, camera, cfg_tuple(self.cfg.DATASET.IMAGE_SIZE))

    def __call__(self, affine, rotationmatrix, translation):
        if self.labeler is None:
            raise RuntimeError(
                'DenseTargetGenerator was built without an asset (expected '
                'only for validation/test where dense GT labels are not used)')
        out = self.labeler.build_targets(affine, rotationmatrix, translation)
        return {
            'dense_valid': torch.from_numpy(out['valid'].astype(np.bool_)),
            'dense_fg': torch.from_numpy(out['fg'].astype(np.bool_)),
            'dense_frag': torch.from_numpy(out['frag'].astype(np.int64)),
            'dense_xyz': torch.from_numpy(out['xyz'].astype(np.float32)),
            'dense_label_ms': torch.tensor(out['label_ms'], dtype=torch.float32),
            'dense_raycast_ms': torch.tensor(out['raycast_ms'], dtype=torch.float32),
        }


def cfg_tuple(value):
    return (int(value[0]), int(value[1]))
