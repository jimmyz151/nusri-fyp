"""Shared helpers for the 2026-12-14 diagnostic suite.

The suite reuses the frozen zznet-S weights and the strict spnv3 decode.  It
never trains and never writes a reported table.  Everything here is diagnostic:
crop/keypoint geometry, the two face groups, part identity, fixed stress
conditions, heatmap peak decoding and the anomaly flags.

Coordinate conventions
----------------------
* ``gt_px`` / ``peak_px`` / ``dark_px`` are pixels of the original 1920x1200
  frame unless the name says ``crop``.
* ``affine`` is ``(sx, sy, ox, oy)`` from ``utils.roi.crop_resize``:
  ``original = crop_pixel / (sx, sy) + (ox, oy)``.
* Heatmap coordinates are 112x112; decode uses the UDP pixel-interval scale
  ``(size - 1)`` exactly as ``utils.postprocess.solve_pose_from_heatmaps``.

Keypoint groups
---------------
0-3 are the four corners of the upper (solar-panel-side) plate, 4-7 the four
corners of the lower body deck, 8-10 the three antenna tips.  The part masks
confirm 8 -> class 3, 9 -> class 4, 10 -> class 5.  Per frame the two four-point
sets are ordered by mean camera-frame depth; the nearer set is the visible
corner group, the farther set is the backside group.  Ray casting against the
NeuS mesh records hard occlusion separately, so the depth grouping is not
silently mixed with occlusion.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import json
import os
import os.path as osp
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

from utils.metrics import error_orientation
from utils.postprocess import (
    _dark_kernel_size,
    _refine_dark_udp,
    heatmap_to_input_pixel,
    pnp,
    project_keypoints,
)
from utils.roi import crop_resize, points_to_crop, square_expand_box

NUM_KEYPOINTS = 11
UPPER_PANEL = (0, 1, 2, 3)
LOWER_DECK = (4, 5, 6, 7)
CORNERS = UPPER_PANEL + LOWER_DECK
ATTACHMENTS = (8, 9, 10)
ATTACHMENT_PART = {8: 3, 9: 4, 10: 5}
PART_NAMES = {0: 'background', 1: 'body', 2: 'solar', 3: 'antenna1',
              4: 'antenna2', 5: 'antenna3'}

INPUT_SIZE = (448, 448)
HEATMAP_SIZE = (112, 112)
DIAGONAL_PX = float(np.hypot(*INPUT_SIZE))

# Frozen synthetic stress definition.  Photometric terms live in the 448 crop;
# box terms act on the original GT RoI.  Every value is fixed here, not sampled
# at run time, so the manifest is reproducible.
STRESS = {
    'clean': {},
    'overexpose': {'ops': ('overexpose',), 'radius': 0.22, 'gain': 0.90},
    'shadow': {'ops': ('shadow',), 'radius': 0.26, 'offset': (0.14, 0.08),
               'factor': 0.25},
    'blur': {'ops': ('blur',), 'sigma': 8.0},
    'occlude': {'ops': ('occlude',), 'radius': 0.18, 'value': 128},
    'box_shift_x10': {'ops': ('box',), 'shift': (0.10, 0.0)},
    'box_scale09': {'ops': ('box',), 'scale': 0.90},
    'overexpose_shadow': {'ops': ('overexpose', 'shadow'), 'radius': 0.22,
                          'gain': 0.90, 'shadow_radius': 0.26, 'factor': 0.25,
                          'offset': (0.14, 0.08)},
    'blur_box_shift': {'ops': ('blur', 'box'), 'sigma': 8.0,
                       'shift': (0.10, 0.0)},
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Paths and frozen inputs
# ---------------------------------------------------------------------------
def repo_root():
    return Path(__file__).resolve().parents[2]


def part_mask_dir():
    return Path('/opt/data/private/SPEED+/mask_sets/part-level_mask')


def mesh_path():
    return part_mask_dir() / 'neus_meshes' / 'mesh20000.obj'


def mask_path(filename):
    return part_mask_dir() / 'synthetic_mask' / (
        osp.splitext(str(filename))[0] + '.png')


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else repo_root() / path


# ---------------------------------------------------------------------------
# Split, camera, 3D points
# ---------------------------------------------------------------------------
def load_split(cfg):
    root = Path(cfg.DATASET.ROOT) / cfg.DATASET.DATANAME
    csv = root / cfg.TRAIN.VAL_CSV
    return pd.read_csv(csv, header=None)


def load_camera(cfg):
    from utils.utils import load_camera_intrinsics
    return load_camera_intrinsics(cfg.DATASET.CAMERA)


def load_xyz(cfg):
    from scipy.io import loadmat
    return loadmat(cfg.DATASET.KEYPOINTS)['tango3Dpoints'].astype(np.float64).T


def project_gt(row, camera, xyz):
    q = np.asarray(row[5:9], dtype=np.float64)
    t = np.asarray(row[9:12], dtype=np.float64)
    return project_keypoints(q, t, camera['cameraMatrix'],
                             camera['distCoeffs'], xyz).T


def rot_from_quat(q):
    """``[qw, qx, qy, qz]`` -> 3x3 object-to-camera rotation."""
    from scipy.spatial.transform import Rotation as R
    q = np.asarray(q, dtype=np.float64)
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


# ---------------------------------------------------------------------------
# Mesh geometry: ray-cast visibility and local surface normals
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _mesh():
    verts, faces = [], []
    with open(mesh_path(), 'r', encoding='utf-8') as handle:
        for line in handle:
            if line.startswith('v '):
                verts.append([float(v) for v in line.split()[1:4]])
            elif line.startswith('f '):
                faces.append([int(v.split('/')[0]) - 1 for v in line.split()[1:4]])
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    tri = verts[faces]
    v0 = tri[:, 0]
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    normals = np.cross(e1, e2)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    centroids = tri.mean(axis=1)
    outward = np.einsum('ij,ij->i', normals, centroids - verts.mean(axis=0)) < 0
    normals[outward] *= -1.0
    return v0, e1, e2, normals, centroids


@lru_cache(maxsize=1)
def keypoint_normals():
    """Up to 64 deduplicated local face normals per keypoint."""
    from scipy.io import loadmat
    _, _, _, normals, centroids = _mesh()
    xyz = loadmat(str(repo_root() / 'src/utils/models/tangoPoints.mat'))[
        'tango3Dpoints'].astype(np.float64).T
    out = []
    for point in xyz:
        distance = np.linalg.norm(centroids - point, axis=1)
        select = np.where(distance <= 0.025)[0]
        if select.size < 10:
            select = np.argsort(distance)[:20]
        candidates = normals[select]
        _, unique = np.unique(np.round(candidates, 2), axis=0, return_index=True)
        out.append(candidates[np.sort(unique)][:64])
    return out


def raycast_visible(camera_center_obj, points_obj, clearance=0.035):
    """True when no mesh triangle lies more than ``clearance`` before a point.

    The annotated keypoints sit 5-12 mm outside the NeuS surface, so hits
    closer than ``clearance`` to the point are treated as the point's own
    surface, not as an occluder.
    """
    v0, e1, e2, _, _ = _mesh()
    origin = np.asarray(camera_center_obj, dtype=np.float64)
    visible = []
    for point in np.asarray(points_obj, dtype=np.float64):
        direction = point - origin
        distance = np.linalg.norm(direction)
        direction = direction / max(distance, 1e-12)
        t_max = distance - float(clearance)
        h = np.cross(direction[None, :], e2)
        det = np.einsum('ij,ij->i', e1, h)
        valid = np.abs(det) > 1e-9
        inv = np.zeros_like(det)
        inv[valid] = 1.0 / det[valid]
        s = origin[None, :] - v0
        u = inv * np.einsum('ij,ij->i', s, h)
        valid &= (u >= 0.0) & (u <= 1.0)
        q = np.cross(s, e1)
        v = inv * (q @ direction)
        valid &= (v >= 0.0) & (u + v <= 1.0)
        t = inv * np.einsum('ij,ij->i', e2, q)
        hit = np.any(valid & (t > 1e-3) & (t < t_max))
        visible.append(not hit)
    return np.asarray(visible, dtype=bool)


def surface_scores(camera_center_obj, points_obj):
    """Largest local-normal dot product toward the camera, per keypoint."""
    normals = keypoint_normals()
    scores = []
    for point, local in zip(np.asarray(points_obj), normals):
        view = np.asarray(camera_center_obj) - point
        view /= np.linalg.norm(view) + 1e-12
        scores.append(float(np.max(local @ view)))
    return np.asarray(scores, dtype=np.float64)


def group_labels(depth):
    """Near/far four-corner sets plus the attachment group.

    Returns ``labels`` with 0 visible corner, 1 backside corner, 2 attachment
    and ``order`` with the near/far group ids.  ``depth`` is camera-frame z.
    """
    near_upper = depth[list(UPPER_PANEL)].mean()
    near_lower = depth[list(LOWER_DECK)].mean()
    if near_upper <= near_lower:
        visible, backside = UPPER_PANEL, LOWER_DECK
    else:
        visible, backside = LOWER_DECK, UPPER_PANEL
    labels = np.full(NUM_KEYPOINTS, 2, dtype=np.int8)
    labels[list(visible)] = 0
    labels[list(backside)] = 1
    return labels, visible, backside, abs(near_upper - near_lower)


# ---------------------------------------------------------------------------
# Crop and fixed stress
# ---------------------------------------------------------------------------
def roi_box(gt_px, val_k=1.2, min_side=1.0):
    points = np.asarray(gt_px, dtype=np.float64).reshape(-1, 2)
    box = np.r_[points.min(axis=0), points.max(axis=0)]
    return square_expand_box(box, val_k, min_side)


def prepare_crop(image, gt_px, val_k=1.2, shift=(0.0, 0.0), scale=1.0,
                 out_size=INPUT_SIZE):
    base = roi_box(gt_px, val_k, 1.0)
    side0 = float(base[2] - base[0])
    cx = 0.5 * (base[0] + base[2]) + float(shift[0]) * side0
    cy = 0.5 * (base[1] + base[3]) + float(shift[1]) * side0
    side = side0 * float(scale)
    box = np.array([cx - side / 2, cy - side / 2, cx + side / 2,
                    cy + side / 2], dtype=np.float64)
    crop, affine = crop_resize(image, box, out_size, border_mode='reflect101')
    kp_norm = points_to_crop(gt_px, affine, out_size)
    return crop, affine, kp_norm, box


def _soft_disc(shape, center, radius):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    dist = np.hypot(xx - center[0], yy - center[1])
    return np.clip((radius - dist) / max(2.0, 0.06 * radius), 0.0, 1.0)


def apply_photometric(crop, condition):
    """Apply one fixed stress condition to a 448 crop (uint8 in, uint8 out)."""
    spec = STRESS[condition]
    ops = spec.get('ops', ())
    if 'box' in ops and len(ops) == 1:
        return crop
    out = crop.astype(np.float32)
    if 'overexpose' in ops:
        mask = _soft_disc(out.shape[:2], (0.5 * out.shape[1], 0.5 * out.shape[0]),
                          float(spec['radius']) * min(out.shape[:2]))[..., None]
        out = out * (1.0 - mask) + 250.0 * mask
    if 'shadow' in ops:
        radius = float(spec.get('shadow_radius', spec.get('radius', 0.25)))
        ox, oy = spec.get('offset', (0.12, 0.08))
        center = (0.5 * out.shape[1] + ox * out.shape[1],
                  0.5 * out.shape[0] + oy * out.shape[0])
        mask = _soft_disc(out.shape[:2], center,
                          radius * min(out.shape[:2]))[..., None]
        out = out * (1.0 - mask) + out * float(spec['factor']) * mask
    if 'blur' in ops:
        out = cv2.GaussianBlur(out, (0, 0), float(spec['sigma']))
    if 'occlude' in ops:
        mask = _soft_disc(out.shape[:2], (0.5 * out.shape[1], 0.5 * out.shape[0]),
                          float(spec['radius']) * min(out.shape[:2]))
        mask = (mask > 0.5)[..., None]
        out = out * (1.0 - mask) + float(spec['value']) * mask
    return np.clip(out, 0, 255).round().astype(np.uint8)


def stress_box(condition):
    spec = STRESS[condition]
    return spec.get('shift', (0.0, 0.0)), float(spec.get('scale', 1.0))


def occlude_mask(crop, region, value=128):
    out = crop.copy()
    out[region] = value
    return out


# ---------------------------------------------------------------------------
# Part masks
# ---------------------------------------------------------------------------
@lru_cache(maxsize=64)
def load_part_mask(filename):
    path = mask_path(filename)
    if not path.is_file():
        return None
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


def part_class_at(filename, gt_px, window=2):
    mask = load_part_mask(os.path.basename(str(filename)))
    if mask is None:
        return np.full(len(gt_px), -1, dtype=np.int8)
    height, width = mask.shape[:2]
    # Part masks are exactly one third of the 1920x1200 originals.
    scale_x = width / 1920.0
    scale_y = height / 1200.0
    classes = []
    for point in np.asarray(gt_px):
        x = int(round(point[0] * scale_x))
        y = int(round(point[1] * scale_y))
        x0, x1 = max(0, x - window), min(width, x + window + 1)
        y0, y1 = max(0, y - window), min(height, y + window + 1)
        if x0 >= x1 or y0 >= y1:
            classes.append(-1)
            continue
        values, counts = np.unique(mask[y0:y1, x0:x1], return_counts=True)
        classes.append(int(values[np.argmax(counts)]))
    return np.asarray(classes, dtype=np.int8)


def warp_mask_to_crop(mask, affine, out_size=INPUT_SIZE):
    """Nearest-neighbour mask in the same 448 crop as the image."""
    if mask is None:
        return None
    height, width = mask.shape[:2]
    sx, sy, ox, oy = affine
    scale_x = 1920.0 / width
    scale_y = 1200.0 / height
    mat = np.array([[sx * scale_x, 0.0, -ox * sx],
                    [0.0, sy * scale_y, -oy * sy]], dtype=np.float64)
    return cv2.warpAffine(mask, mat, (int(out_size[0]), int(out_size[1])),
                          flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0)


def mask_to_crop(filename, affine, out_size=INPUT_SIZE):
    """Nearest-neighbour part mask in the same 448 crop as the image."""
    return warp_mask_to_crop(load_part_mask(os.path.basename(str(filename))),
                             affine, out_size)


def binary_mask_path(filename):
    return (Path('/opt/data/private/SPEED+/mask_sets/binary_mask/synthetic/masks')
            / (osp.splitext(os.path.basename(str(filename)))[0] + '.jpg'))


@lru_cache(maxsize=64)
def load_binary_mask(filename):
    path = binary_mask_path(filename)
    if not path.is_file():
        return None
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        return None
    if mask.ndim == 3:
        mask = mask[..., 0]
    return (mask > 127).astype(np.uint8)


# ---------------------------------------------------------------------------
# Heatmap decode (identical scale to spnv3)
# ---------------------------------------------------------------------------
def decode_heatmaps(heatmaps, sigma=2.0, input_size=INPUT_SIZE):
    hm = np.asarray(heatmaps, dtype=np.float64)
    n_k, n_h, n_w = hm.shape
    index = hm.reshape(n_k, -1).argmax(axis=1)
    coords = np.stack((index % n_w, index // n_w), axis=1).astype(np.float64)
    peak_px = heatmap_to_input_pixel(coords, input_size, (n_w, n_h), True)
    refined = _refine_dark_udp(coords, hm, _dark_kernel_size(sigma),
                               cv2.BORDER_REFLECT_101)
    dark_px = heatmap_to_input_pixel(refined, input_size, (n_w, n_h), True)
    peak_value = hm.reshape(n_k, -1).max(axis=1)
    return {
        'peak_px': peak_px,
        'dark_px': dark_px,
        'peak_hm': coords,
        'dark_hm': refined,
        'peak_value': peak_value,
    }


def local_peaks(heatmap, k=3, min_distance=2, min_ratio=0.10):
    """Top-k local maxima of one 112x112 channel, greedy NMS in heatmap px.

    Candidate peaks below ``min_ratio`` of the channel maximum are numeric
    noise, not candidates; the default keeps peaks at least 10% of the max.
    """
    heatmap = np.asarray(heatmap, dtype=np.float64)
    dilated = cv2.dilate(heatmap, np.ones((3, 3), dtype=np.uint8))
    threshold = max(1e-6, float(min_ratio) * float(heatmap.max()))
    ys, xs = np.where((heatmap >= dilated) & (heatmap >= threshold))
    values = heatmap[ys, xs]
    order = np.argsort(values)[::-1]
    kept = []
    for idx in order:
        x, y = float(xs[idx]), float(ys[idx])
        if all(np.hypot(x - px, y - py) > min_distance for px, py, _ in kept):
            kept.append((x, y, float(values[idx])))
        if len(kept) == k:
            break
    out = np.full((k, 3), np.nan, dtype=np.float64)
    if kept:
        out[:len(kept)] = np.asarray(kept, dtype=np.float64)
    return out


def peaks_to_pixels(peaks, input_size=INPUT_SIZE):
    """[k,3] heatmap (x,y,value) -> [k,2] crop pixels; values preserved."""
    peaks = np.asarray(peaks, dtype=np.float64)
    pixels = heatmap_to_input_pixel(peaks[:, :2], input_size, HEATMAP_SIZE, True)
    return pixels, peaks[:, 2]


def crop_to_original(points, affine):
    sx, sy, ox, oy = np.asarray(affine, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    return np.stack((points[..., 0] / sx + ox, points[..., 1] / sy + oy), axis=-1)


def original_to_crop(points, affine):
    sx, sy, ox, oy = np.asarray(affine, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    return np.stack(((points[..., 0] - ox) * sx,
                     (points[..., 1] - oy) * sy), axis=-1)


def solve_pose(dark_crop_px, affine, camera, xyz):
    original = crop_to_original(dark_crop_px, affine)
    q, t = pnp(xyz, original, camera['cameraMatrix'],
               camera['distCoeffs'], use_ransac=False)
    return q, t, original


# ---------------------------------------------------------------------------
# Model and forward pass
# ---------------------------------------------------------------------------
# Research arms whose configs do not live in zznet_s.ARMS.  Each entry maps
# the diagnostic --arm value to (config, EXP_NAME template), matching the
# registered experiment names so stress diagnostics load the right weights.
_DIAG_ARMS = {
    'c1_uniform': ('configs/active/zznet-S-consist-uniform.yaml',
                   'zznet-S_baseline_v1.2_c1_uniform_261215_seed{seed}'),
    'c2_surface': ('configs/active/zznet-S-consist-surface.yaml',
                   'zznet-S_baseline_v1.3_c2_surface_261215_seed{seed}'),
    'n2a_mdfuse': ('configs/active/zznet-S-n2a-mdfuse.yaml',
                   'zznet-S_baseline_v1.4_n2a_mdfuse_261216_seed{seed}'),
    'n3a_msfuse': ('configs/active/zznet-S-n3a-msfuse.yaml',
                   'zznet-S_baseline_v1.5_n3a_msfuse_261216_seed{seed}'),
    'k1kd': ('configs/active/zznet-S-k1-kd.yaml',
             'zznet-S_baseline_v1.6_k1kd_261217_seed{seed}'),
    'k1kd03': ('configs/active/zznet-S-k1-kd03.yaml',
               'zznet-S_baseline_v1.7_k1kd03_261217_seed{seed}'),
    'd2a': ('configs/active/zznet-S-d2a-random-exposure.yaml',
            'zznet-S_baseline_v1.8_d2a_261217_seed{seed}'),
    'd2b': ('configs/active/zznet-S-d2b-surface-exposure.yaml',
            'zznet-S_baseline_v1.9_d2b_261217_seed{seed}'),
}
_DIAG_ARM_ALIASES = {
    'n2a': 'n2a_mdfuse',
    'n3a': 'n3a_msfuse',
    'k1': 'k1kd',
    'k1b': 'k1kd03',
    'd2-random': 'd2a',
    'd2-surface': 'd2b',
}


def load_config(seed, arm='base'):
    arm = _DIAG_ARM_ALIASES.get(arm, arm)
    if arm in _DIAG_ARMS:
        path, exp_template = _DIAG_ARMS[arm]
        from config import cfg as base_cfg, update_config
        c = base_cfg.clone()
        update_config(c, SimpleNamespace(
            cfg=path,
            opts=['SEED', str(seed),
                  'EXP_NAME', exp_template.format(seed=seed)]))
        return c
    from tools import zznet_s
    cfg, _ = zznet_s.recipe(arm, seed)
    return cfg


def load_model(seed, device='cuda:0', arm='base'):
    from nets import build_spnv2
    cfg = load_config(seed, arm)
    init = cfg.clone()
    init.defrost()
    init.MODEL.BACKBONE.PRETRAINED = None
    init.MODEL.PRETRAIN_FILE = None
    init.freeze()
    model = build_spnv2(init)
    weight = resolve_path(cfg.OUTPUT_DIR) / cfg.EXP_NAME / 'model_final.pth.tar'
    state = torch.load(str(weight), map_location='cpu', weights_only=False)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return cfg, model, weight


def normalize_crops(crops, device):
    array = np.stack(crops, axis=0).astype(np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(array.transpose(0, 3, 1, 2)).to(device)


@torch.no_grad()
def forward_heatmaps(model, crops, device):
    images = normalize_crops(crops, device)
    outputs = model(images, is_train=False, gpu=torch.device(device))
    return outputs[0].detach().float().cpu().numpy()


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def angular_error(q_pred, q_gt):
    if q_pred is None:
        return float('nan')
    return float(error_orientation(q_pred, np.asarray(q_gt), 'quaternion'))


def summarize_errors(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {'n': 0, 'mean': float('nan'), 'median': float('nan'),
                'p95': float('nan')}
    return {'n': int(values.size), 'mean': float(values.mean()),
            'median': float(np.median(values)), 'p95': float(np.percentile(values, 95))}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse_condition_list(text):
    names = [name.strip() for name in str(text).split(',') if name.strip()]
    unknown = [name for name in names if name not in STRESS]
    if unknown:
        raise SystemExit(f'unknown conditions: {unknown}; known: {list(STRESS)}')
    return names
