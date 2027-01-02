"""D2 geometry-aware local exposure augmentation (training only).

The transform works on the 448x448 RoI crop and the Legrand surface mask
warped with the same affine as RGB.  Surface id 0 is background, 1..6 are the
visible physical surfaces.

Two paired arms share the same independent RNG substreams:
  * region  : gate, light direction, region count, selected surfaces/roles
  * exposure: shadow/highlight gain, bias, gamma and boundary sigma
  * shape   : D2-A low-frequency random field only (does not affect exposure)

D2-B ('surface') applies the exposure on selected physical surface masks.
D2-A ('random') keeps the selected surfaces' areas, roles and exposure
parameters, but creates area-matched random regions inside the visible body
(``surface_map > 0``) by thresholding a low-frequency random field.  It never
uses the old rotate/shift/wrap control.  The two arms therefore differ only in
the region geometry.

Shadow/highlight roles follow one sampled 2D light direction: when two regions
are selected, the shadow and highlight are ordered along that direction; the
soft mask also has a small directional ramp inside its finite support.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import cv2
import numpy as np
from albumentations.core.transforms_interface import ImageOnlyTransform

# Independent RNG substream identifiers (stable across processes/platforms).
_STREAM_REGION = 1
_STREAM_EXPOSURE = 2
_STREAM_SHAPE = 3
_STREAM_SURFACE_PAIR = 48191
_STREAM_REFLECTANCE = 78102
_REFLECTANCE_EPS = 1e-12
SURFACE_PAIR_VIEW_ROLES = (('+', '+'), ('+', '-'), ('-', '+'), ('-', '-'))

_UNTRIGGERED_KEYS = (
    'region_count', 'eligible_faces', 'region_area_px', 'region_area_frac',
    'foreground_area_px', 'region_share_foreground', 'support_area_px',
    'support_area_frac',     'weighted_area_px', 'area_shortfall_px',
    'brightness_change_mean_image', 'brightness_change_abs_mean_image',
    'brightness_change_mean_support', 'brightness_change_abs_mean_support',
    'outside_foreground_weight_px', 'outside_foreground_weight_share',
    'outside_foreground_support_px', 'outside_foreground_support_share',
    'saturation_rate', 'underexposure_rate', 'saturation_rate_support',
    'underexposure_rate_support', 'gradient_energy_retention',
    'keypoint_evaluated', 'keypoint_touched_count', 'keypoint_damage_count',
    'keypoint_original_damage_count', 'keypoint_new_damage_count',
    'keypoint_sat_damage_count', 'keypoint_under_damage_count',
    'keypoint_gradient_damage_count',
    'keypoint_original_sat_damage_count',
    'keypoint_original_under_damage_count',
    'keypoint_new_sat_damage_count', 'keypoint_new_under_damage_count',
    'keypoint_new_gradient_damage_count',
    'region_perimeter_mean', 'region_compactness_mean',
    'region_solidity_mean', 'region_components_mean',
    'region_fill_ratio_mean', 'region_bbox_area_mean',
    'field_sigma_mean', 'outside_support_changed_px',
    'direction_highlight_proj', 'direction_shadow_proj',
)


def _stream_rng(seed, stream):
    """Independent numpy Generator for one per-image substream."""
    seed = int(seed) & 0xFFFFFFFF
    return np.random.default_rng(np.random.SeedSequence([seed, int(stream)]))


def _untriggered_stats(cfg, reason='probability'):
    stats = {
        'triggered': False,
        'region_kind': str(cfg.REGION),
        'trigger_reason': str(reason),
        'direction_constraint_ok': True,
        'faces': [],
        'roles': [],
        'params': [],
    }
    for key in _UNTRIGGERED_KEYS:
        stats[key] = 0.0 if key.endswith('_mean') or key.endswith('_rate') else 0
    stats.update(_empty_reflectance_stats())
    return stats


def _empty_reflectance_stats():
    return {
        'highlight_present': 0,
        'reflectance_nonzero': 0,
        'reflectance_rms': 0.0,
        'reflectance_abs_mean': 0.0,
        'reflectance_conservation_error': 0.0,
        'highlight_saturation_rate': 0.0,
        'reflectance_A_mean': 0.0,
    }


def _surface_reflectance_residual(img_f, transformed, weight, light_dir,
                                  sigma, sample_seed):
    """Highlight-only directional microsurface residual.

    Height-field smoothing and Sobel derivatives run on the full crop before
    the physical-surface weight is applied. RGB channels share one spatial
    field. Weighted sums accumulate in float64; the residual is float32.
    """
    img_f = np.asarray(img_f, dtype=np.float32)
    transformed = np.asarray(transformed, dtype=np.float32)
    weight = np.asarray(weight, dtype=np.float32)
    height, width = img_f.shape[:2]
    reflectance_rng = _stream_rng(sample_seed, _STREAM_REFLECTANCE)
    noise = reflectance_rng.standard_normal(
        (height, width), dtype=np.float32)
    height_field = np.abs(cv2.GaussianBlur(
        noise, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma),
        borderType=cv2.BORDER_REFLECT_101))
    gx = cv2.Sobel(height_field, cv2.CV_32F, 1, 0, ksize=3,
                   borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(height_field, cv2.CV_32F, 0, 1, ksize=3,
                   borderType=cv2.BORDER_REFLECT_101)
    lx, ly = float(light_dir[0]), float(light_dir[1])
    response = (lx * gx + ly * gy).astype(np.float32)
    weight64 = weight.astype(np.float64)
    response64 = response.astype(np.float64)
    weight_sum = float(weight64.sum())
    rms = math.sqrt(
        float((weight64 * response64 * response64).sum())
        / max(weight_sum, _REFLECTANCE_EPS))
    modulation = np.tanh(
        response / max(rms, _REFLECTANCE_EPS)).astype(np.float32)

    delta = transformed - img_f
    headroom = 1.0 - transformed
    available = weight[..., None] * np.minimum(delta, headroom)
    residual = np.zeros_like(img_f, dtype=np.float32)
    modulation64 = modulation.astype(np.float64)
    for channel in range(img_f.shape[2]):
        available_c = available[..., channel].astype(np.float64)
        denom = float(available_c.sum())
        if denom <= _REFLECTANCE_EPS:
            continue
        mean_q = float((available_c * modulation64).sum()) / denom
        residual[..., channel] = (
            0.5 * available[..., channel] * (modulation - np.float32(mean_q))
        ).astype(np.float32)
    return residual


def _reflectance_observation(residual, available, weight, out_f, sat_threshold):
    residual = np.asarray(residual, dtype=np.float32)
    available = np.asarray(available, dtype=np.float32)
    weight = np.asarray(weight, dtype=np.float32)
    support = weight > 1e-6
    stats = _empty_reflectance_stats()
    stats['highlight_present'] = int(bool(support.any()))
    if residual.size and float(np.max(np.abs(residual))) > 0.0:
        stats['reflectance_nonzero'] = 1
    if support.any():
        stats['reflectance_rms'] = float(np.sqrt(np.mean(
            residual[support] * residual[support])))
        stats['reflectance_abs_mean'] = float(np.mean(np.abs(residual[support])))
        cons = []
        for channel in range(residual.shape[2]):
            cons.append(abs(float(residual[..., channel][support].mean())))
        stats['reflectance_conservation_error'] = float(np.mean(cons))
        stats['highlight_saturation_rate'] = float(np.mean(
            np.asarray(out_f, dtype=np.float32)[support] >= float(sat_threshold)))
        stats['reflectance_A_mean'] = float(np.mean(available[support]))
    return stats


def _soft_mask(binary, sigma):
    """Gaussian-smoothed surface weight with a strict finite support (3 sigma)."""
    binary_f = binary.astype(np.float32)
    blurred = cv2.GaussianBlur(binary_f, (0, 0), float(sigma),
                               borderType=cv2.BORDER_CONSTANT)
    radius = max(1, int(math.ceil(3.0 * float(sigma))))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    support = cv2.dilate(binary.astype(np.uint8), kernel) > 0
    weight = blurred * support.astype(np.float32)
    return np.clip(weight, 0.0, 1.0)


def _directional_weight(weight, role, light_dir, ramp):
    """Tilt the soft mask slightly toward the role's illumination side."""
    ramp = float(ramp)
    if ramp <= 0.0:
        return weight
    support = weight > 1e-6
    if not support.any():
        return weight
    ys, xs = np.nonzero(support)
    cols = (xs * weight[ys, xs]).sum()
    rows = (ys * weight[ys, xs]).sum()
    total = weight[ys, xs].sum()
    if total <= 1e-9:
        return weight
    cx, cy = cols / total, rows / total
    dx, dy = float(light_dir[0]), float(light_dir[1])
    projection = (xs - cx) * dx + (ys - cy) * dy
    if str(role) == 'shadow':
        projection = -projection
    half_span = max(1.0, float(np.abs(projection).max()))
    ramp_map = np.ones_like(weight, dtype=np.float32)
    ramp_map[ys, xs] = np.clip(1.0 + ramp * (projection / half_span), 0.05, None)
    return weight * ramp_map


def _region_morphology(binary):
    area = int(binary.sum())
    if area <= 0:
        return {
            'area': 0, 'perimeter': 0.0, 'compactness': 0.0,
            'solidity': 0.0, 'components': 0, 'bbox_area': 0,
            'fill_ratio': 0.0,
        }
    mask = binary.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    perimeter = float(sum(cv2.arcLength(c, True) for c in contours))
    compactness = (float(4.0 * math.pi * area / (perimeter * perimeter))
                   if perimeter > 0 else 0.0)
    points = np.concatenate(contours, axis=0) if contours else np.zeros((0, 1, 2))
    hull_area = float(cv2.contourArea(cv2.convexHull(points))) if len(points) else 0.0
    solidity = float(min(1.0, area / hull_area)) if hull_area > 0 else 0.0
    n_components, _ = cv2.connectedComponents(mask, connectivity=8)
    ys, xs = np.nonzero(binary)
    bbox_area = int((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    return {
        'area': area,
        'perimeter': perimeter,
        'compactness': float(np.clip(compactness, 0.0, 1.0)),
        'solidity': solidity,
        'components': int(max(0, n_components - 1)),
        'bbox_area': bbox_area,
        'fill_ratio': float(area / max(1, bbox_area)),
    }


def _gradient_energy(values):
    values = np.asarray(values, dtype=np.float32)
    if values.shape[0] < 2 or values.shape[1] < 2:
        return 0.0
    dx = np.diff(values, axis=1)
    dy = np.diff(values, axis=0)
    return float(np.mean(dx * dx) + np.mean(dy * dy))


def _gradient_retention(before, after):
    denom = _gradient_energy(before)
    if denom <= 1e-12:
        return 1.0
    return float(_gradient_energy(after) / denom)


def _local_gradient_energy_2d(lum, disk):
    """2-D spatial gradient energy inside a keypoint disk (luminance patch)."""
    lum = np.asarray(lum, dtype=np.float32)
    if lum.ndim != 2 or lum.shape[0] < 2 or lum.shape[1] < 2:
        return 0.0
    total = 0.0
    count = 0
    mask_x = disk[:, 1:] & disk[:, :-1]
    if mask_x.any():
        dx = lum[:, 1:] - lum[:, :-1]
        total += float(np.sum(dx[mask_x] * dx[mask_x]))
        count += int(mask_x.sum())
    mask_y = disk[1:, :] & disk[:-1, :]
    if mask_y.any():
        dy = lum[1:, :] - lum[:-1, :]
        total += float(np.sum(dy[mask_y] * dy[mask_y]))
        count += int(mask_y.sum())
    return float(total / max(count, 1))


def _local_gradient_retention_2d(patch_in, patch_out, disk):
    """Local 2-D gradient energy retention (after / before) inside a disk."""
    lum_in = np.mean(np.asarray(patch_in, dtype=np.float32), axis=-1)
    lum_out = np.mean(np.asarray(patch_out, dtype=np.float32), axis=-1)
    before = _local_gradient_energy_2d(lum_in, disk)
    if before <= 1e-12:
        return 1.0
    after = _local_gradient_energy_2d(lum_out, disk)
    return float(after / before)


def _keypoint_stats(out_f, img_f, support, keypoints_px, cfg):
    """Per-keypoint touched/damaged flags within a crop-pixel disk.

    Damage is split into pre-existing damage in the input (original saturation
    or under-exposure) and damage newly added by D2 (new saturation,
    under-exposure or local 2-D gradient-energy loss).
    """
    empty = {
        'evaluated': 0, 'touched': 0, 'damaged': 0,
        'original_damaged': 0, 'new_damaged': 0,
        'sat_damaged': 0, 'under_damaged': 0, 'grad_damaged': 0,
        'original_sat_damaged': 0, 'original_under_damaged': 0,
        'new_sat_damaged': 0, 'new_under_damaged': 0,
        'new_gradient_damaged': 0,
        'touched_mask': np.zeros(0, dtype=bool),
        'damaged_mask': np.zeros(0, dtype=bool),
        'original_damaged_mask': np.zeros(0, dtype=bool),
        'new_damaged_mask': np.zeros(0, dtype=bool),
    }
    if keypoints_px is None:
        return empty
    kp = np.asarray(keypoints_px, dtype=np.float64).reshape(-1, 2)
    n = len(kp)
    if n == 0:
        return empty
    height, width = support.shape[:2]
    radius = max(1, int(round(float(cfg.KEYPOINT_RADIUS))))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    disk = (xx * xx + yy * yy) <= radius * radius
    share_threshold = float(cfg.KEYPOINT_DAMAGE_SHARE)
    grad_ratio = float(cfg.GRADIENT_DAMAGE_RATIO)
    sat_threshold = float(cfg.SATURATION_THRESHOLD)
    under_threshold = float(cfg.UNDEREXPOSURE_THRESHOLD)

    touched = np.zeros(n, dtype=bool)
    damaged = np.zeros(n, dtype=bool)
    original_damaged = np.zeros(n, dtype=bool)
    new_damaged = np.zeros(n, dtype=bool)
    sat_damaged = np.zeros(n, dtype=bool)
    under_damaged = np.zeros(n, dtype=bool)
    grad_damaged = np.zeros(n, dtype=bool)
    original_sat = np.zeros(n, dtype=bool)
    original_under = np.zeros(n, dtype=bool)
    new_sat = np.zeros(n, dtype=bool)
    new_under = np.zeros(n, dtype=bool)
    evaluated = 0
    for index, (x, y) in enumerate(kp):
        xi, yi = int(round(float(x))), int(round(float(y)))
        if not (0 <= xi < width and 0 <= yi < height):
            continue
        evaluated += 1
        x0, x1 = max(0, xi - radius), min(width, xi + radius + 1)
        y0, y1 = max(0, yi - radius), min(height, yi + radius + 1)
        sub_disk = disk[(y0 - yi + radius):(y1 - yi + radius),
                        (x0 - xi + radius):(x1 - xi + radius)]
        if not sub_disk.any():
            continue
        patch_out = out_f[y0:y1, x0:x1]
        patch_in = img_f[y0:y1, x0:x1]
        values_out = patch_out[sub_disk]
        values_in = patch_in[sub_disk]
        sat_share = float(np.mean(values_out >= sat_threshold))
        under_share = float(np.mean(values_out <= under_threshold))
        orig_sat_share = float(np.mean(values_in >= sat_threshold))
        orig_under_share = float(np.mean(values_in <= under_threshold))
        # 2-D spatial gradient retention on luminance inside the disk.
        retention = _local_gradient_retention_2d(patch_in, patch_out, sub_disk)
        touched[index] = bool(support[y0:y1, x0:x1][sub_disk].any())
        original_sat[index] = orig_sat_share >= share_threshold
        original_under[index] = orig_under_share >= share_threshold
        original_damaged[index] = bool(original_sat[index] or original_under[index])
        sat_damaged[index] = sat_share >= share_threshold
        under_damaged[index] = under_share >= share_threshold
        grad_damaged[index] = retention < grad_ratio
        new_sat[index] = bool(sat_damaged[index] and not original_sat[index])
        new_under[index] = bool(under_damaged[index] and not original_under[index])
        new_damaged[index] = bool((not original_damaged[index])
                                  and (sat_damaged[index]
                                       or under_damaged[index]
                                       or grad_damaged[index]))
        damaged[index] = bool(sat_damaged[index] or under_damaged[index]
                              or grad_damaged[index] or original_damaged[index])
    return {
        'evaluated': int(evaluated),
        'touched': int(touched.sum()),
        'damaged': int(damaged.sum()),
        'original_damaged': int(original_damaged.sum()),
        'new_damaged': int(new_damaged.sum()),
        'sat_damaged': int(sat_damaged.sum()),
        'under_damaged': int(under_damaged.sum()),
        'grad_damaged': int(grad_damaged.sum()),
        'original_sat_damaged': int(original_sat.sum()),
        'original_under_damaged': int(original_under.sum()),
        'new_sat_damaged': int(new_sat.sum()),
        'new_under_damaged': int(new_under.sum()),
        'new_gradient_damaged': int(grad_damaged.sum()),
        'touched_mask': touched,
        'damaged_mask': damaged,
        'original_damaged_mask': original_damaged,
        'new_damaged_mask': new_damaged,
    }


def _random_region_masks(foreground, target_areas, roles, light_dir, shape_rng,
                         cfg, height, width):
    """Area-matched low-frequency random regions inside the visible body.

    Each region is the top-k field pixels inside the foreground.  The pool is
    restricted to the light-facing half-plane for highlights and the opposite
    half-plane for shadows when enough pixels exist, then the direction ramp
    is applied later on the soft mask.  There is no rotate/shift/wrap.
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = 0.5 * width, 0.5 * height
    scale = max(1.0, 0.5 * float(min(height, width)))
    projection = ((xx - cx) * float(light_dir[0])
                  + (yy - cy) * float(light_dir[1])) / scale
    used = np.zeros((height, width), dtype=bool)
    masks = []
    field_sigmas = []
    for target_area, role in zip(target_areas, roles):
        target_area = int(target_area)
        avail = foreground & ~used
        if target_area <= 0 or not avail.any():
            masks.append(np.zeros((height, width), dtype=bool))
            field_sigmas.append(0.0)
            continue
        if str(role) == 'highlight':
            side = projection >= 0.0
            direction_sign = 1.0
        else:
            side = projection <= 0.0
            direction_sign = -1.0
        pool = avail & side
        if int(pool.sum()) < target_area:
            pool = avail
        count = min(target_area, int(pool.sum()))
        if count <= 0:
            masks.append(np.zeros((height, width), dtype=bool))
            field_sigmas.append(0.0)
            continue
        sigma = float(shape_rng.uniform(float(cfg.FIELD_SIGMA_MIN),
                                        float(cfg.FIELD_SIGMA_MAX)))
        noise = shape_rng.standard_normal((height, width)).astype(np.float32)
        field = cv2.GaussianBlur(noise, (0, 0), sigma,
                                 borderType=cv2.BORDER_CONSTANT)
        pool_idx = np.flatnonzero(pool)
        values = field.reshape(-1)[pool_idx]
        values = (values - float(values.mean())) / (float(values.std()) + 1e-6)
        # Directional low-frequency prior keeps the paired A/B role side.
        values = values + 0.75 * direction_sign * projection.reshape(-1)[pool_idx]
        if count < len(values):
            selected = pool_idx[np.argpartition(values, -count)[-count:]]
        else:
            selected = pool_idx
        mask = np.zeros(height * width, dtype=bool)
        mask[selected] = True
        mask = mask.reshape(height, width)
        masks.append(mask)
        used |= mask
        field_sigmas.append(sigma)
    return masks, field_sigmas


def appearance_code(randconv, deepaug, style):
    """Three-bit code: 4*RandConv + 2*CAE + Style."""
    return ((4 if bool(randconv) else 0)
            + (2 if bool(deepaug) else 0)
            + (1 if bool(style) else 0))


def preview_d2_gate(sample_seed, prob):
    """Replay the original D2 region-stream gate without consuming later RNGs."""
    region_rng = _stream_rng(sample_seed, _STREAM_REGION)
    return bool(float(region_rng.random()) < float(prob))


def surface_eligible_for_d2(surface_map, min_area, height=None, width=None):
    """True iff at least one surface id 1..6 meets MIN_AREA * H * W.

    Matches the eligibility test inside ``apply_local_exposure_once``.
    """
    if surface_map is None:
        return False
    surface = np.asarray(surface_map)
    if surface.ndim == 3:
        surface = surface[..., 0]
    if height is None or width is None:
        height, width = int(surface.shape[0]), int(surface.shape[1])
    if surface.shape[:2] != (int(height), int(width)):
        return False
    surface = surface.astype(np.int32, copy=False)
    min_area_px = float(min_area) * float(height * width)
    flat = surface.reshape(-1)
    if flat.size == 0:
        return False
    if int(flat.min()) < 0:
        for face in range(1, 7):
            if int(np.count_nonzero(surface == face)) >= min_area_px:
                return True
        return False
    counts = np.bincount(flat, minlength=7)
    for face in range(1, 7):
        if int(counts[face]) >= min_area_px:
            return True
    return False


def allocate_d2_subset_swap(codes, d_original, eligible):
    """Adjacent-pair D2 gate swap under strict appearance-set inclusion.

    Returns ``(d_new, force_triggers, swap_pairs)``. Unswapped samples keep
    ``force_trigger=None``. A swap writes ``False`` on the original-on sample
    and ``True`` on the original-off sample. Odd leftover samples stay put.
    """
    n = len(codes)
    if not (len(d_original) == n and len(eligible) == n):
        raise ValueError('allocation inputs must have the same length')
    d_new = [bool(v) for v in d_original]
    force_triggers = [None] * n
    swap_pairs = 0
    for i in range(0, n - 1, 2):
        j = i + 1
        if not (bool(eligible[i]) and bool(eligible[j])):
            continue
        if bool(d_original[i]) == bool(d_original[j]):
            continue
        on = i if d_original[i] else j
        off = j if d_original[i] else i
        code_on = int(codes[on])
        code_off = int(codes[off])
        if code_on != code_off and (code_on & code_off) == code_off:
            d_new[on] = False
            d_new[off] = True
            force_triggers[on] = False
            force_triggers[off] = True
            swap_pairs += 1
    return d_new, force_triggers, swap_pairs


def apply_local_exposure_once(image, surface_map, keypoints_px, cfg,
                              sample_seed, force_trigger=None,
                              force_single_role=None, return_details=False):
    """Apply D2 once to one HWC uint8 crop; returns (uint8 image, stats, details)."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('D2 expects HWC uint8 RGB/BGR crop')
    height, width = image.shape[:2]
    if surface_map is None:
        raise ValueError('D2 requires a warped surface mask')
    surface = np.asarray(surface_map)
    if surface.shape[:2] != (height, width):
        raise ValueError('D2 surface mask must match the crop size')
    if surface.ndim == 3:
        surface = surface[..., 0]
    surface = surface.astype(np.int32, copy=False)

    seed = int(sample_seed)
    region_rng = _stream_rng(seed, _STREAM_REGION)
    exposure_rng = _stream_rng(seed, _STREAM_EXPOSURE)
    shape_rng = _stream_rng(seed, _STREAM_SHAPE)

    gate_draw = float(region_rng.random())
    triggered = (bool(force_trigger) if force_trigger is not None
                 else gate_draw < float(cfg.PROB))
    if not triggered:
        stats = _untriggered_stats(cfg, 'probability')
        details = None
        if return_details:
            details = {
                'support': np.zeros((height, width), dtype=bool),
                'weights': np.zeros((height, width), dtype=np.float32),
                'region_masks': [], 'keypoint_touched': np.zeros(0, dtype=bool),
                'keypoint_damaged': np.zeros(0, dtype=bool),
                'faces': [], 'roles': [], 'params': [], 'field_sigma': [],
                'target_areas': [], 'actual_areas': [],
            }
        return np.ascontiguousarray(image.copy()), stats, details

    min_area_px = float(cfg.MIN_AREA) * float(height * width)
    foreground = surface > 0
    eligible = []
    for face in range(1, 7):
        face_mask = surface == face
        if int(face_mask.sum()) >= min_area_px:
            eligible.append(face)
    if not eligible:
        stats = _untriggered_stats(cfg, 'no_eligible_surface')
        stats['eligible_faces'] = 0
        stats['foreground_area_px'] = int(foreground.sum())
        details = None
        if return_details:
            details = {
                'support': np.zeros((height, width), dtype=bool),
                'weights': np.zeros((height, width), dtype=np.float32),
                'region_masks': [], 'keypoint_touched': np.zeros(0, dtype=bool),
                'keypoint_damaged': np.zeros(0, dtype=bool),
                'faces': [], 'roles': [], 'params': [], 'field_sigma': [],
                'target_areas': [], 'actual_areas': [],
            }
        return np.ascontiguousarray(image.copy()), stats, details

    theta = float(region_rng.uniform(0.0, 2.0 * math.pi))
    light_dir = (math.cos(theta), math.sin(theta))
    min_regions = int(cfg.MIN_REGIONS)
    max_regions = min(int(cfg.MAX_REGIONS), len(eligible))
    min_regions = min(min_regions, max_regions)
    if force_single_role in ('highlight', 'shadow'):
        region_count = 1
    else:
        region_count = int(region_rng.integers(min_regions, max_regions + 1))
    chosen = region_rng.choice(np.asarray(eligible, dtype=np.int64),
                               size=region_count, replace=False)
    chosen = [int(v) for v in chosen]
    target_areas = [int((surface == face).sum()) for face in chosen]

    if force_single_role in ('highlight', 'shadow'):
        roles = [str(force_single_role)]
    elif region_count == 2:
        centroids = []
        for face in chosen:
            ys, xs = np.nonzero(surface == face)
            centroids.append((float(xs.mean()), float(ys.mean())))
        projections = [c[0] * light_dir[0] + c[1] * light_dir[1]
                       for c in centroids]
        if projections[0] >= projections[1]:
            roles = ['highlight', 'shadow']
        else:
            roles = ['shadow', 'highlight']
    else:
        roles = ['highlight' if region_rng.random() < 0.5 else 'shadow']

    params = []
    for role in roles:
        gamma = float(exposure_rng.uniform(float(cfg.GAMMA_MIN),
                                           float(cfg.GAMMA_MAX)))
        if role == 'highlight':
            gain = float(exposure_rng.uniform(float(cfg.HIGHLIGHT_GAIN_MIN),
                                              float(cfg.HIGHLIGHT_GAIN_MAX)))
            bias = float(exposure_rng.uniform(float(cfg.HIGHLIGHT_BIAS_MIN),
                                              float(cfg.HIGHLIGHT_BIAS_MAX)))
        else:
            gain = float(exposure_rng.uniform(float(cfg.SHADOW_GAIN_MIN),
                                              float(cfg.SHADOW_GAIN_MAX)))
            bias = 0.0
        sigma = float(exposure_rng.uniform(float(cfg.SIGMA_MIN),
                                           float(cfg.SIGMA_MAX)))
        params.append({
            'role': str(role), 'gain': gain, 'bias': bias,
            'gamma': gamma, 'sigma': sigma,
        })

    field_sigmas = []
    if str(cfg.REGION) == 'surface':
        binaries = [(surface == face) for face in chosen]
    elif str(cfg.REGION) == 'random':
        binaries, field_sigmas = _random_region_masks(
            foreground, target_areas, roles, light_dir, shape_rng,
            cfg, height, width)
    else:
        raise ValueError("LOCAL_EXPOSURE.REGION must be 'surface' or 'random'")
    actual_areas = [int(b.sum()) for b in binaries]
    target_total = int(sum(target_areas))
    actual_total = int(sum(actual_areas))
    shortfall = int(max(0, target_total - actual_total))

    soft_masks = []
    for binary, role, param in zip(binaries, roles, params):
        weight = _soft_mask(binary, param['sigma'])
        weight = _directional_weight(weight, role, light_dir,
                                     float(cfg.DIRECTION_RAMP))
        soft_masks.append(weight)
    weights_sum = np.zeros((height, width), dtype=np.float32)
    for weight in soft_masks:
        weights_sum += weight
    # Per-pixel normalization: only pixels whose overlapping weights exceed 1
    # are rescaled; no global maximum rescaling of non-overlapping pixels.
    norm = np.maximum(weights_sum, 1.0)
    soft_masks = [w / norm for w in soft_masks]
    weights_sum = weights_sum / norm

    img_f = image.astype(np.float32) / 255.0
    out_f = img_f.copy()
    reflectance_on = bool(getattr(cfg, 'SURFACE_REFLECTANCE', False))
    reflectance_residual = np.zeros_like(img_f, dtype=np.float32)
    reflectance_available = np.zeros_like(img_f, dtype=np.float32)
    highlight_weight = np.zeros((height, width), dtype=np.float32)
    for weight, param in zip(soft_masks, params):
        transformed = np.clip(
            param['gain'] * np.power(np.maximum(img_f, 0.0), param['gamma'])
            + param['bias'], 0.0, 1.0)
        # Pixel-level direction constraint: shadow is a lower envelope
        # (minimum) and highlight is an upper envelope (maximum) relative to
        # the input; DIRECTION_RAMP remains the spatial mask weighting.
        if str(param['role']) == 'shadow':
            transformed = np.minimum(transformed, img_f)
        elif str(param['role']) == 'highlight':
            transformed = np.maximum(transformed, img_f)
        out_f = out_f + weight[..., None] * (transformed - img_f)
        if str(param['role']) == 'highlight':
            highlight_weight = np.maximum(highlight_weight, weight)
            if reflectance_on:
                residual = _surface_reflectance_residual(
                    img_f, transformed, weight, light_dir, param['sigma'],
                    seed)
                out_f = out_f + residual
                reflectance_residual = reflectance_residual + residual
                reflectance_available = reflectance_available + (
                    weight[..., None] * np.minimum(
                        transformed - img_f, 1.0 - transformed)
                ).astype(np.float32)
    out_f = np.clip(out_f, 0.0, 1.0)
    out_u8 = np.clip(np.round(out_f * 255.0), 0.0, 255.0).astype(np.uint8)

    support = weights_sum > 1e-6
    sat_threshold = float(cfg.SATURATION_THRESHOLD)
    under_threshold = float(cfg.UNDEREXPOSURE_THRESHOLD)
    changed = np.any(out_u8 != image, axis=2)
    outside_changed = int(np.sum(changed & ~support))
    kp = _keypoint_stats(out_f, img_f, support, keypoints_px, cfg)

    lum_in = np.mean(img_f, axis=2)
    lum_out = np.mean(out_f, axis=2)
    lum_delta = lum_out - lum_in
    total_weight = float(weights_sum.sum())
    foreground_weights = float(weights_sum[foreground].sum())
    outside_weights = float(weights_sum[~foreground].sum())
    outside_share = (outside_weights / total_weight) if total_weight > 0 else 0.0
    support_weight = float(support.sum())
    outside_support = int(np.sum(support & ~foreground))
    brightness_mean_image = float(lum_delta.mean())
    brightness_abs_image = float(np.abs(lum_delta).mean())
    brightness_mean_support = (float(lum_delta[support].mean())
                               if support.any() else 0.0)
    brightness_abs_support = (float(np.abs(lum_delta[support]).mean())
                              if support.any() else 0.0)

    morph = [_region_morphology(b) for b in binaries]
    mean_of = lambda key: (float(np.mean([m[key] for m in morph]))
                           if morph else 0.0)
    components_mean = mean_of('components')
    compactness_mean = mean_of('compactness')
    solidity_mean = mean_of('solidity')
    fill_ratio_mean = mean_of('fill_ratio')
    bbox_area_mean = mean_of('bbox_area')
    perimeter_mean = mean_of('perimeter')

    highlight_centroid = None
    shadow_centroid = None
    for binary, role in zip(binaries, roles):
        if not binary.any():
            continue
        ys, xs = np.nonzero(binary)
        centroid = (float(xs.mean()), float(ys.mean()))
        if role == 'highlight':
            highlight_centroid = centroid
        else:
            shadow_centroid = centroid
    if highlight_centroid is not None and shadow_centroid is not None:
        highlight_proj = (highlight_centroid[0] * light_dir[0]
                          + highlight_centroid[1] * light_dir[1])
        shadow_proj = (shadow_centroid[0] * light_dir[0]
                       + shadow_centroid[1] * light_dir[1])
        direction_ok = bool(highlight_proj > shadow_proj)
    else:
        highlight_proj = (0.0 if highlight_centroid is None else
                          highlight_centroid[0] * light_dir[0]
                          + highlight_centroid[1] * light_dir[1])
        shadow_proj = (0.0 if shadow_centroid is None else
                       shadow_centroid[0] * light_dir[0]
                       + shadow_centroid[1] * light_dir[1])
        direction_ok = True

    stats = {
        'triggered': True,
        'region_kind': str(cfg.REGION),
        'trigger_reason': 'forced' if force_trigger else 'probability',
        'region_count': int(region_count),
        'eligible_faces': int(len(eligible)),
        'faces': chosen,
        'roles': list(roles),
        'params': params,
        'region_area_px': int(actual_total),
        'region_area_frac': float(actual_total / float(height * width)),
        'foreground_area_px': int(foreground.sum()),
        'region_share_foreground': float(
            actual_total / max(1, int(foreground.sum()))),
        'support_area_px': int(support.sum()),
        'support_area_frac': float(support.mean()),
        'weighted_area_px': float(weights_sum.sum()),
        'area_shortfall_px': int(shortfall),
        'brightness_change_mean_image': brightness_mean_image,
        'brightness_change_abs_mean_image': brightness_abs_image,
        'brightness_change_mean_support': brightness_mean_support,
        'brightness_change_abs_mean_support': brightness_abs_support,
        'outside_foreground_weight_px': outside_weights,
        'outside_foreground_weight_share': float(outside_share),
        'outside_foreground_support_px': int(outside_support),
        'outside_foreground_support_share': (
            float(outside_support / support_weight) if support_weight > 0 else 0.0),
        'saturation_rate': float(np.mean(out_f >= sat_threshold)),
        'underexposure_rate': float(np.mean(out_f <= under_threshold)),
        'saturation_rate_support': (
            float(np.mean(out_f[support] >= sat_threshold))
            if support.any() else 0.0),
        'underexposure_rate_support': (
            float(np.mean(out_f[support] <= under_threshold))
            if support.any() else 0.0),
        'gradient_energy_retention': _gradient_retention(img_f, out_f),
        'keypoint_evaluated': kp['evaluated'],
        'keypoint_touched_count': kp['touched'],
        'keypoint_damage_count': kp['damaged'],
        'keypoint_original_damage_count': kp['original_damaged'],
        'keypoint_new_damage_count': kp['new_damaged'],
        'keypoint_sat_damage_count': kp['sat_damaged'],
        'keypoint_under_damage_count': kp['under_damaged'],
        'keypoint_gradient_damage_count': kp['grad_damaged'],
        'keypoint_original_sat_damage_count': kp['original_sat_damaged'],
        'keypoint_original_under_damage_count': kp['original_under_damaged'],
        'keypoint_new_sat_damage_count': kp['new_sat_damaged'],
        'keypoint_new_under_damage_count': kp['new_under_damaged'],
        'keypoint_new_gradient_damage_count': kp['new_gradient_damaged'],
        'region_perimeter_mean': float(perimeter_mean),
        'region_compactness_mean': float(compactness_mean),
        'region_solidity_mean': float(solidity_mean),
        'region_components_mean': float(components_mean),
        'region_fill_ratio_mean': float(fill_ratio_mean),
        'region_bbox_area_mean': float(bbox_area_mean),
        'field_sigma_mean': float(np.mean(field_sigmas)) if field_sigmas else 0.0,
        'outside_support_changed_px': int(outside_changed),
        'direction_constraint_ok': bool(direction_ok),
        'direction_highlight_proj': float(highlight_proj),
        'direction_shadow_proj': float(shadow_proj),
    }
    stats.update(_reflectance_observation(
        reflectance_residual, reflectance_available, highlight_weight,
        out_f, sat_threshold))

    details = None
    if return_details:
        details = {
            'support': support,
            'weights': weights_sum.astype(np.float32),
            'region_masks': binaries,
            'soft_masks': soft_masks,
            'keypoint_touched': kp['touched_mask'],
            'keypoint_damaged': kp['damaged_mask'],
            'keypoint_original_damaged': kp['original_damaged_mask'],
            'keypoint_new_damaged': kp['new_damaged_mask'],
            'faces': chosen, 'roles': list(roles), 'params': params,
            'field_sigma': field_sigmas,
            'target_areas': target_areas, 'actual_areas': actual_areas,
            'light_dir': light_dir,
            'support_mask': support,
            'highlight_weight': highlight_weight.astype(np.float32),
            'reflectance_residual': reflectance_residual.astype(np.float32),
            'reflectance_available': reflectance_available.astype(np.float32),
        }
    return out_u8, stats, details


class LocalExposure(ImageOnlyTransform):
    """Albumentations wrapper for D2; consumes warped mask and crop keypoints."""

    def __init__(self, cfg, always_apply=False, p=1.0):
        super(LocalExposure, self).__init__(always_apply=always_apply, p=p)
        self.cfg = cfg
        self.last_stats = None
        self.last_details = None

    @property
    def targets_as_params(self):
        return ['image', 'surface_map', 'keypoints_px', 'sample_seed',
                'force_trigger']

    def get_params_dependent_on_targets(self, params):
        # D2 manages its own trigger probability through independent RNG
        # substreams, so this Albumentations wrapper always applies when present.
        return {
            'surface_map': params.get('surface_map'),
            'keypoints_px': params.get('keypoints_px'),
            'sample_seed': params.get('sample_seed'),
            'force_trigger': params.get('force_trigger'),
        }

    def apply(self, img, **params):
        surface_map = params.get('surface_map')
        keypoints_px = params.get('keypoints_px')
        sample_seed = params.get('sample_seed')
        force_trigger = params.get('force_trigger')
        if sample_seed is None:
            sample_seed = int(np.random.randint(0, 2 ** 31 - 1))
        # Keep None / False / True distinct; do not collapse with boolean or.
        out, stats, details = apply_local_exposure_once(
            img, surface_map, keypoints_px, self.cfg, sample_seed,
            force_trigger=force_trigger)
        self.last_stats = stats
        self.last_details = details
        return out


def _pair_rng(sample_seed):
    seed = int(sample_seed) & 0xFFFFFFFF
    return np.random.default_rng(
        np.random.SeedSequence([seed, int(_STREAM_SURFACE_PAIR)]))


def _role_transform(img_f, gamma, gain, bias, role):
    transformed = np.clip(
        float(gain) * np.power(np.maximum(img_f, 0.0), float(gamma))
        + float(bias), 0.0, 1.0)
    if str(role) == 'shadow':
        return np.minimum(transformed, img_f)
    if str(role) == 'highlight':
        return np.maximum(transformed, img_f)
    raise ValueError("role must be 'highlight' or 'shadow'")


def _to_uint8(out_f):
    out_f = np.clip(out_f, 0.0, 1.0)
    return np.clip(np.round(out_f * 255.0), 0.0, 255.0).astype(np.uint8)


def complete_surface_pair_params(params, roles, cfg, sample_seed):
    """Keep original H role parameters; sample only the missing opposite role.

    Extra draws use an independent SeedSequence stream and do not consume the
    original region/exposure/shape generators.
    """
    if len(params) != 2 or len(roles) != 2:
        raise ValueError('surface-pair completion expects exactly two surfaces')
    rng = _pair_rng(sample_seed)
    completed = []
    for role, param in zip(roles, params):
        gamma = float(param['gamma'])
        sigma = float(param['sigma'])
        if str(role) == 'highlight':
            highlight_gain = float(param['gain'])
            highlight_bias = float(param['bias'])
            shadow_gain = float(rng.uniform(float(cfg.SHADOW_GAIN_MIN),
                                            float(cfg.SHADOW_GAIN_MAX)))
        elif str(role) == 'shadow':
            shadow_gain = float(param['gain'])
            highlight_gain = float(rng.uniform(float(cfg.HIGHLIGHT_GAIN_MIN),
                                               float(cfg.HIGHLIGHT_GAIN_MAX)))
            highlight_bias = float(rng.uniform(float(cfg.HIGHLIGHT_BIAS_MIN),
                                               float(cfg.HIGHLIGHT_BIAS_MAX)))
        else:
            raise ValueError("original D2 role must be 'highlight' or 'shadow'")
        completed.append({
            'gamma': gamma,
            'sigma': sigma,
            'highlight_gain': highlight_gain,
            'highlight_bias': highlight_bias,
            'shadow_gain': shadow_gain,
            'original_role': str(role),
        })
    return completed


def compose_surface_pair_view(image, soft_masks, pair_params, view_roles):
    """Compose one exposure combination from the original D2 input image.

    Spatial weights stay frozen. Both surfaces are applied to the same
    original ``I``; views are never sequentially re-exposed.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('surface-pair compose expects HWC uint8 RGB/BGR')
    if len(soft_masks) != 2 or len(pair_params) != 2 or len(view_roles) != 2:
        raise ValueError('surface-pair compose expects two surfaces')
    img_f = image.astype(np.float32) / 255.0
    out_f = img_f.copy()
    for weight, param, token in zip(soft_masks, pair_params, view_roles):
        if token == '+':
            transformed = _role_transform(
                img_f, param['gamma'], param['highlight_gain'],
                param['highlight_bias'], 'highlight')
        elif token == '-':
            transformed = _role_transform(
                img_f, param['gamma'], param['shadow_gain'], 0.0, 'shadow')
        else:
            raise ValueError("view role must be '+' or '-'")
        out_f = out_f + np.asarray(weight, dtype=np.float32)[..., None] * (
            transformed - img_f)
    return _to_uint8(out_f)


def original_pair_view_index(roles):
    """Index of the original H two-surface assignment in SURFACE_PAIR_VIEW_ROLES."""
    tokens = []
    for role in roles:
        if str(role) == 'highlight':
            tokens.append('+')
        elif str(role) == 'shadow':
            tokens.append('-')
        else:
            raise ValueError("role must be 'highlight' or 'shadow'")
    key = (tokens[0], tokens[1])
    try:
        return SURFACE_PAIR_VIEW_ROLES.index(key)
    except ValueError as exc:
        raise ValueError(f'unsupported original role pair {roles}') from exc


def view_photometric_stats(image_in, image_out, support, cfg):
    img_f = np.asarray(image_out, dtype=np.float32) / 255.0
    sat = float(cfg.SATURATION_THRESHOLD)
    under = float(cfg.UNDEREXPOSURE_THRESHOLD)
    support = np.asarray(support, dtype=bool)
    return {
        'saturation_rate': float(np.mean(img_f >= sat)),
        'underexposure_rate': float(np.mean(img_f <= under)),
        'saturation_rate_support': (
            float(np.mean(img_f[support] >= sat)) if support.any() else 0.0),
        'underexposure_rate_support': (
            float(np.mean(img_f[support] <= under)) if support.any() else 0.0),
    }


def expand_surface_pair_views(image, surface_map, keypoints_px, cfg,
                              sample_seed, pair_mode='off'):
    """Run original D2 once and optionally expand a two-surface sample.

    Returns ``(views_u8, stats, details, pair_info)``. ``views_u8`` is a list
    of HWC uint8 images. ``pair_mode='off'`` always returns the historical
    single H view.
    """
    pair_mode = str(pair_mode)
    if pair_mode not in ('off', 'mean', 'robust'):
        raise ValueError("pair_mode must be 'off', 'mean' or 'robust'")
    out_h, stats, details = apply_local_exposure_once(
        image, surface_map, keypoints_px, cfg, sample_seed,
        return_details=True)
    pair_info = {
        'pair_mode': pair_mode,
        'four_view': False,
        'group_size': 1,
        'original_view_index': 0,
        'view_roles': None,
        'pair_params': None,
        'soft_masks': None,
        'view_stats': None,
    }
    if pair_mode == 'off':
        return [out_h], stats, details, pair_info
    faces = list(stats.get('faces') or [])
    roles = list(stats.get('roles') or [])
    triggered = bool(stats.get('triggered'))
    if (not triggered) or len(faces) != 2 or details is None:
        return [out_h], stats, details, pair_info
    soft_masks = details.get('soft_masks')
    if soft_masks is None or len(soft_masks) != 2:
        raise RuntimeError('two-surface D2 details must include two soft masks')
    pair_params = complete_surface_pair_params(
        details['params'], roles, cfg, sample_seed)
    views = [
        compose_surface_pair_view(image, soft_masks, pair_params, view_roles)
        for view_roles in SURFACE_PAIR_VIEW_ROLES
    ]
    support = details.get('support')
    if support is None:
        support = np.zeros(image.shape[:2], dtype=bool)
        for weight in soft_masks:
            support |= np.asarray(weight) > 1e-6
    view_stats = [
        view_photometric_stats(image, view, support, cfg) for view in views
    ]
    pair_info.update({
        'four_view': True,
        'group_size': 4,
        'original_view_index': original_pair_view_index(roles),
        'view_roles': [list(v) for v in SURFACE_PAIR_VIEW_ROLES],
        'pair_params': pair_params,
        'soft_masks': [np.asarray(w, dtype=np.float32) for w in soft_masks],
        'view_stats': view_stats,
        'support': support,
    })
    return views, stats, details, pair_info

    def get_transform_init_args_names(self):
        return ()
