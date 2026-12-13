'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch

import logging
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Heatmap post-processing
# -----------------------------------------------------------------------
def _dark_kernel_size(sigma):
    """MMPose pairs kernel 11 with sigma 2 and kernel 17 with sigma 3."""
    kernel = int(round(6.0 * float(sigma) - 1.0))
    if kernel < 3:
        kernel = 3
    if kernel % 2 == 0:
        kernel += 1
    return kernel


def reflect101_roi(pt):
    """Fold normalized RoI coordinates into [0, 1] with reflect-101.

    Continuous analogue of cv2.BORDER_REFLECT_101 on the RoI axis. Mirrors
    sit on the RoI borders at normalized 0 and 1 (``pt = crop_pixel / W``),
    and the border sample is not duplicated: -0.05 -> 0.05, 1.05 -> 0.95.
    Values already in [0, 1], including the geometric border ``pt == 1``,
    stay put.

    ``crop_resize`` reflects at the original-image border while warping
    pixels. This helper reflects a keypoint that falls outside the RoI.
    Those are different borders.
    """
    x = np.mod(np.asarray(pt, dtype=np.float64), 2.0)
    return np.where(x > 1.0, 2.0 - x, x)


def normalized_to_heatmap(pt, input_size, heatmap_size, udp, reflect=True):
    """Map normalized RoI keypoints to heatmap coordinates.

    Out-of-frame points are reflected with ``reflect101_roi``, then scaled,
    unless ``reflect`` is False. In-frame points, including ``pt == 1``,
    still produce a center inside the heatmap.

    UDP keeps ``cx = pt * W * (hm - 1) / (W - 1)`` and clamps into
    ``[0, hm - 1]``. ``pt == 1`` saturates on the last heatmap center, which
    decodes to pixel ``W - 1`` (one pixel short of geometric ``W``).
    Non-UDP uses ``min(floor(pt * hm), hm - 1)``, so ``pt == 1`` is the
    last bin.

    ``reflect=False`` skips the fold. An axis already inside ``[0, 1]`` is
    still clamped. An axis outside keeps its center outside the heatmap so
    the Gaussian can write only the overlapping tail.
    """
    raw = np.asarray(pt, dtype=np.float64)
    pt = reflect101_roi(raw) if reflect else raw
    hm_w = float(heatmap_size[0])
    hm_h = float(heatmap_size[1])
    if udp:
        if input_size is None:
            raise ValueError('UDP heatmap targets require input_size [W, H]')
        in_w = float(input_size[0])
        in_h = float(input_size[1])
        cx = pt[..., 0] * in_w * (hm_w - 1.0) / (in_w - 1.0)
        cy = pt[..., 1] * in_h * (hm_h - 1.0) / (in_h - 1.0)
        cx = np.clip(cx, 0.0, hm_w - 1.0)
        cy = np.clip(cy, 0.0, hm_h - 1.0)
    else:
        cx = np.minimum(np.floor(pt[..., 0] * hm_w), hm_w - 1.0)
        cy = np.minimum(np.floor(pt[..., 1] * hm_h), hm_h - 1.0)
        cx = np.maximum(cx, 0.0)
        cy = np.maximum(cy, 0.0)
    if not reflect:
        x_out = (raw[..., 0] < 0.0) | (raw[..., 0] > 1.0)
        y_out = (raw[..., 1] < 0.0) | (raw[..., 1] > 1.0)
        if udp:
            cx_raw = raw[..., 0] * in_w * (hm_w - 1.0) / (in_w - 1.0)
            cy_raw = raw[..., 1] * in_h * (hm_h - 1.0) / (in_h - 1.0)
        else:
            cx_raw = np.floor(raw[..., 0] * hm_w)
            cy_raw = np.floor(raw[..., 1] * hm_h)
        cx = np.where(x_out, cx_raw, cx)
        cy = np.where(y_out, cy_raw, cy)
    return np.stack((cx, cy), axis=-1)


def heatmap_to_input_pixel(hm_xy, input_size, heatmap_size, udp):
    """Map heatmap coordinates to input-crop pixels.

    Inverse scale of ``normalized_to_heatmap``. Reflection and the border
    clamp are not inverted. Unsaturated interior UDP points round-trip
    through ``pixel = hm_coord * (W - 1) / (heatmap_size - 1)``. The last
    center ``hm - 1`` decodes to pixel ``W - 1``, not geometric ``W``.
    Non-UDP keeps ``pixel = hm_coord / heatmap_size * W``.
    """
    hm_xy = np.asarray(hm_xy, dtype=np.float64)
    hm_w = float(heatmap_size[0])
    hm_h = float(heatmap_size[1])
    in_w = float(input_size[0])
    in_h = float(input_size[1])
    if udp:
        x = hm_xy[..., 0] * (in_w - 1.0) / (hm_w - 1.0)
        y = hm_xy[..., 1] * (in_h - 1.0) / (hm_h - 1.0)
    else:
        x = hm_xy[..., 0] / hm_w * in_w
        y = hm_xy[..., 1] / hm_h * in_h
    return np.stack((x, y), axis=-1)


def _gaussian_blur_heatmaps(heatmaps, kernel, border_type=cv2.BORDER_REFLECT_101):
    """Modulate each heatmap with a Gaussian, keeping its original peak.

    ``border_type`` defaults to reflect-101. Constant 0 is the mmpose pad and
    is only used by the frozen-weight DARK probe.
    """
    border = (kernel - 1) // 2
    k, height, width = heatmaps.shape
    blurred = np.empty_like(heatmaps)
    for i in range(k):
        origin_max = float(np.max(heatmaps[i]))
        # 出框用反射填充。1 像素 Taylor 模板仍在 _refine_dark_udp 里用 edge。
        padded = cv2.copyMakeBorder(
            heatmaps[i], border, border, border, border,
            borderType=border_type, value=0)
        padded = cv2.GaussianBlur(padded, (kernel, kernel), 0)
        blurred[i] = padded[border:-border, border:-border]
        peak = float(np.max(blurred[i]))
        if origin_max > 0.0 and peak > 0.0:
            blurred[i] *= origin_max / peak
    return blurred


def _refine_dark_udp(coords, heatmaps, blur_kernel_size,
                     border_type=cv2.BORDER_REFLECT_101):
    """DARK offset on the log-heatmap, as used by UDP Gaussian decoding.

    `coords` is [K, 2] integer argmax in heatmap pixels. The Taylor step
    follows Huang et al. (the DARK update cited for classification heatmaps).
    """
    k, height, width = heatmaps.shape
    modulated = _gaussian_blur_heatmaps(heatmaps, blur_kernel_size, border_type)
    np.clip(modulated, 1e-3, 50.0, out=modulated)
    np.log(modulated, out=modulated)
    padded = np.pad(modulated, ((0, 0), (1, 1), (1, 1)), mode='edge').reshape(-1)

    refined = np.array(coords, dtype=np.float64, copy=True)
    index = refined[:, 0] + 1.0 + (refined[:, 1] + 1.0) * (width + 2)
    index += (width + 2) * (height + 2) * np.arange(k, dtype=np.float64)
    index = index.astype(np.int64).reshape(-1, 1)

    center = padded[index]
    ix1 = padded[index + 1]
    iy1 = padded[index + width + 2]
    ix1y1 = padded[index + width + 3]
    ix1_y1_ = padded[index - width - 3]
    ix1_ = padded[index - 1]
    iy1_ = padded[index - 2 - width]

    dx = 0.5 * (ix1 - ix1_)
    dy = 0.5 * (iy1 - iy1_)
    derivative = np.concatenate([dx, dy], axis=1).reshape(k, 2, 1)
    dxx = ix1 - 2.0 * center + ix1_
    dyy = iy1 - 2.0 * center + iy1_
    dxy = 0.5 * (ix1y1 - ix1 - iy1 + center + center - ix1_ - iy1_ + ix1_y1_)
    hessian = np.concatenate([dxx, dxy, dxy, dyy], axis=1).reshape(k, 2, 2)
    hessian = np.linalg.inv(
        hessian + np.finfo(np.float32).eps * np.eye(2, dtype=np.float64))
    refined -= np.einsum('imn,ink->imk', hessian, derivative).squeeze(-1)
    return refined


def solve_pose_from_heatmaps(heatmaps, image_size, threshold, camera, keypts_true_3D, udp=False,
                             roi_affine=None, use_ransac=True, camera_check=True,
                             sigma=2.0, blur_border=cv2.BORDER_REFLECT_101):
    """从热图恢复位姿。

    threshold=None 为 SPNv3 论文口径：每个热图直接取峰值，Huang UDP 细化后做
    EPnP，不按置信度筛选关键点。UDP 用像素间隔 (size-1) 做热图与输入的尺度，
    并在对数热图上做 DARK。threshold 为数值时沿用 SPNv2 的筛选逻辑（不足 5 个
    点时每次降 0.1），峰值保持整数像素。camera_check=False 跳过 z/FOV 拒识。
    """
    # heatmaps: [Nk x H x W]
    nK, nH, nW = heatmaps.shape

    # Take max
    if not torch.isfinite(heatmaps).all():
        raise ValueError('Non-finite heatmap before argmax')
    maxVal, maxInd = heatmaps.reshape(nK, -1).max(-1)

    # Flag to reject measurements
    reject = False

    # Which keypoints enter PnP
    if threshold is None:
        # SPNv3 论文口径：全部峰值都参与解算
        visible = torch.ones(nK, dtype=torch.bool)
    else:
        # Apply heatmaps until we have enough keypoints detected
        visibleIdx = []
        threshold = float(threshold)
        while len(visibleIdx) < 5 and threshold >= 0:
            visibleIdx = torch.nonzero(maxVal > threshold)
            threshold -= 0.1

        if len(visibleIdx) < 5:
            return None, None, None, True

        visible = torch.zeros(nK, dtype=torch.bool)
        visible[visibleIdx.view(-1)] = True

    # Extract keypoint locations in [pix]. Same scale as normalized_to_heatmap.
    # UDP interior inverse stays pixel = hm_coord * (W - 1) / (hm - 1).
    keypts = torch.zeros(nK, 2)
    xs = (maxInd % nW).detach().cpu().numpy().astype(np.float64)
    ys = torch.div(maxInd, nW, rounding_mode='floor').detach().cpu().numpy().astype(np.float64)
    coords = np.stack((xs, ys), axis=1)
    if udp:
        hm = heatmaps.detach().float().cpu().numpy()
        coords = _refine_dark_udp(
            coords, hm, _dark_kernel_size(sigma), blur_border)
    pixels = heatmap_to_input_pixel(coords, image_size, (nW, nH), udp)
    for k in range(nK):
        if visible[k]:
            keypts[k, 0] = float(pixels[k, 0])
            keypts[k, 1] = float(pixels[k, 1])

    # Crop -> original mapping for seg-driven ROI inference.  `image_size`
    # is the crop input size in that case, and the PnP camera stays the
    # original one (GTBBox convention).
    if roi_affine is not None:
        sx, sy, ox, oy = roi_affine
        keypts[:, 0] = keypts[:, 0] / sx + ox
        keypts[:, 1] = keypts[:, 1] / sy + oy

    # PnP
    q, t = pnp(keypts_true_3D[visible.numpy()], keypts[visible].numpy(),
                    camera['cameraMatrix'], camera['distCoeffs'],
                    use_ransac=use_ransac)

    if q is None:
        # RANSAC 找不到一致解：关键点被遮挡/预测错误过多，按 reject 处理
        return keypts, None, None, True

    #! Added on 2023/07/02
    # Correction based on camera physics
    if camera_check:
        z_max = 50 # [m]

        if t[2] < 0 or t[2] > z_max:
            # --- 1. Check z limit
            reject = True
        else:
            # --- 2. Check xy limits based on estimated z distance
            x_max = t[2] * np.tan(camera["horizontalFOV"]/2)
            y_max = x_max / camera["Nu"] * camera["Nv"]

            if t[0] < -x_max or t[0] > x_max or t[1] < -y_max or t[1] > y_max:
                reject = True

    return keypts, q, t, reject

# -----------------------------------------------------------------------
# Functions regarding 3D keypoints projection
# -----------------------------------------------------------------------
def quat2dcm(q):
    """ Computing direction cosine matrix from quaternion, adapted from PyNav. """
    # normalizing quaternion
    q = q/np.linalg.norm(q)

    q0 = q[0]
    q1 = q[1]
    q2 = q[2]
    q3 = q[3]

    dcm = np.zeros((3, 3), dtype=np.float32)

    dcm[0, 0] = 2 * q0 ** 2 - 1 + 2 * q1 ** 2
    dcm[1, 1] = 2 * q0 ** 2 - 1 + 2 * q2 ** 2
    dcm[2, 2] = 2 * q0 ** 2 - 1 + 2 * q3 ** 2

    dcm[0, 1] = 2 * q1 * q2 + 2 * q0 * q3
    dcm[0, 2] = 2 * q1 * q3 - 2 * q0 * q2

    dcm[1, 0] = 2 * q1 * q2 - 2 * q0 * q3
    dcm[1, 2] = 2 * q2 * q3 + 2 * q0 * q1

    dcm[2, 0] = 2 * q1 * q3 + 2 * q0 * q2
    dcm[2, 1] = 2 * q2 * q3 - 2 * q0 * q1

    return dcm

def project_keypoints(q, r, K, dist, keypoints):
    """ Projecting 3D keypoints to 2D
        q: quaternion (np.array)
        r: position   (np.array)
        K: camera intrinsic (3,3) (np.array)
        dist: distortion coefficients (5,) (np.array)
        keypoints: N x 3 or 3 x N (np.array)
    """
    # Make sure keypoints are 3 x N
    if keypoints.shape[0] != 3:
        keypoints = np.transpose(keypoints)

    # Keypoints into 4 x N homogenous coordinates
    keypoints = np.vstack((keypoints, np.ones((1, keypoints.shape[1]))))

    # transformation to image frame
    pose_mat = np.hstack((np.transpose(quat2dcm(q)), np.expand_dims(r, 1)))
    xyz      = np.dot(pose_mat, keypoints) # [3 x N]
    x0, y0   = xyz[0,:] / xyz[2,:], xyz[1,:] / xyz[2,:] # [1 x N] each

    # apply distortion
    r2 = x0*x0 + y0*y0
    cdist = 1 + dist[0]*r2 + dist[1]*r2*r2 + dist[4]*r2*r2*r2
    x  = x0*cdist + dist[2]*2*x0*y0 + dist[3]*(r2 + 2*x0*x0)
    y  = y0*cdist + dist[2]*(r2 + 2*y0*y0) + dist[3]*2*x0*y0

    # apply camera matrix
    points2D = np.vstack((K[0,0]*x + K[0,2], K[1,1]*y + K[1,2]))

    return points2D

def pnp(points_3D, points_2D, cameraMatrix, distCoeffs=None, use_ransac=True,
        reprojection_error=4.0, min_inliers=5, iterations=300, confidence=0.999):
    """EPnP 求位姿。

    use_ransac=True（默认）：EPnP + RANSAC。纯 EPnP 对少量错误/被遮挡关键点
    非常敏感，实测会产生近 180° 的翻转解（占 HIL 样本 1~3%、贡献均值里近一半
    误差）；RANSAC 剔除离群点，找不到一致解时返回 (None, None)，由调用方按
    reject 处理。

    use_ransac=False：严格论文口径，直接调用 cv2.solvePnP +
    cv2.SOLVEPNP_EPNP，不使用 RANSAC，也不做额外非线性迭代 refine。
    """
    if distCoeffs is None:
        distCoeffs = np.zeros((5, 1), dtype=np.float32)

    assert points_3D.shape[0] == points_2D.shape[0], 'points 3D and points 2D must have same number of vertices'

    points_3D = np.ascontiguousarray(points_3D).reshape((-1,1,3))
    points_2D = np.ascontiguousarray(points_2D).reshape((-1,1,2))

    if use_ransac:
        if points_3D.shape[0] < max(5, int(min_inliers)):
            return None, None

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            points_3D,
            points_2D,
            cameraMatrix,
            distCoeffs,
            iterationsCount=int(iterations),
            reprojectionError=float(reprojection_error),
            confidence=float(confidence),
            flags=cv2.SOLVEPNP_EPNP)

        if not ok or inliers is None or len(inliers) < int(min_inliers):
            return None, None
    else:
        ok, rvec, tvec = cv2.solvePnP(points_3D,
                                     points_2D,
                                     cameraMatrix,
                                     distCoeffs, None, None, False,
                                     flags=cv2.SOLVEPNP_EPNP)

    if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
        return None, None
    R_pr, _ = cv2.Rodrigues(rvec)

    # To (q, t)
    q = R.from_matrix(R_pr).as_quat() # [qvec, qcos]
    t = np.squeeze(tvec)

    return q[[3,0,1,2]], t
