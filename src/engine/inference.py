'''
Copyright (c) 2022 SLAB Group
Licensed under MIT License (see LICENSE.md)
Author: Tae Ha Park (tpark94@stanford.edu)
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import logging
import time
from scipy.io import savemat

import numpy as np
import torch

from utils.utils       import AverageMeter, ProgressMeter
from utils.postprocess import (solve_pose_from_heatmaps,
                               heatmap_to_input_pixel, project_keypoints)
from utils.metrics import *
from utils.visualize import *
from engine.dense_inference import _do_valid_dense

logger = logging.getLogger("Testing")


def _get_metric_unit(name):
    # 统一约定：原始 eR 用角度；HIL 归一化旋转项与 final_pose 用弧度
    # （与 SPEED+/SPNv2/SPNv3 官方 E_pose 一致）。
    if 'eR_HIL' in name:
        return 'rad'
    if 'eR' in name:
        return 'deg'
    if 'eT' in name and 'norm' not in name:
        return 'm'
    if name.endswith('_pose'):
        return 'rad'

    return ''

def _pose_diagnostics(hm, points, q, t, camera, xyz, size, affine, target,
                      pair_diag=False):
    """只在解算完成后比较各阶段，所有距离统一为输入 crop 像素。

    pair_diag 只额外记录 R 的主体配对固定/交换代价；不改变预测、解算或已有字段。
    """
    _, h, w = hm.shape
    idx = hm.reshape(len(hm), -1).argmax(1).numpy()
    peak = heatmap_to_input_pixel(np.stack((idx % w, idx // w), 1), size, (w, h), True)
    scale, origin = np.asarray(affine).reshape(2, 2)
    refined = (points.numpy() - origin) * scale
    reproj = (project_keypoints(q, t, camera['cameraMatrix'],
                                camera['distCoeffs'], xyz).T - origin) * scale
    gt = target.numpy() * size
    side = float(max(np.ptp(gt[:, 0]), np.ptp(gt[:, 1])))
    row = {
        'peak_error_px': np.linalg.norm(peak - gt, axis=1),
        'dark_error_px': np.linalg.norm(refined - gt, axis=1),
        'dark_step_px': np.linalg.norm(refined - peak, axis=1),
        'reprojection_px': np.linalg.norm(reproj - refined, axis=1),
        'points_original_px': points.numpy(),
        # GT RoI long side in the 448 crop; PCK@0.02 / 0.05 normalizer.
        'gt_roi_side_px': side,
    }
    if pair_diag:
        from nets.heads.vitpose_pair_r import PAIR_I, PAIR_J
        c_id = np.empty(len(PAIR_I), dtype=np.float64)
        c_swap = np.empty(len(PAIR_I), dtype=np.float64)
        spacing = np.empty(len(PAIR_I), dtype=np.float64)
        for k, (i, j) in enumerate(zip(PAIR_I, PAIR_J)):
            gi, gj = gt[i], gt[j]
            ui, uj = refined[i], refined[j]
            c_id[k] = float(np.sum((ui - gi) ** 2) + np.sum((uj - gj) ** 2))
            c_swap[k] = float(np.sum((ui - gj) ** 2) + np.sum((uj - gi) ** 2))
            spacing[k] = float(np.linalg.norm(gi - gj))
        swap_better = c_swap < c_id
        row.update({
            'pair_c_id_px2': c_id,
            'pair_c_swap_px2': c_swap,
            'pair_swap_better': swap_better.astype(np.int8),
            'pair_gt_spacing_px': spacing,
            'pair_fixed_body_rmse_px': float(np.sqrt(c_id.sum() / 8.0)),
            'pair_min_body_rmse_px': float(np.sqrt(np.minimum(c_id, c_swap).sum() / 8.0)),
            'pair_swap_better_count': int(swap_better.sum()),
            'pair_multi_swap_better': int(swap_better.sum() >= 2),
        })
    return row


def do_valid(epoch, cfg, model, data_loader, camera, keypts_true_3D,
                valid_fraction=None, log_dir=None, device=torch.device('cpu'),
                phase='Validation', save_artifacts=True, return_metrics=False,
                show_progress=True):
    """Evaluate a model.

    save_artifacts=False 时不保留逐样本预测/不写任何 .mat/.txt，只做指标聚合，
    用于训练内验证和 probe（降低内存与磁盘开销）。
    return_metrics=True 时返回 (final_pose, metrics_dict)。
    """

    if cfg.MODE == 'dense' or cfg.TEST.POSE_PROTOCOL == 'dense_pnp':
        return _do_valid_dense(
            epoch, cfg, model, data_loader, camera, keypts_true_3D,
            valid_fraction=valid_fraction, log_dir=log_dir, device=device,
            phase=phase, save_artifacts=save_artifacts,
            return_metrics=return_metrics, show_progress=show_progress)

    batch_time = AverageMeter('', 'ms', ':6.1f')
    data_time  = AverageMeter('', 'ms', ':6.1f')

    metric_names = []
    if 'heatmap' in cfg.TEST.HEAD:
        metric_names += ['heat_eR', 'heat_eT', 'heat_eR_HIL', 'heat_eT_norm_HIL', 'heat_pose']

    metric_names += ['final_pose']

    metrics = {}
    per_sample_metrics = {}
    for name in metric_names:
        metrics[name] = AverageMeter(name, _get_metric_unit(name), ':6.2f')
        per_sample_metrics[name] = []

    # Predictions
    # heatmaps = []  # 注释：全量测试时累积会占 ~7GB 内存导致 OOM，不再缓存
    h_reject = []
    diagnostics = {}
    q_hmap   = []
    t_hmap   = []

    # Check validation set fraction
    num_batches = len(data_loader)
    if not num_batches:
        raise ValueError('Empty evaluation split')
    if valid_fraction is not None:
        assert valid_fraction <= 1 and valid_fraction > 0, \
            'valid_fraction must be within (0, 1]'
        num_batches = max(1, int(len(data_loader) * valid_fraction))

    prefix = "{} {:02d}/{:02d}".format(phase, epoch+1, cfg.TRAIN.END_EPOCH) \
                 if phase == 'Validation' else phase
    progress = ProgressMeter(
        num_batches,
        batch_time,
        [v for k, v in metrics.items() if k in ['heat_eR', 'effi_eT', 'final_pose']],
        prefix=prefix)

    # switch to eval mode
    model.eval()

    # SPNv3 论文口径：全热图峰值 + Huang UDP + plain EPnP，不做置信度筛选和相机拒识。
    # 该口径下 PnP 参数由协议强制指定，不再读取 HEATMAP_THRESHOLD / PNP_RANSAC，
    # 避免命令行覆盖导致口径漂移。
    paper_protocol = cfg.TEST.POSE_PROTOCOL == 'spnv3'
    if paper_protocol:
        heatmap_threshold = None   # 全部峰值参与解算
        use_ransac        = False  # plain EPnP
        camera_check      = False  # 不做 z/FOV 拒识
    else:
        heatmap_threshold = cfg.TEST.HEATMAP_THRESHOLD
        use_ransac        = cfg.TEST.PNP_RANSAC
        camera_check      = True

    # Loop through dataloader
    end = time.time()
    for idx, (images, targets) in enumerate(data_loader):
        start = time.time()
        data_time.update((start - end)*1000)

        batch_size = images.shape[0]

        with torch.no_grad():
            # Forward pass
            outputs = model(images,
                            is_train=False,
                            gpu=device)

            # Post-process each sample in the batch
            for b in range(batch_size):
                # Ground-truth
                domain    = targets['domain'][b]
                q_gt      = targets['quaternion'][b].numpy()
                R_gt      = targets['rotationmatrix'][b].numpy()
                t_gt      = targets['translation'][b].numpy()

                # Seg-driven ROI: heatmaps live in crop coordinates; the affine
                # maps them back to the original camera frame before PnP.
                roi_affine = None
                if 'roi_affine' in targets:
                    roi_affine = tuple(float(v) for v in targets['roi_affine'][b])
                if paper_protocol and roi_affine is None:
                    raise ValueError('SPNv3 requires crop-to-camera affine')

                # Post-process outputs for each task
                for i, name in enumerate(cfg.TEST.HEAD):
                    iou, err_q, err_t       = None, None, None
                    speed_q, speed_t, speed = None, None, None
                    reject = False

                    if name == 'heatmap':
                        hm = outputs[i][b].cpu()
                        keypts_pr, q_pr, t_pr, reject = solve_pose_from_heatmaps(
                            hm,
                            cfg.DATASET.INPUT_SIZE if roi_affine is not None
                            else cfg.DATASET.IMAGE_SIZE,
                            heatmap_threshold,
                            camera, keypts_true_3D,
                            udp=cfg.DATASET.UDP,
                            roi_affine=roi_affine,
                            use_ransac=use_ransac,
                            camera_check=camera_check,
                            sigma=cfg.DATASET.SIGMA,
                        )

                        if reject and paper_protocol:
                            raise RuntimeError(f"EPnP failed for {targets['imgpath'][b]}")
                        if not reject:
                            err_q = error_orientation(q_pr, q_gt, 'quaternion') # [deg]
                            err_t = error_translation(t_pr, t_gt)
                            speed_t, speed_q, speed = speed_score(t_pr, q_pr, t_gt, q_gt,
                                representation='quaternion',
                                applyThreshold=domain in ['lightbox', 'sunlamp'],
                                theta_q=cfg.TEST.SPEED_THRESHOLD_Q,
                                theta_t=cfg.TEST.SPEED_THRESHOLD_T)
                            # speed_q 即论文 E_R*，单位弧度；不再转角度
                            err_q_hil = speed_q
                            if paper_protocol:
                                if not np.isfinite(speed):
                                    raise ValueError(f"Invalid score for {targets['imgpath'][b]}")
                                if save_artifacts and log_dir is not None:
                                    pair_diag = bool(
                                        getattr(cfg.MODEL.HEAD, 'R_ENABLE', False)
                                        or str(getattr(
                                            cfg.MODEL.HEAD, 'PAIR_VARIANT',
                                            'none')) in ('split', 'affine')
                                        or getattr(cfg.TEST, 'PAIR_DIAGNOSTIC', False))
                                    row = _pose_diagnostics(
                                        hm, keypts_pr, q_pr, t_pr, camera, keypts_true_3D,
                                        cfg.DATASET.INPUT_SIZE, roi_affine,
                                        targets['keypoints'][b], pair_diag=pair_diag)
                                    row['filename'] = targets['imgpath'][b]
                                    for key, value in row.items():
                                        diagnostics.setdefault(key, []).append(value)
                        else:
                            q_pr = t_pr = None
                            err_q_hil = None

                        # Outputs
                        # heatmaps.append(outputs[i][b].cpu().numpy())  # 注释：不再缓存热力图，避免 OOM
                        h_reject.append(reject)
                        if save_artifacts:
                            q_hmap.append(q_pr)
                            t_hmap.append(t_pr)

                        # Metrics
                        result = {'_eR': err_q, '_eT': err_t, '_eR_HIL': err_q_hil,
                                  '_eT_norm_HIL': speed_t, '_pose': speed}

                    else:
                        raise ValueError(f'{name} head is not supported; only heatmap remains')

                    # Update metrics of this head
                    if not reject:
                        for m, v in result.items():
                            metrics[name[:4]+m].update(v, 1)
                            per_sample_metrics[name[:4]+m].append(v)

                # Final pose score（论文 E_pose*：旋转项取弧度，与式 (5) 一致）
                if not ('heatmap' in cfg.TEST.HEAD and h_reject[-1]):
                    pose_r = per_sample_metrics['heat_eR_HIL'][-1]
                    pose_t = per_sample_metrics['heat_eT_norm_HIL'][-1]
                    final_pose = pose_r + pose_t
                    metrics['final_pose'].update(final_pose, 1)
                    per_sample_metrics['final_pose'].append(final_pose)

        # Full step, including the wait for this batch. Elapsed time and ETA
        # on the progress line are this average, so it has to match the clock.
        batch_time.update((time.time() - end)*1000)
        end = time.time()

        if cfg.VERBOSE and show_progress:
            progress.display(idx+1)
        if idx+1 == num_batches and show_progress:
            progress.display_summary()

        # Break
        if valid_fraction and idx + 1 == num_batches:
            break

    # ----- Write results
    if paper_protocol and valid_fraction is None and hasattr(data_loader, 'dataset'):
        if metrics['final_pose'].count != len(data_loader.dataset):
            raise RuntimeError('Incomplete SPNv3 evaluation, refusing to publish partial mean')
    if log_dir is not None and save_artifacts:
        if '/' in cfg.DATASET.DATANAME:
            partition = cfg.DATASET.DATANAME.split('/')[-1]
        else:
            partition = ''

        if cfg.DATASET.DATANAME == 'prisma25':
            domain = 'prisma25'

        log_dir = os.path.join(log_dir, partition, domain)
        os.makedirs(log_dir, exist_ok=True)

        # Aggregate different performances
        results_str = [
            '# Units: eR [deg]; eT [m]; eR_HIL [rad]; eT_norm_HIL [-]; '
            'pose = final_pose = eR_HIL + eT_norm_HIL [rad]\n\n'
        ]
        results_mat = {}
        for name in cfg.TEST.HEAD:
            # Final results in string
            results_str += [f'Head: {name}\n']
            for n, m in metrics.items():
                if n[:4] not in name:
                    continue

                values = np.asarray(per_sample_metrics.get(n, []), dtype=np.float64)
                unit = _get_metric_unit(n)
                if values.size:
                    results_str += [f'{n[5:]} [{unit}]: {m.avg:.5f} '
                                    f'(std {values.std():.5f})\n']
                    results_mat[f'{n}_std'] = float(values.std())
                else:
                    results_str += [f'{n[5:]} [{unit}]: {m.avg:.5f}\n']
                results_mat[n] = m.avg

            results_str += ['\n']

            # Number of rejections for heatmap
            if name == 'heatmap':
                results_str += [f'# reject: {sum(h_reject):,d}\n\n']
                results_mat['h_reject'] = sum(h_reject)

        per_sample_metrics["h_reject"] = h_reject
        per_sample_metrics.update(diagnostics)
        if paper_protocol:
            results_mat['count'] = metrics['final_pose'].count
            results_mat['heat_eR_HIL_deg'] = np.rad2deg(metrics['heat_eR_HIL'].avg)
            results_str += [f"Samples: {results_mat['count']}\n",
                            f"E_q* [deg]: {results_mat['heat_eR_HIL_deg']:.6f}\n"]
            # F30 is the pre-registered severe-failure endpoint: raw angular
            # error > 30 deg over the full denominator (no frame removed).
            er_raw = np.asarray(per_sample_metrics.get('heat_eR', []), dtype=np.float64)
            if er_raw.size:
                fail30 = int(np.sum(er_raw > 30))
                results_mat['fail30_count'] = fail30
                results_mat['fail30_rate'] = float(fail30 / er_raw.size)
                results_str += [f'F30 [count]: {fail30}\n',
                                f"F30 [share]: {results_mat['fail30_rate']:.6f}\n"]

        # Mechanism block: additive, derived from the per-sample point errors
        # above. It never changes E_q*, E_t*, E_pose* or F30.
        mechanism = None
        if paper_protocol and save_artifacts:
            from utils.eval_metrics import mechanism_metrics, mechanism_lines
            mechanism = mechanism_metrics(
                per_sample_metrics.get('peak_error_px'),
                per_sample_metrics.get('dark_error_px'),
                per_sample_metrics.get('gt_roi_side_px'),
                per_sample_metrics.get('heat_eR'))
            results_mat.update(mechanism)

        # Final pose
        final_values = np.asarray(per_sample_metrics['final_pose'], dtype=np.float64)
        if final_values.size:
            results_str += ['Final Pose [rad]: {:.5f} (std {:.5f})\n'.format(
                metrics['final_pose'].avg, final_values.std())]
            results_mat['final_pose_std'] = float(final_values.std())
        else:
            results_str += ['Final Pose [rad]: {:.5f}\n'.format(metrics['final_pose'].avg)]
        results_mat['final_pose'] = metrics['final_pose'].avg

        if mechanism:
            results_str += ['\n'] + [line + '\n' for line in mechanism_lines(mechanism)]

        # Write average performances
        resultfn = os.path.join(log_dir, 'mean_performance.txt')
        with open(resultfn, 'w') as f:
            [f.write(m) for m in results_str]
        logger.info(f'Mean performance (text) written to {resultfn}')

        # Save average performance
        resultfn = os.path.join(log_dir, 'mean_performance.mat')
        savemat(resultfn, results_mat, appendmat=False)
        logger.info(f'Mean performance (val) written to {resultfn}')

        # Save individual performances
        errorfn = os.path.join(log_dir, 'per_sample_performance.mat')
        savemat(errorfn, per_sample_metrics, appendmat=False)
        logger.info(f'Per-sample performances saved to {errorfn}')

        # Write predictions
        # predfn = os.path.join(log_dir, 'predictions_raw_shirt.mat')
        # savemat(predfn, {'hmap': heatmaps, 'hmap_q': q_hmap, 'hmap_t': t_hmap, 'eff_R': R_reg, 'eff_t': t_reg}, appendmat=False)

        predfn = os.path.join(log_dir, 'predictions_pose.mat')
        # savemat(predfn, {'heat_q': q_hmap, 'heat_t': t_hmap, 'effi_R': R_reg, 'effi_t': t_reg, 'bbox': bbox_reg, 'reject': h_reject}, appendmat=False)
        # 注释：heatmap 头被拒的样本 q_pr/t_pr 为 None，savemat 无法序列化，改用 NaN 占位后再保存
        heat_q = [np.full(4, np.nan, dtype=np.float64) if q is None else q for q in q_hmap]
        heat_t = [np.full(3, np.nan, dtype=np.float64) if t is None else t for t in t_hmap]
        savemat(predfn, {'heat_q': heat_q, 'heat_t': heat_t, 'reject': h_reject}, appendmat=False)
        logger.info(f'Pose predictions saved to {predfn}')

    score = metrics['final_pose'].avg
    if return_metrics:
        out = {k: float(m.avg) for k, m in metrics.items()}
        out['reject'] = int(sum(h_reject))
        er = np.asarray(per_sample_metrics.get('heat_eR', []), dtype=np.float64)
        if er.size:
            out['heat_fail30'] = float((er > 30).mean())
            out['heat_median_eR'] = float(np.median(er))
        return score, out
    return score



