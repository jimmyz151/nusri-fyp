"""Frozen-weight probes P1, P2, and P3 for the k2 gap plan.

Historical B-line probe; the current main line is zznet-S (see TODO.md).
P1 compares each heatmap argmax with the true projection and with the
reflect-101 ghost of that point on the 1920x1200 border. The ghost is folded
in original-image pixels, then mapped by the test affine. Only ghosts that
land inside the 448 crop are counted.

P2 uses labels only. It counts test x1.2 squares that leave the image, and
the crop-pixel shift of the 11 points between the reflect square and the KRN
integer clamp.

P3 re-decodes the same heatmaps with DARK blur padding changed from
reflect-101 to constant 0.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import csv
import os

import torch.multiprocessing as mp
import cv2
import numpy as np
import torch
from scipy.ndimage import maximum_filter
from torch.utils.data import DataLoader

import _init_paths

from config import cfg, update_config
from dataset.build import build_dataset
from dataset.ROISPEEDPLUSDataset import ROISPEEDPLUSDataset
from nets import build_spnv2
from utils.metrics import error_orientation
from utils.postprocess import (
    heatmap_to_input_pixel,
    solve_pose_from_heatmaps,
    _gaussian_blur_heatmaps,
)
from utils.roi import square_expand_box
from utils.utils import (
    load_camera_intrinsics,
    load_tango_3d_keypoints,
    set_seeds_cudnn,
)

OUT = 448
# One heatmap cell is 448/112 = 4 crop pixels. A win smaller than that is a
# near-tie on the argmax grid, not a snap onto a different peak.
DECISIVE_PX = 4.0


def reflect101_cv(p, length):
    """Continuous OpenCV BORDER_REFLECT_101 on an axis of `length` pixels.

    Pixel centers are 0 .. length-1. -1 maps to 1, and `length` maps to
    length-2. Values already inside the axis stay put.
    """
    p = np.asarray(p, dtype=np.float64)
    length = float(length)
    period = 2.0 * (length - 1.0)
    x = np.mod(p, period)
    return np.where(x > (length - 1.0), period - x, x)


def copy_ghosts(px, py, width, height):
    """Locations where reflect-101 paints a copy of (px, py).

    First-order mirrors on each axis, plus the corner where both axes flip.
    The point itself is not a ghost.
    """
    xs = [px]
    for gx in (-px, 2.0 * (width - 1.0) - px):
        if abs(gx - px) > 1e-3:
            xs.append(gx)
    ys = [py]
    for gy in (-py, 2.0 * (height - 1.0) - py):
        if abs(gy - py) > 1e-3:
            ys.append(gy)
    ghosts = []
    for gx in xs:
        for gy in ys:
            if abs(gx - px) <= 1e-3 and abs(gy - py) <= 1e-3:
                continue
            ghosts.append((gx, gy, 'copy'))
    return ghosts


def ghost_sources(px, py, width, height):
    """Fold ghost plus copy ghosts, in original-image pixels."""
    fx = float(reflect101_cv(px, width))
    fy = float(reflect101_cv(py, height))
    ghosts = []
    if abs(fx - px) > 1e-3 or abs(fy - py) > 1e-3:
        ghosts.append((fx, fy, 'fold'))
    ghosts.extend(copy_ghosts(px, py, width, height))
    return ghosts


def in_crop(xy, out=OUT):
    return (xy[..., 0] >= 0.0) & (xy[..., 0] <= out) & (
        xy[..., 1] >= 0.0) & (xy[..., 1] <= out)


def assert_copy_matches_warp():
    """The copy formula must land on the peak warpAffine actually paints."""
    width, height = 1920, 1200
    cases = [
        (80.0, 100.0, (-250.0, -200.0, 450.0, 500.0)),
        (1800.4, 600.0, (1500.0, 200.0, 2300.0, 1000.0)),
        (100.0, 1100.2, (0.0, 850.0, 400.0, 1500.0)),
    ]
    for px, py, box in cases:
        img = np.zeros((height, width), np.float32)
        x0, x1 = int(max(0, px - 30)), int(min(width, px + 31))
        y0, y1 = int(max(0, py - 30)), int(min(height, py + 31))
        ys = np.arange(y0, y1)[:, None]
        xs = np.arange(x0, x1)[None, :]
        img[y0:y1, x0:x1] = np.exp(-((xs - px) ** 2 + (ys - py) ** 2) / 72.0)
        x1b, y1b, x2b, y2b = box
        out = 800
        sx = out / (x2b - x1b)
        sy = out / (y2b - y1b)
        mat = np.array([[sx, 0.0, -x1b * sx],
                        [0.0, sy, -y1b * sy]], np.float64)
        warped = cv2.warpAffine(
            img, mat, (out, out), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101)
        mf = maximum_filter(warped, size=9)
        peaks = np.argwhere((warped == mf) & (warped > 0.4))
        found = []
        for y, x in peaks:
            found.append((x / sx + x1b, y / sy + y1b))
        for gx, gy, _ in copy_ghosts(px, py, width, height):
            if not (x1b <= gx <= x2b and y1b <= gy <= y2b):
                continue
            dist = min(np.hypot(gx - fx, gy - fy) for fx, fy in found)
            if dist > 1.5:
                raise AssertionError(
                    'copy ghost ({:.2f},{:.2f}) is {:.2f}px from warp peaks {}'
                    .format(gx, gy, dist, found))
    heat = np.zeros((1, 32, 32), np.float32)
    heat[0, 2, 2] = 1.0
    heat[0, 16, 16] = 0.7
    border = 5
    legacy = cv2.GaussianBlur(
        cv2.copyMakeBorder(heat[0], border, border, border, border,
                           borderType=cv2.BORDER_REFLECT_101),
        (11, 11), 0)[border:-border, border:-border]
    peak = float(legacy.max())
    if peak > 0.0:
        legacy *= float(heat.max()) / peak
    current = _gaussian_blur_heatmaps(heat, 11)[0]
    if not np.allclose(legacy, current):
        raise AssertionError('default DARK blur no longer matches reflect-101')
    print('ghost formula and default blur: ok')


def krn_edges(box, width, height):
    """KRN test crop: int() then clamp into the image. No jitter."""
    x1, y1, x2, y2 = [float(v) for v in box]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = x2 - x1
    xmin = max(0, int(cx - side / 2.0))
    xmax = min(int(width), int(cx + side / 2.0))
    ymin = max(0, int(cy - side / 2.0))
    ymax = min(int(height), int(cy + side / 2.0))
    return xmin, xmax, ymin, ymax


def summarize_disp(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return dict(mean=float('nan'), median=float('nan'), p95=float('nan'))
    return dict(mean=float(values.mean()),
                median=float(np.median(values)),
                p95=float(np.percentile(values, 95)))


def run_p2(cfg, csv_paths):
    """Label-only out-of-frame rate and reflect-vs-KRN point shift."""
    rows = []
    width, height = cfg.DATASET.IMAGE_SIZE
    for csv_path in csv_paths:
        cfg.defrost()
        cfg.TEST.TEST_CSV = csv_path
        cfg.freeze()
        dataset = ROISPEEDPLUSDataset(
            cfg, split='test', transforms=None, target_generators=[None])
        outside = 0
        protrude = []
        disp_all = []
        disp_out = []
        disp_in = []
        sample_max = []
        for index in range(len(dataset)):
            anno = dataset._load_annotations(index)
            kp = anno['keypoints'] * np.array([width, height], dtype=np.float64)
            raw = np.array([kp[:, 0].min(), kp[:, 1].min(),
                            kp[:, 0].max(), kp[:, 1].max()], dtype=np.float64)
            box = square_expand_box(raw, cfg.DATASET.ROI.VAL_K,
                                    cfg.DATASET.ROI.MIN_SIDE)
            over = max(0.0, -box[0], -box[1], box[2] - width, box[3] - height)
            is_out = over > 0.0
            outside += int(is_out)
            protrude.append(over)
            side_x = box[2] - box[0]
            side_y = box[3] - box[1]
            reflect = np.stack((
                (kp[:, 0] - box[0]) / side_x * OUT,
                (kp[:, 1] - box[1]) / side_y * OUT,
            ), axis=1)
            xmin, xmax, ymin, ymax = krn_edges(box, width, height)
            if xmax <= xmin or ymax <= ymin:
                continue
            krn = np.stack((
                (kp[:, 0] - xmin) / (xmax - xmin) * OUT,
                (kp[:, 1] - ymin) / (ymax - ymin) * OUT,
            ), axis=1)
            dist = np.linalg.norm(reflect - krn, axis=1)
            disp_all.append(dist)
            sample_max.append(float(dist.max()))
            (disp_out if is_out else disp_in).append(dist)
        disp_all = np.concatenate(disp_all) if disp_all else np.zeros(0)
        disp_out = np.concatenate(disp_out) if disp_out else np.zeros(0)
        disp_in = np.concatenate(disp_in) if disp_in else np.zeros(0)
        n = len(dataset)
        stats = {
            'domain': dataset.domain,
            'csv': csv_path,
            'n': n,
            'out_frac': outside / float(n),
            'protrude_mean': float(np.mean(protrude)),
            'protrude_out_mean': float(np.mean(
                [p for p in protrude if p > 0.0])) if outside else 0.0,
            'all': summarize_disp(disp_all),
            'out': summarize_disp(disp_out),
            'in': summarize_disp(disp_in),
            'sample_max': summarize_disp(sample_max),
            'frac_pt_gt5': float(np.mean(disp_all > 5.0)) if disp_all.size else float('nan'),
            'frac_pt_gt10': float(np.mean(disp_all > 10.0)) if disp_all.size else float('nan'),
        }
        rows.append(stats)
        print(
            'P2 {domain} n={n} out={out_frac:.4f} protrude_mean={protrude_mean:.2f}px '
            'protrude_out={protrude_out_mean:.2f}px '
            'disp_mean={dm:.3f} disp_p95={dp:.3f} '
            'disp_out={om:.3f} disp_in={im:.3f} '
            'sample_max_mean={sm:.3f} gt5={frac_pt_gt5:.4f} gt10={frac_pt_gt10:.4f}'.format(
                dm=stats['all']['mean'], dp=stats['all']['p95'],
                om=stats['out']['mean'], im=stats['in']['mean'],
                sm=stats['sample_max']['mean'], **stats))
    return rows


def _pose_error(heatmaps, affine, quat_gt, trans_gt, camera, keypts_3d, sigma, border):
    keypts, quat, _trans, reject = solve_pose_from_heatmaps(
        heatmaps, (OUT, OUT), None, camera, keypts_3d,
        udp=True, roi_affine=affine, use_ransac=False, camera_check=False,
        sigma=sigma, blur_border=border)
    if reject or quat is None:
        return None
    return float(error_orientation(quat, quat_gt, 'quaternion'))


def score_channels(kp_norm, argmax_crop, affine, width, height):
    sx, sy, ox, oy = [float(v) for v in affine]
    origin_x = kp_norm[:, 0] * OUT / sx + ox
    origin_y = kp_norm[:, 1] * OUT / sy + oy
    true_crop = kp_norm * float(OUT)
    d_true = np.linalg.norm(argmax_crop - true_crop, axis=1)
    d_ghost = np.full(d_true.shape, np.nan)
    kind = np.array([''] * len(d_true), dtype=object)
    for k in range(len(d_true)):
        best = None
        for gx, gy, name in ghost_sources(origin_x[k], origin_y[k], width, height):
            crop = np.array([(gx - ox) * sx, (gy - oy) * sy], dtype=np.float64)
            if not in_crop(crop):
                continue
            dist = float(np.linalg.norm(argmax_crop[k] - crop))
            # Ignore a ghost that sits on the true point.
            if np.hypot(crop[0] - true_crop[k, 0], crop[1] - true_crop[k, 1]) < 1.0:
                continue
            if best is None or dist < best[0]:
                best = (dist, name)
        if best is not None:
            d_ghost[k] = best[0]
            kind[k] = best[1]
    return d_true, d_ghost, kind


def run_forward(cfg, ckpt, device, camera, keypts_3d, csv_paths, limit):
    model = build_spnv2(cfg)
    state = torch.load(ckpt, map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    model.eval()
    width, height = cfg.DATASET.IMAGE_SIZE
    sigma = float(cfg.DATASET.SIGMA)
    domains = []
    for csv_path in csv_paths:
        cfg.defrost()
        cfg.TEST.TEST_CSV = csv_path
        cfg.freeze()
        dataset = build_dataset(cfg, split='test', load_labels=True)
        loader = DataLoader(
            dataset, batch_size=int(cfg.TEST.IMAGES_PER_GPU), shuffle=False,
            num_workers=4, pin_memory=True)
        e_ref = []
        e_zero = []
        ghost_sample = []
        decisive_sample = []
        fold_win = 0
        copy_win = 0
        closer = 0
        decisive = 0
        with_ghost = 0
        px_err = []
        seen = 0
        print('P1/P3 {} n={} batch={}'.format(
            dataset.domain, len(dataset), cfg.TEST.IMAGES_PER_GPU), flush=True)
        for images, targets in loader:
            with torch.no_grad():
                outputs = model(images, is_train=False, gpu=device)
            heat = outputs[0]
            batch = heat.shape[0]
            for b in range(batch):
                if limit and seen >= limit:
                    break
                hm = heat[b].detach().float().cpu()
                affine = tuple(float(v) for v in targets['roi_affine'][b])
                quat = targets['quaternion'][b].numpy()
                err_r = _pose_error(
                    hm, affine, quat, None, camera, keypts_3d, sigma,
                    cv2.BORDER_REFLECT_101)
                err_z = _pose_error(
                    hm, affine, quat, None, camera, keypts_3d, sigma,
                    cv2.BORDER_CONSTANT)
                if err_r is None or err_z is None:
                    seen += 1
                    continue
                nK, _nH, nW = hm.shape
                flat = hm.view(nK, -1)
                max_ind = flat.argmax(-1).numpy()
                coords = np.stack((
                    (max_ind % nW).astype(np.float64),
                    np.floor_divide(max_ind, nW).astype(np.float64),
                ), axis=1)
                argmax_crop = heatmap_to_input_pixel(
                    coords, (OUT, OUT), (nW, int(hm.shape[1])), True)
                kp = targets['keypoints'][b].numpy().astype(np.float64)
                d_true, d_ghost, kind = score_channels(
                    kp, argmax_crop, affine, width, height)
                has = np.isfinite(d_ghost)
                win = has & (d_ghost < d_true)
                hard = has & (d_ghost + DECISIVE_PX < d_true)
                with_ghost += int(has.sum())
                closer += int(win.sum())
                decisive += int(hard.sum())
                fold_win += int(((kind == 'fold') & win).sum())
                copy_win += int(((kind == 'copy') & win).sum())
                px_err.append(d_true)
                e_ref.append(err_r)
                e_zero.append(err_z)
                ghost_sample.append(bool(win.any()))
                decisive_sample.append(bool(hard.any()))
                seen += 1
            if limit and seen >= limit:
                break
            if seen and seen % (20 * int(cfg.TEST.IMAGES_PER_GPU)) < batch:
                print('  {} {}/{} eR {:.4f}'.format(
                    dataset.domain, seen, len(dataset), float(np.mean(e_ref))),
                    flush=True)
        e_ref = np.asarray(e_ref, dtype=np.float64)
        e_zero = np.asarray(e_zero, dtype=np.float64)
        ghost_sample = np.asarray(ghost_sample, dtype=bool)
        decisive_sample = np.asarray(decisive_sample, dtype=bool)
        px_err = np.concatenate(px_err) if px_err else np.zeros(0)
        n_ch = int(px_err.size)
        clean = e_ref[~ghost_sample] if ghost_sample.any() else e_ref
        clean_hard = e_ref[~decisive_sample] if decisive_sample.any() else e_ref

        def _excess(mask):
            if not mask.any() or not (~mask).any():
                return 0.0
            return float(e_ref.mean() - e_ref[~mask].mean())

        order = np.argsort(e_ref)
        tail_n = max(1, int(round(0.05 * len(e_ref))))
        tail = order[-tail_n:]
        stats = {
            'domain': dataset.domain,
            'csv': csv_path,
            'n': int(len(e_ref)),
            'eR_reflect': float(e_ref.mean()),
            'eR_zero': float(e_zero.mean()),
            'eR_delta': float(e_zero.mean() - e_ref.mean()),
            'eR_std': float(e_ref.std()),
            'eR_median': float(np.median(e_ref)),
            'eR_p90': float(np.percentile(e_ref, 90)),
            'channels': n_ch,
            'ghost_channel_frac': with_ghost / float(n_ch),
            'closer_frac': closer / float(n_ch),
            'closer_among_ghost': closer / float(with_ghost) if with_ghost else 0.0,
            'decisive_frac': decisive / float(n_ch),
            'fold_win_frac': fold_win / float(n_ch),
            'copy_win_frac': copy_win / float(n_ch),
            'ghost_sample_frac': float(ghost_sample.mean()),
            'decisive_sample_frac': float(decisive_sample.mean()),
            'eR_ghost': float(e_ref[ghost_sample].mean()) if ghost_sample.any() else float('nan'),
            'eR_clean': float(clean.mean()),
            'excess': _excess(ghost_sample),
            'excess_decisive': _excess(decisive_sample),
            'eR_clean_decisive': float(clean_hard.mean()),
            'tail5_share': float(e_ref[tail].sum() / e_ref.sum()),
            'tail5_ghost_frac': float(ghost_sample[tail].mean()),
            'px_median': float(np.median(px_err)),
            'px_mean': float(px_err.mean()),
            'px_p90': float(np.percentile(px_err, 90)),
            'px_gt8_frac': float(np.mean(px_err > 8.0)),
        }
        domains.append(stats)
        print(
            'P1 {domain} n={n} eR={eR_reflect:.5f} std={eR_std:.3f} '
            'median={eR_median:.3f} p90={eR_p90:.3f} '
            'ghost_ch={ghost_channel_frac:.4f} closer={closer_frac:.4f} '
            'closer|ghost={closer_among_ghost:.4f} decisive={decisive_frac:.4f} '
            'fold_win={fold_win_frac:.4f} copy_win={copy_win_frac:.4f} '
            'ghost_sample={ghost_sample_frac:.4f} eR_ghost={eR_ghost:.3f} '
            'eR_clean={eR_clean:.3f} excess={excess:.4f} '
            'excess_decisive={excess_decisive:.4f} tail5_share={tail5_share:.4f} '
            'tail5_ghost={tail5_ghost_frac:.4f} px_med={px_median:.3f} '
            'px_gt8={px_gt8_frac:.4f}'.format(**stats), flush=True)
        print(
            'P3 {domain} eR_reflect={eR_reflect:.5f} eR_zero={eR_zero:.5f} '
            'delta={eR_delta:.5f}'.format(**stats), flush=True)
    return domains


def write_metrics(path, p2_rows, p1_rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['section', 'domain', 'metric', 'value'])
        for row in p2_rows:
            writer.writerow(['P2', row['domain'], 'n', row['n']])
            writer.writerow(['P2', row['domain'], 'out_frac', '{:.6f}'.format(row['out_frac'])])
            writer.writerow(['P2', row['domain'], 'protrude_mean_px', '{:.4f}'.format(row['protrude_mean'])])
            writer.writerow(['P2', row['domain'], 'protrude_out_mean_px', '{:.4f}'.format(row['protrude_out_mean'])])
            writer.writerow(['P2', row['domain'], 'disp_mean_px', '{:.4f}'.format(row['all']['mean'])])
            writer.writerow(['P2', row['domain'], 'disp_median_px', '{:.4f}'.format(row['all']['median'])])
            writer.writerow(['P2', row['domain'], 'disp_p95_px', '{:.4f}'.format(row['all']['p95'])])
            writer.writerow(['P2', row['domain'], 'disp_out_mean_px', '{:.4f}'.format(row['out']['mean'])])
            writer.writerow(['P2', row['domain'], 'disp_in_mean_px', '{:.4f}'.format(row['in']['mean'])])
            writer.writerow(['P2', row['domain'], 'sample_max_mean_px', '{:.4f}'.format(row['sample_max']['mean'])])
            writer.writerow(['P2', row['domain'], 'frac_pt_gt5', '{:.6f}'.format(row['frac_pt_gt5'])])
            writer.writerow(['P2', row['domain'], 'frac_pt_gt10', '{:.6f}'.format(row['frac_pt_gt10'])])
        for row in p1_rows:
            for key in (
                'n', 'eR_reflect', 'eR_zero', 'eR_delta', 'eR_std', 'eR_median',
                'eR_p90', 'ghost_channel_frac', 'closer_frac', 'closer_among_ghost',
                'decisive_frac', 'fold_win_frac', 'copy_win_frac',
                'ghost_sample_frac', 'decisive_sample_frac', 'eR_ghost', 'eR_clean',
                'excess', 'excess_decisive', 'tail5_share', 'tail5_ghost_frac',
                'px_median', 'px_mean', 'px_p90', 'px_gt8_frac',
            ):
                writer.writerow(['P1P3', row['domain'], key, row[key]])


def parse_args():
    parser = argparse.ArgumentParser(description='P1 P2 P3 frozen probes')
    parser.add_argument('--cfg', required=True)
    parser.add_argument('--ckpt', default='')
    parser.add_argument('--out', required=True)
    parser.add_argument('--limit', type=int, default=0,
                        help='Forward-pass sample cap. 0 runs the full csv.')
    parser.add_argument('--skip-forward', action='store_true')
    parser.add_argument('opts', nargs=argparse.REMAINDER)
    return parser.parse_args()


def main():
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    args = parse_args()
    update_config(cfg, args)
    set_seeds_cudnn(cfg, seed=cfg.SEED)
    assert_copy_matches_warp()
    p2_csvs = [
        'synthetic/labels/validation.csv',
        'lightbox/labels/lightbox.csv',
        'sunlamp/labels/sunlamp.csv',
    ]
    p2_rows = run_p2(cfg, p2_csvs)
    p1_rows = []
    if not args.skip_forward:
        if not args.ckpt:
            raise SystemExit('--ckpt is required for P1 and P3')
        device = torch.device('cuda:0' if cfg.CUDA and torch.cuda.is_available()
                              else 'cpu')
        print('device', device, flush=True)
        camera = load_camera_intrinsics(cfg.DATASET.CAMERA)
        keypts_3d = load_tango_3d_keypoints(cfg.DATASET.KEYPOINTS)
        p1_rows = run_forward(
            cfg, args.ckpt, device, camera, keypts_3d,
            ['lightbox/labels/lightbox.csv', 'sunlamp/labels/sunlamp.csv'],
            args.limit)
    write_metrics(args.out, p2_rows, p1_rows)
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()
