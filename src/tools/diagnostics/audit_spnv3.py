"""Read-only consistency checks for SPEED+ labels and saved SPNv3 results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.spatial.transform import Rotation

import _init_paths
from config import cfg, update_config
from utils.experiment_paths import table_dir

COUNTS = {'synthetic': 11994, 'lightbox': 6740, 'sunlamp': 2791}
SHIRT_COUNTS = {'roe1/lightbox': 2371, 'roe1/synthetic': 2371,
                'roe2/lightbox': 2371, 'roe2/synthetic': 2371}


def _check_table(json_path, csv_path, images_dir, n, K, dist, xyz, size):
    # JSON 与 CSV 通过文件名关联，允许 CSV 改变顺序。
    with json_path.open(encoding='utf-8') as f:
        entries = json.load(f)
    truth = {e['filename']: e for e in entries}
    if len(entries) != n or len(truth) != n:
        raise ValueError(f'{json_path}: expected {n} unique JSON records')
    if images_dir is not None:
        files = {p.name for p in images_dir.iterdir() if p.is_file()}
        if files != set(truth):
            raise ValueError(f'{images_dir}: image set differs from {json_path}')
    seen = set()
    worst = 0.
    with csv_path.open(newline='', encoding='utf-8') as f:
        for line, row in enumerate(csv.reader(f, skipinitialspace=True), 1):
            if len(row) != 36 or row[0] in seen or row[0] not in truth:
                raise ValueError(f'{csv_path}:{line}: schema or filename mismatch')
            name = row[0]
            seen.add(name)
            e = truth[name]
            values = np.asarray(row[1:], dtype=float)
            q, t = values[4:8], values[8:11]
            if not (np.isfinite(values).all() and abs(np.linalg.norm(q)-1) < 1e-5 and t[2] > 0
                    and np.allclose(q, e['q_vbs2tango_true'], rtol=1e-6, atol=1e-7)
                    and np.allclose(t, e['r_Vo2To_vbs_true'], rtol=1e-6, atol=1e-7)):
                raise ValueError(f'{csv_path}:{line}: invalid pose or JSON mismatch')
            rv = Rotation.from_quat(q[[1,2,3,0]]).as_rotvec()
            uv = cv2.projectPoints(xyz, rv, t, K, dist)[0].reshape(-1,2)
            err = np.linalg.norm(uv - values[13:].reshape(11,2)*size, axis=1).max()
            if not np.isfinite(err) or err > .05:
                raise ValueError(f'{csv_path}:{line}: projection error {err} px')
            worst = max(err, worst)
    if len(seen) != n:
        raise ValueError(f'{csv_path}: expected {n}, got {len(seen)}')
    print(csv_path, n, 'max_px', worst, 'sha256', hashlib.sha256(csv_path.read_bytes()).hexdigest())
    return seen


def check_split(root, domain, split, n, K, dist, xyz, size):
    folder = root/domain
    label = split if split != 'test' else domain
    return _check_table(folder/f'{split}.json', folder/'labels'/f'{label}.csv',
                        None, n, K, dist, xyz, size)


def check_shirt(root, traj, domain, n, K, dist, xyz, size):
    """Check one SHIRT sub-domain: pose JSON, label CSV, images and projection."""
    folder = root/traj/domain
    return _check_table(root/traj/f'{traj}.json', folder/'labels'/f'{domain}.csv',
                        folder/'images', n, K, dist, xyz, size)


def check_labels(c, kind):
    from utils.utils import load_camera_intrinsics, load_tango_3d_keypoints
    root = Path(c.DATASET.ROOT)/c.DATASET.DATANAME
    cam = load_camera_intrinsics(c.DATASET.CAMERA)
    if [int(cam['Nu'].item()), int(cam['Nv'].item())] != c.DATASET.IMAGE_SIZE:
        raise ValueError('Image size differs from camera.json')
    xyz = load_tango_3d_keypoints(c.DATASET.KEYPOINTS).astype(float)
    params = (cam['cameraMatrix'], cam['distCoeffs'], xyz, np.array(c.DATASET.IMAGE_SIZE))
    if kind == 'shirt':
        for traj in ('roe1', 'roe2'):
            for domain in ('lightbox', 'synthetic'):
                check_shirt(root, traj, domain,
                            SHIRT_COUNTS[f'{traj}/{domain}'], *params)
    elif kind == 'hil':
        for d in ('lightbox','sunlamp'):
            check_split(root, d, 'test', COUNTS[d], *params)
    else:
        a = check_split(root, 'synthetic', 'train', 59960-COUNTS['synthetic'], *params)
        b = check_split(root, 'synthetic', 'validation', COUNTS['synthetic'], *params)
        if a & b:
            raise ValueError('Train and validation overlap')


def pose_breakdown(p, r, t):
    """Disjoint contributions to the full pose mean. No frames are removed."""
    rotation = r > 30
    # 平移误差超过目标距离，且未被旋转尾部计入。仅用于诊断。
    translation = (t > 1) & ~rotation
    other = ~(rotation | translation)
    worst = int(np.argmax(t))
    return dict(fail30=int(rotation.sum()), fail150=int((r > 150).sum()),
                tail_contribution=p[rotation].sum()/len(p),
                t_only_count=int(translation.sum()),
                t_only_contribution=p[translation].sum()/len(p),
                other_contribution=p[other].sum()/len(p),
                t_norm_median=np.median(t), t_norm_p99=np.percentile(t, 99),
                t_norm_max=t[worst], t_max_index0=worst, t_max_eR_deg=r[worst])


def summary(path, n, hil=None):
    a = loadmat(path/'per_sample_performance.mat', squeeze_me=True)
    pred = loadmat(path/'predictions_pose.mat', squeeze_me=True)
    for key, width in [('heat_q',4), ('heat_t',3)]:
        if pred[key].shape != (n,width) or not np.isfinite(pred[key]).all():
            raise ValueError(f'{path}: broken predictions {key}')
    for source, key in [(pred,'reject'), (a,'h_reject')]:
        if source[key].size != n or np.any(source[key]):
            raise ValueError(f'{path}: rejected or missing frames')
    for key in ('heat_eR','heat_eT','heat_eR_HIL','heat_eT_norm_HIL','heat_pose','final_pose'):
        if a[key].shape != (n,) or not np.isfinite(a[key]).all():
            raise ValueError(f'{path}: invalid {key}')
    # The SPEED+ HIL star rule zeros sub-threshold errors.  SHIRT reports raw
    # values (`hil=False`), even though its leaf folder is also named lightbox.
    if hil is None:
        hil = path.name in ('lightbox', 'sunlamp')
    p, r = a['final_pose'], a['heat_eR']
    u, t = a['heat_eR_HIL'], a['heat_eT_norm_HIL']
    np.testing.assert_allclose(p, u+t, atol=1e-10)
    np.testing.assert_allclose(p, a['heat_pose'], atol=1e-10)
    np.testing.assert_allclose(p.mean(), loadmat(path/'mean_performance.mat')['final_pose'].item(),
                               atol=1e-8)
    q_deg = np.where(r < .169, 0, r) if hil else r
    np.testing.assert_allclose(np.rad2deg(u), q_deg, atol=1e-6)
    if hil and np.any((t > 0) & (t < .002173)):
        raise ValueError(f'{path}: invalid thresholded translation')
    row = dict(n=n, pose=p.mean(), q_deg=np.rad2deg(u.mean()), t_norm=t.mean(),
               eR_deg=r.mean(), eT_m=a['heat_eT'].mean(), median=np.median(p),
               p95=np.percentile(p,95), max=p.max(), **pose_breakdown(p, r, t))
    if 'filename' in a:
        if a['filename'].shape != (n,) or len(set(a['filename'])) != n:
            raise ValueError(f'{path}: duplicate or missing filenames')
        row['t_max_filename'] = str(a['filename'][row['t_max_index0']]).rstrip()
        for key in ('peak_error_px','dark_error_px','dark_step_px','reprojection_px'):
            v = a[key]
            if v.shape != (n,11) or not np.isfinite(v).all():
                raise ValueError(f'{path}: invalid {key}')
            row[key+'_median'] = np.median(v)
            row[key+'_p99'] = np.percentile(v,99)
        row['dark_gt4px_frames'] = int((a['dark_step_px'].max(axis=1)>4).sum())
        # Mechanism block, recomputed from the stored point errors. Additive:
        # old `.mat` files gain these fields without changing E_q* / F30.
        from utils.eval_metrics import mechanism_metrics
        side = a['gt_roi_side_px'] if 'gt_roi_side_px' in a else None
        row.update(mechanism_metrics(a['peak_error_px'], a['dark_error_px'],
                                     side, a['heat_eR']))
        cost_file = path.parent/'cost.json'
        if cost_file.is_file():
            row['cost'] = json.loads(cost_file.read_text(encoding='utf-8'))
    print(path, json.dumps(row, allow_nan=False))
    return np.array([row[k] for k in ('pose','q_deg','t_norm')])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cfg', default='configs/active/zznet-S-baseline.yaml')
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--labels', choices=('synthetic','hil','shirt'))
    group.add_argument('--runs', nargs='+')
    ap.add_argument('--domains', nargs='+',
                    choices=list(COUNTS) + list(SHIRT_COUNTS),
                    default=list(COUNTS))
    args = ap.parse_args()
    args.opts = []
    update_config(cfg,args)
    if args.labels:
        check_labels(cfg, args.labels)
        return
    if len(set(args.runs)) != len(args.runs):
        ap.error('Repeated run')
    for d in args.domains:
        n = COUNTS[d] if d in COUNTS else SHIRT_COUNTS[d]
        # SHIRT reports raw values; only the SPEED+ HIL domains use the stars.
        hil = d in ('lightbox', 'sunlamp')
        rows = [summary(Path(table_dir(cfg.RESULT_DIR, name))/d, n, hil=hil)
                for name in args.runs]
        if len(rows) > 1:
            print(d, '[pose, q_deg, t_norm] mean', np.mean(rows,0), 'std(ddof=0)', np.std(rows,0))


if __name__ == '__main__':
    main()
