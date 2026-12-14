"""按旋转误差挑出不同程度的失败样本。

数据来自已保存的评估结果（per_sample_performance.mat），不重新推理。
每个域四个区间各取一张：30–60°、60–90°、90–150°、≥150°。
同域内按帧号留间隔，避免选中同一段视频的近似帧。
图像原样拷贝，不画坐标轴、检测框或其它覆盖。
对应指标写入 results/reference/<EXP>/samples.csv。
"""

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

import _init_paths  # noqa: F401
from utils.experiment_paths import table_dir, table_dirs

ROOT = Path(__file__).resolve().parents[2]
BANDS = (
    ("30-60", 30.0, 60.0),
    ("60-90", 60.0, 90.0),
    ("90-150", 90.0, 150.0),
    ("150+", 150.0, 181.0),
)
# 列顺序。缺失的头不写进表。
METRIC_COLUMNS = (
    ("heat_eR", "heat_eR_deg"),
    ("heat_eT", "heat_eT_m"),
    ("heat_eR_HIL", "heat_eR_HIL_rad"),
    ("heat_eT_norm_HIL", "heat_eT_norm_HIL"),
    ("heat_pose", "heat_pose_rad"),
    ("final_pose", "final_pose_rad"),
    ("effi_eR", "effi_eR_deg"),
    ("effi_eT", "effi_eT_m"),
    ("effi_eR_HIL", "effi_eR_HIL_rad"),
    ("effi_eT_norm_HIL", "effi_eT_norm_HIL"),
    ("effi_pose", "effi_pose_rad"),
    ("effi_iou", "effi_iou"),
    ("segm_iou", "segm_iou"),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", default=None,
                        help="实验名或 results/tables/<类别> 下的路径；默认处理全部")
    parser.add_argument("--domains", nargs="+", default=["lightbox", "sunlamp"])
    parser.add_argument("--min-gap", type=int, default=100,
                        help="同域选样时的最小帧号间隔")
    parser.add_argument("--dataset-root", type=Path,
                        default=Path("/opt/data/private/SPEED+/speedplusv2"))
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "reference")
    args = parser.parse_args()
    runs = args.run
    if runs is None:
        runs = [p.name for category in table_dirs(ROOT / "results")
                for p in sorted(Path(category).iterdir())
                if p.is_dir() and any((p / d).is_dir() for d in args.domains)]
    normalized = []
    for run in runs:
        path = Path(run)
        normalized.append(path if path.is_absolute() or path.exists()
                          else Path(table_dir(ROOT / "results", run)))
    args.run = normalized
    return args


def align_metric(values, n, valid_mask):
    """把只记录在有效样本上的指标展开到全部样本；已对齐的则直接返回。"""
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        return np.full(n, np.nan)
    if values.size == n:
        return values
    if values.size == int(np.asarray(valid_mask).sum()):
        out = np.full(n, np.nan)
        out[valid_mask] = values
        return out
    raise ValueError(
        f"per-sample 长度不匹配：{values.size} vs n={n}, valid={int(np.asarray(valid_mask).sum())}"
    )


def frame_number(name):
    digits = re.findall(r"\d+", str(name))
    return int(digits[-1]) if digits else None


def load_domain(run_dir, domain, dataset_root):
    names = pd.read_csv(
        dataset_root / domain / "labels" / f"{domain}.csv",
        header=None, usecols=[0], dtype=str,
    ).iloc[:, 0].to_numpy()
    n = len(names)
    perf = loadmat(run_dir / domain / "per_sample_performance.mat")
    if "heat_eR" not in perf:
        raise ValueError(f"{run_dir.name}/{domain} 没有 heat_eR")
    if "h_reject" not in perf:
        reject = np.zeros(n, dtype=bool)
    else:
        reject = np.asarray(perf["h_reject"]).ravel()
        if reject.size != n:
            raise ValueError(f"{run_dir.name}/{domain} h_reject 长度 {reject.size} != {n}")
        reject = reject.astype(bool)
    kept = ~reject

    metrics = {}
    for key, _column in METRIC_COLUMNS:
        if key not in perf:
            continue
        metrics[key] = align_metric(perf[key], n, kept)
    er = metrics["heat_eR"]
    valid = kept & np.isfinite(er)
    frames = [frame_number(name) if frame_number(name) is not None else index
              for index, name in enumerate(names)]
    return dict(domain=domain, names=names, frames=frames, metrics=metrics, valid=valid, n=n)


def pick_one(er, valid, frames, lo, hi, picked, min_gap):
    """区间内取旋转误差最大、且与已选帧间隔足够的样本。间隔无法满足时退回该区间最大误差。"""
    candidates = [int(i) for i in np.argsort(-np.nan_to_num(er, nan=-np.inf))
                  if valid[i] and lo <= er[i] < hi]
    if not candidates:
        return None, False

    def far_enough(index):
        return all(abs(frames[index] - frames[other]) >= min_gap for other in picked)

    spaced = next((i for i in candidates if far_enough(i)), None)
    if spaced is not None:
        return spaced, True
    return candidates[0], False


def review_run(run_dir, domains, args):
    output_dir = args.output_root / run_dir.name
    rows = []
    wrote = False
    for domain in domains:
        if not (run_dir / domain / "per_sample_performance.mat").is_file():
            print(f"跳过没有评估结果的域：{run_dir.name}/{domain}")
            continue
        panel = load_domain(run_dir, domain, args.dataset_root)
        domain_dir = output_dir / domain
        if domain_dir.exists():
            shutil.rmtree(domain_dir)
        picked = []
        er = panel["metrics"]["heat_eR"]
        for band, lo, hi in BANDS:
            index, separated = pick_one(
                er, panel["valid"], panel["frames"], lo, hi, picked, args.min_gap,
            )
            if index is None:
                print(f"{run_dir.name}/{domain} {band}: 该区间没有失败样本")
                continue
            picked.append(index)
            name = str(panel["names"][index])
            source = args.dataset_root / domain / "images_768x512_RGB" / name
            if not source.is_file():
                raise FileNotFoundError(source)
            destination = domain_dir / band
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination / Path(name).name)
            row = {
                "experiment": run_dir.name,
                "domain": domain,
                "band": band,
                "index": index,
                "image": name,
                "separated": int(separated),
            }
            for key, column in METRIC_COLUMNS:
                if key in panel["metrics"]:
                    row[column] = float(panel["metrics"][key][index])
            rows.append(row)
            pose = row.get("final_pose_rad", float("nan"))
            print(
                f"{run_dir.name}/{domain} {band} {name}  "
                f"eR={row['heat_eR_deg']:.2f}°  eT={row['heat_eT_m']:.3f} m  "
                f"final_pose={pose:.4f}"
            )
            wrote = True
    if not wrote:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = ["experiment", "domain", "band", "index", "image", "separated"]
    columns += [column for _key, column in METRIC_COLUMNS
                if any(column in row for row in rows)]
    table = pd.DataFrame(rows, columns=columns)
    csv_path = output_dir / "samples.csv"
    table.to_csv(csv_path, index=False)
    return csv_path


def main():
    args = parse_args()
    for run in args.run:
        run_dir = run if run.is_absolute() else ROOT / run
        if not run_dir.is_dir():
            print(f"跳过不存在的实验目录：{run_dir}")
            continue
        csv_path = review_run(run_dir, args.domains, args)
        if csv_path is None:
            print(f"跳过没有评估结果的实验：{run_dir.name}")
        else:
            print(f"指标已写入：{csv_path}")


if __name__ == "__main__":
    main()
