#!/usr/bin/env python3
"""Read-only audit of existing train_rank0.log epoch timings.

Does not train, does not read SPEED+ images/masks/styles/labels, and does
not change the evaluation protocol. Numbers come only from finished logs.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

ROOT = Path("/opt/data/private/zznet")
RUNS = {
    "H": "zznet-S_baseline_v2_midgeom_h_261220_seed2025",
    "CADFeedback": "zznet-S_baseline_v2_midgeom_cad_feedback_261226_seed2025",
    "CADDecoupled": "zznet-S_baseline_v2_midgeom_cad_decoupled_261227_seed2025",
    "RandConv25": "zznet-S_baseline_v2_midgeom_randconv25_261227_seed2025",
    "RandConv75": "zznet-S_baseline_v2_midgeom_randconv75_261227_seed2025",
    "ZeroMoment": "zznet-S_baseline_v2_midgeom_zero_moment_261229_seed2025",
    "CADPartial": "zznet-S_baseline_v2_midgeom_cad_partial_261229_seed2025",
}

TS = re.compile(r"^(\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}) ")
TRAIN = re.compile(
    r"Epoch (\d+)/(\d+) train summary \| batches (\d+) \| ([0-9.]+) ms/batch"
)
VAL = re.compile(
    r"Validation (\d+)/(\d+) summary \| batches (\d+) \| ([0-9.]+) ms/batch"
)
SAVE = re.compile(r"Checkpoint saved|Best model saved|Final model saved")
LR = re.compile(r"Current epoch learning rate:")


def parse_ts(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y/%m/%d %H:%M:%S")


def find_log(exp: str) -> Path:
    base = ROOT / "logs" / exp
    trains = sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("train_"))
    if len(trains) != 1:
        raise SystemExit(f"{exp}: expected 1 train dir, got {[p.name for p in trains]}")
    log = trains[0] / "train_rank0.log"
    if not log.is_file():
        raise SystemExit(f"missing {log}")
    return log


def audit(name: str, exp: str) -> dict:
    log = find_log(exp)
    lines = log.read_text(errors="replace").splitlines()
    start = None
    epochs = []
    vals = []
    saves = []
    last_train_end = None
    last_lr = None
    seen = set()
    restarts = 0
    dup = []
    for line in lines:
        mts = TS.match(line)
        if not mts:
            continue
        t = parse_ts(mts.group(1))
        if start is None:
            start = t
        if "Creating model" in line:
            restarts += 1
        if LR.search(line):
            last_lr = t
        mt = TRAIN.search(line)
        if mt:
            ep = int(mt.group(1))
            if ep in seen:
                dup.append(ep)
            seen.add(ep)
            rec = {
                "epoch": ep,
                "end": t,
                "batches": int(mt.group(3)),
                "ms": float(mt.group(4)),
                "lr_ts": last_lr,
            }
            rec["train_s_from_ms"] = rec["batches"] * rec["ms"] / 1000.0
            rec["wall_train_s"] = (t - last_lr).total_seconds() if last_lr else None
            epochs.append(rec)
            last_train_end = t
            continue
        mv = VAL.search(line)
        if mv:
            vals.append(
                {
                    "epoch": int(mv.group(1)),
                    "end": t,
                    "batches": int(mv.group(3)),
                    "ms": float(mv.group(4)),
                    "after_train_s": (t - last_train_end).total_seconds()
                    if last_train_end
                    else None,
                }
            )
            continue
        if SAVE.search(line):
            saves.append(t)

    expected = set(range(1, 31))
    missing = sorted(expected - seen)
    extra = sorted(seen - expected)
    end = parse_ts(TS.match(lines[-1]).group(1)) if lines else None
    wall = (end - start).total_seconds() if start and end else None
    sum_ms = sum(e["train_s_from_ms"] for e in epochs)
    sum_wall_train = sum(e["wall_train_s"] or 0.0 for e in epochs)
    val_s = sum(v["batches"] * v["ms"] / 1000.0 for v in vals)
    unexplained = None if wall is None else wall - sum_ms - val_s
    slowest = max(epochs, key=lambda e: e["ms"]) if epochs else None
    fastest = min(epochs, key=lambda e: e["ms"]) if epochs else None
    mean_ms = sum(e["ms"] for e in epochs) / len(epochs) if epochs else None
    return {
        "name": name,
        "exp": exp,
        "log": str(log),
        "start": start,
        "end": end,
        "wall_s": wall,
        "n_epochs": len(epochs),
        "missing": missing,
        "dup": dup,
        "extra": extra,
        "restarts": restarts,
        "mean_ms": mean_ms,
        "sum_train_s": sum_ms,
        "sum_wall_train_s": sum_wall_train,
        "val_s": val_s,
        "n_val": len(vals),
        "unexplained_s": unexplained,
        "slowest": slowest,
        "fastest": fastest,
        "epochs": epochs,
        "vals": vals,
        "n_saves": len(saves),
        "batches": epochs[0]["batches"] if epochs else None,
    }


def fmt_hms(seconds):
    if seconds is None:
        return "missing"
    sign = "-" if seconds < 0 else ""
    seconds = abs(int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{sign}{h:d}h{m:02d}m{s:02d}s"


def main():
    reports = [audit(n, e) for n, e in RUNS.items()]
    print("=== SUMMARY ===")
    for r in reports:
        print(
            f"{r['name']:12} wall={fmt_hms(r['wall_s'])} epochs={r['n_epochs']} "
            f"batches={r['batches']} mean_ms={r['mean_ms']:.1f} "
            f"train_from_ms={fmt_hms(r['sum_train_s'])} "
            f"wall_train={fmt_hms(r['sum_wall_train_s'])} "
            f"val={fmt_hms(r['val_s'])} unexplained={fmt_hms(r['unexplained_s'])} "
            f"missing={r['missing']} dup={r['dup']} extra={r['extra']} "
            f"restarts={r['restarts']} saves={r['n_saves']} "
            f"slowest=ep{r['slowest']['epoch']} {r['slowest']['ms']:.1f}ms "
            f"fastest=ep{r['fastest']['epoch']} {r['fastest']['ms']:.1f}ms"
        )
        print(f"  start={r['start']} end={r['end']}")
        print(f"  log={r['log']}")

    print("\n=== PER EPOCH ms/batch ===")
    header = "epoch " + " ".join(f"{r['name'][:10]:>10}" for r in reports)
    print(header)
    for ep in range(1, 31):
        row = [f"{ep:5d}"]
        for r in reports:
            hit = next((e for e in r["epochs"] if e["epoch"] == ep), None)
            row.append(f"{hit['ms']:10.1f}" if hit else f"{'missing':>10}")
        print(" ".join(row))

    print("\n=== PER EPOCH wall train seconds (LR line -> train summary) ===")
    print(header)
    for ep in range(1, 31):
        row = [f"{ep:5d}"]
        for r in reports:
            hit = next((e for e in r["epochs"] if e["epoch"] == ep), None)
            val = hit["wall_train_s"] if hit else None
            row.append(f"{val:10.0f}" if val is not None else f"{'missing':>10}")
        print(" ".join(row))

    print("\n=== VALIDATION ===")
    for r in reports:
        print(r["name"])
        for v in r["vals"]:
            print(
                f"  ep{v['epoch']:02d} batches={v['batches']} {v['ms']:.1f} ms/batch "
                f"est={v['batches']*v['ms']/1000:.1f}s after_train={v['after_train_s']}"
            )

    zm = next(r for r in reports if r["name"] == "ZeroMoment")
    cp = next(r for r in reports if r["name"] == "CADPartial")
    print("\n=== TWO-CARD ALIGNMENT ZeroMoment vs CADPartial ===")
    print("epoch  zm_end               cp_end               zm_ms    cp_ms   both>1000")
    for ep in range(1, 31):
        a = next(e for e in zm["epochs"] if e["epoch"] == ep)
        b = next(e for e in cp["epochs"] if e["epoch"] == ep)
        both = a["ms"] > 1000 and b["ms"] > 1000
        print(
            f"{ep:5d}  {a['end']}  {b['end']}  {a['ms']:7.1f} {b['ms']:7.1f}  {both}"
        )

    r25 = next(r for r in reports if r["name"] == "RandConv25")
    r75 = next(r for r in reports if r["name"] == "RandConv75")
    print("\n=== TWO-CARD ALIGNMENT RandConv25 vs RandConv75 ===")
    print("epoch  r25_end              r75_end              r25_ms   r75_ms")
    for ep in range(1, 31):
        a = next(e for e in r25["epochs"] if e["epoch"] == ep)
        b = next(e for e in r75["epochs"] if e["epoch"] == ep)
        print(
            f"{ep:5d}  {a['end']}  {b['end']}  {a['ms']:7.1f} {b['ms']:7.1f}"
        )

    print("\n=== TENSORBOARD perf tags ===")
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except Exception as exc:
        print("tensorboard import failed:", exc)
        return
    for r in reports:
        tb = ROOT / "results" / "tensorboard" / "baseline_s" / r["exp"]
        if not tb.is_dir():
            print(r["name"], "TB missing")
            continue
        acc = EventAccumulator(str(tb))
        acc.Reload()
        tags = acc.Tags().get("scalars", [])
        for tag in ("perf/ms_per_batch", "perf/epoch_seconds"):
            if tag not in tags:
                print(r["name"], tag, "missing")
                continue
            ev = acc.Scalars(tag)
            vals = [x.value for x in ev]
            print(
                f"{r['name']:12} {tag:20} n={len(vals)} "
                f"mean={sum(vals)/len(vals):.2f} min={min(vals):.2f} max={max(vals):.2f}"
            )
            if tag == "perf/ms_per_batch":
                log_ms = [e["ms"] for e in r["epochs"]]
                n = min(len(vals), len(log_ms))
                diffs = [abs(vals[i] - log_ms[i]) for i in range(n)]
                print(f"  vs log max_abs_diff={max(diffs):.3f} n={n}")


if __name__ == "__main__":
    main()
