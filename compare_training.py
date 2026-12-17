"""Read train_v3 progress and paired evaluation CSVs. Python 3.10+, no GPU needed."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics as stats


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def throughput(folder, warmup):
    data = rows(folder / "progress.csv")
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
    # A resume into the same directory restarts wall_min; use the latest session only.
    starts = [i for i, row in enumerate(data) if int(row["update"]) == 1]
    if not starts or warmup < 0:
        raise ValueError(f"{folder}: missing session start or invalid warmup")
    start = starts[-1]
    session = data[start:]
    if len(session) <= warmup:
        raise ValueError(f"{folder}: need more than {warmup} completed updates")
    sample = session[warmup:]
    n = int(cfg["n_envs"]) * int(cfg["rollout_len"])
    elapsed = 60 * (float(sample[-1]["wall_min"]) - (float(session[warmup-1]["wall_min"]) if warmup else 0))
    if elapsed <= 0:
        raise ValueError("Too short to estimate elapsed time")
    phases = [sum(float(r[k]) for r in sample) for k in ("t_act", "t_env", "t_update")]
    # fallback in train_v3 is a cumulative counter, reset on each process start.
    before = int(session[warmup - 1]["fallback"]) if warmup else 0
    result = dict(amp=cfg["amp"], updates=len(sample), steps=len(sample)*n,
                last_step=int(sample[-1]["global_step"]), wall_sps=len(sample)*n/elapsed,
                median_sps=stats.median(float(r["sps"]) for r in sample),
                phase_percent=[round(100*p/sum(phases), 1) for p in phases],
                fallback=int(sample[-1]["fallback"]) - before,
                finite=all(math.isfinite(float(r[k])) for r in sample
                           for k in ("loss_pi", "loss_v", "entropy", "approx_kl")))
    path = folder / "resources.csv"
    if path.exists():
        resources = {r["global_step"]: r for r in rows(path)}
        selected = [resources[r["global_step"]] for r in sample]
        wall = sum(float(r["wall_s"]) for r in selected)
        result.update(active_sps=round(len(sample)*n/wall, 1),
                      cpu_core_equivalents=round(sum(float(r["cpu_s"]) for r in selected)/wall, 2),
                      paused_s=sum(float(r["paused_s"]) for r in selected),
                      reserved_peak_mib=max(int(r["cuda_reserved_peak_mib"] or 0) for r in selected))
    return result


def panel(path):
    games = rows(path)
    indexed = {r["seed"]: r for r in games}
    if not games or "" in indexed or len(indexed) != len(games):
        raise ValueError(f"Empty panel or duplicate seeds in {path}")
    return indexed


def paired_delta(values):
    n = len(values)
    half = 1.96 * stats.stdev(values) / math.sqrt(n) if n > 1 else math.nan
    return stats.mean(values), half


def compare(files):
    ref = panel(files[0])
    for path in files:
        cur = panel(path)
        if cur.keys() != ref.keys():
            raise ValueError(f"Different seed panel in {path}")
        print(path)
        n = len(cur)
        wins = sum(int(r["won"]) for r in cur.values())
        truncated = sum(int(r["truncated"]) for r in cur.values())
        print(f"  wins={wins}/{n}, truncated={truncated}")
        if truncated or any(int(r["truncated"]) for r in ref.values()):
            print("  Incomplete games present. No paired comparison.")
            continue
        for target in (3, 4, 5, 6, 8):
            reached = sum(int(r["final_ante"]) >= target for r in cur.values())
            print(f"  ante >= {target}: {reached}/{n} ({reached/n:.1%})")
        for field in ("final_ante", "blinds"):
            values = [int(cur[s][field]) for s in ref]
            delta = [int(cur[s][field]) - int(ref[s][field]) for s in ref]
            change, ci = paired_delta(delta)
            print(f"  {field}={stats.mean(values):.3f}, max={max(values)}, "
                  f"paired change vs first={change:+.3f} +/- {ci:.3f} (approx 95%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--panel", nargs="+", type=Path)
    parser.add_argument("--steps", type=int, default=100_000_000)
    parser.add_argument("--usd-per-hour", type=float, help="optional hourly rate for the matching hardware")
    args = parser.parse_args()
    if args.warmup < 0 or args.steps < 1:
        parser.error("Invalid warmup or step count")
    for folder in args.runs:
        result = throughput(folder, args.warmup)
        hours = args.steps / result["wall_sps"] / 3600
        print(folder, json.dumps(result, ensure_ascii=False))
        print(f"  {args.steps:,} steps: {hours:.2f}h (extrapolated, act/env/update phase order)")
        if args.usd_per_hour is not None:
            print(f"  compute only at supplied rate: USD {args.usd_per_hour * hours:.2f}")
    if args.panel:
        compare(args.panel)


if __name__ == "__main__":
    main()
