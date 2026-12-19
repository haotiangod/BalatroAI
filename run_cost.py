"""Offline accounting for saved coach runs. Does not import the policy or simulator."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from run_lanes import padded_width


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def work_rows(lengths, chunk=512, minimum=32):
    """Count full-width and power-of-two padded inference rows for fixed traces.

    Holding a finished lane alone does not reduce actor rows. The second count
    assumes gathering active lanes, rounding up and scattering on every tick.
    Neither count models latency, extra replans or changes in future actions.
    """
    require(chunk > 0 and 0 < minimum <= chunk and minimum & (minimum-1) == 0,
            "invalid chunk or padding")
    require(lengths and all(type(x) is int and 1 <= x <= 768 for x in lengths),
            "invalid step counts")
    full = padded = ticks = 0
    tails = []
    for offset in range(0, len(lengths), chunk):
        group = sorted(lengths[offset:offset+chunk])
        tails.append(group[-1])
        full += len(group)*group[-1]
        ticks += group[-1]
        last = 0
        for i, end in enumerate(group):
            if end == last:
                continue
            active = len(group)-i
            padded += padded_width(active, len(group), minimum) * (end-last)
            last = end
    return dict(valid=sum(lengths), full=full, padded=padded, ticks=ticks, tails=tails)


def panel(folder, arm, first, n, chunk):
    meta = load(folder/(arm+".json"))
    path = folder/(arm+".csv")
    with path.open("rb") as src:
        require(hashlib.file_digest(src, "sha256").hexdigest() == meta["csv"], f"hash mismatch {path}")
    rows = read(path)
    require([r["seed"] for r in rows] == [f"TST{i:05d}" for i in range(first, first+n)],
            f"seed or order mismatch {path}")
    result = work_rows([int(r["steps"]) for r in rows], chunk)
    require(result["valid"] == meta["stats"]["env_steps"], f"step mismatch {path}")
    return dict(**result, wall_s=meta["stats"]["wall_s"],
                truncated=sum(int(r["truncated"]) for r in rows))


def training(folder, plan):
    timings = read(folder/"timings.csv")
    progress = read(folder/"progress.csv")
    require(len(timings) == len(progress) == plan["updates"], f"incomplete run {folder}")
    cfg = load(folder/"config.json")
    size = cfg["n_envs"]*cfg["rollout_len"]
    for j, (t, p) in enumerate(zip(timings, progress), 1):
        require(int(t["step"]) == int(p["global_step"]) == plan["step"]+j*size
                and int(p["update"]) == j, f"step mismatch {folder}")
        require(0 <= float(t["pace"]) <= float(t["elapsed"])
                and all(math.isfinite(float(p[k])) and float(p[k]) >= 0
                        for k in ("t_act", "t_env", "t_update")), "invalid timings")
    # t_update includes learn pacing. Never add it to pace as another disjoint cost.
    result = {k:round(sum(float(r[k]) for r in source), 3)
              for source, keys in [(timings, ("elapsed", "pace")),
                                   (progress, ("t_act", "t_env", "t_update"))] for k in keys}
    return dict(**result, updates=len(timings), micro=plan["micro"])


def analyze(root, chunk):
    plan = load(root/"plan.json")
    require(load(root/"status.json")["state"] == "finished", f"unfinished {root}")
    arms = {arm:training(root/arm, plan) for arm in ("plain","coach")}
    panels = {}
    for folder in sorted(root.glob("TST-*-*")):
        match = re.fullmatch(r"TST-([0-9]+)-([0-9]+)", folder.name)
        if not match or not folder.is_dir():
            continue
        first, n = map(int, match.groups())
        panels[folder.name] = {arm:panel(folder, arm, first, n, chunk)
                               for arm in ("parent","plain","coach")}
    require(panels, f"No TST panels in {root}")
    return dict(training=arms, panels=panels)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--chunk", type=int, default=512, help="Actual run_panel chunk used when producing CSV")
    args = ap.parse_args()
    require(len({p.name for p in args.runs}) == len(args.runs), "duplicate run names")
    print(json.dumps(dict(chunk=args.chunk, minimum=32,
                          runs={p.name:analyze(p,args.chunk) for p in args.runs}), indent=2))
