"""Recheck two complete public-only evaluations before reporting the paired effect."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from walter_eval import ESTIMATE, STRUCTURAL, score


def load_panel(directory, protocol):
    meta = json.loads((directory / "plan.json").read_bytes())
    if (meta["protocol"] != protocol or meta["deck"] != "blue" or meta["stake"] != 8
            or meta["unlocks"] != "full" or meta["filter"] != "vanilla" or not meta["greedy"]):
        raise ValueError("wrong protocol or evaluation settings")
    seeds = [f"{meta['prefix'].upper()}{i:06d}" for i in range(meta["games"])]
    data = (directory / "games.jsonl").read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    stats = score(rows, seeds)
    recorded = json.loads((directory / "result.json").read_bytes())
    if stats["errors"] or not stats.items() <= recorded.items():
        raise ValueError("incomplete or inconsistent evaluation")
    # A bounded policy which loops has not won. Keep all such games in
    # the denominator, and expose the upper bound had they all later won.
    caps = [r for r in rows if r["capped"]]
    if any(r["steps"] != 2048 or r["phase"] == "GameOver" for r in caps):
        raise ValueError("unexpected truncation")
    stats.update(capped_moves=sum(sum(r["actions"][15:21]) for r in caps),
                 upper_if_all_caps_win=(stats["wins"]+len(caps))/stats["n"],
                 seconds=recorded["seconds"], games_sha=sha256(data).hexdigest(),
                 losses_by_ante=dict(sorted(Counter(int(r["ante"]) for r in rows if not r["won"] and not r["capped"]).items())))
    return meta, {r["seed"]: r for r in rows}, stats


def compare(left, right):
    a, x, base = load_panel(left, STRUCTURAL)
    b, y, estimate = load_panel(right, ESTIMATE)
    for key in ("revision", "jackdaw_rev", "source_sha", "adapter_sha", "python_sha",
                "exe_sha", "prefix", "games", "batch"):
        if a[key] != b[key]:
            raise ValueError(f"panels differ in {key}")
    paired = Counter((x[k]["won"], y[k]["won"]) for k in x)
    return dict(structural=base, estimate=estimate, both=paired[True, True],
                structural_only=paired[True, False], estimate_only=paired[False, True],
                neither=paired[False, False], delta_pp=100*(estimate["rate"]-base["rate"]))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: walter_pair.py STRUCTURAL_FOLDER ESTIMATE_FOLDER")
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2))
