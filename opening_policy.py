"""Fit a one-decision policy on DEV rollouts and score it on paired, untouched TST games.

Only at the first small blind, use a visible tag's conservative estimate of
the advantage of skipping. Neither the PPO weights nor the raw games change.
Uses the standard library and the paired CSVs produced by probe_skip.py.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as stats

from skip_report import TAG_NAMES, pairs_by_tag, read_games


def load_panel(folder, panel):
    path = folder / "summary.json"
    if not path.is_file():
        raise ValueError("Missing panel manifest")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if (cfg.get("panel", "DEV"), cfg["ante"], cfg["blind"]) != (panel, 1, "small"):
        raise ValueError("Wrong panel or decision point")
    if cfg.get("opening_tag") or any(cfg["stats"].get(k) for k in ("guard_fallbacks", "env_fallbacks")):
        raise ValueError("Filtered games or action fallback")
    first, n = cfg["first"], cfg["n"]
    model_hash = cfg["model_sha256"]
    if not model_hash:
        raise ValueError("Missing model digest")
    if first < 0 or n < 1 or first + n > 100000:
        raise ValueError("Invalid range")
    seeds = [f"{panel}{i:05d}" for i in range(first, first+n)]
    rows = read_games(folder)
    excluded = []
    groups = pairs_by_tag(rows, seeds, excluded=excluded)
    if not groups["all"] or len(groups["all"]) + len(excluded) != n:
        raise ValueError("Missing opening tags or no complete games")
    for pair in groups["all"]:
        if (pair["play"]["original"] not in (0, 1)
                or pair["play"]["original"] != pair["skip"]["original"]):
            raise ValueError("The original first action must agree across a pair")
    return groups, dict(panel=panel, first=first, n=n, excluded=len(excluded),
                        model_sha256=model_hash,
                        games_sha256=hashlib.sha256((folder / "games.csv").read_bytes()).hexdigest())


def fit(groups):
    # One-sided normal bounds with a Bonferroni correction over observed tags.
    # This is a development filter. Independent games are the actual test.
    tags = sorted(set(groups) - {"all"})
    if not tags:
        raise ValueError("No tags to fit")
    z = stats.NormalDist().inv_cdf(1 - .05 / len(tags))
    table = {}
    for tag in tags:
        gains = [p["skip"]["highest_boss"] - p["play"]["highest_boss"] for p in groups[tag]]
        n = len(gains)
        avg = stats.mean(gains)
        lower = avg - z * stats.stdev(gains) / math.sqrt(n) if n > 1 else None
        table[tag] = dict(n=n, mean=avg, lower=lower, skip=n >= 64 and lower > 0)
    return table


def select(table, tag, original):
    """The entire decision interface. No seed, hidden game state or outcome."""
    if original not in (0, 1):
        raise ValueError("Expected select_blind or skip_blind")
    return 1 if table.get(tag, {}).get("skip") else original


def score(table, pairs):
    baseline, policy = [], []
    for p in pairs:
        first = p["play"]
        original = first["original"]
        action = select(table, first["tag"], original)
        arms = (p["play"], p["skip"])
        baseline.append(arms[original])
        policy.append(arms[action])
    diffs = [b["highest_boss"] - a["highest_boss"] for a, b in zip(baseline, policy)]
    n = len(diffs)
    half = 1.96 * stats.stdev(diffs) / math.sqrt(n) if n > 1 else None

    def results(rows):
        return dict(opening_skips=sum(r["arm"] == "skip" for r in rows),
                    mean_boss=stats.mean(r["highest_boss"] for r in rows),
                    boss_counts=[sum(r["highest_boss"] >= k for r in rows) for k in range(1, 9)],
                    wins=sum(r["won"] for r in rows))

    return dict(n=n, baseline=results(baseline), policy=results(policy), delta=stats.mean(diffs),
                half95=half, better=sum(d > 0 for d in diffs), worse=sum(d < 0 for d in diffs))


def report(data):
    s, m = data["score"], data["evaluation"]
    lo, hi = s["delta"] - (s["half95"] or 0), s["delta"] + (s["half95"] or 0)
    tags = "、".join(TAG_NAMES.get(t, t) for t in data["tags"]) or "无"
    lines = ["# 蓝牌金注 · 首个小盲的标签决策", "",
             f"开发集选中的跳盲标签为 {tags}。其余开局沿用原策略，之后都交给同一模型。",
             f"独立测试共 {m['n']} 对，整对排除截断 {m['excluded']} 对，有效 {s['n']} 对。", "",
             "| 开局策略 | 首次跳盲 | 过第 1 层 Boss | 过第 3 层 Boss | 过第 5 层 Boss | 通关 | 最高 Boss 均值 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, label in [("baseline", "原策略"), ("policy", "按标签选择")]:
        x = s[key]
        b = x["boss_counts"]
        lines.append(f"| {label} | {x['opening_skips']} | {b[0]} | {b[2]} | {b[4]} | {x['wins']} | {x['mean_boss']:.3f} |")
    lines += ["", f"按标签选择后，进度领先 {s['better']} 对，落后 {s['worse']} 对，"
              f"持平 {s['n']-s['better']-s['worse']} 对。平均差 {s['delta']:+.3f} 层。"]
    if s["half95"] is not None:
        lines.append(f"配对差近似 95% 区间为 [{lo:+.3f}, {hi:+.3f}]。")
    lines.append("按两条真实模拟路线离线计分，未更新主网络。阶段进度不能代替最终通关率。")
    return "\n".join(lines) + "\n"


def checked_report(folder):
    """Recalculate a stored result before displaying it in the one-click report."""
    data = json.loads((folder / "opening_result.json").read_text(encoding="utf-8"))
    groups, meta = load_panel(folder, "TST")
    table = {tag: {"skip": True} for tag in data["tags"]}
    if (data["training"]["panel"] != "DEV" or meta != data["evaluation"]
            or data["training"]["model_sha256"] != meta["model_sha256"]
            or score(table, groups["all"]) != data["score"]):
        raise ValueError("The stored opening comparison does not match the games")
    return report(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit")
    train.add_argument("dev", type=Path)
    train.add_argument("--out", type=Path, required=True)
    test = sub.add_parser("test")
    test.add_argument("policy", type=Path)
    test.add_argument("tst", type=Path)
    args = parser.parse_args()
    if args.command == "fit":
        groups, meta = load_panel(args.dev, "DEV")
        table = fit(groups)
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(dict(training=meta, table=table), f, allow_nan=False, indent=2)
        print(meta["n"] - meta["excluded"], "complete pairs", [t for t in table if table[t]["skip"]])
        return
    saved = json.loads(args.policy.read_text(encoding="utf-8"))
    groups, meta = load_panel(args.tst, "TST")
    training, table = saved["training"], saved["table"]
    if (training["panel"] != "DEV" or training["games_sha256"] == meta["games_sha256"]
            or training["model_sha256"] != meta["model_sha256"]):
        raise ValueError("Training and evaluation panels or models do not match the design")
    data = dict(training=training, evaluation=meta, tags=[t for t in table if table[t]["skip"]],
                score=score(table, groups["all"]))
    with (args.tst / "opening_result.json").open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, indent=2)
    doc = report(data)
    (args.tst / "opening_report.md").write_text(doc, encoding="utf-8")
    print(doc)


if __name__ == "__main__":
    main()
