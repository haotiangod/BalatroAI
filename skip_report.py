"""Offline paired reporting. Python standard library only, no GPU or network by default."""

import argparse
from collections import defaultdict
import csv
import http.client
import json
import math
from pathlib import Path
import statistics


TAG_NAMES = {
    "all": "全部", "tag_holo": "全息", "tag_foil": "闪箔", "tag_polychrome": "多彩",
    "tag_investment": "投资", "tag_double": "双倍", "tag_voucher": "优惠券",
    "tag_coupon": "代金券", "tag_rare": "稀有", "tag_uncommon": "罕见",
    "tag_charm": "魅力", "tag_boss": "Boss", "tag_juggle": "杂耍", "tag_d_six": "六面骰",
    "tag_skip": "跳过", "tag_economy": "经济", "tag_negative": "负片",
    "tag_standard": "标准包", "tag_meteor": "天体包", "tag_buffoon": "小丑包",
    "tag_handy": "已出牌奖励", "tag_garbage": "剩余弃牌奖励", "tag_ethereal": "幻灵包",
    "tag_top_up": "补充小丑", "tag_orbital": "轨道",
}


def pairs_by_tag(rows, seeds, *, excluded=None):
    pairs = defaultdict(dict)
    for row in rows:
        pair = pairs[row["seed"]]
        if (row["truncated"] and excluded is None) or row["arm"] in pair:
            raise ValueError("Truncation or duplicate arm")
        pair[row["arm"]] = row
    if set(pairs) != set(seeds):
        raise ValueError("Missing or unexpected seeds")
    groups = defaultdict(list)
    for pair in pairs.values():
        if set(pair) != {"play", "skip"} or pair["play"]["tag"] != pair["skip"]["tag"]:
            raise ValueError("Incomplete pair or different tags")
        if any(r["truncated"] for r in pair.values()):
            excluded.append(pair["play"]["seed"])
            continue
        tag = pair["play"]["tag"]
        if tag:
            groups["all"].append(pair)
            groups[tag].append(pair)
    return groups


def summarize(pairs, ante):
    result = dict(n=len(pairs), natural_skips=sum(p["play"]["original"] == 1 for p in pairs))
    for arm in ("play", "skip"):
        values = [p[arm] for p in pairs]
        result[arm] = dict(wins=sum(v["won"] for v in values),
                           mean_boss=statistics.mean(v["highest_boss"] for v in values),
                           **{f"boss{k}": sum(v["highest_boss"] >= k for v in values)
                              for k in range(ante, min(ante + 3, 9))})
    d = [p["skip"]["highest_boss"] - p["play"]["highest_boss"] for p in pairs]
    result.update(skip_better=sum(x > 0 for x in d), play_better=sum(x < 0 for x in d),
                  mean_diff=float(statistics.mean(d)))
    if len(d) > 1:
        half = 1.96 * statistics.stdev(d) / math.sqrt(len(d))
        result["approx_ci95"] = [float(statistics.mean(d) - half), float(statistics.mean(d) + half)]
    return result


def local_review(facts, choices):
    """Fixed loopback endpoint and fixed installed model. No redirects or cloud fallback."""
    model = "qwen3.5-4b-local:latest"
    body = dict(model=model, stream=False, think=False, keep_alive=0,
                format={"type": "string", "enum": list(choices)},
                options=dict(temperature=0, num_ctx=2048, num_predict=120),
                prompt="同一开局人为指定打和跳，后续由模型自由选择。根据汇总挑一项值得复查的问题。"
                       "只返回对应编号。\n" + json.dumps(choices, ensure_ascii=False) + "\n" + facts)
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=100)
    try:
        conn.request("POST", "/api/generate", json.dumps(body).encode(),
                     {"Content-Type": "application/json"})
        reply = conn.getresponse()
        if reply.status != 200:
            raise ValueError(f"Local Ollama HTTP {reply.status}")
        obj = json.load(reply)
        if obj.get("model") != model or obj.get("done_reason") != "stop" or not obj.get("response"):
            raise ValueError("Local response missing or incomplete")
        key = json.loads(obj["response"])
        if not isinstance(key, str) or key not in choices:
            raise ValueError("Unexpected review choice")
        return choices[key]
    finally:
        conn.close()


def write_report(folder, rows, seeds, ante, blind, *, qwen=False):
    excluded = []
    groups = pairs_by_tag(rows, seeds, excluded=excluded)
    if not groups:
        raise ValueError("No complete comparisons")
    stats = {tag: summarize(ps, ante) for tag, ps in groups.items()}
    overall = stats.pop("all")
    n = overall["n"]
    unseen = len(seeds) - len(excluded) - n
    if ante == 1 and blind == "small" and unseen:
        raise ValueError("Missing opening tag")
    target = min(8, ante + 2)
    title = f"蓝牌金注 · 第 {ante} 底注{'小盲' if blind == 'small' else '大盲'}"
    lines = [f"# {title}", "",
             f"共 {len(seeds)} 对，未到目标 {unseen} 对，截断 {len(excluded)} 对，"
             f"有效 {n} 对。原策略在有效目标中主动跳过 {overall['natural_skips']} 次。",
             f"打过的最高 Boss 层数，跳更远 {overall['skip_better']} 对，"
             f"打更远 {overall['play_better']} 对，"
             f"持平 {n - overall['skip_better'] - overall['play_better']} 对。",
             f"通关局数为打 {overall['play']['wins']}，跳 {overall['skip']['wins']}。",
             "", f"| 标签 | 对数 | 打过第 {ante} 层 Boss（打 / 跳） | "
             f"打过第 {target} 层 Boss（打 / 跳） | 最高 Boss 平均差（跳减打） |",
             "| --- | ---: | ---: | ---: | ---: |"]
    ranked = sorted(stats.items(), key=lambda item: -item[1]["mean_diff"])
    for key, group in [("all", overall), *ranked]:
        a, b = group["play"], group["skip"]
        lines.append(f"| {TAG_NAMES[key]} | {group['n']} | {a[f'boss{ante}']} / {b[f'boss{ante}']} "
                     f"| {a[f'boss{target}']} / {b[f'boss{target}']} | {group['mean_diff']:+.3f} |")
    lines += ["", "每对只在目标位置指定一次打或跳。其余动作由相同策略选择。"
              "任一分支截断即整对剔除。分标签比较供探索，阶段进展不能代替最终通关率。"]
    if "approx_ci95" in overall:
        lo, hi = overall["approx_ci95"]
        lines.append(f"有效配对的最高 Boss 平均差近似 95% 区间为 [{lo:+.3f}, {hi:+.3f}]。")
    if excluded and not unseen:
        # Bound missing outcomes monotonically from the highest boss already beaten up to 8.
        missing = set(excluded)
        lo = hi = sum(p["skip"]["highest_boss"] - p["play"]["highest_boss"] for p in groups["all"])
        for r in rows:
            if r["seed"] in missing:
                value = r["highest_boss"]
                upper = 8 if r["truncated"] else value
                lo += value if r["arm"] == "skip" else -upper
                hi += upper if r["arm"] == "skip" else -value
        lines.append(f"计入截断对后，最高 Boss 平均差的可能范围为 "
                     f"[{lo / len(seeds):+.3f}, {hi / len(seeds):+.3f}]。")
    # Keep optional prose separate from the calculated results. No raw rows or seed IDs.
    report = folder / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if qwen:
        choices = {"A": "换一批开局复测，比较早期过关和最终通关。"}
        if excluded:
            choices["B"] = "回看截断局的最后几步，检查是否出现重复操作。"
        if not overall["natural_skips"]:
            choices["C"] = "检查模型为什么从未主动跳盲，比较不同标签下它给跳盲分配的概率。"
        if len(stats) > 1:
            choices["D"] = "将标签分开复测，检查汇总结果是否掩盖了不同标签的差异。"
        review_path = folder / "qwen-review.txt"
        note = local_review("\n".join(lines[:10]), choices)
        review_path.write_text("本地千问从预设清单选出的复查项\n" + note + "\n", encoding="utf-8")
    return report


def read_games(folder):
    with (folder / "games.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("won", "truncated", "original", "highest_boss"):
            r[k] = int(r[k])
        if r["won"] not in (0, 1) or r["truncated"] not in (0, 1) or not 0 <= r["highest_boss"] <= 8:
            raise ValueError("Invalid outcome")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--show", action="store_true", help="show the local report in this console")
    parser.add_argument("--qwen", action="store_true", help="ask local Ollama after reporting")
    parser.add_argument("--first", type=int, help="legacy panel without summary.json")
    parser.add_argument("--n", type=int, help="legacy panel length")
    args = parser.parse_args()
    if args.folder is None:
        runs = Path(__file__).resolve().parent / "runs"
        panels = [p for p in runs.glob("*/games.csv") if (p.parent / "summary.json").exists()]
        if not panels:
            parser.error("No completed skip evaluation found")
        args.folder = max(panels, key=lambda p: p.stat().st_mtime).parent
    rows = read_games(args.folder)
    path = args.folder / "summary.json"
    if path.exists():
        cfg = json.loads(path.read_text(encoding="utf-8"))
    elif args.first is not None and args.n is not None:
        cfg = dict(first=args.first, n=args.n, ante=1, blind="small")
    else:
        parser.error("Missing summary.json or opening panel --first/--n")
    if cfg.get("opening_tag"):
        seeds = sorted({r["seed"] for r in rows})
        if (len(seeds) != cfg["n"] or seeds[-1] != cfg["last_seed"]
                or any(r["tag"] != cfg["opening_tag"] for r in rows)):
            raise ValueError("Inconsistent filtered panel")
    else:
        panel = cfg.get("panel", "DEV")
        seeds = [f"{panel}{i:05d}" for i in range(cfg["first"], cfg["first"] + cfg["n"])]
    report = write_report(args.folder, rows, seeds, cfg["ante"], cfg["blind"], qwen=args.qwen)
    if args.show:
        if (args.folder / "opening_result.json").is_file():
            from opening_policy import checked_report
            print(checked_report(args.folder))
            print("以下为所有开局都打或都跳的单独对照，未使用标签决策表。\n")
        print(report.read_text(encoding="utf-8"))
        input("按回车关闭窗口")
    else:
        print(report)


if __name__ == "__main__":
    main()
