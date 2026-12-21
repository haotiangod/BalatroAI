"""Recalculate the matched first-ante study locally. Standard library only."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

NAMES = {
    "parent": "共同起点", "plain": "普通续训", "neutral": "同结构无示范续训",
    "start_direct": "投资＋魅力示范后", "direct": "投资＋魅力续训后",
    "start_shop": "再含代金券示范后", "shop": "再含代金券续训后",
    "fixed_invest": "固定跳投资", "fixed_charm": "固定跳魅力", "fixed_coupon": "固定跳代金券",
    "fixed_direct": "固定跳投资＋魅力", "fixed_shop": "固定跳三种标签",
}
SINGLE = {"tag_investment": "fixed_invest", "tag_charm": "fixed_charm", "tag_coupon": "fixed_coupon"}
TAGS = {"tag_investment": "投资", "tag_charm": "魅力", "tag_coupon": "代金券"}
NUMERIC = ("won","truncated","highest_boss","small","big","all_skips")


def read_panels(out):
    games = {}
    shared = None
    for name in NAMES:
        meta = json.loads((out/f"{name}.json").read_text(encoding="utf-8"))
        spec, stats = meta["spec"], meta["stats"]
        path = out/f"{name}.csv"
        if (spec["name"] != name or spec["panel"] != "TST" or spec["n"] <= 0
                or hashlib.sha256(path.read_bytes()).hexdigest() != meta["csv"]
                or stats.get("env_fallbacks") or stats.get("guard_fallbacks")):
            raise ValueError(f"Unverified panel {name}")
        if name.startswith("fixed_"):
            expected = [t for t,k in SINGLE.items() if k == name]
            if not expected:
                expected = list(TAGS)[:2 if name == "fixed_direct" else 3]
            if spec["tags"] != expected or spec["model"] != parent:
                raise ValueError("Unexpected fixed policy")
        elif spec["tags"]:
            raise ValueError("Unexpected external rule on a network")
        if name == "parent":
            parent = spec["model"]
        key = spec["first"], spec["n"], spec["code"]
        if shared is not None and key != shared:
            raise ValueError("Different evaluation settings")
        shared = key
        by_seed = {}
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                seed = r["seed"]
                row = {k:int(r[k]) for k in NUMERIC}
                for b in ("small","big"):
                    p = float(r["p_"+b])
                    if ((row[b] == -1 and p != -1.) or (row[b] != -1 and not 0 <= p <= 1)
                            or (not spec["tags"] and row[b] != -1 and row[b] != int(p>.5))):
                        raise ValueError("Invalid greedy decision or skip probability")
                    row["p_"+b] = p
                if (seed in by_seed or row["truncated"] not in (0,1) or row["won"] not in (0,1)
                        or row["small"] not in (0,1) or row["big"] not in (-1,0,1)
                        or not 0 <= row["highest_boss"] <= 8 or row["won"] != (row["highest_boss"] == 8)):
                    raise ValueError(f"Invalid game {name} {seed}")
                row.update(tag=r["tag"], big_tag=r["big_tag"])
                by_seed[seed] = row
        if set(by_seed) != {f"TST{i:05d}" for i in range(key[0],key[0]+key[1])}:
            raise ValueError("Missing or incorrect test seeds")
        games[name] = by_seed
    return games


def paired_seeds(games):
    seeds = sorted(games["parent"])
    if any(set(g) != set(seeds) for g in games.values()):
        raise ValueError("Seed mismatch")
    for s in seeds:
        if len({(g[s]["tag"], g[s]["big_tag"]) for g in games.values()}) != 1:
            raise ValueError("Unmatched opening")
    keep = [s for s in seeds if not any(g[s]["truncated"] for g in games.values())]
    if not keep:
        raise ValueError("No complete comparisons")
    return keep


def summary(rows):
    n = len(rows)
    return dict(n=n, wins=sum(r["won"] for r in rows),
                small=sum(r["small"] == 1 for r in rows), big=sum(r["big"] == 1 for r in rows),
                double=sum(r["small"] == 1 and r["big"] == 1 for r in rows),
                boss=[sum(r["highest_boss"] >= k for r in rows) for k in range(1,9)],
                mean=statistics.mean(r["highest_boss"] for r in rows))


def delta(a, b, seeds):
    d = [a[s]["highest_boss"]-b[s]["highest_boss"] for s in seeds]
    m = statistics.mean(d)
    half = 1.96*statistics.stdev(d)/math.sqrt(len(d)) if len(d) > 1 else None
    return dict(n=len(d), mean=m, ci=[m-half,m+half] if half is not None else None,
                better=sum(v > 0 for v in d), worse=sum(v < 0 for v in d),
                boss3=sum(int(a[s]["highest_boss"]>=3)-int(b[s]["highest_boss"]>=3) for s in seeds))


def interval(d):
    return "[{:+.3f}, {:+.3f}]".format(*d["ci"]) if d["ci"] else "样本不足"


def affected(parent, seeds, tag, blind):
    # The single-tag intervention cannot affect play before this decision.
    # Exclude the same-tag double from both strata.
    if blind == "small":
        return [s for s in seeds if parent[s]["tag"] == tag and parent[s]["big_tag"] != tag]
    return [s for s in seeds if parent[s]["tag"] != tag and parent[s]["big_tag"] == tag
            and parent[s]["big"] != -1]


def build(games, train):
    keep = paired_seeds(games)
    n, total = len(keep), len(games["parent"])
    stats = {k:summary([g[s] for s in keep]) for k,g in games.items()}
    trunc = {k:sum(r["truncated"] for r in g.values()) for k,g in games.items()}
    lines = ["# 蓝牌金注 · 第一底注投资与免费卡包", "",
             f"使用 {min(games['parent'])} 至 {max(games['parent'])} 的 {total:,} 个新开局。"
             f"任一方案截断即整组剔除，排除 {total-n:,} 个，保留 {n:,} 个共同开局。",
             "贪心选动作，蓝牌金注，全解锁，自动排序与得分预览。只有标为固定跳的方案在测试时覆盖动作。"
             "各策略均不看隐藏商店、未来抽牌或结算结果。", "",
             "## 过关与跳盲", "",
             "| 策略 | 跳小盲 | 跳大盲 | 连跳 | 过一层 | 过三层 | 过四层 | 过五层 | 通关 | 最高 Boss 均值 | 截断 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, label in NAMES.items():
        r = stats[name]
        c = r["boss"]
        lines.append(f"| {label} | {r['small']} | {r['big']} | {r['double']} | {c[0]} | "
                     f"{c[2]}（{c[2]/n:.2%}） | {c[3]} | {c[4]} | {r['wins']} | {r['mean']:.3f} | {trunc[name]} |")
    lines += ["", "跳盲只统计第一底注首次决定挑战或跳过该盲，过层以打败对应 Boss 为准。"
              "通关需过第 8 层。截断列为各方案原始次数。", "",
              "## 同种子配对差异", "", "前者减后者。近似 95% 区间仅反映评估开局的差异。"
              "同一次训练、多个比较，区间未作多重校正。", "",
              "| 比较 | 最高 Boss 平均差 | 近似 95% 区间 | 进度领先 / 落后 | 过三层净增局数 |",
              "|---|---:|---:|---:|---:|"]
    diffs = {}
    for a,b in [("direct","neutral"),("shop","neutral"),("direct","plain"),("shop","plain"),
                ("shop","direct"),("plain","parent"),("neutral","plain"),
                ("direct","start_direct"),("shop","start_shop"),
                ("fixed_direct","parent"),("fixed_shop","parent"),
                ("fixed_invest","parent"),("fixed_charm","parent"),("fixed_coupon","parent")]:
        d = delta(games[a],games[b],keep)
        diffs[a+"-"+b] = d
        lines.append(f"| {NAMES[a]} − {NAMES[b]} | {d['mean']:+.3f} | {interval(d)} | "
                     f"{d['better']} / {d['worse']} | {d['boss3']:+d} |")
    lines += ["", "## 分开看每个标签", "",
              "固定只跳该标签，与共同起点比较。小盲组排除大盲也为该标签的开局。"
              "大盲组限小盲为其他标签且原策略走到大盲的开局，避免把小盲选择改变的到达率算到大盲上。", "",
              "| 标签与位置 | 有效开局 | 过一层（原 / 跳） | 过三层（原 / 跳） | 最高 Boss 平均差 | 近似 95% 区间 |",
              "|---|---:|---:|---:|---:|---:|"]
    cond = {}
    for t,k in SINGLE.items():
        for blind,label in [("small","小盲"),("big","大盲")]:
            ids = affected(games["parent"],keep,t,blind)
            if not ids:
                continue
            if any(games[k][s][blind] != 1 for s in ids):
                raise ValueError("Expected fixed skip did not occur")
            x,y = (summary([g[s] for s in ids]) for g in (games["parent"],games[k]))
            d = delta(games[k],games["parent"],ids)
            cond[t+"-"+blind] = dict(parent=x, rule=y, delta=d)
            lines.append(f"| {TAGS[t]} · {label} | {len(ids)} | {x['boss'][0]} / {y['boss'][0]} | "
                         f"{x['boss'][2]} / {y['boss'][2]} | {d['mean']:+.3f} | {interval(d)} |")
    lines += ["", "## 网络在撤掉示范后的行为", "",
              "分母为走到对应选择的局数。其他标签合并列用于检查是否泛化成见盲就跳。", "",
              "| 策略 | 位置 | 投资 | 魅力 | 代金券 | 其他 |", "|---|---|---:|---:|---:|---:|"]
    behavior, probabilities = {}, {}
    for k in ("parent","plain","neutral","start_direct","direct","start_shop","shop"):
        behavior[k] = {}
        probabilities[k] = {}
        for b,tagkey,bname in (("small","tag","小盲"),("big","big_tag","大盲")):
            counts, skips, sums = Counter(),Counter(),Counter()
            for s in keep:
                r = games[k][s]
                if r[b] < 0:
                    continue
                t = r[tagkey] if r[tagkey] in TAGS else "other"
                counts[t] += 1
                skips[t] += r[b]
                sums[t] += r["p_"+b]
            bstats = {t:[skips[t],counts[t]] for t in (*TAGS,"other")}
            behavior[k][b] = bstats
            probabilities[k][b] = {t:sums[t]/counts[t] if counts[t] else None for t in bstats}
            lines.append("| "+NAMES[k]+" | "+bname+" | "+" | ".join(f"{v} / {c}" for v,c in bstats.values())+" |")
    lines += ["", "## 跳盲倾向", "",
              "仅在已决定挑战或跳盲的局面内，把这两个合法动作归一化，计算网络分给跳盲的平均概率。"
              "贪心测试只选择概率更高的动作。大盲的到达局面可能因小盲决策不同而改变。", "",
              "| 策略 | 位置 | 投资 | 魅力 | 代金券 | 其他 |", "|---|---|---:|---:|---:|---:|"]
    for k, strata in probabilities.items():
        for b, label in (("small", "小盲"), ("big", "大盲")):
            lines.append("| "+NAMES[k]+" | "+label+" | "+" | ".join(
                f"{p:.4%}" if p is not None else "—" for p in strata[b].values())+" |")
    lines += ["", "## 训练记录", "",
              f"共同起点为 6,062,080 步。每组 64 个并行环境，每次更新 8,192 步，共 {train['updates']} 次更新。"
              "学习率、奖励、优化器历史、精度与环境种子序号一致。示范只调整额外分支中与目标标签相应的跳盲输出，"
              "拟合时目标为在跳过与挑战之间给跳过 75% 概率。自玩时权重可继续学习，未强制跳过，未额外奖励跳盲。", "",
              "| 组别 | 总步数 | 自玩结束局数 | 仅两项可选时跳盲 / 机会 | 前期 | 后期 | 暂停秒数 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for k,r in train["arms"].items():
        periods = " | ".join(f"{x} / {y}" for x,y in (r["early"],r["late"]))
        lines.append(f"| {NAMES[k]} | {r['step']:,} | {r['episodes']:,} | {r['skips']:,} / {r['decisions']:,} | {periods} | {r['paused']:.1f} |")
    lines += ["", f"前后期各取 {train['arms']['plain']['window']} 次更新。"]
    lines += ["", "固定规则测试与网络续训分别回答两个问题。前者考察当前模型直接跳过这些盲注的效果，"
              "后者考察学过示范的网络继续自玩后能否走得更远。训练中的二选一统计不计仍能卖牌等其他动作的局面。"]
    data = dict(total=total, n=n, excluded=total-n, trunc=trunc, stats=stats, deltas=diffs,
                by_tag=cond, behavior=behavior, probabilities=probabilities)
    return data, "\n".join(lines)+"\n"


def write_report(out):
    training = json.loads((out/"training.json").read_text(encoding="utf-8"))
    data, doc = build(read_panels(out),training)
    (out/"comparison.json").write_text(json.dumps(data, indent=2, allow_nan=False),encoding="utf-8")
    (out/"comparison_zh.md").write_text(doc,encoding="utf-8")
    return out/"comparison_zh.md"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    print(write_report(ap.parse_args().folder))
