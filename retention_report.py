"""CPU-only summary of independently re-tested policies and matched replays."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

from human_report import NAMES, NUMERIC, TAGS, delta, interval, summary

ARMS = ("plain","neutral","direct","shop")
GENERATIONS = ("first","second")


def read_panel(out, name):
    meta = json.loads((out/f"{name}.json").read_text(encoding="utf-8"))
    spec = meta["spec"]
    path = out/f"{name}.csv"
    if (spec["name"] != name or hashlib.sha256(path.read_bytes()).hexdigest() != meta["games"]
            or meta["stats"].get("env_fallbacks") or meta["stats"].get("guard_fallbacks")):
        raise ValueError("Invalid retention panel")
    panel = {}
    with path.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["seed"] in panel:
                raise ValueError("Duplicate seed")
            for k in NUMERIC:
                r[k] = int(r[k])
            for k in ("p_small","p_big"):
                r[k] = float(r[k])
            if (r["truncated"] not in (0,1) or r["small"] not in (0,1) or r["big"] not in (-1,0,1)
                    or not 0 <= r["highest_boss"] <= 8 or r["won"] != int(r["highest_boss"]==8)
                    or bool(r["decision_hash"]) != (r["big"]==1)):
                raise ValueError("Unknown outcome")
            panel[r["seed"]] = r
    start=int(spec["first"][3:])
    expected=[f"TST{i:05d}" for i in range(start,start+spec["n"])]
    if sorted(panel) != expected or spec["last"] != expected[-1]:
        raise ValueError("Wrong seed set")
    return panel, meta


def summarize_replays(pairs, original):
    eligible = {s:r for s,r in original.items() if r["big"]==1 and not r["truncated"]}
    if set(eligible) != set(pairs):
        raise ValueError("Missing replay")
    valid, unmatched, truncated = {},0,0
    for s,p in pairs.items():
        if set(p) != {"skip","play"}:
            raise ValueError("Missing arm")
        if any(r["truncated"] for r in p.values()):
            truncated += 1
        elif not all(r["tag"]==eligible[s]["big_tag"] and r["original"]==1 for r in p.values()):
            unmatched += 1
        else:
            valid[s]=p
    a,b = ({s:p[k] for s,p in valid.items()} for k in ("skip","play"))
    stats={}
    for tag in ("all",*sorted({r["tag"] for r in a.values()})):
        ids = [s for s,r in a.items() if tag=="all" or r["tag"]==tag]
        if ids:
            stats[tag]=dict(delta=delta(a,b,ids),
                            boss1=[sum(g[s]["highest_boss"]>=1 for s in ids) for g in (b,a)],
                            boss3=[sum(g[s]["highest_boss"]>=3 for s in ids) for g in (b,a)],
                            wins=[sum(g[s]["won"] for s in ids) for g in (b,a)])
    return dict(raw=len(eligible),unmatched=unmatched,truncated=truncated,stats=stats,
                repeat_changed=sum(r["highest_boss"]!=eligible[s]["highest_boss"] for s,r in a.items()))


def read_replay(out, name, panel, meta):
    eligible = {s for s,r in panel.items() if r["big"]==1 and not r["truncated"]}
    if not eligible:
        if meta["replay"] is not None:
            raise ValueError("Unexpected replay")
        return summarize_replays({},panel)
    path=out/f"{name}_replay.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta["replay"]:
        raise ValueError("Corrupt replay")
    d={s:{} for s in eligible}
    with path.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"] in d[r["seed"]]:
                raise ValueError("Duplicate replay")
            for k in ("original","highest_boss","truncated","won"):
                r[k]=int(r[k])
            d[r["seed"]][r["arm"]]=r
    return summarize_replays(d,panel)


def write_report(out):
    training=json.loads((out/"training.json").read_text(encoding="utf-8"))
    results, replays, ref = {}, {}, None
    for gen in GENERATIONS:
        for arm in ARMS:
            name=f"{gen}_{arm}"
            panel,meta = read_panel(out,name)
            identity=(meta["spec"]["code"],{s:(r["tag"],r["big_tag"]) for s,r in panel.items()})
            if ref is not None and identity!=ref:
                raise ValueError("Different code, seeds or tags")
            ref=identity
            results[name]=panel
            replays[name]=read_replay(out,name,panel,meta)
    all_ids=sorted(ref[1])
    keep=[s for s in all_ids if not any(g[s]["truncated"] for g in results.values())]
    if not keep:
        raise ValueError("No matched seeds")
    n=len(keep)
    labels={gen:f"{training[gen]['plain']['step']/10000:.0f} 万" for gen in GENERATIONS}
    names={f"{gen}_{arm}":labels[gen]+" "+NAMES[arm] for gen in GENERATIONS for arm in ARMS}
    lines=["# 蓝牌金注 · 撤掉示范后继续自玩", "",
           f"两个时间点各四个模型，用同一批 {len(all_ids):,} 个新开局（{all_ids[0]} 至 {all_ids[-1]}）重新测试。"
           f"任一方案截断即剔除该开局，共保留 {n:,} 个。所有动作由网络贪心选择。", "",
           "| 步数与组别 | 跳小盲 | 跳大盲 | 过第一层 | 过第三层 | 过第四层 | 过第五层 | 通关 | 最高 Boss 均值 | 截断 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    info, diff = {}, {}
    for k,label in names.items():
        rows=[results[k][s] for s in keep]
        x=summary(rows)
        x["truncated"]=sum(r["truncated"] for r in results[k].values())
        x["tag_rates"]={}
        for tag in TAGS:
            subset=[r for r in rows if r["big_tag"]==tag and r["big"]>=0]
            x["tag_rates"][tag]=dict(n=len(subset), skips=sum(r["big"] for r in subset),
                prob=statistics.mean(r["p_big"] for r in subset) if subset else None)
        info[k]=x
        c=x["boss"]
        lines.append(f"| {label} | {x['small']} | {x['big']} | {c[0]} | {c[2]}（{c[2]/n:.2%}） | "
                     f"{c[3]} | {c[4]} | {x['wins']} | {x['mean']:.3f} | {x['truncated']} |")
    lines+=["", "## 继续训练的差异", "",
            "前者减后者。最高 Boss 差按开局配对，近似区间只反映评估开局波动，未校正多重比较。", "",
            "| 模型比较 | 平均差 | 近似 95% 区间 | 过第三层净增局数 |","|---|---:|---:|---:|"]
    comparisons=[("second_"+k,"first_"+k) for k in ARMS]
    comparisons+=[(gen+"_"+a,gen+"_"+b) for gen in GENERATIONS for a,b in
                  (("direct","neutral"),("shop","neutral"),("direct","plain"),("shop","plain"),("shop","direct"))]
    for a,b in comparisons:
        d=delta(results[a],results[b],keep)
        diff[a+"-"+b]=d
        lines.append(f"| {names[a]} − {names[b]} | {d['mean']:+.3f} | {interval(d)} | {d['boss3']:+d} |")
    lines+=["", "## 第一底注大盲", "",
            "每格先列实际跳盲次数和机会数，括号内为网络在打或跳之间分给跳盲的平均概率。", "",
            "| 步数与组别 | 投资 | 魅力 | 代金券 |", "|---|---:|---:|---:|"]
    for k,label in names.items():
        cells=[f"{v['skips']}/{v['n']}（{v['prob']:.2%}）" if v["n"] else "—" for v in info[k]["tag_rates"].values()]
        lines+=["| "+label+" | "+" | ".join(cells)+" |"]
    lines+=["", "## 网络主动跳了大盲时，改成打会怎样", "",
            "对每个模型各自主动跳过首层大盲的完整局单独复跑。起始种子相同，选择前的全部可见观测和合法动作与原局按摘要匹配。"
            "两条路线仅在该处指定一次打或跳，之后恢复同一模型自由决策。各模型选择的开局不同，表内只比较同一行。", "",
            "| 模型 | 标签 | 有效对数 | 过一层（打 / 跳） | 过三层（打 / 跳） | 通关（打 / 跳） | 平均差（跳减打） | 近似 95% 区间 |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    notes=[]
    for k,v in replays.items():
        if v["raw"]:
            notes.append(f"- {names[k]} 复跑 {v['raw']} 对，未匹配 {v['unmatched']} 对，截断 {v['truncated']} 对。"
                         f"受批次变化等影响，复跑的跳盲路线有 {v['repeat_changed']} 局最高 Boss 与原局不同。")
        for t,z in v["stats"].items():
            d=z["delta"]
            cells=" | ".join(f"{x} / {y}" for x,y in (z["boss1"],z["boss3"],z["wins"]))
            lines.append(f"| {names[k]} | {TAGS.get(t,'全部' if t=='all' else t)} | {d['n']} | "
                         f"{cells} | {d['mean']:+.3f} | {interval(d)} |")
    lines+=["",*notes,"", "复跑只衡量网络自主选中的局面，不能外推到所有开局。若无自主跳盲，该模型没有可用的复跑对。"]
    data=dict(n=n,total=len(all_ids),stats=info,deltas=diff,replays=replays)
    (out/"comparison.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    target=out/"comparison_zh.md"
    target.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return target


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    print(write_report(ap.parse_args().folder))
