"""Local-only, dependency-free comparison of voucher panels, matched on seeds."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

NAMES = {"parent":"续训前", "plain":"普通续训", "explore":"商店探索"}
FIELDS = ("won","highest_boss","truncated","shops","eligible","bought","blank","blank_buy",
          "drop","drop_buy","clear21","offered","steps","leaves","leave_cash","leave_jokers")
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read_panel(path, first, n):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows={}
        for r in csv.DictReader(f):
            if r["seed"] in rows: raise ValueError("Duplicate seed")
            v={k:int(r[k]) for k in FIELDS}
            if not (0<=v["highest_boss"]<=8 and v["won"]==int(v["highest_boss"]==8)
                    and v["truncated"] in (0,1) and v["clear21"] in (0,1)
                    and 0<=v["bought"]<=v["eligible"]<=v["offered"]<=v["shops"]<=v["steps"]<=768
                    and 0<=v["blank_buy"]<=v["blank"]<=v["eligible"]
                    and 0<=v["drop_buy"]<=v["drop"]<=v["eligible"]
                    and 0<=v["leaves"]<=v["shops"] and 0<=v["leave_jokers"]<=10*v["leaves"]
                    and v["blank_buy"]+v["drop_buy"]<=v["bought"]):
                raise ValueError(f"Invalid panel row {path}")
            rows[r["seed"]]=v
    if set(rows)!={f"TST{i:05d}" for i in range(first,first+n)}:
        raise ValueError("Wrong seed interval")
    return rows


def delta(ax,bx):
    xs=[a-b for a,b in zip(ax,bx,strict=True)]
    mean=statistics.mean(xs)
    half=1.96*statistics.stdev(xs)/math.sqrt(len(xs))
    return dict(net=sum(xs),mean=mean,lo=mean-half,hi=mean+half,
                ahead=sum(x>0 for x in xs),behind=sum(x<0 for x in xs))


def compare(folder, first, n):
    datasets={k:read_panel(folder/f"{k}.csv",first,n) for k in NAMES}
    keep=sorted(s for s in datasets["parent"] if not any(d[s]["truncated"] for d in datasets.values()))
    if len(keep)<2: raise ValueError("Too few complete pairs")
    data=dict(first=first,n=n,matched=len(keep),arms={},comparisons={})
    arrays={}
    for arm,ds in datasets.items():
        rows=[ds[s] for s in keep]
        m={k:sum(r[k] for r in rows) for k in FIELDS}
        m["truncated"]=sum(r["truncated"] for r in ds.values())
        m["mean"]=statistics.mean(r["highest_boss"] for r in rows)
        m["boss"]=[sum(r["highest_boss"]>=a for r in rows) for a in range(1,9)]
        data["arms"][arm]=m
        arrays[arm]={k:[r[k] for r in rows] for k in ("won","highest_boss","clear21")}
        arrays[arm].update({f"boss{a}":[int(r["highest_boss"]>=a) for r in rows] for a in (1,2,3,4,5)})
    for a,b in (("explore","plain"),("plain","parent"),("explore","parent")):
        data["comparisons"][f"{a}-{b}"]={k:delta(arrays[a][k],arrays[b][k]) for k in arrays[a]}
    return data


def report(folder, first, n):
    data=compare(folder,first,n)
    size=data["matched"]
    lines=["# 蓝牌金注 · 商店探索复测","",
           f"每组使用同一批 {n:,} 个自然开局（TST{first:05d} 至 TST{first+n-1:05d}）。剔除任一组截断的种子后，保留 {size:,} 对。评估不加温度、不强制购物或跳盲。",
           "","| 模型 | 过 2-1 | 过第二层 | 过第三层 | 过第四层 | 过第五层 | 通关 | 最高击败层数均值 | 截断 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,x in data["arms"].items():
        b=x["boss"]
        lines.append(f"| {NAMES[arm]} | {x['clear21']} | {b[1]} | {b[2]}（{b[2]/size:.2%}） | {b[3]} | {b[4]} | {x['won']} | {x['mean']:.3f} | {x['truncated']} |")
    lines+=["","## 兑换券选择","",
            "每格为买入次数 / 可买商店数。同一商店内至少一次能买即计入分母，开包后返回该店不重复计数。统计首个券位，商店组成随策略而变。","","| 模型 | 全部 | 空白券 | 两种降底注券 |","|---|---:|---:|---:|"]
    for arm,x in data["arms"].items():
        lines.append(f"| {NAMES[arm]} | {x['bought']}/{x['eligible']} | {x['blank_buy']}/{x['blank']} | {x['drop_buy']}/{x['drop']} |")
    lines+=["","## 离店状态","","按所有实际离店次数加权，策略不同会改变到达的商店。小丑牌张数只描述持有量。","","| 模型 | 离店次数 | 平均余额 | 平均小丑牌数 |","|---|---:|---:|---:|"]
    for arm,x in data["arms"].items():
        nleave=max(1,x["leaves"])
        lines.append(f"| {NAMES[arm]} | {x['leaves']} | {x['leave_cash']/nleave:.2f} | {x['leave_jokers']/nleave:.2f} |")
    lines+=["","## 同种子配对差异","","前者减后者。近似 95% 区间仅反映测试开局的波动，未校正多重比较。","","| 比较 | 通关净增 | 第三层净增 | 第三层通过率差及区间 | 最高层数平均差及区间 |","|---|---:|---:|---:|---:|"]
    for k,x in data["comparisons"].items():
        a,b=k.split("-")
        v,w=x["boss3"],x["highest_boss"]
        lines.append(f"| {NAMES[a]} − {NAMES[b]} | {x['won']['net']:+} | {v['net']:+} | {v['mean']:+.2%} [{v['lo']:+.2%}, {v['hi']:+.2%}] | {w['mean']:+.3f} [{w['lo']:+.3f}, {w['hi']:+.3f}] |")
    lines+=["","训练阶段仅在首个兑换券位可买且可以离店时调节动作种类和购买目标的采样温度。普通组为 1，探索组为 2.5。原有进度、胜败奖励与合法动作不变。最终目标为击败第八层 Boss。"]
    (folder/"comparison.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    (folder/"comparison_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    return data
