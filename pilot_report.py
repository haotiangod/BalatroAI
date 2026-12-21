"""Verify paired pilot artifacts, aggregate raw counts and probe frozen policies."""
import csv
import json
from pathlib import Path

import family_pilot as fp
from night_pace import write

PANELS = ("p1a","p1b","micro","microb","fgobs","replay","clock","clockb","feedback","feedbackb")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def branches(root):
    with (root/"branch_feedback.csv").open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    totals = {k:sum(int(x[k]) for x in rows) for k in
              ("attempted","usable","duplicate","overruns","world_steps","value_rows","unique_value_rows")}
    totals["seconds"] = sum(float(x["branch_s"]) for x in rows)
    totals["budget_s"] = sum(float(x["limit_s"]) for x in rows)
    return totals


def first_moves(path):
    """One decision per lane, both hand and joker movement available."""
    import torch
    from move_probe import inspect, evalkit
    policy = evalkit.load_policy(path,"cpu").eval()
    rows = {}
    for active in (True,False):
        key = "active" if active else "inactive"
        outcomes = []
        for name in ("j_blueprint","j_brainstorm"):
            order=[name,"j_joker"] if active==(name=="j_blueprint") else ["j_joker",name]
            outcomes.append(inspect(policy,order,hand_moves=8,n=16,first_only=True)[0])
        rows[key] = dict(mean_joker_move=sum(x["p_move"] for x in outcomes)/2,
                         greedy_joker_moves=sum(x["types"].get(evalkit.ACTION_NAMES[7],0) for x in outcomes),
                         greedy_hand_moves=sum(x["types"].get(evalkit.ACTION_NAMES[16],0) for x in outcomes))
    return rows


def verify(name):
    base = fp.ENGINE/"runs"/("bg-family-1219-"+name)
    plan, saved = read(base/"plan.json"), read(base/"result.json")
    if plan["parent"]!=fp.night.ARCHIVE_SHA or plan["code"]["on"]!=plan["code"]["off"]:
        raise ValueError("unpaired code or parent")
    report={}
    for arm in ("off","on"):
        root=base/arm
        if any(fp.sha(root/"code"/p)!=s for p,s in plan["code"][arm].items()):
            raise ValueError("frozen code changed")
        stats=fp.summarize(root,plan["initial_adam"],plan["updates"],initial_step=plan["initial_step"])
        if any(stats[k]!=v for k,v in saved[arm].items()):
            raise ValueError("saved report mismatch")
        env=read(root/"config.json")
        stats["switches"]={k:env[k] for k in ("p1_action_family","p1_zero_time_moves",
                            "self_branch_weight","seed","micro_batch")}
        stats["switches"]["history"]=json.loads(env["env_json"]).get("observe_last_tarot_planet",False)
        if plan.get("foreground"):
            session=read(root/"session.json")
            if (session["cpus"]!=plan["cpus"] or session["priority"]!="below"
                    or (root/"gpu.csv").exists() or stats["rest_s"]):
                raise ValueError("foreground settings mismatch")
        if (root/"branch_feedback.csv").exists():
            stats["branch"]=branches(root)
        if name.startswith(("feedback","clock")):
            stats["copy_probe"]=first_moves(root/"checkpoints/final_model.pt")
        report[arm]=stats
    fp.require_match(report["on"]["first"],report["off"]["first"])
    return report


if __name__=="__main__":
    from foreground_pace import share_desktop
    share_desktop()
    import torch
    torch.set_num_threads(1)
    results = {k:verify(k) for k in PANELS}
    target=Path(__file__).resolve().parent/"output/paired-1219.json"
    write(target,results)
    for key,pair in results.items():
        for arm,r in pair.items():
            print(key,arm,r["nonmove"],r["clears"],round(r["update_s"],2),
                  round(r["active_s"],2),r.get("branch",""),r.get("copy_probe",""))
