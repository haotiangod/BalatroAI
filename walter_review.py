"""Read the current run without a GPU. Optional paired, search-free holdout after exit."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time


def read(root, name):
    return json.loads((root/name).read_bytes())


def progress(root):
    status=read(root,"status.json")
    data=read(root,"progress.json") if (root/"progress.json").exists() else {}
    total=data.get("total",{})
    return dict(state=status["state"],reason=status["reason"],end_local=status["end_local"],
                updated=status["updated"],heartbeat_age_s=round(time.time()-(root/"status.json").stat().st_mtime),
                attempts=status["attempts"],latest=status["latest"],update=data.get("update",0),
                last_update=data.get("time"),train_only=total,
                nonmove=total.get("rows",0)-total.get("reorders",0),
                resources=status["resources"])


def pair(a,b):
    def panel(rows):
        out={r["seed"]:r for r in rows}
        if not rows or len(rows)!=len(out) or any(r["error"] for r in rows):
            raise ValueError("need complete unique games")
        return out
    x,y=panel(a),panel(b)
    if x.keys()!=y.keys():
        raise ValueError("unmatched panels")
    count=Counter((x[k]["won"],y[k]["won"]) for k in x)
    only_new,only_base=count[False,True],count[True,False]
    return dict(n=len(x),both=count[True,True],neither=count[False,False],adapter_only=only_new,
                base_only=only_base,delta_pp=100*(only_new-only_base)/len(x))


def evaluate(root, games):
    if not 1<=games<=10000:
        raise ValueError("choose between 1 and 10000 games per arm")
    if not (root/"exit.json").exists() or read(root,"exit.json")["state"] not in {"finished","deadline","stopped"}:
        raise ValueError("evaluate only after a clean exit")
    import foreground_pace
    foreground_pace.share_desktop()
    import torch
    import walter_train as tr
    from walter_eval import score

    torch.set_num_threads(1)
    exe, manifest=tr.checked_build()
    cfg=read(root,"config.json")
    tr.config(root,cfg["deadline"],manifest,cfg["prefix"],cfg)
    ck=root/"checkpoints/latest.pt"
    saved=torch.load(ck,map_location="cpu",weights_only=True)
    if saved["config"]!=cfg or saved["state"]["update"]<1:
        raise ValueError("missing trained adapter for this run")
    net,_=tr.load_walter()
    net.eval().requires_grad_(False)
    policy=tr.RunPolicy().eval()
    prefix="WH"
    keys=[f"{prefix}{i:06d}" for i in range(games)]
    report=dict(prefix=prefix,update=saved["state"]["update"],search=False,greedy=True,
                source=manifest["source_sha"],checkpoint=tr.fingerprint(ck))
    rows={}
    n=min(tr.LANES,games)
    with torch.no_grad():
        for name in ("base","adapter"):
            if name=="adapter":
                policy.load_state_dict(saved["adapter"],strict=True)
            start=time.monotonic()
            seeds=keys[:n]
            cursor=n
            seen=set()
            memory=torch.zeros(n,tr.WIDTH)
            accepted=[]
            with tr.simulator(exe,seeds) as sim:
                while len(accepted)<games:
                    obs=tr.encode(net,*sim.read(),memory)
                    cmds,_=tr.sample(net,policy,obs,sim.ask,None)
                    ends=sim.ask(cmds)
                    cursor=tr.record_terminal(ends,seeds,cursor,prefix,Counter())
                    memory=obs.ctx.clone()
                    for end in ends:
                        memory[end["lane"]].zero_()
                        if int(end["seed"][2:])<games:
                            if end["seed"] in seen:
                                raise ValueError("duplicate completed run")
                            accepted.append(end)
                            seen.add(end["seed"])
            rows[name]=accepted
            report[name]=dict(**score(accepted,keys),seconds=time.monotonic()-start)
    report["paired"]=pair(rows["base"],rows["adapter"])
    dest=root/f"holdout-{report['update']}-{games}.json"
    with dest.open("x",encoding="utf8") as out:
        json.dump(report,out,indent=2)
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("--paired-games",type=int,default=None)
    args=ap.parse_args()
    root=args.run.resolve()
    result=progress(root) if args.paired_games is None else evaluate(root,args.paired_games)
    print(json.dumps(result,indent=2,ensure_ascii=False))
