"""Bounded, read-only diagnostics. No branch can replace the main decision."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import time


def observe(sim, command, lane, rng, *, joker_order=False, played_order=False,
            held_order=False, order_budget=120, details=False, forward_score=False,
            predict=None):
    axes = [joker_order, played_order, held_order]
    if command[1]==0 and any(axes):
        if type(order_budget) is not int or not 2 <= order_budget <= 720:
            raise ValueError("order budget must be 2..720 including current")
        return sim.ask(dict(probe="order", command=command, lane=lane, axes=axes,
                            budget=order_budget, seed=rng.getrandbits(56), details=details))
    if command[1]!=1 or not forward_score:
        return None
    if predict is None:
        raise ValueError("need the same policy for the next decision")
    worlds=sim.ask(dict(probe="refill",command=command,lane=lane,seed=rng.getrandbits(56)))
    if "skip" in worlds:
        return worlds
    commands=predict(worlds,lambda rows:sim.ask(dict(probe="pointers",rows=rows)))
    values=sim.ask(dict(probe="score",commands=commands))
    if len(values)!=4 or len(commands)!=4:
        raise ValueError("incomplete set of sampled worlds")
    played=[x for x in values if x is not None]
    if any((c[1]==0)!=(x is not None) for c,x in zip(commands,values,strict=True)):
        return dict(skip="a simulated play had no valid public score")
    # Non-plays earn zero immediate points, but remain in the denominator.
    return dict(worlds=4,plays=len(played),points_per_next_decision=sum(played)/4,
                points_if_play=sum(played)/len(played) if played else None)


def order_cases(sim, tr, model, policy, torch):
    """Keep the engine report out of the policy and follow its own moves only."""
    histories = {}
    memory = None
    for step in range(9):
        panel = sim.read()
        info = panel["info"]
        if memory is None:
            memory = torch.zeros(len(info), tr.WIDTH)
        if len(info) != len(memory):
            raise ValueError("misaligned order cases")
        if step == 8:
            for item in info:
                histories[item["case"]]["end"] = dict(cap=True, fixed=item["low"]["total"])
            break
        obs = tr.encode(model, panel["dims"], panel["obs"], memory)
        commands, _ = tr.sample(model, policy, obs, sim.ask, None)
        scores = sim.ask(commands)
        live = []
        for i, (item, cmd, score) in enumerate(zip(info, commands, scores, strict=True)):
            name = item["case"]
            if step == 0:
                histories[name] = dict(**item, moves=[])
            row = histories[name]
            fixed = item["low"]["total"]
            if 15 <= cmd[1] <= 20:
                row["moves"].append(dict(action=cmd[1:], fixed=fixed))
                live.append(i)
            else:
                row["end"] = dict(action=cmd[1:], fixed=fixed, policy_play=score)
        if not live:
            break
        memory = obs.ctx[live].clone()
    return list(histories.values())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--joker-order",action="store_true")
    ap.add_argument("--played-order",action="store_true",help="vary the order of the same played cards")
    ap.add_argument("--held-order",action="store_true",help="vary the order of cards left in hand")
    ap.add_argument("--order-budget",type=int,default=120,choices=range(2,721),metavar="2..720",
                    help="total layouts per play, including the current layout, shared across axes")
    ap.add_argument("--details",action="store_true",help="include each tested alternate layout and score")
    ap.add_argument("--forward-score",action="store_true")
    ap.add_argument("--order-cases",action="store_true",
                    help="paired synthetic hands, observe up to eight model-selected moves")
    ap.add_argument("--run",type=Path,help="optional completed local adapter run")
    ap.add_argument("--steps",type=int,default=64,choices=range(1,257),metavar="1..256")
    args=ap.parse_args()
    enabled = args.joker_order or args.played_order or args.held_order or args.forward_score
    if args.order_cases and enabled:
        ap.error("run paired order cases separately from sampled game diagnostics")
    if not (enabled or args.order_cases):
        print("All extra diagnostics are off.")
        return
    import foreground_pace
    foreground_pace.share_desktop()
    import torch
    import walter_train as tr
    from tools import build_walter_probe as build
    from walter_night import exclusive
    with exclusive(),torch.no_grad():
        torch.set_num_threads(1)
        manifest=json.loads((build.OUT/"manifest.json").read_bytes())
        if manifest!=dict(exe=sha256(build.EXE.read_bytes()).hexdigest(),
                          source=sha256(build.compose()).hexdigest()):
            raise ValueError("rebuild and test the probe first")
        model,_=tr.load_walter()
        model.eval()
        policy=tr.RunPolicy().eval()
        if args.run:
            root=args.run.resolve()
            saved=torch.load(root/"checkpoints/latest.pt",map_location="cpu",weights_only=True)
            config=json.loads((root/"config.json").read_bytes())
            if not (root/"exit.json").exists() or saved["config"]!=config:
                raise ValueError("use a matching completed run")
            tr.config(root,config["deadline"],tr.checked_build()[1],config["prefix"],config)
            policy.load_state_dict(saved["adapter"],strict=True)
        if args.order_cases:
            with tr.simulator(build.EXE, ["order-cases"]) as sim:
                for row in order_cases(sim, tr, model, policy, torch):
                    print(json.dumps(row))
            return
        rng=random.Random(1219)
        seeds=[f"XP{i:06d}" for i in range(8)]
        memory=torch.zeros(len(seeds),tr.WIDTH)
        calls=Counter()
        totals=Counter()
        spent=0.
        with tr.simulator(build.EXE,seeds) as sim:
            for step in range(args.steps):
                data=sim.read()
                obs=tr.encode(model,*data,memory)
                commands,_=tr.sample(model,policy,obs,sim.ask,None)
                candidates=[]
                for i,c in enumerate(commands):
                    played=len(c)-3
                    if c[1]==0 and (
                        (args.joker_order and obs.counts[i,1]>1)
                        or (args.played_order and played>1)
                        or (args.held_order and obs.counts[i,0]-played>1)
                    ) or (c[1]==1 and args.forward_score):
                        candidates.append(i)
                if candidates and sum(calls.values())<16:
                    i=rng.choice(candidates)
                    def predict(worlds,request):
                        next_obs=tr.encode(model,worlds["dims"],worlds["obs"],obs.ctx[i:i+1].expand(4,-1))
                        return tr.sample(model,policy,next_obs,request,None)[0]
                    before=time.monotonic()
                    result=observe(sim,commands[i],i,rng,joker_order=args.joker_order,
                                   played_order=args.played_order,held_order=args.held_order,
                                   order_budget=args.order_budget,details=args.details,
                                   forward_score=args.forward_score,predict=predict)
                    spent+=time.monotonic()-before
                    calls[commands[i][1]]+=1
                    if "tested" in result:
                        local=max([result["current"]]+[r[2] for r in result["adjacent"]])
                        totals.update(positions=1, complete=int(result["complete"]),
                                      tested=result["tested"], simulations=result["simulations"],
                                      trace_replays=result["trace_replays"],
                                      improved=int(result["better"]>0))
                        if args.joker_order and not (args.played_order or args.held_order):
                            if len(result["adjacent"])==int(obs.counts[i,1])-1:
                                totals.update(all_neighbors=1,
                                              beyond_neighbors=int(result["max_observed"]>local))
                    print(json.dumps(dict(step=step,lane=i,diagnostic=result)))
                ends=sim.ask(commands)
                memory=obs.ctx.clone()
                for end in ends:
                    memory[end["lane"]].zero_()
        print(json.dumps(dict(comparisons=calls,orders=totals,probe_s=spent)))


if __name__=="__main__":
    main()
