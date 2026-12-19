"""Bounded, read-only diagnostics. No branch can replace the main decision."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import time


def observe(sim, command, lane, rng, *, joker_order=False, forward_score=False,
            predict=None):
    if command[1]==0 and joker_order:
        return sim.ask(dict(probe="joker",command=command,lane=lane,offset=rng.randrange(10**6)))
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


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--joker-order",action="store_true")
    ap.add_argument("--forward-score",action="store_true")
    ap.add_argument("--run",type=Path,help="optional completed local adapter run")
    ap.add_argument("--steps",type=int,default=64,choices=range(1,257),metavar="1..256")
    args=ap.parse_args()
    if not (args.joker_order or args.forward_score):
        print("Both extra diagnostics are off.")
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
        rng=random.Random(1219)
        seeds=[f"XP{i:06d}" for i in range(8)]
        memory=torch.zeros(len(seeds),tr.WIDTH)
        calls=Counter()
        spent=0.
        with tr.simulator(build.EXE,seeds) as sim:
            for step in range(args.steps):
                data=sim.read()
                obs=tr.encode(model,*data,memory)
                commands,_=tr.sample(model,policy,obs,sim.ask,None)
                candidates=[i for i,c in enumerate(commands)
                            if (c[1]==0 and args.joker_order and obs.counts[i,1]>1)
                            or (c[1]==1 and args.forward_score)]
                if candidates and sum(calls.values())<16:
                    i=rng.choice(candidates)
                    def predict(worlds,request):
                        next_obs=tr.encode(model,worlds["dims"],worlds["obs"],obs.ctx[i:i+1].expand(4,-1))
                        return tr.sample(model,policy,next_obs,request,None)[0]
                    before=time.monotonic()
                    result=observe(sim,commands[i],i,rng,joker_order=args.joker_order,
                                   forward_score=args.forward_score,predict=predict)
                    spent+=time.monotonic()-before
                    calls[commands[i][1]]+=1
                    print(json.dumps(dict(step=step,lane=i,diagnostic=result)))
                ends=sim.ask(commands)
                memory=obs.ctx.clone()
                for end in ends:
                    memory[end["lane"]].zero_()
        print(json.dumps(dict(comparisons=calls,probe_s=spent)))


if __name__=="__main__":
    main()
