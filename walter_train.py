"""Local self-play over a read-only Walter policy. Run through walter_night.py."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import torch
from torch.nn import functional as F

from night_pace import Pace, ThermalStop, stamp, stopped, write
from tools import build_walter_train as worker
from walter_feasibility import load_walter
from walter_policy import RunPolicy, WIDTH, encode, sample, combine

ROOT = Path(__file__).resolve().parent
LANES, STEPS = 64, 32
PROTOCOL = worker.PROTOCOL
# Only main-run outcomes and paired, public counterfactuals drive learning.
SETTINGS = dict(version=1,protocol=PROTOCOL,deck="blue",stake=8,unlocks="full",
    preview="public-estimate-v3",inventory="unordered-public-v1",
    shop_swaps="shop/celestial/standard/buffoon/spectral only",
    base="Walter U33550 EMA, frozen",lanes=LANES,rollout=STEPS,
    optimizer="AdamW",lr=0.00012,gae=.98,epochs=2,ppo_clip=.12,
    branch_weight=.1,branch_fraction=.05,branch_worlds=4,branch_depth=1,
    branch_max=8,seed=122009,objective="P(win by 2048 actions)",gamma=1.,
    moving_action_limit=None,teacher=False,auto_order=False,fallback=False)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def checked_build():
    build = json.loads((worker.BUILD/"build.json").read_bytes())
    exe = worker.BUILD/worker.EXE
    expected = dict(worker.pinned.metadata(worker.sources()),protocol=PROTOCOL,
                    status="built",exe_sha=fingerprint(exe))
    if not expected.items() <= build.items():
        raise ValueError("training worker mismatch, rebuild and verify")
    return exe, expected


def config(root, deadline, build, prefix, expected):
    cfg = dict(SETTINGS, directory=str(root), deadline=deadline, build=build, prefix=prefix,
               source={p: fingerprint(ROOT/p) for p in (
                   "walter_policy.py","walter_draw.py","walter_train.py","walter_eval.py",
                   "walter_feasibility.py","night_pace.py")})
    if expected is not None and expected != cfg:
        raise ValueError("run identity, configuration, frozen base or source changed")
    return cfg


class Pipe:
    def __init__(self, proc):
        self.proc = proc

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"worker stopped unexpectedly {self.proc.poll()}")
        value = json.loads(line)
        if isinstance(value,dict) and "error" in value:
            raise ValueError("worker rejected a batch: "+str(value["error"]))
        return value

    def ask(self, payload):
        self.proc.stdin.write(json.dumps(payload, separators=(",",":"), allow_nan=False).encode()+b"\n")
        self.proc.stdin.flush()
        return self.read()


@contextmanager
def simulator(exe, seeds):
    flags = getattr(subprocess,"CREATE_NO_WINDOW",0) | getattr(subprocess,"BELOW_NORMAL_PRIORITY_CLASS",0)
    with subprocess.Popen([str(exe),PROTOCOL,*seeds],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          creationflags=flags) as proc:
        try:
            sim = Pipe(proc)
            if sim.read()!=PROTOCOL:
                raise ValueError("wrong observation protocol")
            yield sim
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=3)


def outcomes(values, terminals, wins, bootstrap, lam):
    """Undiscounted binary run objective. Reset lanes never bootstrap from the new game."""
    future, trace = bootstrap, torch.zeros_like(bootstrap)
    rows = []
    for v, end, won in reversed(list(zip(values,terminals,wins,strict=True))):
        trace = torch.where(end,won, future+lam*trace)-v
        rows.append(trace)
        future = v
    return torch.stack(rows[::-1])


def paired_value(q):
    if q.shape != (8,) or not torch.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError("expected two sets of four valid probability estimates")
    return (q[:4]-q[4:]).mean().item()


@torch.no_grad()
def compare_branch(sim, model, policy, obs, i, cmd, branch_rng, seed):
    row = obs.lane(i)
    other, _ = sample(model,policy,row,sim.ask,branch_rng,lane=i)
    if other[0] == cmd:
        return "duplicate", 0.
    reply = sim.ask(dict(branch=i,seed=seed,actions=[cmd,other[0]]))
    if "skip" in reply:
        return "unsupported", 0.
    if len(reply["done"])!=8 or len(reply["obs"])!=8:
        raise ValueError("incomplete branch")
    vals = torch.zeros(8,device=obs.ctx.device)
    live = []
    for j,end in enumerate(reply["done"]):
        if end is None:
            live.append(j)
        else:
            if end["error"]:
                raise ValueError("branch engine error")
            vals[j]=float(end["won"])
    if live:
        z=encode(model,reply["dims"],[reply["obs"][j] for j in live],row.ctx.expand(len(live),-1))
        vals[live]=policy.read(z.ctx,z.draws,z.cards,z.pw)[1]
    return "compared", paired_value(vals)


def optimize(policy, optimizer, samples, advantage, feedback, gap):
    val = torch.stack([s.value for s in samples])
    returns = (val+advantage).clamp(0.,1.)
    adv = advantage+SETTINGS["branch_weight"]*feedback
    adv = (adv-adv.mean())/adv.std(unbiased=False).clamp_min(.025)
    metrics = Counter()
    size = 8
    if len(samples) % size:
        raise ValueError("rollout is not divisible by the replay microbatch")
    samples = [combine(samples[i:i+size]) for i in range(0,len(samples),size)]
    adv, returns = adv.reshape(len(samples),-1), returns.reshape(len(samples),-1)
    for epoch in range(SETTINGS["epochs"]):
        optimizer.zero_grad(set_to_none=True)
        for k,s in enumerate(samples):
            lp, prob = s.score(policy)
            diff = lp-s.old
            if not epoch and (diff.abs().max().item()>2e-4 or (prob-s.value).abs().max().item()>1e-5):
                raise ValueError("log-probability or value drift before PPO")
            ratio = diff.exp()
            eps = SETTINGS["ppo_clip"]
            pg = -torch.minimum(ratio*adv[k],ratio.clamp(1.-eps,1.+eps)*adv[k]).mean()
            # Soft targets are lambda-returns, not claims of a calibrated forecast.
            vf = F.mse_loss(prob,returns[k])
            kl = (ratio-1.-diff).mean()
            loss = pg+vf+.02*kl
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            (loss/len(samples)).backward()
            metrics.update(pg=pg.item(),vf=vf.item(),kl=kl.item())
            gap("learn")
        norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),.5,error_if_nonfinite=True)
        optimizer.step()
        gap("learn")
    if not torch.isfinite(torch.cat([p.detach().flatten() for p in policy.parameters()])).all():
        raise FloatingPointError("nonfinite adapter parameters")
    return {**{k:v/(len(samples)*SETTINGS["epochs"]) for k,v in metrics.items()},
            "grad_norm":float(norm),"adv_sd":advantage.std(unbiased=False).item()}


def record_terminal(ends, seeds, start, prefix, stats):
    finished = set()
    for r in ends:
        i = r["lane"]
        if (not 0<=i<len(seeds) or i in finished or seeds[i]!=r["seed"]
            or r["next_seed"]!=f"{prefix}{start:06d}" or r["error"]
            or sum(r["actions"])!=r["steps"] or len(r["actions"])!=N_ACTIONS):
            raise ValueError("terminal, seed or action history mismatch")
        won = r["won"]
        if won != (r["raw_won"] and r["phase"]!="GameOver") or (
            won and (r["ante"]!=9 or r["capped"])) or (
            not won and not r["capped"] and r["phase"]!="GameOver") or (
            r["capped"] and r["steps"]!=2048):
            raise ValueError("invalid game outcome")
        stats.update(games=1, wins=int(won), capped=int(r["capped"]),
                     ante_sum=r["ante"],cashouts=r["cashouts"])
        seeds[i]=r["next_seed"]
        start+=1
        finished.add(i)
    return start


N_ACTIONS = 23


def checkpoint(root,cfg,policy,optimizer,state,generator,branch_rng,snapshot):
    path = root/"checkpoints"
    path.mkdir(exist_ok=True)
    data = dict(config=cfg, adapter=policy.state_dict(), optimizer=optimizer.state_dict(),
                state=state, generator=generator.get_state(), branch_rng=branch_rng.get_state())
    tmp = path/"pending.pt"
    torch.save(data,tmp)
    tmp.replace(path/"latest.pt")
    if snapshot:
        # Never export upstream weights or the optimizer in standalone snapshots.
        dest = path/f"adapter-{state['update']:06d}.pt"
        torch.save(dict(adapter=data["adapter"],config=cfg,update=state["update"]),tmp)
        tmp.replace(dest)


def restore(root,cfg,policy,optimizer,generator,branch_rng):
    ck = torch.load(root/"checkpoints/latest.pt",map_location="cpu",weights_only=True)
    if ck.get("config")!=cfg:
        raise ValueError("checkpoint is not from this Walter run")
    policy.load_state_dict(ck["adapter"],strict=True)
    optimizer.load_state_dict(ck["optimizer"])
    state=ck["state"]
    generator.set_state(ck["generator"])
    branch_rng.set_state(ck["branch_rng"])
    if state["next_seed"]<LANES or state["update"]<0 or not all(
        torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError("bad training checkpoint")
    return state


def training(root, cfg, exe, net, pace, resume):
    device = next(net.parameters()).device
    prefix = cfg["prefix"]
    torch.manual_seed(cfg["seed"])
    policy = RunPolicy().to(device)
    optimizer = torch.optim.AdamW(policy.parameters(),lr=cfg["lr"],eps=1e-6,weight_decay=.001)
    gen = torch.Generator(device=device).manual_seed(cfg["seed"]+1)
    branch_gen = torch.Generator(device=device).manual_seed(cfg["seed"]+2)
    state = dict(update=0,next_seed=0,total={},branch_seconds=0.,last_hour=0,interrupts=0)
    if resume:
        state=restore(root,cfg,policy,optimizer,gen,branch_gen)
        # No private game saves. Resume a new batch from fresh seeds.
        state["interrupts"]+=1
    start = state["next_seed"]
    seeds = [f"{prefix}{n:06d}" for n in range(start,start+LANES)]
    state["next_seed"]+=LANES

    def gap(phase):
        if (root/"STOP").exists() or stopped(root) or time.time()>=cfg["deadline"]:
            raise SystemExit(0)
        pace.gap(phase)

    def save(snapshot=False):
        checkpoint(root,cfg,policy,optimizer,state,gen,branch_gen,snapshot)

    # Reserve fresh seeds durably. Do not checkpoint partial optimizer steps.
    save()
    memory=torch.zeros(LANES,WIDTH,device=device)
    with simulator(exe,seeds) as sim:
        data = sim.read()
        while True:
            begin=time.monotonic()
            pace.reset_gaps()
            samples=[]
            end=torch.zeros(STEPS,LANES,dtype=torch.bool)
            wins=torch.zeros(STEPS,LANES)
            feedback=torch.zeros(STEPS,LANES)
            count, actions = Counter(), Counter()
            budget=state["branch_seconds"]
            branch_s=0.
            rng=random.Random(f"{cfg['seed']}/{state['update']}")
            slots=set(rng.sample(range(STEPS),cfg["branch_max"]))
            for t in range(STEPS):
                gap("play")
                obs=encode(net,*data,memory)
                commands,s=sample(net,policy,obs,sim.ask,gen)
                samples.append(s)
                actions.update(c[1] for c in commands)
                count.update(rows=LANES,draw_rows=sum(x[7]["why"] is None for x in data[1]),
                             masked=int(obs.hidden.sum()),preview_rows=sum(
                                 c[1]==0 and not x[6] for c,x in zip(commands,data[1],strict=True)))
                if t in slots and branch_s < budget:
                    valid=[j for j,x in enumerate(data[1]) if x[7]["why"] is None]
                    if valid:
                        tick=time.monotonic()
                        i=rng.choice(valid)
                        why,delta=compare_branch(sim,net,policy,obs,i,commands[i],branch_gen,rng.getrandbits(56))
                        branch_s+=time.monotonic()-tick
                        count[why]+=1
                        if why=="compared":
                            count["world_steps"]+=8
                            if branch_s<=budget:
                                feedback[t,i]=delta
                                count["usable"]+=1
                            else:
                                count["overrun"]+=1
                ends=sim.ask(commands)
                state["next_seed"]=record_terminal(ends,seeds,state["next_seed"],prefix,count)
                memory=obs.ctx.clone()
                for r in ends:
                    i=r["lane"]
                    end[t,i]=True
                    wins[t,i]=float(r["won"])
                    memory[i].zero_()
                data=sim.read()
            gap("play")
            with torch.no_grad():
                final=encode(net,*data,memory)
                boot=policy.read(final.ctx,final.draws,final.cards,final.pw)[1]
                adv=outcomes(torch.stack([s.value for s in samples]),end.to(device),wins.to(device),
                             boot,cfg["gae"])
            training_metrics=optimize(policy,optimizer,samples,adv,feedback.to(device),gap)
            elapsed=time.monotonic()-begin
            active=max(0.,elapsed-pace.gap_rest)
            count.update(reorders=sum(actions[i] for i in range(15,21)),
                         branch_abs=feedback.abs().sum().item())
            state["branch_seconds"]=max(0.,active-branch_s)*cfg["branch_fraction"]
            state["update"]+=1
            total=Counter(state["total"])
            total.update(count)
            state["total"]=dict(total)
            hour=int((time.time()-pace.start)//3600)
            snapshot=hour>state["last_hour"] or state["update"]==1
            state["last_hour"]=hour
            save(snapshot)
            line=dict(time=stamp(time.time()),update=state["update"],total=state["total"],batch=dict(count),
                      seconds=round(elapsed,3),active_s=round(active,3),branch_seconds=round(branch_s,4),
                      branch_budget=round(budget,4),training=training_metrics,
                      actions=[actions[i] for i in range(N_ACTIONS)],peak_mib=torch.cuda.max_memory_allocated()//2**20,
                      next_seed=state["next_seed"],interrupts=state["interrupts"])
            with (root/"progress.jsonl").open("a",encoding="utf8") as log:
                print(json.dumps(line,allow_nan=False),file=log,flush=True)
            write(root/"progress.json",line)
            print(f"{line['time']} update={state['update']} rows={total['rows']} "
                  f"games={total['games']} wins={total['wins']} caps={total['capped']} "
                  f"compared={total['usable']} time={elapsed:.2f}s",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir",required=True,type=Path)
    ap.add_argument("--deadline",required=True,type=float)
    ap.add_argument("--resume",action="store_true")
    args=ap.parse_args()
    root=args.run_dir.resolve()
    session=json.loads((root/"session.json").read_bytes())
    if (session["kind"]!="walter-night-v1" or session["run_dir"]!=str(root)
            or args.deadline!=session["deadline"] or not 0<args.deadline-time.time()<=28800
            or args.deadline!=session["start"]+session["seconds"] or not 45<=session["seconds"]<=28800
            or int(os.environ["NIGHT_SECONDS"])!=session["seconds"] or stopped(root)
            or (root/"STOP").exists() or args.resume!=(root/"checkpoints/latest.pt").is_file()):
        raise SystemExit("start via the Walter supervisor with the same local run directory")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pace=Pace(root,print)
    exe,manifest=checked_build()
    prefix="WN" if session["seconds"]==28800 else "WS"
    path=root/"config.json"
    saved=json.loads(path.read_bytes()) if path.exists() else None
    if args.resume and not saved:
        raise ValueError("missing run configuration")
    cfg=config(root,args.deadline,manifest,prefix,saved)
    if saved is None:
        write(path,cfg)
    net,_=load_walter()
    net.requires_grad_(False).eval().to("cuda")
    print(f"{stamp(time.time())} {PROTOCOL} {prefix} {LANES} lanes, "
          f"adapter only, scheduled end {stamp(args.deadline)}",flush=True)
    training(root,cfg,exe,net,pace,args.resume)


if __name__=="__main__":
    try:
        main()
    except ThermalStop:
        raise
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(75)
