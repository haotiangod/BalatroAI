"""Frozen Walter v4, public observations only, in the pinned Jackdaw simulator."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import time

from foreground_pace import share_desktop

STRUCTURAL = "public-structural-v3"
ESTIMATE = "public-estimate-v3"


def check_inputs(g, extra):
    if any(v.count_nonzero() for v in (g[:,159:211],g[:,230:232],extra[:,4:37],extra[:,49:101])):
        raise ValueError("unexpected private pile input")


def check_previews(previews, protocol, hidden, types):
    if protocol not in (STRUCTURAL, ESTIMATE):
        raise ValueError("unknown protocol")
    scores = previews[..., :8]
    if not previews.isfinite().all() or (
        scores if protocol == STRUCTURAL else scores[hidden | (types != 0)]
    ).count_nonzero():
        raise ValueError("unexpected simulator preview")


def score(rows, seeds):
    if not seeds or sorted(r["seed"] for r in rows) != sorted(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("missing or duplicate games")
    for r in rows:
        if len(r["actions"]) != 23 or sum(r["actions"]) != r["steps"]:
            raise ValueError("inconsistent action totals")
        if r["won"] != (r["raw_won"] and r["phase"] != "GameOver" and not r["error"]):
            raise ValueError("inconsistent final phase")
        if r["won"] and (r["ante"] != 9 or r["capped"]):
            raise ValueError("unexpected victory")
        if not (r["error"] or r["capped"] or r["won"] or r["phase"] == "GameOver"):
            raise ValueError("unterminated game")
    n = len(rows)
    wins = sum(r["won"] for r in rows)
    p, z = wins/n, 1.96
    center = (p + z*z/(2*n))/(1+z*z/n)
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return dict(n=n, wins=wins, rate=p, wilson95=[max(0.,center-radius), min(1.,center+radius)],
                game_over=sum(r["phase"]=="GameOver" for r in rows),
                errors=sum(bool(r["error"]) for r in rows), capped=sum(r["capped"] for r in rows),
                last_boss_loss=sum(r["phase"]=="GameOver" and r["raw_won"] for r in rows),
                steps=sum(r["steps"] for r in rows),
                masked_steps=sum(r["masked_steps"] for r in rows),
                masked_games=sum(r["masked_steps"]>0 for r in rows),
                actions=[sum(col) for col in zip(*(r["actions"] for r in rows),strict=True)])


def play(exe, model, seeds, protocol):
    import torch
    def read():
        line=proc.stdout.readline()
        if not line:
            raise RuntimeError("simulator ended before all lanes completed")
        return json.loads(line)
    def request(payload):
        proc.stdin.write(json.dumps(payload).encode()+b"\n")
        proc.stdin.flush()
        return read()
    def greedy(logits, valid):
        picks=logits.argmax(1)
        if not valid.gather(1,picks[:,None]).all() or not torch.isfinite(logits.max(1).values).all():
            raise RuntimeError("invalid model choice")
        return picks
    memory=torch.zeros(len(seeds),model.d_model)
    remaining=list(seeds)
    results=[]
    with subprocess.Popen([str(exe),protocol,*seeds],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS) as proc:
        if read()!=protocol:
            raise ValueError("wrong simulator observation protocol")
        while remaining:
            widths,rows=read()
            n,h,e=len(rows),widths[0],sum(widths)
            if n!=len(remaining):
                raise ValueError("lost a lane")
            d,extra,cnt,tm,em,econ,hidden=[torch.tensor(x,dtype=t) for x,t in zip(zip(*rows),
                [torch.float32,torch.float32,torch.long,torch.bool,torch.bool,torch.float32,torch.bool],strict=True)]
            g,*parts=d.split([235]+[w*f for w,f in zip(widths,[15,19,7,9,15],strict=True)],1)
            check_inputs(g,extra)
            groups=[v.reshape(n,w,-1) for v,w in zip(parts,widths,strict=True)]
            ctx,ent,_,_=model.encode_state(g,*groups,cnt,stake_ids=torch.full((n,),8,dtype=torch.int32),
                                            extra_global=extra,prev_ctx=memory)
            typ=greedy(model.score_type(ctx,tm),tm)
            mask=em.view(n,23,e)[torch.arange(n),typ]
            has=mask.any(1)
            slot=torch.zeros(n,dtype=torch.long)
            if has.any():
                logits=model.score_entity(ctx,ent,econ.view(n,e,4),typ,mask)
                slot[has]=greedy(logits[has],mask[has])
            commands=[[-1,t,s if ok else -1] for t,s,ok in zip(typ.tolist(),slot.tolist(),has.tolist())]
            active=[i for i,t in enumerate(typ.tolist()) if t in (0,1,11,14) and cnt[i,0]>0]
            if active:
                state=model.init_card_state(ctx,ent,typ,slot,has)
            for k in range(5):
                if not active:
                    break
                ix=torch.tensor(active)
                reply=request([[i,int(typ[i]),int(slot[i]),*commands[i][3:]] for i in active])
                allowed=torch.tensor([m+[stop] for m,stop,_ in reply],dtype=torch.bool)
                previews=torch.tensor([v for _,_,v in reply],dtype=torch.float32).view(len(ix),h+1,12)
                check_previews(previews,protocol,hidden[ix],typ[ix])
                valid=allowed.any(1)
                if not valid.any():
                    break
                ix=ix[valid]
                hand=ent[ix,:h]
                logits=model.score_card_step(state[ix],hand,previews[valid],k,allowed[valid])
                pick=greedy(logits,allowed[valid])
                take=pick<h
                state[ix]=model.update_card_state(state[ix],hand,pick.masked_fill(~take,0),take)
                active=ix[take].tolist()
                for i,j in zip(active,pick[take].tolist(),strict=True):
                    commands[i].append(j)
            finished=request(commands)
            keep=torch.ones(n,dtype=torch.bool)
            for r in finished:
                i=r.pop("lane")
                if not keep[i] or remaining[i]!=r["seed"]:
                    raise ValueError("memory and seed mismatch")
                keep[i]=False
                results.append(r)
            remaining=[v for v,b in zip(remaining,keep.tolist()) if b]
            memory=ctx[keep]
        if proc.wait(timeout=15):
            raise RuntimeError("simulator failure")
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix",default="ZB")
    parser.add_argument("--build-dir",help="root of a pinned local adapter build")
    parser.add_argument("--protocol",choices=[STRUCTURAL,ESTIMATE],default=STRUCTURAL)
    parser.add_argument("--games",type=int,default=384)
    parser.add_argument("--batch",type=int,default=96)
    args=parser.parse_args()
    if not (args.prefix.isascii() and args.prefix.isalpha() and len(args.prefix)==2
            and 1<=args.games<=999999 and 1<=args.batch<=256):
        parser.error("use two letters, 1..999999 games and 1..256 lanes")
    cpus=share_desktop()
    import torch
    from walter_feasibility import WORK, ROOT, REV, load_walter, sha256
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model,_=load_walter()
    model.eval()
    jack=Path(args.build_dir).resolve() if args.build_dir else WORK/"walter-eval-build"
    exe=jack/"target/release/walter_eval.exe"
    src=ROOT/"tools/walter_eval.rs"
    from tools.build_walter_eval import JACK_REV, JACK_SHA, WALTER_SHA
    build=json.loads((jack/"build.json").read_bytes())
    expected=dict(status="built",jackdaw_rev=JACK_REV,walter_rev=REV,jackdaw_sha256=JACK_SHA,
                  walter_sha256=WALTER_SHA,adapter_sha=sha256(src.read_bytes()).hexdigest(),
                  exe_sha=sha256(exe.read_bytes()).hexdigest())
    if (src.read_bytes()!=(jack/"audit/src/bin/walter_eval.rs").read_bytes() or
            any(build.get(k)!=v for k,v in expected.items())):
        raise ValueError("build the matching Jackdaw adapter first")
    seeds=[f"{args.prefix.upper()}{i:06d}" for i in range(args.games)]
    out=ROOT/"output"/f"walter-{seeds[0]}-{len(seeds)}-{args.protocol}"
    out.mkdir(parents=True)
    plan=dict(revision=REV,deck="blue",stake=8,unlocks="full",filter="vanilla",greedy=True,cpus=cpus,
              jackdaw_rev=JACK_REV,source_sha=build["source_sha"],
              adapter_sha=sha256(src.read_bytes()).hexdigest(),exe_sha=sha256(exe.read_bytes()).hexdigest(),
              python_sha=sha256(Path(__file__).read_bytes()).hexdigest(),**vars(args))
    (out/"plan.json").write_text(json.dumps(plan,indent=2))
    start=time.monotonic()
    all_rows=[]
    with torch.inference_mode(), (out/"games.jsonl").open("x") as f:
        for offset in range(0,len(seeds),args.batch):
            panel=seeds[offset:offset+args.batch]
            rows=play(exe,model,panel,args.protocol)
            print(offset,score(rows,panel),round(time.monotonic()-start,2),flush=True)
            for row in rows:
                print(json.dumps(row),file=f)
            f.flush()
            all_rows.extend(rows)
    result=dict(**score(all_rows,seeds),seconds=time.monotonic()-start)
    (out/"result.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
