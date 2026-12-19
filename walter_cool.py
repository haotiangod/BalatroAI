"""Manually authorized low-duty continuation of one thermally stopped Walter session.

One new output folder, no automatic retries of a thermal stop. The previous
run, its deadline, failed status, flags and checkpoint are never modified.
"""
import argparse
import json
import os
from pathlib import Path
import time

import night_pace as pace
import walter_night as night


def read(root,name):
    return json.loads((root/name).read_bytes())


def parent(root):
    s=read(root,"session.json")
    ended=read(root,"exit.json")
    if (s.get("cool_from") or s.get("kind")!="walter-night-v1" or s["run_dir"]!=str(root)
            or s["seconds"]!=night.MAX_SECONDS or s["deadline"]!=s["start"]+s["seconds"]
            or not s["start"]<=time.time()<s["deadline"]-night.GRACE
            or ended["state"]!="failed" or "critical temperature" not in ended["reason"]
            or not (root/"thermal.flag").is_file() or not (root/"checkpoints/latest.pt").is_file()):
        raise ValueError("need an original, thermally stopped Walter session with time remaining")
    return s


def cool_enough(r):
    return (r["cpu_c"]<=78 and r["gpu_c"]<=54 and r["gpu_pct"]<=40
            and r["ram_gib"]>=2.25 and r["commit_gib"]>=3.5 and r["vram_gib"]>=2.5)


def wait_idle(root,s,cpus):
    # No model, CUDA context, simulator or trainer exists during admission.
    meter=pace.checked_meter(root)
    since=None
    until=time.monotonic()+max(0.,s["deadline"]-time.time())
    while True:
        r=night.resources(meter,root)
        remaining=min(until-time.monotonic(),s["deadline"]-time.time())
        final=None
        if not r["ac"] or r["gpu_c"]>=68:
            final="unsafe"
        elif night.stopped(root):
            final="stopped"
        elif remaining<=night.GRACE+5:
            final="deadline"
        now=time.monotonic()
        since=(now if since is None else since) if cool_enough(r) else None
        seconds=0. if since is None else now-since
        status=dict(state=final or "waiting",reason=final or "waiting for 30 cool seconds",
                    cool_seconds=round(seconds,1),updated=pace.stamp(time.time()),pid=os.getpid(),
                    trainer_pid=None,cpus=cpus,attempts=0,deadline=s["deadline"],
                    end_local=pace.stamp(s["deadline"]),resources=r,latest=False)
        pace.write(root/"status.json",status)
        if final:
            pace.write(root/"exit.json",status)
            return False
        if seconds>=30:
            return True
        time.sleep(min(3.,remaining))


class Quiet(pace.Pace):
    def sample(self):
        prior=self.cooling
        super().sample()
        if self.cpu_temp is None:
            raise RuntimeError("missing ACPI sensor")
        self.fraction=min(self.fraction,.06 if self.cpu_temp<75 else .035)
        self.cooling |= self.cpu_temp>=82 or (prior and self.cpu_temp>75)

    def finished(self):
        return (self.root/"STOP").exists() or super().finished()


def launch(parent_dir):
    import psutil
    src=parent_dir.resolve()
    with night.exclusive(),night.awake():
        old=parent(src)
        root=src.with_name(src.name+"-cool")
        root.mkdir()
        s=dict(old,run_dir=str(root),attempts=0,cool_from=str(src))
        pace.write(root/"session.json",s)
        allowed=night.share_desktop()
        cpus=next(list(group) for group in reversed(night.physical_groups()) if set(group)<=set(allowed))
        psutil.Process().cpu_affinity(cpus)
        if wait_idle(root,s,cpus):
            return night.supervise(root,s,cpus)
        return 0


def train(root,deadline,resume):
    import torch
    import walter_train as tr
    s=read(root,"session.json")
    src=Path(s["cool_from"]).resolve()
    orig=parent(src)
    if (root!=src.with_name(src.name+"-cool") or s["run_dir"]!=str(root)
            or s["start"]!=orig["start"] or s["deadline"]!=orig["deadline"]
            or deadline!=s["deadline"] or int(os.environ["NIGHT_SECONDS"])!=orig["seconds"]
            or night.stopped(root) or resume!=(root/"checkpoints/latest.pt").is_file()):
        raise ValueError("invalid low-duty session")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    limiter=Quiet(root,print)
    exe,manifest=tr.checked_build()
    old=tr.config(src,deadline,manifest,"WN",read(src,"config.json"))
    cfg=tr.config(root,deadline,manifest,"WN",read(root,"config.json") if resume else None)
    if not resume:
        # Explicitly validate the previous run against its own location and
        # immutable build before transferring only the local learner state.
        p=tr.RunPolicy().cuda()
        opt=torch.optim.AdamW(p.parameters(),lr=cfg["lr"])
        a,b=torch.Generator(device="cuda"),torch.Generator(device="cuda")
        state=tr.restore(src,old,p,opt,a,b)
        progress=read(src,"progress.json")
        if state["update"]!=progress["update"] or state["total"]!=progress["total"]:
            raise ValueError("incomplete source update")
        pace.write(root/"lineage.json",dict(parent=str(src),update=state["update"],
                   digest=tr.fingerprint(src/"checkpoints/latest.pt"),next_seed=state["next_seed"],
                   active_limit=.06,hot_limit=.035))
        pace.write(root/"config.json",cfg)
        tr.checkpoint(root,cfg,p,opt,state,a,b,False)
        print(f"Verified parent update {state['update']}, next fresh seed WN{state['next_seed']:06d}")
    limiter.gap("play")
    net,_=tr.load_walter()
    net.requires_grad_(False).eval().to("cuda")
    tr.training(root,cfg,exe,net,limiter,True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--continue-after-cooling",type=Path)
    group.add_argument("--run-dir",type=Path)
    ap.add_argument("--deadline",type=float)
    ap.add_argument("--resume",action="store_true")
    args=ap.parse_args()
    if args.continue_after_cooling:
        raise SystemExit(launch(args.continue_after_cooling))
    train(args.run_dir.resolve(),args.deadline,args.resume)
