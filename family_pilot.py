"""Small, sequential, paired PPO runs. Never restarts, promotes or reuses an output."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import night_train as night
from night_pace import Meter, read_thermal, stopped, write
from policy_audit import audit_command, audit_run
from voucher_train import ENGINE, sha

BASE = 0
LANES, STEPS, UPDATES = 64, 32, 6
ROWS = LANES * STEPS
LIMIT = 330
EXPERIMENTS = ("family", "clock", "observe", "micro", "feedback")


def command(root, family, replicate=0, *, experiment="family", updates=UPDATES, micro=128):
    if not 0 <= replicate <= 1000:
        raise ValueError("bad replication number")
    if experiment not in EXPERIMENTS or not 1 <= updates <= 48:
        raise ValueError("bad pilot settings")
    feedback = experiment=="feedback"
    weight = 0. if family and experiment=="observe" else None
    if feedback:
        weight = .1 if family else 0.
    cmd = night.command(root,action_family=family and experiment=="family",
                        zero_time=feedback or (family and experiment=="clock"),
                        branch_weight=weight, observe_history=feedback)
    if micro not in (128,512) or (experiment=="micro" and micro!=128):
        raise ValueError("use a fixed baseline of 128 for the micro comparison")
    cmd[cmd.index("--micro-batch")+1]=str(512 if family and experiment=="micro" else micro)
    for key, val in (("--seed",replicate),("--env-seed-start",replicate*100000),
                     ("--n-envs",LANES),("--rollout-len",STEPS),("--batch",ROWS),
                     ("--total-steps",BASE + ROWS*updates)):
        cmd[cmd.index(key)+1] = str(val)
    if audit_command(cmd):
        raise ValueError(audit_command(cmd))
    return cmd


def prepare(root, foreground=False):
    manifest = night.prepare(root)
    path = root/"code/train_v3.py"
    src = path.read_text(encoding="utf8")
    if foreground:
        pace = root/"code/foreground_pace.py"
        shutil.copy2(Path(__file__).with_name(pace.name),pace)
        manifest[pace.name] = sha(pace)
        src = night.insert(src, "    from night_pace import Pace",
                           "    from foreground_pace import ForegroundPace as Pace")
    src = night.insert(src,"    actor = PackedActor(policy, host, device, amp_dtype, greedy=False,",
        "    import hashlib\n"
        "    torch.manual_seed(args.seed)  # after optional layer initialization\n"
        "    actor = PackedActor(policy, host, device, amp_dtype, greedy=False,")
    src = night.insert(src,"        moves.begin_update()",
        "        moves.begin_update()\n"
        "        action_digest = hashlib.sha256()\n"
        "        clears = 0\n"
        "        truncations = 0")
    src = night.insert(src,'            done = stats.step(arrays)',
        '            done = stats.step(arrays)\n'
        '            action_digest.update(ipn.tobytes())\n'
        '            clears += int(arrays["blind_cleared"].sum())\n'
        '            truncations += int(arrays["truncated"].sum())')
    src = night.insert(src,'        pace.checkpoint(save, global_step, update)',
        '        with (run_dir/"paired.jsonl").open("a", encoding="utf8") as report:\n'
        '            print(json.dumps(dict(step=global_step, actions=action_digest.hexdigest(),\n'
        '                predictions=hashlib.sha256(st_fp.cpu().numpy().tobytes()).hexdigest(),\n'
        '                next_seed=vec.auto_seed_index, clears=clears, truncations=truncations,\n'
        '                adam_step=int(optim.state[policy.type_head.weight]["step"].item()),\n'
        '                family_norm=float(policy.p1.family.family_head.weight.norm().item())\n'
        '                    if args.p1_action_family else None)), file=report)\n'
        '        pace.checkpoint(save, global_step, update)')
    compile(src,str(path),"exec")
    path.write_text(src,encoding="utf8")
    manifest[path.name] = sha(path)
    return manifest


def check_temperature(cpu,gpu):
    if cpu is None or not (0 < cpu < 95 and 0 < gpu < 60):
        raise RuntimeError(f"temperature stop: zone={cpu}, gpu={gpu}")


def require_match(a,b):
    for key in ("actions","predictions","next_seed","clears"):
        if a[key] != b[key]:
            raise ValueError(f"first rollout mismatch: {key}")


def launch(root,cmd,meter,parent,cpus):
    from resguard import ram_free_gb, commit_free_gb
    until = time.monotonic()+120
    while True:
        if stopped(parent) or stopped(root):
            raise RuntimeError("manual stop")
        cpu=gpu=None
        ready=True
        if meter is not None:
            cpu,_ = read_thermal(force=True)
            gpu,load,_ = meter.read()
            check_temperature(cpu,gpu)
            ready=cpu<=82 and gpu<=50 and load<=55
        if (ready and ram_free_gb()>=1.5
                and commit_free_gb()>=3.2 and shutil.disk_usage(root).free>=2**31):
            break
        if time.monotonic() >= until:
            raise RuntimeError("insufficient headroom")
        time.sleep(3)
    env = dict(os.environ, NIGHT_SECONDS=str(LIMIT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", RAYON_NUM_THREADS="3",
               BALATRO_FORBID_FORCED_PLAY="1", PYTHONNOUSERSITE="1",
               PYTHONPATH=str(Path(sys.prefix)/"Lib/site-packages"))
    env.pop("PYTHONHOME",None)
    if cpus:
        env["PILOT_CPUS"]=",".join(map(str,cpus))
    cmd[0]=str(Path(sys.base_prefix)/"python.exe")
    start=time.monotonic()
    peak_zone,peak_gpu=cpu,gpu
    print(root.name,"start",f"CPUs {cpus}" if cpus else f"zone {cpu}, GPU {gpu}",flush=True)
    with (root/"console.log").open("xb") as log:
        proc = subprocess.Popen(cmd,env=env,cwd=ENGINE,stdout=log,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        try:
            while proc.poll() is None:
                if meter is not None:
                    cpu,_=read_thermal(force=True)
                    gpu=meter.read()[0]
                    check_temperature(cpu,gpu)
                    peak_zone,peak_gpu=max(peak_zone,cpu),max(peak_gpu,gpu)
                if stopped(parent) or stopped(root):
                    raise RuntimeError("manual stop")
                if time.monotonic()-start>LIMIT:
                    raise RuntimeError("whole-process wall limit")
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)
            write(root/"monitor.json",dict(peak_zone=peak_zone,peak_gpu=peak_gpu,
                  process_s=time.monotonic()-start,exit_code=proc.returncode))
    if proc.returncode != 0:
        raise RuntimeError(f"{root.name} exit={proc.returncode}, see {root/'console.log'}")


def summarize(root,base_adam,updates=UPDATES,*,initial_step=BASE):
    def rows(filename):
        with (root/filename).open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))
    progress,speed = rows("progress.csv"),rows("decision_speed.csv")
    paired=[json.loads(s) for s in (root/"paired.jsonl").read_text().splitlines()]
    if audit_run(root) or not (len(paired)==len(progress)==len(speed)==updates):
        raise RuntimeError("invalid or incomplete rollout")
    for i,(p,s,x) in enumerate(zip(progress,speed,paired),1):
        if not (int(p["global_step"])==int(s["global_step"])==x["step"]==initial_step+ROWS*i
                and x["adam_step"]==base_adam+i):
            raise RuntimeError("step mismatch or skipped optimizer step")
    elapsed=sum(float(s["update_s"]) for s in speed)
    rest=sum(float(s["play_rest_s"])+float(s["learn_rest_s"]) for s in speed)
    nonmove=sum(int(s["nonmove_rows"]) for s in speed)
    moves={k:sum(int(p[k]) for p in progress) for k in
           ("joker_moves_per_update","hand_moves_per_update","reach_per_update",
            "joker_immediate_undos","hand_immediate_undos")}
    if nonmove+sum(v for k,v in moves.items() if k.endswith("_per_update")) != updates*ROWS:
        raise RuntimeError("inconsistent movement counts")
    return dict(first=paired[0],steps=updates*ROWS,updates=updates,nonmove=nonmove,
                clears=sum(x["clears"] for x in paired),truncated=sum(x["truncations"] for x in paired),
                movements=moves,update_s=elapsed,nonmove_per_s=nonmove/elapsed,
                rest_s=rest,active_s=elapsed-rest,nonmove_per_active_s=nonmove/(elapsed-rest),
                env_s=sum(float(p["t_env"]) for p in progress),
                actor_s=sum(float(p["t_act"]) for p in progress),
                learn_s=sum(float(s["learn_excluding_rest_s"]) for s in speed),
                final_sha=sha(root/"checkpoints/final_model.pt"),
                family_norm=paired[-1]["family_norm"],monitor=json.loads((root/"monitor.json").read_text()))


def run(name,replicate=0,reverse=False, *, foreground=False, experiment="family", updates=UPDATES, micro=128):
    import msvcrt
    from foreground_pace import share_desktop
    cpus=share_desktop() if foreground else None
    import torch
    if not name.startswith("bg-family-") or not name.replace("-","").isalnum():
        raise ValueError("use a new bg-family-... directory")
    with (ENGINE/"runs/night-train.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        parent=ENGINE/"runs"/name
        parent.mkdir()
        meter=None if foreground else Meter()
        base_adam=0
        order=("off","on") if reverse else ("on","off")
        meta=dict(parent=None,policy_only_abi=night.POLICY_ONLY_ABI,
                  initial_step=BASE,initial_adam=base_adam,updates=updates,
                  foreground=foreground,cpus=cpus,experiment=experiment,baseline_micro=micro,
                  order=order,replicate=replicate,
                  lanes=LANES,rollout=STEPS,seconds_cap_per_arm=LIMIT,code={})
        report={}
        for arm in order:
            root=parent/arm
            root.mkdir()
            meta["code"][arm]=prepare(root,foreground)
        if meta["code"]["on"]!=meta["code"]["off"]:
            raise ValueError("trainer drift")
        write(parent/"plan.json",meta)
        for arm in order:
            root=parent/arm
            cmd=command(root,arm=="on",replicate,experiment=experiment,updates=updates,micro=micro)
            launch(root,cmd,meter,parent,cpus)
            report[arm]=summarize(root,base_adam,updates)
            print(arm,report[arm],flush=True)
        require_match(report["on"]["first"],report["off"]["first"])
        if experiment == "family" and not report["on"]["family_norm"]>0:
            raise ValueError("residual inactive")
        if experiment == "observe":
            if (parent/"on/paired.jsonl").read_bytes() != (parent/"off/paired.jsonl").read_bytes():
                raise ValueError("observation-only branches altered the rollout")
            states=[torch.load(parent/arm/"checkpoints/final_model.pt",map_location="cpu",
                               weights_only=True)["model"] for arm in order]
            if states[0].keys()!=states[1].keys() or any(
                    not torch.equal(v,states[1][k]) for k,v in states[0].items()):
                raise ValueError("observation-only branches altered model tensors")
        write(parent/"result.json",report)


if __name__=="__main__":
    sys.path.insert(0,str(ENGINE/"python"))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--replicate",type=int,default=0)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--foreground",action="store_true",help="shared desktop, unpaced, no thermal polling")
    parser.add_argument("--experiment",choices=EXPERIMENTS,default="family")
    parser.add_argument("--updates",type=int,default=UPDATES)
    parser.add_argument("--micro",type=int,choices=[128,512],default=128)
    args=parser.parse_args()
    run(args.name,args.replicate,args.reverse,foreground=args.foreground,
        experiment=args.experiment,updates=args.updates,micro=args.micro)
