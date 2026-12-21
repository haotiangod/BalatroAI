"""Default trainer. One new local policy, one bounded session, no external model."""
import argparse
import datetime as dt
import json
import os
import sys
import time

import foreground_pace
import night_host as host
import night_pace as pace
import night_train as local
from policy_audit import audit_command, write_audit

LIMIT = 8 * 3600
GRACE = 12
COOL_SECONDS = 45


def cold_command(root, *, descriptors=False, aids=False, lookahead=False):
    cmd = local.command(root, branch_weight=.1, zero_time=True, action_family=False,
                        observe_history=True)
    for option, value in (("--n-envs", 64), ("--rollout-len", 32), ("--batch", 2048),
                          ("--threads", 1), ("--micro-batch", 128), ("--seed", 20),
                          ("--env-seed-start", 2000000)):
        cmd[cmd.index(option)+1] = str(value)
    if descriptors:
        cmd.append("--descriptors")
    if lookahead and not aids:
        raise ValueError("draw lookahead requires public aids")
    if aids:
        i = cmd.index("--env-json") + 1
        env = json.loads(cmd[i])
        # Public aid features only: the reward contract stays terminal-only.
        env.update(public_aids=True, draw_lookahead=lookahead)
        cmd[i] = json.dumps(env, separators=(",", ":"))
        cmd[cmd.index("--p1-phase-lambdas")+1] = "1,1,1"
        cmd.extend(["--no-p1-reset-on-phase-change", "--gamma", "1", "--gae-lambda", "1",
                    "--lr", "0.00015", "--lr-warmup-steps", "32768"])
    problems = audit_command(cmd)
    if problems or {"--resume", "--init-model"}.intersection(cmd):
        raise ValueError(f"cold start audit failed {problems}")
    return cmd


def enough(r, *, full_speed=False):
    headroom = (r["ram_gib"] >= 2.5 and r["commit_gib"] >= 4
                and r["vram_gib"] >= 2.5 and r["disk_gib"] >= 3 and r["ac"])
    if full_speed:
        return headroom and r["cpu_c"] < 95 and r["gpu_c"] < 68
    return (r["cpu_c"] <= 76 and r["gpu_c"] <= 54 and r["gpu_pct"] <= 40
            and headroom)


def supervise(root, deadline, cpus, *, descriptors=False, adaptive=False, aids=False,
              lookahead=False, full_speed=False):
    if full_speed and adaptive:
        raise ValueError("choose full speed or adaptive pacing, not both")
    now = time.time()
    seconds = int(deadline-now)
    if not 60 <= seconds <= LIMIT:
        raise ValueError("need between one minute and eight hours remaining")
    until = time.monotonic()+deadline-now
    def left():
        return min(until-time.monotonic(), deadline-time.time())

    # Never borrow a run, even if only its STOP marker or config remains.
    root.mkdir()
    session = dict(kind="independent-v1", start=now, deadline=deadline, seconds=seconds,
                   descriptors=descriptors, adaptive=adaptive, public_aids=aids, draw_lookahead=lookahead,
                   full_speed=full_speed, mode="full" if full_speed else "quiet",
                   end_local=pace.stamp(deadline), initial_step=0, run_dir=str(root))
    pace.write(root/"session.json",session)
    readings = {}
    pid = None
    since = None

    def report(state, reason="", final=False):
        latest = root/"checkpoints/latest.pt"
        data = dict(state=state, reason=reason, updated=pace.stamp(time.time()),
                    end_local=session["end_local"], cpus=cpus, supervisor=os.getpid(),
                    trainer=None if final else pid, resources=readings, latest=latest.is_file(),
                    cool_seconds=round(time.monotonic()-since,1) if since is not None and pid is None else 0)
        pace.write(root/"supervisor.json",data)
        if final:
            pace.write(root/"exit.json",data)
            print(json.dumps(data),flush=True)
        return int(state=="failed")

    try:
        cmd = cold_command(root, descriptors=descriptors, aids=aids, lookahead=lookahead)
        manifest = local.prepare(root, full=full_speed)
        config = json.loads(cmd[cmd.index("--env-json")+1])
        write_audit(root, [], extra=dict(env=config,parent=None,resume=None))
        pace.write(root/"plan.json",dict(parent=None,sha256=None,base=0,policy_only_abi=local.POLICY_ONLY_ABI,
                   code=manifest,cpus=cpus,command=cmd,seconds=seconds,deadline=deadline,
                   active_limit=1.0 if full_speed else (.26 if adaptive else .05),
                   hot_limit=1.0 if full_speed else (.06 if adaptive else .03),
                   full_speed=full_speed, adaptive=adaptive, descriptors=descriptors,
                   admission_seconds=0 if full_speed else COOL_SECONDS))
        meter = pace.checked_meter(root)
        while left()>GRACE+35 and not pace.stopped(root):
            readings = host.resources(meter,root)
            if not readings["ac"] or readings["gpu_c"]>=68:
                raise host.SafetyStop("power or GPU unavailable for training")
            if not enough(readings, full_speed=full_speed):
                since = None
            elif full_speed:
                break
            elif since is None:
                since = time.monotonic()
            if since is not None and time.monotonic()-since>=COOL_SECONDS:
                break
            report("waiting", "waiting for resource headroom" if full_speed
                   else "waiting for sustained thermal and resource headroom")
            time.sleep(min(3.,max(0.,left())))
        if pace.stopped(root) or left()<=GRACE+35:
            return report("stopped" if pace.stopped(root) else "deadline",final=True)
        if local.local_checkpoint(root) or (root/"config.json").exists():
            raise ValueError("unexpected history before cold start")
        if any(local.sha(root/"code"/name)!=digest for name,digest in manifest.items()):
            raise ValueError("trainer copy changed during admission")
        env = dict(os.environ, NIGHT_SECONDS=str(seconds),
                   PYTHONNOUSERSITE="1",PYTHONUTF8="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                   RAYON_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        if full_speed:
            env.pop("BALATRO_QUIET_START", None)
        else:
            env["BALATRO_QUIET_START"] = "1"
        for key in ("PYTHONHOME","PYTHONPATH"):
            env.pop(key,None)
        hot = 0
        with host.child_tree(root,cmd,env,left) as (pid,poll):
            while (rc:=poll()) is None:
                if pace.stopped(root) or left()<=GRACE:
                    state="stopped" if pace.stopped(root) else "deadline"
                    (root/"STOP").touch(exist_ok=True)
                    stop_by=time.monotonic()+GRACE
                    while poll() is None and left()>0 and time.monotonic()<stop_by:
                        time.sleep(max(0.,min(.2,left(),stop_by-time.monotonic())))
                    return report(state,final=True)
                readings=host.resources(meter,root)
                hot,_=host.check(root,readings,hot,True)
                report("running" if (root/"status.json").exists() else "starting")
                time.sleep(min(2.,max(0.,left())))
        if rc:
            raise host.SafetyStop(f"trainer exit {rc}, see console.log")
        return report("stopped" if pace.stopped(root) else "finished",final=True)
    except (Exception,pace.ThermalStop,KeyboardInterrupt) as exc:
        (root/"STOP").touch(exist_ok=True)
        return report("failed",f"{type(exc).__name__}: {exc}",True)


def main():
    import msvcrt
    import psutil
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",help="new bg-local-... run")
    parser.add_argument("--until",type=dt.datetime.fromisoformat,required=True,help="ISO 8601 with zone")
    parser.add_argument("--descriptors", action="store_true", help="learn from public rule descriptors")
    parser.add_argument("--adaptive", action="store_true", help="raise duty only within thermal headroom")
    parser.add_argument("--full-speed", action="store_true", help="remove duty pacing; keep supervisor safety trips")
    parser.add_argument("--public-aids", action="store_true", help="public aid features only; rewards stay terminal-only")
    parser.add_argument("--draw-lookahead", action="store_true", help="optional multi-discard calculator")
    args=parser.parse_args()
    if args.draw_lookahead and not args.public_aids:
        parser.error("--draw-lookahead requires --public-aids")
    if args.full_speed and args.adaptive:
        parser.error("--full-speed and --adaptive are mutually exclusive")
    if (not args.name.startswith("bg-local-") or not args.name.replace("-","").isalnum()
            or args.until.tzinfo is None):
        parser.error("use a new bg-local-... name and a timezone-aware deadline")
    runs=local.ENGINE/"runs"
    runs.mkdir(exist_ok=True)
    with (runs/"night-train.lock").open("a+b") as lock, host.awake():
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        allowed=foreground_pace.share_desktop()
        if args.full_speed:
            cpus=sorted(allowed)
        else:
            cpus=next(list(g) for g in reversed(foreground_pace.physical_groups()) if set(g)<=set(allowed))
            psutil.Process().cpu_affinity(cpus)
        return supervise(runs/args.name,args.until.timestamp(),cpus,
                         descriptors=args.descriptors, adaptive=args.adaptive,
                         aids=args.public_aids, lookahead=args.draw_lookahead,
                         full_speed=args.full_speed)


if __name__=="__main__":
    raise SystemExit(main())
