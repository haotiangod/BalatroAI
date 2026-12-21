"""Run the main policy for one wall-clock window, using a frozen, paced trainer copy."""
import argparse
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from voucher_train import ENGINE, ENV as BASE_ENV, sha
from night_pace import ThermalStop, checked_meter, readings, stamp, stopped, thermal_stop, write

# New night runs only. Historical voucher baselines retain their action space.
ENV = dict(BASE_ENV, hand_move_budget=8)
# Read-only references for historical reports. Neither is a training input.
ARCHIVE_SOURCE=ENGINE/"runs/clean-parent-1219/clean_parent.pt"
ARCHIVE_SHA="c1d7ac4efd33a65d738721291da467b6f6ad1448f2e98188e8cb00435dc834c4"
POLICY_ONLY_ABI = 1


def check_origin(root, cfg):
    """Reject foreign and pre-policy-only checkpoints, even after a file copy."""
    root = Path(root).resolve()
    if (type(cfg.get("policy_only_abi")) is not int or cfg["policy_only_abi"] != POLICY_ONLY_ABI
            or not cfg.get("run_dir") or Path(cfg["run_dir"]).resolve() != root
            or cfg.get("init_model") != "" or not isinstance(cfg.get("resume"), str)):
        raise ValueError("expected a policy-only run rooted in this directory")
    if cfg["resume"] and Path(cfg["resume"]).resolve() != root/"checkpoints/latest.pt":
        raise ValueError("external parent is not allowed")


def local_checkpoint(root, requested=None):
    """A new run starts at zero. A watchdog can only continue this very run."""
    root = Path(root).resolve()
    latest = root/"checkpoints/latest.pt"
    if requested and (Path(requested).resolve() != latest or not latest.is_file()):
        raise ValueError("only this run's checkpoints/latest.pt can resume")
    config = root/"config.json"
    if config.is_file():
        check_origin(root, json.loads(config.read_text(encoding="utf8")))
    plan = root/"plan.json"
    if plan.is_file():
        recorded = json.loads(plan.read_text(encoding="utf8"))
        if (type(recorded.get("policy_only_abi")) is not int or recorded["policy_only_abi"] != POLICY_ONLY_ABI
                or recorded.get("parent") is not None or recorded.get("sha256") is not None):
            raise ValueError("historical run is read-only, choose a new directory")
    if latest.is_file():
        if not config.is_file() or latest.resolve() != latest:
            raise ValueError("missing run provenance or redirected checkpoint")
        return latest
    progress = root/"progress.csv"
    if any((root/"checkpoints").glob("*.pt")) or (progress.is_file() and progress.stat().st_size):
        raise ValueError("run has history but no latest checkpoint, use a new directory")
    return None


def insert(src,old,new):
    if src.count(old)!=1:
        raise ValueError("Trainer revision has changed: "+old[:48])
    return src.replace(old,new)


def prepare(root, *, full=False):
    local_checkpoint(root)
    code=root/"code"
    code.mkdir(parents=True, exist_ok=True)
    ep=ENGINE/"python"
    for name in ("packed.py","policy.py","evalkit.py","resguard.py","run_core.py","p1_learning.py"):
        shutil.copy2(ep/name,code/name)
    shutil.copy2(Path(__file__).with_name("night_pace.py"),code/"night_pace.py")
    shutil.copy2(Path(__file__).with_name("policy_audit.py"),code/"policy_audit.py")
    for name in ("self_branch.py", "branch_budget.py", "episode_meter.py"):
        shutil.copy2(Path(__file__).with_name(name), code/name)
    tr=(ep/"train_v3.py").read_text(encoding="utf8")
    gu=(ep/"graph_update.py").read_text(encoding="utf8")
    tr=insert(tr, "def main() -> int:",
        f"POLICY_ONLY_ABI = {POLICY_ONLY_ABI}\n\n"
        + inspect.getsource(check_origin) + "\n\n" + inspect.getsource(local_checkpoint)
        + "\n\ndef main() -> int:")
    tr=insert(tr, "        ck = torch.load(args.resume, map_location=device, weights_only=True)",
        "        ck = checked_resume")
    # Use the exact object that passed the checks below for network selection
    # and restoration. Reopening latest.pt would duplicate CPU traffic and RAM.
    tr=insert(tr, "        ts_ckpt = _checkpoint_has_type_skip(args.resume or args.init_model)",
        "        ts_ckpt = bool(args.resume) and any(k.removeprefix('_orig_mod.').startswith('type_skip.')\n"
        "                                           for k in checked_resume['model'])")
    tr=insert(tr, "    return ap\n",
        "    ap.add_argument('--self-branch-weight', type=float, default=None)\n"
        "    return ap\n")
    tr=insert(tr, "    args = resolve_env_args(args)",
        "    args = resolve_env_args(args)\n"
        "    from policy_audit import audit_config, require_night_parent, require_same_experiment\n"
        "    violations = audit_config(vars(args))\n"
        "    if violations or args.init_model or not args.p1_enabled:\n"
        "        raise SystemExit(f'Night training requires neutral P1 self-training: {violations}')\n"
        "    latest = local_checkpoint(args.run_dir, args.resume)\n"
        "    if latest and not args.resume:\n"
        "        raise SystemExit('existing run requires an explicit local resume')\n"
        "    if args.resume:\n"
        "        checked_resume = torch.load(latest, map_location='cpu', weights_only=True)\n"
        "        require_night_parent(checked_resume)\n"
        "        require_neutral_checkpoint(checked_resume)\n"
        "        saved = checked_resume['config']\n"
        "        check_origin(args.run_dir, saved)\n"
        "        require_same_experiment(saved, args.p1_action_family, args.p1_zero_time_moves,\n"
        "                                args.self_branch_weight, json.loads(args.env_json).get('observe_last_tarot_planet', False))\n"
        "        for key in ('env_json','gamma','gae_lambda','p1_reset_on_phase_change','p1_phase_lambdas','descriptors'):\n"
        "            if saved.get(key) != vars(args).get(key): raise ValueError(f'Changed resume option {key}')\n"
        "    if be.POLICY_ONLY_ABI != POLICY_ONLY_ABI:\n"
        "        raise SystemExit('Mismatched policy-only engine and trainer')")
    tr=insert(tr,"    while global_step < args.total_steps:",
        "    from night_pace import Pace\n"
        "    pace = Pace(run_dir, log)\n"
        "    GU.quiet_pace = pace\n"
        "    branches = None\n"
        "    if args.self_branch_weight is not None:\n"
        "        from self_branch import BranchFeedback\n"
        "        branches = BranchFeedback(run_dir, args.seed, args.self_branch_weight)\n"
        "    start_step = global_step\n"
        "    while global_step < args.total_steps and not pace.finished():")
    tr=insert(tr, "    stats = EpisodeStats(N)",
        "    stats = EpisodeStats(N)\n"
        "    from episode_meter import EpisodeMeter\n"
        "    meter = EpisodeMeter(run_dir, N) if env_cfg.get('public_aids') else None")
    tr=insert(tr, "            eligible = voucher_rows(type_mask_host, shop_mask_host)",
        "            if meter is not None: meter.before(obs_host, a_t)\n"
        "            eligible = voucher_rows(type_mask_host, shop_mask_host)")
    tr=insert(tr, "            done = stats.step(arrays)",
        "            done = stats.step(arrays)\n"
        "            if meter is not None: meter.after(global_step + N, arrays, done)")
    tr=insert(tr, "        m = stats.means()",
        "        if meter is not None: meter.flush()\n"
        "        m = stats.means()")
    tr=insert(tr, "        moves.begin_update()",
        "        moves.begin_update()\n"
        "        if branches is not None: branches.begin(T, N, global_step)")
    tr=insert(tr, "            te = time.perf_counter()\n            t_act += te - ta",
        "            t_act += time.perf_counter() - ta\n"
        "            if branches is not None:\n"
        "                # ip_host, st_ip and st_fp already own the original draw.\n"
        "                branches.observe(t, vec, arrays, ipn, policy, device, amp_dtype, args.gamma, args.p1_zero_time_moves,\n"
        "                                 actor.resample_lane if actor.use_graph else None)\n"
        "            te = time.perf_counter()")
    tr=insert(tr, "            moves.step(a_t, done, ipn[:, IP_PTR], ipn[:, IP_TGT], ipn[:, IP_TGT+1])",
        "            moves.step(a_t, done, ipn[:, IP_PTR], ipn[:, IP_TGT], ipn[:, IP_TGT+1])\n"
        "            if branches is not None: branches.ended(done)")
    tr=insert(tr, "update_data(st, st_ip, st_fp, adv, ret, dmask)",
        "update_data(st, st_ip, st_fp, adv, ret, dmask, "
        "normalized_adjust=branches.adjust if branches is not None else None)")
    tr=insert(tr,"        paused = guard.block_until_ok(log)",
        "        wait_start = time.monotonic()\n"
        "        if not pace.ready(guard, global_step):\n"
        "            break\n"
        "        paused = time.monotonic()-wait_start\n"
        "        pace.reset_gaps()")
    tr=insert(tr, "        t_tot = time.perf_counter() - t_roll0",
        "        t_tot = time.perf_counter() - t_roll0\n"
        "        pace.record_update(global_step, total, moves.row(), t_tot, t_up)\n"
        "        if branches is not None: branches.finish(global_step, t_tot - pace.gap_rest)")
    tr=insert(tr,"            global_step += N\n",
        "            global_step += N\n"
        "            pace.gap('play')\n")
    gu=insert(gu,'            self.stats["rows"] += m1 - m0',
        '            self.stats["rows"] += m1 - m0\n'
        '            quiet_pace.gap("learn")')
    tr=insert(tr,"        if global_step - last_eval >= args.eval_every:",
        "        pace.checkpoint(save, global_step, update)\n"
        "        if global_step - last_eval >= args.eval_every:")
    tr=insert(tr,"round(paused, 2)","round(paused + pace.gap_rest, 2)")
    tr=insert(tr,"    if last_eval != global_step:      # not already evaluated at this very step\n        do_eval()",
        '    log("[quiet] stopped at completed update; no overnight evaluation")')
    tr=insert(tr,'    save("final.pt")\n    save("final_model.pt", with_optim=False, averaged=True)',
        '    if global_step > start_step and not pace.manual:\n'
        '        save("final.pt")\n'
        '        save("final_model.pt", with_optim=False, averaged=True)\n'
        '    else:\n'
        '        log("[quiet] no completed update in this window (or STOP); final checkpoints not written")')
    if full:
        tr=insert(tr, "    from night_pace import Pace",
                  "    from night_pace import FullPace as Pace")
        tr=tr.replace("[quiet]", "[full]")
    for name,s in (("train_v3.py",tr),("graph_update.py",gu)):
        compile(s,name,"exec")
        (code/name).write_text(s,encoding="utf8")
    return {p.name:sha(p) for p in code.glob("*.py")}


def command(root,resume=None, *, night=True, branch_weight=None, zero_time=False, action_family=True,
            observe_history=False):
    environment = dict(ENV if night else BASE_ENV)
    if observe_history:
        environment["observe_last_tarot_planet"] = True
    cmd = [sys.executable,"-B","-X","utf8","-u",str(root/"code/train_v3.py"),
        "--run-dir",str(root),"--device","cuda","--amp","fp16",
        "--total-steps","1000000000","--eval-every","1000000000","--snap-every","1000000000",
        "--env-json",json.dumps(environment,separators=(",",":")),"--env-seed-start","0","--obs-version","5",
        "--deck","blue","--stake","8","--unlock-mode","full","--seed","0",
        "--lr-horizon","6000000","--n-envs","64","--rollout-len","128","--batch","8192",
        "--micro-batch","128","--curr-prob","0","--pv-prior","0","--pv-prior-discard","0",
        "--pv-prior-anneal","0","--threads","3","--priority","below","--ckpt-minutes","4",
        "--p1-enabled","--p1-phase-value","--p1-staged-gae","--p1-distributional-value",
        "--p1-action-family","--p1-phase-lambdas","0.95,0.95,0.95",
        "--min-ram-gb","1.15","--min-commit-gb","1.0","--need-commit-gb","3.0","--yield-commit-gb","1.0"]


    if resume:
        cmd.extend(["--resume", str(resume)])
    if not night and (branch_weight is not None or zero_time or not action_family or observe_history):
        raise ValueError("self-training options are restricted to the manual night trainer")
    if not action_family:
        cmd.remove("--p1-action-family")
    if branch_weight is not None:
        if not 0 <= branch_weight <= 1:
            raise ValueError("branch weight must be between zero and one")
        cmd.extend(["--self-branch-weight", str(branch_weight)])
    if zero_time:
        cmd.append("--p1-zero-time-moves")
    if not night:
        # Non-night command fixtures exclude P1 options.
        del cmd[cmd.index("--p1-enabled"):cmd.index("--min-ram-gb")]
    return cmd


def check_supervisor_cpu(root, cpu, zone, streak):
    streak = streak+1 if cpu is not None and cpu>=95 else 0
    if cpu is None or not 0 < cpu < 98 or streak>=2:
        reason = f"supervisor thermal-stop: CPU {cpu}C zone={zone}"
        thermal_stop(root, reason)
        raise ThermalStop(reason)
    return streak


def run(name,seconds,resume_from=None, *, branch_weight=None, zero_time=False, action_family=True,
        observe_history=False):
    if not name.replace("-","").isalnum() or not name.startswith("bg-night-"):
        raise ValueError(name)
    import msvcrt
    import psutil
    root=ENGINE/"runs"/name
    lock=(ENGINE/"runs"/"night-train.lock").open("a+b")
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    root.mkdir(exist_ok=True)
    if stopped(root):
        raise SystemExit("Stop marker present, refusing restart")
    parent = local_checkpoint(root, resume_from)
    if parent:
        from policy_audit import require_same_experiment
        require_same_experiment(json.loads((root/"config.json").read_text(encoding="utf8")),
                                action_family, zero_time, branch_weight, observe_history)
    code=prepare(root)
    meter=checked_meter(root)
    initial_gpu,initial_cpu=readings(root,meter,force=True)
    sys.path.insert(0,str(root/"code"))
    from resguard import ram_free_gb,commit_free_gb,lower_priority
    lower_priority()
    write(root/"plan.json",dict(parent=None,sha256=None,base=0,policy_only_abi=POLICY_ONLY_ABI,
        resume=str(parent) if parent else None,seconds=seconds,
        supervisor_pid=os.getpid(),created=stamp(time.time()),code=code,initial_gpu=initial_gpu,
        p1_action_family=action_family, p1_zero_time_moves=zero_time, self_branch_weight=branch_weight,
        observe_last_tarot_planet=observe_history,
        initial_cpu=initial_cpu,cpu_workers=3,soft_gpu_target_pct=20,
        cool_at_c=60,resume_at_c=54,cpu_cool_at_c=90,cpu_resume_at_c=82,cpu_refuse_above_c=90))
    os.environ.update(NIGHT_SECONDS=str(seconds),OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS="1",RAYON_NUM_THREADS="3",NUMEXPR_NUM_THREADS="1",
                      BALATRO_FORBID_FORCED_PLAY="1")
    from policy_audit import audit_command, write_audit
    cmd=command(root, parent, branch_weight=branch_weight, zero_time=zero_time,
                action_family=action_family, observe_history=observe_history)
    problems=audit_command(cmd)
    write_audit(root,problems,extra=dict(env=json.loads(cmd[cmd.index("--env-json")+1]),parent=None,
                                       resume=str(parent) if parent else None))
    if problems:
        raise SystemExit("forced-play audit failed: "+"; ".join(problems))
    # Use the venv's base executable and its site directory for a single, directly
    # supervised child on Windows (no redirector left between the two processes).
    cmd[0]=str(Path(sys.base_prefix)/"python.exe")
    os.environ["PYTHONPATH"]=str(Path(sys.prefix)/"Lib/site-packages")
    os.environ["PYTHONNOUSERSITE"]="1"
    os.environ.pop("PYTHONHOME",None)
    session=root/"session.json"
    ck=root/"checkpoints"
    initial=time.time()
    end=initial+seconds
    retries=0
    print("Preparing",root,flush=True)
    while time.time()<end and not stopped(root):
        if session.exists():
            end=json.loads(session.read_text())["deadline"]
            if time.time()>=end: break
        (temp,util,_),(cpu_c,cpu_zone)=readings(root,meter,force=True)
        if ram_free_gb()<1.3 or commit_free_gb()<3.0 or temp>56 or util>55 or cpu_c>90 or shutil.disk_usage(root).free<2**31:
            print(stamp(time.time()),"Waiting for headroom",ram_free_gb(),commit_free_gb(),temp,util,"cpu",cpu_c,cpu_zone,flush=True)
            time.sleep(max(0.,min(15.,end-time.time())))
            continue
        if time.time()>=end or stopped(root):
            break
        latest = local_checkpoint(root, resume_from)
        if latest and "--resume" not in cmd:
            cmd.extend(["--resume", str(latest)])
        with (root/"console.log").open("ab") as console:
            proc=subprocess.Popen(cmd,cwd=ENGINE,stdout=console,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            print(stamp(time.time()),"Trainer",proc.pid,flush=True)
            started=time.time()
            cpu_streak=0
            last_probe=0.0
            while proc.poll() is None:
                if session.exists():
                    end=json.loads(session.read_text())["deadline"]
                if stopped(root):
                    proc.terminate()
                    proc.wait(timeout=20)
                    break
                if time.time()>end+75 or (not session.exists() and time.time()>started+180):
                    print("Trainer exceeded shutdown grace",flush=True)
                    proc.terminate()
                    proc.wait(timeout=20)
                    break
                now_m=time.monotonic()
                if now_m-last_probe>=4.0:
                    last_probe=now_m
                    try:
                        _,(cpu_c,cpu_zone)=readings(root,meter,force=True)
                        cpu_streak=check_supervisor_cpu(root,cpu_c,cpu_zone,cpu_streak)
                    except ThermalStop:
                        if proc.poll() is None:
                            proc.terminate()
                            proc.wait(timeout=20)
                        break
                time.sleep(2)
        print(stamp(time.time()),"Trainer exit",proc.returncode,flush=True)
        if stopped(root):
            print(stamp(time.time()),"Stop marker present, not restarting",flush=True)
            break
        if proc.returncode==0 and (ck/"final.pt").is_file() and (ck/"final_model.pt").is_file():
            status=json.loads((root/"status.json").read_text()) if (root/"status.json").exists() else {}
            status.update(state="finished" if time.time()>=end else "stopped",ended=stamp(time.time()),
                       final=sha(ck/"final.pt"),weights=sha(ck/"final_model.pt"))
            write(root/"status.json",status)
            print("Saved",status,flush=True)
            return
        if proc.returncode==2 or (ck/"nan_latest.pt").exists():
            break
        if proc.returncode not in (3,75):
            retries+=1
            if retries>3:
                break
        if time.time()<end:
            time.sleep(max(0.,min(30,end-time.time())))
    write(root/"exit.json",dict(ended=stamp(time.time()),deadline=end,retries=retries,latest=(ck/"latest.pt").exists()))
    raise SystemExit(1)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--seconds",type=int,default=32400)
    ap.add_argument("--resume-from",default="",help="only this run's checkpoints/latest.pt")
    ap.add_argument("--self-branch-weight", type=float, help="off if omitted, 0 for observation only")
    ap.add_argument("--p1-zero-time-moves", action="store_true")
    ap.add_argument("--observe-last-tarot-planet", action="store_true")
    ap.add_argument("--no-p1-action-family", action="store_true",
                    help="start a separate run from scratch without the action-family residual")
    args=ap.parse_args()
    if not 45<=args.seconds<=36000:
        ap.error("Duration must be 45 seconds to 10 hours")
    run(args.name,args.seconds,args.resume_from or None,
        branch_weight=args.self_branch_weight, zero_time=args.p1_zero_time_moves,
        action_family=not args.no_p1_action_family, observe_history=args.observe_last_tarot_planet)
