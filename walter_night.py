"""Historical supervisor. Only --probe is active. Use train.py for training."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import time

from foreground_pace import choose_cpus, physical_groups, share_desktop
import night_pace as pace
from night_host import SafetyStop, awake, check, child_tree, resources
from voucher_train import ENGINE


HERE = Path(__file__).resolve().parent
LOCK = ENGINE / "runs/night-train.lock"
MAX_SECONDS = 8 * 3600
GRACE = 12
MAX_RESTARTS = 2
RETRY_CODES = {75, 0xC0000005, 0xC0000017, 0xC0000409}


def stopped(root):
    return (root / "STOP").exists() or pace.stopped(root)


def request_stop(root, reason):
    try:
        with (root / "STOP").open("x", encoding="utf8") as f:
            print(pace.stamp(time.time()), reason, file=f)
    except FileExistsError:
        pass


def session(root, seconds):
    """The first admission attempt owns the clock, even before CUDA starts."""
    path = root / "session.json"
    now = time.time()
    if not 45 <= seconds <= MAX_SECONDS:
        raise ValueError("duration must be 45..28800 seconds")
    if path.exists():
        s = json.loads(path.read_text(encoding="utf8"))
        if (s["run_dir"] != str(root) or s["kind"] != "walter-night-v1"
                or type(s["attempts"]) is not int or not 0 <= s["attempts"] <= MAX_RESTARTS + 1
                or type(s["seconds"]) is not int or not 45 <= s["seconds"] <= MAX_SECONDS
                or not math.isfinite(s["start"]) or not 0 < s["start"] <= now
                or s["deadline"] != s["start"] + s["seconds"]):
            raise ValueError("invalid Walter session")
        return s
    if any((root / name).exists() for name in
           ("checkpoints", "progress.jsonl", "status.json", "exit.json", "config.json")):
        raise ValueError("existing run without a Walter session")
    s = dict(kind="walter-night-v1", run_dir=str(root), attempts=0,
             start=now, deadline=now + seconds, seconds=seconds)
    pace.write(path, s)
    return s


@contextmanager
def exclusive():
    import msvcrt
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def launch(root, s, remaining):
    latest = root / "checkpoints/latest.pt"
    trainer = "walter_cool.py" if s.get("cool_from") else "walter_train.py"
    cmd = [sys.executable, "-B", "-u", trainer, "--run-dir", str(root),
           "--deadline", str(s["deadline"])]
    if latest.exists():
        if not latest.is_file() or latest.resolve() != latest or not latest.stat().st_size:
            raise ValueError("invalid checkpoint path or empty checkpoint")
        cmd.append("--resume")
    elif (root / "progress.jsonl").exists():
        raise ValueError("missing checkpoint for previous progress")
    env = dict(os.environ, NIGHT_SECONDS=str(s["seconds"]), PYTHONNOUSERSITE="1",
               PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", RAYON_NUM_THREADS="3")
    for name in ("PYTHONHOME", "PYTHONPATH"):
        env.pop(name, None)
    s["attempts"] += 1
    pace.write(root / "session.json", s)
    return child_tree(root, cmd, env, remaining)


def supervise(root, s, cpus):
    until = time.monotonic() + max(0., s["deadline"] - time.time())

    def remaining():
        return min(s["deadline"] - time.time(), until - time.monotonic())

    hot = 0
    r = {}
    rc = None
    pid = None
    forced = False

    def report(state, reason="", final=False):
        progress = root / "progress.jsonl"
        data = dict(state=state, reason=reason, updated=pace.stamp(time.time()),
                    pid=os.getpid(), trainer_pid=None if final else pid, cpus=cpus,
                    attempts=s["attempts"], deadline=s["deadline"], end_local=pace.stamp(s["deadline"]),
                    forced_stop=forced, progress_at=progress.stat().st_mtime if progress.is_file() else None,
                    returncode=rc, resources=r, latest=(root / "checkpoints/latest.pt").is_file())
        pace.write(root / "status.json", data)
        if final:
            pace.write(root / "exit.json", data)
            print(data, flush=True)

    try:
        if stopped(root) or remaining() <= GRACE:
            report("stopped" if stopped(root) else "deadline", final=True)
            return 0
        meter = pace.checked_meter(root)
        retry_at = 0.
        while remaining() > GRACE and not stopped(root):
            if s["attempts"] > MAX_RESTARTS:
                raise SafetyStop("restart limit")
            r = resources(meter, root)
            hot, wait = check(root, r, hot, False)
            if remaining() <= GRACE or stopped(root):
                break
            if wait or time.monotonic() < retry_at:
                report("waiting", wait or "restart cooldown")
                time.sleep(max(0., min(3., remaining())))
                continue
            rc = None
            with launch(root, s, remaining) as (pid, poll):
                report("training")
                next_check = 0.
                grace_end = None
                while (rc := poll()) is None:
                    if grace_end is None and (stopped(root) or remaining() <= GRACE):
                        reason = "stopped" if stopped(root) else "deadline"
                        request_stop(root, reason)
                        report("stopping", reason)
                        grace_end = time.monotonic() + GRACE
                    if remaining() <= 0 or (grace_end is not None and time.monotonic() >= grace_end):
                        forced = True
                        break
                    if time.monotonic() >= next_check:
                        r = resources(meter, root)
                        hot, _ = check(root, r, hot, True)
                        next_check = time.monotonic() + 2.
                        if grace_end is None:
                            report("training")
                    time.sleep(max(0., min(.25 if grace_end is not None else .5, remaining())))
            pid = None
            if (root / "thermal.flag").exists():
                raise SafetyStop("trainer thermal stop")
            if rc == 124 and remaining() <= 0:
                forced = True
            if rc not in (None, 0) and rc not in RETRY_CODES and not forced:
                raise SafetyStop(f"trainer exit {rc}, see console.log")
            if grace_end is not None or stopped(root) or remaining() <= GRACE:
                break
            if rc == 0:
                report("finished", final=True)
                return 0
            retry_at = time.monotonic() + 30.
        report("deadline" if remaining() <= GRACE else "stopped", final=True)
        return 0
    except (Exception, pace.ThermalStop, KeyboardInterrupt) as exc:
        request_stop(root, str(exc))
        report("failed", f"{type(exc).__name__}: {exc}", final=True)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--probe", action="store_true")
    group.add_argument("--run-dir", type=Path)
    parser.add_argument("--seconds", type=int, default=MAX_SECONDS)
    args = parser.parse_args()
    if args.probe:
        import psutil
        cpus = choose_cpus(physical_groups(), psutil.Process().cpu_affinity())
        print(json.dumps(dict(cpus=cpus, **resources(pace.Meter())), indent=2))
        return 0
    parser.error("Walter training is paused. Use train.py for a new independent run.")


if __name__ == "__main__":
    raise SystemExit(main())
