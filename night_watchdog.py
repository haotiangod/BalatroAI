"""Watchdog for the detached, thermally paced overnight trainer.

A Windows scheduled task runs this every 10 minutes.  It is intentionally
no-op while night_train holds the global lock, and it never clears STOP.txt.
"""
import argparse
import json
import math
import msvcrt
import subprocess
import sys
import time
from pathlib import Path

from voucher_train import ENGINE
from night_pace import stopped


def _log(root, msg):
    line = "%s %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S%z"), msg)
    with (root / "watchdog.log").open("a", encoding="utf8") as f:
        f.write(line)


def _deadline_passed(root):
    p = root / "session.json"
    if not p.exists():
        # A resource wait can expire before the trainer writes its session.
        p = root / "exit.json"
    if not p.exists():
        return False
    try:
        deadline = float(json.loads(p.read_text(encoding="utf8"))["deadline"])
        return not math.isfinite(deadline) or time.time() >= deadline
    except Exception:
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--seconds", type=int, default=32400)
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--self-branch-weight", type=float)
    ap.add_argument("--p1-zero-time-moves", action="store_true")
    ap.add_argument("--observe-last-tarot-planet", action="store_true")
    ap.add_argument("--no-p1-action-family", action="store_true")
    args = ap.parse_args()
    if not args.name.replace("-", "").isalnum() or not args.name.startswith("bg-night-"):
        raise SystemExit("bad run name")

    root = ENGINE / "runs" / args.name
    root.mkdir(parents=True, exist_ok=True)
    lock_path = ENGINE / "runs" / "night-train.lock"
    lock = lock_path.open("a+b")
    try:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            _log(root, "already running; lock held")
            return 0
        if stopped(root):
            _log(root, "STOP.txt or thermal.flag present, not restarting")
            return 0
        if _deadline_passed(root):
            _log(root, "session deadline reached or invalid, not restarting")
            return 0
        lock.close()  # release before night_train acquires the same lock
        lock = None

        cmd = [sys.executable, "-u", str(Path(__file__).with_name("night_train.py")),
               args.name, "--seconds", str(args.seconds)]
        if args.resume_from:
            cmd += ["--resume-from", args.resume_from]
        if args.self_branch_weight is not None:
            cmd += ["--self-branch-weight", str(args.self_branch_weight)]
        if args.p1_zero_time_moves:
            cmd += ["--p1-zero-time-moves"]
        if args.observe_last_tarot_planet:
            cmd += ["--observe-last-tarot-planet"]
        if args.no_p1_action_family:
            cmd += ["--no-p1-action-family"]
        out = (root / "watchdog.out.log").open("ab")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        proc = subprocess.Popen(
            cmd, cwd=str(Path(__file__).parent), stdout=out, stderr=subprocess.STDOUT,
            creationflags=flags)
        _log(root, "spawned night_train pid=%d" % proc.pid)
        return 0
    finally:
        if lock is not None:
            try:
                lock.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
