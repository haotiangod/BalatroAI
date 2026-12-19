"""Detached Windows supervisor for the independent Walter trainer.

Run with the trainer's venv. --probe only reads hardware. --run-dir names one
bounded session, including admission waits, restarts and shutdown. Create STOP
in that directory for a cooperative stop. Never clears a stop marker.
"""
import argparse
from contextlib import contextmanager
import ctypes as c
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from foreground_pace import choose_cpus, physical_groups, share_desktop
import night_pace as pace
from voucher_train import ENGINE


HERE = Path(__file__).resolve().parent
LOCK = ENGINE / "runs/night-train.lock"
MAX_SECONDS = 8 * 3600
GRACE = 12
MAX_RESTARTS = 2
RETRY_CODES = {75, 0xC0000005, 0xC0000017, 0xC0000409}
GIB = 2**30


class SafetyStop(RuntimeError):
    pass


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


def resources(meter, root=None):
    """Measure the hottest ACPI zone, not a CPU package sensor."""
    if root is None:
        gpu, util, watts = meter.read()
        cpu, zone = pace.read_thermal(force=True)
    else:
        (gpu, util, watts), (cpu, zone) = pace.readings(root, meter, force=True)
    if cpu is None or not 0 < cpu < 98 or gpu is None or not 1 <= gpu <= 110:
        raise SafetyStop("invalid or critical temperature")
    # NVML v1 memory structure holds total, free and used bytes.
    vram = (c.c_ulonglong * 3)()
    if meter.n.nvmlDeviceGetMemoryInfo(meter.dev, c.byref(vram)) or not 0 <= vram[1] <= vram[0] or not vram[0]:
        raise SafetyStop("GPU memory telemetry unavailable")
    # MEMORYSTATUSEX and SYSTEM_POWER_STATUS, including unknown ACLineStatus.
    class Memory(c.Structure):
        _fields_ = [("length", c.c_uint32), ("load", c.c_uint32),
                    ("physical", c.c_uint64), ("free", c.c_uint64),
                    ("commit", c.c_uint64), ("headroom", c.c_uint64),
                    ("virtual", c.c_uint64 * 3)]
    mem = Memory(c.sizeof(Memory))
    power = (c.c_ubyte * 12)()
    k = c.WinDLL("kernel32", use_last_error=True)
    if not k.GlobalMemoryStatusEx(c.byref(mem)) or not k.GetSystemPowerStatus(c.byref(power)):
        raise c.WinError(c.get_last_error())
    return dict(cpu_c=round(cpu, 2), zone=zone, gpu_c=gpu, gpu_pct=util, watts=watts,
                ac=power[0] == 1, ram_gib=mem.free/GIB, commit_gib=mem.headroom/GIB,
                vram_gib=vram[1]/GIB, disk_gib=shutil.disk_usage(root or HERE).free/GIB)


def check(root, r, hot, running):
    """Pace handles normal cooling in the trainer. This is the independent trip."""
    hot = hot + 1 if r["cpu_c"] >= 95 else 0
    if hot >= 2 or r["gpu_c"] >= 68:
        reason = f"critical temperature: {r['zone']} {r['cpu_c']} C, GPU {r['gpu_c']} C"
        pace.thermal_stop(root, reason)
        raise SafetyStop(reason)
    if not r["ac"]:
        raise SafetyStop("AC power lost or unknown")
    for key, minimum, start in (("ram_gib", 1.15, 1.5), ("commit_gib", 1., 3.),
                                ("vram_gib", .5, 2.), ("disk_gib", 1., 2.)):
        if running and r[key] < minimum:
            raise SafetyStop(f"low {key}: {r[key]:.2f}")
        if not running and r[key] < start:
            return hot, key
    if not running and (r["gpu_c"] > 56 or r["gpu_pct"] > 55 or r["cpu_c"] >= 90):
        return hot, "cooling"
    return hot, None


@contextmanager
def awake():
    """A thread-scoped system request. Display sleep and power plans are unchanged."""
    set_state = c.WinDLL("kernel32", use_last_error=True).SetThreadExecutionState
    set_state.argtypes, set_state.restype = [c.c_uint32], c.c_uint32
    continuous, system_required = 0x80000000, 1
    if not set_state(continuous | system_required):
        raise c.WinError(c.get_last_error())
    try:
        yield
    finally:
        set_state(continuous)


@contextmanager
def exclusive():
    import msvcrt
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        yield


class _Basic(c.Structure):
    _fields_ = [("time_limits", c.c_int64 * 2), ("flags", c.c_uint32),
                ("working_set", c.c_size_t * 2), ("process_limit", c.c_uint32),
                ("affinity", c.c_size_t), ("priority", c.c_uint32), ("schedule", c.c_uint32)]


class _Extended(c.Structure):
    _fields_ = [("basic", _Basic), ("io", c.c_uint64 * 6), ("memory", c.c_size_t * 4)]


@contextmanager
def child_tree(root, cmd, env, remaining):
    """Assign the suspended venv launcher before it can spawn Python or Jackdaw."""
    import _winapi as win
    import msvcrt
    k = c.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = c.c_void_p
    job = c.c_void_p(k.CreateJobObjectW(None, None))
    if not job:
        raise c.WinError(c.get_last_error())
    process = thread = timer = None
    try:
        limits = _Extended()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)):
            raise c.WinError(c.get_last_error())
        with open(os.devnull, "rb") as stdin, (root / "console.log").open("ab") as out:
            h_in, h_out = [msvcrt.get_osfhandle(f.fileno()) for f in (stdin, out)]
            for handle in (h_in, h_out):
                os.set_handle_inheritable(handle, True)
            si = subprocess.STARTUPINFO(dwFlags=win.STARTF_USESTDHANDLES, hStdInput=h_in,
                    hStdOutput=h_out, hStdError=h_out, lpAttributeList={"handle_list": [h_in, h_out]})
            flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS | 4  # suspended
            process, thread, pid, _ = win.CreateProcess(
                cmd[0], subprocess.list2cmdline(cmd), None, None, True, flags, env, str(HERE), si)
        if not k.AssignProcessToJobObject(job, c.c_void_p(process)):
            err = c.WinError(c.get_last_error())
            win.TerminateProcess(process, 1)
            raise err
        # Bound even a stalled sensor read or an unresponsive trainer.
        left = remaining()
        if left <= 0:
            raise SafetyStop("deadline before launch")
        timer = threading.Timer(left, k.TerminateJobObject, (job, 124))
        timer.daemon = True
        timer.start()
        if k.ResumeThread(c.c_void_p(thread)) != 1:
            raise c.WinError(c.get_last_error())

        def poll():
            return (None if win.WaitForSingleObject(process, 0) == win.WAIT_TIMEOUT
                    else win.GetExitCodeProcess(process))

        yield pid, poll
    finally:
        if timer is not None and timer.ident is not None:
            timer.cancel()
            timer.join()
        win.CloseHandle(job.value)
        if thread is not None:
            win.CloseHandle(thread)
        if process is not None:
            win.WaitForSingleObject(process, 5000)
            win.CloseHandle(process)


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
    root = args.run_dir.resolve()
    with exclusive():
        root.mkdir(parents=True, exist_ok=True)
        if stopped(root):
            raise SystemExit("stop marker present")
        s = session(root, args.seconds)
        cpus = share_desktop()
        with awake():
            return supervise(root, s, cpus)


if __name__ == "__main__":
    raise SystemExit(main())
