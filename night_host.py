"""Shared Windows hardware checks and bounded child lifetime. No model dependencies."""
from contextlib import contextmanager
import ctypes as c
import os
from pathlib import Path
import shutil
import subprocess
import threading

import night_pace as pace


HERE = Path(__file__).resolve().parent
GIB = 2**30


class SafetyStop(RuntimeError):
    pass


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


class _Basic(c.Structure):
    _fields_ = [("time_limits", c.c_int64 * 2), ("flags", c.c_uint32),
                ("working_set", c.c_size_t * 2), ("process_limit", c.c_uint32),
                ("affinity", c.c_size_t), ("priority", c.c_uint32), ("schedule", c.c_uint32)]


class _Extended(c.Structure):
    _fields_ = [("basic", _Basic), ("io", c.c_uint64 * 6), ("memory", c.c_size_t * 4)]


@contextmanager
def child_tree(root, cmd, env, remaining):
    """Assign the suspended venv launcher before it can spawn any workers."""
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
