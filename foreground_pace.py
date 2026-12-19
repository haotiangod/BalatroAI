"""Explicit, step-limited foreground experiments on a shared Windows desktop."""
import ctypes as c
import os
import time

from night_pace import Pace, stamp, write


def physical_groups():
    """Windows processor-core masks, including both SMT siblings. Single group only."""
    if os.name != "nt" or (os.cpu_count() or 0) > 64 or c.sizeof(c.c_void_p) != 8:
        raise RuntimeError("foreground experiments require one Windows x64 processor group")

    class Info(c.Structure):
        _fields_ = [("mask", c.c_size_t), ("relation", c.c_int), ("detail", c.c_ulonglong*2)]

    query = c.WinDLL("kernel32", use_last_error=True).GetLogicalProcessorInformation
    size = c.c_uint()
    if query(None, c.byref(size)) or c.get_last_error() != 122:
        raise c.WinError(c.get_last_error())
    data = (Info * (size.value // c.sizeof(Info)))()
    if not query(data, c.byref(size)):
        raise c.WinError(c.get_last_error())
    return [tuple(i for i in range(64) if info.mask & (1 << i))
            for info in data if info.relation == 0]


def choose_cpus(groups, allowed):
    groups = sorted(tuple(g) for g in groups if g and set(g).issubset(allowed))
    if len(groups) < 3:
        raise RuntimeError("cannot reserve two full physical cores")
    return sorted(cpu for group in groups[2:6] for cpu in group)


def share_desktop():
    import psutil
    proc = psutil.Process()
    cpus = choose_cpus(physical_groups(), proc.cpu_affinity())
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc.cpu_affinity(cpus)
    if sorted(proc.cpu_affinity()) != cpus:
        raise RuntimeError("could not restrict training CPUs")
    return cpus


class ForegroundPace(Pace):
    """No temperature polling, per-microbatch synchronization or duty-cycle sleeps.

    The finite pilot supervisor owns the wall limit. Retain memory checks,
    stop markers and update accounting. This class is never used by night runs.
    """
    def __init__(self, root, log):
        import psutil
        self.root, self.log = root, log
        self.start = time.time()
        self.end = self.start + int(os.environ["NIGHT_SECONDS"])
        self.manual = False
        self.reset_gaps()
        proc = psutil.Process()
        cpus = sorted(proc.cpu_affinity())
        if cpus != [int(x) for x in os.environ["PILOT_CPUS"].split(",")] or (
                proc.nice() != psutil.BELOW_NORMAL_PRIORITY_CLASS):
            raise RuntimeError("child did not inherit CPU limits")
        write(root/"session.json", dict(start=self.start, deadline=self.end,
              cpus=cpus, priority="below", mode="foreground"))
        log(f"[foreground] CPUs {cpus}, below normal priority")

    def ready(self, guard, step):
        while not self.finished():
            reason = guard._short(guard.snapshot())
            if not reason:
                self.began = time.monotonic()
                return True
            self.log(f"[foreground] holding at {step}: {reason}")
            self.sleep(2.)
        return False

    def gap(self, phase):
        if self.finished():
            raise SystemExit(0)

    def checkpoint(self, save, step, update):
        if update == 1:
            save("latest.pt")
        write(self.root/"status.json", dict(updated=stamp(time.time()), pid=os.getpid(),
              step=step, seconds_per_update=time.monotonic()-self.began, state="training"))
