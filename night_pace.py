"""Process-local, measured pacing for the quiet training run. Never changes driver settings."""
import csv
import ctypes as c
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time

_THERMAL = {"t": 0.0, "c": None, "zone": None}


class _PdhItem(c.Structure):
    _fields_ = [("szName", c.c_wchar_p), ("CStatus", c.c_ulong),
                ("doubleValue", c.c_double)]


def _pdh_thermal():
    """Fast in-process PDH sample; returns None so typeperf can be the fallback."""
    try:
        pdh = c.WinDLL("pdh")
        H = c.c_void_p
        U = c.c_ulong
        pdh.PdhOpenQueryW.argtypes = [c.c_wchar_p, c.c_size_t, c.POINTER(H)]
        pdh.PdhOpenQueryW.restype = c.c_long
        pdh.PdhAddCounterW.argtypes = [H, c.c_wchar_p, c.c_size_t, c.POINTER(H)]
        pdh.PdhAddCounterW.restype = c.c_long
        pdh.PdhCollectQueryData.argtypes = [H]
        pdh.PdhCollectQueryData.restype = c.c_long
        pdh.PdhGetFormattedCounterArrayW.argtypes = [
            H, U, c.POINTER(U), c.POINTER(U), c.c_void_p]
        pdh.PdhGetFormattedCounterArrayW.restype = c.c_long
        pdh.PdhCloseQuery.argtypes = [H]
        q = H()
        h = H()
        try:
            if pdh.PdhOpenQueryW(None, 0, c.byref(q)) != 0:
                return None
            path = r"\Thermal Zone Information(*)\High Precision Temperature"
            if pdh.PdhAddCounterW(q, path, 0, c.byref(h)) != 0:
                return None
            if pdh.PdhCollectQueryData(q) != 0:
                return None
            size, count = U(0), U(0)
            st = pdh.PdhGetFormattedCounterArrayW(
                h, 0x00000200, c.byref(size), c.byref(count), None)
            more = (st & 0xffffffff) == 0x800007d2
            if not more and st != 0:
                return None
            if size.value == 0 or count.value == 0:
                return None
            buf = c.create_string_buffer(size.value)
            if pdh.PdhGetFormattedCounterArrayW(
                    h, 0x00000200, c.byref(size), c.byref(count), buf) != 0:
                return None
            item = c.cast(buf, c.POINTER(_PdhItem))
            hot = zone = None
            for i in range(count.value):
                it = item[i]
                if it.CStatus not in (0, 1):
                    continue
                k = it.doubleValue / 10.0 - 273.15
                if 0.0 < k < 130.0 and (hot is None or k > hot):
                    hot, zone = k, "\\" + it.szName.lstrip("\\")
            return hot, zone
        finally:
            try:
                pdh.PdhCloseQuery(q)
            except Exception:
                pass
    except Exception:
        return None


def read_thermal(force=False, max_age=2.0):
    r"""Hottest ACPI thermal zone in Celsius (PDH fast path, typeperf fallback)."""
    now = time.monotonic()
    if not force and now - _THERMAL["t"] < max_age:
        return _THERMAL["c"], _THERMAL["zone"]
    res = _pdh_thermal()
    if res is not None and res[0] is not None:
        _THERMAL.update(t=now, c=res[0], zone=res[1])
        return res
    hot = None
    zone = None
    try:
        p = subprocess.run(
            ["typeperf", r"\Thermal Zone Information(*)\High Precision Temperature", "-sc", "1"],
            capture_output=True, timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        lines = [x for x in p.stdout.decode("mbcs", "replace").splitlines() if x.startswith('"')]
        if len(lines) >= 2:
            head = next(csv.reader([lines[0]]))
            row = next(csv.reader([lines[1]]))
            for name, val in zip(head[1:], row[1:]):
                try:
                    k = float(val) / 10.0 - 273.15
                except ValueError:
                    continue
                if 0.0 < k < 130.0 and (hot is None or k > hot):
                    hot = k
                    zone = name.split("(")[-1].split(")")[0]
    except Exception:
        hot = None
        zone = None
    _THERMAL.update(t=now, c=hot, zone=zone)
    return hot, zone

def stamp(t):
    return dt.datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


class ThermalStop(SystemExit):
    """Safety stop shared by the trainer and its supervisor."""


def stopped(root):
    return any((root/name).exists() for name in ("STOP", "STOP.txt", "thermal.flag"))


def thermal_stop(root, reason):
    """Latch the first cause even when supervisor and trainer stop together."""
    line = f"{stamp(time.time())} {reason}\n"
    for name in ("thermal.flag", "STOP.txt"):
        try:
            with (root/name).open("x", encoding="utf8") as f:
                f.write(line)
        except FileExistsError:
            continue
        if name == "thermal.flag":
            with (root/"thermal_stops.log").open("a", encoding="utf8") as f:
                f.write(line)


def checked_meter(root):
    try:
        return Meter()
    except (OSError, RuntimeError, AttributeError) as exc:
        thermal_stop(root, f"GPU telemetry unavailable: {exc}")
        raise ThermalStop("GPU telemetry unavailable") from exc


def readings(root, meter, *, force=False):
    try:
        gpu = meter.read()
        cpu, zone = read_thermal(force=force)
        if gpu[0] is None or not 1 <= gpu[0] <= 110:
            raise RuntimeError("missing GPU temperature")
        if cpu is None or not 0 < cpu < 98:
            raise RuntimeError(f"missing or critical CPU temperature {cpu}, zone={zone}")
    except (OSError, RuntimeError, AttributeError) as exc:
        thermal_stop(root, str(exc))
        raise ThermalStop(str(exc)) from exc
    return gpu, (cpu, zone)


def write(path,data):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,indent=2),encoding="utf8")
    tmp.replace(path)


class Meter:
    def __init__(self):
        self.n=c.WinDLL("nvml.dll",winmode=0x800)
        self.dev=c.c_void_p()
        if self.n.nvmlInit_v2() or self.n.nvmlDeviceGetHandleByIndex_v2(0,c.byref(self.dev)):
            raise RuntimeError("GPU telemetry unavailable")

    def read(self):
        t=c.c_uint()
        u=(c.c_uint*2)()
        p=c.c_uint()
        if (self.n.nvmlDeviceGetTemperature(self.dev,0,c.byref(t)) or
            self.n.nvmlDeviceGetUtilizationRates(self.dev,c.byref(u)) or not 1<=t.value<=110):
            raise RuntimeError("Invalid GPU telemetry")
        power=None if self.n.nvmlDeviceGetPowerUsage(self.dev,c.byref(p)) else round(p.value/1000.,2)
        return t.value,u[0],power


def duty(temp,util,power,cpu=None):
    # Fraction of host wall time spent working per small slice, not a device cap.
    base=.26
    if temp>=48:
        base=max(.07,base-(temp-48)*.017)
    if util>22:
        base*=max(.45,22/util)
    if power is not None and power>26:
        base*=max(.55,26/power)
    if cpu is not None:
        # TZ00 baseline measured on this laptop: 75-89 C idle-ish, 94-95 C with
        # four busy threads.  Thresholds are set against that measured baseline.
        if cpu>=90:
            base=min(base,.04)
        elif cpu>=84:
            base*=max(.12,1-(cpu-84)*.11)
    return max(.04,base)


def local_limit(cpu, adaptive, elapsed):
    """Keep the quiet profile by default. Ramp only when cool, never change trip points."""
    if not adaptive:
        return .05 if cpu < 75 else .03
    if cpu >= 78:
        return .03
    if cpu >= 75:
        return .06
    return .12 if elapsed < 90 else .26


def update_speed(rows, counts, elapsed, learn, play_rest, learn_rest):
    nonmove = rows - counts[0] - counts[2] - counts[4]
    active = elapsed - play_rest - learn_rest
    if not 0 <= nonmove <= rows or active <= 0 or not 0 <= learn_rest <= learn or play_rest < 0:
        raise ValueError("inconsistent training counters or timers")
    return dict(rows=rows, nonmove_rows=nonmove, update_s=elapsed,
                play_rest_s=play_rest, learn_rest_s=learn_rest,
                learn_excluding_rest_s=learn-learn_rest, nonmove_per_s=nonmove/elapsed,
                nonmove_per_active_s=nonmove/active)


class Pace:
    def __init__(self,root,log):
        self.root=root
        self.log=log
        self.meter=checked_meter(root)
        self.cooling=False
        self.last_sample=float("-inf")
        self.last_record=0.
        self.util=None
        self.power=None
        self.cpu_temp=None
        self.cpu_zone=None
        self.cpu_cooling=False
        self.quiet=os.environ.get("BALATRO_QUIET_START")=="1"
        self.last_cpu_hot=False
        self.fraction=.20
        self.phase="init"
        self.last_hour=0
        self.durations=[]
        self.duration=int(os.environ["NIGHT_SECONDS"])
        self.session=root/"session.json"
        self.adaptive=False
        self.ramp_start=time.monotonic()
        self.start=None
        self.end=None
        if self.session.exists():
            d=json.loads(self.session.read_text(encoding="utf8"))
            self.start=d["start"]
            self.adaptive=d.get("adaptive") is True
            self.end=d["deadline"]
            self.last_hour=int((time.time()-self.start)//3600)
        self.last=time.monotonic()
        self.manual=False
        self.reset_gaps()
        self.sample()

    def sample(self):
        now=time.monotonic()
        if now-self.last_sample<1:
            return
        self.last_sample=now
        (t,u,p),(cpu_c,cpu_zone)=readings(self.root,self.meter)
        self.util=u if self.util is None else self.util*.85+u*.15
        if p is not None:
            self.power=p if self.power is None else self.power*.8+p*.2
        self.cpu_temp=cpu_c
        self.cpu_zone=cpu_zone
        cpu_cool_prev=self.cpu_cooling
        high, low = (81, 74) if self.quiet else (90, 82)
        self.cpu_cooling=(cpu_c>=high) or (cpu_cool_prev and cpu_c>low)
        self.last_cpu_hot=cpu_c>=89
        self.fraction=duty(t,self.util,self.power,cpu_c)
        if self.quiet:
            self.fraction=min(self.fraction, local_limit(cpu_c, self.adaptive, now-self.ramp_start))
        previous=self.cooling
        self.cooling=t>=60 or (previous and t>54) or self.cpu_cooling
        if self.cooling!=previous or self.cpu_cooling!=cpu_cool_prev:
            self.log(f"[quiet] cooling={self.cooling} gpu={t}C cpu={cpu_c}C zone={cpu_zone}")
        if now-self.last_record>=5 or previous!=self.cooling:
            self.last_record=now
            path=self.root/"gpu.csv"
            fresh=not path.exists()
            with path.open("a",newline="") as f:
                w=csv.writer(f)
                if fresh:
                    w.writerow(["time","temp_c","util_pct","power_w","smoothed_util_pct","duty","phase","cooling","cpu_c","cpu_zone"])
                w.writerow([stamp(time.time()),t,u,p,round(self.util,1),round(self.fraction,3),self.phase,int(self.cooling),cpu_c,cpu_zone])

    def finished(self):
        self.manual = self.manual or stopped(self.root)
        return self.manual or (self.end is not None and time.time()>=self.end)

    def sleep(self,seconds):
        if self.end is not None:
            seconds=min(seconds,max(0.,self.end-time.time()))
        if seconds>0:
            time.sleep(seconds)

    def reset_gaps(self):
        self.gap_rest=0.0
        self.rest={"play": 0., "learn": 0.}

    def record_update(self, step, rows, counts, elapsed, learn):
        fields = update_speed(rows, counts, elapsed, learn, self.rest["play"], self.rest["learn"])
        path = self.root/"decision_speed.csv"
        with path.open("a", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=["global_step", *fields])
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(dict(global_step=step, **fields))

    def gap(self,phase):
        if self.finished():
            self.log("[quiet] stop or deadline during update")
            raise SystemExit(0)
        import torch
        torch.cuda.synchronize()
        work=min(.25,time.monotonic()-self.last)
        self.phase=phase
        self.sample()
        gap_t0=time.monotonic()  # CUDA completion and the initial meter read are work
        # Never resume a hot slice just because the deadline or burst timer expired.
        rest_until=None
        while self.cooling or self.last_cpu_hot:
            if self.finished():
                raise SystemExit(0)
            if not self.cooling:
                if rest_until is None:
                    rest_until=time.monotonic()+45.0
                if time.monotonic()>=rest_until:
                    break
            self.sleep(1)
            if self.finished():
                raise SystemExit(0)
            self.sample()
        self.sleep(work*(1/self.fraction-1))
        if self.finished():
            raise SystemExit(0)
        self.last=time.monotonic()
        self.rest[phase]+=max(0.,self.last-gap_t0)
        self.gap_rest=sum(self.rest.values())

    def ready(self,guard,step):
        if self.start is None:
            self.start=time.time()
            self.end=self.start+self.duration
            write(self.session,dict(start=self.start,deadline=self.end,seconds=self.duration,
                  started_local=stamp(self.start),end_local=stamp(self.end),initial_step=step))
            self.log(f"[quiet] {stamp(self.start)} to {stamp(self.end)}")
        warned=False
        from resguard import ram_free_gb,commit_free_gb
        while not self.finished():
            self.sample()
            if self.finished():
                return False
            if self.end-time.time() < max([35.,*(x*1.25 for x in self.durations[-5:])]):
                self.log("[quiet] waiting for the deadline, no new partial update")
                while not self.finished():
                    self.sleep(1.)
                    if not self.finished():
                        self.sample()
                return False
            if not self.cooling and ram_free_gb()>=guard.min_ram_gb and commit_free_gb()>=guard.min_commit_gb:
                self.last=time.monotonic()
                self.began=self.last
                return True
            if not warned:
                self.log(f"[quiet] holding: RAM {ram_free_gb():.2f}, commit {commit_free_gb():.2f}, cooling={self.cooling}")
                warned=True
            self.sleep(3.)
        return False

    def checkpoint(self,save,step,update):
        duration=time.monotonic()-self.began
        self.durations.append(min(90.,duration))
        hour=int((time.time()-self.start)//3600)
        if update==1 or hour>self.last_hour:
            save("latest.pt")
            if hour>self.last_hour and hour<10:
                save(f"hour-{hour:02d}.pt")
            self.last_hour=hour
        write(self.root/"status.json",dict(updated=stamp(time.time()),pid=os.getpid(),
              step=step,seconds_per_update=round(duration,2),deadline=stamp(self.end),
              gpu_smoothed=round(self.util,1),state="training"))


class FullPace(Pace):
    """Unpaced main-line trainer; the supervisor keeps emergency safety trips."""

    def __init__(self, root, log):
        self.root = root
        self.log = log
        self.session = root / "session.json"
        self.duration = int(os.environ["NIGHT_SECONDS"])
        self.start = None
        self.end = None
        self.last_hour = 0
        self.durations = []
        self.manual = False
        self.reset_gaps()
        if self.session.exists():
            d = json.loads(self.session.read_text(encoding="utf8"))
            self.start = d["start"]
            self.end = d["deadline"]
            self.last_hour = int((time.time() - self.start) // 3600)
        self.log("[full] unpaced training; emergency supervisor stays active")

    def finished(self):
        self.manual = self.manual or stopped(self.root)
        return self.manual or (self.end is not None and time.time() >= self.end)

    def sleep(self, seconds):
        if self.end is not None:
            seconds = min(seconds, max(0., self.end - time.time()))
        if seconds > 0:
            time.sleep(seconds)

    def gap(self, phase):
        if self.finished():
            self.log("[full] stop or deadline during update")
            raise SystemExit(0)

    def ready(self, guard, step):
        if self.start is None:
            self.start = time.time()
            self.end = self.start + self.duration
            write(self.session, dict(
                start=self.start, deadline=self.end, seconds=self.duration,
                started_local=stamp(self.start), end_local=stamp(self.end),
                initial_step=step, mode="full"))
            self.log(f"[full] {stamp(self.start)} to {stamp(self.end)}")
        from resguard import ram_free_gb, commit_free_gb
        warned = False
        while not self.finished():
            if self.end - time.time() < max([35., *(x * 1.25 for x in self.durations[-5:])]):
                self.log("[full] waiting for the deadline, no new partial update")
                while not self.finished():
                    self.sleep(1.)
                return False
            ram, commit = ram_free_gb(), commit_free_gb()
            if ram >= guard.min_ram_gb and commit >= guard.min_commit_gb:
                self.began = time.monotonic()
                return True
            if not warned:
                self.log(f"[full] holding: RAM {ram:.2f}, commit {commit:.2f}")
                warned = True
            self.sleep(3.)
        return False

    def checkpoint(self, save, step, update):
        duration = time.monotonic() - self.began
        self.durations.append(min(90., duration))
        hour = int((time.time() - self.start) // 3600)
        if update == 1 or hour > self.last_hour:
            save("latest.pt")
            if hour > self.last_hour and hour < 10:
                save(f"hour-{hour:02d}.pt")
            self.last_hour = hour
        write(self.root / "status.json", dict(
            updated=stamp(time.time()), pid=os.getpid(), step=step,
            seconds_per_update=round(duration, 2), deadline=stamp(self.end),
            state="training", mode="full"))
