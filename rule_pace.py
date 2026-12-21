"""Pace short groups of CUDA launches and report real wall time, including cooling."""
import csv
import os
import time
from night_pace import Meter, stamp, write


class BatchPace:
    def __init__(self, root, log):
        self.root = root
        self.log = log
        self.meter = Meter()
        self.slow = False
        self.util = None
        self.temp = 0
        self.last_read = 0
        self.count = 0
        self.last = time.monotonic()
        self.started = self.last
        self.slept = 0
        self.gpu_log = root/"gpu.csv"
        self.stop = root.parent/"STOP.txt"
        self.deadline = float(os.environ["RULE_DEADLINE"])

    def sample(self, phase):
        now = time.monotonic()
        if now - self.last_read < 1:
            return
        self.last_read = now
        self.temp, use, power = self.meter.read()
        if self.temp >= 60:
            self.slow = True
        elif self.temp <= 53:
            self.slow = False
        self.util = use if self.util is None else self.util * .8 + use * .2
        fresh = not self.gpu_log.exists()
        with self.gpu_log.open("a", newline="") as f:
            w = csv.writer(f)
            if fresh:
                w.writerow(["time", "temp_c", "util_pct", "power_w", "phase", "cooling"])
            w.writerow([stamp(time.time()), self.temp, use, power, phase, int(self.slow)])

    def finished(self):
        return self.stop.is_file() or time.time() >= self.deadline

    def ready(self, guard, step):
        from resguard import ram_free_gb, commit_free_gb
        while not self.finished():
            self.sample("ready")
            if not self.slow and ram_free_gb() >= guard.min_ram_gb and commit_free_gb() >= guard.min_commit_gb:
                self.last = self.started = time.monotonic()
                self.slept = 0
                return True
            time.sleep(2)
        return False

    def gap(self, phase):
        import torch
        self.count += 1
        # Acting already synchronizes for the host simulator. Accumulate the
        # elapsed work and pace a group, not every hand and every micro-batch.
        if self.count % (8 if phase == "play" else 2):
            return
        if phase == "learn":
            torch.cuda.synchronize()
        start = time.monotonic()
        work = min(.60, start - self.last)
        self.sample(phase)
        while self.slow and not self.finished():
            time.sleep(1)
            self.sample("cool")
        duty = .64 if self.temp < 50 else max(.23, .64 - (self.temp-50)*.041)
        if self.util > 32:
            duty *= max(.6, 32/self.util)
        delay = work * (1/duty-1) - (time.monotonic()-start)
        if delay > 0:
            time.sleep(delay)
        self.last = time.monotonic()
        self.slept += self.last - start

    def checkpoint(self, save, step, update):
        elapsed = time.monotonic() - self.started
        if update == 1 or update % 16 == 0:
            save("latest.pt")
        write(self.root/"status.json", dict(state="training", pid=os.getpid(), updated=stamp(time.time()),
              step=step, update=update, update_s=round(elapsed, 3), pace_s=round(self.slept, 3),
              gpu_temp=self.temp, smoothed_gpu=round(self.util, 1)))
        fp = self.root/"timings.csv"
        new = not fp.exists()
        with fp.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["step","elapsed","pace"])
            w.writerow([step, elapsed, self.slept])
