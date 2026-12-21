"""Strict CPU-only hardware temperature guard for the ESP worker.

Only CPU/package sensors are accepted.  GPU temperatures are deliberately
ignored because this worker does not run neural inference on the GPU.  If no
CPU sensor is readable, the guard never claims that the machine is safe: it
latches a fail-safe profile and the caller must use the stricter CPU duty cycle.
"""
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import time

HIGH_C = 68.0
LOW_C = 58.0
CRITICAL_C = 78.0
SAMPLE_S = 10.0
FAILSAFE_GAMES_PER_REST = 16
FAILSAFE_REST_S = 4.0
FAILSAFE_BATCH_COOLDOWN_S = 60.0


def _stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _parse_temperature_json(text):
    """Parse the JSON emitted by the CPU-only sensor probe."""
    text = (text or "").lstrip("\ufeff").strip()
    if not text:
        return None
    try:
        values = json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(values, list):
        values = [values]
    good = []
    for value in values:
        try:
            temp = float(value)
        except (TypeError, ValueError):
            continue
        if 1.0 <= temp <= 115.0:
            good.append(temp)
    return max(good) if good else None


def read_cpu_temperature(timeout=12.0):
    """Read the hottest readable CPU/package sensor, or return ``None``.

    LibreHardwareMonitor/OpenHardwareMonitor sensors are filtered to CPU,
    package, core, Tctl/Tdie and CCD names while explicitly excluding GPU,
    memory, drives, motherboard, PCH, ambient and board sensors.  ACPI thermal
    zones are included because they are the Windows platform/CPU thermal zones.
    No NVIDIA/GPU probe is ever issued here.
    """
    exe = shutil.which("powershell.exe")
    if not exe:
        return None
    script = r"""
$ErrorActionPreference='SilentlyContinue'
$v=@()
try {
  $v += Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature |
    ForEach-Object { [double]$_.CurrentTemperature / 10.0 - 273.15 }
} catch {}
foreach ($ns in @('root/LibreHardwareMonitor','root/OpenHardwareMonitor')) {
  try {
    $v += Get-CimInstance -Namespace $ns -ClassName Sensor |
      Where-Object {
        $_.SensorType -eq 'Temperature' -and
        ($_.Name -imatch 'CPU|Package|Core|Tctl|Tdie|CCD|SoC' -or
         $_.Identifier -imatch 'cpu|package|core|tctl|tdie|ccd|soc' -or
         $_.Parent -imatch 'CPU|Processor') -and
        -not ($_.Name -imatch 'GPU|VRAM|Graphics|Memory|Drive|HDD|SSD|NVMe|Motherboard|PCH|Ambient|Board')
      } | ForEach-Object { [double]$_.Value }
  } catch {}
}
$v | Where-Object { $_ -ge 1 -and $_ -le 115 } |
  ForEach-Object { [math]::Round($_,1) } | ConvertTo-Json -Compress
"""
    try:
        result = subprocess.run(
            [exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script],
            timeout=float(timeout), capture_output=True)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    temp = _parse_temperature_json(result.stdout.decode("utf-8", "replace"))
    if temp is not None:
        return temp
    return _read_typeperf_temperature(timeout=timeout)


def _parse_typeperf_output(text):
    """Parse typeperf CSV temperature values (units: 0.1 K) into Celsius."""
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    try:
        rows = list(csv.reader(lines))
    except csv.Error:
        return None
    good = []
    for row in rows[1:]:
        for cell in row[1:]:
            try:
                raw = float(cell)
            except (TypeError, ValueError):
                continue
            temp = raw / 10.0 - 273.15
            if 1.0 <= temp <= 115.0:
                good.append(temp)
    return max(good) if good else None


def _read_typeperf_temperature(timeout=12.0):
    """PDH fallback: typeperf thermal-zone counters, converted from 0.1 K."""
    exe = shutil.which("typeperf.exe") or shutil.which("typeperf")
    if not exe:
        return None
    counter = r"\Thermal Zone Information(*)\High Precision Temperature"
    try:
        result = subprocess.run(
            [exe, counter, "-sc", "1"],
            timeout=float(timeout), capture_output=True)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    try:
        text = result.stdout.decode("mbcs", "replace")
    except LookupError:
        text = result.stdout.decode("utf-8", "replace")
    return _parse_typeperf_output(text)


class ThermalGuard:
    def __init__(self, root, high=HIGH_C, low=LOW_C, critical=CRITICAL_C,
                 sample_s=SAMPLE_S, log=print):
        self.root = Path(root)
        self.high = float(high)
        self.low = float(low)
        self.critical = float(critical)
        self.sample_s = float(sample_s)
        self.log = log
        self.cooling = False
        self.critical_latched = False
        self.last_sample = 0.0
        self.last_temp = None
        self.in_cooldown = False
        self.reads = 0
        self.unavailable = 0
        self.sensor_unavailable = False
        self.degraded = False
        self.chunk_games = 64.0
        self.path = self.root / "thermal.csv"

    def read(self):
        """CPU-only worker: return a readable CPU/package temperature or None."""
        return read_cpu_temperature()

    def set_chunk_games(self, games):
        self.chunk_games = float(max(1, int(games)))

    def _record(self, temp, phase):
        fresh = not self.path.exists()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", newline="", encoding="utf8") as f:
                w = csv.writer(f)
                if fresh:
                    w.writerow(["time", "temp_c", "phase", "cooling", "sensor"])
                w.writerow([_stamp(), "" if temp is None else round(temp, 1),
                            phase, int(self.cooling),
                            "cpu" if temp is not None else "unavailable"])
        except OSError:
            pass

    def sample(self, phase="running", force=False):
        now = time.monotonic()
        if not force and now - self.last_sample < self.sample_s:
            return self.last_temp
        self.last_sample = now
        temp = self.read()
        self.last_temp = temp
        if temp is None:
            self.unavailable += 1
            self.sensor_unavailable = True
            # Latch the stricter duty profile for the rest of this process.
            self.degraded = True
            if self.unavailable == 1 or self.unavailable % 15 == 0:
                self.log(
                    "CPU thermal sensor unavailable; machine is NOT treated as safe. "
                    "Strict fail-safe profile required (2 threads, chunk=16, "
                    ">=4 s rest per 16 games, 60 s between batches).",
                    flush=True)
            self._record(None, phase)
            return None
        self.reads += 1
        self.sensor_unavailable = False
        was = self.cooling
        was_critical = self.critical_latched
        if temp >= self.critical:
            self.cooling = True
            self.critical_latched = True
            if not was_critical:
                self.log(f"Thermal EMERGENCY at {temp:.1f} C (>= {self.critical:.0f} C); "
                         f"pausing until <= {self.low:.0f} C", flush=True)
        elif temp >= self.high:
            self.cooling = True
        elif self.cooling and temp <= self.low:
            self.cooling = False
            self.critical_latched = False
        if self.cooling != was:
            self.log(f"Thermal guard cooling={int(self.cooling)} at {temp:.1f} C", flush=True)
        self._record(temp, phase)
        return temp

    def _sleep(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            time.sleep(min(1.0, max(0.0, end - time.monotonic())))

    def poll(self, phase="running"):
        temp = self.sample(phase)
        unavailable_waits = 0
        while self.cooling:
            if temp is None:
                unavailable_waits += 1
                if unavailable_waits == 1 or unavailable_waits % 6 == 0:
                    self.log(
                        "Thermal pause remains active while CPU sensor is unavailable; "
                        f"refusing to resume until a readable temperature <= {self.low:.0f} C",
                        flush=True)
            else:
                unavailable_waits = 0
                self.log(f"Thermal pause at {temp:.1f} C; waiting for <= {self.low:.0f} C",
                         flush=True)
            self._sleep(10.0)
            temp = self.sample(phase, force=True)
        return temp

    def before_chunk(self, phase="chunk"):
        return self.poll(phase)

    def after_chunk(self):
        if self.cooling:
            self.poll("chunk")
        if self.degraded or self.last_temp is None:
            rest = max(
                FAILSAFE_REST_S,
                (self.chunk_games / FAILSAFE_GAMES_PER_REST) * FAILSAFE_REST_S,
            )
        else:
            rest = 0.5
        self._sleep(rest)


def cool_between_batches(root, seconds=None, log=print):
    """Cool down between batches while respecting a STOP.txt file."""
    root = Path(root)
    guard = ThermalGuard(root, log=log)
    guard.sample("between-batches", force=True)
    if seconds is None:
        seconds = FAILSAFE_BATCH_COOLDOWN_S if guard.degraded else 30.0
    end = time.monotonic() + seconds
    while time.monotonic() < end and not (root / "STOP.txt").exists():
        time.sleep(min(2.0, max(0.0, end - time.monotonic())))
    return guard