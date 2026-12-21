"""Lightweight CPU-only readiness report for the ESP panel worker.

Never export machine names, paths or user identifiers. The report keeps the
original `balatro-readiness-v1` field set so the receiver still accepts older
environment reports; only the checks behind it changed (no torch, no GPU).
"""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

if __package__:
    from . import thermal
else:
    import thermal

SCHEMA = "balatro-readiness-v1"
TEXT = {"drive": 4, "python": 24, "numpy": 24, "gpu": 100, "runtime": 20,
        "status": 32, "network": 20, "schema": 32, "cuda_note": 96}
FLAGS = {"writable", "intact", "py_launcher", "uv", "simulator", "cpu", "x64"}
NUMBERS = {"free_mib", "ram_free_mib", "vram_free_mib", "vram_mib", "threads", "ram_mib"}
READY = {"CPU", "CUDA-sm61", "CUDA-sm75"}
STATUS = {"ready","package_error","disk_error","memory_low","architecture_error",
          "simulator_error","cpu_error","host_error"}
PROBE_SEEDS = ["ENV00001","ENV00002","ENV00003","ENV00004"]
PROBE_CAP = 64
LEGACY_CPU_NOTE = "CPU only (ESP)"
THERMAL_AVAILABLE_NOTE = "CPU only (ESP); CPU thermal sensor=available"
THERMAL_UNAVAILABLE_NOTE = "CPU only (ESP); CPU thermal sensor=unavailable"
VALID_CPU_NOTES = {"", LEGACY_CPU_NOTE, THERMAL_AVAILABLE_NOTE,
                   THERMAL_UNAVAILABLE_NOTE}


def thermal_sensor_available(env):
    """New reports must explicitly say available; legacy reports fail closed."""
    return isinstance(env, dict) and env.get("cuda_note") == THERMAL_AVAILABLE_NOTE


def verify(env, require_ready=False):
    if not isinstance(env,dict) or set(env) != TEXT.keys() | FLAGS | NUMBERS:
        raise ValueError("Unexpected environment fields")
    for k,limit in TEXT.items():
        if not isinstance(env[k],str) or len(env[k])>limit or not env[k].isprintable():
            raise ValueError("Bad diagnostic text")
    if any(type(env[k])!=bool for k in FLAGS) or any(type(env[k])!=int or not 0<=env[k]<2**40 for k in NUMBERS):
        raise ValueError("Bad diagnostic values")
    if env["cuda_note"] not in VALID_CPU_NOTES:
        raise ValueError("Bad CPU thermal sensor state")
    if (env["schema"]!=SCHEMA or env["status"] not in STATUS
            or env["network"] not in ("pending","offline","unconfirmed","verified")
            or env["runtime"] not in READY|{"unavailable"}):
        raise ValueError("Bad diagnostic state")
    if require_ready and env["status"] != "ready":
        raise ValueError("Machine was not ready")
    if env["status"] == "ready" and (env["runtime"] not in READY or not all(
            env[k] for k in ("x64","writable","intact","simulator","cpu"))):
        raise ValueError("Inconsistent environment check")


def resources(env, root):
    class Memory(ct.Structure):
        _fields_ = [("length",ct.c_uint32),("load",ct.c_uint32),
                    ("total",ct.c_uint64),("available",ct.c_uint64),("other",ct.c_uint64*5)]
    m = Memory()
    m.length = ct.sizeof(m)
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(m)):
        raise OSError("Memory check failed")
    env.update(ram_mib=m.total>>20,ram_free_mib=m.available>>20,
               free_mib=shutil.disk_usage(root).free>>20,threads=os.cpu_count() or 0)
    with tempfile.TemporaryDirectory(dir=root) as td:
        p = Path(td)/"write-test"
        p.write_bytes(b"OK")
        env["writable"] = p.read_bytes()==b"OK"


def nvidia(env):
    """Informational only: the ESP worker never runs on the GPU."""
    smi = Path(os.environ.get("SystemRoot",r"C:\Windows"))/"System32/nvidia-smi.exe"
    if not smi.is_file():
        return
    try:
        r = subprocess.run([str(smi),"--query-gpu=name,memory.total,memory.free,driver_version",
                            "--format=csv,noheader,nounits"], timeout=6, capture_output=True, check=True)
        name,total,free,driver = [s.strip() for s in r.stdout.decode("ascii","replace").splitlines()[0].split(",")]
        env.update(gpu=(name+" / "+driver)[:100],vram_mib=int(total),vram_free_mib=int(free))
    except (OSError,ValueError,IndexError,subprocess.SubprocessError):
        pass


def check(root, force_cpu=False):
    """Check disk, memory, package hashes, NumPy, simulator and a tiny ESP run."""
    del force_cpu  # kept for CLI compatibility; this worker is always CPU-only
    env = {**dict.fromkeys(TEXT,""),**dict.fromkeys(FLAGS,False),**dict.fromkeys(NUMBERS,0)}
    env.update(schema=SCHEMA, drive=root.drive[:2], python=sys.version.split()[0], x64=struct.calcsize("P")==8,
               runtime="unavailable", network="pending", status="host_error",
               py_launcher=bool(shutil.which("py.exe")),uv=bool(shutil.which("uv.exe")))
    try:
        env["status"]="disk_error"
        resources(env,root)
        sensor_temp = thermal.read_cpu_temperature()
        sensor_available = sensor_temp is not None
        if not env["writable"] or env["free_mib"]<32:
            return env
        if not env["x64"]:
            env["status"]="architecture_error"
            return env
        if env["ram_free_mib"]<256:
            env["status"]="memory_low"
            return env
        nvidia(env)
        env["status"]="package_error"
        files = json.loads((root/"files.json").read_text(encoding="utf8"))
        for name, digest in files.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError("Missing or damaged file: " + name)
        env["intact"]=True
        env["status"]="simulator_error"
        if __package__:
            from . import sidecar
        else:
            import sidecar
        np=sidecar.np
        env["numpy"]=np.__version__
        rows, stats = sidecar.run_esp(PROBE_SEEDS, threads=2, chunk=len(PROBE_SEEDS), step_cap=PROBE_CAP)
        if ([r["seed"] for r in rows]!=PROBE_SEEDS or stats["illegal"]
                or any(not 1<=r["steps"]<=PROBE_CAP or not 1<=r["final_ante"]<=8 for r in rows)):
            raise ValueError("Simulator failed")
        env["simulator"]=True
        env["status"]="cpu_error"
        env.update(
            cpu=True, runtime="CPU",
            cuda_note=THERMAL_AVAILABLE_NOTE if sensor_available else THERMAL_UNAVAILABLE_NOTE,
        )
        env["status"]="ready"
    except Exception as exc:
        print("Check failed:",str(exc)[:200])
    return env


def check_and_send(root, offline=False, force_cpu=False):
    env = check(root,force_cpu)
    verify(env)
    print("Disk",env["drive"],env["free_mib"],"MiB free. RAM",env["ram_free_mib"],"MiB free.")
    print("Portable Python",env["python"],"NumPy",env["numpy"],"Simulator",env["simulator"])
    print("Environment:",env["status"],"Compute:",env["runtime"],env["cuda_note"], flush=True)
    if not thermal_sensor_available(env):
        print("CPU thermal sensor unavailable: strict fail-safe duty is mandatory.", flush=True)
    if offline:
        env["network"]="offline"
    else:
        try:
            if __package__:
                from . import bridge
            else:
                import bridge
            bridge.send(root,json.dumps(env).encode(),label="Environment")
            env["network"]="verified"
        except (EOFError,OSError,ValueError,ImportError) as exc:
            env["network"]="unconfirmed"
            print("No connection to receiver. Local output will be kept.",str(exc)[:120])
    (root/"environment.json").write_text(json.dumps(env,indent=2),encoding="utf8")
    print("Network:",env["network"],"Report: environment.json",flush=True)
    return env