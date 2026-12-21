#!/bin/sh
set -eu
cd "$(dirname "$0")"
{
    echo 'Balatro hardware check v1'
    uname -smr
    if [ -r /etc/os-release ]; then grep '^PRETTY_NAME=' /etc/os-release || true; fi
    if [ -r /proc/cpuinfo ]; then grep -m1 '^model name' /proc/cpuinfo || true; fi
    if [ -r /proc/meminfo ]; then grep -E '^(MemTotal|MemAvailable):' /proc/meminfo; fi
    df -Pk . | awk 'NR==2 {print "Free disk KiB:",$4}'
    if command -v lspci >/dev/null; then lspci | grep -Ei 'VGA|3D controller|Display controller' || true; fi
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,compute_cap --format=csv 2>/dev/null ||
        nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv || true
    fi
    if [ "$(uname -s)" = Darwin ]; then
        sysctl hw.memsize machdep.cpu.brand_string
        system_profiler SPDisplaysDataType | grep -Ei 'Chipset Model|VRAM|Metal Support' || true
    fi
    if command -v python3 >/dev/null; then python3 --version; fi
} | tee balatro-hardware.txt
