#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# Record what this machine can actually run: CPU ISA, DIMMs, GPU drivers and runtimes.
# Read-only. Run with sudo for DIMM speeds (dmidecode) and RAPL.
#   probe.sh [outdir]
set -uo pipefail
here=$(dirname "$0")
# shellcheck source=common.sh
. "$here/common.sh"
out=${1:-$BASTION_RESULTS/probe-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$out"
run() { # name, command...: save output, never abort the probe
    local name=$1
    shift
    { echo "\$ $*"; "$@" 2>&1; } >"$out/$name.txt" || true
}
have() { command -v "$1" >/dev/null; }

run uname uname -a
run os cat /etc/os-release
run lscpu lscpu
run meminfo cat /proc/meminfo
run swap swapon --show
run zram cat /sys/block/zram0/disksize
have dmidecode && run dimms dmidecode -t memory
run gpu-pci lspci -nnk -d ::0300
run drm ls -l /sys/class/drm
run kmod sh -c 'lsmod | grep -E "^(i915|xe) "'
have vulkaninfo && run vulkan vulkaninfo --summary
have clinfo && run opencl clinfo -l
have sycl-ls && run sycl sycl-ls
have docker && run docker docker stats --no-stream
run thermal sh -c 'grep . /sys/class/thermal/thermal_zone*/type /sys/class/thermal/thermal_zone*/temp'
run rapl sh -c 'grep . /sys/class/powercap/intel-rapl:0/constraint_*_power_limit_uw /sys/class/powercap/intel-rapl:0/name'
# shellcheck disable=SC2016 # expanded by the inner sh
run wifi sh -c 'iw dev 2>/dev/null; for d in $(iw dev 2>/dev/null | awk "/Interface/{print \$2}"); do iw dev "$d" get power_save; iw dev "$d" link; done'

# Summary: the facts that decide the build flags and the RAM plan.
flags=$(grep -m1 '^flags' /proc/cpuinfo)
isa=""
for f in avx2 avx512f avx512_vnni avx512_bf16 avx_vnni amx_tile; do
    [[ " $flags " == *" $f "* ]] && isa+="$f "
done
{
    echo "isa: ${isa:-none}"
    echo "mem_total_mib: $(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)"
    if [[ -s $out/dimms.txt ]] && grep -q 'Memory Device' "$out/dimms.txt"; then
        # Populated devices only: size, configured speed, form factor, locator.
        awk -F': ' '/^\tSize:/{s=$2} /^\tForm Factor/{f=$2} /^\tLocator/{l=$2}
            /^\tConfigured Memory Speed/{c=$2}
            /^$/{if (s!="" && s!~/No Module/) print "dimm:", l, s, f, c; s=c=f=l=""}' "$out/dimms.txt"
    else
        echo "dimm: unknown (run with sudo for dmidecode)"
    fi
    echo "gpu_driver: $(lspci -k -d ::0300 2>/dev/null | awk '/in use/{print $NF}')"
    echo "vulkan: $(grep -m1 deviceName "$out/vulkan.txt" 2>/dev/null | sed 's/.*= //' || true)"
    echo "opencl: $(grep -c Platform "$out/opencl.txt" 2>/dev/null || true) platform line(s)"
    echo "sycl: $(grep -c level_zero "$out/sycl.txt" 2>/dev/null || true) level_zero device(s)"
} | tee "$out/summary.txt"
echo "probe saved to $out" >&2
