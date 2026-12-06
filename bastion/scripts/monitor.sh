#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# Sample temperature, clocks, package power, memory and swap once a second to CSV.
#   monitor.sh out.csv [seconds]     (seconds=0 runs until killed)
# Package power needs read access to RAPL energy_uj (root on recent kernels).
set -euo pipefail
here=$(dirname "$0")
# shellcheck source=common.sh
. "$here/common.sh"
out=${1:?usage: monitor.sh out.csv [seconds]}
dur=${2:-0}
rapl=/sys/class/powercap/intel-rapl:0/energy_uj
gpu=""  # i915 exposes gt_cur_freq_mhz; the xe driver uses the tile path
for f in /sys/class/drm/card*/gt_cur_freq_mhz /sys/class/drm/card*/device/tile0/gt0/freq0/act_freq; do
    [[ -r $f ]] && { gpu=$f; break; }
done
echo "epoch,temp_c,cpu_mhz_avg,gpu_mhz,pkg_w,mem_avail_mib,swap_used_mib,load1" >"$out"
prev_e=$(cat "$rapl" 2>/dev/null || echo 0)
prev_t=$(date +%s.%N)
n=0
while ((dur == 0 || n < dur)); do
    sleep 1
    now=$(date +%s.%N)
    e=$(cat "$rapl" 2>/dev/null || echo 0)
    # energy_uj wraps; a negative delta reads as blank rather than a wrong number
    w=$(awk -v e="$e" -v p="$prev_e" -v a="$now" -v b="$prev_t" \
        'BEGIN{d=e-p; if (e==0 || d<0) print ""; else printf "%.2f", d/1e6/(a-b)}')
    mhz=$(awk '/cpu MHz/{s+=$4;n++} END{if(n) printf "%.0f", s/n}' /proc/cpuinfo)
    g=$([[ -n $gpu ]] && cat "$gpu" || echo)
    read -r avail swap < <(awk '/MemAvailable/{a=$2} /SwapTotal/{t=$2} /SwapFree/{f=$2}
        END{printf "%d %d\n", a/1024, (t-f)/1024}' /proc/meminfo)
    t=$(pkg_temp)
    echo "${now%.*},$((t / 1000)),$mhz,$g,$w,$avail,$swap,$(cut -d' ' -f1 /proc/loadavg)" >>"$out"
    prev_e=$e
    prev_t=$now
    n=$((n + 1))
done
