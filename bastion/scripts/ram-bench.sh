#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# One RAM configuration's numbers: DIMM layout, raw bandwidth, then the LLM bench.
#   sudo -E ram-bench.sh <label> <model.gguf>...
# Run once before the upgrade (8g-3200-single), once after (12g-2400-flex), then
#   bench-summary.py ~/bastion-results/bench/8g-3200-single ~/bastion-results/bench/12g-2400-flex
# Stop the heavy Docker services first or both runs measure their noise.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$here/common.sh"
label=${1:?usage: ram-bench.sh <label> <model.gguf>...}
out=$BASTION_RESULTS/bench/$label
mkdir -p "$out"
"$here/probe.sh" "$out/probe" | grep -E 'dimm|mem_total'
# 1 thread shows per-core reach; 4 threads approach the controller limit, which is
# what decode sees. sysbench reuses one block per thread, so 1M blocks sit in
# cache and read ~4x too high (seen in testing); 256M per thread forces DRAM.
for th in 1 4; do
    for op in read write; do
        wait_cool
        sysbench memory --threads="$th" --memory-block-size=256M --memory-total-size=64G \
            --memory-oper="$op" --memory-access-mode=seq run |
            awk -v t="$th" -v o="$op" '/transferred/{gsub(/[(]/,""); print o, "threads=" t, $(NF-1), "MiB/s"}'
    done
done | tee "$out/membw.txt"
shift
(($#)) && "$here/bench.sh" "$label" "$@"
