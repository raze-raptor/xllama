#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# CPU vs iGPU vs hybrid llama.cpp benchmark with power and temperature per run.
#   bench.sh <label> <model.gguf>...
# label names the hardware state, e.g. 8g-3200-single or 12g-2400-flex; the RAM
# comparison is two labels fed to bench-summary.py. Each run starts cool.
# Env: REPS (3), PP (512), TG (128), SUSTAIN=1 adds a 1024-token decode per backend.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$here/common.sh"
label=${1:?usage: bench.sh <label> <model.gguf>...}
shift
(($#)) || { echo "no models given" >&2; exit 2; }
out=$BASTION_RESULTS/bench/$label
mkdir -p "$out"
"$here/probe.sh" "$out/probe" >/dev/null 2>&1 || true

# name|build|extra llama-bench args. Half offload is the hybrid CPU+iGPU split.
configs=(
    "cpu-t4|cpu|-t 4 -ngl 0"
    "cpu-t8|cpu|-t 8 -ngl 0"
    "vulkan-full|vulkan|-t 4 -ngl 99"
    "vulkan-half|vulkan|-t 4 -ngl 14"
    "sycl-full|sycl|-t 4 -ngl 99"
)
for m in "$@"; do
    mb=$(basename "$m" .gguf)
    for c in "${configs[@]}"; do
        IFS='|' read -r name build args <<<"$c"
        bin=$BASTION_ROOT/$build/llama-bench
        [[ -x $bin ]] || continue
        runs=("$name|-p ${PP:-512} -n ${TG:-128}")
        [[ ${SUSTAIN:-0} == 1 ]] && runs+=("$name-sustain|-p 0 -n 1024")
        for r in "${runs[@]}"; do
            IFS='|' read -r rn targs <<<"$r"
            tag=$mb.$rn
            wait_cool
            "$here/monitor.sh" "$out/mon-$tag.csv" &
            mon=$!
            echo "== $tag" >&2
            # shellcheck disable=SC2086 # args are word lists by design
            "$bin" -m "$m" $args $targs -r "${REPS:-3}" -o csv >"$out/run-$tag.csv" \
                2>"$out/log-$tag.txt" || echo "FAILED $tag (see log)" >&2
            kill "$mon" 2>/dev/null || true
            wait "$mon" 2>/dev/null || true
            (($(pkg_temp) > BASTION_MAX_TEMP)) && echo "WARN: $tag ended above max temp" >&2
        done
    done
done
python3 "$here/bench-summary.py" "$out"
