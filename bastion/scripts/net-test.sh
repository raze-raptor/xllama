#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# Link quality between Bastion and a peer, sized to what RPC inference sends.
#   net-test.sh <peer> [rpc_port] [model.gguf]
# The peer runs `iperf3 -s`. With a model, also times llama-bench through the peer's
# ggml-rpc-server, which is the number that matters.
# Decode crosses the link with one activation row per token per boundary
# (n_embd x 4 bytes: 16 KiB for n_embd=4096), so RTT matters far more than Mbit/s.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$here/common.sh"
peer=${1:?usage: net-test.sh <peer> [rpc_port] [model.gguf]}
port=${2:-50052}
model=${3:-}
out=$BASTION_RESULTS/net/$peer-$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"
{
    for d in $(iw dev 2>/dev/null | awk '/Interface/{print $2}'); do
        echo "wifi $d: $(iw dev "$d" get power_save 2>&1)"
        iw dev "$d" link | grep -E 'signal|tx bitrate|rx bitrate'
    done
    for size in 56 16384; do
        echo "ping payload=$size"
        ping -c 100 -i 0.05 -s "$size" "$peer" | tail -2
    done
    echo "iperf3 bastion->peer"
    iperf3 -c "$peer" -t 10 | tail -3
    echo "iperf3 peer->bastion"
    iperf3 -c "$peer" -t 10 -R | tail -3
    if [[ -n $model ]]; then
        echo "llama-bench via rpc $peer:$port (all layers remote)"
        "$BASTION_ROOT/cpu/llama-bench" -m "$model" --rpc "$peer:$port" -ngl 99 \
            -p 128 -n 64 -r 2 -o md 2>&1 | grep -E '^\|'
    fi
} 2>&1 | tee "$out/net.txt"
