#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Whole-layer placement for a GGML RPC pipeline across heterogeneous workers.

Input: a model shape (layer count, bytes per layer, KV bytes per token per
layer, hidden size) and a list of devices, each with a usable memory budget
(after its own reserve), an effective weight-read bandwidth and a network
link to the coordinator. Output: the contiguous layer ranges per device and
the --tensor-split / --rpc arguments for llama.cpp, with a per-token cost
breakdown.

Objective `latency` (single-stream decode): a token visits every stage in
turn, so time = sum of stage compute + every boundary crossing. Adding a
device only pays when the model would not fit otherwise or the device is
faster by more than its hop costs. Objective `throughput` (pipelined
requests): time per token = the slowest stage, hops overlapped.

Boundary model follows pinned GGML RPC: worker->worker tensors relay through
the coordinator (two legs, src_link + dst_link), coordinator<->worker is
one leg. Latency: RTT_PER_STAGE round trips per remote stage per token, fitted
on the loopback RPC sweep (evidence/rpc-host/qwen05-sweep.json: 4.4-5.6).
A device whose endpoint has no ':' is a local accelerator (e.g. Vulkan0):
no network cost, listed in the split but not in --rpc.

All outputs are ESTIMATES from the declared inputs.
"""

import argparse
import itertools
import json
import sys
from dataclasses import dataclass

MIB = 2**20
RTT_PER_STAGE = 5  # simulated fit, see module docstring


@dataclass(frozen=True)
class Device:
    name: str
    mem_mib: float        # usable for weights + KV + compute buffer
    read_gbs: float       # effective weight read GB/s in decode
    rtt_ms: float = 0.0   # to the coordinator; 0 for the coordinator itself
    mbps: float = 0.0     # goodput to the coordinator, 0 = local
    endpoint: str = ""    # host:port, empty for the coordinator
    compute_mib: float = 256.0  # compute buffer reserve on that device


@dataclass(frozen=True)
class Model:
    layers: int
    layer_mib: float       # quantised weights per repeating layer
    kv_kib_per_tok: float  # K+V per layer per token
    hidden: int
    act_bytes: int = 4     # F32 activations cross RPC boundaries in GGML
    ctx: int = 4096
    tokens: int = 1        # tokens per step (1 = decode)
    active_fraction: float = 1.0  # MoE: share of layer weights read per token


def layer_mib(m):
    return m.layer_mib + m.kv_kib_per_tok * m.ctx / 1024


def remote(dev):
    return ":" in dev.endpoint


def hop_s(dev, nbytes):
    """Bandwidth term of one transfer to or from the coordinator."""
    if not remote(dev) or not dev.mbps:
        return 0.0
    return nbytes * 8 / (dev.mbps * 1e6)


def stage_s(dev, m, n):
    return n * m.layer_mib * m.active_fraction * MIB / (dev.read_gbs * 1e9)


def evaluate(order, counts, m, objective):
    act = m.hidden * m.act_bytes * m.tokens
    comp, hops, stages = 0.0, 0.0, []
    prev = None
    for dev, n in zip(order, counts):
        if n == 0:
            continue
        c = stage_s(dev, m, n)
        # entering this stage: relay from previous remote via coordinator
        h = hop_s(dev, act) + (hop_s(prev, act) if prev is not None else 0)
        if remote(dev):
            h += RTT_PER_STAGE * dev.rtt_ms / 1000
        comp += c
        hops += h
        stages.append(c + h)
        prev = dev if remote(dev) else None
    if prev is not None:
        hops += hop_s(prev, act)  # back to the coordinator for the output head
    total = comp + hops if objective == "latency" else max(stages)
    return total, comp, hops


def split_counts(order, m):
    """Fill fastest-first within the given order's capacities; None if it does not fit."""
    caps = [max(0, int((d.mem_mib - d.compute_mib) // layer_mib(m))) for d in order]
    if sum(caps) < m.layers:
        return None
    counts = [0] * len(order)
    left = m.layers
    for i in sorted(range(len(order)), key=lambda i: -order[i].read_gbs):
        counts[i] = min(caps[i], left)
        left -= counts[i]
    return counts


def balance_counts(order, m):
    """Throughput objective: minimise the slowest stage under capacity (greedy water-fill)."""
    caps = [max(0, int((d.mem_mib - d.compute_mib) // layer_mib(m))) for d in order]
    if sum(caps) < m.layers:
        return None
    counts = [0] * len(order)
    for _ in range(m.layers):
        best = min((i for i in range(len(order)) if counts[i] < caps[i]),
                   key=lambda i: stage_s(order[i], m, counts[i] + 1))
        counts[best] += 1
    return counts


def place(devices, m, objective="latency", require=()):
    best = None
    for r in range(1, len(devices) + 1):
        for subset in itertools.combinations(devices, r):
            if any(n not in [d.name for d in subset] for n in require):
                continue
            for order in itertools.permutations(subset):
                if any(not d.endpoint for d in order[1:]) or any(
                        remote(a) and not remote(b) and b.endpoint for a, b in zip(order, order[1:])):
                    continue  # llama.cpp keeps non-offloaded layers first, on the coordinator
                counts = (split_counts if objective == "latency" else balance_counts)(order, m)
                if counts is None or 0 in counts:
                    continue
                t, comp, hops = evaluate(order, counts, m, objective)
                if best is None or t < best[0] - 1e-12:
                    best = (t, comp, hops, order, counts)
    return best


def llama_args(order, counts):
    """llama.cpp keeps the first (layers - n_gpu_layers) on the host CPU and spreads the
    offloaded tail over the RPC devices in --rpc order by --tensor-split proportion.
    With no host layers, n_gpu_layers = layers + 1 also moves the output head.
    """
    off = [(d, n) for d, n in zip(order, counts) if d.endpoint]
    local = sum(n for d, n in zip(order, counts) if not d.endpoint)
    ngl = sum(n for _, n in off)
    return {"rpc": ",".join(d.endpoint for d, _ in off if remote(d)),
            "devices": ",".join(d.endpoint for d, _ in off),
            "tensor_split": ",".join(str(n) for _, n in off),
            "n_gpu_layers": ngl + 1 if local == 0 else ngl}


def load(path):
    with open(path) as f:
        cfg = json.load(f)
    return Model(**cfg["model"]), [Device(**d) for d in cfg["devices"]]


def sweep(cfg, objective):
    """Markdown table: every model x device set in a sweep config."""
    devs = {d["name"]: Device(**d) for d in cfg["devices"]}
    rows = ["| Model | Devices offered | Fits | Placement (layers) | ms/token | net ms | tok/s |",
            "| --- | --- | --- | --- | ---: | ---: | ---: |"]
    for mname, mcfg in cfg["models"].items():
        m = Model(**mcfg)
        for sname, names in cfg["device_sets"].items():
            best = place([devs[n] for n in names], m, objective)
            if best is None:
                rows.append(f"| {mname} | {sname} | no | | | | |")
                continue
            t, _, hops, order, counts = best
            stages = ", ".join(f"{d.name} {n}" for d, n in zip(order, counts))
            rows.append(f"| {mname} | {sname} | yes | {stages} | {t * 1000:.0f} | {hops * 1000:.1f} | {1 / t:.1f} |")
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", help="JSON with 'model' and 'devices'")
    ap.add_argument("--objective", choices=("latency", "throughput"), default="latency")
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--sweep", action="store_true", help="config has models/device_sets; print a table")
    args = ap.parse_args(argv)
    if args.sweep:
        with open(args.config) as f:
            print(sweep(json.load(f), args.objective))
        return 0
    m, devices = load(args.config)
    if args.ctx:
        m = Model(**{**m.__dict__, "ctx": args.ctx})
    best = place(devices, m, args.objective)
    if best is None:
        print(json.dumps({"fits": False, "need_mib": m.layers * layer_mib(m),
                          "have_mib": sum(d.mem_mib - d.compute_mib for d in devices)}))
        return 1
    t, comp, hops, order, counts = best
    out = {"fits": True, "objective": args.objective, "estimate": True,
           "ms_per_token": round(t * 1000, 3), "compute_ms": round(comp * 1000, 3),
           "network_ms": round(hops * 1000, 3), "tok_s": round(1 / t, 2),
           "stages": [{"device": d.name, "layers": n} for d, n in zip(order, counts)],
           **llama_args(order, counts)}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
