#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Worker capability endpoint for a coordinator: GET /caps returns JSON.

What a scheduler needs before it sends layers or a request here: RPC endpoint and
llama.cpp ref (protocol must match), ISA, devices, free memory, and whether the node
is willing to take work right now (cool, not swapping, not loaded).

  capabilities.py [--port 50053] [--bind 192.168.1.50]
  capabilities.py --self-test
Read-only, no auth: it publishes the same facts lscpu would. Bind a LAN address.
"""
import argparse
import glob
import json
import os
import socket
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.environ.get("BASTION_ROOT", "/opt/bastion")
MAX_TEMP_C = int(os.environ.get("BASTION_MAX_TEMP", "90000")) // 1000
ISA = ("avx2", "avx512f", "avx512_vnni", "avx512_bf16", "avx_vnni", "amx_tile")


def meminfo():
    m = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            m[k] = int(v.split()[0]) // 1024  # MiB
    return m


def temp_c():
    t = 0
    for z in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            t = max(t, int(open(z).read()) // 1000)
        except (OSError, ValueError):
            pass
    return t


def devices():
    """Device list per build, from llama-cli --list-devices. Cached: drivers don't hot-plug."""
    out = {}
    for build in ("cpu", "vulkan", "sycl"):
        cli = os.path.join(ROOT, build, "llama-cli")
        if not os.access(cli, os.X_OK):
            continue
        try:
            p = subprocess.run([cli, "--list-devices"], capture_output=True, text=True, timeout=30)
            out[build] = [l.strip() for l in (p.stdout + p.stderr).splitlines() if ":" in l and "MiB" in l]
        except (OSError, subprocess.TimeoutExpired) as e:
            out[build] = [f"error: {e}"]
    return out


def accepting(mem, temp, load1, ncpu):
    """Take new work only when it would not hurt the services already here."""
    swap_used = mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)
    reasons = []
    if temp >= MAX_TEMP_C:
        reasons.append(f"temp {temp}C")
    if load1 > ncpu * 0.75:
        reasons.append(f"load {load1:.1f}")
    if mem.get("MemAvailable", 0) < 1024:
        reasons.append("under 1 GiB available")
    if swap_used > 2048:
        reasons.append(f"swap {swap_used} MiB")
    return not reasons, reasons


def snapshot(devs):
    mem = meminfo()
    flags = next((l for l in open("/proc/cpuinfo") if l.startswith("flags")), "").split()
    ncpu = os.cpu_count() or 1
    load1 = os.getloadavg()[0]
    ok, why = accepting(mem, temp_c(), load1, ncpu)
    ref = ""
    try:
        ref = open(os.path.join(ROOT, "llama-ref.txt")).read().strip()
    except OSError:
        pass
    return {
        "node": socket.gethostname(),
        "role": "worker",
        "llama_cpp_ref": ref,
        "rpc_port": int(os.environ.get("PORT", "50052")),
        "isa": [f for f in ISA if f in flags],
        "cpus": ncpu,
        "mem_total_mib": mem["MemTotal"],
        "mem_available_mib": mem["MemAvailable"],
        "swap_used_mib": mem.get("SwapTotal", 0) - mem.get("SwapFree", 0),
        "temp_c": temp_c(),
        "load1": round(load1, 2),
        "devices": devs,
        "accepting": ok,
        "not_accepting_because": why,
    }


def serve(bind, port):
    devs = devices()

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/caps":
                self.send_error(404)
                return
            body = json.dumps(snapshot(devs)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    ThreadingHTTPServer((bind, port), H).serve_forever()


def self_test():
    ok, _ = accepting({"MemAvailable": 4000, "SwapTotal": 0, "SwapFree": 0}, 50, 1.0, 8)
    assert ok
    ok, why = accepting({"MemAvailable": 500, "SwapTotal": 8000, "SwapFree": 1000}, 95, 7.0, 8)
    assert not ok and len(why) == 4, why
    s = snapshot({})
    assert s["mem_total_mib"] > 0 and isinstance(s["accepting"], bool)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=50053)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    self_test() if a.self_test else serve(a.bind, a.port)
