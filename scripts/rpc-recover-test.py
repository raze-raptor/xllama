#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Drive rpc-recover: lose the worker mid-decode, restart it, check the coordinator
recovers in-process with tokens identical to the local reference.

--mode kill: SIGKILL the worker (socket closes). --mode hang: SIGSTOP it (socket stays
open, nothing answers); needs GGML_RPC_TIMEOUT_MS, which this script sets from --timeout-ms.

Build rpc-recover from docs/research/distributed/evidence/rpc-recover.cpp (command in
docs/research/distributed/coordinator-recovery.md). Loopback only. Prints a JSON receipt.
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_worker(bindir, port):
    p = subprocess.Popen([str(bindir / "ggml-rpc-server"), "-H", "127.0.0.1", "-p", str(port), "-t", "2"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return p
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("worker did not start")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--bindir", default=str(ROOT / "build/rpc/bin"))
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--kill-after", type=int, default=8)
    ap.add_argument("--mode", choices=("kill", "hang"), default="kill")
    ap.add_argument("--timeout-ms", type=int, default=0, help="GGML_RPC_TIMEOUT_MS for the coordinator")
    args = ap.parse_args()
    bindir = Path(args.bindir)
    port = free_port()
    worker = start_worker(bindir, port)
    errf = tempfile.TemporaryFile("w+")  # llama logs are large; a pipe would fill and block
    coord = subprocess.Popen([str(bindir / "rpc-recover"), args.model, f"127.0.0.1:{port}",
                              str(args.n), str(args.kill_after)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True,
                             env={**os.environ, "GGML_RPC_TIMEOUT_MS": str(args.timeout_ms)})
    events, result = [], None
    t0 = time.time()
    for line in coord.stdout:
        line = line.strip()
        events.append({"t": round(time.time() - t0, 2), "line": line[:80]})
        if line == "KILL":
            if args.mode == "hang":
                worker.send_signal(signal.SIGSTOP)
            else:
                worker.kill()
                worker.wait()
            coord.stdin.write("\n")
            coord.stdin.flush()
        elif line == "RESTART":
            worker.kill()  # a stopped worker still holds the port
            worker.wait()
            worker = start_worker(bindir, port)
            coord.stdin.write("\n")
            coord.stdin.flush()
        elif line.startswith("{"):
            result = json.loads(line)
    rc = coord.wait(120)
    worker.kill()
    errf.seek(0)
    err = [l for l in errf.read().splitlines() if "RPC" in l or "lost" in l or "decode" in l]
    times = {e["line"].split()[0]: e["t"] for e in events}
    detect = round(times["LOST"] - times["KILL"], 2) if "LOST" in times and "KILL" in times else None
    print(json.dumps({"mode": args.mode, "timeout_ms": args.timeout_ms, "detect_s": detect,
                      "coordinator_rc": rc, "events": events, "result": result, "log": err[-6:]}, indent=1))
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
