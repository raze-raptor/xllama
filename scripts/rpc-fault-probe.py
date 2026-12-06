#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Malformed-input and mismatch probe for ggml-rpc-server (llama.cpp RPC proto 8.x).

Starts one worker on 127.0.0.1, sends each malformed session, and after every
one checks that a well-formed client still gets HELLO + DEVICE_COUNT + memory.
Then starts a fake worker that answers HELLO with a wrong major version and
runs the coordinator (llama-completion --rpc) against it.

Prints a JSON receipt. Loopback only; never point it at a shared network.
"""

import argparse
import json
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HELLO, DEVICE_COUNT, GET_DEVICE_MEMORY, ALLOC_BUFFER, FREE_BUFFER, SET_TENSOR = 14, 15, 11, 0, 4, 6
CAPS = 24


def req(cmd, payload=b""):
    return struct.pack("<BQ", cmd, len(payload)) + payload


def recv_exact(s, n):
    buf = b""
    while len(buf) < n:
        part = s.recv(n - len(buf))
        if not part:
            raise ConnectionError("closed")
        buf += part
    return buf


def rsp(s):
    (n,) = struct.unpack("<Q", recv_exact(s, 8))
    return recv_exact(s, n)


def connect(port):
    s = socket.create_connection(("127.0.0.1", port), 5)
    s.settimeout(10)
    return s


def hello(s):
    s.sendall(req(HELLO, bytes(CAPS)))
    major, minor, patch = rsp(s)[:3]
    return f"{major}.{minor}.{patch}"


def healthy(port, host="127.0.0.1"):
    try:
        with socket.create_connection((host, port), 5) as s:
            s.settimeout(10)
            v = hello(s)
            s.sendall(req(DEVICE_COUNT))
            (count,) = struct.unpack("<I", rsp(s))
            s.sendall(req(GET_DEVICE_MEMORY, struct.pack("<I", 0)))
            free, total = struct.unpack("<QQ", rsp(s))
            return {"ok": True, "version": v, "devices": count, "free_mib": free >> 20,
                    "total_mib": total >> 20}
    except (OSError, ConnectionError, struct.error) as e:
        return {"ok": False, "error": str(e)}


def session(port, frames, expect_reply=False):
    """Send frames after a valid HELLO; report whether the server closed or answered."""
    with connect(port) as s:
        hello(s)
        for f in frames:
            s.sendall(f)
        try:
            data = rsp(s) if expect_reply else s.recv(1)
            return {"closed": data == b"", "reply": data.hex()[:64]}
        except (ConnectionError, socket.timeout) as e:
            return {"closed": True, "error": type(e).__name__}


CASES = {
    "unknown_command": [struct.pack("<BQ", 200, 0)],
    "hello_twice": [req(HELLO, bytes(CAPS))],
    "set_tensor_size_2^62": [struct.pack("<BQ", SET_TENSOR, 1 << 62)],
    "alloc_wrong_payload_size": [req(ALLOC_BUFFER, b"\x00" * 3)],
    "free_unknown_buffer": [req(FREE_BUFFER, struct.pack("<Q", 0xDEADBEEF))],
    "set_tensor_garbage": [req(SET_TENSOR, b"\xff" * 400)],
}


def fake_worker(port, major, stop):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen()
    srv.settimeout(0.2)
    while not stop.is_set():
        try:
            c, _ = srv.accept()
        except socket.timeout:
            continue
        with c:
            try:
                recv_exact(c, 9 + CAPS)
                body = bytes([major, 0, 0, 0]) + bytes(CAPS)
                c.sendall(struct.pack("<Q", len(body)) + body)
                time.sleep(0.2)
            except OSError:
                pass
    srv.close()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bindir", default=str(ROOT / "build/rpc/bin"))
    ap.add_argument("--model", help="GGUF for the version-mismatch coordinator run")
    ap.add_argument("--alloc-gib", type=float, default=64.0,
                    help="single ALLOC_BUFFER size to try (the pin has no worker-side cap)")
    ap.add_argument("--probe", metavar="HOST:PORT",
                    help="only check a running worker: version, devices, reported memory")
    args = ap.parse_args()
    if args.probe:
        host, port = args.probe.rsplit(":", 1)
        r = healthy(int(port), host)
        print(json.dumps(r))
        return 0 if r["ok"] else 1
    bindir = Path(args.bindir)
    port = free_port()
    worker = subprocess.Popen([str(bindir / "ggml-rpc-server"), "-H", "127.0.0.1", "-p", str(port)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        if healthy(port)["ok"]:
            break
        time.sleep(0.1)
    receipt = {"baseline": healthy(port), "cases": {}}
    for name, frames in CASES.items():
        receipt["cases"][name] = {"session": session(port, frames), "after": healthy(port),
                                  "worker_alive": worker.poll() is None}
    size = int(args.alloc_gib * 2**30)
    r = session(port, [req(ALLOC_BUFFER, struct.pack("<IQ", 0, size))], expect_reply=True)
    if r.get("reply"):
        ptr, got = struct.unpack("<QQ", bytes.fromhex(r["reply"]))
        r = {"accepted": got > 0, "remote_size_gib": got / 2**30,
             "pointer_is_raw_address": ptr > 0x10000}
    receipt["cases"][f"alloc_{args.alloc_gib:g}_gib"] = {"session": r, "after": healthy(port),
                                                        "worker_alive": worker.poll() is None}
    worker.terminate()
    worker.wait(10)

    if args.model:
        fport = free_port()
        stop = threading.Event()
        t = threading.Thread(target=fake_worker, args=(fport, 99, stop))
        t.start()
        r = subprocess.run([str(bindir / "llama-completion"), "-m", args.model, "-p", "hi", "-n", "1",
                            "-no-cnv", "--rpc", f"127.0.0.1:{fport}", "-ngl", "99"],
                           capture_output=True, text=True, timeout=60)
        stop.set()
        t.join()
        lines = [l for l in r.stderr.splitlines() if "mismatch" in l or "RPC" in l and "rror" in l]
        receipt["coordinator_version_mismatch"] = {"rc": r.returncode, "log": lines[:3]}
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    sys.exit(main())
