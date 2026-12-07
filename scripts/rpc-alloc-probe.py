#!/usr/bin/env python3
"""Measure how much a GGML RPC worker can really allocate: HELLO, then ALLOC_BUFFER in fixed steps
in ONE session until a refusal; closing the session frees everything (rpc_server destructor).
  rpc-alloc-probe.py HOST:PORT [--step-mib 256] [--max-mib 6000]"""
import argparse, json, socket, struct, time
HELLO, ALLOC = 14, 0
def rx(s, n):
    b = b""
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c: raise ConnectionError("closed")
        b += c
    return b
def call(s, cmd, payload=b""):
    s.sendall(struct.pack("<BQ", cmd, len(payload)) + payload)
    n = struct.unpack("<Q", rx(s, 8))[0]
    return rx(s, n)
ap = argparse.ArgumentParser(); ap.add_argument("ep"); ap.add_argument("--step-mib", type=int, default=256); ap.add_argument("--max-mib", type=int, default=6000)
a = ap.parse_args(); h, p = a.ep.rsplit(":", 1)
s = socket.create_connection((h, int(p)), timeout=60)
ver = call(s, HELLO, bytes(24)); total, steps, t0 = 0, [], time.time()
while total + a.step_mib <= a.max_mib:
    r = call(s, ALLOC, struct.pack("<IQ", 0, a.step_mib << 20))
    ptr, size = struct.unpack("<QQ", r[:16])
    if ptr == 0: break
    total += a.step_mib; steps.append(total)
s.close()
print(json.dumps({"version": ".".join(map(str, ver[:3])), "step_mib": a.step_mib, "allocated_mib": total,
                  "refused_at_mib": total + a.step_mib, "seconds": round(time.time() - t0, 2)}))
