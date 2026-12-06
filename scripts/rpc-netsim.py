#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Shaping, counting and fault-injecting TCP proxy for llama.cpp GGML RPC.

Sits between a coordinator and one ggml-rpc-server. Each direction is a
serial link: a chunk leaves at max(arrival + one_way_delay, link_free) and
holds the link for len/bandwidth. That models a switched gigabit hop well
enough to see whether a split is latency- or bandwidth-bound; it does not
model TCP slow start or loss. No root, no tc/netem needed.

Client->server bytes are parsed with the RPC request framing
(cmd u8 | size u64 | payload) so traffic is attributed to commands. The
response direction is counted as a total.

Fault injection: --drop-after-cmds N closes both sides after the Nth request
(a mid-session worker loss); --refuse closes every new connection at once.
On exit (SIGTERM/SIGINT) the counters are written as JSON to --stats.
"""

import argparse
import asyncio
import json
import signal
import struct
import time

CMD_NAMES = [
    "ALLOC_BUFFER", "GET_ALIGNMENT", "GET_MAX_SIZE", "BUFFER_GET_BASE", "FREE_BUFFER",
    "BUFFER_CLEAR", "SET_TENSOR", "SET_TENSOR_HASH", "GET_TENSOR", "COPY_TENSOR",
    "GRAPH_COMPUTE", "GET_DEVICE_MEMORY", "INIT_TENSOR", "GET_ALLOC_SIZE", "HELLO",
    "DEVICE_COUNT", "GRAPH_RECOMPUTE", "MEMSET_TENSOR", "SET_TENSOR_2D", "GET_TENSOR_2D",
    "COMM_INIT", "COMM_ALLREDUCE", "COMM_FREE",
]  # order of enum rpc_cmd at llama.cpp RPC proto 8.0.1


def cmd_name(c):
    return CMD_NAMES[c] if c < len(CMD_NAMES) else f"CMD_{c}"


class Link:
    """One direction of a shaped link."""

    def __init__(self, mbps, owd_s):
        self.bps = mbps * 1e6 / 8 if mbps > 0 else 0
        self.owd = owd_s
        self.free_at = 0.0

    def release_time(self, n, now):
        start = max(now, self.free_at)
        self.free_at = start + (n / self.bps if self.bps else 0)
        return self.free_at + self.owd


class RequestParser:
    """Incremental parser for client->server request framing."""

    def __init__(self, stats):
        self.buf = b""
        self.need_payload = 0
        self.cur = None
        self.stats = stats

    def feed(self, data):
        done = 0
        while data:
            if self.need_payload:
                take = min(self.need_payload, len(data))
                self.need_payload -= take
                self.stats["cmd_bytes"][self.cur] += take
                data = data[take:]
                continue
            self.buf += data
            data = b""
            if len(self.buf) < 9:
                break
            cmd, size = struct.unpack("<BQ", self.buf[:9])
            self.cur = cmd_name(cmd)
            self.stats["cmd_count"][self.cur] = self.stats["cmd_count"].get(self.cur, 0) + 1
            self.stats["cmd_bytes"].setdefault(self.cur, 0)
            self.stats["cmd_bytes"][self.cur] += 9
            self.need_payload = size
            data, self.buf = self.buf[9:], b""
            done += 1
        return done


async def pump(reader, writer, link, on_data, closed):
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            if on_data(data):
                break
            delay = link.release_time(len(data), time.monotonic()) - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        closed.set()


async def handle(cr, cw, args, stats):
    stats["connections"] += 1
    if args.refuse:
        cw.close()
        return
    try:
        sr, sw = await asyncio.open_connection(args.upstream_host, args.upstream_port)
    except OSError:
        stats["upstream_failures"] += 1
        cw.close()
        return
    owd = args.rtt_ms / 2000.0
    up, down = Link(args.mbps, owd), Link(args.mbps, owd)
    parser = RequestParser(stats)
    closed = asyncio.Event()

    def on_up(data):
        stats["up_bytes"] += len(data)
        stats["requests"] += parser.feed(data)
        if args.drop_after_cmds and stats["requests"] >= args.drop_after_cmds:
            stats["dropped"] = True
            return True
        return False

    def on_down(data):
        stats["down_bytes"] += len(data)
        return False

    tasks = [asyncio.create_task(pump(cr, sw, up, on_up, closed)),
             asyncio.create_task(pump(sr, cw, down, on_down, closed))]
    await closed.wait()
    for w in (cw, sw):
        w.close()
    for t in tasks:
        t.cancel()


async def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--listen", default="127.0.0.1:0", help="host:port (loopback only by default)")
    ap.add_argument("--upstream", required=True, help="host:port of ggml-rpc-server")
    ap.add_argument("--mbps", type=float, default=0, help="per-direction goodput, 0 = unshaped")
    ap.add_argument("--rtt-ms", type=float, default=0)
    ap.add_argument("--drop-after-cmds", type=int, default=0)
    ap.add_argument("--refuse", action="store_true")
    ap.add_argument("--stats", help="write JSON counters here on exit")
    ap.add_argument("--port-file", help="write the bound port here once listening")
    args = ap.parse_args()
    args.upstream_host, port = args.upstream.rsplit(":", 1)
    args.upstream_port = int(port)
    host, lport = args.listen.rsplit(":", 1)

    stats = {"connections": 0, "requests": 0, "up_bytes": 0, "down_bytes": 0,
             "upstream_failures": 0, "dropped": False, "cmd_count": {}, "cmd_bytes": {},
             "mbps": args.mbps, "rtt_ms": args.rtt_ms}
    server = await asyncio.start_server(lambda r, w: handle(r, w, args, stats), host, int(lport))
    bound = server.sockets[0].getsockname()[1]
    if args.port_file:
        with open(args.port_file, "w") as f:
            f.write(str(bound))
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for s in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(s, stop.set)
    async with server:
        await stop.wait()
    if args.stats:
        with open(args.stats, "w") as f:
            json.dump(stats, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    asyncio.run(main())
