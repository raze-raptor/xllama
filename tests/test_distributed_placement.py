# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Placement optimiser and RPC proxy request parser (scripts/distributed-placement.py, rpc-netsim.py)."""

import importlib.util
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = load("placement", "distributed-placement.py")
N = load("netsim", "rpc-netsim.py")


class Placement(unittest.TestCase):
    model = P.Model(layers=40, layer_mib=200, kv_kib_per_tok=0, hidden=5120)

    def test_fits_locally_uses_no_worker(self):
        local = P.Device("pc", mem_mib=20000, read_gbs=50)
        remote = P.Device("x", mem_mib=20000, read_gbs=50, rtt_ms=0.5, mbps=800, endpoint="h:1")
        best = P.place([local, remote], self.model)
        self.assertEqual([d.name for d in best[3]], ["pc"])

    def test_capacity_forces_worker_and_args(self):
        local = P.Device("pc", mem_mib=4256, read_gbs=50)  # 20 layers + compute reserve
        remote = P.Device("x", mem_mib=8000, read_gbs=40, rtt_ms=0.5, mbps=800, endpoint="h:1")
        t, comp, hops, order, counts = P.place([local, remote], self.model)
        self.assertEqual(sum(counts), 40)
        self.assertGreater(hops, 0)
        args = P.llama_args(order, counts)
        self.assertEqual(args["rpc"], "h:1")
        self.assertEqual(args["n_gpu_layers"], 40 - counts[0])

    def test_no_fit(self):
        tiny = P.Device("pc", mem_mib=1000, read_gbs=50)
        self.assertIsNone(P.place([tiny], self.model))

    def test_slow_worker_excluded_when_not_needed(self):
        a = P.Device("fast", mem_mib=10000, read_gbs=60, rtt_ms=0.5, mbps=800, endpoint="a:1")
        b = P.Device("slow", mem_mib=10000, read_gbs=5, rtt_ms=0.5, mbps=800, endpoint="b:1")
        self.assertEqual([d.name for d in P.place([a, b], self.model)[3]], ["fast"])

    def test_throughput_balances_stages(self):
        a = P.Device("a", mem_mib=10000, read_gbs=40, rtt_ms=0.5, mbps=800, endpoint="a:1")
        b = P.Device("b", mem_mib=10000, read_gbs=40, rtt_ms=0.5, mbps=800, endpoint="b:1")
        counts = P.place([a, b], self.model, "throughput")[4]
        self.assertEqual(sorted(counts), [20, 20])


class RequestParser(unittest.TestCase):
    def test_split_frames_attributed(self):
        stats = {"cmd_count": {}, "cmd_bytes": {}}
        p = N.RequestParser(stats)
        data = struct.pack("<BQ", 6, 5) + b"abcde" + struct.pack("<BQ", 10, 0)
        n = sum(p.feed(data[i:i + 3]) for i in range(0, len(data), 3))
        self.assertEqual(n, 2)
        self.assertEqual(stats["cmd_count"], {"SET_TENSOR": 1, "GRAPH_COMPUTE": 1})
        self.assertEqual(stats["cmd_bytes"]["SET_TENSOR"], 14)

    def test_link_serialises(self):
        link = N.Link(mbps=8, owd_s=0.01)  # 1 MB/s
        self.assertAlmostEqual(link.release_time(1000, 0.0), 0.011)
        self.assertAlmostEqual(link.release_time(1000, 0.0), 0.012)


if __name__ == "__main__":
    unittest.main()
