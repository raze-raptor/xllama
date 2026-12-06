#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Host experiment: one GGUF, a local reference, and the same model split over
loopback ggml-rpc-server workers behind rpc-netsim.py proxies.

For each scenario it records:
- numerics: llama-perplexity --kl-divergence against the local reference logits
  (mean KLD, top-1 agreement, max KLD) over a fixed text;
- greedy decode: llama-completion with temp 0, text equality with the
  reference and tok/s (prompt and generation);
- traffic: per-worker request/response bytes and per-command counts.

Workers run with -t threads and optional taskset CPU masks to emulate slower
peers. Everything binds to 127.0.0.1. Results are SIMULATED, never console data.
"""

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT = ("The quick brown fox jumps over the lazy dog. " * 4 +
        "In computing, distributed inference splits a neural network across machines. "
        "Each machine holds a contiguous range of transformer layers, receives the hidden "
        "state of the previous range, and forwards its own output. The coordinator samples "
        "the next token and the cycle repeats. ") * 12
PROMPT = "Explain in two sentences why the sky is blue."


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_port(port, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"port {port} never opened")


class Cluster:
    def __init__(self, bindir, workers, tmp):
        self.procs, self.proxies, self.endpoints = [], [], []
        for i, w in enumerate(workers):
            if w.get("endpoint"):  # an already running worker, e.g. on the LAN
                self._proxy(i, w, w["endpoint"], tmp)
                continue
            port = free_port()
            cmd = [str(bindir / "ggml-rpc-server"), "-H", "127.0.0.1", "-p", str(port),
                   "-t", str(w.get("threads", 1))]
            if w.get("cpus"):
                cmd = ["taskset", "-c", w["cpus"]] + cmd
            log = open(tmp / f"worker{i}.log", "w")
            env = dict(os.environ)
            if w.get("budget_mb"):
                env["GGML_RPC_MEM_BUDGET_MB"] = str(w["budget_mb"])  # patches/experimental/rpc-server-memory-budget.patch
            self.procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
            wait_port(port)
            self._proxy(i, w, f"127.0.0.1:{port}", tmp)

    def _proxy(self, i, w, upstream, tmp):
        """Counting (and optionally shaping) proxy on loopback in front of a worker."""
        pport = free_port()
        stats = tmp / f"proxy{i}.json"
        p = subprocess.Popen([sys.executable, str(ROOT / "scripts/rpc-netsim.py"),
                              "--listen", f"127.0.0.1:{pport}", "--upstream", upstream,
                              "--mbps", str(w.get("mbps", 0)), "--rtt-ms", str(w.get("rtt_ms", 0)),
                              "--drop-after-cmds", str(w.get("drop_after_cmds", 0)),
                              "--stats", str(stats)] + (["--refuse"] if w.get("refuse") else []))
        wait_port(pport)
        self.proxies.append((p, stats))
        self.endpoints.append(f"127.0.0.1:{pport}")

    def close(self):
        out = []
        for p, stats in self.proxies:
            p.send_signal(signal.SIGTERM)
            p.wait(10)
            out.append(json.loads(stats.read_text()) if stats.exists() else None)
        for p in self.procs:
            p.terminate()
            p.wait(10)
        return out


def run(cmd, timeout):
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r, time.time() - t


def kld(bindir, model, base, textfile, rpc, split, ngl, ctx, timeout, extra=()):
    cmd = [str(bindir / "llama-perplexity"), "-m", model, "-f", str(textfile), "-c", str(ctx),
           "-b", str(ctx), "-t", "2", "-v", "--kl-divergence-base", str(base)]
    if rpc is None:
        cmd += ["-ngl", "0"]
    else:
        cmd += ["--kl-divergence", "--rpc", rpc, "-ngl", str(ngl), *(["-ts", split] if split else []), *extra]
    r, dt = run(cmd, timeout)
    out = r.stdout + r.stderr
    res = {"rc": r.returncode, "seconds": round(dt, 2)}
    for key, pat in (("mean_kld", r"Mean\s+KLD:\s+([-\d.eE+]+)"),
                     ("max_kld", r"Maximum KLD:\s+([-\d.eE+]+)"),
                     ("same_top_p", r"Same top p:\s+([\d.]+)"),
                     ("ppl", r"Mean PPL\(Q\)\s*:\s*([\d.]+)")):
        m = re.search(pat, out)
        if m:
            res[key] = float(m.group(1))
    res.update(placement(out))
    if r.returncode != 0:
        res["tail"] = out[-1500:]
    return res


def gen(bindir, model, rpc, split, ngl, n, timeout, extra=()):
    cmd = [str(bindir / "llama-completion"), "-m", model, "-p", PROMPT, "-n", str(n),
           "--temp", "0", "--seed", "1", "-t", "2", "-c", "1024", "-no-cnv", "--no-warmup", "-v"]
    cmd += ["-ngl", "0"] if rpc is None else ["--rpc", rpc, "-ngl", str(ngl), *(["-ts", split] if split else []), *extra]
    r, dt = run(cmd, timeout)
    res = {"rc": r.returncode, "seconds": round(dt, 2), "text": r.stdout}
    for key, pat in (("prompt_tok_s", r"prompt eval time =.*?([\d.]+) tokens per second"),
                     ("gen_tok_s", r"\beval time =.*?runs.*?([\d.]+) tokens per second")):
        m = re.search(pat, r.stderr)
        if m:
            res[key] = float(m.group(1))
    res.update(placement(r.stderr))
    if r.returncode != 0:
        res["tail"] = r.stderr[-1500:]
    return res


def placement(log):
    """Last (real, not dry-run) offload line and buffer sizes per device."""
    off = re.findall(r"offloaded (\d+/\d+) layers", log)
    bufs = {}
    for dev, kind, mib in re.findall(r"(\S+)\s+(model|KV|compute) buffer size =\s+([\d.]+) MiB", log):
        if float(mib) > 0:
            bufs[f"{dev} {kind}"] = bufs.get(f"{dev} {kind}", 0) + float(mib)
    return {"offloaded": off[-1] if off else None,
            "buffers_mib": {k: round(v, 2) for k, v in bufs.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--bindir", default=str(ROOT / "build/rpc/bin"))
    ap.add_argument("--scenarios", required=True, help="JSON list of scenarios")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--text", help="KLD text file (default: a built-in paragraph)")
    ap.add_argument("--skip-kld", action="store_true")
    ap.add_argument("--base", help="existing --kl-divergence-base file (reference run elsewhere, "
                    "e.g. on a machine that holds the whole model); skips the local reference")
    ap.add_argument("--n-gen", type=int, default=48)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()
    bindir = Path(args.bindir)
    scenarios = json.loads(Path(args.scenarios).read_text())
    tmp = Path(tempfile.mkdtemp(prefix="rpcexp-"))
    textfile = tmp / "text.txt"
    textfile.write_text(Path(args.text).read_text() if args.text else TEXT)
    base = Path(args.base) if args.base else tmp / "base.kld"

    results = {"simulated": True, "model": os.path.basename(args.model), "ctx": args.ctx,
               "host": {"nproc": os.cpu_count()}, "scenarios": []}
    if args.base:
        results["reference"] = {"kld_base": str(base), "gen": {"text": None}}
    else:
        results["reference"] = {"kld_base": kld(bindir, args.model, base, textfile, None, None, 0,
                                                args.ctx, args.timeout),
                                "gen": gen(bindir, args.model, None, None, 0, args.n_gen, args.timeout)}
    ref_text = results["reference"]["gen"]["text"]
    for sc in scenarios:
        print(f"== {sc['name']}", flush=True)
        entry = {"name": sc["name"], "workers": sc["workers"], "ngl": sc["ngl"], "split": sc["split"]}
        for phase in (("gen",) if args.skip_kld else ("kld", "gen")):
            cl = Cluster(bindir, sc["workers"], tmp)
            rpc = ",".join(cl.endpoints)
            try:
                if phase == "kld":
                    entry["kld"] = kld(bindir, args.model, base, textfile, rpc, sc["split"],
                                       sc["ngl"], args.ctx, args.timeout, sc.get("extra", []))
                else:
                    g = gen(bindir, args.model, rpc, sc["split"], sc["ngl"], args.n_gen, args.timeout,
                            sc.get("extra", []))
                    g["same_text_as_reference"] = g["text"] == ref_text
                    entry["gen"] = g
            except subprocess.TimeoutExpired:
                entry[phase] = {"rc": "timeout"}
            entry[f"{phase}_traffic"] = cl.close()
        results["scenarios"].append(entry)
        print(json.dumps({k: v for k, v in entry.items() if "traffic" not in k}, default=str)[:600],
              flush=True)
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
