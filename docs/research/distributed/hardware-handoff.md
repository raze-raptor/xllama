# Hardware handoff for the local session

For the Claude Code session on the owner's network, which has the PC, Citadel, Bastion, the Series S and DevLink. The cloud session that wrote this had none of them. Branch: `claude/serene-galileo-m7dzdj` (the commit that adds this file; `git log -1 -- docs/research/distributed/hardware-handoff.md` gives it).

**There is no Xbox RPC worker to deploy yet.** The console steps below are the DC-1 network survey only. Steps H1 to H4 qualify the PC and homelab half of the cluster, which is what the console worker will join.

## Build

Linux workers and coordinator (Citadel, Bastion, or the PC under WSL):

```bash
git fetch origin claude/serene-galileo-m7dzdj && git checkout claude/serene-galileo-m7dzdj
git submodule update --init --recursive
./scripts/apply-llama-patches.sh
git -C llama.cpp apply ../patches/experimental/rpc-server-memory-budget.patch   # RPC lane only
cmake -S llama.cpp -B build/rpc -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_RPC=ON -DGGML_BACKEND_DL=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF
cmake --build build/rpc --target ggml-rpc-server llama-perplexity llama-completion llama-bench -j"$(nproc)"
```

Citadel: first check `grep -o -w avx2 /proc/cpuinfo | head -1`. If empty (Sandy/Ivy Bridge), configure with `-DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=ON -DGGML_AVX=ON`. A mismatched build dies with SIGILL, not a clear error.

Windows PC (Vega 56): same CMake options plus `-DGGML_VULKAN=ON` (Vulkan SDK installed), built with MSVC or clang-cl from a Developer prompt. All machines must build the **same commit with the same patches**: the RPC handshake is version-checked and a mismatch aborts the coordinator.

Expected outputs: `build/rpc/bin/{ggml-rpc-server,llama-perplexity,llama-completion,llama-bench}` (`.exe` on Windows).

## Network and security rules

- Bind workers to the LAN address, never `0.0.0.0` on a machine with a public interface, and never port-forward 50052.
- Firewall each worker so only the coordinator's address reaches the port, e.g. on Citadel: `sudo ufw allow from <PC-IP> to any port 50052 proto tcp`.
- Cap every worker: `GGML_RPC_MEM_BUDGET_MB` (the experimental budget patch). Citadel runs production containers, so 16000 is the ceiling.
- Stop workers when done. The protocol has no authentication; see [security.md](security.md).

## H1. Start workers

```bash
# Citadel
GGML_RPC_MEM_BUDGET_MB=16000 ./build/rpc/bin/ggml-rpc-server -H <citadel-LAN-IP> -p 50052 -t 16
# Bastion
GGML_RPC_MEM_BUDGET_MB=4000 ./build/rpc/bin/ggml-rpc-server -H <bastion-LAN-IP> -p 50052 -t 4
```

Health check from the PC, one per worker (HELLO, device count, reported memory, which with the experimental budget patch is the budget):

```bash
python3 scripts/rpc-fault-probe.py --probe <citadel-IP>:50052
```

Expected: `{"ok": true, "version": "8.0.1", "devices": 1, "free_mib": 16000, "total_mib": 16000}`. The probe opens and closes one connection; the worker serves one client at a time, so do not probe while a coordinator is connected.

## H2. Correctness on real machines, small model

Use the same Qwen2.5-0.5B Q8_0 file (SHA-256 in [host-experiments.md](host-experiments.md#setup)). Scenario file `lan.json`:

```json
[
  {
    "name": "citadel+bastion",
    "ngl": 99,
    "split": "12,12",
    "workers": [
      { "endpoint": "<citadel-IP>:50052" },
      { "endpoint": "<bastion-IP>:50052" }
    ]
  }
]
```

```bash
python3 scripts/rpc-experiment.py --model qwen05-q8.gguf --scenarios lan.json --out h2.json --text README.md
```

Pass: rc 0, `same_top_p` 100.0 and `mean_kld` below 1e-4 (CPU workers on different ISAs may differ slightly from the loopback 5e-5), `same_text_as_reference` true. The proxies only count bytes here (no shaping); the counts go in the receipt.

## H3. Vega as a local device plus homelab workers

Run on the PC with the Vulkan build. Get the placement first:

```bash
python3 scripts/distributed-placement.py docs/research/distributed/evidence/placement/cluster-sweep.json --sweep
```

Then run the chosen model, e.g. Qwen3.6-35B-A3B Q4_K_M, with the `rpc`, `tensor_split` and `n_gpu_layers` the optimiser printed for the row "PC+Vega+Citadel". For a model that does not fit on one machine the reference logits must come from a machine that holds it whole (Citadel at 32 GB, CPU): run `llama-perplexity --kl-divergence-base base.kld` there and pass `--base base.kld` to `rpc-experiment.py`. Vulkan vs CPU logits will not be exact; record KLD and top-1 agreement and judge them against [ADR 0010](../../adr/0010-logit-parity-reference-spread.md).

Benchmarks: `llama-bench -m <model> --rpc <list> -ngl <n> -ts <split> -p 512 -n 128 -r 3 -o json`. Record decode tok/s next to the optimiser's estimate; the ratio calibrates `read_gbs` in the sweep file.

## H4. Failure and recovery

With H2 running, stop Bastion's worker mid-generation (Ctrl-C). Expected today: the coordinator aborts (SIGABRT). Restart the worker, rerun, confirm H2 passes again. This documents the gap rather than passing a gate.

## Console: DC-1 network survey only

Follows [platform.md](platform.md). Through DevLink: confirm the package is designated Game, capture a screenshot of the console home, and read `QueryVideoMemoryInfo` budget from the existing `xllama.log` lines after a normal model load. Network: run the LAN API (`api.flag`) and measure from the PC

```bash
for i in $(seq 50); do curl -s -o /dev/null -w '%{time_connect}\n' http://<xbox-IP>:<api-port>/health; done | sort -n | awk '{a[NR]=$1} END {print "p50",a[int(NR/2)],"p95",a[int(NR*0.95)]}'
```

TCP connect time is one RTT. That number replaces the 0.5 ms assumption in `cluster-sweep.json`. Bulk goodput needs a route that streams bytes; `/v1/models` is too small, so leave goodput as assumed until the worker exists.

## Diagnostics to collect

Every `rpc-experiment.py` JSON, worker stdout, `uname -a` / `lscpu` / `free -m` per Linux machine, `vulkaninfo --summary` on the PC, the exact model file SHA-256, and DevLink screenshots for console steps. Commit them under `docs/research/distributed/evidence/` in a new dated folder; label each as measured on the named machine.

## Rollback

Nothing here installs anything on the console or changes the shipping package. Stop the worker processes, remove the ufw rules (`sudo ufw delete allow from <PC-IP> to any port 50052 proto tcp`), delete `build/rpc`.
