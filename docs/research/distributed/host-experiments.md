# Host RPC experiments and network model, 2026-12-06

**All rows are [sim] or [cloud]: one 4-vCPU x86-64 cloud VM, no GPU, loopback TCP.** Workers are `ggml-rpc-server` processes on the same host; links are shaped by `scripts/rpc-netsim.py`, not by a physical network. No number here is an Xbox, Vega or homelab measurement.

## Setup

- llama.cpp 8642541 with patches 0001, 0004 to 0007 plus the experimental budget patch; standalone CMake build, `GGML_RPC=ON`, AVX2, Release (commands in [hardware-handoff.md](hardware-handoff.md#build)).
- Model: `Qwen2.5-0.5B-Instruct` Q8_0, 24 layers, hidden 896, vocab 151936, SHA-256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`.
- Reference: same binary, `-ngl 0`, no RPC.
- Numerics: `llama-perplexity --kl-divergence` against the reference's saved logits (full vocabulary, every position). Text: the repository README (ppl 12.9) or a built-in paragraph (ppl 1.04).
- Decode: `llama-completion`, temp 0, seed 1, 48 or 64 tokens; text compared byte for byte.
- Raw JSON: [`evidence/rpc-host/`](evidence/rpc-host/). Scenario files sit beside each result.

## Numerical correctness [sim]

Every successful split, 1 to 3 workers, any split ratio, shaped or not, with or without the output head on the coordinator and with budget-driven automatic splits:

| Metric                     | Result             |
| -------------------------- | ------------------ |
| Mean KLD vs reference      | 0.0 (printed −0.0) |
| Max KLD over all positions | 3.6e-5 to 5.2e-5   |
| Top-1 token agreement      | 100 %              |
| Greedy text identical      | yes, all 18 runs   |

The residual max KLD is the same for one worker as for three, so it comes from the RPC device path changing kernel batching, not from the split. Matched CPU arithmetic was expected to be exact; this confirms the transport loses nothing. A mixed GPU arm will not be exact and needs the [ADR 0010](../../adr/0010-logit-parity-reference-spread.md)-style tolerance.

## Speed and traffic [sim]

Reference decode on this host: 20.9 to 23.5 tok/s (variance between runs is ±10 %).

| Scenario (`qwen05-run1.json`, `qwen05-sweep.json`) |              Decode tok/s |     Prefill tok/s |
| -------------------------------------------------- | ------------------------: | ----------------: |
| 1 worker, all layers, unshaped                     |                      21.1 |              95.6 |
| 2 workers 12/12, unshaped                          |                      24.0 |              88.6 |
| 2 workers, 800 Mbit/s, RTT 0 / 1 / 2 / 5 ms        | 18.3 / 15.2 / 13.1 / 10.2 | 75 / 56 / 53 / 41 |
| 2 workers, RTT 10 ms                               |                       7.6 |              31.4 |
| 2 workers, 100 Mbit/s, RTT 0                       |                       9.4 |                44 |
| coordinator 8 + 2 workers, 1 thread each, GbE      |                      11.1 |              43.6 |
| 3 workers 12/8/4, last on 100 Mbit/s 5 ms          |                       6.4 |              32.1 |

Per generated token, each worker receives one `GRAPH_RECOMPUTE` and serves one `GET_TENSOR`, plus small `SET_TENSOR` inputs. The worker that owns the output head returns the full logit row: 151936 × 4 B = **608 KB per token**. Moving the head to the coordinator (`-ot "token_embd|output=CPU"`) cut that worker's download from 38.9 MB to 3.2 MB over 64 tokens (`qwen05-head.json`). On this 4-core host the coordinator then competed for cores and decode slowed, so the time effect is not measured; the byte saving is.

### Fit: about five round trips per remote stage per token

From the RTT sweep: extra time per token ÷ (workers × RTT) = 5.6 (1 ms), 5.5 (2 ms), 4.4 (5 ms). The proxy delays every chunk by the one-way delay, so this counts sequential exchanges, which is what a real link charges. `scripts/distributed-placement.py` uses `RTT_PER_STAGE = 5`.

### Failure behaviour [cloud]

| Case (`qwen05-faults.json`, `fault-probe.json`)          | Coordinator                          | Worker                                  |
| -------------------------------------------------------- | ------------------------------------ | --------------------------------------- |
| Worker connection cut after 600 requests (mid-decode)    | SIGABRT at `ggml-rpc.cpp:688`, 3.6 s | survives, accepts next client           |
| Worker refuses connections                               | SIGABRT at `ggml-rpc.cpp:433`, 0.2 s | n/a                                     |
| Worker reports version 99.0.0                            | SIGABRT after "version mismatch"     | n/a                                     |
| Split larger than a 150 MiB worker budget (budget patch) | clean load error, rc 1               | survives                                |
| Six malformed sessions                                   | n/a                                  | closes that connection, serves the next |

Reconnection works only by starting a new coordinator; worker state is per connection, so the new session re-uploads weights (or hits the `-c` cache).

## Network model for the target cluster [estimate]

Per token, a whole-layer pipeline over N remote stages costs

`t = Σ stage_compute + N · 5 · RTT + Σ boundary_bytes / goodput`

with boundary bytes = hidden × 4 B (F32 activations), doubled for a worker-to-worker boundary because it relays through the coordinator, plus 4 B × vocab if the last stage owns the head.

| Quantity at decode                          | Qwen3.6-35B-A3B (hidden 2048, vocab 248320) | Qwen3-32B (hidden 5120, vocab 151936) |
| ------------------------------------------- | ------------------------------------------: | ------------------------------------: |
| One boundary                                |                                       8 KiB |                                20 KiB |
| Logit row if the head is remote             |                                     970 KiB |                               593 KiB |
| Wire time of one boundary at 800 Mbit/s     |                                     0.08 ms |                                0.2 ms |
| 5 RTT at an assumed 0.5 ms switched-GbE RTT |                                      2.5 ms |                                2.5 ms |
| Prefill of 2048 tokens, one boundary        |                              16 MiB, 0.17 s |                        40 MiB, 0.42 s |

Gigabit bandwidth is not the limit for decode; round-trip count is. At 5 tok/s (200 ms/token) a remote stage costs about 1 % in latency. At 25 tok/s three remote stages cost ~20 %. Prefill is the only phase where bandwidth shows. **800 Mbit/s goodput and 0.5 ms RTT are assumptions** until DC-1 measures them on the console ([hardware-handoff.md](hardware-handoff.md)).

Model upload is the other bandwidth cost: a 3 GB Xbox share at ~100 MB/s is ~30 s per coordinator start, every start, because worker state is per connection. The worker-side cache fixes that once its disk budget is checked.

## Not tested here

Physical links, TCP under loss, Wi-Fi, GPU backends (Vulkan, D3D12), more than 4 cores of real parallelism, models above 0.5B, KV-heavy long contexts, MoE expert traffic.
