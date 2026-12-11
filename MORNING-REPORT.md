# Morning report: overnight Xbox inference campaign (2026-12-11)

Branch `xboxai/upstream-merge-2026-12-11` (local, **not pushed**). Checklist and full log: `CAMPAIGN-CHECKLIST.md`.
Raw evidence: `docs/research/distributed/evidence/2026-12-11-campaign/` and `.../2026-12-10-xbox-perf/results/`.
All numbers are measured (3 reps after a warmup, median, temp 0, ~760-token prompt, 128 tokens, same harness as 2026-12-10) unless marked *estimate*.

## Headline

| spark-x26-4B Q4_K_M over RPC (Bastion client, Xbox worker holds every layer) | Decode tok/s | Prefill tok/s |
|---|---|---|
| Start of night (worker 0.1.0.15) | 14.05 | 40.8 |
| + GPU RMSNorm/ADD/MUL (segment ops) | 14.19 | 40.8 |
| + GPU GEGLU (0.1.0.19) | 15.48 | 43.1 |
| + GPU flash attention, KV cache in GPU-visible memory (0.1.0.21) | 17.26 | 43.6 |
| + GPU SET_ROWS, in-place outputs (0.1.0.22) | 17.75 | 45.1 |
| Stable build 0.1.0.25 | 17.70 | 45.0 |
| + 128-cell attention chunks (0.1.0.26) | 18.83 | 45.0 |
| + `-ctxcp 0` on the server | 18.67 | 52.7 |
| **+ Q8_0 aligned loads (0.1.0.32, final)** | **19.31** | **54.1** |

+37% decode, +33% prefill (40.8 -> 54.1). Spark-4B native on stock xllama was 13.65 tok/s, so the worker path is now 41% faster than stock for this model.
Correctness: greedy tokens match the CPU-only worker until step 54 through 0.1.0.25 and step 50 with the final attention kernel (yesterday's accepted build: 50); divergence is accumulation order. Reasoning (155), coding (valid is_prime) and the tool call match the CPU on the final build.

Distributed qwen3-14B (18 layers on the Xbox): 3.23 tok/s, unchanged (3.21 before). It is limited by Bastion: measured read bandwidth 21.5 GB/s, and Bastion's ~4.6 GB share of weights (*estimate*) caps it at ~4.6 tok/s whatever the Xbox does.

## Other models (same worker, segment off -> on, 3 reps)

| Model | Decode tok/s | Prefill tok/s |
|---|---|---|
| LFM2.5-1.2B Q4_0 | 39.13 -> **44.21** | 198 -> 213 |

For this model half of each token is the RPC round trip (GPU 10.5 ms, idle 11.7 ms), so native execution is the next big win, not more kernels.

## 8B MoE: target met

LFM2.5-8B-A1B (UD-IQ3_S, 32 experts, top-4), 3 reps, 128 tokens:

| | Decode tok/s | Prefill tok/s |
|---|---|---|
| Stock xllama native | 14.42 | 62 |
| Worker, experts on Xbox CPU (+ new IQ3_S kernel) | 14.75 | 72 |
| **Worker, experts on GPU (`moe=1`, + new IQ2_S kernel)** | **20.73** | 62 |

How: `MUL_MAT_ID` is expanded into one 2D matmul per (token, selected expert); each expert slice moves to GPU memory on first use and its RAM pages are released (worker 3.6 GB, inside 4500 MiB). Per token now: GPU 28 ms, CPU 1.7 ms, network/idle 18 ms.
Correctness: first token divergence vs CPU at step 7 (log-prob error up to 0.3), the same order as this model's GPU drift before the change. The reasoning/coding/tool prompts run out of budget mid-reasoning on both CPU and GPU, so they do not settle it.
Next: prefill groups tokens per expert (expert-major, see below) instead of one GEMV per token.

## Why the 4B is stuck near 19 tok/s (measured)

Per token (52 ms): GPU kernels 29 ms, submit/fence overhead about 4 ms, network wait between Bastion and Xbox about 17 ms.
Moving the per-layer attention gate to the GPU (worker 0.1.0.48) cut GPU/CPU switches from 38 to 2 per token but did not change speed (19.29 tok/s), so switching was not a real cost; 30+ needs the server running on the Xbox itself so the 17 ms of network disappears (estimated ceiling ~34 tok/s with today's kernels).

## 35B runs without the PC: 4.09 tok/s

Qwen3.6-35B-A3B (IQ3_XXS, 13.2 GB): 12 of 40 layers on the Xbox GPU (experts on GPU, `moe=1`), 28 on Bastion, which pages part of the model from its SSD because it has 7.7 GB of RAM.
Decode 4.09 tok/s (runs 4.05 / 4.28 / 4.09), prefill about 30 tok/s, Xbox worker 4.4 GB (inside 4500 MiB). Answers are coherent on the reasoning, coding and tool prompts. Target is 10-15. Measured SSD reads during decode are only ~40 MB/s (~9 MB/token), so most experts are already served from Bastion's page cache: the limit is Bastion's CPU and memory bandwidth, not paging. Next: a smaller quant (needs Bastion disk space) or an SSD-aware expert cache.

## 35B expert routing and cache hit rates (measured)

Over ~510 decode tokens, the Xbox's 11 MoE layers used 2072 of 2816 experts. An LRU expert cache would hit: 21% at 5% of experts cached, 41% at 10%, 64% at 20%, 80% at 30%, 92% at 50%. Routing is broad, so an SSD- or network-backed expert cache needs to hold about half the experts before misses become rare.

## DeltaNet port: measured, deferred

35B profile (5.19 tok/s in a 256-token run, about 193 ms per token): the Xbox's 12 layers take 30-35 ms, of which CPU-side DeltaNet/short-conv and router ops are 6-14 ms. Bastion's 28 layers plus network take 130-150 ms. Porting DeltaNet to HLSL would save at most ~7% of the 35B's time, so it is deferred until more of the model runs on the Xbox.

## LFM2 2.6B and LFM3 1.7B (new models)

Weights on Bastion, running on the Xbox GPU through the worker (3 runs x 128 tokens):

| Model | Decode tok/s | Prefill tok/s | Worker memory | Parity vs CPU |
|---|---|---|---|---|
| LFM2-2.6B Q4_K_M | **33.85** | 104 | 1.7 GB | first difference at token 32, a near-tie |
| LFM3-1.7B Q4_K_M | **31.04** | 151 | 1.3 GB | first difference at token 55 |

Both clear 30 tok/s, but they are smaller than 4B; the 4B itself stays at 19.35.

## Prefix reuse and the checkpoint finding

llama-server makes a context checkpoint per request (default `-ctxcp 32`). Over RPC that copies the slot state back across the network: Bastion received **127 MB per request**, even for a 15-token prompt. With `-ctxcp 0` (spark-4B, 3 reps):

| | checkpoints on (default) | `-ctxcp 0` |
|---|---|---|
| New 760-token prompt: prefill tok/s | 45.0 | **52.7** |
| New 760-token prompt: TTFT | 16.9 s | **14.4 s** |
| Same 750-token prefix, new 15-token question: TTFT | 2.78 s | **0.37 s** |
| Decode tok/s | 18.83 | 18.67 (noise) |

Prefix reuse still works without checkpoints (only the 15 new tokens are processed). **Recommendation: add `-ctxcp 0` to every RPC cluster llama-server launch.** Scripts: `prefixperf.py`, `prefixnet.py` (byte counts).

## Structured JSON (P3)

`response_format` json_schema through the worker (spark-4B, 4 requests): with thinking on, the model spent all 256 tokens reasoning and returned empty content. With `chat_template_kwargs.enable_thinking=false`: 4/4 schema-valid, TTFT 0.70 s, ~20 tok/s, ~4.7 s per complete report. Script: `jsoncheck.py`. 

## Auth and admission (P3)

`--api-key` through the worker: no key or wrong key 401, right key 200, `/health` stays open. `-np 2`, 4 concurrent requests: 2 decode together at ~12 tok/s each (~24 tok/s aggregate, +25% over one request), the other 2 queue (no rejection), worst latency 23.9 s vs 12.6 s. Script: `authcheck.py`.

## Expert-major prefill (synthetic, P2)

`expert_major.c`, 128 experts, top-8, skewed routing: grouping a 512-token batch by expert reads 768 MiB of expert weights instead of 24.6 GiB (32x less; 64 tokens: 4.2x less), same outputs. CPU timing ratios (up to 7x) are inflated (the 1-token case, identical work, shows 3.6x), so only the byte counts are claimed. This is the order an SSD-streamed 35B must use for prefill; not yet in the worker.

## Newer llama.cpp (reviewed, not rebuilt)

130 commits ahead. The big one: upstream **moe-cache** (#33963 and follow-ups), an SSD-backed expert cache with direct I/O and a routing-replay tuner. That is the #481 design and the most credible path to a 35B MoE on the Xbox alone. Estimate (unmeasured): 10 tok/s needs a >= ~80% hit rate with ~3 GB of experts cached. Measuring the hit rate needs the 35B to run once on Citadel or Bastion (your approval). Details: `evidence/2026-12-11-campaign/llama-cpp-upstream-eval.md`.

## What was built (all opt-in, defaults unchanged)

- d3d12 backend "segment" ops (#753 knob `d3d12-segment.txt`): HLSL kernels for RMS_NORM, ADD/MUL with broadcast, SWIGLU/GEGLU, split-KV FLASH_ATTN_EXT decode (F16 K/V read in place), SET_ROWS F32->F16. Range-tracked UAV barriers. Matmul inputs written earlier in the same batch are quantized on the GPU instead of forcing a CPU flush.
- Worker cfg keys: `segment=1` (route those ops to the GPU), `kv_gpu_max_mb=512` (RPC buffers up to that size, i.e. KV cache and compute, live in D3D12_Host), `opprof=1` (per-op CPU timing). Backend phase and per-dispatch stats now print every 64 graphs.
- `scripts/dxil-header-sdk.py`: shader header generation with the installed SDK dxc (repo pins 1.9.2609, not installed; regenerate before upstreaming).

Fastest worker config: rpcworker.cfg `graph_cache_max=32; segment=1; kv_gpu_max_mb=512`, LocalState knobs `d3d12-segment.txt=1`, `d3d12-rope.txt=1`; Bastion `GGML_RPC_GRAPH_CACHE_MAX=32`.

## Rejected (measured, reverted or left off)

| Experiment | Result |
|---|---|
| LM head on Bastion (`-ot output\.weight=CPU`) | 2.88 tok/s |
| q8_0 KV cache | 10.85 tok/s, prefill 31.5 |
| n-gram speculation (ngram-simple 4/8) | 14.46 tok/s, 31% acceptance; 14.59 with -ctxcp 0 and batched GPU attention |
| Backend sampling `-bs` (again) | 12.04 tok/s: full-vocab ARGSORT + LOG on the worker CPU |
| First single-pass GPU attention kernel | 9.81 tok/s (rewritten as split-KV) |
| GQA-grouped attention kernel | 0.343 vs 0.305 ms/call, slower: attention is latency-bound, not bandwidth-bound |
| GPU RoPE alone | 17.31, noise (kept on: needed for the single run per layer) |

## Where the time goes now (spark-4B, per token, ~56 ms)

- Worker GPU ~39.5 ms: attention 11.0, Q4_K 9.5 (149 GB/s), Q6_K 5.1 (115 GB/s), Q8_0 attn_output 3.9 (99 GB/s), LM head 2.8, quantize + small ops ~2.2. GPU runs per token 145 -> 38.
- Worker CPU 0.4 ms.
- RPC: GET_TENSOR wait 48.9 ms = worker ~40 + ~8.5 ms network and the 600 KB logits; Bastion between tokens ~2.5 ms.

Attention after the 128-cell change was not re-profiled per dispatch. Next levers, in order: attention latency (more groups per head, parallel softmax), Q8_0/Q6_K kernel efficiency toward 140+ GB/s, logits transfer (F16 or on-worker top-k, needs an RPC protocol change on both ends). 30 tok/s on a 4B needs all three plus native execution (no RPC).

## Foundation items

- Upstream merge: origin/main 8457e8a5 (v1.13.0, #1189-#1205) merged cleanly; worker builds.
- #1205 audit: our 4500 MiB budget numbers come from one counter (WorkingSetSize), which already holds the D3D12 weights, and placed RPC source pages are decommitted. No double counting; earlier figures stand.
- Memory: spark-4B worker 3.35 GB; 14B at 18 layers 4.44 GB (within 4500 MiB).

## Blocked, needs your decision

1. **Xbox storage is full** (stock xllama holds ~30.5 GB of models, including two 3.8 GB Qwen3.5-9B IQ3 variants). Blocks: native-bench mode inside the worker, LFM2 2.6B / LFM3 1.7B benchmarks. Deleting one model would unblock it.
2. Pushed: clean branch `feat/d3d12-segment-kernels` on our fork (backend + shaders only). The research branch `xboxai/upstream-merge-2026-12-11` is pushed too (approved). No PR opened.
3. Citadel inspection/benchmark, large copies to Bastion (91% disk): not touched.

## Upstream contribution candidates (drafts only, nothing submitted)

- Segment kernels (RMS_NORM, ADD/MUL broadcast, GLU, SET_ROWS, split-KV flash attention decode) behind the existing #753 knob, with the range-tracked barrier rule and in-batch GPU quantize. Needs: regenerate headers with the pinned dxc, WARP segment-gate tests (#1144 style), tensor-census coverage, AI-assistance disclosure.
- `D3d12QuantCache::note_write` invalidating stale cached copies (small, general fix).
- RPC graph-cache cap (`GGML_RPC_GRAPH_CACHE_MAX`), llama.cpp upstream candidate.

## State left behind

- Stock xllama 1.12.0.2849 untouched and running (/health ok after the benchmarks). Worker 0.1.0.32 installed with the fast config above, stopped so stock has the console.
- No 32K tests, no Citadel access, no purchases, no credentials written anywhere.
