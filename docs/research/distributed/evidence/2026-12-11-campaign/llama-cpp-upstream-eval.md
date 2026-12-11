# Newer llama.cpp: what matters for the Xbox (2026-12-11)

Our submodule: 8642541b2 (v0.8.0). origin/master is 130 commits ahead (fetched 2026-12-11). Read-only review; nothing rebuilt yet.

## Relevant upstream changes

| Commit | Change | Why it matters here |
|---|---|---|
| ade310008 #33963, e58e01624 #34038, 4f70dda52 #34226 | **moe-cache**: most-used experts kept in device memory; misses uploaded, or read from disk with direct I/O when the model is larger than RAM; `scripts/moe-cache-tune.py` replays routing to predict t/s per cache size | The SSD-MoE design of #481, upstream. The route to a 35B MoE on the Xbox without the PC |
| b03a763b5 #34302 | rpc: do not run custom ops on the server | Correctness for our RPC worker; take on rebase |
| de96f03cd #34054 | rpc: forget cached graph uids when a buffer is freed | Same area as our `GGML_RPC_GRAPH_CACHE_MAX`; check overlap before upstreaming ours |
| 882eca0e0 #34101 | server: thin out old context checkpoints by min-step spacing | Same cost we measured (127 MB per request over RPC, `-ctxcp 0` fix); does not remove the per-request copy, `-ctxcp 0` still needed for RPC |
| 4f9c6e7bf #33868 | CUDA: fuse GDN conv state + prologue | Reference for a DeltaNet (GDN) HLSL port |

## 35B on the Xbox with moe-cache: feasibility (estimates, not measured)

Model on Bastion: qwen36-35b-a3b IQ3_XXS, 13.2 GB. Active per token ~3B params.

- Expert bytes read per token without a cache: ~1.1-1.3 GB (*estimate*: 3B active x ~3.06 bits, minus shared/attention weights kept resident).
- Xbox Series S internal NVMe raw ~2.4 GB/s (*published spec*, not measured from a UWP app). Cold: <= ~2 tok/s.
- Budget: 4500 MiB worker; resident non-expert weights + KV ~1.2 GB (*estimate*) leaves ~3 GB of expert cache = ~25% of ~12 GB of experts.
- 10 tok/s needs <= ~0.24 GB of misses per token at 2.4 GB/s => cache hit rate >= ~80% with 25% of experts cached. Routing skew of that size is plausible for chat/coding but **unmeasured**.

## Next steps (in order)

1. Measure routing and hit rate: `moe-cache-tune.py` replays routing for other cache sizes. Needs the 35B to run once somewhere with enough memory: Citadel (needs approval) or Bastion via direct I/O (7.7 GB RAM < 13.2 GB model; memory-intensive on a box running services: needs approval).
2. Rebase our llama.cpp fork patches (graph cache cap, rpc worker hooks) onto origin/master; rebuild Bastion and the worker; rerun the spark-4B matched benchmark.
3. Port the moe-cache miss path to the worker: experts in Xbox LocalState (needs storage), D3D12 device pool as the cache.
