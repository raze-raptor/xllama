# Spark-X2.6-4B memory & speed projection — 32K / 128K / 400K

Built from **local logs only** (`spark32k.log` + the 128K run captured in-session). Spark-X2.6-4B Q4_K_M, GGUF 3,379 MiB. **[M]** measured, **[E]** estimated from the measured scaling.

## Why long context is even plausible: sliding-window attention
Spark uses **sliding-window attention (window 512) in 27 of 36 layers; only 9 are full-attention**. So KV splits two ways:
- **Full-attention KV scales with context** (9 layers): f16 **0.0352 MiB/tok** [M@32K], q8 **0.0187 MiB/tok** [M@128K].
- **Sliding-window KV is capped** at the 512 window (27 layers): ~**108 MiB** f16 / **57 MiB** q8, *constant* regardless of context. [M]
- Runtime buffers ≈ 157 + 0.00196·n_ctx MiB (fit to 221 MiB@32K / 414 MiB@128K). [M]

## Memory needed (MiB) — total, and fit vs the budgets
Budgets: **Xbox alone** ≤ 4992 (measured allocatable; OS limit 5120, our cap 4500). **Xbox + Bastion** ≤ ~8000 combined usable (Xbox 4500 cap + Bastion ~3500 available [M]).

| Context | Cache | Weights | KV cache | Buffers | **Total** | Xbox alone (≤4992) | Xbox+Bastion (≤~8000) |
|---|---|--:|--:|--:|--:|---|---|
| 32K | FP16 | 3379 | 1260 | 221 | **4860** [M] | **FITS** (tight) | fits |
| 32K | Q8 | 3379 | 669 | 221 | **4269** [E] | **FITS** | fits |
| 128K | FP16 | 3379 | 4716 | 414 | **8509** [E] | no (+3517) | no (+509) |
| 128K | Q8 | 3379 | 2505 | 414 | **6298** [M] | no (+1306) | **fits** |
| 400K | FP16 | 3379 | 14508 | 960 | **18847** [E] | no (+13855) | no (+10847) |
| 400K | Q8 | 3379 | 7707 | 960 | **12046** [E] | no (+7054) | no (+4046) |

### Correction — stock xllama's GPU path does NOT use sliding-window KV [M, 2026-12-07]
The table above is for **our split (RPC) tree**, which caps the sliding-window layers' KV. **Stock
xllama on the Xbox GPU allocates full KV for every layer**, measured live: context ≈ **0.145 MB/tok**
(288 MB @2K → 2304 MB @16K), i.e. total ≈ **3610 + 0.145·n_ctx MB**. Admission (measured, 5120 MB app limit):

| n_ctx | stock GPU needs | fits ≤5120? |
|--:|--:|---|
| 8192 | ~4730 MB (peak 4715 [M]) | **yes** |
| 10240 | 5026 MB | no |
| 16384 | 5914 MB | no |
| 32768 | ~8345 MB | no |
| 409600 | ~62,800 MB | nowhere near |

**So the Xbox GPU standalone caps at ~8–9K native context** — the 30,438-token prompt will not load there;
16K+ is refused with *"insufficient memory… over the 5120 MB app limit."* The **split tree** (sliding-window KV)
is what reaches 32K. GPU = speed on small context; split = capacity. Different tools, confirmed again.

**Per-machine at 32K f16 split [M]:** Xbox 1547 w + 692 KV + 103 buf = **2342**; Bastion 1826 w + 568 KV + 118 buf = **2512** (Bastion peak RSS was 4.37 GB incl. mmap'd file pages during weight upload — the *allocation* need is ~2.5 GiB).

## What this says about 400K
- **32K** fits a single machine (even the Xbox alone, q8). This is the GPU-run target.
- **128K** needs the split *and* a q8 cache (6.3 GB) — f16 overflows the combined budget. Xbox alone can't hold 128K at any cache.
- **400K** does **not** fit even the split: q8 needs **~12 GB vs ~8 GB usable** (+4 GB over). FP16 is hopeless (~19 GB).
- The only lever that gets 400K near the two-machine budget is a **smaller KV cache**: q4_0 KV ≈ half of q8 → 400K ≈ 3379 w + ~3856 KV + 960 buf = **~8.2 GB**, right at the combined ceiling (likely fits ~360–380K, borderline at full 400K). The GPU does **not** help 400K — that's a capacity problem on the split, and GPU-over-RPC is blocked.

## Measured GPU times (stock xllama, Xbox GPU standalone) [M, 2026-12-07]
Spark-X2.6-4B Q4_K_M, `37/37 layers offloaded`, 2008 MiB weights in D3D12 buffers. Greedy (temp 0),
num_predict 48. **Server prefill** = `prompt_eval_duration`; **Client TTFT** = wall time to first token.
Two-hop doc (facts ~2% / ~98% apart), same `llama.cpp/src` filler as the split baseline.

| Context | Input tok | Server prefill (t/s · s) | Client TTFT | Decode t/s | Warm prefill (t/s · s) | Warm TTFT | Peak mem | Both facts |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| **8K** | 7313 | **36.3 · 201.5 s** | **207.6 s** | **5.4** | 1999 · 3.7 s | **4.1 s** | 4716 MB | **cold: YES** ✓ |
| 16K | — | refused | — | — | — | — | — | *needs 5914 MB > 5120* |
| 32K | — | refused | — | — | — | — | — | *needs ~8345 MB > 5120* |

- **8K cold** answered both facts correctly: *"rack K7, the Leeds data hall, row 3."*
- **Warm 8K**: prefix cache reuse confirmed — prefill 36→**1999 t/s**, TTFT 207→**4.1 s** (prompt served from cache).
- **Spark greedy stability**: the 2-hop intermittently degenerates into echoing the input prompt
  (seen on under-specified / "step by step" phrasings and on one warm repeat). Direct "give the rack,
  data hall and row" phrasing is reliable. Retrieval is sound; generation is the fragile part. [M]

### GPU vs the CPU split (Spark, same model)
| Metric | CPU split (our tree) | Xbox GPU standalone | GPU change |
|---|--:|--:|---|
| Decode t/s | 1.58 (@32K) | **5.4 (@8K)** | **≈3.4× faster** |
| Cold prefill t/s | 33.1 (@32K) | 36.3 (@8K) | ~1.1× (flat) |
| Warm TTFT | 10.4 s (@32K) | 4.1 s (@8K) | faster, smaller ctx |
| Max native context | **32K** (sliding-window KV) | **8K** (full KV) | split wins capacity |

The GPU accelerates **decode** (the Q4_K matmuls run on D3D12) but **not prefill** (attention/softmax/norm
stay on CPU), so cold TTFT is unchanged. Capacity is smaller because stock doesn't cap sliding-window KV.

## How to reproduce the GPU run (copy-paste, from the PC)
All on `XboxAI-Bench`. The Xbox stays on; stock xllama is never uninstalled.
1. **Free the Xbox**: stop the RPC worker, launch stock xllama, wait for health:
   `python scripts/wdp_app.py stop XboxAI.RpcWorker_0.1.0.2_x64__w29h7rqz05h8e "XboxAI.RpcWorker_w29h7rqz05h8e!App"`
   `python scripts/wdp_app.py launch GianlucaMazza.xllama_1.12.0.2849_x64__pj67f1fcj4n14 "GianlucaMazza.xllama_pj67f1fcj4n14!xllama"`
   `curl -s http://192.168.0.141:11434/health`  → `{"status":"ok"...}`
2. **Provision the model** (download → sha-check → split ≤1.5 GB → upload → manifest):
   `python scripts/provision.py spark-x26-4b`
3. **GOTCHA — manifest `sampling` must be an object, not a string.** A string value makes stock log
   `[catalogue] skip <id>: sampling is not an object` and silently serve the model **CPU-only
   (`offloaded 0/37 layers`)**. Fix: omit `sampling` from `config/candidates.json` (greedy is set per
   request via `temperature:0`), then `python -c "import sys;sys.path.insert(0,'scripts');import provision;provision.write_manifest()"`.
4. **Force a clean reload** after any manifest change: `curl .../api/generate -d '{"model":"spark-x26-4b","keep_alive":0,"prompt":" "}'`.
5. **Confirm GPU placement** in `LocalState\xllama.log` (via `wdp.get('xllama.log')`): look for
   `offloaded 37/37 layers to GPU` and `D3D12_Weights model buffer size = … MiB`. "Requested 99 layers"
   or "D3D12 backend present" is **not** proof — the offload-count + D3D12_Weights buffer line is.
6. **Run the benchmark**: `python scripts/gpu_spark_test.py spark-x26-4b <ctx> [--target-tokens N]`.
   Each length does a cold run then a reused-prefix run (different question). Results →
   `results/spark-x26-4b/gpu_ctx.jsonl`. `prefill_s` is the server's prompt-processing time;
   `ttft_s` is the client's wall time to the first token — reported separately.

## Recommendation (cheapest next test toward usable 400K)
The GPU run reframes 400K: it is **two walls, and neither is the GPU**.
1. **Memory** — 400K needs ~12 GB q8 / ~8 GB q4 [E] on the split (sliding-window KV). The GPU standalone
   is out (full KV → ~62 GB). Lever: **q4_0 KV**, which could bring 400K to ~8 GB, at the two-machine ceiling.
2. **Prefill speed** — cold prefill is ~**36 t/s on the GPU and ~33 on the split** (the GPU doesn't move it,
   because attention/softmax/norm stay on CPU). At 36 t/s, a 400K **cold** prefill is **≈3.2 hours** [E].
   The only thing that makes long context usable is **prefix caching**: warm prefill measured at **~2000 t/s**
   (GPU 8K) and a 32K split prefix reused in **10.4 s**. Prefill the big context **once**, reuse it cheaply.

**Cheapest next test: q4_0 KV on the split at 128K** — one run that hits both walls:
- confirms the KV actually **halves** (→ whether 400K fits ~8 GB on the two machines), and
- confirms **prefix-cache reuse still works under q4 KV** (the only path to usable long context, since cold
  prefill can't be fixed here).

Do **not** chase cold 400K: it's a ~3-hour prefill even if memory allowed. The win is q4 KV + persistent
prefix cache, not a bigger cold run. (A faster cold path would need D3D12 to accelerate the attention/prefill
ops it currently skips — a multi-day engine project, not a cheap test.)

## Three answers
1. **Fastest verified Spark setup + speedup vs the comparable CPU split:** Xbox **GPU standalone at 8K** —
   **decode 5.4 t/s, 3.4× the split's 1.58 t/s**; cold prefill ~flat (36 vs 33 t/s); warm (prefix-cached)
   8K answer in **4.1 s**. The GPU wins decode and warm-latency, ties cold prefill.
2. **Largest native context completed + what limited the next step:** **8K on the GPU** (7313 tokens, both
   facts correct). Next step blocked by the **5120 MB app limit** — stock's full-per-layer KV needs 5914 MB
   at 16K (10K+ refused). The CPU split reaches **32K** via sliding-window KV; that's the capacity path.
3. **Implications for 400K (measured vs estimated):** GPU standalone — **impossible** (full KV ≈62 GB [E]).
   Split — memory ~12 GB q8 / ~8 GB q4 [E] (from measured 32K f16 + 128K q8 scaling), but **prefill is the
   real wall: ≈3.2 h cold at the measured 36 t/s [E]**. Usable 400K ⇒ q4 KV for capacity **+** one-time
   prefill with persistent prefix cache for speed (warm ~2000 t/s [M]). Measured: 8K GPU, 32K split,
   KV rates, prefill t/s, cache reuse. Estimated: everything at 128K f16 / 400K, and the 3.2 h figure.
