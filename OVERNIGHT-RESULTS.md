# Overnight results — Qwen3-14B across Xbox Series S + Bastion (2026-12-08)

> Branch `xboxai/rpc-worker`, committed locally, not pushed. Splits use Bastion
> `llama-server` (RPC build) as coordinator + the Xbox `rpcworker` as an RPC
> backend. Stock xllama left intact and running (`/health` 200, v1.12.0.2849);
> Citadel untouched. Raw per-run JSON + logs in
> `docs/research/distributed/evidence/2026-12-08-overnight/`.

## Summary (five lines)
1. **Best model+quant:** Qwen3-14B **Q3_K_S** (6.2 GB) — the only 14B quant that fits the split with headroom.
2. **Fastest verified split:** **CPU split, `-ngl 20`, ctx 4096 = 3.29 tok/s** (Bastion CPU blocks 0–19 + Xbox CPU blocks 20–39, over RPC). This is the way to run 14B; neither box holds it alone.
3. **Measured GPU speedup vs the identical CPU split:** **none — the Xbox GPU is 2–4× SLOWER.** 14B Q3_K_S: CPU 3.29 vs D3D12 0.84 tok/s. 4B Q4_K_M: CPU 6.71 vs D3D12 2.98 tok/s. **The CPU split wins, plainly.**
4. **Peak memory per device:** 14B/ngl20 CPU split — Bastion ≈3.25 GB RSS (swap steady at its ~1.8 GB baseline → no extra paging), Xbox ≈3.5 GB WS. 4B/ngl10 — Bastion ≈3.97 GB, Xbox ≈1.1 GB (CPU) / 2.1 GB (D3D12).
5. **Biggest remaining blocker:** the D3D12 worker holds all activations in GPU-accessible memory that is slow for CPU access on the Series S; since most ops run on CPU (all of them for Q3_K — unsupported on D3D12), the GPU path loses. The one quant the GPU could accelerate (Q4_K_M) does **not fit** the Xbox 4500 MiB budget (needs a single 4.1–4.5 GiB RPC buffer).

## Does the Xbox GPU improve the split? — No. The CPU split wins.
- **Q3_K is unsupported on D3D12** (MUL_MAT supports only Q4_0/Q4_K/Q6_K/Q5_K/
  IQ4_XS/IQ3_XXS). On 14B Q3_K_S the worker logs `gpu_matmuls=0
  weights_on_gpu=0` — every weight rejected, 100% CPU fallback.
- **Where the GPU does run** (4B Q4_K_M: a verified 36 matmuls/token, 36 weights
  repacked host→`D3D12_Weights` once and cached), the D3D12 split is still
  slower than the CPU split, because ~285 of 321 ops/token run on the CPU over
  GPU-friendly / CPU-slow memory.
- **Q4_K_M will not fit the Xbox.** llama.cpp allocates all offloaded layers as
  one RPC buffer: 4.11 GiB at ngl20, 4.48 GiB at ngl22. The worker refuses it:
  `[alloc_buffer] size 4.48 GiB refused: budget 4.39 GiB`. Exact blocker — op
  `alloc_buffer`, one `ggml_backend_rpc` buffer, offloaded-layer weight set.
  Pushing the budget toward the 5120 MiB Game cap is not stable.

## Benchmark table — medians of 3 warm runs
Fixed prompt, `temperature=0 seed=1`, 200-token forced decode (`ignore_eos`),
fresh prefill each run (`cache_prompt=false`). TTFT = prefill ms.

### 4B — Spark-X2.6-4B Q4_K_M, 36 layers, ctx 4096
| Config | ngl | decode tok/s | TTFT ms | Bastion RSS | Xbox WS | GPU matmuls/tok |
|---|---|---|---|---|---|---|
| Bastion-only | 0 | **6.81** | 2367 | 5343 MiB | — | — |
| CPU split | 10 | **6.71** | 3026 | 3969 MiB | 1121 MiB | 0 |
| D3D12 split (per-node) | 10 | 2.98 | 3168 | 3973 MiB | 2102 MiB | 36 |
| D3D12 split (batched, 0.1.0.6) | 10 | 3.13 | — | 3973 MiB | 2102 MiB | 36 |

The 4B CPU split costs almost nothing vs Bastion-only (6.71 vs 6.81).

### 14B — Qwen3-14B Q3_K_S, 40 layers, ctx 4096
| Config | ngl (Bastion/Xbox) | decode tok/s | TTFT ms | Bastion RSS | Xbox WS |
|---|---|---|---|---|---|
| **CPU split (WINNER)** | 20 (20/20) | **3.29** | 4767 | 3254 MiB | 3533 MiB |
| CPU split | 14 (26/14) | 3.25 | — | 4153 MiB | 2622 MiB |
| CPU split | 28 (12/28) | — | — | — | — (won't fit: KV ctx alloc > 4500 MiB budget) |
| D3D12 split (per-node) | 20 | 0.84 | 5532 | 3559 MiB | 3771 MiB |
| D3D12 split (batched, 0.1.0.6) | 20 | 0.91 | — | — | 3770 MiB |

Reference (different setup, not this split): Windows LM Studio 14B ≈ **6.12 tok/s**.

ngl20 is the placement sweet spot: fastest, memory-safe (no extra Bastion
paging). ngl14 pushes Bastion to 4.15 GB RSS + more swap for no gain; ngl28 and
higher exceed the Xbox worker's 4500 MiB budget during KV/context allocation.

## Winner — correctness (verified, repeatable)
14B Q3_K_S CPU split, ngl20 — natural-stop answers:
- arithmetic `17*23` → **391** ✓
- coding "reverse string s" → **`s[::-1]`** ✓
- reasoning "14:35→17:10" → **2h 35m** ✓

All three pass, and are **byte-identical after a full worker restart**
(repeatable=True). See `results/correctness.json`.

## Step 3 — bottleneck investigation + the one change
- **Measured:** D3D12 mode is 2–4× slower than the plain CPU backend on
  identical work (14B Q3_K_S, all CPU-fallback: 0.84 vs 3.29 tok/s).
- **Ruled out:** per-node dispatch overhead — batching the 321–671 calls/token
  into a few per-backend calls gave only +5–8%; and CPU threads (the worker's
  `g_cpu` is correctly set to 6).
- **Root cause (evidence-supported):** CPU-fallback ops execute over the D3D12
  host buffer (GPU-accessible, CPU-slow on the Series S). Since nearly all ops
  are CPU, this dominates. Not safely fixable in one change tonight; it is the
  real reason the GPU path loses and the next thing to attack (give the worker a
  normal CPU buffer for activations and copy only matmul operands to the GPU).
- **Change made + kept** (worker 0.1.0.6, commit in this branch): batched
  same-backend dispatch in `worker_graph_compute`. Output verified correct;
  +5–8%. Does **not** change the verdict. Rollback build 0.1.0.5 retained in
  `rpcworker/AppPackages/`.

## Reproduce the winner
Worker `rpcworker.cfg` (Xbox app LocalState): `device=cpu`, `budget_mb=4500`,
`allow=192.168.0.43`, `threads=6`, `endpoint=192.168.0.141:50052`. Launch the
worker (AUMID `XboxAI.RpcWorker_w29h7rqz05h8e!App`), then on Bastion:
```bash
cd ~/xboxai-rpc/build/rpc/bin
GGML_RPC=1 ./llama-server -m ~/xboxai-rpc/models/qwen3-14b-q3ks.gguf \
  --rpc 192.168.0.141:50052 -ngl 20 -c 4096 --host 127.0.0.1 --port 8099
# ~3.3 tok/s decode, correct + repeatable.
```

## Scope left paused (as instructed)
64K and 400K context tests not run.
