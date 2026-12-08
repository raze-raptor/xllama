# Overnight results — Qwen3-14B across Xbox Series S + Bastion (2026-12-08)

> Branch `xboxai/rpc-worker`, committed locally, not pushed. All splits use
> Bastion `llama-server` (RPC build) as coordinator + the Xbox `rpcworker` as
> RPC backend. **STATUS: near-final** (placement sweep + winner correctness
> pending at time of writing; see end).

## Summary (five lines)
1. **Best model+quant:** Qwen3-14B **Q3_K_S** (6.2 GB) — the only 14B quant that fits the split with headroom.
2. **Fastest verified split:** **CPU split, `-ngl 20`, ctx 4096 = 3.29 tok/s** (Bastion CPU + Xbox CPU over RPC). This is how to run 14B; neither box holds it alone.
3. **Measured GPU speedup vs identical CPU split:** **none — the GPU is 2–4× SLOWER.** 14B Q3_K_S: CPU 3.29 vs D3D12 0.84 tok/s. 4B Q4_K_M: CPU 6.71 vs D3D12 2.98 tok/s. **The CPU split wins, decisively.**
4. **Peak memory:** 14B/ngl20 CPU split — Bastion ≈3.25 GB RSS (swap steady at its ~1.8 GB baseline, no extra paging), Xbox ≈3.5 GB. 4B/ngl10 — Bastion ≈3.97 GB, Xbox ≈1.1 GB (CPU) / 2.1 GB (D3D12).
5. **Biggest remaining blocker:** the D3D12 worker puts all activations in GPU-accessible memory, which is slow for CPU access on the Series S; since most ops fall back to CPU (all of them for Q3_K, unsupported on D3D12), the GPU path loses. Q4_K_M (the quant the GPU *could* accelerate) does **not fit** the Xbox 4500 MiB budget (needs a single 4.1–4.5 GiB RPC buffer).

## Does the Xbox GPU improve the split? — No.
- **Q3_K unsupported on D3D12.** The backend supports MUL_MAT only for
  Q4_0/Q4_K/Q6_K/Q5_K/IQ4_XS/IQ3_XXS. On 14B Q3_K_S the worker logs
  `gpu_matmuls=0 weights_on_gpu=0` — every weight rejected, 100% CPU fallback.
- **Even where the GPU runs (4B Q4_K_M: 36 matmuls/token, verified),** the
  D3D12 split (2.98 tok/s) is slower than the CPU split (6.71), because
  activations live in GPU-friendly / CPU-slow memory and ~285 of 321 ops/token
  still run on the CPU over that memory.
- **Q4_K_M won't fit the Xbox:** llama.cpp allocates all offloaded layers as one
  RPC buffer — 4.11 GiB at ngl20, 4.48 GiB at ngl22 — and the worker refuses it
  (`[alloc_buffer] size 4.48 GiB refused: budget 4.39 GiB`). Raising the budget
  toward the 5120 MiB Game cap is unstable. Exact blocker: single
  `ggml_backend_rpc buffer` allocation, op `alloc_buffer`, tensor set = offloaded
  layer weights.

## Benchmark table — medians of 3 warm runs (temp 0, seed 1, 200-token forced decode, fresh prefill)

### 4B — Spark-X2.6-4B Q4_K_M, 36 layers, ctx 4096
| Config | ngl | decode tok/s | TTFT ms | Bastion RSS | Xbox WS | GPU matmuls/tok |
|---|---|---|---|---|---|---|
| Bastion-only | 0 | **6.81** | 2367 | 5343 MiB | — | — |
| CPU split (Xbox CPU) | 10 | **6.71** | 3026 | 3969 MiB | 1121 MiB | 0 |
| D3D12 split (per-node) | 10 | 2.98 | 3168 | 3973 MiB | 2102 MiB | 36 |
| D3D12 split (batched, 0.1.0.6) | 10 | 3.13 | — | — | 2102 MiB | 36 |

The 4B CPU split costs almost nothing vs Bastion-only (6.71 vs 6.81).

### 14B — Qwen3-14B Q3_K_S, 40 layers, ngl20 (blocks 0–19 Bastion, 20–39+output Xbox)
| Config | ctx | decode tok/s | TTFT ms | Bastion RSS | Xbox WS |
|---|---|---|---|---|---|
| **CPU split** | 4096 | **3.29** | 4767 | 3254 MiB | 3533 MiB |
| CPU split | 2048 | 3.29 (0.842 was mis-measured, see note) | — | 3287 MiB | — |
| D3D12 split (per-node) | 4096 | 0.84 | 5532 | 3559 MiB | 3771 MiB |
| D3D12 split (batched, 0.1.0.6) | 4096 | 0.91 | — | — | 3770 MiB |

Reference (different setup, not this split): Windows LM Studio 14B ≈ 6.12 tok/s.

> **Harness note / correction:** an early mislabel (`wdp.put` uploaded the cfg
> under the wrong filename) meant the worker read a stale `device=d3d12` cfg, so
> the first "CPU" rows were actually D3D12. Fixed (upload as `rpcworker.cfg`);
> all rows above are the corrected re-runs. The true plain-CPU backend recovers
> the historical ~3.4 tok/s; the 0.84 was entirely the D3D12 worker path.

## Step 3 — bottleneck work
- Measured: D3D12 mode is 2–4× slower than plain CPU on identical work.
- Ruled out: per-node dispatch (batching 321–671 calls→few gave only +5–8%);
  CPU thread count (g_cpu is set to 6).
- Root cause (evidence-supported): CPU ops run over the D3D12 host buffer
  (GPU-accessible, CPU-slow memory). Not safely fixable in one change tonight.
- **One change made + kept:** batched same-backend dispatch in
  `worker_graph_compute` (worker 0.1.0.6). Output correct; +5–8%. Does not
  change the verdict (CPU split still wins). Rollback build 0.1.0.5 retained.

## Winner — reproduce
Worker cfg (`rpcworker.cfg` in the app's LocalState): `device=cpu`,
`budget_mb=4500`, `allow=192.168.0.43`, `threads=6`, `endpoint=192.168.0.141:50052`.
```bash
# On Bastion:
cd ~/xboxai-rpc/build/rpc/bin
GGML_RPC=1 ./llama-server -m ~/xboxai-rpc/models/qwen3-14b-q3ks.gguf \
  --rpc 192.168.0.141:50052 -ngl 20 -c 4096 --host 127.0.0.1 --port 8099
```

_Pending: CPU-split placement sweep (ngl14/20/28) to confirm ngl20 is optimal;
correctness (arith/coding/reasoning) on the winner; recheck after worker restart._
