# Q4_K_M across Xbox Series S + Bastion (2026-12-08)

**Use Q3_K_S (`-ngl 20`, ctx 4096, CPU split, 3.29 tok/s) as the default; switch to Q4_K_M only with `-ngl 19`, ctx 4096, CPU split (2.77 tok/s) if you specifically want the higher-fidelity quant and can accept ~16% slower decode plus Bastion paging — the Xbox GPU does not make either split faster.**

> Branch `xboxai/rpc-worker`, committed locally, not pushed. Worker 0.1.0.6, budget
> 4500 MiB. GGUF matched by sha256: Q4_K_M `500a8806e85ee9c8…` (8.38 GiB, 40 layers),
> Q3_K_S `b5dad229e5b047f2…` (6.2 GiB). Device verified per config from a fresh
> worker log (0 `[xbox0]` lines = true CPU). Raw JSON + logs in
> `docs/research/distributed/evidence/2026-12-08-q4km/`. Stock xllama restored
> (`/health` 200); Citadel untouched.

## The three questions
1. **Did Q4_K_M fit?** **Yes — CPU split, `-ngl 19`, ctx 4096 = 2.77 tok/s**, verified correct and **repeatable across a worker restart**. Also `-ngl 20`, ctx 2048 = 2.79 tok/s. `-ngl 20` at ctx 4096 does **not** fit (see blocker).
2. **Did D3D12 improve that split?** **No — and at the placements the CPU split uses it cannot even load** (tested directly, not inferred):
   - **D3D12 ngl20/ctx2048** (= the 2.79 CPU reference): **REFUSED** — worker rejects the 4.11 GiB RPC0 weight buffer at load.
   - **D3D12 ngl19/ctx4096** (= the 2.77 CPU winner): **REFUSED** — worker rejects the 3.94 GiB RPC0 weight buffer at load.

   CPU mode fits those same weight buffers (at ngl20/4K only the extra 304 MiB KV overflowed); **D3D12 fails earlier on the identical weights because it must also reserve the repacked GPU weights buffer inside the same 4500 MiB budget.** D3D12 loads *only* at the smaller ngl10/ctx2048 placement, where Q4_K genuinely engaged the GPU (38 400 matmuls/token, 50 weights repacked) yet still ran **2.46 tok/s — slower than CPU** — while forcing 30 layers onto Bastion (heavy paging). Net: where CPU runs, D3D12 won't load; where D3D12 loads, it's slower. The GPU does not make this split faster at any placement.
3. **Fast enough to replace the 3.29 tok/s Q3_K_S fallback?** **No.** 2.77 vs 3.29 is ~16% slower, and Q4_K_M pushes Bastion into sustained paging. Keep Q3_K_S as default.

## Exact fit blocker (the ngl20 @ 4K refusal)
Weights load fine; the **worker refuses the KV-cache buffer**:
```
[ggml_backend_rpc_buffer_type_alloc_buffer] endpoint 192.168.0.141:50052 size 304.00 MiB -> failed
ggml_backend_buft_alloc_buffer: failed to allocate RPC0 buffer of size 318767104   (304 MiB)
llama_init_from_model: failed to allocate buffer for kv cache
```
At ngl20 the worker holds 4.11 GiB of weights; ~292 MiB of the 4500 MiB budget
remains; the 304 MiB KV buffer is **~12 MiB short**. Moving one layer to Bastion
(`-ngl 19`) drops worker weights to ~3.9 GiB and the KV to ~289 MiB → fits at 4096.
Halving context (`-ngl 20`, ctx 2048) also fits (KV 152 MiB).

## Benchmark — medians of 3 warm runs (temp 0, seed 1, 200-token decode, fresh prefill)
| Config | ngl (B/X) | ctx | tok/s | TTFT ms | Bastion RSS / swap | Xbox WS | GPU matmuls/tok |
|---|---|---|---|---|---|---|---|
| **Q4_K_M CPU** | 19 (21/19) | 4096 | **2.77** | 4324 | 4780 / 3409 MiB | 4366 MiB | 0 (CPU) |
| Q4_K_M CPU | 20 (20/20) | 2048 | 2.79 | 4404 | 4350 / 3004 MiB | 4407 MiB | 0 (CPU) |
| Q4_K_M D3D12 | 20 (20/20) | 2048 | **refused** | — | — (4.11 GiB RPC0 buffer alloc fails) | — | — |
| Q4_K_M D3D12 | 19 (21/19) | 4096 | **refused** | — | — (3.94 GiB RPC0 buffer alloc fails) | — | — |
| Q4_K_M D3D12 | 10 (30/10) | 2048 | 2.46 | 3387 | 5895 / 2917 MiB | 3854 MiB | 38 400 |
| — Q3_K_S CPU (ref) | 20 (20/20) | 4096 | **3.29** | 4767 | 3254 / ~1800 MiB | 3533 MiB | 0 (CPU) |
| — LM Studio on PC (ref) | — | — | 6.12 | — | — | — | — |

**Memory note:** every Q4_K_M split pushes Bastion into sustained paging — swap
3.0–3.4 GiB vs the ~1.8 GiB baseline Q3_K_S holds, RSS up to 4.8 GiB against
5.5 GiB free. Q4_K_M sits at the edge of Bastion's 7.7 GiB RAM; Q3_K_S has real
headroom. The D3D12 row is worst (30 layers on Bastion), and it fits at all only
because the repacked weights buffer reservation caps the D3D12 Xbox allocation at
~ngl10 (verified: D3D12 refuses the weight buffer at ngl19 and ngl20, which CPU
mode loads fine).

## What the slower quant buys you — same prompts, both quants (ctx 4096, 200-token cap)
Both run in Qwen3 "thinking" mode; at 200 tokens the reasoning examples were still
mid-derivation for both. The coding prompt (`is_palindrome`, ignore case/space/punct):
- **Q3_K_S** returned a complete, correct solution quickly:
  ```python
  import re
  def is_palindrome(s):
      s = re.sub(r'[^a-zA-Z0-9]', '', s).lower()
      return s == s[::-1]
  ```
- **Q4_K_M** spent the budget reasoning about the approach and had not emitted the
  final code block within 200 tokens.

On these smoke tests there is **no decisive quality gap** — both are coherent and
on-track, and Q3_K_S was actually more decisive. Q4_K_M's advantage (a higher-
fidelity quant, generally stronger on hard tasks) is not visible at this length;
it is not worth the speed and memory cost for general use. Full transcripts in
`evidence/2026-12-08-q4km/compare.json`.

## Reproduce
Worker `rpcworker.cfg` (Xbox LocalState): `device=cpu`, `budget_mb=4500`,
`allow=192.168.0.43`, `threads=6`, `endpoint=192.168.0.141:50052`.
```bash
# Default (recommended): Q3_K_S, 4K, 3.29 tok/s
GGML_RPC=1 ~/xboxai-rpc/build/rpc/bin/llama-server \
  -m ~/xboxai-rpc/models/qwen3-14b-q3ks.gguf --rpc 192.168.0.141:50052 -ngl 20 -c 4096 --host 127.0.0.1 --port 8099
# Higher-fidelity quant: Q4_K_M, 4K, 2.77 tok/s (watch Bastion swap)
GGML_RPC=1 ~/xboxai-rpc/build/rpc/bin/llama-server \
  -m ~/xboxai-rpc/models/qwen3-14b-q4km.gguf --rpc 192.168.0.141:50052 -ngl 19 -c 4096 --host 127.0.0.1 --port 8099
```
Long-context (64K/400K) left paused.
