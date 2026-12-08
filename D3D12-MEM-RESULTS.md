# D3D12 worker weight-memory fix — Qwen3-14B Q4_K_M at `-ngl 19` / 4K (2026-12-08)

**Use the D3D12 worker 0.1.0.9 with Qwen3-14B Q4_K_M at `-ngl 19`, ctx 4096: 3.12 tok/s, which beats the matched CPU split (2.75) by 13%, cuts time to first token by 35%, and gives correct, repeatable answers. It is still slower than the Q3_K_S CPU fallback (3.29 tok/s), so keep Q3_K_S when speed matters most.**

Branch `xboxai/rpc-worker`, committed locally, not pushed. Worker 0.1.0.9
(msix sha256 `ff9085c7…6a8941`), budget 4500 MiB unchanged. Same GGUF
(Q4_K_M sha256 `500a8806e85ee9c8…`), placement, KV (f16, ctx 4096), prompt,
sampling (temp 0, seed 1) and 200-token forced decode on both devices. Raw logs:
`docs/research/distributed/evidence/2026-12-08-d3d12-mem/`. Stock xllama restored
(`/health` 200, v1.12.0.2849); Citadel untouched; long-context work still paused.

## Result — Q4_K_M, `-ngl 19` (Bastion 21 layers / Xbox 19), ctx 4096, 3 warm runs
| Device on Xbox | decode tok/s (runs) | TTFT median | Xbox peak WS (load / gen) | Bastion peak RSS (load / gen) | Bastion swap used (load / gen) |
|---|---|---|---|---|---|
| **D3D12, worker 0.1.0.9** | **3.118** (3.118, 3.124, 3.118) | **2827 ms** | 4382 / 4450 MiB | 5548 / 4853 MiB | 5345 / 3366 MiB |
| CPU, same worker | 2.753 (2.750, 2.753, 2.765) | 4355 ms | 4010 / 4366 MiB | 4970 / 5094 MiB | 5323 / 5054 MiB |
| D3D12, worker 0.1.0.6 (before) | — refused at load | — | — | — | — |
| Q3_K_S CPU fallback, ngl20 (earlier run) | 3.29 | 4767 ms | 3533 MiB | 3254 MiB | ~1800 MiB |

- **GPU vs matched CPU:** +13% decode (3.12 vs 2.75), −35% TTFT. Real GPU work:
  123 weights (3256 MiB) packed, **123 GPU matmuls per token** (94 464 over 768
  tokens), 0 source restores. The CPU run's own log has 0 `[xbox0]` lines (true CPU).
- **vs Q3_K_S fallback:** still ~5% slower (3.12 vs 3.29), but on the higher-fidelity quant.
- **Bastion paging:** both devices push Bastion hard while the model loads
  (swap ~5.3 GiB, RSS up to 5.5 GiB of 7.7 GiB); the swap figure is a level, not a
  paging rate. During generation the D3D12 run sat lower (swap 3.4 GiB, RSS 4.9
  GiB) than the CPU run (5.1 GiB / 5.1 GiB). Swap returned to its 1.8 GiB baseline
  after the tests. Q4_K_M is at the edge of Bastion's RAM either way.
- **Correctness (D3D12):** coding ✓ and reasoning ✓ in the 220-token smoke test;
  arithmetic was cut off mid-derivation at 220 tokens, so I reran it with 800
  tokens: D3D12 computes **391** and checks it three ways, CPU also says 391. D3D12 answers are
  **byte-identical after a worker restart** (all checks). The text differs from the
  CPU's wording (different GPU/CPU rounding paths), but the answers match.

## Step 1 — trace of the original failure (before any code change)
Sources: the worker log (`rpcworker.log`) and the D3D12 backend's own log
(`xllama.log` in the same LocalState; earlier runs never read it).

| Question | Finding |
|---|---|
| Accounting or allocator? | **Real allocator failure.** The worker's budget check passed (4031 MiB < 4500 MiB, nothing allocated yet). The server logged `[alloc_buffer] device: 0, size: 3.94 GiB -> failed` (the allocator branch, not `refused: budget`), and D3D12 logged `allocation of 4226511872 bytes failed: CreateCommittedResource D3D12_Host hr=0x8007000e` (E_OUTOFMEMORY). |
| What coexisted at the failing step? | **Nothing else.** It was the first large RPC buffer (the 19-layer weight block). KV (288 MiB) and compute (126 MiB) come after it. |
| Were packed weights allocated yet? | **No.** Packing happens on the first graph compute, which never ran. |
| Staging? | Not involved. `weights_set` already uploads through a fixed, reused staging ring. |

D3D12 limits, measured by an opt-in probe (`d3d12_probe=1`, worker 0.1.0.8):

| Probe | Result |
|---|---|
| Cumulative D3D12_Host, 256 MiB chunks | 3840 MiB |
| Cumulative D3D12_Weights | 3584 MiB |
| Host while holding 2 GiB of Weights | 1792 MiB → **one shared pool ≈ 3.84–3.97 GiB** (device reports 3801 MiB) |
| Largest single D3D12_Host resource | 3968 MiB ok, **4031 MiB fails** (our exact request) |
| ≥ 4 GiB single resource | `hr=0x887a0005`, device removed (`0x887a0020`); every later D3D12 allocation fails |
| D3D12 memory in `AppMemoryUsage`? | **Yes.** D3D12 and RAM share the 5120 MiB title limit (High pressure at ~4.6 GiB) |

So the old layout put all RPC buffers in D3D12_Host and added a packed copy on top,
which needs ~4.4 GiB + packed weights in a pool of about 3.9 GiB. Removing the
duplicate alone would not have been enough.

## Step 2 — the fix (worker 0.1.0.9, `rpcworker/worker_gpu.cpp`)
1. **RPC buffers (weights, KV, compute) live in plain RAM**: a new `XBOX0_RAM`
   buffer type (VirtualAlloc, `is_host`) is the worker device's default buffer.
2. **One GPU copy per GPU-runnable weight, then the source is released.** After the
   synchronous upload to D3D12_Weights, the interior pages of the source are
   decommitted (`VirtualFree MEM_DECOMMIT`). Any read of that range (`get_tensor`,
   memset, copy) or a D3D12 refusal of the op recommits it and restores the bytes
   from the GPU copy (`weights_get`) first. A weight read by any CPU op (anything
   but MUL_MAT src0) is never decommitted. Packed weights are capped by cfg
   `gpu_weights_mb` (default 3300); the rest stay on CPU.
3. **Bounded, reused output staging:** GPU matmul outputs go to one 64 MiB
   D3D12_Host buffer (grown only if a single output needs more) and are copied
   back after each GPU run. The kernels can only write D3D12 memory.
4. **Lifetime:** freeing an RPC buffer drops its GPU copies (unload/reload works,
   no leak). A failed or refused pack is cached, where the old code retried ~72
   failed allocations every token. Each compute restores the graph's original
   weight pointers, because the RPC server caches and re-runs graphs. This was a
   crash I hit in 0.1.0.8 and fixed in 0.1.0.9.
5. Diagnostics: crash handler (exception code, module offset, AV target), RAM
   buffer and pack logging, opt-in `d3d12_probe`.

GPU work is complete before memory is reused: the D3D12 backend's
`graph_compute` and `weights_set` return only after their command lists finish.

### Before / after memory at Q4_K_M ngl19 / 4K (Xbox)
| | 0.1.0.6 (before) | 0.1.0.9 (after) |
|---|---|---|
| Weights RPC buffer 4030 MiB | D3D12_Host → **fails** (pool ~3.9 GiB) | RAM; 3255 MiB decommitted after packing → ~775 MiB resident |
| KV 288 MiB + compute 126 MiB | D3D12_Host | RAM |
| Packed GPU weights | would add up to ~3.9 GiB more | 3256 MiB (123 weights, ~81% of weight bytes) |
| Output staging | — | 64 MiB D3D12_Host |
| **D3D12 pool demand** | **≥ 4444 MiB + packed (~8.3 GiB)** | **~3.32 GiB** (fits under 3.84 GiB) |
| Title memory (WS peak) | — | 4450 MiB (< 5120) |

The fix took about 5 GiB off the worst-case D3D12 demand (~8.3 → ~3.3 GiB) and
removed 3.2 GiB of duplicate weight bytes from title memory.

### 4B validation first (Spark-X2.6-4B Q4_K_M, ngl10, ctx 4096, 3 warm runs)
| Worker on Xbox | decode tok/s | TTFT | Xbox WS | GPU matmuls/token |
|---|---|---|---|---|
| D3D12 0.1.0.6 (before) | 3.13 | 3168 ms | 2102 MiB | 36 |
| CPU split | 6.71 | 3026 ms | 1121 MiB | 0 |
| **D3D12 0.1.0.9** | **6.93** | **2602 ms** | 1222 MiB | 36 |

Correct vs CPU (all three checks pass; coding byte-identical), and byte-identical
after unloading and reloading the model with the worker still running (weights
re-packed, still 527 MiB on GPU, no leak). The jump from 3.13 to 6.93 tok/s confirms
last night's diagnosis: the old D3D12 path was slow because CPU-fallback ops ran
over the CPU-slow D3D12_Host memory.

## Reproduce
```powershell
# Build + sign (in-store test cert, no PFX password), from rpcworker/
& "C:\Program Files\Microsoft Visual Studio\18\Community\MSBuild\Current\Bin\amd64\MSBuild.exe" rpcworker.vcxproj `
  /p:Configuration=Release /p:Platform=x64 /p:UapAppxPackageBuildMode=SideloadOnly `
  /p:AppxPackageSigningEnabled=true /p:PackageCertificateThumbprint=36E32D6651F9ED386AB761B06BEBCE7961805FA4
# Deploy: WDP POST api/app/packagemanager/package (multipart msix) — evidence/.../deploy.py
```
Worker `rpcworker.cfg` (LocalState):
```
endpoint=192.168.0.141:50052
budget_mb=4500
allow=192.168.0.43
threads=6
device=d3d12
gpu_weights_mb=3300
```
Bastion:
```bash
cd ~/xboxai-rpc/build/rpc/bin
GGML_RPC=1 ./llama-server -m ~/xboxai-rpc/models/qwen3-14b-q4km.gguf \
  --rpc 192.168.0.141:50052 -ngl 19 -c 4096 --host 127.0.0.1 --port 8099
```
Benchmarks: `evidence/.../run_q4fix.py` (both devices, memory timeline),
`run_fix4b.py` (4B validation + reload), `arith_long.py` (800-token check).
Rollback: reinstall `rpcworker/AppPackages/rpcworker_0.1.0.6_x64_Test/` (msix kept)
or `git revert` this commit.

## Limits and what's left
- Bastion is the remaining constraint: Q4_K_M at ngl19 swaps heavily while the
  model loads on either device. A smaller Bastion share needs more Xbox layers,
  and those are now limited by title memory (~4.45 GiB WS at ngl19), not D3D12.
- 10 of the 133 matmul weights (19 layers × 7; ~19% of weight bytes) stay on CPU under the
  3300 MiB cap; raising `gpu_weights_mb` toward ~3600 MiB may add a little speed,
  but I have not tested it.
- Qwen3-14B Q4_K_M thinks for a long time; short token budgets truncate answers on either device.
