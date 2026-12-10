# Xbox Series S inference performance (2026-12-10)

Evidence, scripts and raw JSON: `docs/research/distributed/evidence/2026-12-10-xbox-perf/`.
Method: warm runs, temp 0, `ignore_eos`, about 700-token unique-prefix prompt, 128 generated tokens, 1 warmup + 3 reps, median reported.
Cold load is reported separately. "Native" means stock xllama 1.12.0.2849 on the console. "RPC" means Bastion `llama-server -ngl 99`, with every layer held by the Xbox rpcworker over Wi-Fi (3.8 ms RTT).

## Results: warm decode, tok/s

| Model (GGUF) | Native CPU | Native GPU | RPC CPU worker | RPC GPU worker, before (0.1.0.10) | RPC GPU worker, after (0.1.0.14) | Target |
|---|---|---|---|---|---|---|
| LFM2.5-350M Q4_0 | 94.1 | **108.9** | 45.2 | 22.9 | 44.6 (+95%) | 100 ✅ native |
| LFM2.5-1.2B Q4_0 | 38.3 | **71.3** | 25.4 | 20.6 | 38.9 (+89%) | 40 ✅ native |
| spark-x26-4B Q4_K_M (matched) | 8.8 | 13.65 | 8.1 | 8.0 | **14.05** (+76%: threadpool 11.3, then Q8_0 kernel) | 20 ❌ |
| qwen3-4B-2507 Q4_K_M | 9.9 | **18.3** | – | – | – | 20 ❌ (close) |
| LFM2.5-8B-A1B MoE | 14.4 | **15.5** | – | – | – | 15 ✅ native |
| qwen3-14B Q4_K_M distributed, 18 layers on the Xbox (within budget) | – | – | – | – | **3.21** (WS 4380 MiB) | 8 ❌ |
| qwen3-14B Q4_K_M distributed, 19 layers on the Xbox | – | – | – | 2.99 | 3.29 (+10%, WS 4582 MiB, over budget) | 8 ❌ |

- Native GPU TTFT: 0.77 s (350M), 2.54 s (1.2B), 12.3 s (qwen3-4B), 11.6 s (spark-4B, 4K ctx). Cold first request: 0.7-9 s.
- Peak working set: native 4B about 3.8-4.2 GB; worker 4B 3.4 GB (flat over a 30-request soak with the graph-cache cap); worker 14B 4.38 GB at 18 layers and 4.58 GB at 19 layers. Use 18 layers to stay inside the 4500 MiB budget. 14B soak at 18 layers: 12 requests, working set 4373-4389 MiB (bounded, the cache clears at 32), decode 3.12-3.21 tok/s.
- The 35B distributed retest was skipped: there was no local headroom to justify it, and the 14B is still far from target.

## Bottlenecks found

0. **Q8_0 weights stayed on the CPU (fixed).** The D3D12 MUL_MAT had no Q8_0 kernel. In spark-x26-4B, `attn_output` (36 × 10.6 MB) and the 357 MB `output.weight` LM head are Q8_0, so about 740 MB of weights were read by the CPU every token. The worker profile showed 45 ms of CPU against 25 ms of GPU per token. With the new kernel (`shaders/ggml_d3d12_mmv_q8_0.hlsl`, an optional PSO, so a failed pipeline leaves Q8_0 on the CPU), 181 weights (2730 MiB) sit on the GPU and a token takes 55.7 ms: GPU 32.5 ms, CPU 22.7 ms, 17.8 ms idle between graphs. The 350M, 1.2B and 14B have no Q8_0 tensors, so they are unchanged.

1. **Worker CPU threadpool (fixed).** The worker splits each token into about 77 CPU runs between GPU MUL_MATs. Each run created and destroyed a fresh ggml threadpool, so the 350M spent 23.5 ms per token there. A persistent threadpool cut that to 2.6 ms.
2. **The GPU sits idle about two thirds of each token (native, not fixed).** Profile of the qwen3-4B decode, 57 ms per token:
   - GPU kernels: 18.5 ms over 254 dispatches. Q4_K runs at 141 GB/s and Q6_K at 116 GB/s, so the kernels themselves are fine.
   - 182 submit-and-fence round trips per token: about 9 ms.
   - CPU activation quantize: 2.9 ms. Command-list recording: 1 ms.
   - CPU ops (rms_norm, mul, add, swiglu, rope, set_rows, attention) plus scheduler splits: about 24 ms.

   The D3D12 backend implements only MUL_MAT, GET_ROWS, bias ADD and ROPE, so every layer bounces CPU↔GPU several times.
3. **Prefill uses matrix-vector kernels.** `d3d12-prefill-columns=4` raises 4B prefill from 58 to 87 tok/s (+50%; TTFT 12.3 → 8.2 s) with no change to decode. Adding `rope` and `gpu-quant` on top made decode slightly worse (17.5).
4. **RPC round trips.** About 11.5 ms of idle time per token between graphs on the 350M, from Wi-Fi RTT and synchronous SET/GET_TENSOR calls.

5. **RPC graph-cache growth (fixed).** The RPC server keeps every distinct graph's deserialisation buffer (about 1 MB for a 4B decode graph) and clears only at 1024 entries. llama-server creates about 6 new graph uids per request, so the worker grew about 6.5 MiB per request: 3390 → 3580 MiB over 30 requests, heading for about 1 GB extra. `GGML_RPC_GRAPH_CACHE_MAX` (same value on both ends) bounds it. With 32, the 30-request soak stays flat at 3383-3413 MiB and decode is unchanged (13.9 tok/s median).

## Optimisations

| Change | Where | Reversible by | Effect |
|---|---|---|---|
| Persistent CPU threadpool | `rpcworker/worker_gpu.cpp`, `main.cpp` (cfg `cpu_threadpool`, default 1) | `cpu_threadpool=0` in rpcworker.cfg, or reinstall 0.1.0.10 | +41 to +108% RPC decode; output identical |
| SSH keepalive in launch lines | RESPONSIVE-AI / COMPUTE-EXPANSION docs (commit b7ad7f6) | revert the commit | failover hygiene |
| Native bench mode (libllama + D3D12 inside the worker) | `rpcworker/nativebench.cpp`, cfg `native_bench=<gguf>` | off unless set | built and deployed in 0.1.0.12, **not yet measured**: the console's app storage is full (even a 219 MB upload fails with "not enough space on the disk") |
| Q8_0 x q8_0 MUL_MAT kernel | `shaders/ggml_d3d12_mmv_q8_0.hlsl`, optional PSO slot 6 (`ggml_d3d12_gpu.h`, `_init.cpp`, `_rules.cpp`, `_emulation.cpp`, `ggml_d3d12.h`) | reinstall 0.1.0.12, or drop `GGML_TYPE_Q8_0` from `d3d12_weight_type_supported` | 4B RPC 11.32 → 14.05 tok/s (+24%), prefill 37 → 40 tok/s |
| RPC graph-cache cap | `llama.cpp/ggml/src/ggml-rpc/ggml-rpc.cpp` (submodule, uncommitted, patch in evidence as `graph-cache-max.patch`; also on Bastion, with the old file and binaries kept as `*.pre-cachemax`); worker cfg `graph_cache_max` | unset both (default 1024) | memory flat over the soak; speed unchanged |
| Stock `gguf_n_threads` sweep (qwen3-4B, GPU), no gain | stock knob | file deleted afterwards | 4 threads: 14.24 tok/s, 6 threads: 18.08 (same as the 18.3 default); the 7-thread run produced no result (not retried) |
| Backend sampling (`llama-server -bs`), rejected | Bastion flag | not used | 4B 14.05 → 10.14, slower |
| `d3d12-prefill-columns=4` | stock knob file | delete the file | +50% prefill; tested, then removed when stock was restored |

Fastest verified setup per model: 350M, 1.2B, qwen3-4B and 8B MoE run fastest on stock xllama with the GPU (default knobs, plus `d3d12-prefill-columns=4` for faster prefill). spark-4B runs fastest on our worker over RPC at 14.05 tok/s, 3% above its native 13.65. The 14B split runs on worker 0.1.0.15 with 18 layers, `graph_cache_max=32` and `GGML_RPC_GRAPH_CACHE_MAX=32`.

Correctness for Q8_0: against the CPU worker (every op on the CPU), the reasoning answer (155, correct) and the tool call were identical. The coding reasoning diverged at about token 90 of 96, into equally valid code. `probs.py`: the 4B GPU matches the CPU's greedy tokens for 50 of 64 steps, with a max top-1 probability gap of 0.049. The existing Q4_0 kernel on the 1.2B (no Q8_0) already diverges at step 7, so GPU-vs-CPU drift comes from accumulation order and predates the new kernel.

Correctness for the threadpool: `correct.py` (determinism, reasoning, coding, tool call) produced byte-identical output with the threadpool off and on, apart from random tool-call ids. Each prompt was also stable across two runs.

## Limitations

- The 8B MoE was measured natively only: its GGUF (3.6 GB) is not on Bastion, which is at 91% disk, so copying it needs approval.
- Native targets for 4B (20) and the distributed 14B (8) and 35B (10) were not reached. The 4B needs the backend work below.
- No space on the console for the worker's own model copies. Freeing space would mean removing stock models, which I didn't do.
- The RPC path runs over Wi-Fi. Wired Ethernet would cut the round-trip cost.

## Next highest-impact step

Fuse each transformer layer onto the GPU: D3D12 kernels for rms_norm, mul, add, swiglu, rope, set_rows and flash-attention decode, so one token is a single submission instead of 182 and no CPU ops remain. The profile bounds this at about 3× decode (57 ms → about 20 ms on the 4B), which would clear the 20 tok/s target. After that, a tiled GEMM for prefill.

Note: `deploy.py` cannot downgrade. Installing a lower version over a higher one is refused and left the worker's port closed until a clean, higher-versioned reinstall (0.1.0.14, the same code as 0.1.0.13).

## Repro

```
cd docs/research/distributed/evidence/2026-12-10-xbox-perf
python perfx.py <stock model> <99|0> <tag> 3 128          # native; NCTX=4096 for spark-x26-4b
XCFG="cpu_threadpool=1" python rpcperf.py <gguf> d3d12 <tag> 3 128   # RPC; use cpu for the CPU worker
GCM=32 NGL=18 XGPU_MB=3600 XCFG="graph_cache_max=32" python rpcperf.py qwen3-14b-q4km.gguf d3d12 <tag>   # distributed 14B (GCM sets the Bastion side)
GCM=32 XCFG="graph_cache_max=32" python soak.py spark-x26-4b-q4km.gguf 30   # memory soak
MODE=cpu|d3d12 python correct.py <gguf> <tag>   # fixed prompts; probs.py <gguf> <cpu|d3d12> for per-step probs; soak.py <gguf> <n>
XCFG="cpu_threadpool=0|1" python correct.py LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf <tag>
```
Build: `MSBuild rpcworker.vcxproj /p:Configuration=Release /p:Platform=x64 /p:UapAppxPackageBuildMode=SideloadOnly ...`. Deploy with `docs/research/distributed/evidence/2026-12-08-d3d12-mem/deploy.py <msix>`.
