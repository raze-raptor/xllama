# Xbox Series S inference performance (2026-12-10)

Evidence, scripts and raw JSON: `docs/research/distributed/evidence/2026-12-10-xbox-perf/`.
Method: warm runs, temp 0, `ignore_eos`, about 700-token unique-prefix prompt, 128 generated tokens, 1 warmup + 3 reps, median reported.
Cold load is reported separately. "Native" means stock xllama 1.12.0.2849 on the console. "RPC" means Bastion `llama-server -ngl 99`, with every layer held by the Xbox rpcworker over Wi-Fi (3.8 ms RTT).

## Results: warm decode, tok/s

| Model (GGUF) | Native CPU | Native GPU | RPC CPU worker | RPC GPU worker, before (0.1.0.10) | RPC GPU worker, after (0.1.0.11+) | Target |
|---|---|---|---|---|---|---|
| LFM2.5-350M Q4_0 | 94.1 | **108.9** | 45.2 | 22.9 | 44.6 (+95%) | 100 ✅ native |
| LFM2.5-1.2B Q4_0 | 38.3 | **71.3** | 25.4 | 20.6 | 38.9 (+89%) | 40 ✅ native |
| spark-x26-4B Q4_K_M (matched) | 8.8 | **13.65** | 8.1 | 8.0 | 11.3 (+41%) | 20 ❌ |
| qwen3-4B-2507 Q4_K_M | 9.9 | **18.3** | – | – | – | 20 ❌ (close) |
| LFM2.5-8B-A1B MoE | 14.4 | **15.5** | – | – | – | 15 ✅ native |
| qwen3-14B Q4_K_M distributed (19 layers on Xbox) | – | – | – | 2.99 | 3.28 (+9.7%) | 8 ❌ |

- Native GPU TTFT: 0.77 s (350M), 2.54 s (1.2B), 12.3 s (qwen3-4B), 11.6 s (spark-4B, 4K ctx). Cold first request: 0.7-9 s.
- Peak working set: native 4B about 3.8-4.2 GB, worker 4B 3.4 GB, worker 14B 4.58-4.60 GB. The 14B figure is the process working set; the worker's 4500 MiB budget covers buffers only. It was the same with and without the change.
- The 35B distributed retest was skipped: there was no local headroom to justify it, and the 14B is still far from target.

## Bottlenecks found

1. **Worker CPU threadpool (fixed).** The worker splits each token into about 77 CPU runs between GPU MUL_MATs. Each run created and destroyed a fresh ggml threadpool, so the 350M spent 23.5 ms per token there. A persistent threadpool cut that to 2.6 ms.
2. **The GPU sits idle about two thirds of each token (native, not fixed).** Profile of the qwen3-4B decode, 57 ms per token:
   - GPU kernels: 18.5 ms over 254 dispatches. Q4_K runs at 141 GB/s and Q6_K at 116 GB/s, so the kernels themselves are fine.
   - 182 submit-and-fence round trips per token: about 9 ms.
   - CPU activation quantize: 2.9 ms. Command-list recording: 1 ms.
   - CPU ops (rms_norm, mul, add, swiglu, rope, set_rows, attention) plus scheduler splits: about 24 ms.

   The D3D12 backend implements only MUL_MAT, GET_ROWS, bias ADD and ROPE, so every layer bounces CPU↔GPU several times.
3. **Prefill uses matrix-vector kernels.** `d3d12-prefill-columns=4` raises 4B prefill from 58 to 87 tok/s (+50%; TTFT 12.3 → 8.2 s) with no change to decode. Adding `rope` and `gpu-quant` on top made decode slightly worse (17.5).
4. **RPC round trips.** About 11.5 ms of idle time per token between graphs on the 350M, from Wi-Fi RTT and synchronous SET/GET_TENSOR calls.

## Optimisations

| Change | Where | Reversible by | Effect |
|---|---|---|---|
| Persistent CPU threadpool | `rpcworker/worker_gpu.cpp`, `main.cpp` (cfg `cpu_threadpool`, default 1) | `cpu_threadpool=0` in rpcworker.cfg, or reinstall 0.1.0.10 | +41 to +108% RPC decode; output identical |
| SSH keepalive in launch lines | RESPONSIVE-AI / COMPUTE-EXPANSION docs (commit b7ad7f6) | revert the commit | failover hygiene |
| Native bench mode (libllama + D3D12 inside the worker) | `rpcworker/nativebench.cpp`, cfg `native_bench=<gguf>` | off unless set | built and deployed in 0.1.0.12, **not yet measured**: the console's app storage is full (even a 219 MB upload fails with "not enough space on the disk") |
| `d3d12-prefill-columns=4` | stock knob file | delete the file | +50% prefill; tested, then removed when stock was restored |

Correctness: `correct.py` (determinism, reasoning, coding, tool call) produced byte-identical output with the threadpool off and on, apart from random tool-call ids. Each prompt was also stable across two runs.

## Limitations

- Native targets for 4B (20) and the distributed 14B (8) and 35B (10) were not reached. The 4B needs the backend work below.
- No space on the console for the worker's own model copies. Freeing space would mean removing stock models, which I didn't do.
- The RPC path runs over Wi-Fi. Wired Ethernet would cut the round-trip cost.

## Next highest-impact step

Fuse each transformer layer onto the GPU: D3D12 kernels for rms_norm, mul, add, swiglu, rope, set_rows and flash-attention decode, so one token is a single submission instead of 182 and no CPU ops remain. The profile bounds this at about 3× decode (57 ms → about 20 ms on the 4B), which would clear the 20 tok/s target. After that, a tiled GEMM for prefill.

## Repro

```
cd docs/research/distributed/evidence/2026-12-10-xbox-perf
python perfx.py <stock model> <99|0> <tag> 3 128          # native; NCTX=4096 for spark-x26-4b
XCFG="cpu_threadpool=1" python rpcperf.py <gguf> d3d12 <tag> 3 128   # RPC; use cpu for the CPU worker
NGL=19 XGPU_MB=3600 XCFG=... python rpcperf.py qwen3-14b-q4km.gguf d3d12 <tag>   # distributed 14B
XCFG="cpu_threadpool=0|1" python correct.py LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf <tag>
```
Build: `MSBuild rpcworker.vcxproj /p:Configuration=Release /p:Platform=x64 /p:UapAppxPackageBuildMode=SideloadOnly ...`. Deploy with `docs/research/distributed/evidence/2026-12-08-d3d12-mem/deploy.py <msix>`.
