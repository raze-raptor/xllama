# Qwen3-14B Q4_K_M, Xbox D3D12 + Bastion, ctx 4096: paging and bottleneck study (2026-12-08)

## Before / after (same GGUF, -ngl 19, ctx 4096, f16 KV, same prompt, 3 warm 200-token runs)
| | decode tok/s (median; runs) | TTFT median | load | Xbox peak WS | Bastion llama-server RSS, load / decode | Bastion swap occupied, load / decode | Bastion active paging, warm decode |
|---|---|---|---|---|---|---|---|
| Before: gpu_weights_mb=3300 | 3.117 (3.116, 3.117, 3.123) | 2735 ms | 206 s | 4447 MiB | 5778 / 4926 MiB | 5332 / 3205 MiB | swap-in ≤0.1 MiB/s, swap-out 0, server major faults 0/s |
| **After: gpu_weights_mb=3600** | **3.137** (3.135, 3.139, 3.137) | 2767 ms | 190 s | 4451 MiB | 5780 / 5048 MiB | 5335 / 3363 MiB | swap-in ≤0.33 MiB/s, swap-out 0, server major faults 0/s |
| Q3_K_S CPU fallback (earlier) | 3.29 | 4767 ms | — | 3533 MiB | — | — | — |

**Use this config:** worker 0.1.0.10 with `device=d3d12`, `gpu_weights_mb=3600`, `budget_mb=4500`, `-ngl 19`, ctx 4096. It decodes at 3.14 tok/s. That is +0.6%: small, but every after run beat every before run.
- **Correctness:** coding and reasoning answers pass, and they are byte-identical after a worker restart and to the 3300 MiB baseline (`corr3600.json`).
- **Against the fallback:** it does **not** beat 3.29 tok/s. Use Q3_K_S on CPU when raw speed matters, and Q4_K_M with this config when quality matters (its time to first token is also 1.7 s shorter).

## Measurements (step 1)
- **Bastion paging.** Bastion pages heavily only while the model loads: about 19 MiB/s in and 19 MiB/s out, ~3500 major faults/s, ~200 s. During warm prefill and decode, active paging is about zero. The ~3.2 GiB of swap still occupied then is stale, not being used. Paging does not limit decode speed.
- **Xbox profile per token** (0.1.0.10 timers, 64-token windows): total ~320 ms, of which:
  - **~234 ms waiting for Bastion.** This is Bastion's 21 layers plus the output head, plus network time.
  - **86 ms Xbox compute:** GPU 32 ms (106 runs), CPU fallback 54 ms (attention, norms, 10 CPU-side weights), setup 0.1 ms.
- **Largest cost: Bastion compute.** It is memory-bandwidth bound: about 5 GB of weights per token in about 230 ms is roughly 20 GB/s, the practical limit of the i7-1165G7's DDR4. Using 8 threads is slower than 4 (on 4B: 6.5 vs 7.2 tok/s), so thread tuning cannot help.

## Changes tried (step 2)
- **Placement change, `-ngl 20`: refused by the 4500 MiB budget.** The 20-layer weight buffer (about 4242 MiB) was accepted, but the 304 MiB KV buffer was refused (raw log in `measure-ngl20.log`). Fitting it needs about 4672 MiB, about 172 MiB over the budget.
- **Runtime change, `gpu_weights_mb` 3300 → 3600: kept.**
  - Moved 3 more weights to the GPU: 126 weights, 3421 MiB, with 0 D3D12 allocation failures.
  - Xbox compute fell from 86 to 83 ms per token.
- Profiling timers were added to the worker as 0.1.0.10. Behaviour is otherwise unchanged from 0.1.0.9.

## Why 3.29 tok/s is out of reach here, and what an extra 4 GiB would do
- **Target:** beating 3.29 tok/s needs ≤ 304 ms per token, 15 ms less than now.
- **Only real lever: move layers to the Xbox.** Each layer moved saves about 11 ms on Bastion and costs about 4.5 ms on the Xbox. About 3 layers (-ngl 22) would be needed, roughly 4.33 + 0.66 GiB more Xbox memory.
- **Where the Xbox limit is:** the Xbox title limit is 5120 MiB, with the worker at a peak WS of 4.45 GiB. Getting there would mean raising the 4500 MiB budget, which this goal ruled out, and quantizing the KV cache.
- **An extra 4 GiB of RAM in Bastion** would remove load-time paging: about 19 MiB/s, which should bring loads well under the current ~200 s. It would **not** speed up decode. Decode already runs without paging and is limited by memory bandwidth, not capacity, so extra RAM helps loads only.

## Reproduce
Worker `rpcworker.cfg` (LocalState):
```
endpoint=192.168.0.141:50052
budget_mb=4500
allow=192.168.0.43
threads=6
device=d3d12
gpu_weights_mb=3600
```
Bastion:
```bash
cd ~/xboxai-rpc/build/rpc/bin
GGML_RPC=1 ./llama-server -m ~/xboxai-rpc/models/qwen3-14b-q4km.gguf \
  --rpc 192.168.0.141:50052 -ngl 19 -c 4096 --host 127.0.0.1 --port 8099
```
- **Measurement:** `XGPU_MB=3600 python measure.py <tag> 19 d3d12`, run from `evidence/2026-12-08-q4km-perf/`, which also has the Bastion 1 s sampler, phase marks, worker logs and correctness JSON.
- **Rollback:** set `gpu_weights_mb=3300`, or reinstall the 0.1.0.9 msix from `rpcworker/AppPackages/`.

Cleanup: stock xllama restored (`/health` 200, v1.12.0.2849). Bastion has no test processes left and swap is back to 1.8 GiB. Citadel untouched; long-context testing still paused.
