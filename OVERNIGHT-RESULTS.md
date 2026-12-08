# Overnight results — Qwen3-14B across Xbox Series S + Bastion (2026-12-08)

> **STATUS: IN PROGRESS** (checkpoint, revised as runs finish). Branch
> `xboxai/rpc-worker`, committed locally, not pushed.

## Summary (five lines)
1. **Best model+quant so far:** _pending 14B Q4_K_M GPU test_ — Q3_K_S cannot use the GPU (see below).
2. **Fastest verified split:** _pending_ (4B Bastion-only 6.81 tok/s is fastest overall but not a split).
3. **Measured GPU speedup vs identical CPU split:** 4B = **0.96×** (GPU slightly slower); 14B Q3_K_S = **1.00×** (GPU never engages — unsupported quant); 14B Q4_K_M = _pending_.
4. **Peak memory:** 4B split Bastion ≈3.97 GB RSS, Xbox ≈2.10 GB WS; 14B Q3_K_S/ngl20 Bastion ≈3.3 GB, Xbox ≈3.77 GB. _14B Q4_K_M pending._
5. **Biggest remaining blocker:** the Xbox D3D12 backend supports only Q4_0/Q4_K/Q6_K/Q5_K/IQ4_XS/IQ3_XXS matmul — **Q3_K is unsupported, so GPU offload does nothing for Q3_K_S**; and split decode is latency/compute-bound, slower than a single box whenever the model fits one.

## Method
Model files on Bastion (`~/xboxai-rpc/models/`). Coordinator = Bastion
`llama-server` (RPC build), `--rpc 192.168.0.141:50052 -ngl N`. Worker =
Xbox `rpcworker` 0.1.0.5, `device=cpu|d3d12`, budget 4500 MiB, Game
designation. Prompt fixed; `temperature=0 seed=1 n_predict=200 ignore_eos=true
cache_prompt=false` (every run does a full fresh prefill + exactly 200 decoded
tokens, so decode tok/s and TTFT are directly comparable). 1 warmup + 3 warm
measured runs per config; medians reported. Peak RSS/swap sampled on Bastion
and WorkingSet on Xbox during generation. GPU matmul / CPU-node counts read
from the worker log.

## Benchmark table (medians of 3 warm runs)

### 4B — Spark-X2.6-4B Q4_K_M, 36 layers, ctx 4096
| Config | ngl | decode tok/s | TTFT ms | Bastion peak RSS | Xbox peak WS | GPU matmuls/tok | CPU nodes/tok |
|---|---|---|---|---|---|---|---|
| Bastion-only | 0 | **6.807** | 2367 | 5343 MiB | — | — | — |
| CPU-split (Xbox CPU) | 10 | **3.050** | 3158 | 3967 MiB | 2102 MiB | 0 | all |
| GPU-split (Xbox D3D12) | 10 | **2.943** | 3187 | 3972 MiB | 2102 MiB | 36 | 285 |

GPU evidence (D3D12): 36 weights repacked host→`D3D12_Weights` once and cached
(no per-token re-repack); sustained 36 matmuls + 285 CPU nodes per token across
all 768 tokens. **GPU is ~4% slower than the Xbox CPU here** — per-token RPC
round-trip + Series-S GPU on tiny matmuls cost more than they save.

### 14B — Qwen3-14B Q3_K_S, 40 layers, ngl20 (blocks 0–19 Bastion, 20–39+output Xbox)
| Config | ctx | decode tok/s | TTFT ms | Bastion peak RSS | Xbox peak WS | GPU matmuls/tok |
|---|---|---|---|---|---|---|
| CPU-split | 4096 | **0.855** | 5474 | 3270 MiB | 3771 MiB | 0 |
| D3D12-split | 4096 | **0.836** | 5532 | 3355 MiB | 3771 MiB | **0 (unsupported)** |

**Q3_K_S + D3D12 = no GPU work.** Worker log: `gpu_matmuls=0 weights_on_gpu=0`
— every Q3_K matmul weight was rejected by `supports_op` (Q3_K not in the
backend's supported list), so the "GPU split" ran 100% on the Xbox CPU. The two
configs are therefore identical within noise. _ctx 2048 recheck + Q4_K_M
(supported quant) pending._

## Blockers / notes
- **Q3_K unsupported on D3D12** (tensor type `Q3_K`, op `MUL_MAT`). To get any
  GPU engagement on 14B, must use Q4_K_M / Q5_K / Q6_K.
- Bastion has only 7 GB RAM (~1.7 GB swap already used by other services);
  14B placements must stay Bastion-light. At ngl20 Q3_K_S there was no extra
  paging (swap steady).
- Stock xllama preserved; Citadel untouched.

## Reproduce
```bash
# Worker (Xbox), cfg device=cpu|d3d12, then on Bastion:
cd ~/xboxai-rpc/build/rpc/bin
GGML_RPC=1 ./llama-server -m ~/xboxai-rpc/models/<model>.gguf \
  --rpc 192.168.0.141:50052 -ngl <N> -c <ctx> --host 127.0.0.1 --port 8099
```
