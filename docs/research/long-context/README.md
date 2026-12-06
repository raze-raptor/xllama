# Long context (400K–1M+) on consumer hardware

**LC-0 desk research, 2026-12-06.** Nothing here is a physical-hardware result. Every number is labelled by the class it belongs to:

- **Theoretical estimate**: arithmetic from a model's published shape, produced by [`scripts/longctx-memory.py`](../../../scripts/longctx-memory.py). Shapes are transcribed from config.json and are not yet checked against a GGUF.
- **Measured (repo)**: an existing receipt in this repository, linked.
- **Unverified hypothesis**: a claim that needs a run before anyone repeats it.

Distributed placement, transport and SSD expert streaming are owned by [research/distributed](../distributed/README.md) and the [SSD assessment](../../ssd-inference-assessment.md). This note only adds the context-length axis and does not restate their models.

## Verdict up front

Native attention over 1M tokens is out of reach on this cluster for any model worth running, and the binding limit is prefill time, not memory. A hybrid model with few attention layers can _hold_ 400K–1M tokens of state in 2–9 GiB (theoretical estimate), but filling that state costs one full forward pass per token, and at the prefill rates these CPUs and GPUs reach the first 1M-token answer arrives hours after the question (unverified hypothesis, gate LC-2). The usable product is a native window of 64K–256K on a hybrid model, plus persistent prefix caching so a long document is prefilled once, plus retrieval clearly labelled as retrieval for anything larger.

## Memory, theoretical estimate

Context state only (KV plus fixed recurrent or sliding-window state). Weights are a separate table. Regenerate with `python3 scripts/longctx-memory.py`.

### KV cache `f16` (GiB of context state, weights excluded)

| Model                                    | KiB/token | native |  64K | 128K | 256K | 400K |  800K |    1M |    2M |
| ---------------------------------------- | --------: | -----: | ---: | ---: | ---: | ---: | ----: | ----: | ----: |
| Llama-3.1-8B (dense GQA)                 |     128.0 |   128K |  7.8 | 15.6 | 31.2 | 48.8 |  97.7 | 122.1 | 244.1 |
| Qwen3-8B (dense GQA)                     |     144.0 |   128K |  8.8 | 17.6 | 35.2 | 54.9 | 109.9 | 137.3 | 274.7 |
| Qwen3-4B (dense GQA)                     |     144.0 |   128K |  8.8 | 17.6 | 35.2 | 54.9 | 109.9 | 137.3 | 274.7 |
| GLM-4.5-Air (dense-attn MoE)             |     184.0 |   128K | 11.2 | 22.5 | 44.9 | 70.2 | 140.4 | 175.5 | 351.0 |
| Gemma-3-4B (5:1 SWA-1024)                |      20.0 |   128K |  1.3 |  2.6 |  5.0 |  7.7 |  15.4 |  19.2 |  38.3 |
| LFM2-1.2B (conv + 6 GQA)                 |      12.0 |    32K |  0.7 |  1.5 |  2.9 |  4.6 |   9.2 |  11.4 |  22.9 |
| Qwen3-Next-80B-A3B (3:1 DeltaNet)        |      24.0 |   256K |  1.5 |  3.0 |  5.9 |  9.2 |  18.4 |  23.0 |  45.8 |
| Qwen3.5-9B (3:1 DeltaNet)                |      32.0 |   256K |  2.0 |  4.0 |  7.9 | 12.3 |  24.5 |  30.6 |  61.1 |
| Granite-4.0-H-Tiny (Mamba2 + 4 GQA)      |      16.0 |   128K |  1.0 |  2.0 |  4.0 |  6.2 |  12.3 |  15.3 |  30.6 |
| Nemotron-3-Nano-30B-A3B (Mamba2 + 6 GQA) |       6.0 |     1M |  0.4 |  0.8 |  1.5 |  2.3 |   4.6 |   5.8 |  11.5 |
| DeepSeek-V3 (MLA)                        |      68.6 |   128K |  4.2 |  8.4 | 16.8 | 26.2 |  52.4 |  65.4 | 130.9 |
| Kimi-Linear-48B-A3B (3:1 KDA + MLA)      |       7.9 |     1M |  0.6 |  1.1 |  2.0 |  3.1 |   6.1 |   7.6 |  15.1 |

### KV cache `q8_0` (GiB of context state, weights excluded)

| Model                                    | KiB/token | native | 64K | 128K | 256K | 400K | 800K |   1M |    2M |
| ---------------------------------------- | --------: | -----: | --: | ---: | ---: | ---: | ---: | ---: | ----: |
| Llama-3.1-8B (dense GQA)                 |      68.0 |   128K | 4.2 |  8.3 | 16.6 | 25.9 | 51.9 | 64.8 | 129.7 |
| Qwen3-8B (dense GQA)                     |      76.5 |   128K | 4.7 |  9.3 | 18.7 | 29.2 | 58.4 | 73.0 | 145.9 |
| Qwen3-4B (dense GQA)                     |      76.5 |   128K | 4.7 |  9.3 | 18.7 | 29.2 | 58.4 | 73.0 | 145.9 |
| GLM-4.5-Air (dense-attn MoE)             |      97.8 |   128K | 6.0 | 11.9 | 23.9 | 37.3 | 74.6 | 93.2 | 186.4 |
| Gemma-3-4B (5:1 SWA-1024)                |      10.6 |   128K | 0.8 |  1.4 |  2.7 |  4.2 |  8.2 | 10.2 |  20.4 |
| LFM2-1.2B (conv + 6 GQA)                 |       6.4 |    32K | 0.4 |  0.8 |  1.6 |  2.4 |  4.9 |  6.1 |  12.2 |
| Qwen3-Next-80B-A3B (3:1 DeltaNet)        |      12.8 |   256K | 0.9 |  1.6 |  3.2 |  4.9 |  9.8 | 12.2 |  24.4 |
| Qwen3.5-9B (3:1 DeltaNet)                |      17.0 |   256K | 1.1 |  2.1 |  4.2 |  6.5 | 13.0 | 16.3 |  32.5 |
| Granite-4.0-H-Tiny (Mamba2 + 4 GQA)      |       8.5 |   128K | 0.6 |  1.1 |  2.1 |  3.3 |  6.5 |  8.2 |  16.3 |
| Nemotron-3-Nano-30B-A3B (Mamba2 + 6 GQA) |       3.2 |     1M | 0.2 |  0.4 |  0.8 |  1.3 |  2.5 |  3.1 |   6.1 |
| DeepSeek-V3 (MLA)                        |      36.5 |   128K | 2.2 |  4.5 |  8.9 | 13.9 | 27.8 | 34.8 |  69.5 |
| Kimi-Linear-48B-A3B (3:1 KDA + MLA)      |       4.2 |     1M | 0.4 |  0.6 |  1.1 |  1.7 |  3.3 |  4.1 |   8.1 |

### KV cache `q4_0` (GiB of context state, weights excluded)

| Model                                    | KiB/token | native | 64K | 128K | 256K | 400K | 800K |   1M |   2M |
| ---------------------------------------- | --------: | -----: | --: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.1-8B (dense GQA)                 |      36.0 |   128K | 2.2 |  4.4 |  8.8 | 13.7 | 27.5 | 34.3 | 68.7 |
| Qwen3-8B (dense GQA)                     |      40.5 |   128K | 2.5 |  4.9 |  9.9 | 15.4 | 30.9 | 38.6 | 77.2 |
| Qwen3-4B (dense GQA)                     |      40.5 |   128K | 2.5 |  4.9 |  9.9 | 15.4 | 30.9 | 38.6 | 77.2 |
| GLM-4.5-Air (dense-attn MoE)             |      51.8 |   128K | 3.2 |  6.3 | 12.6 | 19.7 | 39.5 | 49.4 | 98.7 |
| Gemma-3-4B (5:1 SWA-1024)                |       5.6 |   128K | 0.5 |  0.8 |  1.5 |  2.3 |  4.4 |  5.5 | 10.8 |
| LFM2-1.2B (conv + 6 GQA)                 |       3.4 |    32K | 0.2 |  0.4 |  0.8 |  1.3 |  2.6 |  3.2 |  6.4 |
| Qwen3-Next-80B-A3B (3:1 DeltaNet)        |       6.8 |   256K | 0.5 |  0.9 |  1.7 |  2.6 |  5.2 |  6.5 | 12.9 |
| Qwen3.5-9B (3:1 DeltaNet)                |       9.0 |   256K | 0.6 |  1.1 |  2.2 |  3.5 |  6.9 |  8.6 | 17.2 |
| Granite-4.0-H-Tiny (Mamba2 + 4 GQA)      |       4.5 |   128K | 0.3 |  0.6 |  1.2 |  1.8 |  3.5 |  4.4 |  8.6 |
| Nemotron-3-Nano-30B-A3B (Mamba2 + 6 GQA) |       1.7 |     1M | 0.2 |  0.3 |  0.5 |  0.7 |  1.3 |  1.7 |  3.3 |
| DeepSeek-V3 (MLA)                        |      19.3 |   128K | 1.2 |  2.4 |  4.7 |  7.4 | 14.7 | 18.4 | 36.8 |
| Kimi-Linear-48B-A3B (3:1 KDA + MLA)      |       2.2 |     1M | 0.2 |  0.4 |  0.6 |  0.9 |  1.8 |  2.2 |  4.3 |

### Weights at ~4.5 bits/parameter (GB, context-independent)

| Model                                    | Weights |
| ---------------------------------------- | ------: |
| Llama-3.1-8B (dense GQA)                 |     4.9 |
| Qwen3-8B (dense GQA)                     |     5.0 |
| Qwen3-4B (dense GQA)                     |     2.5 |
| GLM-4.5-Air (dense-attn MoE)             |    68.0 |
| Gemma-3-4B (5:1 SWA-1024)                |     2.5 |
| LFM2-1.2B (conv + 6 GQA)                 |     0.8 |
| Qwen3-Next-80B-A3B (3:1 DeltaNet)        |    45.0 |
| Qwen3.5-9B (3:1 DeltaNet)                |     5.5 |
| Granite-4.0-H-Tiny (Mamba2 + 4 GQA)      |     4.0 |
| Nemotron-3-Nano-30B-A3B (Mamba2 + 6 GQA) |    18.0 |
| DeepSeek-V3 (MLA)                        |   380.0 |
| Kimi-Linear-48B-A3B (3:1 KDA + MLA)      |    28.0 |

How to read it against the budgets:

| Node                       | Budget for weights + context                                                      | Source                                                                                                                                                                     |
| -------------------------- | --------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Xbox Series S              | Heap ceiling measured; GPU pool separate                                          | Measured (repo): [uwp-constraints §14a](../../uwp-constraints.md#14a--heap-ceiling-4864-mb-committed-2026-07-29), [§7](../../uwp-constraints.md#7-gpu-memory-pool--detail) |
| Bastion (i7-1165G7, 8 GB)  | Roughly 5–6 GB after OS; 10–13 GB if upgraded to 16 GB. Iris Xe shares system RAM | Theoretical estimate                                                                                                                                                       |
| Gaming PC (Vega 56, 16 GB) | 8 GB VRAM plus roughly 12 GB usable system RAM                                    | Theoretical estimate                                                                                                                                                       |
| Citadel                    | Storage only: prefix-cache files and retrieval index. No inference, by design     | Operator constraint                                                                                                                                                        |

What fits at all, any node, q8_0 KV (theoretical estimate):

- **Dense GQA (Llama, Qwen3 dense, GLM)**: 64K is already 4–6 GiB of KV. 128K needs the PC. 400K+ does not fit anywhere in the cluster, even at q4_0. Rule them out for this programme.
- **Gemma-3-4B**: 1M fits in 10 GiB, but the model is trained for 128K and the global layers past it are extrapolation. Memory says yes; the model says no.
- **Qwen3.5-9B class (3:1 DeltaNet hybrid)**: 400K in 6.5 GiB, 1M in 16 GiB, plus 5.5 GB of weights. Native 256K. The best match for the PC (weights in VRAM, KV in RAM) at 256K, and the realistic candidate for a 400K extension run.
- **Nemotron-3-Nano / Kimi-Linear (1M native)**: the state is tiny (1M ≈ 3–4 GiB at q8_0), but the weights are 18–28 GB at 4.5 bits. Only the PC with weights partly in RAM, or the layer-split path owned by [distributed](../distributed/README.md), can host them. These are the only families in the table trained for 1M, so they are the only honest route to a native 800K–1M claim.
- **MLA (DeepSeek-V3)**: MLA cuts KV about 2× against an 8-head GQA model of similar depth, nowhere near enough on its own, and the models are too large.

Fixed-state figures (DeltaNet, Mamba2, KDA, sliding window) are rough: they depend on head counts and dtype that vary per release. Check the GGUF before trusting the third significant figure.

## Advertised context is not usable context

Any score below is a claim that needs a run on our quantisation, KV type and context length before it guides a choice. The rules this programme holds itself to:

- A model's window is the length it was trained or fine-tuned at. YaRN/RoPE scaling past that is "extended", reported separately.
- A needle-in-a-haystack pass proves retrieval of one fact. It says almost nothing about multi-hop reasoning or instruction retention. RULER (multi-key NIAH, variable tracking, aggregation), MRCR (multi-round coreference over long chat), BABILong (reasoning facts in long distractor text) and LongBench v2 (realistic long-document QA and code) test what we care about. Published results generally show effective length well below advertised length on RULER-style tasks; we measure ours rather than quote theirs.
- Quantised KV is not free. q8_0 is usually close to f16; q4_0 K is the one that hurts, and the damage grows with length because errors accumulate across more keys. Every bench row records K and V types separately.
- Retrieval-augmented context is a different product. A RAG answer over 1M tokens of documents is reported as "retrieval over N tokens, native window W", never as "1M context".

## What llama.cpp at the pin already gives us

Checked in the `llama.cpp` submodule at the current pin (source inspection, not runs):

- KV types: `--cache-type-k/-v` accept f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1 (`common/arg.cpp`). Quantised V needs flash attention.
- Hybrid and recurrent memory: `llama-memory-hybrid*.cpp`, `llama-memory-recurrent.cpp`, sliding-window `llama-kv-cache-iswa.cpp`, and DeepSeek sparse-attention caches (`llama-kv-cache-dsa*.cpp`). Architectures present include `QWEN3NEXT`, `QWEN35`, `QWEN35MOE`, `NEMOTRON_H(_MOE)`, `GRANITE_HYBRID`, `KIMI_LINEAR`, `MINIMAX_M2/M3/01`, `LFM2`, `GEMMA3`, `DEEPSEEK2`.
- Persistence: `--slot-save-path` (server slot save/restore) and `--cache-reuse` (reuse a matching prefix by KV shifting).
- xllama already owns a hybrid-cache prefix plan in `include/xllama/prefix_snapshot.h` and context-shift admission in `context_shift.h`. A persistent on-disk prefix snapshot is an extension of that header, not a new subsystem.

Not found at the pin: TurboQuant-style (rotation plus low-bit) KV quantisation as a cache type. That is an upstream question; track it, do not fork it.

## Gates

Each gate produces a receipt under `bench/results/` with hardware, model hash, K/V types, n_ctx and task. Gate numbering follows the distributed programme's style; none of these duplicates its DC gates.

| Gate | Question                                                                                                                                                                              | Where             | Output                                       |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------- | -------------------------------------------- |
| LC-1 | Do the calculator's shapes match the GGUFs? Read `*.attention.head_count_kv`, `key_length`, block count and layer pattern from each candidate's header and correct the table          | Linux host        | Corrected `longctx-memory.py` rows           |
| LC-2 | Prefill tok/s and peak RSS at 16K, 64K, 128K, 256K for one hybrid (Qwen3.5 small) and one dense control, f16 vs q8_0 vs q4_0 KV, `llama-bench -p` with `-fa 1`                        | Bastion, PC       | Prefill curve; the hours-to-1M extrapolation |
| LC-3 | Quality at length: RULER subset plus a multi-needle and variable-tracking set at 32K→max fitting length, each KV type                                                                 | PC                | Accuracy vs length vs KV type                |
| LC-4 | Prefix persistence: save a 128K prefilled state to Citadel storage, restore on another session, measure restore time against re-prefill, check bitwise-equal logits on the next token | Bastion + Citadel | Restore-vs-prefill ratio                     |
| LC-5 | Series S: largest n_ctx the heap ceiling admits for the shipping hybrid (LFM2 family) with q8_0 KV, through `memory_admission.h`                                                      | Series S          | Physical-hardware receipt                    |
| LC-6 | Retrieval tier: chunked index on Citadel, retrieval into a 64K native window, scored on the LC-3 tasks against native long context where native fits                                  | Bastion/PC        | Retrieval vs native, same tasks              |

LC-1 and LC-2 come first: LC-2 decides whether 400K is a product or a demo. If prefill on the PC is under roughly 500 tok/s at 128K, a 400K prompt takes over 13 minutes before the first token, and the programme should pivot to LC-4 plus LC-6 as the main line.

## Things this note deliberately does not claim

- No tok/s figures for any node: none have been run.
- No benchmark scores for any named model: quote them only from a receipt.
- No statement that retrieval reaches 1M "context".
