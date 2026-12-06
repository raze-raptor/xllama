# Model capacity, memory and placement for the home cluster

**[estimate] unless marked.** Inputs are stated per row; change them in [`evidence/placement/cluster-sweep.json`](evidence/placement/cluster-sweep.json) and rerun `python3 scripts/distributed-placement.py --sweep <file>`. Nothing on this page was measured on the named machines.

## Device budgets used

Each budget is bytes the inference process may hold for weights, KV and compute buffers after the machine's own reserve. CPU and GPU budgets on a unified-memory console are views of one pool and are never added.

| Device                       | Usable MiB | Read GB/s at decode | Basis                                                                                                                                                                                                                             |
| ---------------------------- | ---------: | ------------------: | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| PC CPU (Ryzen 5 2600, 16 GB) |       8000 |                  25 | Coordinator. Half the RAM, the rest for OS and the coordinator's own buffers. Dual-channel DDR4 effective rate assumed.                                                                                                           |
| Vega 56 (8 GB HBM2, Vulkan)  |       7000 |                 250 | ~60 % of the 410 GB/s nominal; 1 GB left for the driver and desktop. Vulkan backend on GCN5 is **[awaiting HW]**.                                                                                                                 |
| Xbox Series S, CPU worker    |       3000 |                  13 | [uwp-constraints.md §14b](../../uwp-constraints.md#14b--product-peak-gate-3584-mib-policy) peak gate 3584 MiB minus ~580 MiB process overhead; CPU read rate from the repo's measured CPU bandwidth note (§5).                    |
| Xbox Series S, GPU worker    |       3000 |                  60 | **Hypothetical**: needs the worker-side scheduler device ([xbox-worker-design.md](xbox-worker-design.md)). 60 GB/s is under half the measured 143 GB/s GEMV peak (§14d) to allow for CPU-side ops and q8 activation quantisation. |
| Citadel (2× Xeon, 32 GB)     |      16000 |                  20 | Half the RAM: it runs production containers. DDR3, NUMA across two sockets. The x3650 M4 takes Xeon E5-2600/v2 (Sandy/Ivy Bridge): **no AVX2**, so it needs its own `GGML_AVX2=OFF` build.                                        |
| Bastion (i7-1165G7, 8 GB)    |       4000 |                  15 | Always-on box; half its RAM.                                                                                                                                                                                                      |

Links: 800 Mbit/s goodput, 0.5 ms RTT for wired GbE (0.3 ms Citadel). Five round trips per remote stage per token ([host-experiments.md](host-experiments.md#fit-about-five-round-trips-per-remote-stage-per-token)).

## Model shapes

From each model's `config.json` and the GGUF total parameter count on Hugging Face, read 2026-12-06 **[external]**. Q4_K_M taken as ~4.85 bits/weight. MoE `active_fraction` is the share of a layer's bytes read per token (attention + routed experts + shared expert).

| Model           | Params | Layers | Hidden | Attention                                      | MiB/layer | KV KiB/token/layer (avg) | Active share |
| --------------- | -----: | -----: | -----: | ---------------------------------------------- | --------: | -----------------------: | -----------: |
| Qwen3-14B       |  14.8B |     40 |   5120 | GQA 8×128, every layer                         |       190 |                        4 |            1 |
| Qwen3.6-27B     |  26.9B |     64 |   5120 | 1 in 4 full (4×256), rest linear attention     |       220 |                        1 |            1 |
| Qwen3-32B       |  32.8B |     64 |   5120 | GQA 8×128, every layer                         |       280 |                        4 |            1 |
| Gemma-4-26B-A4B |  25.2B |     30 |   2816 | sliding 1024, 1 in 6 full (8×256); 128 experts |       475 |                      1.4 |         0.12 |
| Qwen3.6-35B-A3B |  34.7B |     40 |   2048 | 1 in 4 full (2×256); 256 experts, 8 active     |       490 |                      0.5 |         0.06 |

Release claims to check before choosing: one December 2026 post names a "Qwen 4 35B" ([akitaonrails](https://akitaonrails.com/en/2026/12/04/llm-open-source-benchmark-qwen-4-35b-the-new-champion/)), not verified here. Artificial Analysis ranked Qwen3.5-35B-A3B first among sub-32B open weights in April 2026, Gemma 4 26B-A4B second ([AA](https://artificialanalysis.ai/articles/sub-32b-open-weights)).

## Placement results, single-stream decode (latency objective)

Full table: [`cluster-sweep-latency.md`](evidence/placement/cluster-sweep-latency.md). Pipelined multi-request view: [`cluster-sweep-throughput.md`](evidence/placement/cluster-sweep-throughput.md).

| Model           | Cheapest set that fits   | Placement (layers)          | Est. tok/s |
| --------------- | ------------------------ | --------------------------- | ---------: |
| Qwen3-14B       | PC + Vega                | cpu 12, vega 28             |        8.5 |
| Qwen3.6-27B     | PC + Vega + Xbox S (CPU) | cpu 32, vega 28, xbox 4     |        2.5 |
| Qwen3-32B       | PC + Vega + Citadel      | cpu 24, vega 20, citadel 20 |        1.7 |
| Gemma-4-26B-A4B | PC + Vega + Xbox S (CPU) | cpu 15, vega 13, xbox 2     |       19.7 |
| Qwen3.6-35B-A3B | PC + Vega + Citadel      | cpu 15, vega 12, citadel 13 |       24.0 |

What the table says:

- **Sparse MoE is the lever.** A 26 to 35B MoE reads 6 to 12 % of its bytes per token, so slow capacity (PC DDR4, Citadel) costs little time. Dense 27 to 32B models fall to 1.7 to 2.5 tok/s, under the 5 tok/s target, because every byte on a slow device is read every token.
- **Network is a few ms per token** in every fitted row (1.6 to 2.9 ms). It is not the bottleneck.
- **The Series S as a CPU worker adds ~3 GB of capacity and little speed.** It tips Gemma-4-26B-A4B and Qwen3.6-27B into fitting without Citadel. Citadel's 16 GB matters more for the 35B MoE.
- **The Series S as a GPU worker** (hypothetical) raises Qwen3-14B from 8.5 to 14.3 tok/s and Gemma-4 from 19.7 to 25.3. That is the case for stage 2 of the worker design.
- **Slow workers are dropped when not needed.** Bastion never appears in a latency-optimal row; it shows up only in the throughput objective, where pipelined requests overlap stages.

## Memory risks the optimiser does not model

- The output head and token embeddings (0.5 to 1.4 GB on these vocabularies) sit on the coordinator or the last stage. They are folded into each device's `compute_mib` reserve, which is crude.
- The RPC worker's compute buffer was 300 to 600 MiB for a 0.5B model at batch 2048 **[sim]**; it scales with batch and hidden size. Keep `-ub` small on console workers.
- llama.cpp splits automatically by reported free memory, without subtracting the compute buffer. The experimental budget patch makes the reported number the budget, so set the budget below the real ceiling.
- No mmap in the console path ([uwp-constraints.md §1](../../uwp-constraints.md)); weights arrive by socket into heap buffers, so the loader's peak is the share plus one transfer chunk.

## SSD-backed experts

Not pursued here. [ADR 0015](../../adr/0015-distributed-experts-and-ssd.md) and the #479 → #481 chain own it. With 3 GB of residency per console and 0.06 active share, a 35B-A3B layer reads ~30 MiB per token; streaming cold experts from console SSD at a few hundred MB/s would cost more per token than a LAN hop to a machine that holds them resident. Distribution beats SSD streaming on this cluster as long as a machine with spare RAM (Citadel) exists.
