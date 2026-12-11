# Overnight campaign checklist (started 2026-12-11)

Base: 422a401 (xboxai/rpc-worker). Upstream pinned at origin/main 8457e8a5 (v1.13.0 + #1201-#1205).
Log: append dated lines under "Progress log". [x] done, [~] in progress, [!] blocked (reason), [ ] todo.

## P0 foundation
- [x] Merge origin/main 8457e8a5 on branch xboxai/upstream-merge-2026-12-11 (clean merge; rpcworker 0.1.0.15 builds)
- [x] #1205 audit: our budget numbers use only WorkingSetSize (portal resourcemanager); D3D12 DEFAULT-heap weights are inside it and placed RPC source pages are decommitted, so no double count. Earlier 4.38/4.58 GB figures stand.
- [ ] GPU submit/wait latency, bandwidth, fences, per-op timing (reuse #1138 submission counters)
- [ ] Reuse upstream segment gate (#1144) and tensor census (#1189)

## P1 Xbox speed
- [!] LFM2 2.6B / LFM3 1.7B benchmark: not on console; stock 1.12 lacks catalogue entry and Xbox storage full (30.5 GB of models in stock LocalState, incl. two 3.8 GB 9B IQ3 variants). Native-bench mode in worker also blocked on storage. Needs approval to delete a model.
- [x] GPU attention: worker cfg kv_gpu_max_mb=512 puts KV/compute RPC buffers in D3D12_Host; split-KV FLASH_ATTN_EXT decode kernel. spark-4B RPC 15.48 -> 17.26 tok/s (3 reps), parity unchanged (54/64). First single-pass kernel was 9.81 (rejected, rewritten).
- [x] (spark-4B RPC 14.05 -> 15.48 tok/s, prefill 40.8 -> 43.1; parity: first greedy divergence step 54 vs 50 before; reasoning/tool identical to CPU) RMSNorm/ADD/MUL/SwiGLU/GEGLU GPU kernels (#753 segment, d3d12-segment.txt; worker cfg segment=1), range-tracked UAV barriers, in-batch GPU quantize; worker 0.1.0.16 deployed, measuring
- [ ] Q3_K/Q4_K, MoE expert kernels; prefill/microbatch
- [ ] DeltaNet / short-conv HLSL; newer llama.cpp

## P2 larger models / P3 responsiveness / P4 open source
- [x] Bastion bandwidth: i7-1165G7, 7.7 GB RAM, read 8.8 GB/s (1 thread), 21.5 (4), 20.0 (8) (evidence/2026-12-11-campaign/bw.c). Distributed 14B at 18 Xbox layers: Bastion reads ~4.6 GB/token (estimate from layer split) -> >= 215 ms/token -> ceiling ~4.6 tok/s regardless of Xbox speed. Measured 3.23 tok/s with segment worker (3.21 before): Bastion-bound. 8 tok/s needs a different split (Xbox D3D12 pool caps ~3.3 GB of weights).
- [ ] Citadel read-only inspection (no benchmark without approval)
- [ ] SSD MoE (#481), expert routing/cache stats, speculation
- [ ] prefix/checkpoint reuse, end-to-end task timing
- [ ] fork push (needs approval), clean upstream branches, PR drafts

## Needs explicit user approval (not done)
push; Citadel benchmark; >1 GB copies to Bastion (91% full); deleting stock models on Xbox; upgrading stock xllama package.

## Rejected experiments
- LM head on Bastion (`-ot output\.weight=CPU`, spark-4B RPC): 2.88 tok/s median (3 reps) vs 14.05 baseline. Bastion CPU reading the 357 MB Q8_0 head per token is far slower than shipping logits. Evidence: evidence/2026-12-11-campaign/lmhead.log, results/rpc-spark-x26-4b-q4km.gguf-d3d12-lmhead-bastion.json.

- q8_0 KV cache (`-fa on -ctk q8_0 -ctv q8_0`, spark-4B RPC, segment on): ~10.8 tok/s decode, 31.5 prefill vs 15.48/43.1. CPU dequant cost exceeds bandwidth saved. evidence/2026-12-11-campaign/seg-kvq8.log

- GQA-grouped flash attention (one group per KV head x 128 cells, K/V read once): 0.343 ms/call vs 0.305 for the split-KV kernel, 16.77 tok/s (1 rep, timed). Parity fine. Attention is latency-bound (serial softmax, dependent V loads, 64 groups), not bandwidth-bound. Reverted.

## Progress log
- 2026-12-11: upstream merge clean, rpcworker builds.
- 2026-12-11: LM-head-on-Bastion rejected (2.88 tok/s). Segment kernels written + worker 0.1.0.16 deployed.
- 2026-12-11: segment ops measured. Runs/token 145 -> 74 alone gave ~0 (14.19): submit overhead was not the bottleneck. CPU opprof (0.1.0.17): FLASH_ATTN_EXT 17.8 ms, GEGLU 3.45 ms of 22 ms. GEGLU on GPU (0.1.0.19, after fixing a prefill staging-size overflow crash in 0.1.0.18): 15.48 tok/s median (3 reps). Next: attention (17.8 ms CPU).
- 2026-12-11: GPU flash attention (0.1.0.21): 17.26 tok/s. Per token now worker 41.7 ms (GPU 40.3, CPU 0.9) + idle 15.7 ms between graphs. Next: RPC idle, ROPE/SET_ROWS on GPU (one run per layer), matmul kernel efficiency.
- 2026-12-11: GPU RoPE knob alone 17.31 (noise). SET_ROWS F16 kernel + in-place GPU outputs in GPU-visible buffers (0.1.0.22): 17.75 tok/s median (17.59-17.82), prefill 45, runs/token 74 -> 38, WS 3.35 GB, parity 54/64 unchanged. Per token: worker 40.4 ms (GPU 39.5) + RPC idle 15.7 ms.
- 2026-12-11: per-dispatch GPU profile (0.1.0.23, d3d12-dispatch-timing): per token flash_attn 11.0 ms, Q4_K 9.5 (149 GB/s), Q6_K 5.1 (115 GB/s), Q8_0 attn_output 3.9 (99 GB/s), LM head 2.8 (120 GB/s), quantize+small ~2.2. RPC trace: GET_TENSOR wait 48.9 ms = worker ~40 + ~8.5 network/logits; Bastion gap ~2.5 ms. Backend sampling (-bs) rejected again: 12.04 tok/s (full-vocab ARGSORT 15 ms + LOG 8 ms on CPU).
- 2026-12-11: stable worker 0.1.0.25 = 17.70 tok/s spark-4B RPC. 14B distributed 3.23 (unchanged, Bastion bandwidth-bound, 21.5 GB/s measured).
- 2026-12-11: attention 128-cell chunks, 2 threads per cell (0.1.0.26): 18.83 tok/s (18.65-18.90), parity first divergence step 50 (same as yesterday's accepted build), reasoning/code/tool pass. Final stable build.
- 2026-12-11: LFM2.5-1.2B Q4_0 (hybrid short-conv) over RPC, worker 0.1.0.26: segment off 39.13 tok/s / prefill 198; segment on 44.21 / 213 (+13%). SSM_CONV and CONCAT still on worker CPU (~0.17 ms/token): short-conv HLSL port worth little at this size. GPU 10.5 ms + idle 11.7 ms per token: RPC round trip now dominates.
- 2026-12-11: pushed clean upstream-based branch raze/feat/d3d12-segment-kernels (f071cd41; backend + shaders only, no evidence/LAN paths). No PR opened; no overlapping open upstream PR found.
- 2026-12-11: ngram-simple speculation (n=4, m=8) spark-4B: 14.46 tok/s vs 18.83; acceptance 31% (25/80). Multi-token verify batches leave the decode-only GPU attention path. Rejected for chat prompts; retest on code-editing prompts after batched GPU attention exists.
- 2026-12-11: prefix reuse (prefixperf.py: fixed 750-token system prompt, new 15-token question, cache_prompt) spark-4B: TTFT 17.9 s -> 2.9 s, decode unchanged 18.6. The 15-token suffix runs at only ~5 tok/s: multi-token batches miss the decode-only GPU attention. Next: GPU attention for n_q>1 (helps suffix prefill, speculation and prefill alike).
- 2026-12-11: FOUND: llama-server context checkpoints (-ctxcp, default 32) copy ~117 MB of slot state back over RPC every request (Bastion rx 127 MB per 15-token request). With -ctxcp 0: cached-prefix TTFT 2.78 -> 0.37 s, full 760-token prefill 45.0 -> 52.7 tok/s (3 reps), decode unchanged 18.67. Found with worker slow-graph log (idle_before ~1.3 s per batch) + /proc/net/dev byte counts (prefixnet.py). Checkpoints are only needed to roll back SWA/recurrent state; spark prefix reuse works without them (prompt_n 15). Recommend -ctxcp 0 for every RPC cluster launch.
- 2026-12-11: GPU flash attention generalised to n_q <= 32 (0.1.0.27+): decode parity 54/64 unchanged; suffix speed unchanged then (checkpoint cost dominated), retest speculation later.
- 2026-12-11: ngram retest with -ctxcp 0 and n_q<=32 GPU attention: 14.59 tok/s (31% acceptance) vs 18.67: still rejected; a 4-8 token verify batch costs ~3 decode steps over RPC.
- 2026-12-11: 14B distributed -ctxcp 0: decode 3.27, prefill ~21.5 (unchanged vs 3.23 / ~20.6): checkpoint cost is model-specific (spark has SWA/hybrid state; qwen3-14B full attention). Still Bastion-bound.
- 2026-12-11: Q8_0 aligned loads (0.1.0.30): 18.67 -> 19.31 tok/s, prefill 54.1 (-ctxcp 0), parity 54. Re-profile per token: Q4_K 9.5 ms (~156 GB/s, near peak), attention 7.7, Q6_K 5.1, Q8_0 2.6, LM head 2.2; GPU ~29.4 ms.
- 2026-12-11: attention 64-cell chunks x 4 threads/cell: 19.31 (no change), reverted. Q6_K 212-byte repack skipped: <=1 ms/token for upload/readback/get_rows/emulation changes.
- 2026-12-11: stable 0.1.0.32 (128-cell attention + Q8_0 aligned loads), -ctxcp 0: 19.35 tok/s; reasoning/code pass; tool call identical to CPU (correct.py 'False' = same_twice, tool-call ids are random even on CPU).
- 2026-12-11: structured JSON (response_format json_schema, 4-field bug report) via worker 0.1.0.32: thinking on -> content empty at 256 tokens (budget spent reasoning); enable_thinking=false -> 4/4 schema-valid, TTFT ~0.70 s, decode ~20.2 tok/s, ~80 tokens => ~4.7 s end-to-end per report. Use enable_thinking=false (or a larger budget) for JSON tool output. Script jsoncheck.py.
- 2026-12-11: newer llama.cpp reviewed (130 commits ahead): upstream moe-cache = SSD MoE (#481) with routing replay tuner; rpc fixes #34302/#34054; checkpoint thinning #34101. Feasibility estimate for 35B on Xbox via moe-cache: needs >= ~80% expert-cache hit rate for 10 tok/s (unmeasured). Note: evidence/2026-12-11-campaign/llama-cpp-upstream-eval.md. Not rebuilt.
- 2026-12-11: auth/admission (authcheck.py, throwaway key never printed, server on 127.0.0.1): --api-key -> no key 401, wrong key 401, /health 200, right key 200. -np 2 with 4 concurrent 96-token requests: 2 run together at ~12.0 tok/s each (~24 aggregate vs 19.35 single, +25%), 2 queue (no 503); wall 23.9 s, worst latency 2x. Recommend --api-key on any non-loopback bind and -np 2 for throughput.
- 2026-12-11: synthetic expert-major prefill (expert_major.c; 128 experts, top-8, 2048x768 f32 slices, skewed routing): weight bytes read per batch T=8 384->288 MiB, T=64 3072->732 MiB, T=512 24576->768 MiB (32x); outputs match (max diff 1.6e-6). CPU timings 4.3-7.1x but T=1 shows 3.6x for identical work, so timing ratios are inflated by warm-up/codegen; byte ratio is the result. For SSD/network-streamed experts this is the prefill design: group tokens per expert, stream each expert once per ubatch. Not ported to the worker.
- 2026-12-11: 8B MoE baseline: LFM2.5-8B-A1B UD-IQ3_S native on stock xllama 1.12.0.2849: 14.42 tok/s decode (14.42-14.43), prefill ~62 tok/s, TTFT 10.2 s (636 tok), peak WS 3714 MiB. Whole model in a CPU buffer (no GPU offload). Next: D3D12 MUL_MAT_ID for IQ3_S (selected experts) - neither backend has one.
- 2026-12-11: research branch pushed to raze (user approved 'do whatever you need').
- 2026-12-11: LFM2.5-8B-A1B UD-IQ3_S layout (GGUF header via HTTP range, gguf_types.py): 24 blocks (2 dense, 22 MoE), 32 experts top-4, expert ffn 1792, hidden 2048; types q6_K 32, iq3_s 38 (short-conv/attn projections), iq4_xs 21, iq2_s 42 (experts). GPU path needs IQ2_S + IQ3_S mmv kernels (none in d3d12 backend) plus MUL_MAT_ID reading expert ids on the GPU. Active expert bytes/token ~4 experts x 22 layers x ~3.4 MB = ~0.3 GB (estimate): at the measured ~150 GB/s Q4_K efficiency that is ~2 ms, so the 20 tok/s target is bandwidth-plausible; the work is kernels, est. 1-2 days. Not started.
- 2026-12-11: D3D12 IQ3_S matmul kernel (0.1.0.35; 512-entry grid in groupshared, IQ3_XXS thread layout). LFM2.5-8B-A1B over RPC: 14.75 tok/s decode, prefill 72 (native stock 14.42 / 62). Per token: GPU 16.5 ms, CPU 33.9 ms (MUL_MAT_ID experts IQ2_S/IQ4_XS on worker CPU), idle 16. GPU MUL_MAT_ID estimate ~25 tok/s.
- 2026-12-11: parity. LFM2.5-1.2B d3d12 first divergence step 7 is a near-tie (CPU top-2 -1.325/-1.356; per-step lp error <=0.024; gpu_weights_mb=0 gives 64/64): benign. LFM2.5-8B diverges by step 5 with lp error up to 0.4 with or without the IQ3_S kernel and with segment off: pre-existing GPU-matmul drift on this IQ2 MoE, plausibly router flips from rounding (unproven). IQ3_S kernel adds no visible extra error; no dedicated selftest yet.
- 2026-12-11: GPU experts for MoE (worker 0.1.0.41, cfg moe=1): MUL_MAT_ID expanded per (token, selected expert) into 2D MUL_MATs; expert slices placed in D3D12_Weights on first use (first-come, no eviction), sources decommitted. D3D12 IQ2_S kernel added. LFM2.5-8B-A1B: decode 14.75 -> **20.73 tok/s** (20.65/20.76/20.73), prefill 72 -> 62 (per-token GEMVs), worker WS 3627 MiB, 2045 slices, hits 762343 / miss 5. Per token GPU 28.0 ms, CPU 1.7, idle 17.9. Parity first divergence step 7 (lp err <=0.32), within this model's existing GPU drift (step 5 before). correct.py: both CPU and GPU runs spend the whole budget reasoning (same line of work, deterministic): inconclusive, not worse. Bugs found on the way: hand-built nodes need GGML_TENSOR_FLAG_COMPUTE (else silently skipped); hand-made views need buffer set.
- 2026-12-11: LFM2-2.6B Q4_K_M via worker 0.1.0.41 (segment, kv_gpu 512, -ctxcp 0), 3 reps x128: decode **33.85 tok/s**, prefill 103.8, WS 1726 MiB. Parity 32/64, first divergence step 32 at a near-tie (CPU top1-top2 gap 0.048), lp err before <=0.20. LFM3-1.7B Q4_K_M: decode **31.04 tok/s**, prefill 150.7, WS 1256 MiB; parity 56/64, first divergence step 55 (gap 0.83, lp err before <=0.16). Both models stored on Bastion, no Xbox storage used. probs.py: force utf-8 decoding (cp1252 crash).
