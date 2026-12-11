# Upstream contribution candidates (prepared, NOT submitted: needs human review)

All carry AI disclosure (Claude Opus 5.5 co-authored). Check for duplicate PRs in ggml-org/llama.cpp before opening any.

| # | Change | Where | Evidence | Status |
|---|---|---|---|---|
| 1 | `-ctxcp 0` guidance / RPC: context checkpoints copy the whole recurrent state over RPC per request (127 MB/request); cached-prefix TTFT 2.78 s -> 0.37 s with checkpoints off | docs or issue for llama-server + RPC | prefixperf.py / prefixnet.py logs | Issue text ready; best filed as an issue, not a PR |
| 2 | Hand-built ggml graph nodes must set `GGML_TENSOR_FLAG_COMPUTE`, else backends silently skip them | issue/doc for ggml (ggml_graph_compute contract) | worker 0.1.0.37-0.1.0.39 moe_check logs | Doc/issue candidate |
| 3 | D3D12 kernels (IQ2_S, IQ3_S, Q8_0 ld128, flash-attn n_q<=32) | fork branch feat/d3d12-segment-kernels | parity + rpcperf results in this campaign | Fork-only: no D3D12 backend upstream |
| 4 | Per-(token, expert) MUL_MAT_ID expansion with first-use GPU expert placement | rpcworker (fork) | 8B MoE 14.75 -> 20.73 tok/s | Fork-only; relevant to upstream moe-cache (#33963) discussion |
| 5 | probs.py/correct.py harness (utf-8 fix) | fork | - | Fork-only |
