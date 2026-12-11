# Overnight campaign checklist (started 2026-12-11)

Base: 422a401 (xboxai/rpc-worker). Upstream pinned at origin/main 8457e8a5 (v1.13.0 + #1201-#1205).
Log: append dated lines under "Progress log". [x] done, [~] in progress, [!] blocked (reason), [ ] todo.

## P0 foundation
- [x] Merge origin/main 8457e8a5 on branch xboxai/upstream-merge-2026-12-11 (clean merge; rpcworker 0.1.0.15 builds)
- [ ] #1205 working-set / DXGI double-count audit against our 4500 MiB worker measurements
- [ ] GPU submit/wait latency, bandwidth, fences, per-op timing (reuse #1138 submission counters)
- [ ] Reuse upstream segment gate (#1144) and tensor census (#1189)

## P1 Xbox speed
- [ ] LFM2 2.6B / LFM3 1.7B benchmark
- [ ] GPU-resident layers (needs host-visible RPC buffers)
- [ ] RMSNorm/ADD/MUL/SwiGLU/RoPE GPU kernels, fusion, command-list reuse
- [ ] Q3_K/Q4_K, MoE expert kernels; prefill/microbatch
- [ ] DeltaNet / short-conv HLSL; newer llama.cpp

## P2 larger models / P3 responsiveness / P4 open source
- [ ] Bastion bandwidth check; Citadel read-only inspection (no benchmark without approval)
- [ ] SSD MoE (#481), expert routing/cache stats, speculation
- [ ] prefix/checkpoint reuse, end-to-end task timing
- [ ] fork push (needs approval), clean upstream branches, PR drafts

## Needs explicit user approval (not done)
push; Citadel benchmark; >1 GB copies to Bastion (91% full); deleting stock models on Xbox; upgrading stock xllama package.

## Progress log
- 2026-12-11: upstream merge clean, rpcworker builds.
