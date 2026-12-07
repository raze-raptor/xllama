# D3D12 GPU speed path — scoping (2026-12-07)

Written while the CPU speed bench ran, from source in this worktree. No GPU code was run on the console in this pass.

## The GPU backend already exists — but wired to the app, not the worker
`include/xllama/ggml_d3d12.h` + `src/ggml_d3d12_*.cpp` + `shaders/` are a working D3D12 ggml device used by the shipping xllama UWP app. It is **partial by design**:
- Supports: `MUL_MAT` (Q4_0/Q4_K/Q6_K/Q5_K/IQ4_XS/IQ3_XXS weights), `GET_ROWS` from a Q6_K weight, the F32 bias `ADD` after a projection, and opt-in F32 `ROPE`.
- Does **not** support: norm, softmax, attention, SSM ops.
- `supports_op` only accepts an op whose weight already lives in a `D3D12_Weights` buffer.

Locally, `ggml_backend_sched` sends every unsupported op to the CPU. That is how the app gets GPU matmul without a full GPU op set.

## This splits priority #2 into two very different problems

### A. Single-machine GPU (practical, mostly already built)
For a model that fits on the Xbox alone (Spark-X2.6-4B Q4 = 3.5 GB < 4.5 GB budget), the fast path is to run it **entirely on the console with the D3D12 backend + CPU scheduler** — which is essentially what **stock xllama already does** for its own models. Prefill (big parallel matmul) is exactly what the GPU accelerates; that is the lever on the 15-minute wait.
- **This is NOT our RPC link.** It is the console's own app running standalone.
- **Open question:** does the *stock* xllama build's llama.cpp pin support the `spark2_5` architecture? Our patched tree does (`LLM_ARCH_SPARK2_5`); stock 1.12.0.2849 may be older. Untested — stock was suspended while the worker held the foreground. Cheap to check later: resume stock, `GET /api/tags`, try to load the model.

### B. Split GPU over RPC (hard, blocked on an open design problem)
Putting the Xbox GPU **behind the RPC worker** (to speed the 14B split, or an all-on-Xbox-GPU RPC run) needs:
1. A **worker-side scheduler device** `sched[d3d12, cpu]`, registered as the one device the RPC server exposes, whose `graph_compute` runs a private `ggml_backend_sched` over D3D12+CPU. Designed in `xbox-worker-design.md`, **not built**. Host-testable as CPU+CPU on Linux.
2. A **stoppable server loop** (`ggml_backend_rpc_start_server_ex(..., stop)`) — the current worker only stops by being terminated. Needed before any larger worker. **Not built** (our 0.1.0.2 worker has this gap; `main.cpp` notes it).
3. **Graceful refusal of an unsupported graph** in `rpc_server::graph_compute` instead of an assert.
4. **The open problem:** weight buffer-type placement does not cross RPC. llama.cpp chooses each weight's buffer type with a per-weight probe **on the client**; that probe never reaches the worker, so the worker cannot get weights into `D3D12_Weights` buffers — and `supports_op` refuses any op whose weight is not already there. Tracked in the distributed README backlog. Multi-day effort, not a flag.

## Consequence for "maximise tok/s"
- The RPC link we built is a **capacity** tool (models too big for one box). It is CPU-bound and slow by nature: ~5 sequential round trips per remote stage per token, 4B matmuls on CPU.
- The **speed** tool for a model that fits is the **Xbox GPU standalone** (stock xllama / a GPU UWP build). That aligns with speed-priority #1: stop splitting when the model fits.
- Net: use the split for 14B capacity; use single-machine GPU for 4B speed. They are different jobs. Making the *split itself* GPU-accelerated is problem B above — real research, not a quick experiment.
