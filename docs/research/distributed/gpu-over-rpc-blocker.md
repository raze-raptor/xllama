# Xbox GPU over RPC — the blocker, proven from source (2026-12-07)

Goal attempted: smallest end-to-end demo where **Bastion runs part of a model and
the Xbox GPU demonstrably runs supported ops for its part, with CPU fallback**,
by reusing stock xllama's D3D12 backend in the RPC worker.

Result: **the direct approach (register the D3D12 device as the RPC server's
device) cannot run a single GPU op.** The exact failing step is **weight
placement**. Proven below from the code in this worktree, [V].

## The chain, with line-level evidence

1. **llama.cpp picks each weight's buffer type with a client-side probe.** On
   model load it tries the device's default buft, then its *extra* bufts, and
   keeps the first whose `supports_op` accepts the weight's op (`buft_supported`
   in `llama.cpp/src/llama-model-loader` / `llama-model.cpp`). This is how the
   D3D12 backend gets quantised matmul weights into its **extra** buft
   `kWeightsBuft` when running locally.

2. **Over RPC the worker's `kWeightsBuft` is invisible to the client.** The RPC
   client device (`llama.cpp/ggml/src/ggml-rpc/ggml-rpc.cpp`) advertises:
   - `get_buffer_type` → exactly **one** remote buffer type (`ggml_backend_rpc_device_get_buffer_type`, line 2934);
   - `get_host_buffer_type = NULL` (line 2984);
   - `get_proc_address` (line 3152) does **not** forward `ggml_backend_dev_get_extra_bufts`.

   So the client only ever sees the remote's single default buffer type. There
   is no RPC channel for the worker's extra GPU buft.

3. **The D3D12 device's default buft is the HOST buffer, not the weights
   buffer.** In `src/bridge/ggml_d3d12_device.cpp` `kDeviceIface`:
   `get_buffer_type = dev_buffer_type` → `kHostBuft` (host-accessible); the
   comment is explicit ("The default buft doubles as the host buft").
   `kWeightsBuft` is returned only as an **extra** buft
   (`dev_extra_bufts`, via the reg proc address). Therefore every weight
   offloaded to RPC0 lands in the Xbox's **host** buffer `kHostBuft`.

4. **D3D12 `supports_op` refuses every GPU-eligible op whose weight is not in
   `kWeightsBuft`.** `dev_supports_op`:
   - `GGML_OP_MUL_MAT`: `d.src0_in_weight_buffer = w->buffer->buft == &kWeightsBuft;`
     fed into `d3d12_mm_supported(...)`;
   - `GGML_OP_ADD` (bias): `d3d12_add_supported(op, &kWeightsBuft, &kHostBuft)`;
   - `GGML_OP_ROPE`, `GGML_OP_GET_ROWS`: same `&kWeightsBuft` gate.

   Weight is in `kHostBuft`, not `kWeightsBuft` ⇒ **every matmul is refused** ⇒
   the worker's scheduler routes all of them to CPU. The GPU runs **0** ops.

5. **`supports_op` never crosses the wire anyway.** The RPC command enum has no
   `RPC_CMD_SUPPORTS_OP`, and `ggml_backend_rpc_device_supports_op` (line 2942)
   is a literal stub: `//TODO: call the remote backend ... return true;`. So the
   client can neither discover the GPU's real op set nor run its buft-selection
   probe against the remote GPU.

**Exact failing step:** there is no path for a client-offloaded weight to be
allocated in the worker's `kWeightsBuft`; it can only land in the remote default
(host) buffer, and the D3D12 backend refuses every matmul whose weight is not in
`kWeightsBuft`. Building and deploying a D3D12-enabled worker today would
demonstrably produce 100% CPU fallback — zero GPU ops — so it was not built.

## What a working demo requires (unbuilt)

A worker-side **`ggml_sched_device`** (design in `xbox-worker-design.md`, stage 2)
that:
- presents one passthrough buffer type to the RPC server, and
- **re-places** each supported quantised matmul weight into `kWeightsBuft` on the
  worker side — re-doing llama.cpp's buft-selection probe *after* the weight
  arrives over `RPC_CMD_SET_TENSOR` — then
- runs a private `ggml_backend_sched[d3d12, cpu]` in its `graph_compute` so
  unsupported ops fall back to CPU.

The re-placement is the hard part: `kWeightsBuft` repacks weights into a D3D12
resource, but RPC streams weights into a single pre-allocated host blob by
offset, so the worker must intercept allocation/`init_tensor` and repack. This
is the multi-day backend work the scoping and design docs predicted, not a flag.
Development path (per design doc): build and test the sched device **CPU+CPU on
Linux** on bastion first, where no D3D12 or UWP is needed; swap in D3D12 only
once the placement + fallback plumbing is proven.

## The alternative that works today

For a model that **fits on the Xbox alone** (e.g. Spark-X2.6-4B Q4 = 3.5 GB <
4.5 GB budget), the Xbox-GPU fast path is **stock xllama standalone** (D3D12
matmul + CPU for the rest, one machine, no RPC). That is not a split, so it does
not meet this goal's "Bastion runs part", but it is the real speed answer when
the model fits. See `d3d12-speed-scoping.md`.
