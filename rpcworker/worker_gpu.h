// Stage-2 GPU worker device: D3D12 (supported matmuls) + CPU (everything else)
// behind ONE device handed to the RPC server. See
// docs/research/distributed/xbox-worker-design.md and gpu-over-rpc-blocker.md,
// and the validated CPU+CPU prototype in rpcworker/proto/.
#pragma once
#include "ggml-backend.h"
#include <string>

// Returns a device whose default buffer type is D3D12's host buffer (so
// client-offloaded weights/activations land in GPU-readable unified memory) and
// whose backend's graph_compute re-places supported matmul weights into
// ggml_d3d12_weights_buft() once (cached), then dispatches each node to D3D12 if
// supported else CPU. Returns nullptr and sets err on failure (e.g. no D3D12).
// gpu_weights_mb caps the packed weight copies held in D3D12 memory.
ggml_backend_dev_t worker_gpu_device_init(int cpu_threads, size_t gpu_weights_mb, std::string & err);

// Buffer types of the initialised worker device (for the opt-in d3d12_probe).
ggml_backend_buffer_type_t worker_gpu_host_buft();
ggml_backend_buffer_type_t worker_gpu_weights_buft();
