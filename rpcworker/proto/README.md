# Worker scheduler prototype (stage 2, CPU+CPU sim)

Proves the sched-device mechanism from `../../docs/research/distributed/xbox-worker-design.md`
on Linux, before wiring the real D3D12 backend. A second CPU-backed backend
(`SimGPU`) has a distinct buffer type `SimGPU_W` and a `supports_op` that accepts
MUL_MAT only when the weight is already in that buffer — the exact D3D12
`kWeightsBuft` gate (see `../../docs/research/distributed/gpu-over-rpc-blocker.md`).
The worker moves supported matmul weights into the SimGPU buffer once (cached),
then runs `ggml_backend_sched[simgpu, cpu]` so unsupported ops fall back to CPU.

Build & run on bastion (static libs from the RPC build tree):

    I=~/xboxai-rpc/llama.cpp/ggml/include; S=~/xboxai-rpc/llama.cpp/ggml/src
    L=~/xboxai-rpc/build/rpc/ggml/src
    g++ -std=c++17 -O2 -fopenmp -I"$I" -I"$S" sched_sim.cpp \
      "$L/libggml-cpu.a" "$L/libggml-base.a" -lpthread -lm -ldl -o sched_sim
    ./sched_sim

Result (see `sched_sim-run.txt`): matmul on SimGPU, scale on CPU, output identical
to CPU-only (max diff 0), 1 repack over 5 tokens. PASS.
