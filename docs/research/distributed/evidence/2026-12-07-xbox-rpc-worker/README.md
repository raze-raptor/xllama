# 2026-12-07: first physical Xbox RPC worker, Bastion coordinator (measured on hardware)

**Measured on the named machines over the home LAN. Citadel did no work. The Vega PC built and deployed the package only; it was not in the inference path.**

## Revisions
- xllama: branch `claude/serene-galileo-m7dzdj` @ `9a06d65` (no newer commits on 2026-12-07); work on `xboxai/rpc-worker`.
- llama.cpp pin `8642541b255bfb5dc39cd351a178be09013a55d6`, plus the numbered series (0001, 0004–0007) via `scripts/apply-llama-patches.sh`.
- Experimental patches, in this order: `rpc-server-memory-budget`, `rpc-coordinator-survives-worker-loss`, `rpc-client-io-timeout`, and **`rpc-worker-allowlist`** (new: `GGML_RPC_ALLOW`).
- The same patched source tree was built on both sides (tarball copied from the PC to Bastion).

## Machines
- **Coordinator and stage 1: Bastion.** i7-1165G7, Ubuntu 26.04, Wi-Fi, CPU backend, `-t 4` (`bastion-uname.txt`).
- **Worker and stage 2: Xbox Series S.** OS 26100.9662, Developer Mode, Ethernet.
  - Worker package: `XboxAI.RpcWorker` 0.1.0.1 (`rpcworker/` in this branch).
  - Installed **alongside** stock xllama 1.12.0.2849, which was not modified.
  - App designation (not Game). CPU device only, 6 threads, `budget_mb=1024`, `allow=192.168.0.43`, bound to 192.168.0.141:50052.

## Model
`Qwen2.5-0.5B-Instruct` Q8_0, SHA-256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`. This is the same file as the cloud experiment (24 blocks plus output).

## Build and deploy (PC)
```
# Bastion (coordinator)
cmake -S llama.cpp -B build/rpc -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
  -DGGML_AVX2=ON -DGGML_RPC=ON -DGGML_BACKEND_DL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF
cmake --build build/rpc --target ggml-rpc-server llama-completion llama-perplexity -j6
# Xbox worker (PC, VS 2026 Community, v145 toolset, SDK 10.0.26100, test cert CN=xboxai-rpc-test)
MSBuild rpcworker/rpcworker.vcxproj /p:Configuration=Release /p:Platform=x64 /p:RPCW_PFX=<pfx> /p:RPCW_PFX_PWD=<env> /p:UapAppxPackageBuildMode=SideloadOnly
# Install: WDP POST api/app/packagemanager/package (msix + VCLibs x64 + cer). DevLink's install_package failed (opaque MCP error).
# Config: LocalState\rpcworker.cfg uploaded via WDP filesystem. Launch/stop: WDP api/taskmanager/app.
```
Package sha256: see `rpcworker_0.1.0.1_x64.msix.sha256`.

## Results
| Step | Result |
|---|---|
| UWP build of pinned ggml-rpc | **Built**, with no change to the transport or backend apart from the allowlist. The UWP API set accepts Winsock `socket/bind/listen/accept`. |
| Fail-closed start (no config) | Worker registered the CPU device and **did not listen** (`xbox-rpcworker.log`, first block). |
| HELLO from Bastion | `{"ok": true, "version": "8.0.1", "devices": 1, "free_mib": 336, "total_mib": 1024}` |
| Allowlist | A connection from the PC (192.168.0.71) was reset; the worker logged `rejected connection from 192.168.0.71 (not in GGML_RPC_ALLOW)`. |
| Registered device name | `RPC0` (`--list-devices`: `RPC0: 192.168.0.141:50052 (1024 MiB, 341 MiB free)`). Placement must use `RPC0`, **not** `host:port`. |
| Requested vs actual placement | Requested `-ngl 12`. Runtime log: blocks **0–12 on CPU (Bastion)**, **13–23 plus output (layer 24) on RPC0 (Xbox)**, `offloaded 12/25 layers`. So `-ngl N` = N−1 blocks plus output: the off-by-one is confirmed at this pin. |
| Buffers | RPC0 model 304.25 MiB, KV 1.38 MiB, compute 149.25 MiB; Bastion CPU_Mapped 334.5 MiB total, KV 1.62 MiB, compute 18.76 MiB. |
| Greedy text, 32 tokens | **Identical** to the Bastion-only reference (`ref-completion.txt` vs `split12-completion.txt`). |
| Speed (completion, 12-token prompt) | Reference: prompt 249 t/s, decode **38.9 t/s**. Split: prompt 70.4 t/s, decode **14.3 t/s** (69.9 ms/token). |
| Logit parity, split (`-c 128`, README text) | Mean KLD **5.34e-4**, max 5.48e-3, same top token **98.77%**, PPL ratio 0.9986. |
| Control: all 25 layers on the Xbox (`-ngl 99`) | Mean KLD **9.98e-4**, max 1.97e-2, same top token 98.41%. |
| Xbox worker peak working set (WDP sampling during the split KLD run) | **506 MB** (private 504 MB); CPU busy in 30 of ~40 samples. |
| Xbox worker connections | 42 `Accepted client connection` entries in the worker log. |
| Bastion coordinator max RSS | 1.01 GB during the split KLD run (reference run 1.42 GB). |

**Reading the parity numbers:** KLD grows with the share of layers on the Xbox (0 → 12 → 25 layers: 0, 5.3e-4, 1.0e-3). So the deviation comes from the Xbox's MSVC/AVX2 CPU kernels versus Bastion's GCC kernels (the cross-build CPU spread in ADR 0010), not from RPC transport errors. It misses the handoff's PC↔Bastion bar (KLD < 1e-4, 100% top-1), which assumed two GCC builds.

**Evidence that the graph ran on the Xbox:** the decode graph for blocks 13–23 and the output head was in RPC0 buffers allocated on the console (304 MiB of weights plus a 149 MiB compute buffer). The worker's private working set rose to 504 MB and its CPU was busy for the whole run. Moving more layers there changed the logits in a consistent direction (the control above). Neither machine could have produced those logits alone.

## Not done yet
- **D3D12 on the worker:** not attempted. The worker exposes the CPU device only. As `rpc-feasibility.md` says, a D3D12 RPC device with no worker-side scheduler would assert on the first unsupported op (norm, softmax, attention). This needs the planned `ggml_sched_device` (D3D12 plus CPU) built into the worker.
- **Stop path:** the worker has no in-process stop flag; terminating the app is the stop path. Suspension behaviour is untested.
- **Game designation:** not set (App, 1024 MB limit), which is enough for this model. Larger splits need Game.
- **Recovery tests H4** were not run against the Xbox worker.
