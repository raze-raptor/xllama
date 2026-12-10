# Compute expansion: Bastion, Xbox, optional Vega 56 (2026-12-09)

Branch `xboxai/rpc-worker` (from 306ede4). Committed locally, not pushed. Raw evidence:
`docs/research/distributed/evidence/2026-12-09-compute-expansion/`. **M** = measured here,
**E** = estimate (arithmetic from measurements), **R** = from earlier research.

## Headline (all M, warm 200-token decode, temp 0, ctx 4096, same prompt as earlier studies)
| Goal | Configuration | Decode tok/s (median of 3) | TTFT | Checks |
|---|---|---|---|---|
| **Fastest overall** | **Qwen3.5-9B Q4_K_M, llama-server on the PC itself (Vega, Vulkan)** | **23.8** | 0.59 s | 3/3, tools 3/3 |
| **Fastest 14B** | **Qwen3-14B Q3_K_S on the PC itself** | **18.5** | 0.76 s | 3/3, tools 3/3 |
| Fastest without the PC | Bonsai-8B Q1_0 (1.16 GB), Bastion alone, native AVX-512 | **11.1** | — | 3/3 |
| 14B, Vega driven from Bastion over the tunnel | Qwen3-14B Q3_K_S, all layers on the PC Vega | 9.69 | 1.04 s | — |
| Fastest 14B Q4_K_M, PC available | **Xbox (19 layers) + PC Vega (rest)** | **7.25** | 1.74 s | 2/2, restart-identical |
| **Fastest 14B without the PC** | Xbox + Bastion, native build + Qwen3-0.6B draft (speculative) | **5.06** | 2.37 s | 2/2, restart-identical |
| **Largest model verified** | **Qwen3.6-35B-A3B IQ3_XXS (35B MoE, 13.2 GB)** on PC + Xbox + Bastion | **6.08** | 3.29 s | 3/3 |
| Baseline (before) | Qwen3-14B Q4_K_M, Xbox + Bastion, worker 0.1.0.10 | 3.137 | 2.77 s | — |
| Old fallback | Qwen3-14B Q3_K_S, Xbox + Bastion CPU | 3.29 | 4.77 s | — |

All 14B configs now beat 3.29 tok/s. 27B+ capacity is reached (35B, 6.1 tok/s) and 10+ tok/s is reached
for 8-14B models (Bonsai 11.1 without the PC; 14B 18.5 and 9B 23.8 on the PC). **Routing rule (M):** a model that fits
the Vega runs about 2x faster as a local llama-server on the PC than through RPC from Bastion (18.5 vs 9.69,
same 14B file): per-token RPC round trips over Wi-Fi + SSH cost half the throughput. Use the RPC cluster only for
models bigger than any single node (the 35B), or when the PC is off.

**Configs to use** (all from `~/cluster.sh` on Bastion, see Reproduce):
- PC on: `cluster.sh big` for the most capable model (35B, 6.1 tok/s), or the Xbox+PC 14B (7.25 tok/s).
- PC off: `cluster.sh q14` (14B Q4_K_M + draft, 5.06 tok/s); `cluster.sh fast` for quick answers (Bonsai, 11 tok/s).
- `cluster.sh auto` chooses the best of these from the nodes that answer and fails over when a node drops.

## Implemented changes
1. **Native AVX-512/VNNI build on Bastion** (`build/native`; the old portable AVX2 `build/rpc` is kept).
   The distributed build had `GGML_NATIVE=OFF`, so AVX-512 was never used.
2. **Speculative decoding in the split** (Qwen3-0.6B Q8 draft on Bastion's CPU, `--spec-type draft-simple`,
   `--spec-draft-n-max 4`). Note: at this llama.cpp pin `-md` alone does nothing; `--spec-type` is required.
3. **Vulkan + RPC builds at the pinned llama.cpp (proto 8.0.1)**: PC (`Projects/tools/llama-vulkan-build`,
   NDK glslc + Khronos headers, no SDK install) and Bastion (`build/vulkan`, Mesa ANV).
4. **Optional PC node with no firewall changes**: `ggml-rpc-server` bound to the PC loopback, reverse
   SSH tunnel to Bastion `127.0.0.1:50070`. The Xbox allowlist stays Bastion-only.
5. **`cluster.sh`: availability detection, profile placement and failover.** Probes nodes (strict probe:
   a dead tunnel target accepts and closes, which a plain port test misses; found and fixed in testing),
   refuses profiles whose nodes are down, and in `auto` mode relaunches on worker loss.
6. **Worker 0.1.0.10 unchanged** (profiling build from the previous study; `gpu_weights_mb=3600`).

## Matched benchmarks (M)
Qwen3-14B Q4_K_M (sha256 `500a8806…`), ctx 4096, 3 warm 200-token runs, same prompt, Xbox worker 0.1.0.10 d3d12, gpu_weights_mb=3600:
| Nodes / build | Extra | tok/s (runs) | TTFT | Xbox peak WS | Bastion RSS (decode) | Bastion swap-in (decode) |
|---|---|---|---|---|---|---|
| Xbox + Bastion, portable (before) | — | 3.137 | 2767 ms | 4451 MiB | 5048 MiB | ≤0.33 MiB/s |
| Xbox + Bastion, native | — | 3.159 (3.160, 3.159, 3.146) | 2256 ms | 4469 | 4981 | 0.28 |
| Xbox + Bastion, native | 0.6B draft | **5.058** (5.063, 5.029, 5.058); acceptance 82% | 2368 ms | 4474 | 5409 | 0.52 |
| Xbox + Bastion, native, ngl 20 | q8 KV, -fa, -ub 256, draft | 4.75 | 2380 ms | 4533 | — | — |
| Xbox + Bastion, native | n-gram spec | refused: needs 185 MiB Xbox compute buffer (budget) | | | | |
| **Xbox + PC Vega** (Bastion coordinates) | — | **7.250** (7.243, 7.252, 7.255) | 1742 ms | 4041 | 91 | 0.34 |
| Xbox + PC Vega | 0.6B draft | 6.50 (worse) | 1913 ms | 4047 | — | — |

Qwen3-14B Q3_K_S (the 3.29 fallback file): **PC Vega alone 9.69 tok/s** (9.87, 9.69, 9.47), TTFT 1.04 s.

Qwen3.6-35B-A3B UD-IQ3_XXS (sha256 `9c964e65…`, qwen35moe, 3B active): Xbox 11 layers + PC Vega 21 +
Bastion 8 + output: **6.08 tok/s** (5.98, 6.08, 6.14), TTFT 3.29 s, Bastion RSS 2.5 GB, Xbox 3.43 GB,
load 8 min 44 s over Wi-Fi. Long prompt: **3,386 tokens prefilled at 58 tok/s**.

Bastion alone (native vs portable, 4 threads):
| Model | prefill tok/s | decode tok/s |
|---|---|---|
| Spark-4B Q4_K_M portable / native | 44–46 / 58–68 (**+27–47%**) | 6.92 / 6.84–6.89 (unchanged) |
| Bonsai-8B Q1_0 portable / native | 14.1 / 15.3 | 9.22 / **11.12 (+21%)** |
| Spark-4B on Iris Xe (Vulkan, full offload) | 89.6 (+45% vs CPU) | 3.18 (about half the CPU's) |

Correctness: existing coding and reasoning prompts (`correctness.py`), plus arithmetic where run.
Speculative and Xbox+PC answers are correct and byte-identical after restart. Their coding wording
differs from the pure Xbox+Bastion text (different device rounding), with the same answer.


## 35B rerun with a PC memory guard (2026-12-09, M, `q35run.py`)
Approved rerun after the earlier low-memory stop, with the PC's other apps left running. Before: PC free RAM 6.44 GB, Vega 7350 MiB free.
The guard sampled every 2 s and would stop at < 1 GB free; it never tripped.
| ctx | load | warm decode tok/s (64 tokens) | TTFT | tool call | PC free min | PC rpc-server WS / private | Vega | Xbox WS | Bastion RSS / swap |
|---|---|---|---|---|---|---|---|---|---|
| 2048 | 498 s | 6.75, 6.69 | 3.24 s | correct | 5166 MiB | 1300 / 8679 MiB | 21 layers | 3453 MiB | 5295 / 2128 MiB |
| 4096 | 504 s | 6.01, 6.09 | 3.47 s | correct | 5061 MiB | 1369 / 8021 MiB | 21 layers | 3465 MiB | 5340 / 2132 MiB |
The PC rpc-server's private commit (~8 GB) is mostly Vulkan staging and mapped buffers; its resident set stayed about 1.3 GB.
The earlier stop happened at 3.7 GB free with other workloads, so the 35B needs about 5 GB of PC RAM headroom
to be safe. Warm first-run TTFT is higher (5.7-6.5 s) because of cold caches.

## What the measurements say
- **Bastion is a bandwidth device.** Measured read bandwidth 20.5 GB/s (one thread saturates it). One
  DDR4-3200 SO-DIMM on channel A only (dmidecode). Decode speed follows bytes per token, so AVX-512
  helps prefill (+27–47%) and the compute-bound 1-bit kernel (+21%), not Q4 decode.
- **Speculative decoding fixes the bandwidth stage**: a verification pass reads Bastion's weights once
  for ~4 tokens (mean accepted length 4.23). +61% on Xbox+Bastion. It *hurts* once Bastion is out of
  the weight path (Xbox+PC 7.25 → 6.50); E: Xbox D3D12 verifies batch columns one by one.
- **The Vega is the strongest single device**: 14B Q3_K_S at 9.7 tok/s alone. Adding it removes
  Bastion's 234 ms bandwidth stage, which was 73% of token time.
- **MoE is how capacity grows without speed collapsing**: the 35B (3B active) runs faster than the dense 14B on the same nodes.
- **Iris Xe**: helps prefill only (+45%), halves decode, and shares Bastion's bus and power. Not used.
- **Disconnects** (M): killing the PC node mid-request gives HTTP 500 in ~1.5 s, and llama.cpp marks the
  context unusable ("an RPC worker was lost … reload") **while `/health` still says ok**. `cluster.sh auto`
  detected it in 3 s and was serving again on the 14B profile 3.5 min later. In-flight requests are lost.

## Dual-channel RAM (E, from M 20.5 GB/s)
A second DDR4-3200 SO-DIMM would roughly double Bastion's bandwidth (~41 GB/s). Effects:
- **Xbox + Bastion 14B**: Bastion's ~234 ms stage → ~117 ms, so ~320 → ~200 ms per token: about 5 tok/s
  plain, about 7–8 tok/s with the draft. This is the only config it speeds up much.
- **Bonsai-8B alone**: about 16–20 tok/s.
- **Configs with the PC**: little change (Bastion only coordinates, or holds few layers).
- A 4 GB DDR4-2400 module (R) would drop the bus to 2400 MT/s: capacity, not speed.
No hardware was bought or changed.

## Reused research
Read: `START-HERE-HANDOFF.md`, `TigerLakeAI.md` (Bastion hardware, runtime matrix, RAM, model ranks),
`SUMMARY.md` (Dec 7), `longctx-research`, `xbox-spark-evidence`, ADR 0013, `XboxAI-Bench/CONTEXT-AND-RAG.md`.
Confirmed here: TigerLakeAI's predictions that decode is bandwidth-bound, that 8 threads lose to 4, that AVX-512
mainly helps prefill, that the iGPU helps prefill but not decode, and its Bonsai/MoE bandwidth argument.
**Not found anywhere** (PC drives, Bastion home, repos): `bastion-research.zip`, `START-HERE.md`,
`Vega56-Local-AI-Report.pdf`, branch `claude/practical-babbage-zl46xq`, and the scripts `probe.sh`, `bench.sh`,
`ram-bench.sh`, `install.sh`, `model-scout.py`. Their jobs were done here with small replacements (a C bandwidth
test, dmidecode, `measure.py`) and the HF API for model availability. The cloud speculative result
(Qwen3-8B 5.31 → 7.78) was not re-run; the same technique was measured on the 14B split instead.

## Model shortlist status
| Model | Status |
|---|---|
| Bonsai-8B (1-bit) | **M**: 11.1 tok/s on Bastion alone, 3/3 checks. No patch needed: the pin already has Q1_0. |
| Qwen3.6-35B-A3B | **M**: 6.08 tok/s on 3 nodes, 3/3 checks. Needs the PC (13.2 GB > Xbox + Bastion ~9.5 GB). |
| Qwen3.5-9B Q4_K_M | **M** on the PC: 23.8 tok/s, 3/3 checks, tools 3/3. |
| MiMo-V2.6 9B Q8_0 | **M** on the PC (28 of its layers on the Vega, the rest on CPU, 9.5 GB): 10.4 tok/s, 2/3 checks (coding missed), tools 3/3. |
| gpt-oss-20b, GLM-4.7-Flash | Available, arch supported (`gpt-oss`, `deepseek2`); skipped on request. |
| MiniCPM5-15B-A2.5B | **Blocked**: arch `minicpm5_moe` is not in the pinned llama.cpp. Needs a pin bump on all nodes (RPC proto must match). |
Tool calling (M, `pclocal.py`): the original tool-calling benchmark files were not found, so a minimal OpenAI-tools test was used
(3 cases: city + enum arg, integer args, implicit weather request; scored on function name and arguments). Qwen3.5-9B, Qwen3-14B Q3_K_S and
MiMo 9B all scored 3/3. Qwen3.6-35B-A3B: tool call correct at 2K and 4K (`get_weather {"city":"Leeds","unit":"c"}`), see below.

## Context and routing
- **Routing**: `cluster.sh` profiles are the workload router: `fast` (Bonsai, chat and short answers), `q14`
  (PC off), `big` (PC on, hardest questions), `auto` (best available + failover). E: short interactive
  prompts belong on Bonsai or the PC; long reasoning on the 35B.
- **Long context (E from M)**: the 35B prefilled 3.4K tokens at 58 tok/s. Even if that rate held:
  32K ≈ 9 min, 128K ≈ 37 min, 262K (the model's trained maximum) ≈ 75 min. **400K exceeds the model's
  262K native context**, so it needs a different model and multi-hour prefill. Not attempted (rule:
  no multi-hour prefill without a feasibility case). The measured 32K split, q8 KV and reused-prefix
  cache work (R, Dec 7) stays the practical long-context path. RAG and caching were not rebuilt.

## Blockers and open items
- **PC RAM**: Claude Code twice stopped background runs when the PC hit critically low memory (the
  first time during a `-j 12` build, the second with the 35B's ~7 GB Vega share loaded). Long 35B runs
  on the PC need more free RAM (close other apps), and builds must not overlap tests.
- **Wi-Fi loading**: the 35B takes ~9 min to load (11 GB of weights to two nodes). An RPC tensor cache
  would cut repeat loads, but Bastion has 12 GB free; use it on the PC side only.
- **Xbox ngl20**: fits with q8 KV + `-ub 256` but is slower (4.75 vs 5.06), so recovering the layer is
  not worth it. **Q3_K D3D12 kernel**: not written; blocked on a download (the build needs `dxc` at the exact version pinned in `.github/tool-versions.conf`, not installed). The backend's pattern (one HLSL kernel + CPU
  emulation + selftest + PSO entry) makes it about one day of work, but it only speeds up the Xbox's 27% share.
- **`/health` lies after a worker loss**: handled by `cluster.sh auto`, not by llama.cpp.
- **Disk added on Bastion** (12 GB left, 90%): `models/qwen36-35b-a3b-iq3xxs.gguf` 13 GB,
  `models/bonsai-8b-q1_0.gguf` 1.1 GB, `models/qwen3-0.6b-q8.gguf` 0.6 GB, `build/native` 86 MB,
  `build/vulkan` 374 MB, apt `glslc libvulkan-dev vulkan-tools spirv-headers`. Nothing was deleted.

## Roadmap (ranked)
1. Front door: send requests to the PC's local llama-server when the PC is up and the model fits the Vega; fall back to `cluster.sh` otherwise.
1. Make `cluster.sh auto` a user systemd service on Bastion, with a PC-side start script for the node and tunnel.
2. RPC tensor cache on the PC (`-c`), to cut the 9-min 35B reload after a failover.
3. Bump the pinned llama.cpp (all three nodes) for MiniCPM5 and newer MoE models; re-validate the worker.
4. Benchmark Qwen3.5-9B and MiMo 9B on PC alone and with tool-calling prompts.
5. Xbox D3D12 batched-verification kernel, so speculative decoding stops hurting GPU-heavy configs.
6. Q3_K kernel for the Xbox (only if Q3 models stay in use).
7. Dual-channel RAM for Bastion (E: about 2× on Xbox+Bastion configs), if the hardware is ever changed.

## Reproduce
Bastion (coordinator):
```bash
~/cluster.sh fast | q14 | big | auto        # port 8099, logs to stdout or ~/cluster-srv.log
# build (already done): cmake -S llama.cpp -B build/native -DGGML_NATIVE=ON -DGGML_RPC=ON -DLLAMA_BUILD_UI=OFF ...
```
PC (optional node, from `Projects/tools/llama-vulkan-build/bin`):
```powershell
.\ggml-rpc-server.exe -H 127.0.0.1 -p 50052 -d Vulkan0,CPU -t 6
ssh -i $HOME\.ssh\id_ed25519_bastion -N -o ServerAliveInterval=1 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -R 50070:127.0.0.1:50052 matt@192.168.0.43
```
Xbox worker cfg: `device=d3d12`, `gpu_weights_mb=3600`, `budget_mb=4500`, `allow=192.168.0.43`.
Explicit commands (what `cluster.sh` runs, from `~/xboxai-rpc/build/native/bin`, `GGML_RPC=1`):
```bash
# 14B, Xbox + Bastion + draft (5.06 tok/s)
./llama-server -m ~/xboxai-rpc/models/qwen3-14b-q4km.gguf -ngl 19 -c 4096 -t 4 --rpc 192.168.0.141:50052 \
  --spec-type draft-simple -md ~/xboxai-rpc/models/qwen3-0.6b-q8.gguf --spec-draft-n-max 4 -ngld 0 --host 127.0.0.1 --port 8099
# 14B, Xbox + PC (7.25 tok/s)
./llama-server -m ~/xboxai-rpc/models/qwen3-14b-q4km.gguf -ngl 99 -ts 19,22 -c 4096 -t 4 --rpc 192.168.0.141:50052,127.0.0.1:50070 --host 127.0.0.1 --port 8099
# 35B, PC + Xbox + Bastion (6.08 tok/s)
./llama-server -m ~/xboxai-rpc/models/qwen36-35b-a3b-iq3xxs.gguf -ngl 32 -ts 11,21 -c 4096 -t 4 --rpc 192.168.0.141:50052,127.0.0.1:50070 --host 127.0.0.1 --port 8099
```
Benchmarks: `MSYS_NO_PATHCONV=1 RB2=1 BUILD=native XGPU_MB=3600 [QMODEL=…] [QEP=…] [EXTRA="…"] python measure.py <tag> <ngl> d3d12`.

Cleanup: stock xllama restored (`/health` 200, 1.12.0.2849); PC node and tunnel stopped; no test
servers left on Bastion; Citadel untouched.
