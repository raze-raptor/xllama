# Bastion: Tiger Lake AI compute node

Research and tooling for running inference on Bastion (Lenovo IdeaPad 3 15ITL6, i7-1165G7, Iris Xe 96 EU, 8 GB DDR4-3200, Ubuntu 26.04, kernel 7.0) as a permanent, quiet node next to the Xbox workers in the xllama cluster.

Nothing here has run on Bastion yet. Every claim carries one of these labels:

| Label        | Meaning                                                                                               |
| ------------ | ----------------------------------------------------------------------------------------------------- |
| **source**   | Read in vendor docs, release notes or code at the pinned revision. Link given.                        |
| **cloud**    | Measured in the Claude cloud container (4 vCPU Xeon with AVX-512 VNNI, 16 GB). Not Bastion's numbers. |
| **estimate** | Arithmetic from published specs. Treat as a hypothesis for the harness to confirm or kill.            |
| **awaiting** | Needs a run on the physical machine. The script that answers it is named.                             |
| **vendor**   | A model maker's own benchmark claim. Not independently reproduced.                                    |

## Summary

Bastion is bandwidth-bound for text generation, whichever unit computes. With one channel of DDR4-3200 the ceiling is 25.6 GB/s, so an 8-9B Q4 model (about 5 GB) cannot decode faster than about 5 tok/s, and 3 to 4 tok/s is the realistic figure (**estimate**). The iGPU shares that same bus, so it will not decode meaningfully faster than the CPU. Where it should help is prompt processing (compute-bound) and freeing the CPU for speech and embeddings while an LLM runs (**estimate**, `bench.sh` answers it).

The most useful Bastion is an independent specialist server: a 4B-class assistant model, speech recognition, TTS, embeddings and reranking. As an RPC worker it only pays off when a model is too large for any single node, because Bastion would be the slowest stage of any pipeline it joins (**estimate**).

The spare 4 GB DDR4-2400 module is worth fitting for capacity, but it drops the whole bus to 2400 MT/s. An 8 GB DDR4-3200 SO-DIMM is the better buy if the slot is free: full dual-channel at 51.2 GB/s and 16 GB, double today's bandwidth (**estimate**, see RAM below).

## Hardware facts that decide the plan

| Fact                                                                                                                                    | Label                       |
| --------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- |
| i7-1165G7 has AVX-512F and AVX512_VNNI (no AVX-VNNI, no AMX, no AVX512_BF16). llama.cpp's `GGML_NATIVE=ON` build picks these up.        | source (Intel ARK)          |
| No NPU. Tiger Lake's GNA is not an LLM accelerator and OpenVINO dropped it.                                                             | source                      |
| Iris Xe (Xe-LP, Gen12LP) has no XMX matrix units, so no cooperative-matrix fast path in Vulkan; it does have DP4a integer dot product.  | source                      |
| Intel brands the iGPU "UHD Graphics" when memory is single-channel; Iris Xe branding needs dual-channel. Check what `probe.sh` reports. | source (Intel ARK footnote) |
| One shared package power budget (PL1 12-28 W, OEM-set). CPU and iGPU running together throttle each other.                              | source                      |
| 128 GB SSD. oneAPI alone is several GB; model files and the RPC tensor cache need a disk budget.                                        | estimate                    |

## Runtime compatibility matrix

Ubuntu 26.04 with kernel 7.0 on Tiger Lake. "Ranked" is the order to try them.

| Rank | Runtime                            | Tiger Lake on 26.04                                                                                                                                                                                                                                                                                                                                                         | Use on Bastion                                                                   |
| ---- | ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| 1    | llama.cpp CPU (AVX-512 VNNI)       | Works. Same code path built and run here with AVX-512 VNNI (**cloud**). Default xllama-pinned build.                                                                                                                                                                                                                                                                        | Baseline for everything. GGUF, every quant, RPC worker.                          |
| 2    | llama.cpp Vulkan (Mesa ANV)        | ANV supports Gen12 in-tree (**source**). llama.cpp Vulkan runs on Intel iGPUs but there are open reports of Intel iGPU crashes and memory-accounting problems on newer parts ([#18946](https://github.com/ggml-org/llama.cpp/issues/18946), [#19327](https://github.com/ggml-org/llama.cpp/issues/19327)). Tiger Lake throughput: **awaiting** (`bench.sh`).                | iGPU offload, prefill, keeping CPU free. Exposable over RPC as `Vulkan0`.        |
| 3    | OpenVINO / OpenVINO GenAI          | GPU plugin needs `intel-opencl-icd` (**source**). Intel's compute-runtime still lists Tiger Lake as Production, OpenCL 3.0 and Level Zero 1.18 ([releases](https://github.com/intel/compute-runtime/releases)). OpenVINO's support pages list Ubuntu 22.04/24.04 only; pip wheels are manylinux so 26.04 should work (**awaiting**, `install.sh --openvino`).               | INT4 LLMs on the iGPU, Whisper and embeddings on GPU or CPU. Not a GGUF runtime. |
| 4    | ONNX Runtime (CPU EP, OpenVINO EP) | CPU EP works anywhere. Practical route for sherpa-onnx speech models.                                                                                                                                                                                                                                                                                                       | ASR, TTS, VAD.                                                                   |
| 5    | llama.cpp SYCL / oneAPI            | Level Zero runtime supports Tiger Lake (**source**, as above). Intel moved 11th to 14th Gen graphics to a "legacy software support model" from 19 Sept 2025 ([Intel](https://www.intel.com/content/www/us/en/support/articles/000101986/graphics.html)); scope for Linux compute is unclear. SYCL work targets Arc and Data Center GPUs; multi-GB install on a 128 GB disk. | Try only if Vulkan is unstable. Low priority.                                    |
| -    | Level Zero                         | Driver layer under SYCL and OpenVINO, not something to run models on directly.                                                                                                                                                                                                                                                                                              | Installed as a dependency.                                                       |
| -    | llama.cpp OpenCL backend           | Written and tuned for Qualcomm Adreno (**source**, `docs/backend/OPENCL.md` in the pin).                                                                                                                                                                                                                                                                                    | Rejected.                                                                        |
| -    | `xe` kernel driver                 | Kernel 7.0 binds Tiger Lake to `i915` by default; `xe` on Gen12LP needs `force_probe` (**estimate**, `probe.sh` records the bound driver).                                                                                                                                                                                                                                  | Stay on i915.                                                                    |

Discontinuation risk: Tiger Lake has survived the compute-runtime cut that removed Gen8 to Gen11 in 24.39 ([Fedora change](https://www.fedoraproject.org/wiki/Changes/IntelCompute2025)). It is the oldest generation left in mainline, so it is the next candidate for the legacy branch. Mesa ANV is the safest long-term iGPU path.

### CPU, GPU or both

Decode reads every weight once per token. Both units hang off the same memory controller, so decode speed is the same ceiling either way (**estimate**). Expected pattern, to be confirmed by `bench.sh`:

| Workload                 | Expected winner                        | Why                                                                                                                           |
| ------------------------ | -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Prompt processing        | iGPU (Vulkan, OpenVINO)                | Compute-bound. Xe-LP has about 2 TFLOPS FP32 / 4 TFLOPS FP16 against roughly 0.4 TFLOPS FP32 for 4 cores at sustained clocks. |
| Token generation         | Tie, CPU possibly ahead at small batch | Bandwidth-bound. GPU dispatch overhead counts at about 3 tok/s.                                                               |
| Hybrid split (`-ngl 14`) | Probably worst                         | Both units share PL1 and the bus, and every token crosses the split.                                                          |
| LLM plus ASR together    | LLM on iGPU, ASR and embeddings on CPU | The case that justifies the iGPU at all.                                                                                      |

Cloud data point (**cloud**, not Bastion): Qwen2.5-0.5B Q4_K_M on 4 vCPUs gave 33 tok/s with 4 threads and 17 tok/s with 8 threads on 4 vCPUs. Oversubscribed threads halve decode. On Bastion, compare `cpu-t4` with `cpu-t8` (4 cores, 8 threads): hyper-threads usually hurt decode.

## RAM upgrade: 8 GB 3200 single plus 4 GB 2400

Lenovo PSREF for the 15ITL6 lists 4 GB soldered plus one SO-DIMM slot, 12 GB maximum, DDR4-3200 ([PSREF](https://psref.lenovo.com/syspool/Sys/PDF/IdeaPad/IdeaPad_3_15ITL6/IdeaPad_3_15ITL6_Spec.PDF)). Crucial and Kingston list 16 GB for the variant with 8 GB soldered ([Crucial](https://uk.crucial.com/content/crucial/en-gb/structured-content/cuf-content/ideapad-3-15itl6.html), [Kingston](https://kingston.com/en/memory/search/model/102397/lenovo-ideapad-3-15itl6)) (**source**, conflicting).

8 GB that reports single-channel means 8 GB soldered with an empty slot. A 4 GB soldered plus 4 GB DIMM layout would already be dual-channel. Confirm with `sudo ./probe.sh`, which prints each populated DIMM, its locator and configured speed (**awaiting**).

Physical fit: any DDR4 260-pin 1.2 V SO-DIMM fits the slot (**source**, PSREF). The 2400 module is electrically fine.

| Configuration                        | Speed                 | Peak bandwidth                                             | Capacity | 8-9B Q4 decode ceiling                     |
| ------------------------------------ | --------------------- | ---------------------------------------------------------- | -------- | ------------------------------------------ |
| Today: 8 GB single                   | 3200                  | 25.6 GB/s                                                  | 8 GB     | about 5 tok/s, 3-4 realistic               |
| 8 GB + 4 GB 2400 (flex)              | 2400 on both channels | 38.4 GB/s on 8 GB interleaved, 19.2 GB/s on the other 4 GB | 12 GB    | 3 to 7 tok/s depending on where pages land |
| 8 GB + 8 GB 3200 (buy, about £15-20) | 3200                  | 51.2 GB/s across all 16 GB                                 | 16 GB    | about 10 tok/s, 6-7 realistic              |

All **estimate**. The memory controller runs both channels at the slower module's speed (**source**, standard Intel IMC behaviour; `probe.sh` shows the configured speed). In flex mode the first 2 x 4 GB is interleaved and the remaining 4 GB of the soldered side is single-channel. Linux does not know which physical pages are in which region, so a model's pages land in both and the result varies between boots. `ram-bench.sh` runs before and after; run it twice after the upgrade, across a reboot, to see that spread.

Which matters more: today capacity does. With Docker services resident, an 8-9B model does not fit in 8 GB without swap, and swap on zram or a 128 GB SSD kills decode. 12 GB fits Qwen3.5-9B class models with room for KV. Bandwidth decides speed once it fits. The spare module buys capacity at a speed cost of somewhere between -25% and +50%. A 3200 module buys both.

## Ranked models (December 2026)

Discovery: `scripts/model-scout.py` reads Hugging Face's GGUF listing and flags what fits a RAM budget. Run it monthly; the run used for this table is in the Appendix. The list moves faster than any static ranking, so this table is where to start, not where to stop. Abliterated and "uncensored" variants are left out: they trade reliability for compliance and tend to break tool calling.

### Assistant, reasoning, coding, tools

| Rank | Model (smallest useful quant)               | Size       | Fits now (8 GB) | Why                                                                                                                                                                                                                              |
| ---- | ------------------------------------------- | ---------- | --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | Qwen3.5-4B (IQ4_XS / Q4_K_M)                | 2.3-2.5 GB | Yes             | TAU2-Bench 79.9 (**vendor**). Best tool-calling per GB listed in [vdf.ai](https://vdf.ai/blog/best-local-llm-for-agents-tool-calling/) and [gpuwerk](https://gpuwerk.com/blog/best-small-language-models/). Default for Bastion. |
| 2    | Gemma 4 E4B (Q4_0)                          | 3.9 GB     | Yes, tight      | Built for agents on small hardware; 65.3% BFCL and about 2.4 s per call in one community run ([bench](https://huggingface.co/Manojb/small-llm-tool-use-bench)). Takes images.                                                    |
| 3    | Bonsai-8B (1-bit, PrismML)                  | 1.15 GB    | Yes             | 73.3% BFCL in the same single community run. A 1-bit model reads about a quarter of the bytes per token that Q4 does, which suits a bandwidth-bound box. llama.cpp support for its format: **awaiting** (backlog B1).            |
| 4    | Qwen3.5-9B (IQ4_XS)                         | 4.8 GB     | No, after RAM   | BFCL-V4 66.1, TAU2 79.1 (**vendor**). Most-recommended model under 10B in the guides above. 3-4 tok/s here (**estimate**).                                                                                                       |
| 5    | Ornith-1.5-9B (Q4_K_M)                      | 5.4 GB     | No, after RAM   | Reasoning model aimed at agentic coding, Qwen3.5-based per [vast.ai](https://vast.ai/model/ornith-15-9b). No independent evals found. Thinks before answering, which costs minutes at 3 tok/s.                                   |
| 6    | Granite 4.2 8B                              | about 5 GB | No, after RAM   | Text-only tool-calling alternative ([vdf.ai](https://vdf.ai/blog/best-local-llm-for-agents-tool-calling/)).                                                                                                                      |
| 7    | MiMo-V2.6-Distill-Qwen-9B (IQ4_XS)          | 4.9 GB     | No, after RAM   | Reasoning distill, trending. Unevaluated here.                                                                                                                                                                                   |
| 8    | MiniCPM5-15B-A2.5B (Q4)                     | 8.0 GB     | No, 16 GB only  | MoE with 2.5B active: decode reads about 1.5 GB per token, so it could decode faster than a dense 9B if it fits (**estimate**).                                                                                                  |
| -    | Qwen4-35B-A3B, Gemma-4-26B-A4B, Qwen3.8-27B | 13-30 GB   | No              | Cluster-scale. Candidates for Xbox + Bastion + PC whole-layer splits, not for Bastion alone.                                                                                                                                     |

Not ranked yet: GLM-5.3-Flash, LFM3, Nemotron-3.5-Bolt, DeepSeek-V4 distills, Mistral's current small models. They appear in the scout but I found no evals I would trust. Backlog B2.

Vision: Gemma 4 E4B now; Qwen3-VL-8B-Instruct (Q4_K_M 4.7 GB, official GGUF) after the RAM upgrade.

## Voice, search and audio models

Radio presenting is scheduled, not interactive, so expressive TTS can render ahead of air time at slower than real time. A live voice assistant cannot. That split decides the picks.

| Job                    | Pick                                                                                                               | Why and evidence                                                                                                                                                                                                                                             |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Real-time TTS          | Kokoro-82M                                                                                                         | Fast on CPU, fixed voices, flat delivery ([vdf.ai](https://vdf.ai/blog/best-local-tts-models/), [yaps.ai](https://www.yaps.ai/blog/best-local-tts-models)).                                                                                                  |
| Expressive TTS (radio) | Qwen3-TTS 0.6B/1.7B, Apache 2.0                                                                                    | Natural-language style instructions, 3-second cloning, 10 languages. About 0.33x real time int8 on a shared 4-vCPU box ([ocdevel](https://ocdevel.com/blog/20260711-quantized-cpu-tts)): render segments ahead. GGUF exists (`Serveurperso/Qwen3-TTS-GGUF`). |
| Expressive alternative | Chatterbox                                                                                                         | Expressive English ([micdrop](https://micdrop.dev/blog/top-open-source-text-to-speech-models)).                                                                                                                                                              |
| Not on Bastion         | Higgs Audio v3                                                                                                     | About 4.7B, GPU-class and non-commercial licence ([micdrop](https://micdrop.dev/blog/top-open-source-text-to-speech-models)). Gaming PC only, when idle.                                                                                                     |
| ASR                    | Parakeet TDT 0.6B v3 (Q4 0.45 GB)                                                                                  | Small enough for real time on 4 cores (**estimate**). Multilingual European.                                                                                                                                                                                 |
| ASR, harder audio      | Qwen3-ASR-1.7B (Q4 1.2 GB), Cohere Transcribe (Q4 1.4 GB)                                                          | Both trending GGUFs. Accuracy against Parakeet: backlog B5.                                                                                                                                                                                                  |
| ASR, offline batch     | whisper-large-v3 (Q4 0.9 GB) through whisper.cpp                                                                   | Slower than real time on 4 cores (**estimate**); fine for archives.                                                                                                                                                                                          |
| VAD                    | Silero VAD                                                                                                         | Tiny, ONNX.                                                                                                                                                                                                                                                  |
| Embeddings             | Qwen3-Embedding-0.6B; BGE-M3 for multilingual dense+sparse; EmbeddingGemma-300M when speed matters                 | All run through `llama-server --embedding`. Recheck for 2026 successors (B6).                                                                                                                                                                                |
| Reranking              | Qwen3-Reranker-0.6B, bge-reranker-v2-m3                                                                            | `llama-server --reranking`.                                                                                                                                                                                                                                  |
| Music analysis         | LAION-CLAP (text-to-audio search), MERT-v1-95M (music embeddings), Essentia's small TF models (genre, mood, tempo) | All CPU-sized.                                                                                                                                                                                                                                               |

Voice assistant pipeline: Silero VAD, Parakeet v3, Qwen3.5-4B, Kokoro, streamed sentence by sentence. The LLM's first sentence dominates latency: a 300-token prompt at a CPU prefill of roughly 60-100 tok/s for a 4B model is 3-5 s (**estimate**). Moving prefill to the iGPU is the single biggest latency gain to test.

AI radio presenter: an LLM writes links between tracks from CLAP/Essentia tags, Qwen3-TTS renders them with style prompts ("warm, late-night, unhurried") while the current track plays, and Kokoro covers anything urgent.

## Distributed inference

Read with [docs/research/distributed/](../docs/research/distributed/README.md) and [ADR 0013](../docs/adr/0013-upstream-rpc-and-placement.md), which own the cluster design. This section only covers Bastion's side.

| Question                       | Finding                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Protocol compatibility         | xllama pins llama.cpp `8642541b`, RPC protocol 8.0.1 (**source**, `ggml/include/ggml-rpc.h`). None of xllama's `patches/` touch RPC. `install.sh` builds that exact commit, so Bastion and the coordinator agree. Change both or neither.                                                                                                                                                                                                                   |
| Exposing the iGPU over RPC     | `ggml-rpc-server -d <device>` serves any ggml backend device (**source**, `tools/rpc/rpc-server.cpp`). The Vulkan build serves `Vulkan0`; the CPU build serves `CPU` (**cloud**, server started with `-d CPU`).                                                                                                                                                                                                                                             |
| Whole-layer placement          | Remote devices take layers through `--tensor-split` like local GPUs. **cloud**: Qwen2.5-0.5B all layers on a loopback RPC worker ran at 32.2 tok/s against 33.2 local. Split 1/1 local plus RPC also ran.                                                                                                                                                                                                                                                   |
| Persistent weights             | `-c` caches tensors by hash on the worker's disk so later loads send hashes, not weights (**source**). The unit enables it, with the cache in `/var/cache/bastion-rpc`. Budget the 128 GB disk.                                                                                                                                                                                                                                                             |
| Over Wi-Fi                     | Decode sends one activation row per boundary per token (16 KiB for n_embd 4096), so round-trip time dominates and bandwidth barely matters (**estimate**). First load of a 5 GB stage at a realistic 300 Mbit/s on Wi-Fi 5 takes over 2 minutes without the cache (**estimate**). Wi-Fi power saving adds latency spikes: `net-test.sh` reports it; turn it off on Bastion. Wired Ethernet via USB adapter is worth considering if Bastion joins pipelines. |
| Worth it?                      | A pipeline runs at its slowest stage. Bastion has a tenth of the Series S's memory bandwidth (25.6 against 224 GB/s, **source**), so it slows any model that fits elsewhere. Use it for capacity only: a model that fits no single node.                                                                                                                                                                                                                    |
| Capability discovery           | `scripts/capabilities.py` serves `GET /caps`: llama.cpp ref, RPC port, ISA, devices, free memory, swap, temperature, and an `accepting` flag that goes false when Bastion is hot, loaded, short of memory or swapping. A coordinator on Citadel polls it; that is routing, not inference.                                                                                                                                                                   |
| Independent specialist serving | The default role. `llama-server` instances for chat, embeddings and reranking, each behind its own port, called by Citadel's router.                                                                                                                                                                                                                                                                                                                        |
| Security                       | `ggml-rpc-server` has no authentication and lets clients allocate and write memory. Bind a LAN address and allow only the coordinator and peers through the firewall (below).                                                                                                                                                                                                                                                                               |

Citadel never runs `ggml-rpc-server`, `llama-server` or any model, including embeddings. It may run the coordinator, which only routes.

## Deploying

```bash
git clone <this repo> && cd xllama/bastion/scripts
sudo ./probe.sh                 # record the starting state; keep the output
./install.sh --service          # CPU + Vulkan builds at the xllama pin, unit not started
./install.sh --openvino         # optional: OpenVINO GenAI venv in /opt/bastion/ov
```

Benchmark before deciding anything (stop heavy Docker services for clean numbers):

```bash
huggingface-cli download unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf --local-dir /opt/bastion/models
sudo -E ./ram-bench.sh 8g-3200-single /opt/bastion/models/Qwen3.5-4B-Q4_K_M.gguf
SUSTAIN=1 ./bench.sh 8g-3200-single /opt/bastion/models/Qwen3.5-4B-Q4_K_M.gguf
```

`bench.sh` runs CPU with 4 and 8 threads, Vulkan full offload and half offload, and SYCL if built. It waits until the package is below 55 °C before each run and logs temperature, clocks, package watts, free memory and swap once a second. `bench-summary.py` prints tok/s, mean watts, peak temperature and tokens per joule. After fitting the RAM, run `ram-bench.sh 12g-2400-flex` and compare with `bench-summary.py <dir1> <dir2>`.

RPC worker:

```bash
sudo nano /etc/bastion/rpc.env                    # BIND=<Bastion LAN IP>, BACKEND, DEVICE
sudo ufw allow from <coordinator IP> to any port 50052 proto tcp
sudo ufw allow from <coordinator IP> to any port 50053 proto tcp
sudo systemctl enable --now bastion-rpc
python3 capabilities.py --bind <Bastion LAN IP> &  # or a second unit; read-only
```

The unit runs at nice 10 with CPU weight 20, idle I/O class, `MemoryMax=4G`, no swap, and an OOM score that makes it the first thing killed under pressure. Docker services keep priority.

Power and heat for always-on use: `cat /sys/firmware/acpi/platform_profile_choices`, then `echo low-power | sudo tee /sys/firmware/acpi/platform_profile` for 24/7 duty. To cap package power directly (not persistent across reboots, and thermald may override): `echo 12000000 | sudo tee /sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw`. Run `bench.sh` under each setting: tokens per joule tells you which to keep.

Network check from Bastion to an Xbox or the gaming PC running `iperf3 -s` and `ggml-rpc-server`:

```bash
./net-test.sh <peer IP> 50052 /opt/bastion/models/Qwen3.5-4B-Q4_K_M.gguf
sudo iw dev <wlan> set power_save off
```

## Rolling back

```bash
./rollback.sh                      # unit, /etc/bastion, RPC cache and builds go; models stay
./rollback.sh --purge-models       # also deletes /opt/bastion entirely
./rollback.sh --purge-packages     # also removes apt packages install.sh added
```

`install.sh` records every apt package it newly installed in `/opt/bastion/apt-installed.txt`, so `--purge-packages` never removes something that was there before. Power-limit and platform-profile changes reset on reboot. To undo the RAM upgrade, take the module out; nothing in software depends on it.

## What was verified in the cloud

| Item                                                                        | Result                                                                                                 |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| llama.cpp at xllama's pin builds with RPC, `ggml-rpc-server`, `llama-bench` | Built.                                                                                                 |
| RPC worker on loopback, all layers remote and a 1/1 split                   | Ran. 32.2 against 33.2 tok/s local (0.5B, 4 threads).                                                  |
| `-d CPU` and the tensor cache path                                          | Server starts with both.                                                                               |
| `bench.sh` end to end with the CPU build, `bench-summary.py`                | Ran; no thermal or RAPL sensors in the container, so W and °C are blank.                               |
| `ram-bench.sh` bandwidth step                                               | Ran. Found and fixed a cache-resident block size that read 148 GB/s; 256M blocks read 38.8 GB/s.       |
| `net-test.sh` iperf3 path                                                   | Ran over loopback. `ping` missing in the container; added to install.                                  |
| `capabilities.py` self-test and HTTP endpoint                               | Passed.                                                                                                |
| `model-scout.py` against the live Hugging Face API                          | Ran; filtered out projector and speculative-decoding files after the first run counted them as models. |
| AVX-512 native against portable AVX2 build                                  | +58% prefill, +36% decode on a 0.5B model. See Appendix.                                               |
| All shell scripts                                                           | ShellCheck 0.11.0 clean.                                                                               |

Not testable here: the iGPU, Vulkan, OpenVINO GPU, thermals, power, DIMMs, Wi-Fi. Each is **awaiting** and the script that settles it is named above.

## Appendix: scout run, 6 December 2026

`model-scout.py --budget-gb 5.5 --limit 100 --sort downloads` (top 100 GGUF repos by downloads), language models that fit:

```text
fits  2.11 GiB  unsloth/Qwen3-4B-Instruct-2507-GGUF
fits  2.31 GiB  unsloth/Qwen3.5-4B-GGUF
fits  3.93 GiB  turintech/gemma-4-E4B-it-Artemis-GGUF
fits  4.68 GiB  Qwen/Qwen3-VL-8B-Instruct-GGUF
fits  4.81 GiB  unsloth/Qwen3.5-9B-GGUF
fits  4.87 GiB  bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF
fits  5.38 GiB  ornith-ai/Ornith-1.5-9B-GGUF
fits  4.31 GiB  tencent/Hy-MT2-7B-GGUF            (translation)
fits  0.45 GiB  handy-computer/parakeet-tdt-0.6b-v3-gguf
fits  1.23 GiB  handy-computer/Qwen3-ASR-1.7B-gguf
fits  1.43 GiB  audio-cpp/audio.cpp-gguf          (Cohere Transcribe)
fits  0.93 GiB  handy-computer/whisper-large-v3-gguf
```

## Appendix: AVX-512 native against portable AVX2 (cloud)

Same commit, same container, Qwen2.5-0.5B Q4_K_M, 4 threads, 3 repetitions (**cloud**):

| Build                          | pp256 tok/s | tg64 tok/s |
| ------------------------------ | ----------- | ---------- |
| `GGML_NATIVE=OFF`, AVX2        | 173 ± 17    | 35.4 ± 1.6 |
| `GGML_NATIVE=ON`, AVX-512 VNNI | 275 ± 43    | 48.1 ± 2.7 |

A 0.5B model is small enough that decode is partly compute-bound, so the decode gain will shrink for 4-9B models on Bastion. The prefill gain should carry over. `install.sh` builds native for this reason; do not copy those binaries to another machine.
