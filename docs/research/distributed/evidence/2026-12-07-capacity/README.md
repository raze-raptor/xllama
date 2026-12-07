# 2026-12-07: capacity test, Xbox worker as Game + Bastion (measured on hardware)

Continues `../2026-12-07-xbox-rpc-worker/`. Citadel did no work; the PC built and deployed only.

## 1. Worker designation and usable memory (Xbox Series S)
- Worker package `XboxAI.RpcWorker` 0.1.0.2 (it now logs `MemoryManager.AppMemoryUsageLimit` at start). Stock xllama was not touched.
- Dev Home → Games and apps → XboxAI RPC Worker → View details showed **App type: App** (0.1.0.2, after the upgrade). Changed it to **Game** with DevLink `press_buttons`; screenshot checked at each step.
- The running process confirms it in `rpcworker.log`: `app_memory_limit_mb=1024` before and **`app_memory_limit_mb=5120`** after.
- **Real allocatable memory** (`scripts/rpc-alloc-probe.py` from Bastion, ALLOC_BUFFER in one session, freed when the session closes):
  - RPC cap 4500 MiB: 4352 MiB allocated in 256 MiB steps; the next step was refused **by the cap**.
  - RPC cap 6000 MiB: **4992 MiB** allocated in 128 MiB steps; refused at 5120 MiB **by the OS** (Game limit).
  - After the session: 2 MB private working set, so everything was freed.
- **Configured cap: `budget_mb=4500`.** That leaves 492 MiB below the measured allocatable maximum and 620 MiB below the OS limit, for the process, the transport and graph spikes. The Bastion-only allowlist and fail-closed start are unchanged.
- Note: under App, HELLO reported free 336–474 MiB (that is the real free memory, below the 1024 cap). Under Game it reports the full 4500 cap.

## 2. Bastion under its normal workload (2026-12-07, before the test)
`free -m`: total 7719, used 2588, **available 5130 MB**; swap 7955 MB total (4 GB file + 3.8 GB zram), 1060 MB already in use (mostly zram, carried over from earlier); `vmstat`: si/so 0 while idle. 6 containers running. Reserve about 1.6 GB for services → about **3.5 GB for model memory**.

## 3. Model that needs both machines: Qwen3-14B Q3_K_S
`unsloth/Qwen3-14B-GGUF` `Qwen3-14B-Q3_K_S.gguf`, **6,657,106,304 bytes**, SHA-256 `b5dad229e5b047f2627bd90bc0ab1e6dfc02510b904aa1b13d1e152e067d8736`. 40 blocks plus output; dense qwen3.

**Solo cases:**
- **Xbox alone** (`-ngl 99`, cap 4500): **refused by admission**: `failed to allocate RPC0 buffer of size 6316887040` (5.88 GiB of weights), rc 1, clean. It is also above the 5120 MiB OS limit even without the cap.
- **Bastion alone:** not run. The 6.66 GB file and 5.88 GiB of weights exceed the **5,130 MB available** measured under its normal load, so it could only run by paging or swapping, which this test excludes.

**Split run A** (`-ngl 21`, c=1024, greedy, cold load), from the runtime log (`q14-split21-a.err`):
| | Bastion (CPU) | Xbox (`RPC0`) |
|---|---|---|
| Layers | blocks **0–19** | blocks **20–39 + output (layer 40)** (`offloaded 21/41`) |
| Weights | 3026.61 MiB (CPU_Mapped) | 3316.42 MiB |
| KV (f16, c=1024) | 80 MiB | 80 MiB |
| Compute | 153.02 MiB | 306.75 MiB |
| Peak | coordinator max RSS **3.84 GiB** (4,024,964 kB) | worker peak private **3414 MB** (`q14-split21-a.xbox.mon`) |

- Load (cold, 3.3 GB of weights to the Xbox over Bastion's Wi-Fi): about 2 min 23 s to context ready.
- Prompt: 37 tokens in 6.67 s (**5.55 t/s**), which is also the time to first token after load. Decode: **3.40 t/s** (294 ms/token).
- Output: "Usable storage is 8 TB, and 1 disk can fail." This is correct; it then continues in raw-completion style.
- **Bastion swap (`q14-split21-a.mon`):** swap-out bursts at load (about 08:38:13–08:38:22) and at KV/compute allocation (08:40:37–08:40:40), about 0.33 GB in total. **No swap-out during prefill or decode**, only small swap-ins. Swap use was already 1.9 GB at the start (1.06 GB earlier in the day). Available RAM never fell below 5,194 MB, because the kernel counts mmapped weights as reclaimable. `vm.swappiness=100` with zram, left unchanged. **This is a fit with transient swap-out at load, not a zero-swap fit.**
- No reference run: neither machine can hold the model alone without paging. The controlled parity check remains Qwen2.5-0.5B (`../2026-12-07-xbox-rpc-worker/`).

**Split run B: resident model, repeated requests** (`llama-server` on Bastion, **bound to 127.0.0.1:8099**, `-ngl 21 -c 2048 -np 1`, same layer split, from `q14-server.log`):
- Buffers: Bastion CPU_Mapped 3026.61 MiB + KV 160 MiB + compute 154.02 MiB; Xbox RPC0 3316.42 MiB + KV 160 MiB + compute 124.01 MiB.
- Ready after **151 s** (cold weight upload over Wi-Fi).
- **6 of 6 chat requests completed** (`q14-server-requests.jsonl`), thinking off, temperature 0, max 96 tokens: TTFT **3.5–5.1 s** for 22–42 prompt tokens, prompt 6.6–8.9 t/s, decode **3.33–3.40 t/s**.
- Answers: RAID 5 → 8 TB / 1 disk ✔, 17×23 = 391 ✔, `ss -tulnp` ✔, `s[::-1]` ✔. Two step-by-step answers (train time, 2^10 vs 10^3) were cut off by the 96-token cap, not by errors.
- Peaks: Bastion llama-server RSS **2.95 GB**; Xbox worker private **3503 MB** (cap 4500, OS limit 5120).
- Bastion swap (`q14-server.mon`, 1 s samples):
  - **Load** (first 160 s): ~496 MB swapped in, **~673 MB swapped out** (to zram).
  - **Serving** (~107 s): ~67 MB in / **~37 MB out**; minimum available RAM **5,596 MB**; swap in use at the end 1,919 MB.
- **Verdict:** the model loads and serves reliably across both machines without exhausting Bastion's RAM. It is **not a zero-swap fit**: `swappiness=100` + zram moves idle memory out while 6.6 GB of weights stream through the page cache at load, and a trickle continues while serving.

## 4. Native long context: Spark-X2.6-4B over the split, 32K
- **Model:** `XHToken/Spark-X2.6-4B-GGUF` `Spark-X2.6-4B-Q4_K_M.gguf`, 3,543,441,312 bytes, SHA-256 `91cb2811aebb47ac916aa619d27d4cdd7f4143106b7917accb8ead4cd7f5cbd9`.
  - Architecture `spark2_5` (supported at the pin: `LLM_ARCH_SPARK2_5`). `n_ctx_train` 1,048,576.
  - 36 blocks: sliding-window attention (window 512) in three of every four layers, full attention in every fourth.
- **Server:** `llama-server` on 127.0.0.1, `-ngl 19 -c 32768`, f16 KV. Placement from `spark32k.log`: blocks **0–17 on Bastion**, **18–35 + output (layer 36) on RPC0**. Ready after 66 s.
- **Cache allocation per device:**
  - Full-attention KV: Bastion **512 MiB**, Xbox **640 MiB**.
  - Sliding-window KV: Bastion 56 MiB, Xbox 52 MiB.
  - Compute buffers: Bastion 118 MiB, Xbox 103 MiB.
- **Probe** (`scripts/rpc-longctx-probe.py`, `spark32k-probe.jsonl`):
  - Filler is real `llama.cpp/src/*.cpp` source.
  - Fact A ("Orion is in rack K7") sits about 2% into the document; fact B ("rack K7 is in the Leeds data hall, row 3") about 98%. 88,212 characters of code separate them, and the question needs both.
  - The prompt is rendered with the model's own template (`/apply-template`), with an empty think block.

| Run | Input tokens | Evaluated | Time to first answer | Prefill | Decode | Correct |
|---|---|---|---|---|---|---|
| cold | **30,438** | 30,438 | **918.8 s** | 33.1 t/s | 1.58 t/s | ✔ "rack K7 … Leeds data hall, row 3" |
| reused prefix (new question) | 30,487 | 25 (30,462 cached) | **10.4 s** | — | 1.57 t/s | ✔ |

  The first line of the jsonl comes from an earlier attempt with a hand-written ChatML prompt (wrong template for this model). The client was cancelled but the server finished it. It is also correct (915.4 s) but is **not** counted.
- **Peaks:**
  - Bastion: llama-server RSS **4,371 MB**. This includes mapped weight pages read while uploading the Xbox share. Minimum available RAM was **2,648 MB**; swap 89 MB in / 13 MB out over the whole session (`spark32k.summary.txt`).
  - Xbox worker: private memory **2,453 MB** (`spark32k.xbox.mon`).
- This is **native context, not retrieval**: the whole document was in the cache. The Bastion BM25 results are recorded separately in XboxAI-Bench `CONTEXT-AND-RAG.md`.

## 5. Distillation / training dataset
`distill-dataset.jsonl` (9 records) is the measured evidence normalized for training/distillation — one self-contained example per line: `{id, kind, model, quant, placement, context, reference, prediction, correct, metrics, source, label}`. Only `[V]` (measured) records. Kinds: `graded_qa` (6), `long_context_twohop` (2), `parity` (1, greedy split vs single-machine reference with KLD/top-1). Regenerate with `python scripts/make-distill-dataset.py` (self-check: `--selftest`). Train only on these measured records; keep native-context (`long_context_twohop`) separate from repo-retrieval results.
