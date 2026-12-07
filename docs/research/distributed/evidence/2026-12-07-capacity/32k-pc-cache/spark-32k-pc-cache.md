# Xbox RAM ceiling (probe) + 32K cache survives restart with the PC holding the file (2026-12-07)

Two experiments run with the Windows PC as build/deploy + cache store, inference on **Xbox Series S + Bastion**.
Citadel untouched. Stock xllama preserved and restored (`/health` ok, v1.12.0.2849) at the end.
Labels: **[M]** measured here · **[I]** inferred · **[U]** user-stated.

Raw logs in this folder: `rpcworker-probe-app.log`, `rpcworker-probe-game.log`, `persist-32kpc.jsonl`,
`save32kpc.log`, `spark32kpc.mon`. PC cache store: `XboxAI-Bench/cache-store/spark32kpc.bin`
(355,256,424 B, sha256 `334ec54303f1be647f8942e9b9a4f9c8dbc8a197f2f26d5e605d9ba6be689c15`).

---

## Experiment 1 — actual touchable RAM (opt-in probe, not a logged limit)

The worker gained an **opt-in probe** (`rpcworker/main.cpp`, cfg `probe_mb=<MiB>`): `VirtualAlloc`+commit in
64 MiB steps, **write every 4 KiB page**, log the OS-reported `AppMemoryUsageLimit`/`Usage` + cumulative
bytes, and **stop at the first memory-pressure warning** (`AppMemoryUsageLevel >= High`), first alloc
failure, or the upper bound — then release everything and idle (no RPC server). This is a write test, not a
reading of the limit line. Upper bound 5200 MiB (just above the 5120 ceiling).

| Launch | Designation | `app_memory_limit_mb` | **Touchable w/ safe headroom** | Stop reason |
|---|---|--:|--:|---|
| **Game** (WDP, "treat UWP as games" on) | Game | **5120** [M] | **4672 MiB** [M] (usage 4685) | pressure warning (level High) at step 73 |
| **App** | App | 1024 [M] | **960 MiB** [M] (usage 966) | pressure warning (level High) |
| **F5 (VS debugger)** | Game | **5120** [M] | ~4672 MiB [I] | **not run — needs user at Visual Studio** |

- **Game − App = +3712 MiB** of actually-touchable RAM [M].
- **Xbox RAM gained under F5 = 0 MiB.** The F5 *limit* was measured identical to Game-mode (5120, see
  `debugger-launch-notes.md`), so the touchable ceiling is the same; the F5 *probe allocation* could not be
  run remotely (F5 requires the user to press it in VS), so the ceiling under F5 is **inferred [I]**, not
  measured. Usable RAM is set by the App/Game **designation**, not the launch method.
- Methodology note: this probe stops at the **first pressure warning** (conservative "safe headroom"). An
  earlier hard-ceiling probe pushed to **4992 MiB** before the OS refused at 5120; 4672 is the
  pressure-warning floor, 4992 the hard ceiling. Both are below the 5120 OS limit printed in the log —
  confirming a logged limit overstates usable RAM.

---

## Experiment 2 — 32K prefix cache survives a full restart, file held on the PC [M]

**Reduced split** (`-ngl 6`: ~6 top layers + output on Xbox `RPC0`, ~30 on Bastion CPU). The known-good
`-ngl 19` 18/18 split was **scoped out by the user** this run ("Reboot + Game probe only") to avoid a second
~47-min cold prefill; the persistence mechanism is split-independent and is what this proves.

- Model: **Spark-X2.6-4B Q4_K_M**, 3,543,441,312 B, sha256 `91cb2811aebb47ac…`. `n_ctx_train` 1,048,576.
- Context **32768**, KV **q4_0** (K 162 MiB + V 162 MiB = 324 MiB, 9 full-attn layers), flash-attn.
- Canonical **two-hop** probe: fact A ("…rack K7") at ~2%, fact B ("Rack K7 … Leeds data hall, row 3") at
  ~98%; answer needs both. **Actual prompt length: 29,585 tokens.**

| Step | Value |
|---|---|
| Cold prefill — **TTFT** | **2837.1 s** (~47.3 min) [M] |
| Save (slot → file) | 29,609 tok, **355,256,424 B (338.8 MB)**, **1.6 s** [M] |
| Transfer **Bastion → PC** (NVMe) + hash verify | **18.8 s** [M], sha256 matched |
| Bastion copy removed; PC copy verified; coordinator + **restart** | — |
| Transfer **PC → Bastion** (fetch back) | **13.0 s** [M] |
| Restore (file → slot) | 29,609 tok, **2.7 s** [M] |
| Reuse — **different** two-hop question | 29,612 cached / **519 evaluated** [M] |
| New-question **TTFT** | **125.5 s** [M] |
| Answer | *"…rack K7, which is located in the Leeds data hall, row 3."* — **correct** ✓ [M] |
| **Total: start of PC retrieval → first answer token** | **141.2 s** [M] (13.0 + 2.7 + 125.5) |

**20× faster than cold** (141.2 s vs 2837 s). The distributed KV (Bastion CPU + Xbox RPC0) saved to one
file, moved to the PC's NVMe and back, and restored across a full coordinator+worker restart — the Xbox
never powered off; the PC is a durable cache store outside the inference path.

---

## Verdict
- **Xbox RAM gained under F5:** **0 MiB** — F5 yields the same Game 5120 budget (~4672 MiB touchable) as a
  normal Game launch; designation, not launch method, sets usable RAM. (F5 probe allocation not run remotely
  — the limit is [M], the ceiling under F5 is [I].)
- **32K restored from PC: correct answer in 141 seconds.** (reduced `-ngl 6` split; `-ngl 19` rerun scoped out)
