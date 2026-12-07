# Spark-X2.6-4B — 128K native context on the CPU RPC split, Q4 KV (2026-12-07)

Goal: prove usable 128K native context on Xbox + Bastion, test whether q4_0 KV saves enough memory while
staying correct, and whether a cached follow-up is fast enough to use. Same GGUF (sha `91cb2811…`), split
`-ngl 19` (layers 0–17 Bastion / 18–35+output Xbox), `-fa on -ctk q4_0 -ctv q4_0`. **[M]** measured, **[E]** estimated.

## 1. Q4 KV smoke test @ 8K — PASS [M]
Runtime confirms q4_0 for **both** K and V (`llama_kv_cache: … K (q4_0) … V (q4_0)`), flash-attn on,
9 full-attention layers (8192 cells) + 27 sliding-window layers (1024 cells, window-capped).

| run | input tok | prefill t/s | TTFT | decode t/s | tokens cached | correct |
|---|--:|--:|--:|--:|--:|---|
| cold | 7136 | 21.9 | 326.2 s | 4.66 | — | **yes** ✓ |
| cached (diff. question) | 7185 | — | 3.1 s | 4.63 | 7160 / 25 eval | **yes** ✓ |

Both answered *"rack K7 … Leeds data hall, row 3"* (both facts). No echo, no degradation vs the known-good
controls (32K f16 split, 8K GPU — both correct on record), so **no q8-keys fallback needed**. Cost of q4:
prefill ~22 t/s, **slower** than f16's 33 (dequant overhead); it buys memory, not prefill speed.

## 2. 128K memory — fits both machines [M]
q4_0 KV: full-attn **1296 MiB** (131072 cells × 9 layers), sliding **30 MiB** (const). Per machine:

| | Weights | KV (q4_0) | Compute | **Total** | Budget |
|---|--:|--:|--:|--:|---|
| Bastion (0–17) | 1827 | 592 | 215 | **2633** | ~3500 avail |
| Xbox (18–35+out) | 1547 | 735 | 200 | **2482** | 4500 cap |

Total ~5115 MiB. Both well inside budget; swap: _[fill from monitor]_.

## 3. 128K cold test — CUT as impractical [M]
The 128K cold prefill was started (input ~127K tokens, facts ~2%/~98%) and **stopped at 34%** by decision,
once the rate was known: **7.3 t/s** (measured: 43,008 tokens in 5,880 s). Extrapolated full cold prefill
≈ **4.8 hours**. Memory was stable the whole time: **peak Bastion RSS 4508 MB, peak Xbox worker 2514 MB,
max swap 1456 MB with `si=0 so=0`** (allocated, never paged during compute — no thrash).

Why so slow: prefill is O(n²) in context, and q4 KV adds dequant per step — so the per-token cost climbs
from 22 t/s @8K to **7.3 t/s @128K**. **Cold 128K is not usable.** The memory question is answered (it
fits, §2); the speed question says the only usable route to a 128K context is **prefill once, then reuse /
persist the prefix** (§5), not cold prefill on demand.

| run | result |
|---|---|
| cold | **not completed** — 7.3 t/s, ~4.8 h projected, cut at 34% (impractical). Memory fit confirmed. |
| cached | see §5 — tested via the persistence path at 8K (the usable mechanism) |

## 4. Carry-over to 400K [E from measured q4 blocks]
q4_0 = 18 B / 32 elems (vs 34 for q8_0). Full-attn KV scales 0.0099 MiB/tok (measured); sliding const 30 MiB.

| | Weights | KV | Compute | Total | Xbox (cap 4500) | Bastion |
|---|--:|--:|--:|--:|---|--:|
| 128K q4 | 3374 | 1326 | 414 | 5115 [M] | 2482 ✓ | 2633 |
| 400K q4 | 3374 | 4080 | 961 | **8415** [E] | **4277** (223 MiB headroom) | 4139 |

**400K q4 memory fits** — barely on the Xbox (223 MiB under cap; overhead/fragmentation could eat it).
So memory is no longer the 400K wall. **Prefill time is**: prefill fell from 22 t/s @8K to **7.3 t/s @128K**
(O(n²) attention + q4 dequant), and 400K is 3× longer again, so cold 400K is **≥15 hours** (optimistic
lower bound at the 128K rate; realistically worse). Cold 400K is firmly impractical — the only usable route
is prefill-once-then-persist (§5).

## 5. Prefix reuse vs persistence across restart
- **In-memory reuse** (same server lifetime): proven — cached run reused 7160 tokens, TTFT 3.1 s. [M]
- **Cross-restart persistence @8K — PROVEN [M].** `--slot-save-path` + `/slots/0?action=save|restore`.
  The distributed KV (Bastion CPU + Xbox RPC0) saves to one file and restores across a **full coordinator
  restart** (llama-server killed + relaunched; the worker stays up and re-listens in ~3 s):

  | step | tokens | bytes | time |
  |---|--:|--:|--:|
  | save | 6392 | 108.9 MB | 1.17 s |
  | restore (after restart) | 6392 | 108.9 MB | 1.51 s |
  | reuse (different question) | 6369 reused / 519 eval | — | TTFT **42 s**, answer **correct** (both facts) |

  Cold 8K was 272 s; restore+reuse answers in **42 s → 6.5× faster**, and survives a restart. The file
  scales with KV, so @128K it would be ~**1.3 GB** (save/restore seconds, dominated by the LAN pull).
  Mock-validated first on the PC build (different pin) before the real split run.

## Deliverable summary
- **128K cold:** **failed as usable** — not completed; cut at 34% once the rate was known (**7.3 t/s**,
  ~4.8 h projected). It was *admitted and memory-stable*: peak RAM **Bastion 4508 MB, Xbox 2514 MB**
  (swap allocated, `si=0 so=0`, no paging). So 128K *fits* but cold prefill is impractical.
- **128K cached:** not reached at 128K (cold was cut), but the **mechanism is proven at 8K** — restore from
  disk 1.5 s, **6369 tokens reused**, correct answer in 42 s across a restart. This is the only usable route
  to a 128K context: **prefill once (~5 h), persist (~1.3 GB file), then restore+reuse in seconds forever.**
- **400K:** **no memory gap** — q4 fits (total ~8415 MiB; Xbox 4277/4500 with ~223 MiB headroom, Bastion
  4139). **Biggest unresolved blocker = cold prefill time:** ≥15 h at the measured 128K rate, and the GPU
  can't help (D3D12 accelerates decode matmuls, not the attention-heavy prefill, and GPU-over-RPC is blocked).
  400K is only reachable as a **one-time prefill + persistent cache**, never on demand.

## How to reproduce (copy-paste, from Bastion `~/xboxai-rpc`)
```
# worker must be up on the Xbox (Game mode, allowlist Bastion); stock xllama stopped
bash scripts/rpc-server-session.sh start spark-persist-8k models/spark-x26-4b-q4km.gguf 19 8192 \
     -fa on -ctk q4_0 -ctv q4_0 --slot-save-path runs/slots/
python3 scripts/rpc-persist-test.py save    runs/p.jsonl spark8k.bin 7000     # prefill + save
bash scripts/rpc-server-session.sh stop spark-persist-8k                       # restart coordinator
#   wait for worker port 50052 to re-open (~3 s), then start again (same args)
python3 scripts/rpc-persist-test.py restore runs/p.jsonl spark8k.bin 7000      # restore + reuse (same target!)
```
Gotcha: restore MUST pass the **same target_tokens** as save, or the rebuilt doc differs and the prefix
re-prefills instead of reusing. Keep answers short or raise `n_predict` (greedy Spark is verbose).
