# Responsive AI: results (2026-12-09)

Branch `xboxai/rpc-worker` from ad0888a. Committed locally, not pushed. Evidence: `docs/research/distributed/evidence/2026-12-09-responsive/`.
**M** = measured this session, **E** = estimate.

## Lead
- **Fastest route for quick questions:**
  - **PC free:** Qwen3.5-9B on the PC's own llama-server (M on Dec 9: 23.8 tok/s, first token 0.59 s, 3/3 checks, tools 3/3).
  - **35B loaded:** the 35B with thinking off: first token ~5.4 s, short answers in ~6 s, 13/13 on the eval set.
  - **PC off:** Xbox+Bastion 14B: first token 3.1 s through the router.
- **Best verified 35B setup:**
  - Qwen3.6-35B-A3B IQ3_XXS on PC + Xbox + Bastion, `-ngl 32 -ts 11,21 -ot "^output.weight=CPU"`, thinking off.
  - **7.03 tok/s** decode, 13/13 eval, 16K context with recall verified, **warm load 190 s**.
- **What improved (M, same model/quant/prompt/200-token budget):**
  - Decode 6.06 → **7.03 tok/s (+16%)**.
  - Load 467–559 s → **190–192 s** warm (−60%).
  - Typical answer 52 s → **12 s** with thinking off at the same score.
  - Follow-ups reuse the cached conversation.
  - Context 4K → **16K** verified.
- **Unmet:** 10 tok/s on the 35B (best 7.03); sub-second first token on the 35B (~5 s); load < 60 s (190 s).

## 1. Where a 35B token goes (M, `prof.py`, 4K, 200 tokens)
| | Before | After `-ot output.weight=CPU` |
|---|---|---|
| ms per token | 164 | **142** |
| Network into Bastion per token | **1.27 MB** | 0.28 MB |
| PC rpc-server CPU per token | 11 ms | 8 ms |
| PC GPU (Vega) utilisation | 16% | 14% |

**Cause:** `-ngl` counts the output head as the last layer. With `-ngl 32` the head ran on the PC, and the whole logits row (~248K vocab × 4 bytes ≈ 1 MB) crossed Wi-Fi and SSH on every token. Forcing `output.weight` onto Bastion keeps logits local; only the hidden state crosses. This was found from per-socket byte counters: 232 MB came through the PC tunnel during the profile run.

**Still in the way (M + E):**
- The Vega is idle 86% of the time, so the token time is waiting on the network and the other nodes, not compute.
- The Xbox's own split couldn't be measured live: its log is locked while the worker runs.
- **Short-prompt prefill is slow:** ~7.6 tok/s for 20–40-token prompts versus ~60 tok/s for long prompts. Each prompt token costs about a decode step, so the first token takes ~5 s. E: this is the Xbox D3D12 path handling batch columns one at a time (seen in the Dec 9 speculative test), plus per-hop round trips.

**Not tried:**
- **Draft-model speculation:** the 0.6B draft's vocabulary doesn't match Qwen3.6.
- **N-gram speculation:** needs a larger Xbox compute buffer than the 4500 MiB budget allows (Dec 9).
- **`--backend-sampling`:** exists but is experimental. It's unneeded now that the head is on Bastion.

## 2. Time to an answer (M, `evalset.py`, 13 prompts + a follow-up)
| 35B config | Score | Median first streamed token | Median first answer token | Median total |
|---|---|---|---|---|
| Before, thinking **on** | 13/13 | 7.7 s | 46.9 s | 52.5 s |
| Before, thinking off | 13/13 | 5.5 s | 5.5 s | 13.9 s |
| **After fix, thinking off** | **13/13** | 5.4 s | 5.4 s | **12.3 s** |

- **Thinking:** same score, about 4× the wait. Hard reasoning answers with thinking on took 3–5 minutes each. **The router turns thinking off by default**; a client can send `chat_template_kwargs.enable_thinking: true`.
- **Prefix reuse** (`cache_prompt`, on by default):
  - A follow-up processed only 22 new tokens (74 cached) and answered in 10.5 s.
  - After a 5.3K-token document, the follow-up took 7.8 s (5,347 tokens cached).
  - After an 11.4K-token document, 9.3 s.
  - With thinking on, little was reused (17 tokens), because the reasoning is dropped from the history.
- **Streaming:** the first token arrives at the same time the full answer starts. Streaming shows text ~6 s in, instead of after the whole completion.

## 3. Startup (M)
| Load | Time |
|---|---|
| Cold, before (Dec 9 runs) | 467–504 s |
| Cold, writing the PC tensor cache (`ggml-rpc-server -c`) | 559 s |
| **Warm, from the PC cache** | **192 s** (holder), **190 s** (via `cluster.sh auto`) |
| 14B Xbox+Bastion relaunch after the PC dropped | 198 s |

- **What the cache does:** the PC's ~5.5 GB share is no longer sent over Wi-Fi; the rpc-server loads it from its own disk.
- **What's left:** the Xbox's ~3.4 GB still goes over Wi-Fi each load (the worker has no cache), plus Bastion's disk reads.
- **Load monitor:** my per-phase monitor failed twice, so the split above comes from the cache on/off difference, not phase timings.
- **Cost:** the cache uses **5.5 GB of the PC's C: drive** (`C:\Users\matt\Projects\tools\rpc-cache`). That leaves ~7 GB free; delete the folder to remove it.
- **Keeping the model loaded** avoids reloads entirely, but it holds ~7.5 GB of Vega VRAM and ~1 GB of PC RAM while idle. It's your call.

**Memory (M, peak while the 35B was loaded):**
- **Vega:** 7.37–7.57 GB of 8 GB dedicated.
- **PC:** at least 4.1 GB available throughout; the rpc-server working set was ≤ 1 GB; the guard never tripped.
- **Xbox:** 3.6 GB.
- **Bastion:** 5.3 GB available, swap flat.

## 4. Router (`~/router.py` on Bastion, `127.0.0.1:8090`, OpenAI-compatible)
- **Model names:**
  - `auto` (default): quick questions go to the fastest healthy backend (pc → fast → q14 → big). Requests with tools, long prompts or "hard" keywords go to the most capable one (big → pc → q14 → fast).
  - `quick` and `hard` force those two orders.
  - `big`, `q14`, `fast` and `pc` are explicit overrides.
- **Never loads models.** An override for a profile that isn't loaded gets a clear 503 (M: 1.0 s), so there's no reload per request.
- **Failover:** a backend that answers 5xx or refuses the connection is skipped, and the next one is tried. A stream already in progress can't be moved.
- **After a PC disconnect (M):**
  - The 35B stream in progress was cut off.
  - `cluster.sh auto` relaunched the 14B in 198 s, and the router then routed quick requests to it (first token 3.1 s).
  - **Bug found and fixed:** a request sent 1 s after the drop went to the dead 35B, because llama.cpp's `/health` stays ok and it returned an empty reply. The router now treats the cluster as down once `~/cluster-srv.log` shows a lost worker. This passes the router's self-test but was **not re-tested live**.
- **PC-local 9B route:** verified live; see the follow-up checks below. Measured capacity: the Vega can't hold the 9B and the 35B share at once (7.5 of 8 GB used), so the PC is either a 35B node or a local fast server.

## 5. Quality and context (M)
- **Eval set:** 13 prompts in 5 categories, plus a follow-up:
  - factual (2)
  - coding (1), executed against asserts
  - reasoning (3)
  - instruction following (2), exact format and JSON
  - mock tools (5): weather, add, calendar, implicit request, and one case where no tool should be used

  No tool has side effects. 13/13 in every 35B configuration, before and after the fix.
- **Long-context recall test (one hidden fact):**

  | ctx | Prompt tokens | Prefill tok/s | Turn 1 | Recall | Follow-up |
  |---|---|---|---|---|---|
  | 8K | 5,343 | 62.8 | 86 s | yes | 7.8 s, yes |
  | 16K | 11,399 | 58.6 | 196 s | yes | 9.3 s, yes |

- **32K: started, not finished.**
  - The 35B loaded warm at 32K context in 204 s, with Vega at 7.67 GB, the Xbox at 3.66 GB and the PC at 4.0–4.7 GB available.
  - Claude Code stopped the job for low PC memory during the ~26K-token recall prompt, before any result. My guard (1 GB floor) hadn't tripped. Not restarted.
- **Default:** `cluster.sh big` now starts at 16K context.


## Follow-up checks without the PC (M, `e2e2.py`)
- **Router and `cluster.sh` failover, fixed and verified live** (third run, `e2e3c.log`). I stopped the Xbox worker under the 14B (q14):
  - **What llama.cpp does:**
    - The request in flight hangs ~135 s, then gets `"Compute error."` inside an HTTP **200** stream.
    - The server logs `decode() failed`, but logs "an RPC worker was lost" only on the *next* decode.
  - **Fixes:**
    - The router holds back the stream until its first data line. It fails over on an in-band error and skips that backend for 300 s.
    - `cluster.sh auto` now also relaunches on `decode() failed`, matched as a fixed string. My first `-E` pattern treated `()` as a group and never matched; that cost a retest.
  - **Measured result:**
    - The stalled request gets a clean 503 (no healthy backend) instead of an error stream.
    - The next request gets an instant 503.
    - Bonsai (`fast`) is serving **150 s after the stop**, and the router sends requests to it (first token 1.4 s).
    - In-flight requests are still lost, and the ~135 s RPC stall before the error remains.
- **Reasoning budget** (Bonsai-8B, Bastion only, 3 reasoning prompts):

  | Setting | Score | Total time |
  |---|---|---|
  | Thinking, unlimited | 2/3 | 15–18 s |
  | `--reasoning-budget 256` | 2/3 | 17–20 s |
  | Thinking off | 2/3 | 17–21 s |

  No measurable effect. The similar times suggest Bonsai's template ignores the thinking switch. For the 35B, thinking on/off is the measured lever (§2).
- **Streaming vs not** (Bonsai, short answers):

  | Prompt | Streaming: first token | Streaming: total | Non-streaming: total |
  |---|---|---|---|
  | One-word answer | 1.27 s | 2.24 s | 1.09 s |
  | Short list | 1.11 s | 4.46 s | 3.46 s |

  Streaming shows text sooner on longer answers and adds about 1 s to the total on tiny ones.
- **PC-local 9B through the router: verified** (`pcroute.py`; lighter setup with only the 9B at 4K context, the tunnel and the router; 5.1 GB of PC RAM available at the start):

  | Request | Routed to | First token | Total | Answer |
  |---|---|---|---|---|
  | Capital of Australia | `pc` | 0.75 s | 1.28 s | Canberra ✓ |
  | 12 × 12 | `pc` | 4.21 s | 4.34 s | 144 ✓ |
  | A primary colour | `pc` | 0.43 s | 0.48 s | Red ✓ |
  | Weather tool (hard, 35B not loaded) | `pc` | 2.21 s | 3.04 s | `get_weather` call ✓ |

  The explicit `model=pc` override also answered. **This is the sub-second quick-question route.**


## Fast failover (M, `failover5.py`, `failover5b.log`)
**Test:** with the 14B (q14) serving, I started a 400-token streamed request and stopped the Xbox worker 10 s into it.

| Interval, from the worker stop | Time |
|---|---|
| Router stops routing to q14 | **0.53 s** |
| The in-flight request ends with an error (`Compute error`, after the text already streamed) | **0.49 s** |
| First successful fallback answer (Bonsai on Bastion, `fast`, "4", first token 1.5 s) | **12.2 s** |

**How it works:**
- `cluster.sh auto` watches llama-server's own TCP link to each worker the profile uses (`ss`, every 1 s).
  - A stopped worker closes that link at once.
  - Checks start only once every link has been seen, so a server that is still loading doesn't count as lost.
- On loss, it writes `down` to `~/cluster-state`, kills the server and relaunches the best profile still available. Bonsai loads in about 8 s.
- The router skips the cluster while the state file says `down`, fails over on an in-band error, and ends a stream cut mid-answer with an explicit error event.

**What didn't work first:**
- Probing the worker with a second TCP connection while llama-server was attached made the Xbox worker look down (it serves one client). The 14B was relaunched every ~20 s until I switched to watching the connection state.
- Before these changes, the in-flight request stalled ~135 s, and the router kept routing to the dead server.

**Limits:**
- A worker that disappears without closing its socket (power or network loss) wasn't caught this way. It is fixed in "Silent drop" below.
- The answer in flight is lost; the client must retry.

## Silent drop (no FIN/RST) (2026-12-10, `failover6.py`, `rpc_keepalive.c`)
**Fault:** with q14 streaming a 400-token answer, Bastion drops all packets on the Xbox RPC port only, in both directions (`iptables -I OUTPUT -d 192.168.0.141 -p tcp --dport 50052 -j DROP` and `-I INPUT -s 192.168.0.141 -p tcp --sport 50052 -j DROP`). The socket stays open, and SSH and other traffic are untouched. The rules remove themselves after 90 s, and the script deletes them again on exit.

| From fault injection | Before (270a353) | After (keepalive shim + one probe) |
|---|---|---|
| Router stops routing to q14 | never (still listed at 180 s) | **4.27 s** |
| Interrupted stream ends with an error | 480 s+ (test limit hit, still hanging) | **4.09 s** (`Compute error.` after 128 chars) |
| First correct fallback answer (Bonsai `fast`, "4") | none within 300 s | **11.89 s** |
| Relaunches per fault | 0 | 1 |

Intermediate run (shim only, 16.21 s to fallback): after the loss, `args()` probed the blackholed Xbox once per profile (2 s connect timeout each), which put fallback over the 15 s target. Probing once per relaunch fixed it.

**Control cases (same build):**
| Case | Result |
|---|---|
| Normal worker stop mid-stream | detect 0.52 s, stream error 0.49 s, fallback 9.30 s, 1 relaunch |
| Healthy long prefill (~2.8K-token prompt to q14, 203 s to first token) | answered correctly ("230 lines"), 0 relaunches, no false failover |

During recovery, the router answered 503 and never routed to q14 (`routed_to_q14_after_detect: 0` in every run).

**Why the first attempt failed:** I first watched `ss -i` for data that stayed unACKed. At the drop, though, llama-server had already sent its command and was waiting for a reply, so nothing was unACKed (`lastsnd` 392 s, `unacked` absent). Nothing on that link changes when the peer silently disappears, so a transport signal has to be generated.

**Fix:**
- `rpc_keepalive.so`, an `LD_PRELOAD` shim built on Bastion, wraps `connect()` and sets `SO_KEEPALIVE`, `TCP_KEEPIDLE`=1 s, `TCP_KEEPINTVL`=1 s and `TCP_USER_TIMEOUT`=3000 ms on llama-server's outgoing TCP sockets (the RPC links).
- The Xbox kernel answers keepalive probes even while the worker is busy computing, so long prefill is never flagged.
- A dead peer makes the kernel close the socket after ~3 s. llama.cpp then fails the request at once, and the existing `node_lost` check sees the link gone.
- `cluster.sh` now probes nodes once per relaunch instead of once per profile tried.
- To tune, set `RPC_KA_MS`.

**What controls the remaining ~12 s:**
- ~4 s to detect: 1 s keepalive idle plus the 3 s user timeout.
- ~3 s to relaunch: kill, a 1 s sleep, and a 2 s connect timeout on the dead Xbox.
- ~4 s for Bonsai to load, then a 1.5 s answer.

**Reproduce:** `python failover6.py silent|stop|prefill` from the scratch tools directory (it needs `bench.py`). It restarts the worker, starts the router and `cluster.sh auto`, waits for q14, then injects the fault. Results are written to `failover6-<case>.json`/`.log` under `evidence/2026-12-09-responsive/`; `failover6-silent-before.*` is the pre-fix run.

**Limits:**
- The answer in flight is lost and is not replayed; the client must retry.
- The PC node goes through an SSH tunnel on loopback, so keepalive can't see past the tunnel there. That case still depends on SSH's own `ServerAliveInterval`.

## PC tunnel: silent drop with the PC-local 9B (2026-12-10, `failover7.py`)
**Setup:**
- On the PC: llama-server with Qwen3.5-9B Q4_K_M (`-ngl 99 -c 16384`, Vega) on `127.0.0.1:8098`, plus the reverse tunnel `ssh -N -o ServerAliveInterval=1 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -R 50071:127.0.0.1:8098`, run in a reconnect loop.
- On Bastion: `cluster.sh fast` (Bonsai) and the router. The test client reaches the router over a separate `-L` connection.

**Fault:** while the 9B streams an 800-token answer through the tunnel (`auto` routes to `pc` first), Bastion drops only that tunnel's TCP connection, matched by its PC source port: `INPUT -s 192.168.0.71 --sport <port> --dport 22 -j DROP` and `OUTPUT -d 192.168.0.71 --dport <port> --sport 22 -j DROP`. The rules remove themselves after 90 s. Other SSH sessions and the Xbox are untouched.

| From fault injection | Before (router as of 280158b) | After |
|---|---|---|
| Router stops listing `pc` | 2.24 s | **2.24 s** |
| Interrupted stream ends with an error | 113.3 s | **2.24 s** |
| First correct Bastion fallback answer (Bonsai, "4") | 114.8 s (*) | **3.70 s** |
| `pc` listed again after the PC reconnects | 114.8 s, only once the drop rule expired | **5.25 s** |
| `pc` answers correctly again | not within 200 s (held out by the 300 s bad-backend timer) | **7.41 s** |
| Tunnel reconnects / stale sessions closed | many failed binds (port held) / 0 | **1 / 1** |

(*) The test asks for the fallback only after the interrupted stream ends, so the "before" value includes the 113 s hang.

**Control cases (same router):**
- **Clean tunnel stop** (ssh client killed): stream error 0.01 s, fallback 1.50 s, `pc` answering again 1.77 s, 1 reconnect.
- **Healthy long prefill** (~12.5K-token prompt to `pc`, 134 s to first token): correct answer ("700"), no watchdog cut, no reconnect.

No request was routed to `pc` while it was down, in any run.

**Why keepalive alone can't work here:** the router talks to `127.0.0.1:50071`, a loopback socket into Bastion's sshd, so no transport signal reaches it. The sshd session itself would hold the dead connection, and with it port 50071, for hours, so the PC's reconnect fails with "remote port forwarding failed".

**Fix (router.py only):**
- **Stall watchdog:** if a stream has delivered no bytes for 1.5 s, the router sends that backend a separate `/health` request (2 s timeout). It cuts the stream only if that probe fails. During long prefill llama-server still answers `/health`, so slow is not mistaken for dead. This is not a time-to-first-token deadline.
- **Stale session cleanup:** a `/health` to the PC that times out (accepted but never answered) means the tunnel's far end is gone. The router closes that stale sshd session (`sudo -n ss -Htlnp sport = :50071` to find the owner, then SIGTERM). The port is then refused at once, and the PC's reconnect loop can bind it again.
- **No 300 s block after a transport loss:** a backend lost mid-answer is no longer marked bad for 300 s. `/health` alone keeps it out until it is back. In-band errors still mark it bad.

An interrupted answer is never replayed; it ends with `backend lost mid-answer; retry`.

**First fixed attempt** (`failover7-silent-v1.json`): detection and fallback worked, but the router used plain `ss -p`. sshd-session hides its file descriptors from the user, so the stale session was never found and `pc` stayed out until the drop rule expired at 90 s. Using `sudo -n ss` fixed it.

**35B over the tunnel:** not tried. The PC had ~4.9 GB of RAM free, and two earlier 35B-era runs were stopped for low memory. The `big` profile's PC link is `127.0.0.1:50070` through the same kind of tunnel, so the keepalive shim can't see past it. A silent drop there is still bounded only by the PC-side `ServerAliveInterval` and llama.cpp. This remains untested.

**Reproduce:** `python failover7.py silent|stop|prefill [router file] [tag]` from the scratch tools directory (it needs `bench.py`). Logs and JSON are in `evidence/2026-12-09-responsive/failover7-*`.

## Launch commands
PC (optional node, from `Projects\tools\llama-vulkan-build\bin`):
```powershell
$env:LLAMA_CACHE='C:\Users\matt\Projects\tools\rpc-cache'
.\ggml-rpc-server.exe -H 127.0.0.1 -p 50052 -d Vulkan0,CPU -t 6 -c
ssh -i $HOME\.ssh\id_ed25519_bastion -N -o ServerAliveInterval=1 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -R 50070:127.0.0.1:50052 -R 50071:127.0.0.1:8098 -L 8090:127.0.0.1:8090 matt@192.168.0.43
# PC as a fast local server instead (not at the same time as the 35B):
.\llama-server.exe -m C:\Users\matt\.lmstudio\models\lmstudio-community\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -c 16384 --host 127.0.0.1 --port 8098 --jinja
```
Bastion:
```bash
tmux new -d -s cluster '~/cluster.sh auto > ~/cluster-auto.log 2>&1'   # big if PC+Xbox up, else q14, else fast
tmux new -d -s router 'python3 ~/router.py 2> ~/router.log'          # OpenAI API on 127.0.0.1:8090
# the 35B line cluster.sh runs:
llama-server -m qwen36-35b-a3b-iq3xxs.gguf -ngl 32 -ts 11,21 -ot "^output.weight=CPU" -c 16384 -t 4 --rpc 192.168.0.141:50052,127.0.0.1:50070
```
Client: `http://127.0.0.1:8090/v1/chat/completions` (through the `-L` tunnel), `model` = auto | quick | hard | big | q14 | fast | pc.
Benchmarks: `q35hold.py <tag> <ctx> 32 "-ts 11,21 -ot ^output\.weight=CPU"`, then `prof.py`, `evalset.py <url> <tag> nothink|think`, `ctxtest.py <url> <tag> <tokens>`.

## Blockers and next steps
- **Memory:** Claude Code stopped the end-to-end run for low PC memory (with ≥ 4 GB available earlier and the guard not tripped; the stop came as the 9B started). Not restarted. The PC-local route and the live re-test of the router fix are still to do.
- **35B speed:** the next lever is short-prompt prefill on the Xbox (batched D3D12 matmul) and fewer network hops. Moving Bastion's 9 layers is blocked by memory (Vega full; PC RAM too tight for more layers).
- **Load:** the remaining ~190 s is mostly the Xbox's weight transfer. A worker-side weight cache would need worker code changes (not done).
- **Changes to clean up if unwanted:** PC `rpc-cache` 5.5 GB; Bastion `~/router.py`, `~/loadmon.sh`, and `~/cluster.sh` (backup `~/cluster.sh.bak-20261209`).

Cleanup done: stock xllama restored, `/health` 200 (1.12.0.2849); no llama-server, rpc-server, router or tunnel left running on the PC or Bastion; Citadel untouched.
