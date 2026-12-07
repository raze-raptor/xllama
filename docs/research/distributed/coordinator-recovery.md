# Coordinator survives worker loss

**2026-12-06, [cloud] and [sim] on loopback; no console run.** Tags follow [rpc-feasibility.md](rpc-feasibility.md).

## Problem

At pin 8642541 the RPC client called `GGML_ABORT` on any failed exchange. A worker that died, refused the connection or answered with another protocol version killed the coordinator process ([host-experiments.md](host-experiments.md#failure-behaviour-cloud)). On top of that, `send()` without `MSG_NOSIGNAL` meant a write to a dead peer raised SIGPIPE, which killed the coordinator even where an error path existed, and would kill a Linux worker whose coordinator vanished mid-write.

## Change

`patches/experimental/rpc-coordinator-survives-worker-loss.patch`, applied after `rpc-server-memory-budget.patch`. Neither is in the shipping series.

| File                              | Change                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ggml/src/ggml-rpc/ggml-rpc.cpp`  | A failed connect, handshake, version check or exchange marks that connection's dispatcher failed (sticky, logged once). Later commands are not sent; their outputs are zeroed; `graph_compute` returns `GGML_STATUS_FAILED`. A process-wide failure counter rises. `get_dispatcher` replaces a failed dispatcher with a new connection, so the next model load reconnects. The counter is exported through the RPC registry's `get_proc_address` as `ggml_backend_rpc_get_failures`: no public header changes. |
| `ggml/src/ggml-rpc/transport.cpp` | `send(..., MSG_NOSIGNAL)` where defined. Windows has no SIGPIPE, so the UWP path is unaffected.                                                                                                                                                                                                                                                                                                                                                                                                                |
| `src/llama-context.{h,cpp}`       | A context that uses an RPC device looks up the counter at construction. When RPC devices are in use, `decode` finishes the batch (`synchronize`) before returning, checks the counter, and returns **-3** if it rose. The context then refuses further decodes with -3. Without RPC devices, nothing changes.                                                                                                                                                                                                  |
| `common/arg.cpp`                  | An unreachable or incompatible `--rpc` server is an argument error with a message, exit code 1, instead of an abort inside the parser.                                                                                                                                                                                                                                                                                                                                                                         |

Recovery contract for a caller (the xllama session layer, a future coordinator service): on -3, free the context and the model, then load again. Worker state is per connection, so the reload re-uploads weights (or hits the worker's `-c` cache). Output already returned before the failure is valid. The token in flight is never returned as zeros: the -3 arrives from the decode that lost the worker.

Cost: one `synchronize` per decode when RPC is used. llama.cpp waits for the same result when the caller reads logits, so in a normal decode-then-sample loop this moves the wait earlier and adds no network round trip. It removes the overlap a caller could get by doing CPU work between `llama_decode` and `llama_get_logits`.

Known limits: the counter is process-wide, so one lost link poisons every RPC-using context in the process (marked `ponytail:` in `llama-context.h`). A worker that hangs without closing the socket is detected only with the I/O deadline below. Tensor-parallel `COMM_*` paths were not exercised.

## Evidence

| Test                                                                                                                                                 | Before                         | After                                                                                                                                                                                                     |
| ---------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Worker cut by the proxy after 600 requests, `llama-completion` (`qwen05-faults.json` vs scratch rerun summarised here)                               | SIGABRT, rc −6                 | rc 1, "an RPC worker was lost", printed text is an exact prefix of the reference                                                                                                                          |
| Worker refuses connections                                                                                                                           | SIGABRT in the argument parser | rc 1, `RPC server ... is unreachable or incompatible`                                                                                                                                                     |
| Worker killed (SIGKILL) mid-decode, `rpc-recover` ([`recover.json`](evidence/rpc-host/recover.json))                                                 | SIGPIPE, rc −13                | `llama_decode` = −3 within 80 ms of the kill; 8 tokens before it match the reference; after worker restart the same process reloads and regenerates **24/24 tokens identical** to the local CPU reference |
| Coordinator SIGKILLed mid-decode                                                                                                                     | worker exposed to SIGPIPE      | worker alive, answers `--probe`                                                                                                                                                                           |
| Budget scenarios rerun on the patched build ([`qwen05-budget-after-recovery-patch.json`](evidence/rpc-host/qwen05-budget-after-recovery-patch.json)) |                                | unchanged: automatic split top-1 100 %, greedy text identical; over-commit still a clean load error                                                                                                       |

Reproduce (after the build in [hardware-handoff.md](hardware-handoff.md#build), both experimental patches applied):

```bash
B=build/rpc S=llama.cpp
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I$S/include -I$S/ggml/include \
  docs/research/distributed/evidence/rpc-recover.cpp -L$B/src -L$B/ggml/src -L$B/ggml/src/ggml-rpc \
  -lllama -lggml -lggml-rpc -lggml-cpu -lggml-base -fopenmp -lpthread -ldl -o $B/bin/rpc-recover
python3 scripts/rpc-recover-test.py --model qwen05-q8.gguf
```

Pass: `coordinator_rc` 0, `lost_rc` −3, `lost_is_prefix_of_ref` and `again_equals_ref` true.

## Hung workers: client I/O deadline

`patches/experimental/rpc-client-io-timeout.patch`, applied third. `GGML_RPC_TIMEOUT_MS` sets `SO_RCVTIMEO` and `SO_SNDTIMEO` on every client socket before `connect`. Unset or 0 keeps the upstream behaviour (block forever). A timed-out read or write fails the exchange, and the recovery path above turns it into `llama_decode` −3. Worker sockets are not given a deadline: an idle coordinator between requests is normal.

| Test **[cloud]/[sim]**                                                                                                                     | Result                                                                                                                                                                                                                                  |
| ------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Worker frozen with SIGSTOP mid-decode, socket left open, deadline 3 s ([`recover-hang-3s.json`](evidence/rpc-host/recover-hang-3s.json))   | −3 after **3.27 s**; 8 tokens before it match the reference; after worker restart the same process regenerates 24/24 identical tokens                                                                                                   |
| Same, no deadline ([`recover-hang-no-deadline.json`](evidence/rpc-host/recover-hang-no-deadline.json))                                     | coordinator still blocked after 45 s, killed by the harness: the failure the patch exists for                                                                                                                                           |
| Worker SIGKILLed, deadline 3 s ([`recover-kill-3s.json`](evidence/rpc-host/recover-kill-3s.json))                                          | −3 after 0.05 s; the deadline does not slow detection of a closed socket                                                                                                                                                                |
| Deadline 3 s, 3 workers on shaped links (one at 100 Mbit/s, 5 ms) ([`qwen05-deadline-3s.json`](evidence/rpc-host/qwen05-deadline-3s.json)) | no false timeout: top-1 100 %, mean KLD 0, greedy text identical, 6.5 tok/s                                                                                                                                                             |
| Deadline 20 ms, same cluster ([`qwen05-deadline-20ms.json`](evidence/rpc-host/qwen05-deadline-20ms.json))                                  | `ALLOC_BUFFER` exceeds 20 ms during load; clean load failure, rc 1. A deadline set too short is an error, never a hang                                                                                                                  |
| `connect` to an address that never answers                                                                                                 | **not run**: the cloud session's policy blocks connecting to private addresses. Source-level only (Linux applies `SO_SNDTIMEO` to `connect`; Windows does not, so on Windows connect still uses the OS SYN timeout). In the handoff, H4 |

Choosing the value: it bounds the longest single wait, which is the slowest of a weight-buffer allocation, a full prefill graph on the slowest worker, or one weight-tensor upload at the link rate. For a 3 GB console share over gigabit the largest tensor upload is well under a second, but a prefill of 2048 tokens on a console CPU stage can take several seconds. Start at 30 000 ms on the LAN, then lower it from the per-stage times the handoff benchmarks record. Reproduce:

```bash
python3 scripts/rpc-recover-test.py --model qwen05-q8.gguf --mode hang --timeout-ms 3000
```

## Next

1. ~~Client I/O deadline~~ done (section above). Remaining: a Windows connect timeout (non-blocking connect + select), since `SO_SNDTIMEO` does not bound `connect` there.
2. Per-backend status instead of the process-wide counter.
3. In xllama's `Session`, map -3 from an RPC session to "unload, reconnect, replay prompt" once a distributed session exists.
4. Offer both patches upstream; the transport `MSG_NOSIGNAL` hunk stands on its own.
