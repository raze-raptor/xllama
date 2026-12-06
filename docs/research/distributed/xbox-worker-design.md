# Xbox RPC worker: design

**Proposed, 2026-12-06.** Nothing here has run on a console. Tags follow [rpc-feasibility.md](rpc-feasibility.md).

## Shape: a headless mode of xllama, not a separate app

| Option                       | For                                                                                                                                                              | Against                                                                                              |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| Headless flag in xllama      | Reuses the Game designation, the 3801 MB GPU budget, D3D12 device code, LocalState and the flag registry (`bench.flag`, `api.flag`, ...). One package to deploy. | Shares the process with the UI path, so the flag must replace the UI as the other headless flags do. |
| Separate UWP app             | Clean lifecycle                                                                                                                                                  | Needs its own Game designation, signing, packaging and D3D12 init; duplicates `src/bridge/`.         |
| Mode inside the running chat | No restart                                                                                                                                                       | Breaks the one-resident-session invariant; two models do not fit the budget.                         |

**Proposed:** `rpcworker.flag` in LocalState, handled like the other headless flags in `uwp/App.cpp`. The flag's contents carry `port`, `budget_mb`, `allow` (comma list of coordinator IPv4 addresses) and `device` (`cpu` or `d3d12`). The LAN API does not run while it is active, as for every headless flag.

## Process layout

```
coordinator (PC)                         Xbox Series S, xllama with rpcworker.flag
llama.cpp + --rpc xbox:50052   ──TCP──►  Winsock listener (transport.cpp, unchanged)
                                         rpc_server (the experimental budget patch budget)
                                         └─ device "XBOX0"
                                            ├─ cpu backend          (stage 1, works with stock RPC)
                                            └─ sched[d3d12, cpu]    (stage 2, src/bridge/)
```

## Lifecycle requirements

- **Stop.** `ggml_backend_rpc_start_server` loops forever. The worker needs a variant that takes a stop flag and closes the listening socket from another thread (closing the socket unblocks `accept`). Upstream-able as `ggml_backend_rpc_start_server_ex(..., const volatile bool * stop)`.
- **Suspend.** A Game in Developer Mode is suspended when it leaves the foreground. **[awaiting HW]** whether a headless flag process is suspended while the console shows the dashboard. Worker must hold the foreground (the existing headless flags already do) and treat suspension as connection loss: free all buffers (the `rpc_server` destructor does) and stop listening.
- **Memory.** `budget_mb` must be checked against the live `QueryVideoMemoryInfo` budget and app commit at start. Do not add the 3801 MB GPU budget to the ~4.9 GB heap ceiling: they are views of the same 10 GB, see [uwp-constraints.md §14](../../uwp-constraints.md#14-memory-ceilings-and-gates-series-s). Start at the §14b product gate (3584 MiB peak) minus process overhead; the handoff uses 3000 MiB for buffers.
- **Threads.** CPU backend threads per [uwp-constraints.md §5](../../uwp-constraints.md) (6 is the measured best on Series S).
- **No mmap.** Irrelevant: weights arrive over the socket into heap buffers. The RPC weight cache (`-c`) would write to LocalState; leave it off until disk budget is checked.

## Build work

1. Add `ggml-rpc.cpp`, `transport.cpp`, `log.cpp` to `uwp/ggml-uwp.vcxproj` with `GGML_USE_RPC`, behind a new configuration property so shipping builds stay identical. Link `ws2_32.lib` (already allowed in UWP).
2. Run `scripts/check-win-syntax.sh` on the three files with `WINAPI_FAMILY=WINAPI_FAMILY_APP`, then the PE import audit on the package.
3. `rpcworker.flag` handler in `uwp/App.cpp` calling the stoppable server with the CPU device.
4. Stage 2: `src/bridge/ggml_sched_device.cpp`, a device whose backend owns a `ggml_backend_sched` over D3D12 + CPU. Host-testable with CPU + CPU on Linux, which is how it should be developed.

None of these are in this branch: they touch the UWP tree, which cannot be compiled here, and the stage 1 handler without a stop path would leave an unkillable listener.
