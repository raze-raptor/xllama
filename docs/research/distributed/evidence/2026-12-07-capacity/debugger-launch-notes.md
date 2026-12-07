# Xbox RPC worker — VS debugger launch vs Game-mode launch (memory comparison)

## Why
The worker needs the **Game** memory designation (5120 MB) to hold Spark's 3.4 GB of weights + KV. A VS
remote-debug launch may place the app in the **App** context (1024 MB) instead — in which case the model
cannot load under the debugger. This note stages the debugger launch and defines the comparison.

## The metric — the worker logs its own budget
`rpcworker/main.cpp` already prints, at startup (stderr):
```
[rpcworker] resources app_memory_limit_mb=<N> app_memory_usage_mb=<M>  (1024 = App, 5120 = Game)
```
So the comparison is just this line under each launch, plus WDP process sampling of `rpcworker.exe`
(`PrivateWorkingSet`). No extra instrumentation needed.

## Control — normal Game-mode launch (already established) [M]
Launched via WDP (AUMID `XboxAI.RpcWorker_w29h7rqz05h8e!App`), designation set to **Game** in Dev Home.
Confirmed this session: budget **5120 MB** (cap set to 4500), model loads, worker ran at ~2.4 GB during
the 128K split. This is the baseline.

## Debugger launch — needs VS (no CLI path on this PC)
No Xbox ADK/GDK CLI tools (`xbapp`/`xbrun`/`xbconnect`) are installed, so the launch-with-debugger step
must be done from Visual Studio (2022/latest, present). `rpcworker.vcxproj.user` is pre-filled with the
console IP. Procedure (ADHD-friendly, copy-paste where possible):

1. Open the project directly: File → Open → Project/Solution → `rpcworker/rpcworker.vcxproj`
   (it is **standalone — not in `uwp/xllama.sln`**; it's the only project, so it's startup automatically).
2. Project → Properties → **Debugging**:
   - Debugger to launch: **Remote Machine**
   - Machine Name: `192.168.0.141`
   - Authentication: **Universal (Unencrypted Protocol)** (Xbox Dev Mode)
   - (If prompted, pair with the PIN shown in the console's Dev Home → Remote Access.)
4. Config = **Release | x64** (the project has only Release). Press **F5** (Deploy + Debug).
5. **Before F5**, in the console's **Dev Home**, confirm the rpcworker tile's designation. Debugger
   deploys may reset it — **set it back to Game** if it flipped to App.
6. Read the worker's first stderr lines (VS Output window, or the console's Device Portal app output):
   the `app_memory_limit_mb=` value is the answer. 1024 ⇒ App (model won't load); 5120 ⇒ Game (loads).

## Results — three-way comparison (2026-12-07)
F5 performed by Matt from VS (Release|x64, Remote Machine `192.168.0.141`, paired). The limit was read back
from the worker's own `rpcworker.log` startup line after Shift+F5.

| Launch | app_memory_limit_mb | Designation | Touchable w/ headroom |
|---|--:|---|---|
| Game-mode (WDP, control) | **5120** [M] | Game | ~4992 MiB [M] (OS refuses beyond) |
| **VS debugger (F5)** | **5120** [M] | Game | ~4992 MiB [I] (same OS budget → same ceiling) |
| Game launch + Attach | **5120** [I] | Game | ~4992 MiB [I] (same process; budget fixed at launch) |

**Finding: no launch method grants extra RAM.** Usable memory is set by the app's **App/Game designation**
(Dev Home, read at process creation), not by how it's launched. The debugger adds nothing.

- **F5 [M]:** reported 5120 (Game) — the redeploy did *not* flip it to App this time. But F5 does a full
  **uninstall → reinstall**, which **wipes LocalState** (`rpcworker.cfg`/`.log`). Backed up to
  `XboxAI-Bench/backups/rpcworker-localstate/` and the cfg restored afterward. Disruptive; not for routine debug.
- **F5 allocation ceiling [I]:** not pushed to OOM under F5; since the OS budget is identical to Game-mode
  (5120), the touchable ceiling is inferred to be the same ~4992 MiB already measured in Game-mode.
- **Attach [I]:** `AppMemoryUsageLimit()` is fixed at process creation and Attach does not restart the
  process, so the budget stays whatever it launched as (Game 5120). Not driven live; inferred, not measured.

## Recommendation
**Attach-to-process** is the memory-faithful *and* non-disruptive way to debug the real workload: it keeps
the Game 5120 budget and doesn't wipe LocalState. Use **F5 launch-under-debugger only for a small-model
smoke** (and expect to restore `rpcworker.cfg` after). For **400K this changes nothing** — 400K is
prefill-time-bound (≥15 h), not memory-bound (q4 already fits with ~223 MiB Xbox headroom).
