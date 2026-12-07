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

1. Open `uwp/xllama.sln` in Visual Studio.
2. Right-click **rpcworker** → **Set as Startup Project**.
3. Project → Properties → **Debugging**:
   - Debugger to launch: **Remote Machine**
   - Machine Name: `192.168.0.141`
   - Authentication: **Universal (Unencrypted Protocol)** (Xbox Dev Mode)
   - (If prompted, pair with the PIN shown in the console's Dev Home → Remote Access.)
4. Config = **Release | x64** (the project has only Release). Press **F5** (Deploy + Debug).
5. **Before F5**, in the console's **Dev Home**, confirm the rpcworker tile's designation. Debugger
   deploys may reset it — **set it back to Game** if it flipped to App.
6. Read the worker's first stderr lines (VS Output window, or the console's Device Portal app output):
   the `app_memory_limit_mb=` value is the answer. 1024 ⇒ App (model won't load); 5120 ⇒ Game (loads).

## What to record
| Launch | app_memory_limit_mb | model loads? | peak rpcworker.exe (WDP) |
|---|--:|---|--:|
| Game-mode (control) | 5120 [M] | yes | ~2.4 GB @128K [M] |
| VS debugger | _pending F5_ | _pending_ | _pending_ |

## Hypothesis / expected finding
A debugger deploy often lands the app in **App (1024 MB)**; if so, the real workload can't be debugged
in-process (3.4 GB weights > 1 GB), and live debugging must use a **smaller model** or **attach to the
already-running Game-mode worker** (Debug → Attach to Process, remote) instead of launch-under-debugger.
Attach keeps the Game budget because it doesn't re-launch the app. **Recommend: attach-to-process** for
memory-faithful debugging; launch-under-debugger only for a small-model smoke.
