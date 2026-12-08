# Stage-2 D3D12 GPU worker — on-device results (2026-12-08)

Worker `rpcworker` 0.1.0.5, device=d3d12, on Xbox Series S (dev mode, Game
designation, 5120 MiB). Coordinator: bastion `llama-server` (RPC build),
`--rpc 192.168.0.141:50052 -ngl 10`. Model: Spark-X2.6-4B Q4_K_M (36 layers;
top 10 offloaded to the Xbox). Prompt `"What is 2+2? Answer in one word."`,
`temperature=0 seed=1 n_predict=200`. All three configs produced the correct
`content="4"` with identical reasoning text — **GPU output byte-identical to
CPU-only**, so the D3D12 matmuls are numerically correct.

## GPU-execution evidence (worker log)

```
[xbox0] repack #1..#36: weight 'blk.30..35.{attn_qkv,ffn_gate,ffn_up,ffn_down}.weight' host -> D3D12_Weights
[xbox0] token=1 gpu_matmuls=36 cpu_nodes=285 weights_on_gpu=36
Starting RPC server v8.0.1  endpoint 192.168.0.141:50052
  XBOX0: D3D12+CPU RPC worker device (3801 MiB, 3783 MiB free)
[accept] rejected connection from 192.168.0.71 (not in GGML_RPC_ALLOW)
```

- 36 supported MUL_MAT weights re-placed host→`D3D12_Weights` **once**, cached
  by data address; **no per-token re-repack** (weights_on_gpu stays 36).
- The real Xbox D3D12 GPU ran **36 matmuls**/token; 285 unsupported nodes fell
  back to CPU. Fail-closed allowlist proven (rejected .71; only bastion .43).

## Speed + memory (decode, same prompt/model/ctx)

| Config | decode tok/s | prompt ms/tok | peak worker RAM | output |
|---|---|---|---|---|
| CPU-only, no split (`-ngl 0`, all bastion) | **7.11** | ~66 | — | `4` ✓ |
| CPU-split (`-ngl 10` → Xbox CPU) | **3.04** | 34.7 | 1650 MiB | `4` ✓ |
| GPU+CPU split (`-ngl 10` → Xbox D3D12) | **3.11** | 35.4 | 1650 MiB | `4` ✓ |

## Findings

1. **The Xbox GPU works and is correct**, but gives only ~2% decode gain over
   the Xbox CPU for the offloaded part (3.11 vs 3.04 tok/s). The split
   bottleneck is the **per-token RPC round-trip latency**, not compute — decode
   sends one token at a time, so network dominates.
2. **Both splits are slower than no split** (7.11 tok/s). Offloading 10/36
   layers to a remote box costs more round-trip latency than bastion's own CPU
   takes for those layers. (Consistent with the no-escalate-when-slow rule.)
3. **Prompt eval is ~2x faster per token in the split** (34.7 vs 66 ms/tok):
   prompt is batched into one large matmul that amortises the RPC round-trip.
4. **GPU placement is memory-neutral** on Series-S unified memory: 1650 MiB
   peak in both D3D12 and CPU mode — the `D3D12_Weights` buffer is the same
   physical RAM as the host buffer.

## Deployment notes (for next time)

- Signing: in-store test cert `CN=xboxai-rpc-test`, thumbprint
  `36E32D66…805FA4`, private key in CurrentUser\My (no PFX password needed):
  `signtool sign /fd SHA256 /sha1 <thumb> rpcworker_x.msix`.
- **VCLibs framework must be installed separately** on the console
  (`Microsoft.VCLibs.x64.14.00.appx`, 14.0.33519) — it is NOT auto-registered
  by the WDP app install, and the worker won't launch without it
  (`0x80070002`). Install it while DevHome/Settings are stopped (they hold the
  package store → `0x80073D02` otherwise); on a fresh boot DefaultApp=Dev Home
  so stock xllama isn't running.
- Fresh install → LocalState is empty → launch once to create it, stop, push
  `rpcworker.cfg`, relaunch to read it.
- WDP TLS cert rotates ~1 min after each boot; re-pin the thumbprint on
  SSLError.
