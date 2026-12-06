# Qwen3-8B UD-IQ3_XXS: host smoke (2026-12-06)

Host only. Not a Series S result: the container has 4 vCPUs, so the tok/s here say nothing about the console.

- File: `unsloth/Qwen3-8B-GGUF` `Qwen3-8B-UD-IQ3_XXS.gguf`, 3410265920 bytes, sha256 `495e28b50d2373d0f29a439be9c568074596a296e67eccb69330f27ffb4be28a`. Licence of the base model: Apache-2.0.
- Command: `xllama-cli -m Qwen3-8B-UD-IQ3_XXS.gguf -c 4096 -t 6 -n 96 --greedy` (linux-release build of this branch), prompt in `xllama-cli.log`.
- Result: loads and generates a coherent answer. `peak_ws_mb=3974`, child peak RSS 4022 MiB.

What it means for the console: 3974 MB is over the 3584 MiB product gate ([uwp-constraints.md](../../../uwp-constraints.md) §14b), which is policy, and under the 4864 MB headless heap ceiling (§14a), which is a lower bound measured without UI. Whether it loads in the app depends on the in-app ceiling, which has not been measured. Next step is a console run with the LAN API, `n_ctx` 4096, once the console is in Developer Mode.

## q8_0 KV cache (`--kv-q8`, same file, `-t 4`, prompt "What is 17\*23?", greedy)

| `n_ctx` | KV       | `peak_ws_mb` | Answer |
| ------- | -------- | -----------: | ------ |
| 4096    | f16      |         3974 | n/a    |
| 4096    | q8_0, FA |         3701 | 391    |
| 8192    | q8_0, FA |         4008 | 391    |

q8_0 KV takes 273 MB off at 4096. 8192 context with q8_0 KV costs about the same as 4096 with f16. Neither is under the 3584 MiB policy gate; both are under the 4864 MB headless ceiling. Console measurement still needed.
