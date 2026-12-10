# Upstream performance research — 2026-12-10

Source: https://github.com/gianlucamazza/xllama/commits/main/ (review through 8457e8a5). This is a ChatGPT research handover, not independently reproduced benchmark evidence.

## Findings
- [#1201](https://github.com/gianlucamazza/xllama/pull/1201), [#1203](https://github.com/gianlucamazza/xllama/pull/1203): LFM2 2.6B upstream GPU 39 t/s decode, 96.5 prefill, 1705 MiB peak; paired GPU/CPU ratio 2.069. Llama 3.2 3B 1.757x, LFM3 1.7B 1.7x, Qwen2.5 Coder 1.5B 1.435x, Qwen3 1.7B 1.432x. Granite 4.2 3B failed correctness; Llama 3.2 failed original memory gate.
- [#1205](https://github.com/gianlucamazza/xllama/pull/1205): 512 MiB GPU allocation increased working set 509 MB and DXGI usage 513 MB; do not sum overlapping counters. Llama 3.2 working set 2369 MiB versus combined 4304 MiB. Revalidate; physical limits unchanged.
- [#1144](https://github.com/gianlucamazza/xllama/pull/1144), [#1138](https://github.com/gianlucamazza/xllama/pull/1138): segment gate and submission instrumentation. LFM2.5 1.2B 13.2 ms/token, kernels 5.66 ms, sync 3.24 ms, outside backend 3.74 ms. First segment kernels still pending in reviewed PR; RMS_NORM/per-head multiply, ADD/SWIGLU planned.
- [#1189](https://github.com/gianlucamazza/xllama/pull/1189): static tensor readability: LFM2 2.6B, LFM3 1.7B, Qwen2.5 Coder 1.5B fully readable; LFM2.5 8B-A1B 71% dense bytes (2944 MiB experts), Llama 3.2 3B Q3_K_S 21%, Qwen2.5 Coder 0.5B 18%, Gemma3 270M 9%, BGE-M3 Q8_0 0%. Not utilization.
- [#481](https://github.com/gianlucamazza/xllama/issues/481): CPU SSD-backed MoE 24B reproduced on Series S; GPU path unvalidated. Compare SSD caching against network experts, measure cold/warm misses and latency.
- [v1.13.0](https://github.com/gianlucamazza/xllama/releases/tag/v1.13.0.0), [#1190](https://github.com/gianlucamazza/xllama/pull/1190) structured JSON, [#1194](https://github.com/gianlucamazza/xllama/pull/1194) optional authentication, [#1184](https://github.com/gianlucamazza/xllama/pull/1184) bounded queue, [#1200](https://github.com/gianlucamazza/xllama/pull/1200) LoRA experiment not adopted due regressions and latency.

## Research discipline
Fetch upstream and pin SHA before each campaign. Preserve active local work; integrate on separate branches. Profile per-op GPU/CPU time, dispatch reasons, fence waits, transfers, bytes/token, bandwidth, allocation lifetimes and expert hits. Build synthetic microbenchmarks and tensor census; isolate one hypothesis per experiment. Run numerical parity before speed tests; matched model hash, prompt, context, sampling, warmup and >=3 repeats; publish raw sanitized evidence including failures. Compare native Xbox and RPC separately. Rank experiments by measured bottleneck and benefit to our project.

Priorities: audit memory accounting; reuse upstream segment tests; profile whole-layer residency, Q3_K/Q4_K and MoE; benchmark LFM2 2.6B/LFM3 1.7B; investigate SSD expert caching; evaluate newer runtime/speculation and API features. Preserve stock package/models, worker budget and rollback; no risky long-context tests or Citadel changes without approval.

## Contribution policy
Integrate verified gains into our fork first. Extract small general-purpose fixes, tests and reproducible evidence on clean upstream-based branches. Check existing issues/PRs and contribution rules, credit authors, disclose AI assistance as required, redact credentials/private topology. Prepare upstream PR drafts for review; do not spam speculative or duplicate changes. Keep cluster-specific orchestration separate. No claims of speedup without matched evidence.
